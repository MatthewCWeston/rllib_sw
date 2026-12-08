"""
This file implements a self-attention Encoder (see https://arxiv.org/abs/1909.07528) for handling
variable-length Repeated observation spaces, extended with the validated `carbon_sw` architectural
improvements (domain physics features live directly in `environments/SW_1v1_env.py`):
  - 2-layer Entity EmbedMLPs with LayerNorm + GELU
  - Pre-LN Transformer blocks with SwiGLU FFN and orthogonal initialization
  - Entity-preserving multi-slot readout `[h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]`
    + cross-entity interaction terms `[h_self * h_opp, h_self - h_opp]`
  - Privileged critic context (episode `time_frac`, opponent ego-self features, unified bounded `emb_agent_id`)
  - Residual MLP heads & Joint-24 Categorical action distribution over `MultiDiscrete([2, 3, 2, 2])`
"""
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.torch.base import TorchModel
from ray.rllib.core.models.base import ActorCriticEncoder, CRITIC, Encoder, ENCODER_OUT
from ray.rllib.core.models.torch.encoder import TorchActorCriticEncoder
from ray.rllib.core.models.configs import ModelConfig, ActorCriticEncoderConfig
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule

import gymnasium as gym
from gymnasium.spaces import Discrete, Box

from classes.repeated_space import RepeatedCustom
from classes.obs_norm import ObsNorm
from classes.joint_action_dist import make_joint_multidiscrete_dist_cls
from classes.shared_critic import OPPONENT_OBS, simplex4_reward_weights

import torch
from torch import nn
import torch.nn.functional as F

import math
import os

CRITIC_ONLY = "CRITIC_ONLY" # Environment dynamics that the actor encoder should discard
SELF = "self" # Serves as our CLS token where applicable
TIME_FRAC = f"{CRITIC_ONLY}_time_frac"
OPPONENT_ID_KEY = f"{CRITIC_ONLY}_opponent_id"
OBSERVER_ID_KEY = f"{CRITIC_ONLY}_player_id"

MEAN_POOL = 'mean'
MAX_POOL = 'max'
CLS_TOKEN = 'cls'
ENTITY_POOL = 'entity'

DROPOUT_SEED = "dropout_seed"


def _init_ortho(linear: nn.Linear, gain: float) -> nn.Linear:
    nn.init.orthogonal_(linear.weight, gain=gain)
    if linear.bias is not None:
        nn.init.zeros_(linear.bias)
    return linear


def _seeded_mask_gen(h, ids, p): # Deterministically generate a dropout mask
    for i in (*ids, 0x9E3779B): # Hash every input and then a constant
        h = (h * 1000003 + i) & 0x7FFFFFFF
        h = (h ^ (h >> 13)) * 0x5BD1E995 & 0x7FFFFFFF
        h = h ^ (h >> 15)
    return (h & 0xFFFFFF) >= p * 2 ** 24
_seeded_mask_gen_compiled = torch.compile(_seeded_mask_gen, dynamic=True) # Lets the GPU process the whole chain of bitwise operations in a single pass, without a bunch of round trips to memory.

def seeded_dropout(x, ids, p=0, seeds=None):
    """A dropout function that takes a stepwise seed and a set of fixed token IDs, providing dropout masks that are consistent between rollouts and probability reconstruction later on."""
    if seeds is None or p == 0:
        return x
    h = seeds.view(-1, *[1] * (x.dim() - 1)).to(torch.int64)
    ids = [i.to(torch.int64) if torch.is_tensor(i) else torch.tensor(i, dtype=torch.int64, device=x.device) for i in ids]
    return x * _seeded_mask_gen_compiled(h, ids, p) / (1 - p)


class DeterministicTorchModule(DefaultPPOTorchRLModule):
    """Stores a fixed seed at each step when conducting rollouts (for consistent dropout masking)
    and supports shared/simplex4 critics and inference-only actor forward passes."""
    def setup(self):
        if self.model_config.get("shared_critic"): # Don't build a critic if we've centralized the VF
            self.catalog.actor_critic_encoder_config.inference_only = True
        super().setup()
        if self.model_config.get("shared_critic"):
            self.vf = None
        self.critic_head = self.model_config.get("critic_head", "scalar")

    def _forward(self, batch, **kwargs): # Run rollouts without the critic encoder (for efficiency)
        enc = getattr(self.encoder, "actor_encoder", None) or self.encoder.encoder
        return {Columns.ACTION_DIST_INPUTS: self.pi(enc(batch)[ENCODER_OUT])}

    def _forward_train(self, batch, **kwargs):
        if self.model_config.get("shared_critic"):
            return self._forward(batch, **kwargs)
        return super()._forward_train(batch, **kwargs)

    def _forward_exploration(self, batch, **kwargs):
        if self.model_config.get("dropout", 0.1) > 0.0:
            obs = batch[Columns.OBS]
            n = (next(iter(obs.values())) if isinstance(obs, dict) else obs).shape[0]
            seeds = torch.randint(0, 0x7FFFFFFF, (n,), device=next(self.parameters()).device)
            out = super()._forward_exploration({**batch, DROPOUT_SEED: seeds}, **kwargs)
            out[DROPOUT_SEED] = seeds
            return out
        return super()._forward_exploration(batch, **kwargs)

    def compute_simplex_logits(self, batch, embeddings=None):
        if embeddings is None:
            if hasattr(self.encoder, "critic_encoder"):
                embeddings = self.encoder.critic_encoder(batch)[ENCODER_OUT]
            else:
                embeddings = self.encoder(batch)[ENCODER_OUT][CRITIC]
        return self.vf(embeddings)

    def compute_simplex_probs(self, batch, embeddings=None):
        return F.softmax(self.compute_simplex_logits(batch, embeddings=embeddings), dim=-1)

    def compute_values(self, batch, embeddings=None, reward_weights=None):
        if self.critic_head == "simplex4":
            probs = self.compute_simplex_probs(batch, embeddings=embeddings)
            if reward_weights is None:
                reward_weights = simplex4_reward_weights(0.0, 0.0, 0.998, device=probs.device)
            else:
                reward_weights = reward_weights.to(device=probs.device, dtype=probs.dtype)
            return torch.sum(probs * reward_weights, dim=-1)
        return super().compute_values(batch, embeddings=embeddings)


class EmbedMLP(nn.Module):
    """2-layer per-entity embedder (`Linear -> LayerNorm -> GELU -> Linear`) forming nonlinear
    intra-entity feature interactions prior to multi-entity self-attention."""
    def __init__(self, in_dim: int, emb_dim: int, ortho_init: bool = True):
        super().__init__()
        self.l1 = nn.Linear(in_dim, emb_dim)
        self.ln = nn.LayerNorm(emb_dim, eps=1e-6)
        self.l2 = nn.Linear(emb_dim, emb_dim)
        if ortho_init:
            _init_ortho(self.l1, math.sqrt(2.0))
            _init_ortho(self.l2, 1.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.l2(F.gelu(self.ln(self.l1(z)), approximate="none"))


class ResidualMLPHead(nn.Module):
    """2-layer residual LayerNorm + LeakyReLU head with PPO-standard orthogonal initialization."""
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, output_gain: float = 0.01, ortho_init: bool = True):
        super().__init__()
        self.fc0 = nn.Linear(in_dim, hidden_dim)
        self.ln0 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim, eps=1e-6)
        self.out = nn.Linear(hidden_dim, out_dim)
        if ortho_init:
            _init_ortho(self.fc0, math.sqrt(2.0))
            _init_ortho(self.fc1, math.sqrt(2.0))
            _init_ortho(self.out, output_gain)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.leaky_relu(self.ln0(self.fc0(x)), negative_slope=0.01)
        h2 = F.leaky_relu(self.ln1(self.fc1(h)), negative_slope=0.01)
        return self.out(h + h2)


class SimpleTransformerLayer(nn.Module): # A simple transformer layer implementation
    '''
        https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/transformer.py#L933
        Official implementation also uses self-attn, but includes a (default) 2048 dimension hidden layer (with ReLU activation), layer normalization, and some dropout layers.
        1. x = x + dropout(self_attn(x))
        2. x = Layernorm_1(x)
        3. x = x + ff_module(x)
        4. x = Layernorm_2(x)
    '''
    def __init__(self, emb_dim, heads, h_dim=2048, dropout=0.1):
        super().__init__()
        self.dropout = dropout
        self.mha = nn.MultiheadAttention(emb_dim, heads, dropout=dropout, batch_first=True)
        self.norm_attn = torch.nn.LayerNorm(emb_dim)
        self.norm_ff = torch.nn.LayerNorm(emb_dim)
        self.l1 = nn.Linear(emb_dim, h_dim)
        self.l2 = nn.Linear(h_dim, emb_dim)
    def forward(self, x, src_key_padding_mask, seeds=None, token_ids=None, layer_idx=0):
        if (seeds is None and self.training and self.dropout > 0):
            seeds = torch.randint(0, 0x7FFFFFFF, (x.shape[0],), device=x.device)
        B, L, D = x.shape
        H, p, t = self.mha.num_heads, self.dropout, token_ids
        # Normal self-attention, computed here so we can inject our dropout.
        q, k, v = F.linear(x, self.mha.in_proj_weight, self.mha.in_proj_bias).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(D // H)
        attn = scores.masked_fill(src_key_padding_mask[:, None, None, :], float("-inf")).softmax(-1)
        attn = seeded_dropout(attn, ids=[layer_idx, 0, torch.arange(H, device=x.device).view(H, 1, 1), t.view(L, 1), t], p=p, seeds=seeds)
        x = self.norm_attn(self.mha.out_proj((attn @ v).transpose(1, 2).reshape(B, L, D)) + x)
        # FF -> GELU -> Dropout -> FF -> Dropout
        x_ff = seeded_dropout(F.gelu(self.l1(x)), ids=[layer_idx, 1, t.view(L, 1), torch.arange(self.l1.out_features, device=x.device)], p=p, seeds=seeds)
        x_ff = seeded_dropout(self.l2(x_ff), ids=[layer_idx, 2, t.view(L, 1), torch.arange(D, device=x.device)], p=p, seeds=seeds)
        return self.norm_ff(x_ff + x)


class PreLNTransformerLayer(nn.Module):
    """Pre-LN Transformer block supporting GELU or SwiGLU FFN and orthogonal initialization."""
    def __init__(self, emb_dim: int, heads: int, h_dim: int = 512, ff_type: str = "swiglu", dropout: float = 0.0, ortho_init: bool = True):
        super().__init__()
        self.emb_dim = emb_dim
        self.heads = heads
        self.ff_type = ff_type
        self.dropout = dropout
        self.norm_attn = nn.LayerNorm(emb_dim, eps=1e-6)
        self.qkv = nn.Linear(emb_dim, 3 * emb_dim)
        self.out_proj = nn.Linear(emb_dim, emb_dim)
        self.norm_ff = nn.LayerNorm(emb_dim, eps=1e-6)
        if ff_type == "swiglu":
            self.ff_gu = nn.Linear(emb_dim, 2 * h_dim)
            self.ff_out = nn.Linear(h_dim, emb_dim)
        else:
            self.l1 = nn.Linear(emb_dim, h_dim)
            self.l2 = nn.Linear(h_dim, emb_dim)
        if ortho_init:
            _init_ortho(self.qkv, 1.0)
            _init_ortho(self.out_proj, 1.0)
            if ff_type == "swiglu":
                _init_ortho(self.ff_gu, math.sqrt(2.0))
                _init_ortho(self.ff_out, 1.0)
            else:
                _init_ortho(self.l1, math.sqrt(2.0))
                _init_ortho(self.l2, 1.0)

    def forward(self, x, src_key_padding_mask, seeds=None, token_ids=None, layer_idx=0):
        B, L, D = x.shape
        H, hd = self.heads, D // self.heads
        p = self.dropout
        if seeds is None and self.training and p > 0:
            seeds = torch.randint(0, 0x7FFFFFFF, (B,), device=x.device)
        t = token_ids if token_ids is not None else torch.arange(L, device=x.device)

        h = self.norm_attn(x)
        qkv = self.qkv(h).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        scores = scores.masked_fill(src_key_padding_mask[:, None, None, :], float("-inf"))
        attn = torch.softmax(scores, dim=-1)
        if p > 0:
            attn = seeded_dropout(attn, ids=[layer_idx, 0, torch.arange(H, device=x.device).view(H, 1, 1), t.view(L, 1), t], p=p, seeds=seeds)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.out_proj(out)

        h2 = self.norm_ff(x)
        if self.ff_type == "swiglu":
            g, u = torch.chunk(self.ff_gu(h2), 2, dim=-1)
            ff_h = F.silu(g) * u
            if p > 0:
                ff_h = seeded_dropout(ff_h, ids=[layer_idx, 1, t.view(L, 1), torch.arange(ff_h.shape[-1], device=x.device)], p=p, seeds=seeds)
            h2 = self.ff_out(ff_h)
        else:
            ff_h = F.gelu(self.l1(h2), approximate="none")
            if p > 0:
                ff_h = seeded_dropout(ff_h, ids=[layer_idx, 1, t.view(L, 1), torch.arange(ff_h.shape[-1], device=x.device)], p=p, seeds=seeds)
            h2 = self.l2(ff_h)
        if p > 0:
            h2 = seeded_dropout(h2, ids=[layer_idx, 2, t.view(L, 1), torch.arange(D, device=x.device)], p=p, seeds=seeds)
        return x + h2


class GatedTransformerLayer(SimpleTransformerLayer): # A simplified transformer layer
    '''
        Gated transformer layers that act as identify functions by default, learning to do otherwise only when it would be useful.
    '''
    def __init__(self, emb_dim, heads, h_dim=2048, dropout=0.1):
        super().__init__(emb_dim, heads, h_dim, dropout)
        self.gate_attn = nn.Linear(2 * emb_dim, emb_dim)
        self.gate_ff = nn.Linear(2 * emb_dim, emb_dim)
        nn.init.xavier_uniform_(self.gate_attn.weight)
        nn.init.xavier_uniform_(self.gate_ff.weight)
        nn.init.constant_(self.gate_attn.bias, -2.0) # Start with identity function, since we add sigmoid of output
        nn.init.constant_(self.gate_ff.bias, -2.0)
    def forward(self, x, src_key_padding_mask, **kwargs):
        y = self.norm_attn(x)
        y, _ = self.mha(y, y, y, key_padding_mask=src_key_padding_mask, need_weights=False)
        g = torch.sigmoid(self.gate_attn(torch.cat([x, y], dim=-1)))
        x = g * y + (1 - g) * x # Our gate. Learn to keep only useful outputs from attention layer.
        y = self.norm_ff(x)
        y = self.l2(F.gelu(self.l1(y)))
        g = torch.sigmoid(self.gate_ff(torch.cat([x, y], dim=-1)))
        x = g * y + (1 - g) * x
        return x


class AttentionEncoder(TorchModel, Encoder):
    """
    An Encoder that takes a Dict of multiple spaces, including Discrete, Box, and Repeated, and uses
    self-attention + pooling/entity-preserving readout to produce a fixed-length learned representation.
    """

    def __init__(self, config, is_critic):
        try:
            super().__init__(config)
            self.is_critic_encoder = bool(is_critic)
            self.observation_space = config.observation_space
            self.emb_dim = config.emb_dim
            self.recursive = config.recursive
            self.attn_layers = config.critic_layers if (self.is_critic_encoder and config.critic_layers is not None) else config.attn_layers
            self.attn_ff_dim = config.critic_ff_dim if (self.is_critic_encoder and config.critic_ff_dim is not None) else config.attn_ff_dim
            self.pool_operation = config.pool_operation
            self.cross_readout = config.cross_readout
            self.pre_ln = config.pre_ln
            self.use_embed_mlp = config.use_embed_mlp
            self.ortho_init = config.ortho_init
            self.use_opp_ego = config.use_opp_ego and self.is_critic_encoder and (OPPONENT_OBS in self.observation_space.spaces)
            self.unified_agent_id = config.unified_agent_id and self.is_critic_encoder

            # Transformer backbone
            mhas = []
            ff_type = "gelu" if self.is_critic_encoder else config.ff_type
            for _ in range(self.attn_layers):
                if config.pre_ln:
                    mhas.append(PreLNTransformerLayer(
                        self.emb_dim, 4, h_dim=self.attn_ff_dim, ff_type=ff_type,
                        dropout=0.0 if self.is_critic_encoder else config.dropout,
                        ortho_init=config.ortho_init,
                    ))
                elif config.full_transformer:
                    mhas.append(nn.TransformerEncoderLayer(
                        d_model=self.emb_dim, dim_feedforward=self.attn_ff_dim, nhead=4, batch_first=True
                    ))
                elif config.gated_transformer:
                    mhas.append(GatedTransformerLayer(
                        self.emb_dim, 4, h_dim=self.attn_ff_dim, dropout=config.dropout
                    ))
                else:
                    mhas.append(SimpleTransformerLayer(
                        self.emb_dim, 4, h_dim=self.attn_ff_dim, dropout=config.dropout
                    ))
                if self.recursive: # If recursive, only create one layer
                    break
            self.mha = nn.ModuleList(mhas)
            self.final_ln = nn.LayerNorm(self.emb_dim, eps=1e-6) if config.pre_ln else None

            def _make_box_embed(in_dim):
                if self.use_embed_mlp:
                    return EmbedMLP(in_dim, self.emb_dim, ortho_init=self.ortho_init)
                lin = nn.Linear(in_dim, self.emb_dim)
                return _init_ortho(lin, 1.0) if self.ortho_init else lin

            # Set up embedding layers for each element in our observation
            embs = {}
            self.emb_time = None
            self.emb_agent_id = None
            self.emb_opp_priv = None
            self._has_opp_id = OPPONENT_ID_KEY in self.observation_space.spaces
            self._has_obs_id = OBSERVER_ID_KEY in self.observation_space.spaces
            self._has_time_frac = TIME_FRAC in self.observation_space.spaces

            for n, s in self.observation_space.spaces.items():
                if (CRITIC_ONLY in n and (not self.is_critic_encoder)) or (n == OPPONENT_OBS):
                    continue # Ignore critic only information
                if n == TIME_FRAC and self.is_critic_encoder:
                    self.emb_time = nn.Linear(s.shape[0], self.emb_dim)
                    if self.ortho_init:
                        _init_ortho(self.emb_time, 1.0)
                    continue
                if self.unified_agent_id and n in (OPPONENT_ID_KEY, OBSERVER_ID_KEY):
                    if self.emb_agent_id is None:
                        self.emb_agent_id = nn.Embedding(s.n, self.emb_dim)
                        nn.init.normal_(self.emb_agent_id.weight, mean=0.0, std=0.05)
                    continue
                if type(s) is RepeatedCustom:
                    s = s.child_space  # embed layer applies to child space
                if type(s) is Box:
                    embs[n] = _make_box_embed(s.shape[0])
                elif type(s) is Discrete:
                    embs[n] = nn.Embedding(s.n, self.emb_dim)
                    nn.init.uniform_(embs[n].weight, a=-.01, b=.01)
                else:
                    raise Exception("Unsupported observation subspace")
            self.embs = nn.ModuleDict(embs) # Embedding layers are held here

            if self.use_opp_ego:
                opp_s_space = self.observation_space.spaces[OPPONENT_OBS].spaces[SELF]
                self.emb_opp_priv = _make_box_embed(opp_s_space.shape[0])

            self.token_offset, n = {}, 0 # Store fixed token IDs, used for seeding dropout
            for k, sp in sorted(self.observation_space.spaces.items()):
                if k == OPPONENT_OBS:
                    continue
                self.token_offset[k], n = n, n + getattr(sp, "max_len", 1)
            self.obs_norm = None
            if config.normalize_observations:
                norm_embs = {
                    n: (e.l1 if isinstance(e, EmbedMLP) else e)
                    for n, e in embs.items()
                    if isinstance(e, (nn.Linear, EmbedMLP))
                }
                self.obs_norm = ObsNorm(norm_embs)
        except Exception as e:
            print("Exception when building AttentionEncoder:")
            print(e)
            raise e

    def _to_batched(self, t: torch.Tensor, is_discrete: bool = False) -> torch.Tensor:
        if is_discrete:
            return t.long().unsqueeze(-1) if t.ndim == 1 else t.long()
        return t.unsqueeze(0) if t.ndim == 1 else t

    def _forward(self, input_dict, **kwargs):
        obs = input_dict[Columns.OBS]
        obs_s = self.observation_space
        sample_v = self._to_batched(obs[SELF]).float() if SELF in obs else next(iter(obs.values()))
        B = sample_v.shape[0]
        dev = sample_v.device

        embeddings = []
        masks, token_ids = [], []
        key_slices = {}
        key_emb_idx = {}
        cur_tok = 0

        # Canonical token ordering: self, opponent, missiles_friendly, missiles_hostile, then any extras
        ordered_keys = [k for k in (SELF, "opponent", "missiles_friendly", "missiles_hostile") if k in obs]
        ordered_keys += [k for k in obs.keys() if k not in ordered_keys]

        for s in ordered_keys:
            if (CRITIC_ONLY in s and (not self.is_critic_encoder)) or s == OPPONENT_OBS:
                continue
            if s == TIME_FRAC and self.emb_time is not None:
                continue
            if self.unified_agent_id and s in (OPPONENT_ID_KEY, OBSERVER_ID_KEY):
                continue
            v = obs[s]
            v_s = obs_s[s]
            if type(v_s) is Discrete:
                v = self._to_batched(v, is_discrete=True)
                mask = torch.ones((v.shape[0], 1), device=v.device)
            elif type(v_s) is RepeatedCustom:
                v = self._to_batched(v).float()
                v, mask = v_s.decode_obs(v)
                max_len = int(mask.sum(dim=1).max().item())
                if max_len == 0:
                    key_slices[s] = None
                    continue
                v = v[:, :max_len, :]
                mask = mask[:, :max_len]
                if self.obs_norm is not None:
                    v = self.obs_norm(s, v, mask)
            elif type(v_s) is Box:
                v = self._to_batched(v).float()
                mask = torch.ones((v.shape[0], 1), device=v.device)
                if self.obs_norm is not None:
                    v = self.obs_norm(s, v.unsqueeze(1), mask).squeeze(1)
                v = v.unsqueeze(1)
            else:
                raise Exception("Unsupported observation subspace")

            embedded = self.embs[s](v)
            n_tok = embedded.shape[1]
            key_slices[s] = (cur_tok, cur_tok + n_tok, mask)
            key_emb_idx[s] = len(embeddings)
            cur_tok += n_tok
            embeddings.append(embedded)
            masks.append(mask)
            token_ids.append(self.token_offset[s] + torch.arange(n_tok, device=mask.device))

        # Inject privileged critic context into self/opp tokens AND skip-connect to readout
        extra_readout = []
        if self.is_critic_encoder:
            s_idx = key_emb_idx.get(SELF)
            o_idx = key_emb_idx.get("opponent")

            if self.use_opp_ego and self.emb_opp_priv is not None and OPPONENT_OBS in obs:
                opp_s_feat = self._to_batched(obs[OPPONENT_OBS][SELF]).float()
                e_opp_priv = self.emb_opp_priv(opp_s_feat)
                if o_idx is not None:
                    embeddings[o_idx] = embeddings[o_idx] + e_opp_priv.unsqueeze(1)
                extra_readout.append(e_opp_priv)

            if self.emb_time is not None and TIME_FRAC in obs:
                t_in = self._to_batched(obs[TIME_FRAC]).float()
                e_t = self.emb_time(t_in)
                if s_idx is not None:
                    embeddings[s_idx] = embeddings[s_idx] + e_t.unsqueeze(1)
                if o_idx is not None:
                    embeddings[o_idx] = embeddings[o_idx] + e_t.unsqueeze(1)
                extra_readout.append(e_t)

            if self.unified_agent_id and self.emb_agent_id is not None:
                if OPPONENT_ID_KEY in obs:
                    oid = obs[OPPONENT_ID_KEY].long().view(-1)
                    e_oid = 0.25 * torch.tanh(self.emb_agent_id(oid))
                    if o_idx is not None:
                        embeddings[o_idx] = embeddings[o_idx] + e_oid.unsqueeze(1)
                    extra_readout.append(e_oid)
                if OBSERVER_ID_KEY in obs:
                    sid = obs[OBSERVER_ID_KEY].long().view(-1)
                    e_sid = 0.25 * torch.tanh(self.emb_agent_id(sid))
                    if s_idx is not None:
                        embeddings[s_idx] = embeddings[s_idx] + e_sid.unsqueeze(1)
                    extra_readout.append(e_sid)

        # Concatenate all entity tokens and apply masked self-attention
        x = torch.concatenate(embeddings, dim=1)  # [B, L, D]
        mask = torch.concatenate(masks, dim=1)    # [B, L]
        seeds = None if self.is_critic_encoder else input_dict.get(DROPOUT_SEED)
        tids = torch.cat(token_ids)
        for i in range(self.attn_layers):
            layer = self.mha[0] if self.recursive else self.mha[i]
            x = layer(x, src_key_padding_mask=(1 - mask).bool(), seeds=seeds, token_ids=tids, layer_idx=i)
        if self.final_ln is not None:
            x = self.final_ln(x)

        # Readout
        if self.pool_operation == ENTITY_POOL:
            s_a, _, _ = key_slices[SELF]
            o_a, _, _ = key_slices["opponent"]
            h_self = x[:, s_a, :]
            h_opp = x[:, o_a, :]

            def _pool_missiles(key):
                sl = key_slices.get(key)
                if sl is None:
                    z = torch.zeros((B, self.emb_dim), dtype=x.dtype, device=dev)
                    return z, z
                a, b, m = sl
                h_m = x[:, a:b, :]
                m3 = m.unsqueeze(-1)
                cnt = m3.sum(dim=1)
                mean_p = (h_m * m3).sum(dim=1) / torch.clamp(cnt, min=1.0)
                max_p = torch.where(m3 > 0.5, h_m, torch.full_like(h_m, -1e9)).max(dim=1).values * (cnt > 0.5).float()
                return mean_p, max_p

            mf_mean, mf_max = _pool_missiles("missiles_friendly")
            mh_mean, mh_max = _pool_missiles("missiles_hostile")
            parts = [h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]
            if self.cross_readout:
                parts.extend([h_self * h_opp, h_self - h_opp])
            parts.extend(extra_readout)
            out = torch.cat(parts, dim=-1)
        elif self.pool_operation in [MEAN_POOL, MAX_POOL]:
            mask3 = mask.unsqueeze(dim=2)
            if self.pool_operation == MEAN_POOL:
                x_m = x * mask3
                pooled = x_m.mean(dim=1) * mask3.shape[1] / mask3.sum(dim=1)
            else:
                pooled = x.masked_fill(mask3 < 0.5, float("-inf")).max(dim=1).values
            out = torch.cat([pooled, *extra_readout], dim=-1) if extra_readout else pooled
        elif self.pool_operation == CLS_TOKEN:
            s_a, _, _ = key_slices[SELF]
            pooled = x[:, s_a, :]
            out = torch.cat([pooled, *extra_readout], dim=-1) if extra_readout else pooled
        else:
            raise Exception("Invalid pooling operation specified")
        return {ENCODER_OUT: out}


class AttentionEncoderConfig(ModelConfig):
    def __init__(self, observation_space, **kwargs):
        mc = kwargs["model_config_dict"]
        self.observation_space = observation_space
        self.emb_dim = mc["attention_emb_dim"]
        self.attn_ff_dim = mc["attn_ff_dim"]
        self.full_transformer = mc.get("full_transformer", False)
        self.gated_transformer = mc.get("gated_transformer", False)
        self.pre_ln = mc.get("pre_ln", False)
        self.ff_type = mc.get("ff_type", "gelu")
        self.attn_layers = mc["attn_layers"]
        self.critic_layers = mc.get("critic_layers", None)
        self.critic_ff_dim = mc.get("critic_ff_dim", None)
        self.recursive = mc.get("recursive", False)
        self.dropout = mc.get("dropout", 0.1)
        self.pool_operation = mc.get("pool_operation", MEAN_POOL)
        self.cross_readout = mc.get("cross_readout", False)
        self.normalize_observations = mc.get("normalize_observations", False)
        self.use_embed_mlp = mc.get("use_embed_mlp", False)
        self.ortho_init = mc.get("ortho_init", False)
        self.use_opp_ego = mc.get("use_opp_ego", False)
        self.unified_agent_id = mc.get("unified_agent_id", False)
        self._output_dims = self.get_output_dims(is_critic=False)

    def get_output_dims(self, is_critic: bool = False):
        if self.pool_operation == ENTITY_POOL:
            slots = 8 if self.cross_readout else 6
        else:
            slots = 1
        if is_critic:
            spaces = self.observation_space.spaces
            if self.use_opp_ego and (OPPONENT_OBS in spaces):
                slots += 1
            if TIME_FRAC in spaces:
                slots += 1
            if self.unified_agent_id:
                if OPPONENT_ID_KEY in spaces:
                    slots += 1
                if OBSERVER_ID_KEY in spaces:
                    slots += 1
        return (slots * self.emb_dim,)

    def build(self, framework, is_critic=False):
        return AttentionEncoder(self, is_critic)

    @property
    def output_dims(self):
        return self._output_dims


class PartialObservabilityEncoder(TorchActorCriticEncoder):
    def __init__(self, config: ModelConfig) -> None:
        TorchModel.__init__(self, config)
        Encoder.__init__(self, config)

        if config.shared:
            self.encoder = config.base_encoder_config.build(framework=self.framework, is_critic=False)
        else:
            self.actor_encoder = config.base_encoder_config.build(
                framework=self.framework,
                is_critic=False
            )
            self.critic_encoder = None
            if not config.inference_only:
                self.critic_encoder = config.base_encoder_config.build(
                    framework=self.framework,
                    is_critic=True
                )


class PartialObservabilityEncoderConfig(ActorCriticEncoderConfig):
    """
    A modification of ActorCriticEncoderConfig that supports partially-observable environments with an omniscient critic.
    """
    def build(self, framework: str = "torch") -> "Encoder":
        return PartialObservabilityEncoder(self)


class AttentionPPOCatalog(PPOCatalog):
    """
    A special PPO catalog producing an encoder that handles dictionaries of (potentially Repeated)
    observation spaces, with optional Joint-24 action distribution, residual MLP heads, and
    4-simplex distributional critic head.
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space: gym.Space,
        model_config_dict: dict,
    ):
        super().__init__(
            observation_space=observation_space,
            action_space=action_space,
            model_config_dict=model_config_dict,
        )
        self.actor_critic_encoder_config = PartialObservabilityEncoderConfig(
            base_encoder_config=self._encoder_config,
            shared=self._model_config_dict["vf_share_layers"],
        )
        self.override_activation_fn = self._model_config_dict.get('override_activation_fn', False)
        self.residual_head = self._model_config_dict.get("residual_head", False)
        self.ortho_init = self._model_config_dict.get("ortho_init", False)
        self.joint_actions = self._model_config_dict.get("joint_actions", False)
        self.critic_head = self._model_config_dict.get("critic_head", "scalar")

        vf_in_dims = self._encoder_config.get_output_dims(is_critic=not self._model_config_dict["vf_share_layers"])
        vf_out_dim = 4 if self.critic_head == "simplex4" else 1

        from ray.rllib.core.models.configs import MLPHeadConfig
        self.vf_head_config = MLPHeadConfig(
            input_dims=vf_in_dims,
            hidden_layer_dims=self.pi_and_vf_head_hiddens,
            hidden_layer_activation=self.pi_and_vf_head_activation,
            hidden_layer_use_layernorm=self._model_config_dict.get(
                "head_fcnet_use_layernorm", False
            ),
            output_layer_activation="linear",
            output_layer_dim=vf_out_dim,
        )

    @classmethod
    def _get_encoder_config(
        cls,
        observation_space: gym.Space,
        **kwargs,
    ):
        return AttentionEncoderConfig(observation_space, **kwargs)

    def get_action_dist_cls(self, framework: str):
        if self.joint_actions and framework == "torch" and isinstance(self.action_space, gym.spaces.MultiDiscrete):
            return make_joint_multidiscrete_dist_cls(self.action_space)
        return super().get_action_dist_cls(framework=framework)

    def build_pi_head(self, framework: str):
        from ray.rllib.algorithms.ppo.ppo_catalog import _check_if_diag_gaussian
        from ray.rllib.core.models.configs import (
            FreeLogStdMLPHeadConfig,
            MLPHeadConfig,
        )
        action_distribution_cls = self.get_action_dist_cls(framework=framework)
        required_output_dim = action_distribution_cls.required_input_dim(
            space=self.action_space, model_config=self._model_config_dict
        )
        if self.residual_head:
            in_dim = self._encoder_config.get_output_dims(is_critic=False)[0]
            hidden = self.pi_and_vf_head_hiddens[0] if self.pi_and_vf_head_hiddens else 256
            return ResidualMLPHead(in_dim, hidden, required_output_dim, output_gain=0.01, ortho_init=self.ortho_init)

        if self._model_config_dict["free_log_std"]:
            _check_if_diag_gaussian(action_distribution_cls=action_distribution_cls, framework=framework)
            is_diag_gaussian = True
        else:
            is_diag_gaussian = _check_if_diag_gaussian(
                action_distribution_cls=action_distribution_cls, framework=framework, no_error=True
            )
        pi_head_config_class = (
            FreeLogStdMLPHeadConfig if self._model_config_dict["free_log_std"] else MLPHeadConfig
        )
        self.pi_head_config = pi_head_config_class(
            input_dims=self._encoder_config.get_output_dims(is_critic=False),
            hidden_layer_dims=self.pi_and_vf_head_hiddens,
            hidden_layer_activation=self.pi_and_vf_head_activation,
            hidden_layer_use_layernorm=self._model_config_dict.get("head_fcnet_use_layernorm", False),
            output_layer_dim=required_output_dim,
            output_layer_activation="linear",
            clip_log_std=is_diag_gaussian,
            log_std_clip_param=self._model_config_dict.get("log_std_clip_param", 20),
        )
        pi_head = self.pi_head_config.build(framework=framework)
        if self.override_activation_fn:
            from ray.rllib.models.utils import get_activation_fn
            old_act_class = get_activation_fn(self.pi_and_vf_head_activation, framework='torch')
            new_layers = [nn.LeakyReLU() if isinstance(l, old_act_class) else l for l in pi_head.net.mlp]
            pi_head.net.mlp = nn.Sequential(*new_layers)
        return pi_head

    def build_vf_head(self, framework: str):
        if self.residual_head:
            in_dim = self._encoder_config.get_output_dims(
                is_critic=not self._model_config_dict["vf_share_layers"]
            )[0]
            hidden = self.pi_and_vf_head_hiddens[0] if self.pi_and_vf_head_hiddens else 256
            out_dim = self.vf_head_config.output_layer_dim
            out_gain = 0.1 if self.critic_head == "simplex4" else 1.0
            return ResidualMLPHead(in_dim, hidden, out_dim, output_gain=out_gain, ortho_init=self.ortho_init)

        from ray.rllib.models.utils import get_activation_fn
        vf_head = self.vf_head_config.build(framework=framework)
        if self.override_activation_fn:
            old_act_class = get_activation_fn(self.pi_and_vf_head_activation, framework='torch')
            new_layers = [nn.LeakyReLU() if isinstance(l, old_act_class) else l for l in vf_head.net.mlp]
            vf_head.net.mlp = nn.Sequential(*new_layers)
        return vf_head
