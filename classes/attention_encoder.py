"""
This file implements a self-attention Encoder (see https://arxiv.org/abs/1909.07528) for handling variable-length Repeated observation spaces. It expects a Dict observation space with Discrete, Box, or Repeated (of Discrete or Box) subspaces.
"""
from ray.rllib.algorithms.ppo.torch.default_ppo_torch_rl_module import DefaultPPOTorchRLModule
from ray.rllib.algorithms.ppo.ppo_catalog import PPOCatalog
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.torch.base import TorchModel
from ray.rllib.core.models.base import ActorCriticEncoder, Encoder, ENCODER_OUT
from ray.rllib.core.models.torch.encoder import TorchActorCriticEncoder
from ray.rllib.core.models.configs import ModelConfig, ActorCriticEncoderConfig
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule

import gymnasium as gym
from gymnasium.spaces import Discrete, Box

from classes.repeated_space import RepeatedCustom
from classes.obs_norm import ObsNorm
from classes.shared_critic import OPPONENT_OBS
from classes.joint_action_dist import TorchJointCategorical

import torch
from torch import nn
import torch.nn.functional as F

import math
import os

CRITIC_ONLY = "CRITIC_ONLY" # Environment dynamics that the actor encoder should discard
SELF = "self" # Serves as our CLS token where applicable

MEAN_POOL = 'mean'
MAX_POOL = 'max'
CLS_TOKEN = 'cls'
ENTITY_POOL = 'entity'

DROPOUT_SEED = "dropout_seed"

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
    """Stores a fixed seed at each step when conducting rollouts. Useful for consistent dropout masking."""
    def setup(self):
        if self.model_config.get("shared_critic"): # Don't build a critic if we've centralized the VF
            self.catalog.actor_critic_encoder_config.inference_only = True
        super().setup()
        if self.model_config.get("shared_critic"):
            self.vf = None

    def _forward(self, batch, **kwargs): # Run rollouts without the critic encoder (for efficiency)
         return {Columns.ACTION_DIST_INPUTS: self.pi(self.encoder.actor_encoder(batch)[ENCODER_OUT])}
         
    def _forward_train(self, batch, **kwargs):
        if self.model_config.get("shared_critic"):
            return self._forward(batch, **kwargs)
        return super()._forward_train(batch, **kwargs)

    def _forward_exploration(self, batch, **kwargs):
        obs = batch[Columns.OBS]
        n = (next(iter(obs.values())) if isinstance(obs, dict) else obs).shape[0]
        seeds = torch.randint(0, 0x7FFFFFFF, (n,), device=next(self.parameters()).device)
        out = super()._forward_exploration({**batch, DROPOUT_SEED: seeds}, **kwargs)
        out[DROPOUT_SEED] = seeds
        return out

class SimpleTransformerLayer(nn.Module): # A simple transformer layer implementation
    '''
        https://github.com/pytorch/pytorch/blob/v2.8.0/torch/nn/modules/transformer.py#L933
        Official implementation also uses self-attn, but includes a (default) 2048 dimension hidden layer (with ReLU activation), layer normalization, and some dropout layers.
        1. x = x + dropout(self_attn(x))
        2. x = Layernorm_1(x)
        3. x = x + ff_module(x)
        4. x = Layernorm_2(x)

        Layernorm subtracts mean and divides by standard deviation. The dropout layers are vital to regularization, at least for emb_dim=128, and the network falls apart without them.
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
        if (seeds is None and self.training):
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

class PreLNTransformerLayer(nn.Module):
    '''
        A Pre-LN transformer layer (https://arxiv.org/abs/2002.04745) with a SwiGLU feedforward module (https://arxiv.org/abs/2002.05202):
        1. x = x + self_attn(Layernorm_1(x))
        2. gate, up = l1(Layernorm_2(x))
        3. x = x + l2(silu(gate) * up)

        Normalizing before each block keeps the residual stream unnormalized, so the encoder applies a final LayerNorm.
    '''
    def __init__(self, emb_dim, heads, h_dim=2048, dropout=0.1):
        super().__init__()
        self.mha = nn.MultiheadAttention(emb_dim, heads, dropout=dropout, batch_first=True)
        self.norm_attn = nn.LayerNorm(emb_dim, eps=1e-6) # Flax's default epsilon, for agents trained by jax_harness
        self.norm_ff = nn.LayerNorm(emb_dim, eps=1e-6)
        self.l1 = nn.Linear(emb_dim, 2 * h_dim)
        self.l2 = nn.Linear(h_dim, emb_dim)
    def forward(self, x, src_key_padding_mask, **kwargs):
        y = self.norm_attn(x)
        x = x + self.mha(y, y, y, key_padding_mask=src_key_padding_mask, need_weights=False)[0]
        gate, up = self.l1(self.norm_ff(x)).chunk(2, dim=-1)
        return x + self.l2(F.silu(gate) * up)

class AttentionEncoder(TorchModel, Encoder):
    """
    An Encoder that takes a Dict of multiple spaces, including Discrete, Box, and Repeated, and uses an attention layer to convert this variable-length input into a fixed-length featurized learned representation.
    """

    def __init__(self, config, is_critic):
        try:
            super().__init__(config)
            if (not is_critic): # Is this an actor/shared encoder or a critic encoder?
                self.is_critic_encoder = False;
            else:
                self.is_critic_encoder = True
            self.observation_space = config.observation_space
            self.emb_dim = config.emb_dim
            self.recursive = config.recursive
            self.attn_layers = config.attn_layers
            self.pool_operation = config.pool_operation
            # Use an attention layer to reduce observations to a fixed length
            mhas = []
            for _ in range(self.attn_layers):
                if (config.full_transformer):
                    mhas.append(nn.TransformerEncoderLayer(d_model=self.emb_dim, 
                        dim_feedforward=config.attn_ff_dim, nhead=4, batch_first=True))
                elif (config.pre_ln):
                    mhas.append(PreLNTransformerLayer(self.emb_dim, 4,
                        h_dim=config.attn_ff_dim, dropout=config.dropout))
                elif (config.gated_transformer):
                    mhas.append(GatedTransformerLayer(self.emb_dim, 4,
                        h_dim=config.attn_ff_dim, dropout=config.dropout))
                else:
                    mhas.append(SimpleTransformerLayer(self.emb_dim, 4,
                        h_dim=config.attn_ff_dim, dropout=config.dropout))
                if (self.recursive): # If recursive, only create one layer
                    break
            self.mha = nn.ModuleList(mhas)
            self.final_norm = nn.LayerNorm(self.emb_dim, eps=1e-6) if config.pre_ln else None
            # Can just run a bunch of these in sequence, they are self-contained.
            # Set up embedding layers for each element in our observation
            embs = {}
            for n, s in self.observation_space.spaces.items():
                if (CRITIC_ONLY in n and (not self.is_critic_encoder)) or (n==OPPONENT_OBS):
                    continue # Ignore critic only information
                if type(s) is RepeatedCustom:
                    s = s.child_space  # embed layer applies to child space
                if type(s) is Box:
                    embs[n] = nn.Linear(s.shape[0], self.emb_dim)
                    if (config.embed_mlp): # Linear -> LayerNorm -> GELU -> Linear
                        embs[n] = nn.Sequential(embs[n], nn.LayerNorm(self.emb_dim, eps=1e-6), nn.GELU(), nn.Linear(self.emb_dim, self.emb_dim))
                elif type(s) is Discrete:
                    embs[n] = nn.Embedding(s.n, self.emb_dim)
                    # By default, nn.Embedding has a much wider weight distribution than Linear.
                    # Hopefully this makes it easier to adapt to. Failing this, we freeze the other weights until a stable embedding is learned.
                    nn.init.uniform_(embs[n].weight, a=-.01, b=.01)
                else:
                    raise Exception("Unsupported observation subspace")
            self.embs = nn.ModuleDict(embs) # Embedding layers are held here
            self.token_offset, n = {}, 0 # Store fixed token IDs, used for seeding dropout
            for k, sp in sorted(self.observation_space.spaces.items()):
                if (k==OPPONENT_OBS):
                    continue # Opponent observations for symmetric value aren't part of normal observations
                self.token_offset[k], n = n, n + getattr(sp, "max_len", 1)
            self.obs_norm = None
            if (config.normalize_observations): # Running normalization of observation attributes
                self.obs_norm = ObsNorm({n: e for n, e in embs.items() if isinstance(e, nn.Linear)})
        except Exception as e:
            print("Exception when building AttentionEncoder:")
            print(e)
            raise e

    def _forward(self, input_dict, **kwargs):
        obs = input_dict[Columns.OBS]
        # The original space we mapped from.
        obs_s = self.observation_space
        embeddings = []
        masks, token_ids = [], []
        cls_indices = []
        keys = [] # Observation keys, in token order
        for i, s in enumerate(obs.keys()):
            if (CRITIC_ONLY in s and (not self.is_critic_encoder) or s==OPPONENT_OBS):
                continue # Ignore critic only information
            if (s == SELF):
                cls_indices.append(i)
            v = obs[s]
            v_s = obs_s[s]
            if (type(v_s) is Discrete):
                v = v.unsqueeze(-1) # Reshape for processing: [batch] -> [batch, 1]
            elif (len(v.shape)==1):
                v = v.unsqueeze(0)  # Add batch dimension: [feature] -> [1, feature]
            if type(v_s) is RepeatedCustom:
                v, mask = v_s.decode_obs(v)
                max_len = int(mask.sum(dim=1).max().item())
                if (max_len==0):    # Skip repeated spaces with no items
                    continue
                v = v[:,:max_len,:] # Improve efficiency for 'sparse' repeated spaces.
                mask = mask[:,:max_len]
            elif type(v_s) is Box:
                mask = torch.ones((v.shape[0], 1)).to(
                    v.device
                ) # Fixed elements are always there
                v = v.unsqueeze(1) # Add sequence length dimension after batch
            elif type(v_s) is Discrete: # nn.Embedding adds the sequence length dimension automatically
                mask = torch.ones((v.shape[0], 1)).to(
                    v.device
                ) # Fixed elements are always there
            if (self.obs_norm is not None):
                v = self.obs_norm(s, v, mask) # Normalize observations
            embedded = self.embs[s](v)
            keys.append(s)
            embeddings.append(embedded)
            masks.append(mask)
            token_ids.append(self.token_offset[s] + torch.arange(mask.shape[1], device=mask.device))
        # All entities have embeddings. Apply masked residual self-attention and then mean-pool.
        x = torch.concatenate(embeddings, dim=1)  # batch_size, seq_len, unit_size
        mask = torch.concatenate(masks, dim=1)  # batch_size, seq_len
        seeds = None if self.is_critic_encoder else input_dict.get(DROPOUT_SEED) # Dropout seeds
        for i in range(self.attn_layers):
            layer = self.mha[0] if self.recursive else self.mha[i]
            x = layer(x, src_key_padding_mask=(1-mask).bool(), seeds=seeds, token_ids=torch.cat(token_ids), layer_idx=i)
        if (self.final_norm is not None):
            x = self.final_norm(x)
        # Masked pooling.
        if (self.pool_operation in [MEAN_POOL, MAX_POOL]):
            mask = mask.unsqueeze(dim=2)
            x = x * mask  # Mask x to exclude nonexistent entries from mean pool op
            if (self.pool_operation == MEAN_POOL):
                x = x.mean(dim=1) * mask.shape[1] / mask.sum(dim=1)  # Adjust mean
            else:
                x = x.max(dim=1).values
        elif (self.pool_operation == CLS_TOKEN): # Use representation of self as a CLS token
            assert len(cls_indices)==1
            x = x[:, cls_indices[0]]
        elif (self.pool_operation == ENTITY_POOL): # [self, opponent, mean and max of each kind of missile, self * opponent, self - opponent]
            tokens = dict(zip(keys, zip(x.split([m.shape[1] for m in masks], dim=1), masks)))
            h_self, h_opp = tokens[SELF][0][:, 0], tokens["opponent"][0][:, 0]
            pooled = []
            for k in ["missiles_friendly", "missiles_hostile"]:
                h, m = tokens.get(k, (torch.zeros_like(h_self[:, None]), torch.zeros_like(mask[:, :1]))) # Pools are zero without missiles
                m = m.unsqueeze(-1)
                n = m.sum(dim=1)
                pooled += [(h * m).sum(dim=1) / n.clamp(min=1), h.masked_fill(m == 0, -1e9).max(dim=1).values * (n > 0)]
            x = torch.cat([h_self, h_opp, *pooled, h_self * h_opp, h_self - h_opp], dim=-1)
        else:
            raise Exception("Invalid pooling operation specified")
        return {ENCODER_OUT: x}


class AttentionEncoderConfig(ModelConfig):
    def __init__(self, observation_space, **kwargs):
        self.observation_space = observation_space
        self.emb_dim = kwargs["model_config_dict"]["attention_emb_dim"]
        self.attn_ff_dim = kwargs["model_config_dict"]["attn_ff_dim"]
        self.full_transformer = kwargs["model_config_dict"].get("full_transformer", False)
        self.gated_transformer = kwargs["model_config_dict"].get("gated_transformer", False)
        self.pre_ln = kwargs["model_config_dict"].get("pre_ln", False)
        self.embed_mlp = kwargs["model_config_dict"].get("embed_mlp", False) # Embed Box observations with a 2-layer MLP
        self.attn_layers = kwargs["model_config_dict"]["attn_layers"]
        self.recursive = kwargs["model_config_dict"].get("recursive", False)
        self.dropout = kwargs["model_config_dict"].get("dropout", 0.1)
        self.pool_operation = kwargs["model_config_dict"].get("pool_operation", MEAN_POOL)
        self.normalize_observations = kwargs["model_config_dict"].get("normalize_observations", False)
        self.output_dims = (self.emb_dim * (8 if self.pool_operation == ENTITY_POOL else 1),)

    def build(self, framework, is_critic=False):
        return AttentionEncoder(self, is_critic)

    def output_dims(self):
        return self.output_dims
        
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

class ResidualMLPHead(nn.Module):
    '''
        An MLP head whose hidden layers (Linear -> LayerNorm -> LeakyReLU) after the first add to their input.
    '''
    def __init__(self, in_dim, hiddens, out_dim):
        super().__init__()
        self.layers = nn.ModuleList(nn.Sequential(nn.Linear(i, o), nn.LayerNorm(o, eps=1e-6), nn.LeakyReLU()) for i, o in zip([in_dim, *hiddens], hiddens))
        self.out = nn.Linear(hiddens[-1], out_dim)
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = layer(x) if (i == 0) else x + layer(x)
        return self.out(x)

class AttentionPPOCatalog(PPOCatalog):
    """
    A special PPO catalog producing an encoder that handles dictionaries of (potentially Repeated) action spaces in the same manner as https://arxiv.org/abs/1909.07528.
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
        ) # Informs the critic encoder that it's the critic encoder.
        # Temporary code to enable use of Leaky ReLU activation functional
        self.override_activation_fn = self._model_config_dict.get('override_activation_fn', False)
        # Temporary code for adding layer normalization to the head. Will remove when fix is added to master branch.
        # https://github.com/ray-project/ray/blob/master/rllib/algorithms/ppo/ppo_catalog.py
        from ray.rllib.core.models.configs import MLPHeadConfig
        self.vf_head_config = MLPHeadConfig(
            input_dims=self.latent_dims,
            hidden_layer_dims=self.pi_and_vf_head_hiddens,
            hidden_layer_activation=self.pi_and_vf_head_activation,
            hidden_layer_use_layernorm=self._model_config_dict.get(
                "head_fcnet_use_layernorm", False
            ),
            output_layer_activation="linear",
            output_layer_dim=1,
        )
        
    @classmethod
    def _get_encoder_config(
        cls,
        observation_space: gym.Space,
        **kwargs,
    ):
        return AttentionEncoderConfig(observation_space, **kwargs)

    def get_action_dist_cls(self, framework: str):
        if (self._model_config_dict.get("joint_actions", False)): # One categorical over all combinations of MultiDiscrete actions
            return TorchJointCategorical.get_partial_dist_cls(space=self.action_space)
        return super().get_action_dist_cls(framework)
        
    # Temporary code for adding layer normalization to the head.
    # https://github.com/ray-project/ray/blob/master/rllib/algorithms/ppo/ppo_catalog.py
    def build_pi_head(self, framework: str):
        from ray.rllib.algorithms.ppo.ppo_catalog import _check_if_diag_gaussian
        from ray.rllib.core.models.configs import (
            FreeLogStdMLPHeadConfig,
            MLPHeadConfig,
        )
        # Get action_distribution_cls to find out about the output dimension for pi_head
        action_distribution_cls = self.get_action_dist_cls(framework=framework)
        if self._model_config_dict["free_log_std"]:
            _check_if_diag_gaussian(
                action_distribution_cls=action_distribution_cls, framework=framework
            )
            is_diag_gaussian = True
        else:
            is_diag_gaussian = _check_if_diag_gaussian(
                action_distribution_cls=action_distribution_cls,
                framework=framework,
                no_error=True,
            )
        required_output_dim = action_distribution_cls.required_input_dim(
            space=self.action_space, model_config=self._model_config_dict
        )
        if (self._model_config_dict.get("residual_pi_head", False)):
            return ResidualMLPHead(self.latent_dims[0], self.pi_and_vf_head_hiddens, required_output_dim)
        # Now that we have the action dist class and number of outputs, we can define
        # our pi-config and build the pi head.
        pi_head_config_class = (
            FreeLogStdMLPHeadConfig
            if self._model_config_dict["free_log_std"]
            else MLPHeadConfig
        )
        self.pi_head_config = pi_head_config_class(
            input_dims=self.latent_dims,
            hidden_layer_dims=self.pi_and_vf_head_hiddens,
            hidden_layer_activation=self.pi_and_vf_head_activation,
            hidden_layer_use_layernorm=self._model_config_dict.get(
                "head_fcnet_use_layernorm", False
            ),
            output_layer_dim=required_output_dim,
            output_layer_activation="linear",
            clip_log_std=is_diag_gaussian,
            log_std_clip_param=self._model_config_dict.get("log_std_clip_param", 20),
        )
        
        pi_head = self.pi_head_config.build(framework=framework)
        # Temporary code until RLlib adds LeakyReLU to its supported activation functions
        if (self.override_activation_fn):
            from ray.rllib.models.utils import get_activation_fn
            old_act_class = get_activation_fn(self.pi_and_vf_head_activation, framework='torch')
            new_layers = []
            for layer in pi_head.net.mlp:
                if isinstance(layer, old_act_class):
                    # Replace with LeakyReLU (adjust negative_slope if desired)
                    new_layers.append(nn.LeakyReLU())
                else:
                    new_layers.append(layer)
            pi_head.net.mlp = nn.Sequential(*new_layers)
        return pi_head
        
    def build_vf_head(self, framework: str):
        # Temporary code until RLlib adds LeakyReLU to its supported activation functions
        from ray.rllib.models.utils import get_activation_fn
        vf_head = self.vf_head_config.build(framework=framework)
        if (self.override_activation_fn):
            old_act_class = get_activation_fn(self.pi_and_vf_head_activation, framework='torch')
            new_layers = []
            for layer in vf_head.net.mlp:
                if isinstance(layer, old_act_class):
                    # Replace with LeakyReLU (adjust negative_slope if desired)
                    new_layers.append(nn.LeakyReLU())
                else:
                    new_layers.append(layer)
            vf_head.net.mlp = nn.Sequential(*new_layers)
        return vf_head 