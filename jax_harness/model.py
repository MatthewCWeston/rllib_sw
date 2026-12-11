"""
Actor and critic networks (Flax). `export_rllib.py` converts the actor to `classes/attention_encoder.py`.

Both are entity Transformers over 14 tokens (self, opponent, 6 friendly and 6 hostile missile slots), built from the
physics features of `environments/physics_features.py`: per-entity 2-layer MLP embeddings, Pre-LN blocks, a final
LayerNorm, and an entity readout [h_self, h_opp, mean/max of friendly and of hostile missiles, h_self * h_opp,
h_self - h_opp]. The actor (SwiGLU FFN) outputs logits over the 24 joint actions (thrust x turn x shoot x hyperspace).

The league's shared critic (GELU FFN) predicts the discounted outcome distribution p = [p_W, p_D, p_L, p_disc] on the
3-simplex: a learner with draw reward r_d and step cost c reads its value as V = w . p, w = [1, r_d, -1, -c/(1-gamma)],
so differently shaped learners share one critic. It sees privileged inputs (the opponent's `self` features, the
episode time fraction, and bounded embeddings of both players' agent IDs), and averaging its logits over both players'
perspectives, z = 0.5 * (z(s, o) + Pi z(o, s)) with Pi swapping win and loss, makes it exactly zero-sum.
Red-team exploiters (`redteam.py`) use a single-pass scalar critic instead.
"""
from dataclasses import dataclass
import math
from typing import NamedTuple, Optional, Union

import flax.linen as nn
import jax
import jax.numpy as jnp

from environments.physics_features import physics_features
from jax_harness.env import EnvObs

# Joint action index a = 12 * thrust + 4 * turn + 2 * shoot + hyperspace
_JOINT24_TO_MD = jnp.array(
    [[th, tu, sh, hs] for th in range(2) for tu in range(3) for sh in range(2) for hs in range(2)],
    dtype=jnp.int32,
)


@dataclass(frozen=True)
class ArchConfig:
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ff_dim: int = 512
    head_hidden: int = 256
    critic_layers: int = 2
    critic_ff_dim: int = 384
    critic_head: str = "simplex4"  # "simplex4" (league's shared critic) or "scalar" (red-team exploiters)
    max_opponents: int = 200       # Rows of the critic's agent-ID embedding


class ExtractedObs(NamedTuple):
    s_feat: jnp.ndarray   # (B, 31)
    o_feat: jnp.ndarray   # (B, 42)
    mf_feat: jnp.ndarray  # (B, M, 19)
    mf_mask: jnp.ndarray  # (B, M)
    mh_feat: jnp.ndarray  # (B, M, 19)
    mh_mask: jnp.ndarray  # (B, M)


def extract_obs_features(obs: EnvObs) -> ExtractedObs:
    s_feat, o_feat, mf_feat, mh_feat = physics_features(
        obs.self_obs, obs.opp_obs, obs.mf_obs, obs.mh_obs, obs.mf_mask, obs.mh_mask, xp=jnp
    )
    return ExtractedObs(s_feat, o_feat, mf_feat, obs.mf_mask, mh_feat, obs.mh_mask)


def _ortho(scale: float):
    return nn.initializers.orthogonal(scale)


class PreLNTransformerBlock(nn.Module):
    d_model: int
    num_heads: int
    ff_dim: int
    ff_type: str  # "swiglu" (actor) or "gelu" (critic)

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H
        dt = jnp.bfloat16

        h = nn.LayerNorm(dtype=jnp.float32)(x.astype(jnp.float32)).astype(dt)
        qkv = nn.Dense(3 * D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h)
        q, k, v = qkv.astype(jnp.float32).reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)  # each (B, H, L, hd)
        # Attention in float32 as elementwise products and sums: for 14 tokens this beats matmuls, and it stays
        # exact on TPUs, where float32 matmuls default to bfloat16 passes.
        scores = jnp.sum(q[:, :, :, None, :] * k[:, :, None, :, :], axis=-1) * (1.0 / math.sqrt(hd))
        scores = jnp.where((mask < 0.5)[:, None, None, :], -1e30, scores)
        attn = jax.nn.softmax(scores, axis=-1)
        out = jnp.sum(attn[:, :, :, :, None] * v[:, :, None, :, :], axis=3).astype(dt)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        out = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(out).astype(jnp.float32)
        x = x + out

        h2 = nn.LayerNorm(dtype=jnp.float32)(x).astype(dt)
        if self.ff_type == "swiglu":
            gu = nn.Dense(2 * self.ff_dim, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="ff_gu")(h2)
            g, u = jnp.split(gu.astype(jnp.float32), 2, axis=-1)
            act = (jax.nn.silu(g) * u).astype(dt)
            h2 = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="ff_out")(act).astype(jnp.float32)
        else:
            h2 = nn.Dense(self.ff_dim, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)))(h2)
            h2 = jax.nn.gelu(h2.astype(jnp.float32), approximate=False).astype(dt)
            h2 = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h2).astype(jnp.float32)
        return x + h2


class EntityEncoder(nn.Module):
    cfg: ArchConfig
    is_critic: bool = False

    @nn.compact
    def __call__(
        self,
        obs: Union[EnvObs, ExtractedObs],
        opp_ego_s_feat: Optional[jnp.ndarray] = None,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        if not isinstance(obs, ExtractedObs):
            obs = extract_obs_features(obs)
        B = obs.s_feat.shape[0]
        M = obs.mf_feat.shape[1]
        D = self.cfg.d_model
        dt = jnp.bfloat16

        def embed_mlp(z, name):
            z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name=f"{name}_l1")(z.astype(dt))
            z = nn.LayerNorm(dtype=jnp.float32, name=f"{name}_ln")(z.astype(jnp.float32))
            z = jax.nn.gelu(z, approximate=False).astype(dt)
            z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name=f"{name}_l2")(z).astype(jnp.float32)
            return z

        e_s = embed_mlp(obs.s_feat, "emb_self")[:, None, :]
        e_o = embed_mlp(obs.o_feat, "emb_opp")[:, None, :]
        e_mf = embed_mlp(obs.mf_feat, "emb_mf")
        e_mh = embed_mlp(obs.mh_feat, "emb_mh")

        # Critic-only privileged context, added to the self/opponent tokens and to the readout
        extra_readout = []
        if opp_ego_s_feat is not None:
            e_opp_priv = embed_mlp(opp_ego_s_feat, "emb_opp_priv")
            e_o = e_o + e_opp_priv[:, None, :]
            extra_readout.append(e_opp_priv)
        if time_frac is not None:
            t_in = jnp.stack([time_frac, 1.0 - time_frac, jnp.sin(time_frac * math.pi)], axis=-1)
            e_t = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="emb_time")(t_in.astype(dt)).astype(jnp.float32)
            e_s = e_s + e_t[:, None, :]
            e_o = e_o + e_t[:, None, :]
            extra_readout.append(e_t)
        if opp_id is not None:
            agent_id_emb = nn.Embed(self.cfg.max_opponents, D, embedding_init=nn.initializers.normal(0.05), name="emb_agent_id")
            e_oid = 0.25 * jnp.tanh(agent_id_emb(opp_id))
            e_sid = 0.25 * jnp.tanh(agent_id_emb(self_id))
            e_o = e_o + e_oid[:, None, :]
            e_s = e_s + e_sid[:, None, :]
            extra_readout.extend([e_oid, e_sid])

        x = jnp.concatenate([e_s, e_o, e_mf, e_mh], axis=1)
        mask = jnp.concatenate([jnp.ones((B, 2), dtype=jnp.float32), obs.mf_mask, obs.mh_mask], axis=1)
        n_layers = self.cfg.critic_layers if self.is_critic else self.cfg.num_layers
        ff_dim = self.cfg.critic_ff_dim if self.is_critic else self.cfg.ff_dim
        ff_type = "gelu" if self.is_critic else "swiglu"
        for i in range(n_layers):
            x = PreLNTransformerBlock(D, self.cfg.num_heads, ff_dim, ff_type, name=f"block_{i}")(x, mask)
        x = nn.LayerNorm(dtype=jnp.float32, name="final_ln")(x)

        h_self = x[:, 0, :]
        h_opp = x[:, 1, :]
        h_mf = x[:, 2:2 + M, :]
        h_mh = x[:, 2 + M:2 + 2 * M, :]
        mf_m = obs.mf_mask[:, :, None]
        mh_m = obs.mh_mask[:, :, None]
        mf_cnt = jnp.sum(mf_m, axis=1)
        mh_cnt = jnp.sum(mh_m, axis=1)
        mf_mean = jnp.sum(h_mf * mf_m, axis=1) / jnp.maximum(mf_cnt, 1.0)
        mh_mean = jnp.sum(h_mh * mh_m, axis=1) / jnp.maximum(mh_cnt, 1.0)
        mf_max = jnp.max(jnp.where(mf_m > 0.5, h_mf, -1e9), axis=1) * (mf_cnt > 0.5).astype(jnp.float32)
        mh_max = jnp.max(jnp.where(mh_m > 0.5, h_mh, -1e9), axis=1) * (mh_cnt > 0.5).astype(jnp.float32)
        parts = [h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max, h_self * h_opp, h_self - h_opp]
        return jnp.concatenate(parts + extra_readout, axis=-1)


def _residual_head(z: jnp.ndarray, hidden: int) -> jnp.ndarray:
    """fc0 -> LN -> LeakyReLU, plus a residual fc1 -> LN -> LeakyReLU branch (must run inside a compact module)."""
    dt = jnp.bfloat16
    h = nn.Dense(hidden, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc0")(z.astype(dt)).astype(jnp.float32)
    h = nn.LayerNorm(dtype=jnp.float32, name="ln0")(h)
    h = jax.nn.leaky_relu(h, 0.01)
    h2 = nn.Dense(hidden, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc1")(h.astype(dt)).astype(jnp.float32)
    h2 = nn.LayerNorm(dtype=jnp.float32, name="ln1")(h2)
    h2 = jax.nn.leaky_relu(h2, 0.01)
    return h + h2


class SpaceWarActor(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(self, obs: Union[EnvObs, ExtractedObs]) -> jnp.ndarray:
        z = EntityEncoder(self.cfg, is_critic=False, name="encoder")(obs)
        h = _residual_head(z, self.cfg.head_hidden)
        return nn.Dense(24, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(0.01), name="logits")(h)


class SpaceWarCriticBase(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(self, obs, opp_ego_s_feat=None, time_frac=None, self_id=None, opp_id=None) -> jnp.ndarray:
        z = EntityEncoder(self.cfg, is_critic=True, name="encoder")(
            obs, opp_ego_s_feat=opp_ego_s_feat, time_frac=time_frac, self_id=self_id, opp_id=opp_id
        )
        h = _residual_head(z, self.cfg.head_hidden)
        if self.cfg.critic_head == "simplex4":
            return nn.Dense(4, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(0.1), name="vf_logits")(h)
        return nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="vf_out")(h).squeeze(-1)


_PI_SWAP_IDX = jnp.array([2, 1, 0, 3], dtype=jnp.int32)


def permute_simplex4(x: jnp.ndarray) -> jnp.ndarray:
    """Player-swap permutation Pi on Delta^3: swaps Win(0) <-> Loss(2), preserves Draw(1) & Disc(3)."""
    return x[..., _PI_SWAP_IDX]


def simplex4_reward_weights(draw_reward, step_cost, gamma: float) -> jnp.ndarray:
    """Constant weight vector w = [+1, r_draw, -1, -step_cost/(1-gamma)] s.t. V_w(s) = w . p(s)."""
    inv_one_minus_gamma = 1.0 / max(1.0 - float(gamma), 1e-8)
    return jnp.stack([
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(draw_reward, dtype=jnp.float32),
        jnp.asarray(-1.0, dtype=jnp.float32),
        -jnp.asarray(step_cost, dtype=jnp.float32) * inv_one_minus_gamma,
    ], axis=-1)


def simplex4_td_lambda(raw_rew_b, done_b, probs_b, last_probs, gamma: float, gae_lambda: float) -> jnp.ndarray:
    """
    TD(lambda) targets on Delta^3 from unshaped rewards: raw_rew_b, done_b (T, B); probs_b (T, B, 4); last_probs (B, 4).
    A finished step's target is its one-hot outcome [W, D, L, 0]; otherwise gamma * mix(next) + [0, 0, 0, 1 - gamma],
    the last entry accumulating the discount mass that step costs are charged against. For any
    w = simplex4_reward_weights(r_draw, c_step, gamma), (targets - probs_b) . w is exactly scalar GAE(gamma, lambda)
    for rewards shaped with that draw reward and step cost.
    """
    disc_vec = jnp.array([0.0, 0.0, 0.0, 1.0 - gamma], dtype=jnp.float32)
    is_w = (raw_rew_b > 0.5).astype(jnp.float32)
    is_l = (raw_rew_b < -0.5).astype(jnp.float32)
    is_d = 1.0 - is_w - is_l
    term_p_b = jnp.stack([is_w, is_d, is_l, jnp.zeros_like(is_w)], axis=-1)

    def scan_fn(carry, inp):
        next_p, next_ret = carry
        tp, cur_p, d = inp
        d_ = d[..., None]
        mix_next = (1.0 - gae_lambda) * next_p + gae_lambda * next_ret
        nonterm_ret = gamma * mix_next + disc_vec
        ret = d_ * tp + (1.0 - d_) * nonterm_ret
        return (cur_p, ret), ret

    _, ret_probs_b = jax.lax.scan(scan_fn, (last_probs, last_probs), (term_p_b, probs_b, done_b), reverse=True)
    return ret_probs_b


def simplex4_cross_entropy_loss(logits: jnp.ndarray, target_probs: jnp.ndarray) -> jnp.ndarray:
    log_p = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.sum(jax.lax.stop_gradient(target_probs) * log_p, axis=-1))


class SpaceWarCritic(nn.Module):
    """simplex4: `(obs_self, obs_opp, time_frac, self_id, opp_id)` -> outcome probabilities (or logits) for self.
    scalar: `(obs_self, time_frac=...)` -> value."""
    cfg: ArchConfig

    @nn.compact
    def __call__(self, obs_self, obs_opp=None, time_frac=None, self_id=None, opp_id=None, return_logits: bool = False):
        base = SpaceWarCriticBase(self.cfg, name="base")
        if self.cfg.critic_head == "scalar":
            return base(obs_self, time_frac=time_frac)
        in_0 = obs_self if isinstance(obs_self, ExtractedObs) else extract_obs_features(obs_self)
        in_1 = obs_opp if isinstance(obs_opp, ExtractedObs) else extract_obs_features(obs_opp)
        B = in_0.s_feat.shape[0]
        # Both perspectives in one pass: rows [:B] see (self, opp), rows [B:] see (opp, self)
        z_both = base(
            jax.tree.map(lambda a, b: jnp.concatenate([a, b], axis=0), in_0, in_1),
            opp_ego_s_feat=jnp.concatenate([in_1.s_feat, in_0.s_feat], axis=0),
            time_frac=jnp.concatenate([time_frac, time_frac], axis=0),
            self_id=jnp.concatenate([self_id, opp_id], axis=0),
            opp_id=jnp.concatenate([opp_id, self_id], axis=0),
        )
        z_sym = 0.5 * (z_both[:B] + permute_simplex4(z_both[B:]))
        return z_sym if return_logits else jax.nn.softmax(z_sym, axis=-1)


def init_critic_id_row(critic_params: dict, target_id: int, source_id: int) -> dict:
    """Copy the critic's agent-ID embedding row `source_id` into `target_id` (a new snapshot or reset learner
    inherits its parent's identity)."""
    enc = dict(critic_params["params"]["base"]["encoder"])
    emb_table = enc["emb_agent_id"]["embedding"]
    enc["emb_agent_id"] = {"embedding": emb_table.at[target_id].set(emb_table[source_id])}
    p = dict(critic_params)
    p["params"] = dict(p["params"])
    p["params"]["base"] = dict(p["params"]["base"])
    p["params"]["base"]["encoder"] = enc
    return p


def sample_action_and_logp(logits: jnp.ndarray, rng: jnp.ndarray):
    """Sample joint actions: returns (MultiDiscrete actions (..., 4), joint index, log-prob)."""
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    a_idx = jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)
    logp = jnp.take_along_axis(log_probs, a_idx[..., None], axis=-1).squeeze(-1)
    return _JOINT24_TO_MD[a_idx], a_idx, logp


def action_logp_and_entropy(logits: jnp.ndarray, a_idx: jnp.ndarray):
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    probs = jnp.exp(log_probs)
    logp = jnp.take_along_axis(log_probs, a_idx[..., None], axis=-1).squeeze(-1)
    entropy = -jnp.sum(probs * log_probs, axis=-1)
    return logp, entropy
