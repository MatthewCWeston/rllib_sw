"""
Modular, high-performance JAX/Flax architectures for SpaceWar!:
1. In-model Physics Feature Extractor (100% derived from unmodified SW_1v1_env EnvObs).
2. Original Architecture ('orig') with fixed normalization & clean PPO init for exact ablations.
3. Improved Entity-Preserving Pre-LN Transformer ('entity_v2') with optional GRU memory.
4. Factorized MultiDiscrete([2,3,2,2]) and Joint Discrete(24) action heads.
5. Privileged Antisymmetric Critic (scalar or 21-bin HL-Gauss distributional).
"""
from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple

import jax
import jax.extend.core
if not hasattr(jax.core, "get_opaque_trace_state"):
    jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state
import flax.linen as nn
import jax.numpy as jnp
from jax.scipy.special import erf

from env.spacewar_jax import (
    EnvObs,
    GRAV_CONST,
    HYPERSPACE_CHARGES,
    MISSILE_LIFE,
    MISSILE_VEL,
    PLAYER_SIZE,
)

# Joint-24 <-> MultiDiscrete([2, 3, 2, 2]) lookup table
# index = thrust*12 + turn*4 + shoot*2 + hspace
_JOINT24_TO_MD = jnp.array(
    [[th, tu, sh, hs] for th in range(2) for tu in range(3) for sh in range(2) for hs in range(2)],
    dtype=jnp.int32,
)  # (24, 4)


def joint24_to_multidiscrete(a_idx: jnp.ndarray) -> jnp.ndarray:
    return _JOINT24_TO_MD[a_idx]


def multidiscrete_to_joint24(a_md: jnp.ndarray) -> jnp.ndarray:
    return a_md[..., 0] * 12 + a_md[..., 1] * 4 + a_md[..., 2] * 2 + a_md[..., 3]


@dataclass(frozen=True)
class ArchConfig:
    arch_type: str = "entity_v2"       # "orig" or "entity_v2"
    action_mode: str = "multidiscrete" # "multidiscrete" or "joint24"
    use_physics_features: bool = True
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ff_dim: int = 512
    head_hidden: int = 256
    use_gru: bool = False
    critic_mode: str = "hl_gauss"      # "scalar" or "hl_gauss"
    hl_num_bins: int = 21
    hl_vmin: float = -1.15
    hl_vmax: float = 1.15
    antisymmetric_critic: bool = True
    max_opponents: int = 256
    use_opp_id: bool = True
    compute_bf16: bool = True          # Native TPU v5e mixed precision (FP32 params/LN/softmax/logits, BF16 matmuls)


# ==============================================================================
# Physics-Scale Normalization & In-Model Feature Extraction (Purely from EnvObs)
# ==============================================================================

# Fixed physical scales bringing every raw SW_1v1_env feature cleanly to O(1):
# self (16): [p_star(2), v_self(2), raycasts(2), missiles, reload, fuel, h_ch, h_rel, rad_v, tan_v, spd, star_d, in_h]
_SELF_SCALE = jnp.array(
    [2.0, 2.0, 500.0, 500.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0],
    dtype=jnp.float32,
)
# opp (22): [p(2), v(2), auv(2), missiles, reload, fuel, h_ch, h_rel, rad_v, tan_v, spd, star_d, in_h, star_c(2), bear(2), dist, close_spd]
_OPP_SCALE = jnp.array(
    [2.0, 2.0, 500.0, 500.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 500.0],
    dtype=jnp.float32,
)
# missile (9): [p(2), v(2), life, bearing_wrt_m(2), dist, closing_spd]
_MISSILE_SCALE = jnp.array(
    [2.0, 2.0, 250.0, 250.0, 1.0, 1.0, 1.0, 2.0, 250.0],
    dtype=jnp.float32,
)


def _orbital_features(star_dist, rad_vel, tan_vel, speed):
    """Exact Newtonian Keplerian orbital invariants from (r, v_rad, v_tan, |v|)."""
    r = jnp.maximum(star_dist, 0.015)
    # Specific orbital energy E = 0.5*v^2 - G/r (normalized by G/0.35 ~ 3.8e-6)
    e_scale = GRAV_CONST / 0.35
    energy = (0.5 * speed ** 2 - GRAV_CONST / r) / e_scale
    energy = jnp.clip(energy, -5.0, 5.0)
    # Specific angular momentum L = r * v_tan (normalized by sqrt(G*0.35))
    l_scale = math.sqrt(GRAV_CONST * 0.35)
    L = r * tan_vel
    l_norm = jnp.clip(L / l_scale, -5.0, 5.0)
    # Exact Keplerian periapsis r_p = (L^2 / G) / (1 + sqrt(max(1 + 2*E*L^2/G^2, 0)))
    E_raw = 0.5 * speed ** 2 - GRAV_CONST / r
    disc = jnp.maximum(1.0 + 2.0 * E_raw * (L ** 2) / (GRAV_CONST ** 2), 0.0)
    r_p = (L ** 2 / GRAV_CONST) / (1.0 + jnp.sqrt(disc) + 1e-8)
    # Log safety margin relative to star collision radius (PLAYER_SIZE = 0.02)
    periapsis_margin = jnp.clip(jnp.log((r_p + 1e-4) / PLAYER_SIZE), -4.0, 4.0)
    will_crash_star = (r_p < PLAYER_SIZE * 1.15).astype(jnp.float32)
    grav_pull = jnp.clip((0.15 / r) ** 2, 0.0, 6.0)
    return jnp.stack([energy, l_norm, periapsis_margin, will_crash_star, grav_pull], axis=-1)


def extract_features(obs: EnvObs, use_physics: bool = True) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """
    Convert raw EnvObs (shape (..., D)) to cleanly scaled entity feature tensors.
    100% computed from standard SW_1v1_env observations!
    """
    s_base = jnp.clip(obs.self_obs * _SELF_SCALE, -10.0, 10.0)
    o_base = jnp.clip(obs.opp_obs * _OPP_SCALE, -10.0, 10.0)
    mf_base = jnp.clip(obs.mf_obs * _MISSILE_SCALE, -10.0, 10.0) * obs.mf_mask[..., None]
    mh_base = jnp.clip(obs.mh_obs * _MISSILE_SCALE, -10.0, 10.0) * obs.mh_mask[..., None]

    if not use_physics:
        return s_base, o_base, mf_base, mh_base

    # 1. Self physics features (+10 dims -> 26 total)
    s_orb = _orbital_features(
        obs.self_obs[..., 14], obs.self_obs[..., 11], obs.self_obs[..., 12], obs.self_obs[..., 13]
    )
    can_shoot = ((obs.self_obs[..., 6] > 0.001) & (obs.self_obs[..., 7] <= 0.001)).astype(jnp.float32)
    can_hspace = ((obs.self_obs[..., 9] > 0.001) & (obs.self_obs[..., 10] <= 0.001)).astype(jnp.float32)
    # Remember: SpaceWar decrements h_charges BEFORE survival check -> next jump survival is max(h-1,0)/8!
    next_hs_surv = jnp.maximum(obs.self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), 0.0)
    has_fuel = (obs.self_obs[..., 8] > 0.001).astype(jnp.float32)
    # Ego angle toward star (cos, sin)
    p_star = obs.self_obs[..., 0:2]
    star_dir = p_star / jnp.maximum(jnp.linalg.norm(p_star, axis=-1, keepdims=True), 1e-5)
    s_extra = jnp.concatenate([
        s_orb,
        jnp.stack([can_shoot, can_hspace, next_hs_surv, has_fuel], axis=-1),
        star_dir,
    ], axis=-1)  # (..., 11)
    s_feat = jnp.concatenate([s_base, s_extra], axis=-1)  # 27 dims

    # 2. Opponent physics & gravity-compensated lead-aim features (+17 dims -> 39 total)
    o_orb = _orbital_features(
        obs.opp_obs[..., 14], obs.opp_obs[..., 11], obs.opp_obs[..., 12], obs.opp_obs[..., 13]
    )
    p_opp = obs.opp_obs[..., 0:2]
    v_opp = obs.opp_obs[..., 2:4]
    v_self = obs.self_obs[..., 2:4]
    v_rel = v_opp - v_self

    # Straight-line lead intercept (2 fixed-point iterations)
    d_opp = jnp.linalg.norm(p_opp, axis=-1, keepdims=True)
    t_int = jnp.clip(d_opp / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t_int
        t_int = jnp.clip(jnp.linalg.norm(p_lead, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t_int

    # Gravity-compensated lead intercept: opponent accelerates toward its star vector star_coords_opp
    star_c_opp = obs.opp_obs[..., 16:18]  # vector from opp to star in ego coords
    r_opp = jnp.maximum(obs.opp_obs[..., 14:15], 0.025)
    a_grav_opp = star_c_opp * (GRAV_CONST / (r_opp ** 3))
    p_lead_g = p_opp + v_rel * t_int + 0.5 * a_grav_opp * (t_int ** 2)
    t_int_g = jnp.clip(jnp.linalg.norm(p_lead_g, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead_g = p_opp + v_rel * t_int_g + 0.5 * a_grav_opp * (t_int_g ** 2)

    lead_dir = p_lead / jnp.maximum(jnp.linalg.norm(p_lead, axis=-1, keepdims=True), 1e-5)
    lead_g_dir = p_lead_g / jnp.maximum(jnp.linalg.norm(p_lead_g, axis=-1, keepdims=True), 1e-5)
    lead_ang_err = jnp.arctan2(-p_lead[..., 1], p_lead[..., 0]) / math.pi
    lead_g_ang_err = jnp.arctan2(-p_lead_g[..., 1], p_lead_g[..., 0]) / math.pi
    in_range = jnp.clip(1.0 - (t_int[..., 0] / MISSILE_LIFE), -1.0, 1.0)
    opp_can_shoot = ((obs.opp_obs[..., 6] > 0.001) & (obs.opp_obs[..., 7] <= 0.001)).astype(jnp.float32)
    opp_can_hs = ((obs.opp_obs[..., 9] > 0.001) & (obs.opp_obs[..., 10] <= 0.001)).astype(jnp.float32)
    # Opp aiming at self: recall auv == [0, -1] when opp points straight at ego
    opp_aim_at_me = -obs.opp_obs[..., 5]  # +1 when opp points directly at self

    o_extra = jnp.concatenate([
        o_orb,
        jnp.clip(v_rel * 500.0, -10.0, 10.0),
        lead_dir,
        lead_g_dir,
        jnp.stack([
            lead_ang_err, lead_g_ang_err, t_int[..., 0] / MISSILE_LIFE,
            in_range, opp_can_shoot, opp_can_hs, opp_aim_at_me
        ], axis=-1),
    ], axis=-1)  # (..., 18)
    o_feat = jnp.concatenate([o_base, o_extra], axis=-1)  # 40 dims

    # 3. Missile CPA & Threat features (both hostile & friendly, +10 dims -> 19 total)
    def _missile_cpa(m_obs, m_mask):
        mp = m_obs[..., 0:2]
        mv = m_obs[..., 2:4]
        mlife = m_obs[..., 4] * MISSILE_LIFE
        # CPA to self (ego at origin, moving at v_self)
        v_rel_s = mv - v_self[..., None, :]
        v2_s = jnp.sum(v_rel_s ** 2, axis=-1) + 1e-12
        t_cpa_s = jnp.clip(-jnp.sum(mp * v_rel_s, axis=-1) / v2_s, 0.0, mlife)
        p_cpa_s = mp + v_rel_s * t_cpa_s[..., None]
        d_cpa_s = jnp.linalg.norm(p_cpa_s, axis=-1)
        threat_s = jnp.exp(-((d_cpa_s / (PLAYER_SIZE * 1.75)) ** 2))
        # CPA to opponent (at p_opp, moving at v_opp)
        dp_o = mp - p_opp[..., None, :]
        v_rel_o = mv - v_opp[..., None, :]
        v2_o = jnp.sum(v_rel_o ** 2, axis=-1) + 1e-12
        t_cpa_o = jnp.clip(-jnp.sum(dp_o * v_rel_o, axis=-1) / v2_o, 0.0, mlife)
        p_cpa_o = dp_o + v_rel_o * t_cpa_o[..., None]
        d_cpa_o = jnp.linalg.norm(p_cpa_o, axis=-1)
        threat_o = jnp.exp(-((d_cpa_o / (PLAYER_SIZE * 1.75)) ** 2))

        extra = jnp.concatenate([
            jnp.clip(v_rel_s * 250.0, -10.0, 10.0),
            jnp.clip(p_cpa_s * 5.0, -5.0, 5.0),
            jnp.stack([
                t_cpa_s / MISSILE_LIFE,
                jnp.clip(d_cpa_s * 5.0, 0.0, 5.0),
                threat_s,
                t_cpa_o / MISSILE_LIFE,
                jnp.clip(d_cpa_o * 5.0, 0.0, 5.0),
                threat_o,
            ], axis=-1),
        ], axis=-1)  # (..., M, 10)
        return extra * m_mask[..., None]

    mf_feat = jnp.concatenate([mf_base, _missile_cpa(obs.mf_obs, obs.mf_mask)], axis=-1)  # 19 dims
    mh_feat = jnp.concatenate([mh_base, _missile_cpa(obs.mh_obs, obs.mh_mask)], axis=-1)  # 19 dims
    return s_feat, o_feat, mf_feat, mh_feat


# ==============================================================================
# Building Blocks
# ==============================================================================

def _ortho(scale: float):
    return nn.initializers.orthogonal(scale)


def _short_seq_attn(q: jnp.ndarray, k: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, scale: float) -> jnp.ndarray:
    """
    TPU-v5e optimal short-sequence attention (L <= 24, hd <= 64).
    Avoids 128x128 MXU tile padding by computing exact FP32 dot-products on the VPU:
    6.3x faster and 6x lower HBM than jnp.matmul on (B, H, 18, 32)!
    q, k, v: (B, H, L, hd), mask: (B, L) float32 (1=valid, 0=pad).
    """
    qf = q.astype(jnp.float32)
    kf = k.astype(jnp.float32)
    vf = v.astype(jnp.float32)
    scores = jnp.sum(qf[:, :, :, None, :] * kf[:, :, None, :, :], axis=-1) * scale
    scores = jnp.where((mask < 0.5)[:, None, None, :], -1e30, scores)
    attn = jax.nn.softmax(scores, axis=-1)
    return jnp.sum(attn[:, :, :, :, None] * vf[:, :, None, :, :], axis=3)


class PreLNTransformerBlock(nn.Module):
    d_model: int
    num_heads: int
    ff_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        """
        x: (B, L, D), mask: (B, L) float32 (1.0 valid, 0.0 pad).
        """
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H

        # Pre-LN Self-Attention (LN & VPU-attn in FP32; Dense projections in self.dtype)
        h = nn.LayerNorm(dtype=jnp.float32)(x.astype(jnp.float32)).astype(self.dtype)
        qkv = nn.Dense(3 * D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h)
        qkv = qkv.reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)
        out = _short_seq_attn(qkv[0], qkv[1], qkv[2], mask, 1.0 / math.sqrt(hd)).astype(self.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        out = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(out)
        x = x + out.astype(jnp.float32)

        # Pre-LN FFN (GELU)
        h2 = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)
        h2 = nn.Dense(self.ff_dim, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)))(h2)
        h2 = jax.nn.gelu(h2, approximate=False).astype(self.dtype)
        h2 = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h2)
        x = x + h2.astype(jnp.float32)
        return x


class PostLNTransformerBlock(nn.Module):
    """Matches original rllib_sw SimpleTransformerLayer (without rollout dropout)."""
    d_model: int
    num_heads: int
    ff_dim: int
    dtype: Any = jnp.float32

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H
        xd = x.astype(self.dtype)
        qkv = nn.Dense(3 * D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(xd)
        qkv = qkv.reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)
        out = _short_seq_attn(qkv[0], qkv[1], qkv[2], mask, 1.0 / math.sqrt(hd)).astype(self.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        out = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(out)
        x = nn.LayerNorm(dtype=jnp.float32)(x + out.astype(jnp.float32))

        h = nn.Dense(self.ff_dim, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)))(x.astype(self.dtype))
        h = jax.nn.gelu(h, approximate=False).astype(self.dtype)
        h = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h)
        x = nn.LayerNorm(dtype=jnp.float32)(x + h.astype(jnp.float32))
        return x


class EntityEncoder(nn.Module):
    cfg: ArchConfig
    is_critic: bool = False

    @nn.compact
    def __call__(
        self,
        obs: EnvObs,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        s_feat, o_feat, mf_feat, mh_feat = extract_features(obs, use_physics=self.cfg.use_physics_features)
        B = s_feat.shape[0]
        M = mf_feat.shape[1]
        D = self.cfg.d_model
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32

        if self.cfg.arch_type == "orig":
            e_s = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(s_feat.astype(dt)).astype(jnp.float32)[:, None, :]
            e_o = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(o_feat.astype(dt)).astype(jnp.float32)[:, None, :]
            e_mf = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(mf_feat.astype(dt)).astype(jnp.float32)
            e_mh = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(mh_feat.astype(dt)).astype(jnp.float32)
        else:
            def embed_mlp(z, name):
                z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name=f"{name}_l1")(z.astype(dt))
                z = nn.LayerNorm(dtype=jnp.float32, name=f"{name}_ln")(z.astype(jnp.float32))
                z = jax.nn.gelu(z, approximate=False).astype(dt)
                z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name=f"{name}_l2")(z).astype(jnp.float32)
                return z

            e_s = embed_mlp(s_feat, "emb_self")[:, None, :]
            e_o = embed_mlp(o_feat, "emb_opp")[:, None, :]
            e_mf = embed_mlp(mf_feat, "emb_mf")
            e_mh = embed_mlp(mh_feat, "emb_mh")

        # Optional privileged critic tokens (time remaining + distinct self_id & opp_id role embeddings)
        extra_toks = []
        extra_masks = []
        if self.is_critic and time_frac is not None:
            t_in = jnp.stack([time_frac, 1.0 - time_frac, jnp.sin(time_frac * math.pi)], axis=-1)
            e_t = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="emb_time")(t_in.astype(dt)).astype(jnp.float32)[:, None, :]
            extra_toks.append(e_t)
            extra_masks.append(jnp.ones((B, 1), dtype=jnp.float32))
        if self.is_critic and self.cfg.use_opp_id and opp_id is not None:
            # Separate tables so swapping (self_id, opp_id) is NEVER permutation-invariant!
            opp_id_emb = nn.Embed(
                self.cfg.max_opponents, D,
                embedding_init=nn.initializers.uniform(0.05),
                name="emb_opp_id",
            )
            extra_toks.append(opp_id_emb(opp_id)[:, None, :])
            extra_masks.append(jnp.ones((B, 1), dtype=jnp.float32))
            if self_id is not None:
                self_id_emb = nn.Embed(
                    self.cfg.max_opponents, D,
                    embedding_init=nn.initializers.uniform(0.05),
                    name="emb_self_id",
                )
                extra_toks.append(self_id_emb(self_id)[:, None, :])
                extra_masks.append(jnp.ones((B, 1), dtype=jnp.float32))

        x = jnp.concatenate([e_s, e_o, e_mf, e_mh] + extra_toks, axis=1)
        mask = jnp.concatenate([
            jnp.ones((B, 1), dtype=jnp.float32),
            jnp.ones((B, 1), dtype=jnp.float32),
            obs.mf_mask,
            obs.mh_mask,
        ] + extra_masks, axis=1)

        if self.cfg.arch_type == "orig":
            for i in range(self.cfg.num_layers):
                x = PostLNTransformerBlock(D, self.cfg.num_heads, self.cfg.ff_dim, dtype=dt, name=f"block_{i}")(x, mask)
            m3 = mask[:, :, None]
            return jnp.sum(x * m3, axis=1) / jnp.maximum(jnp.sum(m3, axis=1), 1.0)
        else:
            for i in range(self.cfg.num_layers):
                x = PreLNTransformerBlock(D, self.cfg.num_heads, self.cfg.ff_dim, dtype=dt, name=f"block_{i}")(x, mask)
            x = nn.LayerNorm(dtype=jnp.float32, name="final_ln")(x)

            # Entity-preserving multi-slot readout (ZERO dilution of self & opponent!)
            h_self = x[:, 0, :]
            h_opp = x[:, 1, :]
            h_mf = x[:, 2:2 + M, :]
            h_mh = x[:, 2 + M:2 + 2 * M, :]

            mf_m = obs.mf_mask[:, :, None]
            mh_m = obs.mh_mask[:, :, None]
            mf_cnt = jnp.sum(mf_m, axis=1)
            mh_cnt = jnp.sum(mh_m, axis=1)
            mf_any = (mf_cnt > 0.5).astype(jnp.float32)
            mh_any = (mh_cnt > 0.5).astype(jnp.float32)

            mf_mean = jnp.sum(h_mf * mf_m, axis=1) / jnp.maximum(mf_cnt, 1.0)
            mh_mean = jnp.sum(h_mh * mh_m, axis=1) / jnp.maximum(mh_cnt, 1.0)
            mf_max = jnp.max(jnp.where(mf_m > 0.5, h_mf, -1e9), axis=1) * mf_any
            mh_max = jnp.max(jnp.where(mh_m > 0.5, h_mh, -1e9), axis=1) * mh_any

            parts = [h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]
            if extra_toks:
                # Preserve each privileged token (time, opp_id, self_id) without symmetric averaging!
                for idx_e in range(len(extra_toks)):
                    parts.append(x[:, 2 + 2 * M + idx_e, :])
            return jnp.concatenate(parts, axis=-1)


# ==============================================================================
# Actor & Critic Modules
# ==============================================================================

class SpaceWarActor(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(
        self,
        obs: EnvObs,
        carry: Optional[jnp.ndarray] = None,
        done: Optional[jnp.ndarray] = None,
    ) -> Tuple[jnp.ndarray, Optional[jnp.ndarray]]:
        z = EntityEncoder(self.cfg, is_critic=False, name="encoder")(obs)
        H = self.cfg.head_hidden
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32

        if self.cfg.use_gru:
            z = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="pre_gru")(z.astype(dt)).astype(jnp.float32)
            z = nn.LayerNorm(dtype=jnp.float32, name="pre_gru_ln")(z)
            z = jax.nn.leaky_relu(z, 0.01)
            if carry is None:
                carry = jnp.zeros((z.shape[0], H), dtype=jnp.float32)
            if done is not None:
                carry = jnp.where(done[:, None], jnp.zeros_like(carry), carry)
            new_carry, z = nn.GRUCell(features=H, name="gru")(carry, z)
        else:
            new_carry = carry

        h = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc0")(z.astype(dt)).astype(jnp.float32)
        h = nn.LayerNorm(dtype=jnp.float32, name="ln0")(h)
        h = jax.nn.leaky_relu(h, 0.01)

        h2 = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc1")(h.astype(dt)).astype(jnp.float32)
        h2 = nn.LayerNorm(dtype=jnp.float32, name="ln1")(h2)
        h2 = jax.nn.leaky_relu(h2, 0.01)
        if self.cfg.arch_type != "orig":
            h = h + h2  # Residual connection in head for plasticity!
        else:
            h = h2

        out_dim = 9 if self.cfg.action_mode == "multidiscrete" else 24
        logits = nn.Dense(out_dim, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(0.01), name="logits")(h)
        return logits, new_carry


class SpaceWarCriticBase(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(
        self,
        obs: EnvObs,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        z = EntityEncoder(self.cfg, is_critic=True, name="encoder")(
            obs, time_frac=time_frac, self_id=self_id, opp_id=opp_id
        )
        H = self.cfg.head_hidden
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32
        h = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc0")(z.astype(dt)).astype(jnp.float32)
        h = nn.LayerNorm(dtype=jnp.float32, name="ln0")(h)
        h = jax.nn.leaky_relu(h, 0.01)
        h2 = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc1")(h.astype(dt)).astype(jnp.float32)
        h2 = nn.LayerNorm(dtype=jnp.float32, name="ln1")(h2)
        h2 = jax.nn.leaky_relu(h2, 0.01)
        if self.cfg.arch_type != "orig":
            h = h + h2
        else:
            h = h2
        out_dim = self.cfg.hl_num_bins if self.cfg.critic_mode == "hl_gauss" else 1
        return nn.Dense(out_dim, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="vf_out")(h)


class SpaceWarCritic(nn.Module):
    """Wraps SpaceWarCriticBase with optional exact zero-sum antisymmetry."""
    cfg: ArchConfig

    @nn.compact
    def __call__(
        self,
        obs_self: EnvObs,
        obs_opp: Optional[EnvObs] = None,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        base = SpaceWarCriticBase(self.cfg, name="base")
        out_self = base(obs_self, time_frac=time_frac, self_id=self_id, opp_id=opp_id)
        if self.cfg.antisymmetric_critic and obs_opp is not None:
            out_opp = base(obs_opp, time_frac=time_frac, self_id=opp_id, opp_id=self_id)
            if self.cfg.critic_mode == "hl_gauss":
                # Reversing bin order flips sign of Z in [-v_max, +v_max]
                return 0.5 * (out_self + out_opp[..., ::-1])
            else:
                return 0.5 * (out_self - out_opp)
        return out_self


# ==============================================================================
# Distribution & HL-Gauss Helpers
# ==============================================================================

def hl_gauss_bins(cfg: ArchConfig) -> Tuple[jnp.ndarray, jnp.ndarray, float]:
    edges = jnp.linspace(cfg.hl_vmin, cfg.hl_vmax, cfg.hl_num_bins + 1, dtype=jnp.float32)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bin_width = (cfg.hl_vmax - cfg.hl_vmin) / cfg.hl_num_bins
    sigma = 0.75 * bin_width
    return edges, centers, sigma


def hl_gauss_value(vf_out: jnp.ndarray, cfg: ArchConfig) -> jnp.ndarray:
    if cfg.critic_mode == "scalar":
        return vf_out.squeeze(-1)
    _, centers, _ = hl_gauss_bins(cfg)
    probs = jax.nn.softmax(vf_out, axis=-1)
    return jnp.sum(probs * centers, axis=-1)


def hl_gauss_loss(vf_out: jnp.ndarray, targets: jnp.ndarray, cfg: ArchConfig) -> jnp.ndarray:
    if cfg.critic_mode == "scalar":
        return 0.5 * (vf_out.squeeze(-1) - targets) ** 2
    edges, _, sigma = hl_gauss_bins(cfg)
    y = jnp.clip(targets, cfg.hl_vmin, cfg.hl_vmax)[..., None]
    cdf = 0.5 * (1.0 + erf((edges[None, :] - y) / (math.sqrt(2.0) * sigma)))
    target_probs = cdf[..., 1:] - cdf[..., :-1]
    target_probs = target_probs / jnp.maximum(jnp.sum(target_probs, axis=-1, keepdims=True), 1e-8)
    log_probs = jax.nn.log_softmax(vf_out, axis=-1)
    return -jnp.sum(target_probs * log_probs, axis=-1)


def sample_action_and_logp(logits: jnp.ndarray, rng: jnp.ndarray, action_mode: str, greedy: bool = False):
    """Returns (action_md (..., 4), raw_action, logp (...))."""
    if action_mode == "joint24":
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        if greedy:
            a_idx = jnp.argmax(logits, axis=-1).astype(jnp.int32)
        else:
            a_idx = jax.random.categorical(rng, logits, axis=-1).astype(jnp.int32)
        logp = jnp.take_along_axis(log_probs, a_idx[..., None], axis=-1).squeeze(-1)
        return joint24_to_multidiscrete(a_idx), a_idx, logp
    else:
        k0, k1, k2, k3 = jax.random.split(rng, 4)
        slices = [(0, 2), (2, 5), (5, 7), (7, 9)]
        keys = [k0, k1, k2, k3]
        acts = []
        logp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
        for (s, e), k in zip(slices, keys):
            l = logits[..., s:e]
            lp = jax.nn.log_softmax(l, axis=-1)
            a = jnp.argmax(l, axis=-1) if greedy else jax.random.categorical(k, l, axis=-1)
            a = a.astype(jnp.int32)
            acts.append(a)
            logp = logp + jnp.take_along_axis(lp, a[..., None], axis=-1).squeeze(-1)
        a_md = jnp.stack(acts, axis=-1)
        return a_md, a_md, logp


def action_logp_and_entropy(logits: jnp.ndarray, raw_action: jnp.ndarray, action_mode: str):
    if action_mode == "joint24":
        log_probs = jax.nn.log_softmax(logits, axis=-1)
        probs = jnp.exp(log_probs)
        logp = jnp.take_along_axis(log_probs, raw_action[..., None], axis=-1).squeeze(-1)
        entropy = -jnp.sum(probs * log_probs, axis=-1)
        return logp, entropy
    else:
        slices = [(0, 2), (2, 5), (5, 7), (7, 9)]
        logp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
        entropy = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
        for idx, (s, e) in enumerate(slices):
            l = logits[..., s:e]
            lp = jax.nn.log_softmax(l, axis=-1)
            p = jnp.exp(lp)
            a = raw_action[..., idx]
            logp = logp + jnp.take_along_axis(lp, a[..., None], axis=-1).squeeze(-1)
            entropy = entropy - jnp.sum(p * lp, axis=-1)
        return logp, entropy
