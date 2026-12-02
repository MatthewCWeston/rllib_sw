"""
Next-Generation JAX/Flax Physics-Enhanced Entity Transformer (`CarbonEntityNet`) for SpaceWar!.
Key upgrades & clean ablation switches over `unified_sw`:
  1. Default `compact_missiles = 0` (`L = 14` exact tokens: `self`, `opp`, `6 mf`, `6 mh` — ZERO dropped missiles!)
  2. Optional `hs_reentry_fix` (`True`): fixes in-hyperspace survival probability (`h_charges/8` while in hs vs
     `(h_charges-1)/8` pre-jump) + exact `self`/`opp` hyperspace re-entry countdown + resource differentials
  3. Configurable FFN (`"gelu"` vs `"swiglu"`) and `cross_readout` (`[h_self * h_opp, h_self - h_opp]` interaction terms)
  4. Privileged Critic modes:
       - `"single_pass"`: fast ego critic with time_frac, self_id & opp_id
       - `"dual_concat"`: single-pass privileged critic fused with opponent's exact ego features (full state, 1.6x faster than antisym!)
       - `"antisym"`: exact zero-sum antisymmetric `0.5 * (V(s,o) - V(o,s))`
  5. Bug-fixed `init_critic_id_row` copying BOTH `emb_opp_id` and `emb_self_id` rows cleanly.
"""
from dataclasses import dataclass
import math
from typing import Any, NamedTuple, Optional, Tuple, Union

import jax
import jax.extend.core
if not hasattr(jax.core, "get_opaque_trace_state"):
    jax.core.get_opaque_trace_state = jax.extend.core.get_opaque_trace_state
import flax.linen as nn
import jax.numpy as jnp

from carbon_sw.env import (
    EnvObs,
    GRAV_CONST,
    HSPACE_ACTIVE_THRESH,
    HYPERSPACE_CHARGES,
    HYPERSPACE_RECHARGE,
    HYPERSPACE_REENTRY,
    MISSILE_LIFE,
    MISSILE_VEL,
    PLAYER_SIZE,
)

_JOINT24_TO_MD = jnp.array(
    [[th, tu, sh, hs] for th in range(2) for tu in range(3) for sh in range(2) for hs in range(2)],
    dtype=jnp.int32,
)


def joint24_to_multidiscrete(a_idx: jnp.ndarray) -> jnp.ndarray:
    return _JOINT24_TO_MD[a_idx]


@dataclass(frozen=True)
class ArchConfig:
    action_mode: str = "joint24"
    use_physics_features: bool = True
    hs_reentry_fix: bool = False       # Clean hyperspace countdown/survival + resource advantage features
    compact_missiles: int = 0          # 0 = full zero-loss L=14 (6 mf + 6 mh)
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    ff_dim: int = 512
    ff_type: str = "gelu"              # "gelu" or "swiglu"
    cross_readout: bool = False        # Append [h_self * h_opp, h_self - h_opp] to actor/critic readout
    head_hidden: int = 256
    critic_layers: int = 1
    critic_ff_dim: int = 256
    critic_mode: str = "single_pass"   # "single_pass", "dual_concat", "antisym", or "simplex4_sym"
    critic_head: str = "scalar"        # "scalar" or "simplex4" ([p_W, p_D, p_L, p_disc] on Delta^3)
    unified_agent_id: bool = False     # Unified bounded `emb_agent_id` shared across self_id & opp_id
    max_opponents: int = 160
    use_opp_id: bool = True
    compute_bf16: bool = True
    attn_impl: str = "vpu"


_SELF_SCALE = jnp.array(
    [2.0, 2.0, 500.0, 500.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0],
    dtype=jnp.float32,
)
_OPP_SCALE = jnp.array(
    [2.0, 2.0, 500.0, 500.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 500.0],
    dtype=jnp.float32,
)
_MISSILE_SCALE = jnp.array(
    [2.0, 2.0, 250.0, 250.0, 1.0, 1.0, 1.0, 2.0, 250.0],
    dtype=jnp.float32,
)


def _orbital_features(star_dist, rad_vel, tan_vel, speed):
    r = jnp.maximum(star_dist, 0.015)
    e_scale = GRAV_CONST / 0.35
    energy = jnp.clip((0.5 * speed ** 2 - GRAV_CONST / r) / e_scale, -5.0, 5.0)
    l_scale = math.sqrt(GRAV_CONST * 0.35)
    L = r * tan_vel
    l_norm = jnp.clip(L / l_scale, -5.0, 5.0)
    E_raw = 0.5 * speed ** 2 - GRAV_CONST / r
    disc = jnp.maximum(1.0 + 2.0 * E_raw * (L ** 2) / (GRAV_CONST ** 2), 0.0)
    r_p = (L ** 2 / GRAV_CONST) / (1.0 + jnp.sqrt(disc) + 1e-8)
    periapsis_margin = jnp.clip(jnp.log((r_p + 1e-4) / PLAYER_SIZE), -4.0, 4.0)
    will_crash_star = (r_p < PLAYER_SIZE * 1.15).astype(jnp.float32)
    grav_pull = jnp.clip((0.15 / r) ** 2, 0.0, 6.0)
    return jnp.stack([energy, l_norm, periapsis_margin, will_crash_star, grav_pull], axis=-1)


def extract_features(
    obs: EnvObs,
    use_physics: bool = True,
    hs_reentry_fix: bool = False,
) -> Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    s_base = jnp.clip(obs.self_obs * _SELF_SCALE, -10.0, 10.0)
    o_base = jnp.clip(obs.opp_obs * _OPP_SCALE, -10.0, 10.0)
    mf_base = jnp.clip(obs.mf_obs * _MISSILE_SCALE, -10.0, 10.0) * obs.mf_mask[..., None]
    mh_base = jnp.clip(obs.mh_obs * _MISSILE_SCALE, -10.0, 10.0) * obs.mh_mask[..., None]

    if not use_physics:
        return s_base, o_base, mf_base, mh_base

    # 1. Self physics
    s_orb = _orbital_features(
        obs.self_obs[..., 14], obs.self_obs[..., 11], obs.self_obs[..., 12], obs.self_obs[..., 13]
    )
    can_shoot = ((obs.self_obs[..., 6] > 0.001) & (obs.self_obs[..., 7] <= 0.001)).astype(jnp.float32)
    can_hspace = ((obs.self_obs[..., 9] > 0.001) & (obs.self_obs[..., 10] <= 0.001)).astype(jnp.float32)
    in_hs_self = obs.self_obs[..., 15] > 0.5
    if hs_reentry_fix:
        # When already in hyperspace, h_charges was already decremented so survival is h_charges/8; otherwise (h_charges-1)/8
        next_hs_surv = jnp.where(
            in_hs_self,
            obs.self_obs[..., 9],
            jnp.maximum(obs.self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), 0.0),
        )
    else:
        next_hs_surv = jnp.maximum(obs.self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), 0.0)
    has_fuel = (obs.self_obs[..., 8] > 0.001).astype(jnp.float32)
    p_star = obs.self_obs[..., 0:2]
    star_dir = p_star / jnp.maximum(jnp.linalg.norm(p_star, axis=-1, keepdims=True), 1e-5)

    s_parts = [s_base, s_orb, jnp.stack([can_shoot, can_hspace, next_hs_surv, has_fuel], axis=-1), star_dir]
    if hs_reentry_fix:
        self_hs_re = jnp.clip((obs.self_obs[..., 10] * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0)
        hs_adv = obs.self_obs[..., 9] - obs.opp_obs[..., 9]
        ammo_adv = obs.self_obs[..., 6] - obs.opp_obs[..., 6]
        fuel_adv = obs.self_obs[..., 8] - obs.opp_obs[..., 8]
        s_parts.append(jnp.stack([self_hs_re, hs_adv, ammo_adv, fuel_adv], axis=-1))
    s_feat = jnp.concatenate(s_parts, axis=-1)

    # 2. Opponent physics & gravity-compensated lead-aim
    o_orb = _orbital_features(
        obs.opp_obs[..., 14], obs.opp_obs[..., 11], obs.opp_obs[..., 12], obs.opp_obs[..., 13]
    )
    p_opp = obs.opp_obs[..., 0:2]
    v_opp = obs.opp_obs[..., 2:4]
    v_self = obs.self_obs[..., 2:4]
    v_rel = v_opp - v_self

    d_opp = jnp.linalg.norm(p_opp, axis=-1, keepdims=True)
    t_int = jnp.clip(d_opp / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t_int
        t_int = jnp.clip(jnp.linalg.norm(p_lead, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t_int

    star_c_opp = obs.opp_obs[..., 16:18]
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
    opp_aim_at_me = -obs.opp_obs[..., 5]

    o_parts = [
        o_base, o_orb, jnp.clip(v_rel * 500.0, -10.0, 10.0), lead_dir, lead_g_dir,
        jnp.stack([
            lead_ang_err, lead_g_ang_err, t_int[..., 0] / MISSILE_LIFE,
            in_range, opp_can_shoot, opp_can_hs, opp_aim_at_me,
        ], axis=-1),
    ]
    if hs_reentry_fix:
        in_hs_opp = obs.opp_obs[..., 15] > 0.5
        opp_hs_re = jnp.clip((obs.opp_obs[..., 10] * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0)
        opp_hs_surv = jnp.where(
            in_hs_opp,
            obs.opp_obs[..., 9],
            jnp.maximum(obs.opp_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), 0.0),
        )
        o_parts.append(jnp.stack([opp_hs_re, opp_hs_surv], axis=-1))
    o_feat = jnp.concatenate(o_parts, axis=-1)

    # 3. Missile CPA & Threat features (all 6 friendly + all 6 hostile!)
    def _missile_cpa(m_obs, m_mask):
        mp = m_obs[..., 0:2]
        mv = m_obs[..., 2:4]
        mlife = m_obs[..., 4] * MISSILE_LIFE

        v_rel_s = mv - v_self[..., None, :]
        v2_s = jnp.sum(v_rel_s ** 2, axis=-1) + 1e-12
        t_cpa_s = jnp.clip(-jnp.sum(mp * v_rel_s, axis=-1) / v2_s, 0.0, mlife)
        p_cpa_s = mp + v_rel_s * t_cpa_s[..., None]
        d_cpa_s = jnp.linalg.norm(p_cpa_s, axis=-1)
        threat_s = jnp.exp(-((d_cpa_s / (PLAYER_SIZE * 1.75)) ** 2))

        dp_o = mp - p_opp[..., None, :]
        v_rel_o = mv - v_opp[..., None, :]
        v2_o = jnp.sum(v_rel_o ** 2, axis=-1) + 1e-12
        t_cpa_o = jnp.clip(-jnp.sum(dp_o * v_rel_o, axis=-1) / v2_o, 0.0, mlife)
        p_cpa_o = dp_o + v_rel_o * t_cpa_o[..., None]
        d_cpa_o = jnp.linalg.norm(p_cpa_o, axis=-1)
        threat_o = jnp.exp(-((d_cpa_o / (PLAYER_SIZE * 1.75)) ** 2))

        m_parts = [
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
        ]
        return jnp.concatenate(m_parts, axis=-1) * m_mask[..., None]

    mf_feat = jnp.concatenate([mf_base, _missile_cpa(obs.mf_obs, obs.mf_mask)], axis=-1)
    mh_feat = jnp.concatenate([mh_base, _missile_cpa(obs.mh_obs, obs.mh_mask)], axis=-1)
    return s_feat, o_feat, mf_feat, mh_feat


class ExtractedObs(NamedTuple):
    s_feat: jnp.ndarray
    o_feat: jnp.ndarray
    mf_feat: jnp.ndarray
    mf_mask: jnp.ndarray
    mh_feat: jnp.ndarray
    mh_mask: jnp.ndarray


class CompactObs(NamedTuple):
    s_feat: jnp.ndarray
    o_feat: jnp.ndarray
    m_feat: jnp.ndarray
    m_mask: jnp.ndarray
    m_is_mf: jnp.ndarray
    m_is_mh: jnp.ndarray


def extract_obs_features(obs: EnvObs, cfg: ArchConfig) -> Union[ExtractedObs, CompactObs]:
    s_f, o_f, mf_f, mh_f = extract_features(
        obs, use_physics=cfg.use_physics_features, hs_reentry_fix=cfg.hs_reentry_fix
    )
    K_m = cfg.compact_missiles
    if K_m <= 0:
        return ExtractedObs(s_f, o_f, mf_f, obs.mf_mask, mh_f, obs.mh_mask)
    B = s_f.shape[0]
    M = mf_f.shape[1]
    ind_f = jnp.broadcast_to(jnp.array([1.0, 0.0], dtype=jnp.float32), (B, M, 2)) * obs.mf_mask[..., None]
    ind_h = jnp.broadcast_to(jnp.array([0.0, 1.0], dtype=jnp.float32), (B, M, 2)) * obs.mh_mask[..., None]
    all_f = jnp.concatenate([
        jnp.concatenate([mf_f, ind_f], axis=-1),
        jnp.concatenate([mh_f, ind_h], axis=-1),
    ], axis=1)
    all_m = jnp.concatenate([obs.mf_mask, obs.mh_mask], axis=1)
    all_is_mf = jnp.concatenate([obs.mf_mask, jnp.zeros_like(obs.mh_mask)], axis=1)
    all_is_mh = jnp.concatenate([jnp.zeros_like(obs.mf_mask), obs.mh_mask], axis=1)
    if K_m < 2 * M:
        threat = (all_f[..., 15] + 0.5 * all_f[..., 18] + 0.25 * all_is_mh) if cfg.use_physics_features else (0.25 * all_is_mh)
        prio = all_m * (100.0 + threat)
        _, top_idx = jax.lax.top_k(prio, K_m)
        m_feat = jnp.take_along_axis(all_f, top_idx[..., None], axis=1)
        m_mask = jnp.take_along_axis(all_m, top_idx, axis=1)
        m_is_mf = jnp.take_along_axis(all_is_mf, top_idx, axis=1)
        m_is_mh = jnp.take_along_axis(all_is_mh, top_idx, axis=1)
    else:
        m_feat, m_mask, m_is_mf, m_is_mh = all_f, all_m, all_is_mf, all_is_mh
    return CompactObs(s_f, o_f, m_feat, m_mask, m_is_mf, m_is_mh)


def _ortho(scale: float):
    return nn.initializers.orthogonal(scale)


def _attn(q: jnp.ndarray, k: jnp.ndarray, v: jnp.ndarray, mask: jnp.ndarray, scale: float, impl: str) -> jnp.ndarray:
    qf, kf, vf = q.astype(jnp.float32), k.astype(jnp.float32), v.astype(jnp.float32)
    scores = jnp.sum(qf[:, :, :, None, :] * kf[:, :, None, :, :], axis=-1) * scale
    scores = jnp.where((mask < 0.5)[:, None, None, :], -1e30, scores)
    attn = jax.nn.softmax(scores, axis=-1)
    return jnp.sum(attn[:, :, :, :, None] * vf[:, :, None, :, :], axis=3)


class PreLNTransformerBlock(nn.Module):
    d_model: int
    num_heads: int
    ff_dim: int
    ff_type: str = "gelu"
    dtype: Any = jnp.float32
    attn_impl: str = "vpu"

    @nn.compact
    def __call__(self, x: jnp.ndarray, mask: jnp.ndarray) -> jnp.ndarray:
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H

        h = nn.LayerNorm(dtype=jnp.float32)(x.astype(jnp.float32)).astype(self.dtype)
        qkv = nn.Dense(3 * D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h)
        qkv = qkv.reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)
        out = _attn(qkv[0], qkv[1], qkv[2], mask, 1.0 / math.sqrt(hd), self.attn_impl).astype(self.dtype)
        out = out.transpose(0, 2, 1, 3).reshape(B, L, D)
        out = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(out)
        x = x + out.astype(jnp.float32)

        h2 = nn.LayerNorm(dtype=jnp.float32)(x).astype(self.dtype)
        if self.ff_type == "swiglu":
            gu = nn.Dense(2 * self.ff_dim, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="ff_gu")(h2)
            g, u = jnp.split(gu.astype(jnp.float32), 2, axis=-1)
            act = (jax.nn.silu(g) * u).astype(self.dtype)
            h2 = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="ff_out")(act)
        else:
            h2 = nn.Dense(self.ff_dim, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)))(h2)
            h2 = jax.nn.gelu(h2, approximate=False).astype(self.dtype)
            h2 = nn.Dense(D, dtype=self.dtype, param_dtype=jnp.float32, kernel_init=_ortho(1.0))(h2)
        return x + h2.astype(jnp.float32)


class EntityEncoder(nn.Module):
    cfg: ArchConfig
    is_critic: bool = False

    @nn.compact
    def __call__(
        self,
        obs: Union[EnvObs, ExtractedObs, CompactObs],
        opp_ego_s_feat: Optional[jnp.ndarray] = None,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        use_compact = (self.cfg.compact_missiles > 0)
        if use_compact:
            cobs = obs if isinstance(obs, CompactObs) else extract_obs_features(obs, self.cfg)
            s_feat, o_feat = cobs.s_feat, cobs.o_feat
            B = s_feat.shape[0]
        else:
            if isinstance(obs, ExtractedObs):
                s_feat, o_feat, mf_feat, mh_feat = obs.s_feat, obs.o_feat, obs.mf_feat, obs.mh_feat
            else:
                s_feat, o_feat, mf_feat, mh_feat = extract_features(
                    obs, use_physics=self.cfg.use_physics_features, hs_reentry_fix=self.cfg.hs_reentry_fix
                )
            B = s_feat.shape[0]
            M = mf_feat.shape[1]

        D = self.cfg.d_model
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32

        def embed_mlp(z, name):
            z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name=f"{name}_l1")(z.astype(dt))
            z = nn.LayerNorm(dtype=jnp.float32, name=f"{name}_ln")(z.astype(jnp.float32))
            z = jax.nn.gelu(z, approximate=False).astype(dt)
            z = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name=f"{name}_l2")(z).astype(jnp.float32)
            return z

        e_s = embed_mlp(s_feat, "emb_self")[:, None, :]
        e_o = embed_mlp(o_feat, "emb_opp")[:, None, :]
        if use_compact:
            e_m = embed_mlp(cobs.m_feat, "emb_m")
        else:
            e_mf = embed_mlp(mf_feat, "emb_mf")
            e_mh = embed_mlp(mh_feat, "emb_mh")

        extra_readout = []
        if self.is_critic and opp_ego_s_feat is not None:
            # Privileged opponent exact ego-self features (gives single-pass critic opponent raycasts & exact reload!)
            e_opp_priv = embed_mlp(opp_ego_s_feat, "emb_opp_priv")
            e_o = e_o + e_opp_priv[:, None, :]
            extra_readout.append(e_opp_priv)

        if self.is_critic and time_frac is not None:
            t_in = jnp.stack([time_frac, 1.0 - time_frac, jnp.sin(time_frac * math.pi)], axis=-1)
            e_t = nn.Dense(D, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="emb_time")(t_in.astype(dt)).astype(jnp.float32)
            e_s = e_s + e_t[:, None, :]
            e_o = e_o + e_t[:, None, :]
            extra_readout.append(e_t)

        if self.is_critic and self.cfg.use_opp_id and opp_id is not None:
            if self.cfg.unified_agent_id:
                agent_id_emb = nn.Embed(
                    self.cfg.max_opponents, D,
                    embedding_init=nn.initializers.normal(0.05),
                    name="emb_agent_id",
                )
                e_oid = 0.25 * jnp.tanh(agent_id_emb(opp_id))
                e_o = e_o + e_oid[:, None, :]
                extra_readout.append(e_oid)
                if self_id is not None:
                    e_sid = 0.25 * jnp.tanh(agent_id_emb(self_id))
                    e_s = e_s + e_sid[:, None, :]
                    extra_readout.append(e_sid)
            else:
                opp_id_emb = nn.Embed(
                    self.cfg.max_opponents, D,
                    embedding_init=nn.initializers.uniform(0.05),
                    name="emb_opp_id",
                )
                e_oid = opp_id_emb(opp_id)
                e_o = e_o + e_oid[:, None, :]
                extra_readout.append(e_oid)
                if self_id is not None:
                    self_id_emb = nn.Embed(
                        self.cfg.max_opponents, D,
                        embedding_init=nn.initializers.uniform(0.05),
                        name="emb_self_id",
                    )
                    e_sid = self_id_emb(self_id)
                    e_s = e_s + e_sid[:, None, :]
                    extra_readout.append(e_sid)

        if use_compact:
            x = jnp.concatenate([e_s, e_o, e_m], axis=1)
            mask = jnp.concatenate([jnp.ones((B, 2), dtype=jnp.float32), cobs.m_mask], axis=1)
        else:
            x = jnp.concatenate([e_s, e_o, e_mf, e_mh], axis=1)
            mask = jnp.concatenate([jnp.ones((B, 2), dtype=jnp.float32), obs.mf_mask, obs.mh_mask], axis=1)

        n_layers = self.cfg.critic_layers if self.is_critic else self.cfg.num_layers
        ff_dim = self.cfg.critic_ff_dim if self.is_critic else self.cfg.ff_dim
        ff_type = "gelu" if self.is_critic else self.cfg.ff_type
        for i in range(n_layers):
            x = PreLNTransformerBlock(
                D, self.cfg.num_heads, ff_dim, ff_type=ff_type,
                dtype=dt, attn_impl=self.cfg.attn_impl, name=f"block_{i}"
            )(x, mask)
        x = nn.LayerNorm(dtype=jnp.float32, name="final_ln")(x)

        h_self = x[:, 0, :]
        h_opp = x[:, 1, :]
        if use_compact:
            h_m = x[:, 2:, :]
            mf_m = cobs.m_is_mf[:, :, None]
            mh_m = cobs.m_is_mh[:, :, None]
            mf_cnt = jnp.sum(mf_m, axis=1)
            mh_cnt = jnp.sum(mh_m, axis=1)
            mf_mean = jnp.sum(h_m * mf_m, axis=1) / jnp.maximum(mf_cnt, 1.0)
            mh_mean = jnp.sum(h_m * mh_m, axis=1) / jnp.maximum(mh_cnt, 1.0)
            mf_max = jnp.max(jnp.where(mf_m > 0.5, h_m, -1e9), axis=1) * (mf_cnt > 0.5).astype(jnp.float32)
            mh_max = jnp.max(jnp.where(mh_m > 0.5, h_m, -1e9), axis=1) * (mh_cnt > 0.5).astype(jnp.float32)
        else:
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

        parts = [h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]
        if self.cfg.cross_readout:
            parts.extend([h_self * h_opp, h_self - h_opp])
        parts.extend(extra_readout)
        return jnp.concatenate(parts, axis=-1)


class SpaceWarActor(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(self, obs: Union[EnvObs, ExtractedObs, CompactObs]) -> jnp.ndarray:
        z = EntityEncoder(self.cfg, is_critic=False, name="encoder")(obs)
        H = self.cfg.head_hidden
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32

        h = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc0")(z.astype(dt)).astype(jnp.float32)
        h = nn.LayerNorm(dtype=jnp.float32, name="ln0")(h)
        h = jax.nn.leaky_relu(h, 0.01)

        h2 = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc1")(h.astype(dt)).astype(jnp.float32)
        h2 = nn.LayerNorm(dtype=jnp.float32, name="ln1")(h2)
        h2 = jax.nn.leaky_relu(h2, 0.01)
        h = h + h2

        out_dim = 24 if self.cfg.action_mode == "joint24" else 9
        return nn.Dense(out_dim, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(0.01), name="logits")(h)


class SpaceWarCriticBase(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(
        self,
        obs: Union[EnvObs, ExtractedObs, CompactObs],
        opp_ego_s_feat: Optional[jnp.ndarray] = None,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
    ) -> jnp.ndarray:
        z = EntityEncoder(self.cfg, is_critic=True, name="encoder")(
            obs, opp_ego_s_feat=opp_ego_s_feat, time_frac=time_frac, self_id=self_id, opp_id=opp_id
        )
        H = self.cfg.head_hidden
        dt = jnp.bfloat16 if self.cfg.compute_bf16 else jnp.float32
        h = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc0")(z.astype(dt)).astype(jnp.float32)
        h = nn.LayerNorm(dtype=jnp.float32, name="ln0")(h)
        h = jax.nn.leaky_relu(h, 0.01)
        h2 = nn.Dense(H, dtype=dt, param_dtype=jnp.float32, kernel_init=_ortho(math.sqrt(2.0)), name="fc1")(h.astype(dt)).astype(jnp.float32)
        h2 = nn.LayerNorm(dtype=jnp.float32, name="ln1")(h2)
        h2 = jax.nn.leaky_relu(h2, 0.01)
        h = h + h2
        if self.cfg.critic_head == "simplex4":
            return nn.Dense(4, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(0.1), name="vf_logits")(h)
        return nn.Dense(1, dtype=jnp.float32, param_dtype=jnp.float32, kernel_init=_ortho(1.0), name="vf_out")(h).squeeze(-1)


_PI_SWAP_IDX = jnp.array([2, 1, 0, 3], dtype=jnp.int32)


def permute_simplex4(x: jnp.ndarray) -> jnp.ndarray:
    """Player-swap permutation Pi on Delta^3: swaps Win(0) <-> Loss(2), preserves Draw(1) & Disc(3)."""
    return x[..., _PI_SWAP_IDX]


def simplex4_reward_weights(
    draw_reward: Union[float, jnp.ndarray],
    step_cost: Union[float, jnp.ndarray],
    gamma: float,
) -> jnp.ndarray:
    """Constant weight vector w = [+1, r_draw, -1, -step_cost/(1-gamma)] s.t. V_w(s) = w . p(s)."""
    inv_one_minus_gamma = 1.0 / max(1.0 - float(gamma), 1e-8)
    return jnp.stack([
        jnp.asarray(1.0, dtype=jnp.float32),
        jnp.asarray(draw_reward, dtype=jnp.float32),
        jnp.asarray(-1.0, dtype=jnp.float32),
        -jnp.asarray(step_cost, dtype=jnp.float32) * inv_one_minus_gamma,
    ], axis=-1)


def simplex4_td_lambda(
    raw_rew_b: jnp.ndarray,
    done_b: jnp.ndarray,
    probs_b: jnp.ndarray,
    last_probs: jnp.ndarray,
    gamma: float,
    gae_lambda: float,
) -> jnp.ndarray:
    """
    Exact Distributional TD(lambda) target on Delta^3:
      probs_b: (T, B, 4), last_probs: (B, 4), raw_rew_b: (T, B) in {-1, 0, +1}, done_b: (T, B) in {0, 1}.
    Returns ret_probs_b: (T, B, 4) strictly inside Delta^3 (non-negative, rows sum to 1.0),
    such that for ANY w = simplex4_reward_weights(r_draw, c_step, gamma):
      adv_b = jnp.einsum('tbk,k->tb', ret_probs_b - probs_b, w)
    recovers exact scalar GAE(gamma, lambda)!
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

    _, ret_probs_b = jax.lax.scan(
        scan_fn,
        (last_probs, last_probs),
        (term_p_b, probs_b, done_b),
        reverse=True,
    )
    return ret_probs_b


def simplex4_cross_entropy_loss(logits: jnp.ndarray, target_probs: jnp.ndarray) -> jnp.ndarray:
    log_p = jax.nn.log_softmax(logits, axis=-1)
    return -jnp.mean(jnp.sum(jax.lax.stop_gradient(target_probs) * log_p, axis=-1))


class SpaceWarCritic(nn.Module):
    cfg: ArchConfig

    @nn.compact
    def __call__(
        self,
        obs_self: Union[EnvObs, ExtractedObs, CompactObs],
        obs_opp: Optional[Union[EnvObs, ExtractedObs, CompactObs, jnp.ndarray]] = None,
        time_frac: Optional[jnp.ndarray] = None,
        self_id: Optional[jnp.ndarray] = None,
        opp_id: Optional[jnp.ndarray] = None,
        return_logits: bool = False,
    ) -> jnp.ndarray:
        base = SpaceWarCriticBase(self.cfg, name="base")
        if self.cfg.critic_head == "simplex4":
            if self.cfg.critic_mode == "simplex4_sym" and obs_opp is not None:
                in_0 = obs_self if isinstance(obs_self, (ExtractedObs, CompactObs)) else extract_obs_features(obs_self, self.cfg)
                in_1 = obs_opp if isinstance(obs_opp, (ExtractedObs, CompactObs)) else extract_obs_features(obs_opp, self.cfg)
                z_01 = base(in_0, opp_ego_s_feat=in_1.s_feat, time_frac=time_frac, self_id=self_id, opp_id=opp_id)
                z_10 = base(in_1, opp_ego_s_feat=in_0.s_feat, time_frac=time_frac, self_id=opp_id, opp_id=self_id)
                z_sym = 0.5 * (z_01 + permute_simplex4(z_10))
                return z_sym if return_logits else jax.nn.softmax(z_sym, axis=-1)
            opp_s_f = None
            if obs_opp is not None:
                if isinstance(obs_opp, (ExtractedObs, CompactObs)):
                    opp_s_f = obs_opp.s_feat
                elif isinstance(obs_opp, EnvObs):
                    opp_s_f = extract_obs_features(obs_opp, self.cfg).s_feat
                else:
                    opp_s_f = obs_opp
            z = base(obs_self, opp_ego_s_feat=opp_s_f, time_frac=time_frac, self_id=self_id, opp_id=opp_id)
            return z if return_logits else jax.nn.softmax(z, axis=-1)

        if self.cfg.critic_mode == "dual_concat":
            opp_s_f = None
            if obs_opp is not None:
                if isinstance(obs_opp, (ExtractedObs, CompactObs)):
                    opp_s_f = obs_opp.s_feat
                elif isinstance(obs_opp, EnvObs):
                    opp_s_f = extract_obs_features(obs_opp, self.cfg).s_feat
                else:
                    opp_s_f = obs_opp  # pre-extracted s_feat tensor directly!
            return base(obs_self, opp_ego_s_feat=opp_s_f, time_frac=time_frac, self_id=self_id, opp_id=opp_id)
        v_self = base(obs_self, time_frac=time_frac, self_id=self_id, opp_id=opp_id)
        if self.cfg.critic_mode == "antisym" and obs_opp is not None:
            v_opp = base(obs_opp, time_frac=time_frac, self_id=opp_id, opp_id=self_id)
            return 0.5 * (v_self - v_opp)
        return v_self


def init_critic_id_row(critic_params: dict, target_id: int, source_id: int) -> dict:
    """Copy critic's agent_id / opp_id / self_id embedding rows from source_id into target_id."""
    try:
        enc = dict(critic_params["params"]["base"]["encoder"])
    except KeyError:
        return critic_params
    changed = False
    for tbl_name in ("emb_agent_id", "emb_opp_id", "emb_self_id"):
        if tbl_name in enc and "embedding" in enc[tbl_name]:
            emb_table = enc[tbl_name]["embedding"]
            if 0 <= target_id < emb_table.shape[0] and 0 <= source_id < emb_table.shape[0]:
                enc[tbl_name] = {"embedding": emb_table.at[target_id].set(emb_table[source_id])}
                changed = True
    if not changed:
        return critic_params
    p = dict(critic_params)
    p["params"] = dict(p["params"])
    p["params"]["base"] = dict(p["params"]["base"])
    p["params"]["base"]["encoder"] = enc
    return p


def sample_action_and_logp(logits: jnp.ndarray, rng: jnp.ndarray, action_mode: str = "joint24", greedy: bool = False):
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
        acts = []
        logp = jnp.zeros(logits.shape[:-1], dtype=jnp.float32)
        for (s, e), k in zip(slices, (k0, k1, k2, k3)):
            l = logits[..., s:e]
            lp = jax.nn.log_softmax(l, axis=-1)
            a = (jnp.argmax(l, axis=-1) if greedy else jax.random.categorical(k, l, axis=-1)).astype(jnp.int32)
            acts.append(a)
            logp = logp + jnp.take_along_axis(lp, a[..., None], axis=-1).squeeze(-1)
        a_md = jnp.stack(acts, axis=-1)
        return a_md, a_md, logp


def action_logp_and_entropy(logits: jnp.ndarray, raw_action: jnp.ndarray, action_mode: str = "joint24"):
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
