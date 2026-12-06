"""
Deterministic physics-scale normalization and SpaceWar! domain feature engineering (pure NumPy).

Transforms base egocentric `aug_obs=True` ship/missile observations (`16 / 22 / 9` dims) into
deterministically scaled physics-augmented features (`31 / 42 / 19` dims with `hs_reentry_fix=True`):
  - Exact two-body Keplerian orbital invariants (specific energy, angular momentum, periapsis margin,
    star-crash flag, gravitational pull) for both self and opponent.
  - 2-step linear + gravity-compensated ballistic lead-aim intercept and aim-angle errors.
  - Exact ballistic closest-point-of-approach (CPA), time-to-CPA (TTCA), and Gaussian threat
    computed for every active missile with respect to BOTH self and opponent.
  - Exact hyperspace survival probability (`h_charges/8` while in hyperspace vs `(h_charges-1)/8`
    pre-jump), hyperspace re-entry countdown, and resource differentials (`ammo`, `fuel`, `hs`).

Computing these inside `SW_1v1_env.get_obs()` operates only on currently active missiles (`<= 6`
per ship), avoids eager-PyTorch EnvRunner overhead and learner recomputation, and keeps all
domain feature engineering cleanly inside `environments/`.
"""
import math
from typing import List, Optional, Tuple

import numpy as np

from environments.SpaceWar_constants import (
    GRAV_CONST,
    HYPERSPACE_CHARGES,
    HYPERSPACE_RECHARGE,
    HYPERSPACE_REENTRY,
    MISSILE_LIFE,
    MISSILE_VEL,
    PLAYER_SIZE,
)

HSPACE_ACTIVE_THRESH = float(HYPERSPACE_RECHARGE - HYPERSPACE_REENTRY)  # 128.0

# Exact deterministic physical scaling constants matching characteristic magnitudes
# (velocities ~0.002 -> x500, missile vel ~0.004 -> x250, positions/distances ~0.5 -> x2).
SELF_SCALE_VALUES = np.array(
    [
        2.0, 2.0, 500.0, 500.0, 2.0, 2.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        500.0, 500.0, 500.0, 2.0, 1.0,
    ],
    dtype=np.float32,
)
OPP_SCALE_VALUES = np.array(
    [
        2.0, 2.0, 500.0, 500.0, 1.0, 1.0,
        1.0, 1.0, 1.0, 1.0, 1.0,
        500.0, 500.0, 500.0, 2.0, 1.0,
        2.0, 2.0, 1.0, 1.0, 2.0, 500.0,
    ],
    dtype=np.float32,
)
MISSILE_SCALE_VALUES = np.array(
    [2.0, 2.0, 250.0, 250.0, 1.0, 1.0, 1.0, 2.0, 250.0],
    dtype=np.float32,
)

_E_SCALE = np.float32(GRAV_CONST / 0.35)
_L_SCALE = np.float32(math.sqrt(GRAV_CONST * 0.35))
_GRAV_F32 = np.float32(GRAV_CONST)
_PSIZE_F32 = np.float32(PLAYER_SIZE)
_MVEL_F32 = np.float32(MISSILE_VEL)
_MLIFE_F32 = np.float32(MISSILE_LIFE)
_INV_PI = np.float32(1.0 / math.pi)
_INV_HS_CHARGES = np.float32(1.0 / HYPERSPACE_CHARGES)
_THREAT_INV = np.float32(1.0 / (PLAYER_SIZE * 1.75))


def physics_feature_dims(use_physics: bool = True, hs_reentry_fix: bool = True) -> Tuple[int, int, int]:
    """Return `(self_dim, opp_dim, missile_dim)` for SpaceWar! observations."""
    if not use_physics:
        return 16, 22, 9
    s_dim = 31 if hs_reentry_fix else 27
    o_dim = 42 if hs_reentry_fix else 40
    m_dim = 19
    return s_dim, o_dim, m_dim


def orbital_features_np(
    star_dist: np.float32,
    rad_vel: np.float32,
    tan_vel: np.float32,
    speed: np.float32,
) -> np.ndarray:
    """Exact two-body Keplerian invariants (energy, angular momentum, periapsis margin, crash flag, gravity pull)."""
    r = max(float(star_dist), 0.015)
    e_raw = 0.5 * (float(speed) ** 2) - GRAV_CONST / r
    energy = float(np.clip(e_raw / float(_E_SCALE), -5.0, 5.0))
    ang_mom = r * float(tan_vel)
    l_norm = float(np.clip(ang_mom / float(_L_SCALE), -5.0, 5.0))
    disc = max(1.0 + 2.0 * e_raw * (ang_mom ** 2) / (GRAV_CONST ** 2), 0.0)
    r_p = (ang_mom ** 2 / GRAV_CONST) / (1.0 + math.sqrt(disc) + 1e-8)
    periapsis_margin = float(np.clip(math.log((r_p + 1e-4) / PLAYER_SIZE), -4.0, 4.0))
    will_crash_star = 1.0 if (r_p < PLAYER_SIZE * 1.15) else 0.0
    grav_pull = float(np.clip((0.15 / r) ** 2, 0.0, 6.0))
    return np.array([energy, l_norm, periapsis_margin, will_crash_star, grav_pull], dtype=np.float32)


def extract_self_features_np(
    self_obs: np.ndarray,
    opp_obs: Optional[np.ndarray] = None,
    use_physics: bool = True,
    hs_reentry_fix: bool = True,
) -> np.ndarray:
    """Extract normalized / physics-augmented `self` features from base `16`-dim ego obs."""
    s = np.asarray(self_obs, dtype=np.float32)
    s_base = np.clip(s * SELF_SCALE_VALUES, -10.0, 10.0)
    if not use_physics:
        return s_base

    s_orb = orbital_features_np(s[14], s[11], s[12], s[13])
    can_shoot = 1.0 if (s[6] > 0.001 and s[7] <= 0.001) else 0.0
    can_hs = 1.0 if (s[9] > 0.001 and s[10] <= 0.001) else 0.0
    in_hs_self = s[15] > 0.5
    if hs_reentry_fix and in_hs_self:
        next_hs_surv = float(s[9])
    else:
        next_hs_surv = max(float(s[9]) - float(_INV_HS_CHARGES), 0.0)
    has_fuel = 1.0 if (s[8] > 0.001) else 0.0

    ps0, ps1 = float(s[0]), float(s[1])
    ps_norm = max(math.hypot(ps0, ps1), 1e-5)
    star_dir = np.array([ps0 / ps_norm, ps1 / ps_norm], dtype=np.float32)

    flags = np.array([can_shoot, can_hs, next_hs_surv, has_fuel], dtype=np.float32)
    if not hs_reentry_fix:
        return np.concatenate([s_base, s_orb, flags, star_dir], axis=0)

    self_hs_re = float(np.clip((float(s[10]) * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0))
    if opp_obs is not None:
        o = np.asarray(opp_obs, dtype=np.float32)
        hs_adv = float(s[9] - o[9])
        ammo_adv = float(s[6] - o[6])
        fuel_adv = float(s[8] - o[8])
    else:
        hs_adv = ammo_adv = fuel_adv = 0.0
    extra = np.array([self_hs_re, hs_adv, ammo_adv, fuel_adv], dtype=np.float32)
    return np.concatenate([s_base, s_orb, flags, star_dir, extra], axis=0)


def extract_opp_features_np(
    self_obs: np.ndarray,
    opp_obs: np.ndarray,
    use_physics: bool = True,
    hs_reentry_fix: bool = True,
) -> np.ndarray:
    """Extract normalized / physics-augmented `opponent` features including gravity-compensated lead-aim."""
    s = np.asarray(self_obs, dtype=np.float32)
    o = np.asarray(opp_obs, dtype=np.float32)
    o_base = np.clip(o * OPP_SCALE_VALUES, -10.0, 10.0)
    if not use_physics:
        return o_base

    o_orb = orbital_features_np(o[14], o[11], o[12], o[13])
    px, py = float(o[0]), float(o[1])
    vrx, vry = float(o[2] - s[2]), float(o[3] - s[3])

    d_opp = math.hypot(px, py)
    t_int = min(max(d_opp / MISSILE_VEL, 0.0), float(MISSILE_LIFE))
    for _ in range(2):
        lx, ly = px + vrx * t_int, py + vry * t_int
        t_int = min(max(math.hypot(lx, ly) / MISSILE_VEL, 0.0), float(MISSILE_LIFE))
    lx, ly = px + vrx * t_int, py + vry * t_int

    scx, scy = float(o[16]), float(o[17])
    r_opp = max(float(o[14]), 0.025)
    g_fac = GRAV_CONST / (r_opp ** 3)
    agx, agy = scx * g_fac, scy * g_fac
    half_t2 = 0.5 * (t_int ** 2)
    lgx, lgy = px + vrx * t_int + agx * half_t2, py + vry * t_int + agy * half_t2
    t_int_g = min(max(math.hypot(lgx, lgy) / MISSILE_VEL, 0.0), float(MISSILE_LIFE))
    half_tg2 = 0.5 * (t_int_g ** 2)
    lgx, lgy = px + vrx * t_int_g + agx * half_tg2, py + vry * t_int_g + agy * half_tg2

    ln = max(math.hypot(lx, ly), 1e-5)
    lgn = max(math.hypot(lgx, lgy), 1e-5)
    lead_ang_err = math.atan2(-ly, lx) / math.pi
    lead_g_ang_err = math.atan2(-lgy, lgx) / math.pi
    in_range = float(np.clip(1.0 - (t_int / MISSILE_LIFE), -1.0, 1.0))
    opp_can_shoot = 1.0 if (o[6] > 0.001 and o[7] <= 0.001) else 0.0
    opp_can_hs = 1.0 if (o[9] > 0.001 and o[10] <= 0.001) else 0.0
    opp_aim_at_me = float(-o[5])

    v_rel_s = np.array([np.clip(vrx * 500.0, -10.0, 10.0), np.clip(vry * 500.0, -10.0, 10.0)], dtype=np.float32)
    lead_vec = np.array(
        [
            lx / ln, ly / ln,
            lgx / lgn, lgy / lgn,
            lead_ang_err, lead_g_ang_err,
            t_int / MISSILE_LIFE, in_range,
            opp_can_shoot, opp_can_hs, opp_aim_at_me,
        ],
        dtype=np.float32,
    )
    if not hs_reentry_fix:
        return np.concatenate([o_base, o_orb, v_rel_s, lead_vec], axis=0)

    in_hs_opp = o[15] > 0.5
    opp_hs_re = float(np.clip((float(o[10]) * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0))
    opp_hs_surv = float(o[9]) if in_hs_opp else max(float(o[9]) - float(_INV_HS_CHARGES), 0.0)
    hs_extra = np.array([opp_hs_re, opp_hs_surv], dtype=np.float32)
    return np.concatenate([o_base, o_orb, v_rel_s, lead_vec, hs_extra], axis=0)


def extract_missile_features_list_np(
    m_obs_list: List[np.ndarray],
    self_obs: np.ndarray,
    opp_obs: np.ndarray,
    use_physics: bool = True,
) -> List[np.ndarray]:
    """Extract normalized / physics-augmented features for active missiles only (`0..MAX_ACTIVE_MISSILES`)."""
    if not m_obs_list:
        return []
    m = np.asarray(m_obs_list, dtype=np.float32)  # [K, 9]
    m_base = np.clip(m * MISSILE_SCALE_VALUES, -10.0, 10.0)
    if not use_physics:
        return [m_base[k] for k in range(m_base.shape[0])]

    s = np.asarray(self_obs, dtype=np.float32)
    o = np.asarray(opp_obs, dtype=np.float32)
    v_self = s[2:4]
    p_opp = o[0:2]
    v_opp = o[2:4]

    mp = m[:, 0:2]
    mv = m[:, 2:4]
    mlife = m[:, 4] * _MLIFE_F32

    # CPA to self
    v_rel_s = mv - v_self[None, :]
    v2_s = np.sum(v_rel_s ** 2, axis=-1) + np.float32(1e-12)
    t_cpa_s = np.clip(-np.sum(mp * v_rel_s, axis=-1) / v2_s, np.float32(0.0), mlife)
    p_cpa_s = mp + v_rel_s * t_cpa_s[:, None]
    d_cpa_s = np.linalg.norm(p_cpa_s, axis=-1)
    threat_s = np.exp(-((d_cpa_s * _THREAT_INV) ** 2))

    # CPA to opponent
    dp_o = mp - p_opp[None, :]
    v_rel_o = mv - v_opp[None, :]
    v2_o = np.sum(v_rel_o ** 2, axis=-1) + np.float32(1e-12)
    t_cpa_o = np.clip(-np.sum(dp_o * v_rel_o, axis=-1) / v2_o, np.float32(0.0), mlife)
    p_cpa_o = dp_o + v_rel_o * t_cpa_o[:, None]
    d_cpa_o = np.linalg.norm(p_cpa_o, axis=-1)
    threat_o = np.exp(-((d_cpa_o * _THREAT_INV) ** 2))

    cpa_feats = np.concatenate(
        [
            np.clip(v_rel_s * np.float32(250.0), -10.0, 10.0),
            np.clip(p_cpa_s * np.float32(5.0), -5.0, 5.0),
            np.stack(
                [
                    t_cpa_s / _MLIFE_F32,
                    np.clip(d_cpa_s * np.float32(5.0), 0.0, 5.0),
                    threat_s,
                    t_cpa_o / _MLIFE_F32,
                    np.clip(d_cpa_o * np.float32(5.0), 0.0, 5.0),
                    threat_o,
                ],
                axis=-1,
            ),
        ],
        axis=-1,
    )
    full = np.concatenate([m_base, cpa_feats], axis=-1).astype(np.float32, copy=False)
    return [full[k] for k in range(full.shape[0])]
