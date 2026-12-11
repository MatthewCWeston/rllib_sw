"""
Physics features for SPACEWAR! observations, used by the agents that `jax_harness/` trains.

Computed from the egocentric augmented observations (`aug_obs`: 16 values for self, 22 for the opponent, 9 per missile):
  - The raw values, rescaled so that each is O(1) (velocities are ~1/500 of positions).
  - For both ships, two-body orbital invariants: energy, angular momentum, periapsis margin, star-crash flag, gravity.
  - Readiness flags, hyperspace survival odds and re-entry countdowns, and resource differences.
  - Missile lead: where to aim to hit the opponent, ignoring and accounting for gravity.
  - For every missile, its closest point of approach to each ship and a Gaussian threat score.

The code is written against an array module `xp` and supports leading batch dimensions, so the same function serves
`SW_1v1_env` (numpy, one observation) and the JAX training harness (`jax.numpy`, batches with padded missile slots).
"""
import math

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

SELF_FEATURES, OPPONENT_FEATURES, MISSILE_FEATURES = 31, 42, 19

SELF_SCALE = np.array([2, 2, 500, 500, 2, 2, 1, 1, 1, 1, 1, 500, 500, 500, 2, 1], dtype=np.float32)
OPPONENT_SCALE = np.array([2, 2, 500, 500, 1, 1, 1, 1, 1, 1, 1, 500, 500, 500, 2, 1, 2, 2, 1, 1, 2, 500], dtype=np.float32)
MISSILE_SCALE = np.array([2, 2, 250, 250, 1, 1, 1, 2, 250], dtype=np.float32)


def _orbit(star_dist, tan_vel, speed, xp):
    """Energy, angular momentum, periapsis margin, star-crash flag and gravitational pull of a two-body orbit."""
    r = xp.maximum(star_dist, 0.015)
    energy = xp.clip((0.5 * speed ** 2 - GRAV_CONST / r) / (GRAV_CONST / 0.35), -5.0, 5.0)
    L = r * tan_vel
    l_norm = xp.clip(L / math.sqrt(GRAV_CONST * 0.35), -5.0, 5.0)
    E_raw = 0.5 * speed ** 2 - GRAV_CONST / r
    disc = xp.maximum(1.0 + 2.0 * E_raw * (L ** 2) / (GRAV_CONST ** 2), 0.0)
    r_p = (L ** 2 / GRAV_CONST) / (1.0 + xp.sqrt(disc) + 1e-8)
    periapsis_margin = xp.clip(xp.log((r_p + 1e-4) / PLAYER_SIZE), -4.0, 4.0)
    will_crash_star = (r_p < PLAYER_SIZE * 1.15).astype(xp.float32)
    grav_pull = xp.clip((0.15 / r) ** 2, 0.0, 6.0)
    return xp.stack([energy, l_norm, periapsis_margin, will_crash_star, grav_pull], axis=-1)


def _hyperspace(ship_obs, xp):
    """Re-entry countdown (1 on entering hyperspace, 0 on re-entry) and the odds of surviving the next re-entry."""
    reentry = xp.clip((ship_obs[..., 10] * HYPERSPACE_RECHARGE - (HYPERSPACE_RECHARGE - HYPERSPACE_REENTRY)) / HYPERSPACE_REENTRY, 0.0, 1.0)
    # A jump spends a charge, and re-entry succeeds with probability h_charges / 8 (h_charges is obs[9] * 8)
    survival = xp.where(ship_obs[..., 15] > 0.5, ship_obs[..., 9], xp.maximum(ship_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), 0.0))
    return reentry, survival


def physics_features(self_obs, opp_obs, mf_obs, mh_obs, mf_mask=None, mh_mask=None, xp=np):
    """(..., 16), (..., 22) and two (..., M, 9) missile arrays -> (..., 31), (..., 42), (..., M, 19), (..., M, 19).
    Optional (..., M) masks zero out the features of padded missile slots."""
    s, o = self_obs, opp_obs
    s_base = xp.clip(s * SELF_SCALE, -10.0, 10.0)
    o_base = xp.clip(o * OPPONENT_SCALE, -10.0, 10.0)

    # Self: orbit, readiness, hyperspace, direction to the star, resource advantages
    can_shoot = ((s[..., 6] > 0.001) & (s[..., 7] <= 0.001)).astype(xp.float32)
    can_hspace = ((s[..., 9] > 0.001) & (s[..., 10] <= 0.001)).astype(xp.float32)
    self_reentry, self_survival = _hyperspace(s, xp)
    has_fuel = (s[..., 8] > 0.001).astype(xp.float32)
    p_star = s[..., 0:2]
    star_dir = p_star / xp.maximum(xp.linalg.norm(p_star, axis=-1, keepdims=True), 1e-5)
    s_feat = xp.concatenate([
        s_base, _orbit(s[..., 14], s[..., 12], s[..., 13], xp), xp.stack([can_shoot, can_hspace, self_survival, has_fuel], axis=-1),
        star_dir, xp.stack([self_reentry, s[..., 9] - o[..., 9], s[..., 6] - o[..., 6], s[..., 8] - o[..., 8]], axis=-1),
    ], axis=-1)

    # Opponent: orbit, missile lead (time of flight refined twice, then with gravity), threats, hyperspace
    p_opp = o[..., 0:2]
    v_opp = o[..., 2:4]
    v_self = s[..., 2:4]
    v_rel = v_opp - v_self
    t_int = xp.clip(xp.linalg.norm(p_opp, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t_int
        t_int = xp.clip(xp.linalg.norm(p_lead, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t_int
    a_grav = o[..., 16:18] * (GRAV_CONST / (xp.maximum(o[..., 14:15], 0.025) ** 3))  # Opponent's acceleration
    p_lead_g = p_opp + v_rel * t_int + 0.5 * a_grav * (t_int ** 2)
    t_int_g = xp.clip(xp.linalg.norm(p_lead_g, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead_g = p_opp + v_rel * t_int_g + 0.5 * a_grav * (t_int_g ** 2)

    lead_dir = p_lead / xp.maximum(xp.linalg.norm(p_lead, axis=-1, keepdims=True), 1e-5)
    lead_g_dir = p_lead_g / xp.maximum(xp.linalg.norm(p_lead_g, axis=-1, keepdims=True), 1e-5)
    opp_can_shoot = ((o[..., 6] > 0.001) & (o[..., 7] <= 0.001)).astype(xp.float32)
    opp_can_hspace = ((o[..., 9] > 0.001) & (o[..., 10] <= 0.001)).astype(xp.float32)
    opp_reentry, opp_survival = _hyperspace(o, xp)
    o_feat = xp.concatenate([
        o_base, _orbit(o[..., 14], o[..., 12], o[..., 13], xp), xp.clip(v_rel * 500.0, -10.0, 10.0), lead_dir, lead_g_dir,
        xp.stack([
            xp.arctan2(-p_lead[..., 1], p_lead[..., 0]) / math.pi,
            xp.arctan2(-p_lead_g[..., 1], p_lead_g[..., 0]) / math.pi,
            t_int[..., 0] / MISSILE_LIFE,
            xp.clip(1.0 - (t_int[..., 0] / MISSILE_LIFE), -1.0, 1.0),
            opp_can_shoot, opp_can_hspace,
            -o[..., 5],  # How directly the opponent faces us
        ], axis=-1),
        xp.stack([opp_reentry, opp_survival], axis=-1),
    ], axis=-1)

    # Missiles: closest point of approach (CPA) to self and to the opponent, assuming straight-line motion
    def missile_features(m, mask):
        mp = m[..., 0:2]
        mv = m[..., 2:4]
        mlife = m[..., 4] * MISSILE_LIFE

        def cpa(dp, v_rel):
            t = xp.clip(-xp.sum(dp * v_rel, axis=-1) / (xp.sum(v_rel ** 2, axis=-1) + 1e-12), 0.0, mlife)
            p = dp + v_rel * t[..., None]
            d = xp.linalg.norm(p, axis=-1)
            return t, p, d, xp.exp(-((d / (PLAYER_SIZE * 1.75)) ** 2))

        v_rel_s = mv - v_self[..., None, :]
        t_s, p_s, d_s, threat_s = cpa(mp, v_rel_s)
        t_o, _, d_o, threat_o = cpa(mp - p_opp[..., None, :], mv - v_opp[..., None, :])
        m_feat = [
            xp.clip(m * MISSILE_SCALE, -10.0, 10.0),
            xp.clip(v_rel_s * 250.0, -10.0, 10.0),
            xp.clip(p_s * 5.0, -5.0, 5.0),
            xp.stack([
                t_s / MISSILE_LIFE, xp.clip(d_s * 5.0, 0.0, 5.0), threat_s,
                t_o / MISSILE_LIFE, xp.clip(d_o * 5.0, 0.0, 5.0), threat_o,
            ], axis=-1),
        ]
        if mask is not None:
            m_feat = [f * mask[..., None] for f in m_feat]
        return xp.concatenate(m_feat, axis=-1)

    return s_feat, o_feat, missile_features(mf_obs, mf_mask), missile_features(mh_obs, mh_mask)
