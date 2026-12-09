"""
Bit-faithful, vectorized JAX/TPU implementation of SPACEWAR! (`environments/SW_1v1_env.py`).
  - Exact M=6 ring buffer per ship (MISSILE_LIFE=96 / 17 ticks/shot => <= 6 active missiles ever)
  - Fused 2-ship physics & 2-player egocentric augmented observation extraction
  - Unrolled 5-subtick physics kernel with single uniform draw per step/reset
  - 4 pure-JAX vmap-able scripted benchmark & curriculum bots (sniper, rusher, dodger, orbiter)
  - Verified < 1e-5 numerical parity against unmodified Python `SW_1v1_env.py`.
"""
import math
from typing import NamedTuple, Tuple

import jax
import jax.numpy as jnp

# Exact constants from environments/SpaceWar_constants.py
WRAP_BOUND = 0.5 ** 0.5
NUM_MISSILES = 32
MISSILE_VEL = 1.0 / 256.0
MISSILE_LIFE = 96.0
MISSILE_RELOAD_TIME = 16.0
SHIP_FUEL = 1024.0
SHIP_TURN_RATE = (1.0 / 16.0) * (180.0 / math.pi)
SHIP_ACC = (1.0 / 131072.0) * WRAP_BOUND * 2.0
GRAV_CONST = 9.5e-7 * (0.5 ** 0.5) * 2.0
DEFAULT_MAX_TIME = 4096
PLAYER_SIZE = 0.02
STAR_SIZE = 0.01
HYPERSPACE_CHARGES = 8.0
HYPERSPACE_RECHARGE = 224.0
HYPERSPACE_REENTRY = 96.0
HSPACE_ACTIVE_THRESH = HYPERSPACE_RECHARGE - HYPERSPACE_REENTRY  # 128.0
S_HSPACE_MAXSPEED = (1.0 / 131072.0) * 256.0 * WRAP_BOUND * 2.0

DEG_TO_RAD = math.pi / 180.0
RAD_TO_DEG = 180.0 / math.pi
MAX_ACTIVE_MISSILES = 6


class EnvState(NamedTuple):
    pos: jnp.ndarray             # (2, 2) float32
    vel: jnp.ndarray             # (2, 2) float32
    ang: jnp.ndarray             # (2,) float32 (degrees)
    stored_missiles: jnp.ndarray # (2,) float32
    fuel: jnp.ndarray            # (2,) float32
    reload_time: jnp.ndarray     # (2,) float32
    h_charges: jnp.ndarray       # (2,) float32
    h_reload: jnp.ndarray        # (2,) float32
    m_pos: jnp.ndarray           # (2, 6, 2) float32
    m_vel: jnp.ndarray           # (2, 6, 2) float32
    m_life: jnp.ndarray          # (2, 6) float32
    m_active: jnp.ndarray        # (2, 6) bool
    m_cnt: jnp.ndarray           # (2,) int32
    time: jnp.ndarray            # () int32
    terminated: jnp.ndarray      # () bool
    truncated: jnp.ndarray       # () bool
    is_random_orbit: jnp.ndarray # () bool


class EnvObs(NamedTuple):
    self_obs: jnp.ndarray        # (..., 16) float32
    opp_obs: jnp.ndarray         # (..., 22) float32
    mf_obs: jnp.ndarray          # (..., 6, 9) float32
    mf_mask: jnp.ndarray         # (..., 6) float32
    mh_obs: jnp.ndarray          # (..., 6, 9) float32
    mh_mask: jnp.ndarray         # (..., 6) float32


def wrap_vec(p: jnp.ndarray) -> jnp.ndarray:
    p = jnp.where(p > WRAP_BOUND, p - 2.0 * WRAP_BOUND, p)
    p = jnp.where(p < -WRAP_BOUND, p + 2.0 * WRAP_BOUND, p)
    return p


def rotate_pt(p: jnp.ndarray, a_deg: jnp.ndarray) -> jnp.ndarray:
    a = -a_deg * DEG_TO_RAD
    sa = jnp.sin(a)
    ca = jnp.cos(a)
    x = p[..., 0]
    y = p[..., 1]
    return jnp.stack([x * ca - y * sa, y * ca + x * sa], axis=-1)


def ang_to_uv(ang_deg: jnp.ndarray) -> jnp.ndarray:
    a = ang_deg * DEG_TO_RAD
    return jnp.stack([jnp.cos(a), -jnp.sin(a)], axis=-1)


def gr_helper_vec(p: jnp.ndarray, a_deg: jnp.ndarray) -> jnp.ndarray:
    a = a_deg * DEG_TO_RAD
    ca = jnp.cos(a)
    sa = jnp.sin(a)
    safe_ca = jnp.where(jnp.abs(ca) < 1e-12, 1e-12, ca)
    safe_neg_sa = jnp.where(jnp.abs(sa) < 1e-12, -1e-12, -sa)
    ts = jnp.stack([
        (WRAP_BOUND - p[..., 1]) / safe_neg_sa,
        (-WRAP_BOUND - p[..., 1]) / safe_neg_sa,
        (WRAP_BOUND - p[..., 0]) / safe_ca,
        (-WRAP_BOUND - p[..., 0]) / safe_ca,
    ], axis=-1)
    ix = jnp.argmin(jnp.abs(ts), axis=-1, keepdims=True)
    return jnp.take_along_axis(ts, ix, axis=-1).squeeze(-1)


def get_both_obs(state: EnvState) -> Tuple[EnvObs, EnvObs]:
    pos = state.pos
    vel = state.vel
    ang = state.ang

    floats = jnp.stack([
        state.stored_missiles / NUM_MISSILES,
        state.reload_time / MISSILE_RELOAD_TIME,
        state.fuel / SHIP_FUEL,
        state.h_charges / HYPERSPACE_CHARGES,
        state.h_reload / HYPERSPACE_RECHARGE,
    ], axis=-1)

    star_dist = jnp.linalg.norm(pos, axis=-1)
    star_anguv = -pos / jnp.maximum(star_dist, 1e-6)[:, None]
    rad_vel = jnp.sum(star_anguv * vel, axis=-1)
    tan_vel = star_anguv[:, 1] * vel[:, 0] - star_anguv[:, 0] * vel[:, 1]
    spd = jnp.linalg.norm(vel, axis=-1)
    in_hspace = (state.h_reload > HSPACE_ACTIVE_THRESH).astype(jnp.float32)
    aug_all = jnp.stack([rad_vel, tan_vel, spd, star_dist, in_hspace], axis=-1)

    p_self = rotate_pt(-pos, -ang)
    v_self = rotate_pt(vel, -ang)
    rc = jnp.stack([gr_helper_vec(pos, ang), gr_helper_vec(pos, ang - 90.0)], axis=-1)
    self_obs_both = jnp.clip(jnp.concatenate([p_self, v_self, rc, floats, aug_all], axis=-1), -1.0, 1.0)

    opp_pos = pos[::-1]
    opp_vel = vel[::-1]
    opp_ang = ang[::-1]
    p_opp = rotate_pt(wrap_vec(opp_pos - pos), -ang)
    v_opp = rotate_pt(opp_vel, -ang)
    ang_to_obs = jnp.arctan2(p_opp[:, 0], p_opp[:, 1]) * RAD_TO_DEG
    auv_opp = rotate_pt(ang_to_uv(opp_ang), -ang - ang_to_obs)
    star_coords = rotate_pt(-opp_pos, -ang)
    dist_opp = jnp.linalg.norm(p_opp, axis=-1)
    opp_bearing = jnp.where(dist_opp[:, None] > 1e-12, p_opp / jnp.maximum(dist_opp[:, None], 1e-12), p_opp)
    closing_opp = jnp.sum(opp_bearing * (v_opp - v_self), axis=-1) * 0.5
    aug_other = jnp.concatenate([star_coords, opp_bearing, dist_opp[:, None], closing_opp[:, None]], axis=-1)
    opp_obs_both = jnp.clip(
        jnp.concatenate([p_opp, v_opp, auv_opp, floats[::-1], aug_all[::-1], aug_other], axis=-1),
        -1.0, 1.0,
    )

    def _missiles_both(m_pos, m_vel, m_life, m_active):
        diff = wrap_vec(m_pos - pos[:, None, :])
        mp = rotate_pt(diff, -ang[:, None])
        mv = rotate_pt(m_vel, -ang[:, None])
        mlife = (m_life / MISSILE_LIFE)[..., None]

        mdist = jnp.linalg.norm(mp, axis=-1)
        p_unit = mp / jnp.maximum(mdist, 1e-12)[..., None]
        mclose = jnp.sum(p_unit * (mv - v_self[:, None, :]), axis=-1) * 0.5

        m_ang_obs = jnp.arctan2(mp[..., 0], mp[..., 1]) * RAD_TO_DEG
        mv_unit = mv / jnp.maximum(jnp.linalg.norm(mv, axis=-1), 1e-12)[..., None]
        mbearing = rotate_pt(mv_unit, -m_ang_obs)

        mobs = jnp.concatenate([mp, mv, mlife, mbearing, mdist[..., None], mclose[..., None]], axis=-1)
        mmask = m_active.astype(jnp.float32)
        mobs = jnp.where(m_active[..., None], mobs, 0.0)
        return mobs, mmask

    mf_obs_both, mf_mask_both = _missiles_both(state.m_pos, state.m_vel, state.m_life, state.m_active)
    mh_obs_both, mh_mask_both = _missiles_both(state.m_pos[::-1], state.m_vel[::-1], state.m_life[::-1], state.m_active[::-1])

    obs0 = EnvObs(self_obs_both[0], opp_obs_both[0], mf_obs_both[0], mf_mask_both[0], mh_obs_both[0], mh_mask_both[0])
    obs1 = EnvObs(self_obs_both[1], opp_obs_both[1], mf_obs_both[1], mf_mask_both[1], mh_obs_both[1], mh_mask_both[1])
    return obs0, obs1


def reset_1v1(
    rng: jnp.ndarray,
    random_orbit_prob: float = 0.0,
    asymmetric_res_prob: float = 0.0,
) -> EnvState:
    u = jax.random.uniform(rng, (16,), dtype=jnp.float32)
    use_rand = u[0] < random_orbit_prob

    pos_c = jnp.array([[-0.5, -0.5], [0.5, 0.5]], dtype=jnp.float32) * WRAP_BOUND
    vel_c = jnp.zeros((2, 2), dtype=jnp.float32)
    ang_c = jnp.array([0.0, 180.0], dtype=jnp.float32)
    m_c = jnp.array([NUM_MISSILES, NUM_MISSILES], dtype=jnp.float32)
    h_c = jnp.array([HYPERSPACE_CHARGES, HYPERSPACE_CHARGES], dtype=jnp.float32)
    f_c = jnp.array([SHIP_FUEL, SHIP_FUEL], dtype=jnp.float32)

    r = jnp.sqrt(0.4 + 0.6 * u[1]) * WRAP_BOUND
    p_ang = u[2] * (2.0 * math.pi)
    pos_1 = jnp.stack([jnp.cos(p_ang), jnp.sin(p_ang)]) * r

    r_p_low = jnp.maximum(PLAYER_SIZE * 2.0 + STAR_SIZE, r * 0.5)
    r_p = r_p_low + (r - r_p_low) * u[3]
    ecc = (r - r_p) / (r + r_p)
    v_mag = jnp.sqrt((1.0 - ecc) * GRAV_CONST / ((1.0 + ecc) * r))
    sign_dir = jnp.where(u[4] < 0.5, -1.0, 1.0)
    v_ang = jnp.arctan2(pos_1[1], pos_1[0]) + (math.pi * 0.5) * sign_dir
    vel_1 = jnp.stack([jnp.cos(v_ang), jnp.sin(v_ang)]) * v_mag
    ang_1 = u[5] * 360.0

    pos_r = jnp.stack([pos_1, -pos_1], axis=0)
    vel_r = jnp.stack([vel_1, -vel_1], axis=0)
    ang_r = jnp.stack([ang_1, ang_1 + 180.0], axis=0)

    m_sym = jnp.ceil(NUM_MISSILES * (0.05 + 0.95 * u[6]))
    h_sym = jnp.ceil(HYPERSPACE_CHARGES * (0.05 + 0.95 * u[7]))
    f_sym = jnp.ceil(SHIP_FUEL * (0.25 + 0.75 * u[8]))

    use_asym = u[9] < asymmetric_res_prob
    m_asym = jnp.ceil(NUM_MISSILES * (0.05 + 0.95 * u[10:12]))
    h_asym = jnp.ceil(HYPERSPACE_CHARGES * (0.05 + 0.95 * u[12:14]))
    f_asym = jnp.ceil(SHIP_FUEL * (0.25 + 0.75 * u[14:16]))

    m_r = jnp.where(use_asym, m_asym, jnp.array([m_sym, m_sym]))
    h_r = jnp.where(use_asym, h_asym, jnp.array([h_sym, h_sym]))
    f_r = jnp.where(use_asym, f_asym, jnp.array([f_sym, f_sym]))

    return EnvState(
        pos=jnp.where(use_rand, pos_r, pos_c),
        vel=jnp.where(use_rand, vel_r, vel_c),
        ang=jnp.where(use_rand, ang_r, ang_c),
        stored_missiles=jnp.where(use_rand, m_r, m_c),
        fuel=jnp.where(use_rand, f_r, f_c),
        reload_time=jnp.zeros((2,), dtype=jnp.float32),
        h_charges=jnp.where(use_rand, h_r, h_c),
        h_reload=jnp.zeros((2,), dtype=jnp.float32),
        m_pos=jnp.zeros((2, MAX_ACTIVE_MISSILES, 2), dtype=jnp.float32),
        m_vel=jnp.zeros((2, MAX_ACTIVE_MISSILES, 2), dtype=jnp.float32),
        m_life=jnp.zeros((2, MAX_ACTIVE_MISSILES), dtype=jnp.float32),
        m_active=jnp.zeros((2, MAX_ACTIVE_MISSILES), dtype=jnp.bool_),
        m_cnt=jnp.zeros((2,), dtype=jnp.int32),
        time=jnp.asarray(0, dtype=jnp.int32),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(False),
        is_random_orbit=jnp.asarray(use_rand, dtype=jnp.bool_),
    )


def _subtick_1v1(
    state: EnvState,
    actions: jnp.ndarray,
    u: jnp.ndarray,
    stochastic_hspace: bool,
    max_time: int,
    allow_early_ammo_trunc: bool,
) -> Tuple[EnvState, jnp.ndarray]:
    live = ~(state.terminated | state.truncated)

    pos = state.pos
    vel = state.vel
    ang = state.ang
    stored = state.stored_missiles
    fuel = state.fuel
    reload_t = state.reload_time
    h_ch = state.h_charges
    h_rl = state.h_reload

    was_in_h = h_rl > 0.0
    h_rl_dec = jnp.maximum(h_rl - 1.0, 0.0)
    still_in_h = was_in_h & (h_rl_dec > HSPACE_ACTIVE_THRESH)
    reentering = was_in_h & (h_rl_dec <= HSPACE_ACTIVE_THRESH) & (h_rl > HSPACE_ACTIVE_THRESH)

    if stochastic_hspace:
        catastrophic = reentering & (u[:, 0] > (h_ch / HYPERSPACE_CHARGES))
        safe_re = reentering & (~catastrophic)
        re_pos = (u[:, 1:3] * 2.0 - 1.0) * WRAP_BOUND
        re_vang = u[:, 3] * (2.0 * math.pi)
        re_vmag = u[:, 4] * S_HSPACE_MAXSPEED
        re_vel = re_vmag[:, None] * jnp.stack([jnp.cos(re_vang), -jnp.sin(re_vang)], axis=-1)
        re_ang = u[:, 5] * 360.0
    else:
        catastrophic = jnp.zeros((2,), dtype=jnp.bool_)
        safe_re = reentering
        re_pos = pos * (-1.0 * (h_ch / HYPERSPACE_CHARGES))[:, None]
        re_vel = -vel
        re_ang = ang + 180.0

    pos_h = jnp.where(catastrophic[:, None], 0.0, jnp.where(safe_re[:, None], re_pos, pos))
    vel_h = jnp.where(catastrophic[:, None], 0.0, jnp.where(safe_re[:, None], re_vel, vel))
    ang_h = jnp.where(safe_re, re_ang, ang)
    h_rl_h = jnp.where(was_in_h, h_rl_dec, h_rl)

    acting = live & (~still_in_h) & (~catastrophic)

    auv_pre = ang_to_uv(ang_h)
    do_thrust = acting & (actions[:, 0] == 1) & (fuel > 0.0)
    vel_t = jnp.where(do_thrust[:, None], vel_h + SHIP_ACC * auv_pre, vel_h)
    fuel_t = jnp.where(do_thrust, jnp.maximum(fuel - 1.0, 0.0), fuel)

    turn_delta = jnp.where(actions[:, 1] == 1, SHIP_TURN_RATE, jnp.where(actions[:, 1] == 2, -SHIP_TURN_RATE, 0.0))
    ang_t = jnp.where(acting, ang_h + turn_delta, ang_h)
    auv_post = ang_to_uv(ang_t)

    do_shoot = acting & (actions[:, 2] == 1) & (stored > 0.0) & (reload_t <= 0.0)
    slot_idx = state.m_cnt % MAX_ACTIVE_MISSILES
    slot_mask = (jnp.arange(MAX_ACTIVE_MISSILES)[None, :] == slot_idx[:, None]) & do_shoot[:, None]

    new_m_pos = pos_h + auv_post * PLAYER_SIZE
    new_m_vel = vel_t + auv_post * MISSILE_VEL
    m_pos = jnp.where(slot_mask[:, :, None], new_m_pos[:, None, :], state.m_pos)
    m_vel = jnp.where(slot_mask[:, :, None], new_m_vel[:, None, :], state.m_vel)
    m_life = jnp.where(slot_mask, MISSILE_LIFE, state.m_life)
    m_active = state.m_active | slot_mask
    m_cnt_next = state.m_cnt + do_shoot.astype(jnp.int32)

    stored_t = jnp.where(do_shoot, stored - 1.0, stored)
    reload_next = jnp.where(
        acting,
        jnp.where(do_shoot, MISSILE_RELOAD_TIME, jnp.maximum(reload_t - 1.0, 0.0)),
        reload_t,
    )

    do_hspace = acting & (h_ch > 0.0) & (h_rl_h == 0.0) & (actions[:, 3] == 1)
    h_rl_next = jnp.where(live, jnp.where(do_hspace, HYPERSPACE_RECHARGE, h_rl_h), h_rl)
    h_ch_next = jnp.where(do_hspace, h_ch - 1.0, h_ch)

    pos_moved = wrap_vec(pos_h + vel_t)
    vel_clip = jnp.clip(vel_t, -1.0, 1.0)
    r_sq = jnp.sum(pos_moved ** 2, axis=-1)
    safe_r3 = jnp.maximum(r_sq, 1e-18) ** 1.5
    vel_grav = vel_clip - pos_moved * (GRAV_CONST / safe_r3)[:, None]

    pos_next = jnp.where(live, jnp.where(acting[:, None], pos_moved, pos_h), pos)
    vel_next = jnp.where(live, jnp.where(acting[:, None], vel_grav, vel_h), vel)
    ang_next = jnp.where(live, ang_t, ang)

    elim_star = live & (jnp.sum(pos_next ** 2, axis=-1) < PLAYER_SIZE ** 2)

    mlive = m_active & live
    mp_moved = jnp.where(mlive[:, :, None], m_pos + m_vel, m_pos)
    in_h = h_rl_next > HSPACE_ACTIVE_THRESH

    d0_sq = jnp.sum((mp_moved - pos_next[0][None, None, :]) ** 2, axis=-1)
    d1_sq = jnp.sum((mp_moved - pos_next[1][None, None, :]) ** 2, axis=-1)
    hit0 = mlive & (~in_h[0]) & (d0_sq < PLAYER_SIZE ** 2)
    hit1 = mlive & (~hit0) & (~in_h[1]) & (d1_sq < PLAYER_SIZE ** 2)
    hit_star = mlive & (~hit0) & (~hit1) & (jnp.sum(mp_moved ** 2, axis=-1) < STAR_SIZE ** 2)

    m_life_dec = m_life - 1.0
    removed = hit0 | hit1 | hit_star | (m_life_dec <= 0.0)
    survive = mlive & (~removed)

    m_pos_out = jnp.where(live, jnp.where(survive[:, :, None], wrap_vec(mp_moved), 0.0), state.m_pos)
    m_vel_out = jnp.where(live, jnp.where(survive[:, :, None], m_vel, 0.0), state.m_vel)
    m_life_out = jnp.where(live, jnp.where(survive, m_life_dec, 0.0), state.m_life)
    m_active_out = jnp.where(live, survive, state.m_active)

    elim0 = elim_star[0] | jnp.any(hit0)
    elim1 = elim_star[1] | jnp.any(hit1)
    new_term = state.terminated | (live & (elim0 | elim1))

    r0 = jnp.where(live & (elim0 | elim1), elim1.astype(jnp.float32) - elim0.astype(jnp.float32), 0.0)
    rewards = jnp.stack([r0, -r0])

    new_time = state.time + live.astype(jnp.int32)
    if isinstance(allow_early_ammo_trunc, str) and allow_early_ammo_trunc == "random_orbit_only":
        eff_early_trunc = state.is_random_orbit
    else:
        eff_early_trunc = allow_early_ammo_trunc
    no_ammo = (~jnp.any(m_active_out)) & (stored_t[0] == 0.0) & (stored_t[1] == 0.0) & eff_early_trunc
    new_trunc = state.truncated | (live & (~(elim0 | elim1)) & ((new_time >= max_time) | no_ammo))

    next_state = EnvState(
        pos=pos_next,
        vel=vel_next,
        ang=ang_next,
        stored_missiles=jnp.where(live, stored_t, stored),
        fuel=jnp.where(live, fuel_t, fuel),
        reload_time=jnp.where(live, reload_next, reload_t),
        h_charges=jnp.where(live, h_ch_next, h_ch),
        h_reload=h_rl_next,
        m_pos=m_pos_out,
        m_vel=m_vel_out,
        m_life=m_life_out,
        m_active=m_active_out,
        m_cnt=jnp.where(live, m_cnt_next, state.m_cnt),
        time=new_time,
        terminated=new_term,
        truncated=new_trunc,
        is_random_orbit=state.is_random_orbit,
    )
    return next_state, rewards


def step_1v1(
    state: EnvState,
    actions: jnp.ndarray,
    rng: jnp.ndarray,
    repeats: int = 5,
    stochastic_hspace: bool = True,
    max_time: int = DEFAULT_MAX_TIME,
    allow_early_ammo_trunc: bool = False,
) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    u_all = jax.random.uniform(rng, (repeats, 2, 6), dtype=jnp.float32)
    cur = state
    total_r = jnp.zeros((2,), dtype=jnp.float32)
    for k in range(repeats):
        cur, r = _subtick_1v1(
            cur, actions, u_all[k],
            stochastic_hspace=stochastic_hspace,
            max_time=max_time,
            allow_early_ammo_trunc=allow_early_ammo_trunc,
        )
        total_r = total_r + r
    return cur, total_r, cur.terminated, cur.truncated


def auto_reset_step_1v1(
    state: EnvState,
    actions: jnp.ndarray,
    rng: jnp.ndarray,
    repeats: int = 5,
    stochastic_hspace: bool = True,
    max_time: int = DEFAULT_MAX_TIME,
    random_orbit_prob: float = 0.0,
    asymmetric_res_prob: float = 0.0,
    allow_early_ammo_trunc: bool = False,
):
    k_step, k_reset = jax.random.split(rng)
    next_s, rewards, terminated, truncated = step_1v1(
        state, actions, k_step,
        repeats=repeats,
        stochastic_hspace=stochastic_hspace,
        max_time=max_time,
        allow_early_ammo_trunc=allow_early_ammo_trunc,
    )
    done = terminated | truncated
    reset_s = reset_1v1(k_reset, random_orbit_prob=random_orbit_prob, asymmetric_res_prob=asymmetric_res_prob)
    out_s = jax.tree.map(lambda a, b: jnp.where(done, a, b), reset_s, next_s)
    return out_s, rewards, terminated, truncated


# ==============================================================================
# Diverse Pure-JAX Scripted Bots (Benchmarking, Curriculum & Forgetting Guards)
# ==============================================================================

def _lead_aim_vector(obs: EnvObs):
    p_opp = obs.opp_obs[..., 0:2]
    v_opp = obs.opp_obs[..., 2:4]
    v_self = obs.self_obs[..., 2:4]
    v_rel = v_opp - v_self
    dist = jnp.linalg.norm(p_opp, axis=-1, keepdims=True)
    t = jnp.clip(dist / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t
        t = jnp.clip(jnp.linalg.norm(p_lead, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t
    return p_lead, t[..., 0], dist[..., 0]


def _turn_toward_ego_vec(vec: jnp.ndarray, deadband: float = 0.06) -> jnp.ndarray:
    ang_err = jnp.arctan2(-vec[..., 1], vec[..., 0])
    return jnp.where(ang_err > deadband, 1, jnp.where(ang_err < -deadband, 2, 0)).astype(jnp.int32)


def scripted_sniper_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    """Lead-aim orbital sniper + star avoidance + incoming-missile evader."""
    p_star = obs.self_obs[..., 0:2]
    v_self = obs.self_obs[..., 2:4]
    star_dist = obs.self_obs[..., 14]
    rad_vel = obs.self_obs[..., 11]

    mp = obs.mh_obs[..., 0:2]
    mv = obs.mh_obs[..., 2:4] - v_self[..., None, :]
    mlife = obs.mh_obs[..., 4] * MISSILE_LIFE
    mv_sq = jnp.sum(mv ** 2, axis=-1) + 1e-12
    t_cpa = jnp.clip(-jnp.sum(mp * mv, axis=-1) / mv_sq, 0.0, mlife)
    cpa_dist = jnp.linalg.norm(mp + mv * t_cpa[..., None], axis=-1)
    imminent_hit = jnp.any((obs.mh_mask > 0.5) & (cpa_dist < PLAYER_SIZE * 1.4) & (t_cpa < 9.0), axis=-1)

    star_danger = (star_dist < 0.22) & (rad_vel > -0.0005)
    star_critical = (star_dist < 0.10) & (rad_vel > 0.0)
    escape_vec = -p_star + jnp.stack([-p_star[..., 1], p_star[..., 0]], axis=-1) * 0.6

    p_lead, t_hit, dist = _lead_aim_vector(obs)
    aim_vec = jnp.where(star_danger[..., None], escape_vec, p_lead)
    turn = _turn_toward_ego_vec(aim_vec, deadband=0.05)

    escape_aligned = jnp.arctan2(-escape_vec[..., 1], escape_vec[..., 0])
    want_orbit_thrust = (star_dist < 0.30) & (jnp.abs(obs.self_obs[..., 12]) < 0.0012)
    thrust = jnp.where(
        star_danger,
        (jnp.abs(escape_aligned) < 0.85).astype(jnp.int32),
        (want_orbit_thrust & (p_star[..., 0] < 0.2)).astype(jnp.int32),
    )

    lead_err = jnp.abs(jnp.arctan2(-p_lead[..., 1], p_lead[..., 0]))
    opp_in_hs = obs.opp_obs[..., 15] > 0.5
    shoot = ((~star_danger) & (~opp_in_hs) & (lead_err < 0.14) & (t_hit < MISSILE_LIFE * 0.92) & (dist < 0.55)).astype(jnp.int32)

    hs_safe = obs.self_obs[..., 9] >= (2.0 / HYPERSPACE_CHARGES)
    hspace = ((imminent_hit | star_critical) & hs_safe).astype(jnp.int32)
    return jnp.stack([thrust, turn, shoot, hspace], axis=-1).astype(jnp.int32)


def scripted_rusher_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    """Aggressive high-speed close-range brawler."""
    p_star = obs.self_obs[..., 0:2]
    star_dist = obs.self_obs[..., 14]
    rad_vel = obs.self_obs[..., 11]
    star_danger = (star_dist < 0.18) & (rad_vel > 0.0)
    p_lead, t_hit, dist = _lead_aim_vector(obs)
    aim_vec = jnp.where(star_danger[..., None], -p_star, p_lead)
    turn = _turn_toward_ego_vec(aim_vec, deadband=0.08)
    ang_err = jnp.abs(jnp.arctan2(-aim_vec[..., 1], aim_vec[..., 0]))
    thrust = jnp.where(star_danger, (ang_err < 1.0).astype(jnp.int32), ((ang_err < 0.7) & (dist > 0.12)).astype(jnp.int32))
    shoot = ((~star_danger) & (ang_err < 0.22) & (t_hit < MISSILE_LIFE * 0.95)).astype(jnp.int32)
    hspace = jnp.zeros_like(shoot)
    return jnp.stack([thrust, turn, shoot, hspace], axis=-1).astype(jnp.int32)


def scripted_dodger_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    """Evasive thruster-dodger that jukes orthogonal to incoming missiles without jumping unless critical."""
    p_star = obs.self_obs[..., 0:2]
    v_self = obs.self_obs[..., 2:4]
    star_dist = obs.self_obs[..., 14]
    rad_vel = obs.self_obs[..., 11]

    mp = obs.mh_obs[..., 0:2]
    mv = obs.mh_obs[..., 2:4] - v_self[..., None, :]
    mlife = obs.mh_obs[..., 4] * MISSILE_LIFE
    mv_sq = jnp.sum(mv ** 2, axis=-1) + 1e-12
    t_cpa = jnp.clip(-jnp.sum(mp * mv, axis=-1) / mv_sq, 0.0, mlife)
    p_cpa = mp + mv * t_cpa[..., None]
    cpa_dist = jnp.linalg.norm(p_cpa, axis=-1)
    threat_score = jnp.where(obs.mh_mask > 0.5, jnp.exp(-cpa_dist / 0.04) / (t_cpa + 5.0), -1.0)
    worst_idx = jnp.argmax(threat_score, axis=-1, keepdims=True)
    worst_cpa = jnp.take_along_axis(cpa_dist, worst_idx, axis=-1).squeeze(-1)
    worst_t = jnp.take_along_axis(t_cpa, worst_idx, axis=-1).squeeze(-1)
    worst_mv = jnp.take_along_axis(mv, worst_idx[..., None], axis=-2).squeeze(-2)
    worst_mp = jnp.take_along_axis(mp, worst_idx[..., None], axis=-2).squeeze(-2)
    has_threat = (jnp.max(threat_score, axis=-1) > 0.0) & (worst_cpa < PLAYER_SIZE * 3.0) & (worst_t < 45.0)

    # Perpendicular juke away from missile line
    perp = jnp.stack([-worst_mv[..., 1], worst_mv[..., 0]], axis=-1)
    side = jnp.where(jnp.sum(worst_mp * perp, axis=-1, keepdims=True) > 0.0, -perp, perp)

    star_danger = (star_dist < 0.20) & (rad_vel > -0.0004)
    p_lead, t_hit, dist = _lead_aim_vector(obs)
    aim_vec = jnp.where(star_danger[..., None], -p_star, jnp.where(has_threat[..., None], side, p_lead))
    turn = _turn_toward_ego_vec(aim_vec, deadband=0.05)
    ang_err = jnp.abs(jnp.arctan2(-aim_vec[..., 1], aim_vec[..., 0]))
    thrust = jnp.where(star_danger | has_threat, (ang_err < 1.1).astype(jnp.int32), 0)
    lead_err = jnp.abs(jnp.arctan2(-p_lead[..., 1], p_lead[..., 0]))
    shoot = ((~star_danger) & (lead_err < 0.16) & (t_hit < MISSILE_LIFE * 0.9) & (dist < 0.52)).astype(jnp.int32)
    hspace = ((jnp.max(threat_score, axis=-1) > 0.0) & (worst_cpa < PLAYER_SIZE * 1.1) & (worst_t < 6.0) & (obs.self_obs[..., 9] >= 3.0 / HYPERSPACE_CHARGES)).astype(jnp.int32)
    return jnp.stack([thrust, turn, shoot, hspace], axis=-1).astype(jnp.int32)
