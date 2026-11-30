"""
Bit-accurate, TPU-vectorizable JAX implementation of SPACEWAR! (SW_1v1_env & SW_1v1_env_singleplayer).
Matches /content/rllib_sw/environments/{SW_1v1_env.py, SpaceWar_objects.py, SpaceWar_constants.py}.
"""
from functools import partial
from typing import NamedTuple, Tuple
import math
import jax
import jax.numpy as jnp

# Exact constants from SpaceWar_constants.py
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

# Since MISSILE_LIFE=96 and MISSILE_RELOAD_TIME=16, at most 6 missiles can be in flight per ship.
MAX_ACTIVE_MISSILES = 8


class EnvState(NamedTuple):
    # Ships: shape (2, ...)
    pos: jnp.ndarray             # (2, 2) float32
    vel: jnp.ndarray             # (2, 2) float32
    ang: jnp.ndarray             # (2,) float32 (degrees)
    stored_missiles: jnp.ndarray # (2,) float32
    fuel: jnp.ndarray            # (2,) float32
    reload_time: jnp.ndarray     # (2,) float32
    h_charges: jnp.ndarray       # (2,) float32
    h_reload: jnp.ndarray        # (2,) float32
    # Missiles: shape (2, MAX_ACTIVE_MISSILES, ...)
    m_pos: jnp.ndarray           # (2, M, 2) float32
    m_vel: jnp.ndarray           # (2, M, 2) float32
    m_life: jnp.ndarray          # (2, M) float32
    m_active: jnp.ndarray        # (2, M) bool
    # Episode state
    time: jnp.ndarray            # () int32
    terminated: jnp.ndarray      # () bool
    truncated: jnp.ndarray       # () bool
    # Curriculum / config flags stored in state for singleplayer compatibility
    grav_mult: jnp.ndarray       # () float32
    target_size: jnp.ndarray     # () float32 (for ship 1; PLAYER_SIZE in 1v1)


class EnvObs(NamedTuple):
    self_obs: jnp.ndarray        # (..., 16)
    opp_obs: jnp.ndarray         # (..., 22)
    mf_obs: jnp.ndarray          # (..., M, 9)
    mf_mask: jnp.ndarray         # (..., M) float32
    mh_obs: jnp.ndarray          # (..., M, 9)
    mh_mask: jnp.ndarray         # (..., M) float32


def wrap_vec(p: jnp.ndarray) -> jnp.ndarray:
    p = jnp.where(p > WRAP_BOUND, p - 2.0 * WRAP_BOUND, p)
    p = jnp.where(p < -WRAP_BOUND, p + 2.0 * WRAP_BOUND, p)
    return p


def rotate_pt(p: jnp.ndarray, a_deg: jnp.ndarray) -> jnp.ndarray:
    a = -a_deg * (math.pi / 180.0)
    sa = jnp.sin(a)
    ca = jnp.cos(a)
    x = p[..., 0]
    y = p[..., 1]
    return jnp.stack([x * ca - y * sa, y * ca + x * sa], axis=-1)


def ang_to_uv(ang_deg: jnp.ndarray) -> jnp.ndarray:
    a = ang_deg * (math.pi / 180.0)
    return jnp.stack([jnp.cos(a), -jnp.sin(a)], axis=-1)


def gr_helper(p: jnp.ndarray, a_deg: jnp.ndarray) -> jnp.ndarray:
    """Exact singularity-free equivalent of SpaceWar_objects.gr_helper along [cos(a), -sin(a)]."""
    a = a_deg * (math.pi / 180.0)
    ca = jnp.cos(a)
    sa = jnp.sin(a)
    # Guard denominators with tiny signed epsilon to avoid 0/0 when axis-aligned
    safe_ca = jnp.where(jnp.abs(ca) < 1e-12, 1e-12, ca)
    safe_neg_sa = jnp.where(jnp.abs(sa) < 1e-12, -1e-12, -sa)
    ts = jnp.stack([
        (WRAP_BOUND - p[1]) / safe_neg_sa,
        (-WRAP_BOUND - p[1]) / safe_neg_sa,
        (WRAP_BOUND - p[0]) / safe_ca,
        (-WRAP_BOUND - p[0]) / safe_ca,
    ], axis=0)
    ix = jnp.argmin(jnp.abs(ts))
    return ts[ix]


def get_raycasts(p: jnp.ndarray, a_deg: jnp.ndarray) -> jnp.ndarray:
    return jnp.stack([gr_helper(p, a_deg), gr_helper(p, a_deg - 90.0)], axis=-1)


def _ship_obs(
    pos: jnp.ndarray,
    vel: jnp.ndarray,
    ang: jnp.ndarray,
    stored_missiles: jnp.ndarray,
    reload_time: jnp.ndarray,
    fuel: jnp.ndarray,
    h_charges: jnp.ndarray,
    h_reload: jnp.ndarray,
    ego_pos: jnp.ndarray,
    ego_vel: jnp.ndarray,
    ego_ang: jnp.ndarray,
    is_self: bool,
) -> jnp.ndarray:
    float_obs = jnp.stack([
        stored_missiles / NUM_MISSILES,
        reload_time / MISSILE_RELOAD_TIME,
        fuel / SHIP_FUEL,
        h_charges / HYPERSPACE_CHARGES,
        h_reload / HYPERSPACE_RECHARGE,
    ])
    v = rotate_pt(vel, -ego_ang)
    if is_self:
        p = rotate_pt(-pos, -ego_ang)
        auv = get_raycasts(pos, ang)
    else:
        diff = wrap_vec(pos - ego_pos)
        p = rotate_pt(diff, -ego_ang)
        ang_to_obs = jnp.arctan2(p[0], p[1]) * (180.0 / math.pi)
        auv = rotate_pt(ang_to_uv(ang), -ego_ang - ang_to_obs)

    star_dist = jnp.linalg.norm(pos)
    star_anguv = -pos / jnp.maximum(star_dist, 1e-6)
    rad_vel = jnp.dot(star_anguv, vel)
    tan_vel = jnp.dot(jnp.stack([star_anguv[1], -star_anguv[0]]), vel)
    spd = jnp.linalg.norm(vel)
    in_hspace = jnp.where(h_reload > HSPACE_ACTIVE_THRESH, 1.0, 0.0)
    aug_all = jnp.stack([rad_vel, tan_vel, spd, star_dist, in_hspace])

    if is_self:
        obs = jnp.concatenate([p, v, auv, float_obs, aug_all], axis=-1)
    else:
        star_coords = rotate_pt(-pos, -ego_ang)
        dist = jnp.linalg.norm(p)
        opp_bearing = jnp.where(dist > 1e-12, p / jnp.maximum(dist, 1e-12), p)
        ego_v_rot = rotate_pt(ego_vel, -ego_ang)
        closing_speed = jnp.dot(opp_bearing, (v - ego_v_rot)) * 0.5
        aug_other = jnp.concatenate([
            star_coords, opp_bearing, jnp.stack([dist, closing_speed])
        ], axis=-1)
        obs = jnp.concatenate([p, v, auv, float_obs, aug_all, aug_other], axis=-1)
    return jnp.clip(obs, -1.0, 1.0)


def _missile_obs_batch(
    m_pos: jnp.ndarray,    # (M, 2)
    m_vel: jnp.ndarray,    # (M, 2)
    m_life: jnp.ndarray,   # (M,)
    m_active: jnp.ndarray, # (M,) bool
    ego_pos: jnp.ndarray,
    ego_vel: jnp.ndarray,
    ego_ang: jnp.ndarray,
) -> Tuple[jnp.ndarray, jnp.ndarray]:
    diff = wrap_vec(m_pos - ego_pos[None, :])
    p = rotate_pt(diff, -ego_ang)
    v = rotate_pt(m_vel, -ego_ang)
    life_norm = (m_life / MISSILE_LIFE)[..., None]

    dist = jnp.linalg.norm(p, axis=-1)
    safe_dist = jnp.maximum(dist, 1e-12)
    p_unit = p / safe_dist[..., None]
    ego_v_rot = rotate_pt(ego_vel, -ego_ang)
    closing_speed = jnp.sum(p_unit * (v - ego_v_rot[None, :]), axis=-1) * 0.5

    ang_to_obs = jnp.arctan2(p[:, 0], p[:, 1]) * (180.0 / math.pi)
    v_norm = jnp.maximum(jnp.linalg.norm(v, axis=-1), 1e-12)
    v_unit = v / v_norm[..., None]
    bearing_wrt_m = rotate_pt(v_unit, -ang_to_obs)

    obs = jnp.concatenate([
        p, v, life_norm, bearing_wrt_m, dist[..., None], closing_speed[..., None]
    ], axis=-1)  # (M, 9)
    mask = m_active.astype(jnp.float32)
    obs = jnp.where(m_active[..., None], obs, 0.0)
    return obs, mask


def get_obs_for_player(state: EnvState, player_idx: int) -> EnvObs:
    opp_idx = 1 - player_idx
    ego_pos = state.pos[player_idx]
    ego_vel = state.vel[player_idx]
    ego_ang = state.ang[player_idx]

    self_obs = _ship_obs(
        state.pos[player_idx], state.vel[player_idx], state.ang[player_idx],
        state.stored_missiles[player_idx], state.reload_time[player_idx],
        state.fuel[player_idx], state.h_charges[player_idx], state.h_reload[player_idx],
        ego_pos, ego_vel, ego_ang, is_self=True,
    )
    opp_obs = _ship_obs(
        state.pos[opp_idx], state.vel[opp_idx], state.ang[opp_idx],
        state.stored_missiles[opp_idx], state.reload_time[opp_idx],
        state.fuel[opp_idx], state.h_charges[opp_idx], state.h_reload[opp_idx],
        ego_pos, ego_vel, ego_ang, is_self=False,
    )
    mf_obs, mf_mask = _missile_obs_batch(
        state.m_pos[player_idx], state.m_vel[player_idx], state.m_life[player_idx],
        state.m_active[player_idx], ego_pos, ego_vel, ego_ang,
    )
    mh_obs, mh_mask = _missile_obs_batch(
        state.m_pos[opp_idx], state.m_vel[opp_idx], state.m_life[opp_idx],
        state.m_active[opp_idx], ego_pos, ego_vel, ego_ang,
    )
    return EnvObs(
        self_obs=self_obs, opp_obs=opp_obs,
        mf_obs=mf_obs, mf_mask=mf_mask,
        mh_obs=mh_obs, mh_mask=mh_mask,
    )


def get_both_obs(state: EnvState) -> Tuple[EnvObs, EnvObs]:
    return get_obs_for_player(state, 0), get_obs_for_player(state, 1)


def _sample_random_orbits(rng: jnp.ndarray, asymmetric_res_prob: float = 0.0):
    k1, k2, k3, k4, k5, k6, k7, k8, k9, k10 = jax.random.split(rng, 10)
    r = jnp.sqrt(jax.random.uniform(k1, (), minval=0.4, maxval=1.0)) * WRAP_BOUND
    p_ang = jax.random.uniform(k2, (), minval=0.0, maxval=2.0 * math.pi)
    pos_1 = jnp.stack([jnp.cos(p_ang), jnp.sin(p_ang)]) * r

    r_p_low = jnp.maximum(PLAYER_SIZE * 2.0 + STAR_SIZE, r * 0.5)
    r_p = jax.random.uniform(k3, (), minval=r_p_low, maxval=r)
    ecc = (r - r_p) / (r + r_p)
    v_mag = jnp.sqrt((1.0 - ecc) * GRAV_CONST / ((1.0 + ecc) * r))
    sign_dir = jnp.where(jax.random.uniform(k4, ()) < 0.5, -1.0, 1.0)
    v_ang = jnp.arctan2(pos_1[1], pos_1[0]) + (math.pi * 0.5) * sign_dir
    vel_1 = jnp.stack([jnp.cos(v_ang), jnp.sin(v_ang)]) * v_mag
    ang_1 = jax.random.uniform(k5, (), minval=0.0, maxval=360.0)

    pos = jnp.stack([pos_1, -pos_1], axis=0)
    vel = jnp.stack([vel_1, -vel_1], axis=0)
    ang = jnp.stack([ang_1, ang_1 + 180.0], axis=0)

    # Symmetric resource randomization (matches SW_1v1_env.py)
    m_sym = jnp.ceil(NUM_MISSILES * jax.random.uniform(k6, (), minval=0.05, maxval=1.0))
    h_sym = jnp.ceil(HYPERSPACE_CHARGES * jax.random.uniform(k7, (), minval=0.05, maxval=1.0))
    f_sym = jnp.ceil(SHIP_FUEL * jax.random.uniform(k8, (), minval=0.25, maxval=1.0))

    # Optional mild asymmetric resources during training to teach resource-ahead/behind play
    use_asym = jax.random.uniform(k9, ()) < asymmetric_res_prob
    ka, kb, kc = jax.random.split(k10, 3)
    m_asym = jnp.ceil(NUM_MISSILES * jax.random.uniform(ka, (2,), minval=0.05, maxval=1.0))
    h_asym = jnp.ceil(HYPERSPACE_CHARGES * jax.random.uniform(kb, (2,), minval=0.05, maxval=1.0))
    f_asym = jnp.ceil(SHIP_FUEL * jax.random.uniform(kc, (2,), minval=0.25, maxval=1.0))

    stored_missiles = jnp.where(use_asym, m_asym, jnp.array([m_sym, m_sym]))
    h_charges = jnp.where(use_asym, h_asym, jnp.array([h_sym, h_sym]))
    fuel = jnp.where(use_asym, f_asym, jnp.array([f_sym, f_sym]))
    return pos, vel, ang, stored_missiles, h_charges, fuel


def reset_1v1(
    rng: jnp.ndarray,
    random_orbit_prob: float = 0.0,
    asymmetric_res_prob: float = 0.0,
) -> EnvState:
    k_choice, k_orb = jax.random.split(rng)
    use_rand = jax.random.uniform(k_choice, ()) < random_orbit_prob

    pos_c = jnp.array([[-0.5, -0.5], [0.5, 0.5]], dtype=jnp.float32) * WRAP_BOUND
    vel_c = jnp.zeros((2, 2), dtype=jnp.float32)
    ang_c = jnp.array([0.0, 180.0], dtype=jnp.float32)
    m_c = jnp.array([NUM_MISSILES, NUM_MISSILES], dtype=jnp.float32)
    h_c = jnp.array([HYPERSPACE_CHARGES, HYPERSPACE_CHARGES], dtype=jnp.float32)
    f_c = jnp.array([SHIP_FUEL, SHIP_FUEL], dtype=jnp.float32)

    pos_r, vel_r, ang_r, m_r, h_r, f_r = _sample_random_orbits(k_orb, asymmetric_res_prob)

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
        time=jnp.asarray(0, dtype=jnp.int32),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(False),
        grav_mult=jnp.asarray(1.0, dtype=jnp.float32),
        target_size=jnp.asarray(PLAYER_SIZE, dtype=jnp.float32),
    )


def _update_single_ship(
    pos, vel, ang, stored_missiles, fuel, reload_time, h_charges, h_reload,
    m_pos, m_vel, m_life, m_active,
    action, grav_mult, ship_size, stochastic_hspace: bool, rng
):
    """Exact port of Ship.update(action, missiles, speed=1, grav_multiplier, rng)."""
    # 1. Hyperspace cooldown / re-entry
    was_in_h = h_reload > 0.0
    new_h_reload_step = jnp.maximum(h_reload - 1.0, 0.0)
    still_in_hspace = was_in_h & (new_h_reload_step > HSPACE_ACTIVE_THRESH)
    reentering = was_in_h & (new_h_reload_step <= HSPACE_ACTIVE_THRESH) & (h_reload > HSPACE_ACTIVE_THRESH)

    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
    if stochastic_hspace:
        catastrophic = reentering & (jax.random.uniform(k1, ()) > (h_charges / HYPERSPACE_CHARGES))
        safe_reentry = reentering & (~catastrophic)
        re_pos = jax.random.uniform(k2, (2,), minval=-WRAP_BOUND, maxval=WRAP_BOUND)
        re_vang = jax.random.uniform(k3, (), minval=0.0, maxval=2.0 * math.pi)
        re_vmag = jax.random.uniform(k4, (), minval=0.0, maxval=S_HSPACE_MAXSPEED)
        re_vel = re_vmag * jnp.stack([jnp.cos(re_vang), -jnp.sin(re_vang)])
        re_ang = jax.random.uniform(k5, (), minval=0.0, maxval=360.0)
    else:
        catastrophic = jnp.asarray(False)
        safe_reentry = reentering
        re_pos = pos * (-1.0 * (h_charges / HYPERSPACE_CHARGES))
        re_vel = -vel
        re_ang = ang + 180.0

    pos = jnp.where(catastrophic, jnp.zeros(2, dtype=pos.dtype), jnp.where(safe_reentry, re_pos, pos))
    vel = jnp.where(catastrophic, jnp.zeros(2, dtype=vel.dtype), jnp.where(safe_reentry, re_vel, vel))
    ang = jnp.where(safe_reentry, re_ang, ang)
    h_reload = jnp.where(was_in_h, new_h_reload_step, h_reload)

    skip_rest = still_in_hspace | catastrophic

    # 2. Actions (only if not skip_rest)
    auv_pre = ang_to_uv(ang)
    do_thrust = (~skip_rest) & (action[0] == 1) & (fuel > 0.0)
    vel_t = jnp.where(do_thrust, vel + SHIP_ACC * auv_pre, vel)
    fuel_t = jnp.where(do_thrust, jnp.maximum(fuel - 1.0, 0.0), fuel)

    turn_delta = jnp.where(action[1] == 1, SHIP_TURN_RATE, jnp.where(action[1] == 2, -SHIP_TURN_RATE, 0.0))
    ang_t = jnp.where(~skip_rest, ang + turn_delta, ang)
    auv_post = ang_to_uv(ang_t)

    # Shoot
    do_shoot = (~skip_rest) & (action[2] == 1) & (stored_missiles > 0.0) & (reload_time <= 0.0)
    # Find first inactive missile slot
    free_idx = jnp.argmin(m_active.astype(jnp.int32))
    has_slot = ~m_active[free_idx]
    spawn_ok = do_shoot & has_slot

    new_m_pos_val = pos + auv_post * ship_size
    new_m_vel_val = vel_t + auv_post * MISSILE_VEL
    slot_mask = (jnp.arange(MAX_ACTIVE_MISSILES) == free_idx) & spawn_ok
    m_pos = jnp.where(slot_mask[:, None], new_m_pos_val[None, :], m_pos)
    m_vel = jnp.where(slot_mask[:, None], new_m_vel_val[None, :], m_vel)
    m_life = jnp.where(slot_mask, MISSILE_LIFE, m_life)
    m_active = jnp.where(slot_mask, True, m_active)

    stored_missiles_t = jnp.where(do_shoot, stored_missiles - 1.0, stored_missiles)
    reload_time_t = jnp.where(
        skip_rest,
        reload_time,
        jnp.where(do_shoot, MISSILE_RELOAD_TIME, jnp.maximum(reload_time - 1.0, 0.0)),
    )

    # Hyperspace activation
    do_hspace = (~skip_rest) & (h_charges > 0.0) & (h_reload == 0.0) & (action[3] == 1)
    h_reload_t = jnp.where(do_hspace, HYPERSPACE_RECHARGE, h_reload)
    h_charges_t = jnp.where(do_hspace, h_charges - 1.0, h_charges)

    # Position & gravity update
    pos_next = wrap_vec(pos + vel_t)
    vel_clipped = jnp.clip(vel_t, -1.0, 1.0)
    r_sq = jnp.sum(pos_next ** 2)
    safe_r3 = jnp.maximum(r_sq, 1e-18) ** 1.5
    vel_grav = vel_clipped - (pos_next * GRAV_CONST / safe_r3) * grav_mult

    pos_out = jnp.where(skip_rest, pos, pos_next)
    vel_out = jnp.where(skip_rest, vel, vel_grav)
    return (
        pos_out, vel_out, ang_t, stored_missiles_t, fuel_t, reload_time_t, h_charges_t, h_reload_t,
        m_pos, m_vel, m_life, m_active,
    )


def _subtick_1v1(
    state: EnvState,
    actions: jnp.ndarray,  # (2, 4) int32
    rng: jnp.ndarray,
    stochastic_hspace: bool,
    max_time: int,
    allow_early_ammo_trunc: bool,
) -> Tuple[EnvState, jnp.ndarray]:
    k0, k1 = jax.random.split(rng)

    def _run_active():
        # Update ship 0 & ship 1
        s0 = _update_single_ship(
            state.pos[0], state.vel[0], state.ang[0], state.stored_missiles[0],
            state.fuel[0], state.reload_time[0], state.h_charges[0], state.h_reload[0],
            state.m_pos[0], state.m_vel[0], state.m_life[0], state.m_active[0],
            actions[0], state.grav_mult, PLAYER_SIZE, stochastic_hspace, k0,
        )
        s1 = _update_single_ship(
            state.pos[1], state.vel[1], state.ang[1], state.stored_missiles[1],
            state.fuel[1], state.reload_time[1], state.h_charges[1], state.h_reload[1],
            state.m_pos[1], state.m_vel[1], state.m_life[1], state.m_active[1],
            actions[1], state.grav_mult, state.target_size, stochastic_hspace, k1,
        )

        pos = jnp.stack([s0[0], s1[0]], axis=0)
        vel = jnp.stack([s0[1], s1[1]], axis=0)
        ang = jnp.stack([s0[2], s1[2]], axis=0)
        stored_missiles = jnp.stack([s0[3], s1[3]], axis=0)
        fuel = jnp.stack([s0[4], s1[4]], axis=0)
        reload_time = jnp.stack([s0[5], s1[5]], axis=0)
        h_charges = jnp.stack([s0[6], s1[6]], axis=0)
        h_reload = jnp.stack([s0[7], s1[7]], axis=0)
        m_pos = jnp.stack([s0[8], s1[8]], axis=0)
        m_vel = jnp.stack([s0[9], s1[9]], axis=0)
        m_life = jnp.stack([s0[10], s1[10]], axis=0)
        m_active = jnp.stack([s0[11], s1[11]], axis=0)

        # Star collisions
        elim0 = jnp.linalg.norm(pos[0]) < PLAYER_SIZE
        elim1 = jnp.linalg.norm(pos[1]) < state.target_size

        # Update all missiles (2, M)
        m_pos_moved = m_pos + m_vel
        in_h0 = h_reload[0] > HSPACE_ACTIVE_THRESH
        in_h1 = h_reload[1] > HSPACE_ACTIVE_THRESH

        d0 = jnp.linalg.norm(m_pos_moved - pos[0][None, None, :], axis=-1)
        d1 = jnp.linalg.norm(m_pos_moved - pos[1][None, None, :], axis=-1)
        hit0 = m_active & (~in_h0) & (d0 < PLAYER_SIZE)
        # In Python Missile.update, si=0 is checked before si=1 and returns immediately on hit0
        hit1 = m_active & (~hit0) & (~in_h1) & (d1 < state.target_size)
        d_star = jnp.linalg.norm(m_pos_moved, axis=-1)
        hit_star = m_active & (~hit0) & (~hit1) & (d_star < STAR_SIZE)

        m_pos_wrapped = wrap_vec(m_pos_moved)
        m_life_next = m_life - 1.0
        expired = m_life_next <= 0.0
        removed = hit0 | hit1 | hit_star | expired

        m_pos_out = jnp.where(m_active[..., None] & (~removed[..., None]), m_pos_wrapped, 0.0)
        m_vel_out = jnp.where(m_active[..., None] & (~removed[..., None]), m_vel, 0.0)
        m_life_out = jnp.where(m_active & (~removed), m_life_next, 0.0)
        m_active_out = m_active & (~removed)

        elim0 = elim0 | jnp.any(hit0)
        elim1 = elim1 | jnp.any(hit1)

        terminated = elim0 | elim1
        r0 = jnp.where(elim0 & elim1, 0.0, jnp.where(elim0, -1.0, jnp.where(elim1, 1.0, 0.0)))
        rewards = jnp.stack([r0, -r0])

        new_time = state.time + 1
        no_ammo_left = (
            (~jnp.any(m_active_out))
            & (stored_missiles[0] == 0.0)
            & (stored_missiles[1] == 0.0)
            & allow_early_ammo_trunc
        )
        truncated = (new_time >= max_time) | no_ammo_left

        next_state = EnvState(
            pos=pos, vel=vel, ang=ang, stored_missiles=stored_missiles,
            fuel=fuel, reload_time=reload_time, h_charges=h_charges, h_reload=h_reload,
            m_pos=m_pos_out, m_vel=m_vel_out, m_life=m_life_out, m_active=m_active_out,
            time=new_time, terminated=terminated, truncated=truncated,
            grav_mult=state.grav_mult, target_size=state.target_size,
        )
        return next_state, rewards

    already_done = state.terminated | state.truncated
    return jax.lax.cond(
        already_done,
        lambda: (state, jnp.zeros((2,), dtype=jnp.float32)),
        _run_active,
    )


def step_1v1(
    state: EnvState,
    actions: jnp.ndarray,  # (2, 4) int32
    rng: jnp.ndarray,
    repeats: int = 5,
    stochastic_hspace: bool = True,
    max_time: int = DEFAULT_MAX_TIME,
    allow_early_ammo_trunc: bool = False,
) -> Tuple[EnvState, jnp.ndarray, jnp.ndarray, jnp.ndarray]:
    """Steps 1v1 SpaceWar! by `repeats` physics ticks, stopping early on term/trunc."""
    keys = jax.random.split(rng, repeats)

    def _scan_body(carry, k):
        cur, total_r = carry
        nxt, r = _subtick_1v1(
            cur, actions, k,
            stochastic_hspace=stochastic_hspace,
            max_time=max_time,
            allow_early_ammo_trunc=allow_early_ammo_trunc,
        )
        return (nxt, total_r + r), None

    (cur, total_r), _ = jax.lax.scan(_scan_body, (state, jnp.zeros((2,), dtype=jnp.float32)), keys)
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
    """Step + auto-reset on done (returns post-reset state, rewards, terminated, truncated)."""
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
# Singleplayer Environment (SW_1v1_env_singleplayer) for Stage 1 & Stage 2
# ==============================================================================

def _new_target_sp(rng, player_pos, target_speed: float, target_ammo: float):
    k1, k2, k3, k4, k5 = jax.random.split(rng, 5)
    r_min = PLAYER_SIZE * 2.0 + STAR_SIZE
    r = jnp.maximum(r_min, jnp.sqrt(jax.random.uniform(k1, ())) * WRAP_BOUND)
    p_ang = jax.random.uniform(k2, (), minval=0.0, maxval=2.0 * math.pi)
    position = jnp.stack([jnp.cos(p_ang), jnp.sin(p_ang)]) * r

    disp = position - player_pos
    bounds_dist = MISSILE_LIFE * MISSILE_VEL * 1.2
    disp_norm = jnp.linalg.norm(disp)
    dist_from_valid = bounds_dist - disp_norm
    shunted = player_pos + disp / jnp.maximum(1.0 - dist_from_valid / bounds_dist, 1e-6)
    pos_r = jnp.linalg.norm(shunted)
    shunted = jnp.where(pos_r > WRAP_BOUND, shunted * (-(2.0 * WRAP_BOUND - pos_r) / jnp.maximum(pos_r, 1e-6)), shunted)
    position = jnp.where(dist_from_valid > 0.0, shunted, position)

    r_p = jax.random.uniform(k3, (), minval=jnp.maximum(r_min, r * 0.5), maxval=r)
    ecc = (r - r_p) / (r + r_p)
    v_mag = jnp.sqrt((1.0 - ecc) * GRAV_CONST / ((1.0 + ecc) * r)) * target_speed
    sign_dir = jnp.where(jax.random.uniform(k4, ()) < 0.5, -1.0, 1.0)
    v_ang = jnp.arctan2(position[1], position[0]) + (math.pi * 0.5) * sign_dir
    vel = jnp.stack([jnp.cos(v_ang), jnp.sin(v_ang)]) * v_mag
    ang = jax.random.uniform(k5, (), minval=0.0, maxval=360.0)
    stored = jnp.floor(NUM_MISSILES * target_ammo)
    return position, vel, ang, stored


def reset_sp(rng, target_speed: float = 1.0, target_ammo: float = 1.0, randomize_ammo: bool = True) -> EnvState:
    k1, k2, k3, k4 = jax.random.split(rng, 4)
    p0 = jnp.array([-0.5, -0.5], dtype=jnp.float32) * WRAP_BOUND
    t_pos, t_vel, t_ang, t_m = _new_target_sp(k1, p0, target_speed, target_ammo)

    m0 = jnp.ceil(NUM_MISSILES * jax.random.uniform(k2, (), minval=0.05, maxval=1.0)) if randomize_ammo else jnp.asarray(NUM_MISSILES, dtype=jnp.float32)
    h0 = jnp.ceil(HYPERSPACE_CHARGES * jax.random.uniform(k3, (), minval=0.05, maxval=1.0)) if randomize_ammo else jnp.asarray(HYPERSPACE_CHARGES, dtype=jnp.float32)
    f0 = jnp.ceil(SHIP_FUEL * jax.random.uniform(k4, (), minval=0.25, maxval=1.0)) if randomize_ammo else jnp.asarray(SHIP_FUEL, dtype=jnp.float32)

    return EnvState(
        pos=jnp.stack([p0, t_pos], axis=0),
        vel=jnp.stack([jnp.zeros(2, dtype=jnp.float32), t_vel], axis=0),
        ang=jnp.stack([jnp.asarray(0.0, dtype=jnp.float32), t_ang], axis=0),
        stored_missiles=jnp.stack([m0, t_m], axis=0),
        fuel=jnp.array([f0, SHIP_FUEL], dtype=jnp.float32),
        reload_time=jnp.zeros((2,), dtype=jnp.float32),
        h_charges=jnp.array([h0, HYPERSPACE_CHARGES], dtype=jnp.float32),
        h_reload=jnp.zeros((2,), dtype=jnp.float32),
        m_pos=jnp.zeros((2, MAX_ACTIVE_MISSILES, 2), dtype=jnp.float32),
        m_vel=jnp.zeros((2, MAX_ACTIVE_MISSILES, 2), dtype=jnp.float32),
        m_life=jnp.zeros((2, MAX_ACTIVE_MISSILES), dtype=jnp.float32),
        m_active=jnp.zeros((2, MAX_ACTIVE_MISSILES), dtype=jnp.bool_),
        time=jnp.asarray(0, dtype=jnp.int32),
        terminated=jnp.asarray(False),
        truncated=jnp.asarray(False),
        grav_mult=jnp.asarray(1.0, dtype=jnp.float32),
        target_size=jnp.asarray(PLAYER_SIZE, dtype=jnp.float32),
    )


def _dummy_ship_action_and_update(
    pos, vel, ang, stored_missiles, reload_time, m_pos, m_vel, m_life, m_active,
    target_loc, grav_mult, ship_size
):
    """Exact port of Dummy_Ship.update in SW_1v1_env_singleplayer.py."""
    has_ammo = stored_missiles > 0.0
    vec_diff = wrap_vec(target_loc - pos)
    ang_diff = (jnp.arctan2(-vec_diff[1], vec_diff[0]) * (180.0 / math.pi) - ang) % 360.0
    turn_dir = jnp.where(ang_diff > 180.0, -1.0, jnp.where(ang_diff > 0.0, 1.0, -1.0))
    ang_next = jnp.where(has_ammo, ang + turn_dir * SHIP_TURN_RATE, ang)
    auv = ang_to_uv(ang_next)

    in_range = jnp.linalg.norm(vec_diff) < (MISSILE_LIFE * MISSILE_VEL * 1.5)
    do_shoot = has_ammo & (reload_time <= 0.0) & in_range
    free_idx = jnp.argmin(m_active.astype(jnp.int32))
    spawn_ok = do_shoot & (~m_active[free_idx])
    slot_mask = (jnp.arange(MAX_ACTIVE_MISSILES) == free_idx) & spawn_ok
    m_pos = jnp.where(slot_mask[:, None], (pos + auv * ship_size)[None, :], m_pos)
    m_vel = jnp.where(slot_mask[:, None], (vel + auv * MISSILE_VEL)[None, :], m_vel)
    m_life = jnp.where(slot_mask, MISSILE_LIFE, m_life)
    m_active = jnp.where(slot_mask, True, m_active)

    stored_next = jnp.where(do_shoot, stored_missiles - 1.0, stored_missiles)
    reload_next = jnp.where(
        has_ammo,
        jnp.where(do_shoot, MISSILE_RELOAD_TIME, jnp.maximum(reload_time - 1.0, 0.0)),
        reload_time,
    )

    pos_next = wrap_vec(pos + vel)
    vel_c = jnp.clip(vel, -1.0, 1.0)
    r_sq = jnp.sum(pos_next ** 2)
    vel_next = vel_c - (pos_next * GRAV_CONST / (jnp.maximum(r_sq, 1e-18) ** 1.5)) * grav_mult
    return pos_next, vel_next, ang_next, stored_next, reload_next, m_pos, m_vel, m_life, m_active


def step_sp(
    state: EnvState,
    action0: jnp.ndarray,  # (4,) int32
    rng: jnp.ndarray,
    repeats: int = 5,
    target_speed: float = 1.0,
    target_ammo: float = 1.0,
    stochastic_hspace: bool = True,
    max_time: int = DEFAULT_MAX_TIME,
    no_respawn: bool = False,
):
    keys = jax.random.split(rng, repeats)

    def _sp_body(carry, key_i):
        cur, total_r = carry
        k_ship, k_resp1, k_resp2 = jax.random.split(key_i, 3)

        def _active(st):
            s0 = _update_single_ship(
                st.pos[0], st.vel[0], st.ang[0], st.stored_missiles[0],
                st.fuel[0], st.reload_time[0], st.h_charges[0], st.h_reload[0],
                st.m_pos[0], st.m_vel[0], st.m_life[0], st.m_active[0],
                action0, st.grav_mult, PLAYER_SIZE, stochastic_hspace, k_ship,
            )
            term = jnp.linalg.norm(s0[0]) < PLAYER_SIZE
            rew = jnp.where(term, -1.0, 0.0)

            d1 = _dummy_ship_action_and_update(
                st.pos[1], st.vel[1], st.ang[1], st.stored_missiles[1],
                st.reload_time[1], st.m_pos[1], st.m_vel[1], st.m_life[1], st.m_active[1],
                s0[0], st.grav_mult * target_speed, st.target_size,
            )
            t_pos, t_vel, t_ang, t_stored, t_reload = d1[0], d1[1], d1[2], d1[3], d1[4]
            t_crashed = jnp.linalg.norm(t_pos) < PLAYER_SIZE
            rp1, rv1, ra1, rm1 = _new_target_sp(k_resp1, s0[0], target_speed, target_ammo)
            t_pos = jnp.where(t_crashed, rp1, t_pos)
            t_vel = jnp.where(t_crashed, rv1, t_vel)
            t_ang = jnp.where(t_crashed, ra1, t_ang)
            t_stored = jnp.where(t_crashed, rm1, t_stored)

            pos = jnp.stack([s0[0], t_pos], axis=0)
            m_pos = jnp.stack([s0[8], d1[5]], axis=0)
            m_vel = jnp.stack([s0[9], d1[6]], axis=0)
            m_life = jnp.stack([s0[10], d1[7]], axis=0)
            m_active = jnp.stack([s0[11], d1[8]], axis=0)

            m_pos_moved = m_pos + m_vel
            in_h0 = s0[7] > HSPACE_ACTIVE_THRESH
            d0 = jnp.linalg.norm(m_pos_moved - pos[0][None, None, :], axis=-1)
            dt = jnp.linalg.norm(m_pos_moved - pos[1][None, None, :], axis=-1)
            hit0 = m_active & (~in_h0) & (d0 < PLAYER_SIZE)
            hit1 = m_active & (~hit0) & (dt < st.target_size)
            hit_star = m_active & (~hit0) & (~hit1) & (jnp.linalg.norm(m_pos_moved, axis=-1) < STAR_SIZE)
            m_life_next = m_life - 1.0
            removed = hit0 | hit1 | hit_star | (m_life_next <= 0.0)

            m_pos_out = jnp.where(m_active[..., None] & (~removed[..., None]), wrap_vec(m_pos_moved), 0.0)
            m_vel_out = jnp.where(m_active[..., None] & (~removed[..., None]), m_vel, 0.0)
            m_life_out = jnp.where(m_active & (~removed), m_life_next, 0.0)
            m_active_out = m_active & (~removed)

            p0_hit = jnp.any(hit0)
            rew = rew + jnp.where((~term) & p0_hit, -1.0, 0.0)
            term = term | p0_hit

            hits_on_target = jnp.sum(hit1.astype(jnp.float32))
            rew = rew + hits_on_target
            target_killed = hits_on_target > 0.0
            if no_respawn:
                term = term | target_killed
            else:
                rp2, rv2, ra2, rm2 = _new_target_sp(k_resp2, s0[0], target_speed, target_ammo)
                t_pos = jnp.where(target_killed, rp2, t_pos)
                t_vel = jnp.where(target_killed, rv2, t_vel)
                t_ang = jnp.where(target_killed, ra2, t_ang)
                t_stored = jnp.where(target_killed, rm2, t_stored)

            new_time = st.time + 1
            trunc = new_time >= max_time
            ns = EnvState(
                pos=jnp.stack([s0[0], t_pos], axis=0),
                vel=jnp.stack([s0[1], t_vel], axis=0),
                ang=jnp.stack([s0[2], t_ang], axis=0),
                stored_missiles=jnp.stack([s0[3], t_stored], axis=0),
                fuel=jnp.stack([s0[4], st.fuel[1]], axis=0),
                reload_time=jnp.stack([s0[5], t_reload], axis=0),
                h_charges=jnp.stack([s0[6], st.h_charges[1]], axis=0),
                h_reload=jnp.stack([s0[7], st.h_reload[1]], axis=0),
                m_pos=m_pos_out, m_vel=m_vel_out, m_life=m_life_out, m_active=m_active_out,
                time=new_time, terminated=term, truncated=trunc,
                grav_mult=st.grav_mult, target_size=st.target_size,
            )
            return ns, rew

        nxt, r = jax.lax.cond(
            cur.terminated | cur.truncated,
            lambda st: (st, jnp.asarray(0.0, dtype=jnp.float32)),
            _active,
            cur,
        )
        return (nxt, total_r + r), None

    (cur, total_r), _ = jax.lax.scan(_sp_body, (state, jnp.asarray(0.0, dtype=jnp.float32)), keys)
    return cur, total_r, cur.terminated, cur.truncated


# ==============================================================================
# Handcrafted Scripted Benchmark Bots (pure JAX, vmap-able!)
# ==============================================================================

def _lead_aim_vector(obs: EnvObs):
    """Compute analytical lead vector in ego frame (nose is [+1, 0])."""
    p_opp = obs.opp_obs[..., 0:2]
    v_opp = obs.opp_obs[..., 2:4]
    v_self = obs.self_obs[..., 2:4]
    v_rel = v_opp - v_self
    # Solve |p + v_rel * t| = MISSILE_VEL * t via 2-step fixed-point iteration
    dist = jnp.linalg.norm(p_opp, axis=-1, keepdims=True)
    t = jnp.clip(dist / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t
        t = jnp.clip(jnp.linalg.norm(p_lead, axis=-1, keepdims=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t
    # Angle of p_lead in ego coords: remember angUV=[cos(a), -sin(a)] rotated by -ego.ang -> [+1, 0]
    # Turning CCW (action=1, ang+=rate) rotates ego frame so y_ego shifts + (wait: check sign!)
    return p_lead, t[..., 0], dist[..., 0]


def _turn_toward_ego_vec(vec: jnp.ndarray, deadband: float = 0.06) -> jnp.ndarray:
    """
    In SpaceWar ego coordinates:
    angUV = [cos(a), -sin(a)], rotate_pt(diff, -a) maps angUV -> [+1, 0].
    Increasing a (action=1) rotates angUV clockwise in math coords = toward -y in world = toward -y in ego!
    Let's verify: if target is at ego [x, y] with y < 0, increasing a moves angUV toward y < 0 -> action=1!
    If target is at y > 0 -> action=2!
    """
    ang_err = jnp.arctan2(-vec[..., 1], vec[..., 0])  # positive when y < 0 -> needs action=1
    return jnp.where(ang_err > deadband, 1, jnp.where(ang_err < -deadband, 2, 0)).astype(jnp.int32)


def scripted_sniper_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    """Smart Lead-Aim Orbital Sniper + Star Avoidance + Incoming-Missile Evader."""
    p_star = obs.self_obs[..., 0:2]
    v_self = obs.self_obs[..., 2:4]
    star_dist = obs.self_obs[..., 14]
    rad_vel = obs.self_obs[..., 11]  # positive = moving toward star

    # Check immediate missile danger (CPA)
    mp = obs.mh_obs[..., 0:2]
    mv = obs.mh_obs[..., 2:4] - v_self[..., None, :]
    mlife = obs.mh_obs[..., 4] * MISSILE_LIFE
    mv_sq = jnp.sum(mv ** 2, axis=-1) + 1e-12
    t_cpa = jnp.clip(-jnp.sum(mp * mv, axis=-1) / mv_sq, 0.0, mlife)
    cpa_pos = mp + mv * t_cpa[..., None]
    cpa_dist = jnp.linalg.norm(cpa_pos, axis=-1)
    threat = (obs.mh_mask > 0.5) & (cpa_dist < PLAYER_SIZE * 2.2) & (t_cpa < 25.0)
    imminent_hit = jnp.any((obs.mh_mask > 0.5) & (cpa_dist < PLAYER_SIZE * 1.4) & (t_cpa < 9.0), axis=-1)

    # Star danger check
    star_danger = (star_dist < 0.22) & (rad_vel > 0.0)
    # Tangential escape vector away from star
    away_star = -p_star
    tang_vec = jnp.stack([-p_star[..., 1], p_star[..., 0]], axis=-1)
    escape_vec = away_star + 0.7 * tang_vec

    # Lead aim at opponent
    p_lead, t_int, dist = _lead_aim_vector(obs)
    aim_ang_err = jnp.abs(jnp.arctan2(-p_lead[..., 1], p_lead[..., 0]))
    opp_in_h = obs.opp_obs[..., 15] > 0.5

    desired_vec = jnp.where(star_danger[..., None], escape_vec, p_lead)
    turn = _turn_toward_ego_vec(desired_vec, deadband=0.07)

    # Thrust if escaping star, or facing away from star and too slow, or dodging threat
    facing_escape = jnp.sum(escape_vec * jnp.array([1.0, 0.0]), axis=-1) > 0.0
    need_speed = (obs.self_obs[..., 13] < 0.0012) & (p_star[..., 0] < 0.0)
    thrust = jnp.where(
        (star_danger & facing_escape) | jnp.any(threat, axis=-1) | need_speed,
        1, 0,
    ).astype(jnp.int32)

    shoot = jnp.where(
        (~opp_in_h) & (aim_ang_err < 0.14) & (t_int < MISSILE_LIFE * 0.85) & (~star_danger),
        1, 0,
    ).astype(jnp.int32)

    hspace = jnp.where(
        imminent_hit | ((star_dist < 0.08) & (rad_vel > 0.001)),
        1, 0,
    ).astype(jnp.int32)

    return jnp.stack([thrust, turn, shoot, hspace], axis=-1)


def scripted_rusher_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    """Aggressive close-quarters rusher that thrusts straight toward opponent and spams missiles."""
    p_star = obs.self_obs[..., 0:2]
    star_dist = obs.self_obs[..., 14]
    rad_vel = obs.self_obs[..., 11]
    star_danger = (star_dist < 0.16) & (rad_vel > 0.0)

    p_lead, t_int, dist = _lead_aim_vector(obs)
    desired_vec = jnp.where(star_danger[..., None], -p_star, p_lead)
    turn = _turn_toward_ego_vec(desired_vec, deadband=0.08)
    aim_err = jnp.abs(jnp.arctan2(-desired_vec[..., 1], desired_vec[..., 0]))
    thrust = jnp.where((aim_err < 0.5) & ((dist > 0.18) | star_danger), 1, 0).astype(jnp.int32)
    shoot = jnp.where((obs.opp_obs[..., 15] < 0.5) & (aim_err < 0.22) & (t_int < MISSILE_LIFE * 0.9), 1, 0).astype(jnp.int32)
    hspace = jnp.where((star_dist < 0.07) & (rad_vel > 0.001), 1, 0).astype(jnp.int32)
    return jnp.stack([thrust, turn, shoot, hspace], axis=-1)


def scripted_random_bot(obs: EnvObs, rng: jnp.ndarray) -> jnp.ndarray:
    k0, k1, k2, k3 = jax.random.split(rng, 4)
    shape = obs.self_obs.shape[:-1]
    return jnp.stack([
        jax.random.randint(k0, shape, 0, 2),
        jax.random.randint(k1, shape, 0, 3),
        jax.random.randint(k2, shape, 0, 2),
        jax.random.randint(k3, shape, 0, 2),
    ], axis=-1).astype(jnp.int32)
