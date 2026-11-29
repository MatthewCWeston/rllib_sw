"""
Batched, GPU-resident re-implementation of environments/SW_1v1_env.py (egocentric, aug_obs=True,
stochastic_hspace=True).

Every rule of the original is reproduced (update order, reload timing, hyperspace freeze/immunity/re-entry,
star collisions with PLAYER_SIZE for ships and STAR_SIZE for missiles, unwrapped hit-distance checks,
self-hits, draw on simultaneous elimination, early truncation when random_orbit_prob > 0, ...).
Only the random number streams differ. fastsw/test_env.py checks it step-by-step against the original.

Layout: N envs x 2 ships. Missiles live in a ring buffer of K slots per ship (at most 6 can be alive at
once: life 96 physics steps, one shot per 17 physics steps).

Resets are *delayed by one call*: when an episode ends at step t, the observation returned is the final
(pre-reset) observation, so the trainer can bootstrap truncated episodes with V(final obs). On the next
call to step(), finished envs are reset instead of being stepped, and `valid` is False for them.
"""
import math
import torch

from environments.SpaceWar_constants import (
    WRAP_BOUND, NUM_MISSILES, MISSILE_VEL, MISSILE_LIFE, MISSILE_RELOAD_TIME, SHIP_FUEL, SHIP_TURN_RATE,
    SHIP_ACC, GRAV_CONST, PLAYER_SIZE, STAR_SIZE, HYPERSPACE_CHARGES, HYPERSPACE_RECHARGE,
    HYPERSPACE_REENTRY, S_HSPACE_MAXSPEED,
)

WB = WRAP_BOUND
H_EXIT = HYPERSPACE_RECHARGE - HYPERSPACE_REENTRY  # 128: h_reload above this means "in hyperspace"
DEG = math.pi / 180.0
SELF_DIM, OPP_DIM, MSL_DIM = 16, 22, 9
STATE_KEYS = ("pos", "vel", "ang", "stored", "fuel", "reload", "hch", "hrl",
              "m_pos", "m_vel", "m_life", "m_act", "m_cnt", "time")
N_RND_PHYS = 6   # uniforms per ship per physics step
N_RND_RESET = 9  # uniforms per env per reset


def wrap_(p):
    """Single wrap per axis, exactly like SpaceWar_objects.wrap (elementwise)."""
    return torch.where(p > WB, p - 2 * WB, torch.where(p < -WB, p + 2 * WB, p))


def rot_neg(x, y, ang):
    """rotate_pt((x, y), -ang) with ang in degrees."""
    a = ang * DEG
    ca, sa = torch.cos(a), torch.sin(a)
    return x * ca - y * sa, y * ca + x * sa


def raycast(px, py, ang):
    """Vectorised gr_helper(p, a): signed distance along a line through p to the nearest arena edge."""
    a = ang * DEG
    m = torch.tan(a) + 1e-12
    i = py - m * px
    xs = torch.stack([(WB - i) / m, (-WB - i) / m, torch.full_like(px, WB), torch.full_like(px, -WB)], -1)
    ys = torch.stack([torch.full_like(px, WB), torch.full_like(px, -WB), m * WB + i, -m * WB + i], -1)
    d2 = (xs - px[..., None]) ** 2 + (ys - py[..., None]) ** 2
    c = torch.cos(a)[..., None]
    signs = torch.sign(xs - px[..., None]) * torch.sign(torch.cat([-c, -c, c, c], -1))
    ix = torch.argmin(d2, dim=-1, keepdim=True)
    return torch.sqrt(d2.gather(-1, ix)).squeeze(-1) * signs.gather(-1, ix).squeeze(-1)


# ---------------------------------------------------------------------------------------------- core
def reset_state(s, mask, u, random_orbit_prob):
    """Reset envs where mask is True. u: (N, 9) uniforms. Returns (new state, random_start flags)."""
    pos = s["pos"]
    N, dev, dt = pos.shape[0], pos.device, pos.dtype
    m1, m2 = mask[:, None], mask[:, None, None]
    fpos = (torch.tensor([[-.5, -.5], [.5, .5]], device=dev, dtype=dt) * WB).expand(N, 2, 2)
    fang = torch.tensor([0., 180.], device=dev, dtype=dt).expand(N, 2)
    full = torch.ones(N, 2, device=dev, dtype=dt)
    # random opposing orbits (SW_1v1_env.random_orbits)
    rnd = u[:, 0] < random_orbit_prob
    r = torch.sqrt(0.4 + 0.6 * u[:, 1]) * WB
    p_ang = u[:, 2] * 2 * math.pi
    px, py = torch.cos(p_ang) * r, torch.sin(p_ang) * r
    r_p = r / 2 + (r / 2) * u[:, 3]  # uniform(max(PLAYER_SIZE*2+STAR_SIZE, r/2), r); r >= 0.447 so max is r/2
    ecc = (r - r_p) / (r + r_p)
    v_mag = torch.sqrt((1 - ecc) * GRAV_CONST / ((1 + ecc) * r))
    v_angle = torch.atan2(py, px) + math.pi / 2 * torch.sign(u[:, 4] - 0.5)
    vx, vy = torch.cos(v_angle) * v_mag, torch.sin(v_angle) * v_mag
    facing = u[:, 5] * 360.0
    rpos = torch.stack([torch.stack([px, py], -1), torch.stack([-px, -py], -1)], 1)
    rvel = torch.stack([torch.stack([vx, vy], -1), torch.stack([-vx, -vy], -1)], 1)
    rang = torch.stack([facing, facing + 180.0], 1)
    rstored = torch.ceil(NUM_MISSILES * (0.05 + 0.95 * u[:, 6]))[:, None].expand(N, 2)
    rhch = torch.ceil(HYPERSPACE_CHARGES * (0.05 + 0.95 * u[:, 7]))[:, None].expand(N, 2)
    rfuel = torch.ceil(SHIP_FUEL * (0.25 + 0.75 * u[:, 8]))[:, None].expand(N, 2)
    r1, r2 = rnd[:, None], rnd[:, None, None]
    n = dict(s)
    n["pos"] = torch.where(m2, torch.where(r2, rpos, fpos), s["pos"])
    n["vel"] = torch.where(m2, torch.where(r2, rvel, torch.zeros_like(rvel)), s["vel"])
    n["ang"] = torch.where(m1, torch.where(r1, rang, fang), s["ang"])
    n["stored"] = torch.where(m1, torch.where(r1, rstored, full * NUM_MISSILES), s["stored"])
    n["fuel"] = torch.where(m1, torch.where(r1, rfuel, full * SHIP_FUEL), s["fuel"])
    n["hch"] = torch.where(m1, torch.where(r1, rhch, full * HYPERSPACE_CHARGES), s["hch"])
    n["reload"] = torch.where(m1, torch.zeros_like(s["reload"]), s["reload"])
    n["hrl"] = torch.where(m1, torch.zeros_like(s["hrl"]), s["hrl"])
    n["m_act"] = s["m_act"] & ~m2
    n["m_cnt"] = torch.where(m1, torch.zeros_like(s["m_cnt"]), s["m_cnt"])
    n["time"] = torch.where(mask, torch.zeros_like(s["time"]), s["time"])
    return n, rnd


def physics(s, act, live, u):
    """One physics update (SW_1v1_env.update) for envs where `live` is True.
    act: (N, 2, 4) long; u: (N, 2, 6) uniforms. Returns (new state, eliminated (N, 2) bool)."""
    dt = s["pos"].dtype
    K = s["m_act"].shape[-1]
    live1 = live[:, None]
    pos, vel, ang = s["pos"], s["vel"], s["ang"]
    # ---------------- ships (Ship.update), both ships in parallel
    had_h = s["hrl"] > 0
    hrl = torch.where(had_h, torch.clamp(s["hrl"] - 1, min=0), s["hrl"])
    exiting = had_h & (hrl <= H_EXIT) & (hrl + 1 > H_EXIT)
    frozen = had_h & (hrl > H_EXIT)
    fail = exiting & (u[..., 0] > s["hch"] / HYPERSPACE_CHARGES)
    succ = exiting & ~fail & live1
    npos = (u[..., 1:3] * 2 - 1) * WB
    vang = u[..., 3] * 2 * math.pi
    nvel = torch.stack([torch.cos(vang), -torch.sin(vang)], -1) * (u[..., 4] * S_HSPACE_MAXSPEED)[..., None]
    pos = torch.where(succ[..., None], npos, pos)
    vel = torch.where(succ[..., None], nvel, vel)
    ang = torch.where(succ, u[..., 5] * 360.0, ang)
    f2 = (fail & live1)[..., None]
    pos = torch.where(f2, torch.zeros_like(pos), pos)
    vel = torch.where(f2, torch.zeros_like(vel), vel)
    acting = live1 & ~frozen & ~fail
    a_th, a_turn, a_sh, a_h = act[..., 0], act[..., 1], act[..., 2], act[..., 3]
    # thrust (heading before this step's turn)
    a_rad = ang * DEG
    thrust = acting & (a_th == 1) & (s["fuel"] > 0)
    tf = thrust.to(dt) * SHIP_ACC
    vel = vel + torch.stack([torch.cos(a_rad) * tf, -torch.sin(a_rad) * tf], -1)
    fuel = torch.where(thrust, torch.clamp(s["fuel"] - 1, min=0), s["fuel"])
    # turn (angle left unwrapped, exactly like the original; use float64 envs for bit-exactness)
    turn = (acting & (a_turn == 1)).to(dt) - (acting & (a_turn == 2)).to(dt)
    ang = ang + SHIP_TURN_RATE * turn
    a_rad = ang * DEG
    uv = torch.stack([torch.cos(a_rad), -torch.sin(a_rad)], -1)
    # shoot (spawn at the pre-move position, with the post-thrust velocity)
    fire = acting & (a_sh == 1) & (s["stored"] > 0) & (s["reload"] <= 0)
    reload = torch.where(fire, torch.full_like(s["reload"], MISSILE_RELOAD_TIME),
                         torch.where(acting, torch.clamp(s["reload"] - 1, min=0), s["reload"]))
    stored = s["stored"] - fire.to(dt)
    slot = torch.remainder(s["m_cnt"], K)
    new_slot = (torch.arange(K, device=pos.device) == slot[..., None]) & fire[..., None]  # (N, 2, K)
    ns2 = new_slot[..., None]
    m_pos = torch.where(ns2, (pos + uv * PLAYER_SIZE)[:, :, None, :], s["m_pos"])
    m_vel = torch.where(ns2, (vel + uv * MISSILE_VEL)[:, :, None, :], s["m_vel"])
    m_life = torch.where(new_slot, torch.full_like(s["m_life"], MISSILE_LIFE), s["m_life"])
    m_act = s["m_act"] | new_slot
    m_cnt = s["m_cnt"] + fire.long()
    # hyperspace activation
    hjump = acting & (s["hch"] > 0) & (hrl == 0) & (a_h == 1)
    hrl = torch.where(hjump, torch.full_like(hrl, HYPERSPACE_RECHARGE), hrl)
    hch = s["hch"] - hjump.to(dt)
    # move, clip, wrap, gravity
    a2 = acting[..., None]
    pos = torch.where(a2, wrap_(pos + vel), pos)
    vel = torch.where(a2, torch.clamp(vel, -1.0, 1.0), vel)
    r2 = (pos[..., 0] ** 2 + pos[..., 1] ** 2).clamp(min=1e-12)
    vel = torch.where(a2, vel - pos * (GRAV_CONST / r2 ** 1.5)[..., None], vel)
    # star collision for ships (every live ship, incl. frozen ones and failed re-entries at the star)
    elim = live1 & (torch.sqrt(pos[..., 0] ** 2 + pos[..., 1] ** 2) < PLAYER_SIZE)
    hrl = torch.where(live1, hrl, s["hrl"])
    # ---------------- missiles (Missile.update), both owners in parallel
    mlive = m_act & live[:, None, None]
    mp = torch.where(mlive[..., None], m_pos + m_vel, m_pos)
    in_h = hrl > H_EXIT  # ships in hyperspace can't be hit
    d = mp[:, :, :, None, :] - pos[:, None, None, :, :]  # (N, owner, K, target, 2) -- not wrapped (as original)
    hits = (torch.sqrt(d[..., 0] ** 2 + d[..., 1] ** 2) < PLAYER_SIZE) & ~in_h[:, None, None, :] & mlive[..., None]
    hit0 = hits[..., 0]
    hit1 = hits[..., 1] & ~hit0  # a missile only ever hits the first ship it overlaps
    star = mlive & ~hit0 & ~hit1 & (torch.sqrt(mp[..., 0] ** 2 + mp[..., 1] ** 2) < STAR_SIZE)
    survive = mlive & ~hit0 & ~hit1 & ~star
    mp = torch.where(survive[..., None], wrap_(mp), mp)
    m_life = torch.where(survive, m_life - 1, m_life)
    m_act = torch.where(mlive, survive & (m_life > 0), m_act)
    elim = elim | torch.stack([hit0.flatten(1).any(1), hit1.flatten(1).any(1)], 1)
    n = dict(pos=pos, vel=vel, ang=ang, stored=stored, fuel=fuel, reload=reload, hch=hch, hrl=hrl,
             m_pos=mp, m_vel=m_vel, m_life=m_life, m_act=m_act, m_cnt=m_cnt, time=s["time"] + live.to(dt))
    return n, elim


def env_step(s, needs_reset, actions, u_phys, u_reset, repeats, max_time, early_trunc, random_orbit_prob):
    """Delayed-reset agent step. Returns (state, rewards (N,2), term, trunc, valid, random_start_flags_or_None)."""
    s, rnd = reset_state(s, needs_reset, u_reset, random_orbit_prob)
    live = ~needs_reset
    N, dt = live.shape[0], s["pos"].dtype
    rewards = torch.zeros(N, 2, device=live.device, dtype=dt)
    term = torch.zeros_like(live)
    trunc = torch.zeros_like(live)
    for k in range(repeats):
        s, elim = physics(s, actions, live, u_phys[k])
        any_e = elim.any(1)
        r = elim[:, 1].to(dt) - elim[:, 0].to(dt)  # +1 for ship 0 if ship 1 died, -1 if ship 0 died, 0 if both
        rewards = torch.where(any_e[:, None], torch.stack([r, -r], 1), rewards)
        tr = s["time"] >= max_time
        if early_trunc:
            tr = tr | (~s["m_act"].flatten(1).any(1) & (s["stored"][:, 0] == 0) & (s["stored"][:, 1] == 0))
        term = term | (live & any_e)
        trunc = trunc | (live & tr & ~any_e)
        live = live & ~any_e & ~tr
    return s, rewards, term, trunc, ~needs_reset, rnd


def observe(s):
    """Egocentric augmented observations for both observers ([:, i] is ship i's view).
    Returns dict: self (N,2,16), opp (N,2,22), mf/mh (N,2,K,9), mf_mask/mh_mask (N,2,K)."""
    pos, vel, ang = s["pos"], s["vel"], s["ang"]
    dt = pos.dtype
    px, py, vx, vy = pos[..., 0], pos[..., 1], vel[..., 0], vel[..., 1]
    floats = torch.stack([s["stored"] / NUM_MISSILES, s["reload"] / MISSILE_RELOAD_TIME, s["fuel"] / SHIP_FUEL,
                          s["hch"] / HYPERSPACE_CHARGES, s["hrl"] / HYPERSPACE_RECHARGE], -1)
    star_dist = torch.sqrt(px ** 2 + py ** 2)
    sd = star_dist.clamp(min=1e-6)
    sux, suy = -px / sd, -py / sd
    aug = torch.stack([sux * vx + suy * vy, suy * vx - sux * vy, torch.sqrt(vx ** 2 + vy ** 2), star_dist,
                       (s["hrl"] > H_EXIT).to(dt)], -1)
    # ---- self
    sx, sy = rot_neg(-px, -py, ang)
    evx, evy = rot_neg(vx, vy, ang)  # observer velocity in its own frame
    rc = torch.stack([raycast(px, py, ang), raycast(px, py, ang - 90.0)], -1)
    o_self = torch.cat([torch.stack([sx, sy, evx, evy], -1), rc, floats, aug], -1).clamp(-1, 1)
    # ---- opponent (observer i sees ship 1-i)
    ox, oy, ovx, ovy, oang = px.flip(1), py.flip(1), vx.flip(1), vy.flip(1), ang.flip(1)
    rpx, rpy = rot_neg(wrap_(ox - px), wrap_(oy - py), ang)
    ang_to_obs = torch.atan2(rpx, rpy) / DEG
    oa = oang * DEG
    auvx, auvy = rot_neg(torch.cos(oa), -torch.sin(oa), ang + ang_to_obs)
    rvx, rvy = rot_neg(ovx, ovy, ang)
    stx, sty = rot_neg(-ox, -oy, ang)
    dist = torch.sqrt(rpx ** 2 + rpy ** 2)
    dd = torch.where(dist != 0, dist, torch.ones_like(dist))  # p / dist if dist != 0 else p (== 0)
    bx, by = rpx / dd, rpy / dd
    closing = (bx * (rvx - evx) + by * (rvy - evy)) / 2
    o_opp = torch.cat([torch.stack([rpx, rpy, rvx, rvy, auvx, auvy], -1), floats.flip(1), aug.flip(1),
                       torch.stack([stx, sty, bx, by, dist, closing], -1)], -1).clamp(-1, 1)
    # ---- missiles
    def missiles(hostile):
        own = s["m_act"].flip(1) if hostile else s["m_act"]
        mpos = s["m_pos"].flip(1) if hostile else s["m_pos"]
        mvel = s["m_vel"].flip(1) if hostile else s["m_vel"]
        life = s["m_life"].flip(1) if hostile else s["m_life"]
        e_ang = ang[..., None]
        mx, my = rot_neg(wrap_(mpos[..., 0] - px[..., None]), wrap_(mpos[..., 1] - py[..., None]), e_ang)
        mvx, mvy = rot_neg(mvel[..., 0], mvel[..., 1], e_ang)
        mdist = torch.sqrt(mx ** 2 + my ** 2)
        mdd = mdist.clamp(min=1e-12)
        mclose = (mx / mdd * (mvx - evx[..., None]) + my / mdd * (mvy - evy[..., None])) / 2
        a_obs = torch.atan2(mx, my) / DEG
        vn = torch.sqrt(mvx ** 2 + mvy ** 2).clamp(min=1e-12)
        mbx, mby = rot_neg(mvx / vn, mvy / vn, a_obs)
        o = torch.stack([mx, my, mvx, mvy, life / MISSILE_LIFE, mbx, mby, mdist, mclose], -1)
        return torch.where(own[..., None], o, torch.zeros_like(o)), own
    mf, mf_mask = missiles(False)
    mh, mh_mask = missiles(True)
    return {"self": o_self, "opp": o_opp, "mf": mf, "mf_mask": mf_mask, "mh": mh, "mh_mask": mh_mask}


# ---------------------------------------------------------------------------------------------- wrapper
class BatchedSW:
    """Stateful wrapper around the functional core. step() is sync-free (optionally torch.compile'd)."""

    def __init__(self, n_envs, device="cuda", dtype=torch.float64, speed=5, ep_length=4096,
                 random_orbit_prob=0.0, max_missiles=6, seed=0, compile=False, obs_dtype=torch.float32):
        self.N, self.dev, self.dt = n_envs, torch.device(device), dtype
        self.repeats, self.max_time = int(speed), ep_length
        self.random_orbit_prob = float(random_orbit_prob)
        self.early_trunc = self.random_orbit_prob > 0
        self.K = max_missiles
        self.obs_dtype = obs_dtype
        self.gen = torch.Generator(device=self.dev)
        self.gen.manual_seed(seed)
        N, K, z = n_envs, self.K, dict(device=self.dev, dtype=dtype)
        self.s = dict(pos=torch.zeros(N, 2, 2, **z), vel=torch.zeros(N, 2, 2, **z), ang=torch.zeros(N, 2, **z),
                      stored=torch.zeros(N, 2, **z), fuel=torch.zeros(N, 2, **z), reload=torch.zeros(N, 2, **z),
                      hch=torch.zeros(N, 2, **z), hrl=torch.zeros(N, 2, **z),
                      m_pos=torch.zeros(N, 2, K, 2, **z), m_vel=torch.zeros(N, 2, K, 2, **z),
                      m_life=torch.zeros(N, 2, K, **z),
                      m_act=torch.zeros(N, 2, K, dtype=torch.bool, device=self.dev),
                      m_cnt=torch.zeros(N, 2, dtype=torch.long, device=self.dev), time=torch.zeros(N, **z))
        self.needs_reset = torch.ones(N, dtype=torch.bool, device=self.dev)
        self.random_start = torch.zeros(N, dtype=torch.bool, device=self.dev)
        self._step = env_step
        self._obs = observe
        if compile:
            self._step = torch.compile(env_step, dynamic=False)
            self._obs = torch.compile(observe, dynamic=False)
        # Bring every env to its initial state (as reset() would)
        self.s, self.random_start = reset_state(self.s, self.needs_reset, self._rand(N, N_RND_RESET),
                                                self.random_orbit_prob)
        self.needs_reset = torch.zeros(N, dtype=torch.bool, device=self.dev)

    def _rand(self, *shape):
        return torch.rand(*shape, generator=self.gen, device=self.dev, dtype=self.dt)

    def obs(self, dtype=torch.float32):
        return _cast(self._obs(self.s), dtype)

    def step(self, actions):
        """actions (N, 2, 4) long -> obs, rewards (N, 2), terminated (N,), truncated (N,), valid (N,)."""
        u_phys = self._rand(self.repeats, self.N, 2, N_RND_PHYS)
        u_reset = self._rand(self.N, N_RND_RESET)
        was_reset = self.needs_reset
        s, rew, term, trunc, valid, rnd = self._step(self.s, self.needs_reset, actions, u_phys, u_reset,
                                                     self.repeats, self.max_time, self.early_trunc,
                                                     self.random_orbit_prob)
        self.s = s
        self.random_start = torch.where(was_reset, rnd, self.random_start)
        self.needs_reset = term | trunc
        return _cast(self._obs(s), self.obs_dtype), rew.float(), term, trunc, valid


def _cast(o, dtype):
    return {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in o.items()}
