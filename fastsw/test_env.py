"""
Lockstep test: fastsw.env (float64) vs environments/SW_1v1_env.py.
Each episode: reset the original, copy its state into the batched env, then drive both with the same random
actions. The original's RNG is replaced by a stub that serves the exact uniforms the batched env consumes,
so hyperspace re-entries (and catastrophic failures) must also agree.

    python -m fastsw.test_env --episodes 60
"""
import argparse
import numpy as np
import torch

from environments.SW_1v1_env import SW_1v1_env
from environments import SpaceWar_objects as SWO
from environments.SpaceWar_constants import WRAP_BOUND, S_HSPACE_MAXSPEED
from fastsw.env import BatchedSW, observe, N_RND_PHYS


class StubRNG:
    """Serves the uniforms of the current (substep, ship) in the order Ship.update consumes them."""
    def __init__(self):
        self.u, self.k, self.ship, self.call = None, 0, 0, 0

    def uniform(self, low=0.0, high=1.0, size=None):
        u = self.u[self.k, self.ship]
        c = self.call
        self.call += 1
        if c == 0:
            assert size is None and low == 0.0 and high == 1.0
            return float(u[0])
        if c == 1:
            assert size == (2,)
            return low + (high - low) * u[1:3].copy()
        idx = {2: 3, 3: 4, 4: 5}[c]
        return low + (high - low) * float(u[idx])


def install_hooks(env, stub):
    orig_update = SWO.Ship.update

    def ship_update(self, action, missiles, speed, grav_multiplier=1., rng=None):
        stub.ship = 0 if self is env.playerShips[0] else 1
        stub.call = 0
        return orig_update(self, action, missiles, speed, grav_multiplier, rng)
    SWO.Ship.update = ship_update
    orig_env_update = env.update

    def env_update(actions):
        orig_env_update(actions)
        stub.k += 1
    env.update = env_update
    return orig_update


def copy_state(env, b):
    s = b.s
    for i, sh in enumerate(env.playerShips):
        s["pos"][0, i] = torch.tensor(sh.pos, dtype=torch.float64)
        s["vel"][0, i] = torch.tensor(sh.vel, dtype=torch.float64)
        s["ang"][0, i] = float(sh.ang) % 360.0
        s["stored"][0, i] = float(sh.stored_missiles)
        s["fuel"][0, i] = float(sh.fuel)
        s["reload"][0, i] = float(sh.reloadTime)
        s["hch"][0, i] = float(sh.h_charges)
        s["hrl"][0, i] = float(sh.h_reload)
    s["m_act"][:] = False
    s["m_cnt"][:] = 0
    s["time"][0] = float(env.time)
    b.needs_reset[:] = False


def missiles_of(b, owner):
    """Active missiles of `owner`, oldest first (ring-buffer order)."""
    s = b.s
    K = b.K
    n = int(s["m_cnt"][0, owner])
    out = []
    for j in range(max(0, n - K), n):
        k = j % K
        if bool(s["m_act"][0, owner, k]):
            out.append((s["m_pos"][0, owner, k].cpu().numpy(), s["m_vel"][0, owner, k].cpu().numpy(),
                        float(s["m_life"][0, owner, k])))
    return out


def compare(env, b, tol, where):
    s = b.s
    errs = []
    for i, sh in enumerate(env.playerShips):
        def chk(name, a, c):
            a, c = np.asarray(a, dtype=np.float64), np.asarray(c, dtype=np.float64)
            if not np.allclose(a, c, atol=tol, rtol=0):
                errs.append(f"{where} ship{i} {name}: orig={a} fast={c}")
        chk("pos", sh.pos, s["pos"][0, i].cpu().numpy())
        chk("vel", sh.vel, s["vel"][0, i].cpu().numpy())
        da = (float(sh.ang) - float(s["ang"][0, i])) % 360.0
        if min(da, 360 - da) > 1e-6:
            errs.append(f"{where} ship{i} ang: orig={sh.ang % 360} fast={float(s['ang'][0, i])}")
        chk("stored", sh.stored_missiles, s["stored"][0, i].item())
        chk("fuel", sh.fuel, s["fuel"][0, i].item())
        chk("reload", sh.reloadTime, s["reload"][0, i].item())
        chk("hch", sh.h_charges, s["hch"][0, i].item())
        chk("hrl", sh.h_reload, s["hrl"][0, i].item())
        om, fm = env.missiles[i], missiles_of(b, i)
        if len(om) != len(fm):
            errs.append(f"{where} ship{i} n_missiles orig={len(om)} fast={len(fm)}")
        else:
            for m, (p, v, life) in zip(om, fm):
                chk("m_pos", m.pos, p)
                chk("m_vel", m.vel, v)
                chk("m_life", m.life, life)
    return errs


def compare_obs(obs_o, b, tol, where):
    o = observe(b.s)
    errs = []
    for i in range(2):
        for key, fk in (("self", "self"), ("opponent", "opp")):
            a, c = obs_o[i][key], o[fk][0, i].cpu().numpy()
            if not np.allclose(a, c, atol=tol, rtol=0):
                errs.append(f"{where} obs[{i}][{key}] max err {np.abs(a - c).max():.3e} idx {np.argmax(np.abs(a - c))}")
        for key, fk, owner in (("missiles_friendly", "mf", i), ("missiles_hostile", "mh", 1 - i)):
            enc = obs_o[i][key]
            n = int(enc[:32].sum())
            orig = enc[32:].reshape(32, 9)[:n]
            # fast missiles in ring-buffer (oldest-first) order
            s = b.s
            K = b.K
            cnt = int(s["m_cnt"][0, owner])
            rows = []
            for j in range(max(0, cnt - K), cnt):
                k = j % K
                if bool(s["m_act"][0, owner, k]):
                    rows.append(o[fk][0, i, k].cpu().numpy())
            rows = np.array(rows).reshape(-1, 9)
            if rows.shape != orig.shape:
                errs.append(f"{where} obs[{i}][{key}] count orig={orig.shape[0]} fast={rows.shape[0]}")
            elif rows.size and not np.allclose(orig, rows, atol=max(tol, 2e-7), rtol=0):  # original encodes missiles as float32
                errs.append(f"{where} obs[{i}][{key}] max err {np.abs(orig - rows).max():.3e}")
    return errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-steps", type=int, default=900)
    ap.add_argument("--p-hyper", type=float, default=0.03)
    ap.add_argument("--random-orbit-prob", type=float, default=0.75)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    cfg = {"speed": 5.0, "ep_length": 4096, "aug_obs": True, "random_orbit_prob": args.random_orbit_prob,
           "stochastic_hspace": True}
    env = SW_1v1_env(cfg)
    stub = StubRNG()
    install_hooks(env, stub)
    b = BatchedSW(1, device="cuda", dtype=torch.float64, random_orbit_prob=args.random_orbit_prob, seed=1)
    tol = 1e-9
    n_fail = 0
    stats = dict(steps=0, term=0, trunc=0, hyper=0, fails=0, missiles=0, draws=0)
    for ep in range(args.episodes):
        env.rng = np.random.default_rng(args.seed * 1000 + ep)
        obs_o, _ = env.reset()
        env.rng = stub
        copy_state(env, b)
        errs = compare_obs(obs_o, b, tol, f"ep{ep} reset")
        # Mix of behaviours: hold-heavy random policies with different thrust/shoot propensities
        p = rng.uniform(0.1, 0.9, size=(2, 3))
        for t in range(args.max_steps):
            a = np.zeros((2, 4), dtype=np.int64)
            for i in range(2):
                a[i, 0] = rng.random() < p[i, 0]
                a[i, 1] = rng.choice(3, p=[1 - p[i, 1], p[i, 1] / 2, p[i, 1] / 2])
                a[i, 2] = rng.random() < p[i, 2]
                a[i, 3] = rng.random() < args.p_hyper
            u = rng.random((b.repeats, 1, 2, N_RND_PHYS))
            stub.u, stub.k = u[:, 0], 0
            hrl_before = [sh.h_reload for sh in env.playerShips]
            obs_o, r_o, te_o, tr_o, _ = env.step({0: a[0], 1: a[1]})
            # drive the batched env with the same uniforms
            ut = torch.tensor(u, dtype=torch.float64, device="cuda")
            from fastsw.env import env_step
            s, rew, term, trunc, valid, _ = env_step(b.s, b.needs_reset, torch.tensor(a, device="cuda")[None],
                                                    ut, torch.rand(1, 9, dtype=torch.float64, device="cuda"),
                                                    b.repeats, b.max_time, b.early_trunc, b.random_orbit_prob)
            b.s = s
            stats["steps"] += 1
            stats["hyper"] += sum(1 for i in range(2) if a[i, 3] and hrl_before[i] == 0 and env.playerShips[i].h_charges >= 0)
            stats["missiles"] = max(stats["missiles"], len(env.missiles[0]), len(env.missiles[1]))
            errs += compare(env, b, tol, f"ep{ep} t{t}")
            if not (te_o["__all__"] or tr_o["__all__"]):
                errs += compare_obs(obs_o, b, tol, f"ep{ep} t{t}")
            ro = np.array([r_o[0], r_o[1]], dtype=np.float64)
            rf = rew[0].cpu().numpy()
            if not np.allclose(ro, rf):
                errs.append(f"ep{ep} t{t} reward orig={ro} fast={rf}")
            if bool(te_o["__all__"]) != bool(term[0]) or bool(tr_o["__all__"] and not te_o["__all__"]) != bool(trunc[0]):
                errs.append(f"ep{ep} t{t} done orig=({te_o['__all__']},{tr_o['__all__']}) fast=({bool(term[0])},{bool(trunc[0])})")
            if errs:
                break
            if te_o["__all__"] or tr_o["__all__"]:
                stats["term"] += int(te_o["__all__"])
                stats["trunc"] += int(tr_o["__all__"] and not te_o["__all__"])
                stats["draws"] += int(te_o["__all__"] and r_o[0] == 0)
                break
        if errs:
            n_fail += 1
            print(f"episode {ep}: {len(errs)} mismatches, first few:")
            for e in errs[:8]:
                print("   ", e)
    print(f"{args.episodes - n_fail}/{args.episodes} episodes matched exactly (tol {tol}). stats={stats}")


if __name__ == "__main__":
    main()
