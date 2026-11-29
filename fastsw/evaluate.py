"""
Fast batched evaluation in the GPU env. Many (A, B) matchups run in one BatchedSW: each matchup gets n envs,
each env plays exactly one game; side 0 / side 1 networks are evaluated with stacked parameters.
Agents play in their native (training-time) mode: sampled actions + seeded dropout, like RLlib's explore=True.

    python -m fastsw.evaluate --agents checkpoints_release/1110 checkpoints_release/1111 checkpoints_release/pfsp \
        --games 1024
"""
import argparse
import itertools
import os
import time
import numpy as np
import torch

from fastsw.env import BatchedSW
from fastsw.model import SWNet, actor_logits, sample_actions, stack_params

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def load_agent(path, device="cuda"):
    """RLlib checkpoint dir or a fastsw .pt file -> (name, actor param dict, dropout p, id_shift)."""
    if path.endswith(".pt"):
        ck = torch.load(path, map_location=device)
        net = SWNet(**ck["cfg"]).to(device)
        net.load_state_dict(ck["state"], strict=False)
        name = os.path.splitext(os.path.basename(path))[0]
    else:
        net = SWNet.from_rllib(os.path.abspath(path), device=device)
        name = os.path.basename(os.path.normpath(path))
    p = {k: v.detach().clone() for k, v in net.actor_params().items()}
    return name, p, net.cfg["dropout"]


def _obs_side(o, side, G):
    return {k: v[:, side].reshape(G, -1, *v.shape[2:]) for k, v in o.items()}


@torch.no_grad()
def play(pairs, params, n, p_drop=0.1, random_orbit_prob=0.0, seed=0, greedy=False, max_steps=900):
    """pairs: list of (i, j) indices into params (list of actor param dicts). Side 0 = i, side 1 = j.
    Returns array (len(pairs), 3) of [wins_i, draws, wins_j]."""
    G = len(pairs)
    env = BatchedSW(G * n, random_orbit_prob=random_orbit_prob, seed=seed, compile=True)
    P0 = stack_params([params[i] for i, _ in pairs])
    P1 = stack_params([params[j] for _, j in pairs])
    o = env.obs()
    done = torch.zeros(G * n, dtype=torch.bool, device="cuda")
    res = torch.zeros(G * n, dtype=torch.long, device="cuda")  # 0 win side0, 1 draw, 2 win side1
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed + 12345)
    for t in range(max_steps):
        acts = []
        for side, P in ((0, P0), (1, P1)):
            s = torch.randint(0, 0x7FFFFFFF, (G, n), device="cuda", generator=gen)
            lg = actor_logits(P, _obs_side(o, side, G), s if p_drop > 0 else None, p_drop)
            a, _ = sample_actions(lg.reshape(G * n, -1), greedy=greedy)
            acts.append(a)
        o, r, term, trunc, valid = env.step(torch.stack(acts, 1))
        fin = (term | trunc) & valid & ~done
        outcome = torch.where(r[:, 0] > 0, 0, torch.where(r[:, 0] < 0, 2, 1))
        res = torch.where(fin, outcome, res)
        done = done | fin
        if t % 50 == 49 and bool(done.all()):
            break
    res = res.view(G, n)
    out = torch.stack([(res == k).sum(1) for k in range(3)], 1).cpu().numpy()
    return out


def bradley_terry(names, W, iters=2000):
    """W[i, j] = number of wins of i over j (draws count half to each). Returns log-skill (Elo-like, 400 scale)."""
    n = len(names)
    s = np.ones(n)
    for _ in range(iters):
        prev = s.copy()
        for i in range(n):
            num = sum(W[i, j] * s[j] / (s[i] + s[j]) for j in range(n) if j != i)
            den = sum(W[j, i] / (s[i] + s[j]) for j in range(n) if j != i)
            s[i] = num / max(den, 1e-9) if num > 0 else 1e-6
        s /= np.exp(np.mean(np.log(s)))
        if np.abs(s - prev).sum() < 1e-10:
            break
    return 400 * np.log10(s)


def round_robin(paths, games, random_orbit_prob=0.0, seed=0, both_sides=True, extra_agents=None):
    agents = [load_agent(p) for p in paths] + list(extra_agents or [])
    names = [a[0] for a in agents]
    params = [a[1] for a in agents]
    pairs = [(i, j) for i, j in itertools.permutations(range(len(agents)), 2)] if both_sides else \
        list(itertools.combinations(range(len(agents)), 2))
    n_side = games // 2 if both_sides else games
    W = np.zeros((len(agents), len(agents)))
    WDL = {}
    t0 = time.time()
    chunk = max(1, 24576 // n_side)
    for c in range(0, len(pairs), chunk):
        pp = pairs[c:c + chunk]
        out = play(pp, params, n_side, p_drop=0.1, random_orbit_prob=random_orbit_prob, seed=seed + c)
        for (i, j), (w, d, l) in zip(pp, out):
            W[i, j] += w + d / 2
            W[j, i] += l + d / 2
            a, b = WDL.get((i, j), (0, 0, 0)), WDL.get((j, i), (0, 0, 0))
            WDL[(i, j)] = (a[0] + w, a[1] + d, a[2] + l)
            WDL[(j, i)] = (b[0] + l, b[1] + d, b[2] + w)
    elo = bradley_terry(names, W)
    return names, elo, WDL, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", required=True)
    ap.add_argument("--games", type=int, default=1024, help="games per pair (split over both sides)")
    ap.add_argument("--random-orbit-prob", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    names, elo, WDL, dt = round_robin(args.agents, args.games, args.random_orbit_prob, args.seed)
    order = np.argsort(-elo)
    print(f"round robin: {len(names)} agents, {args.games} games/pair, start={'random orbits' if args.random_orbit_prob else 'fixed'}, {dt:.0f}s")
    for i in order:
        print(f"  {names[i]:28s} BT-Elo {elo[i]:7.1f}")
    print("pairwise score (row vs col, W-D-L):")
    for i in order:
        cells = []
        for j in order:
            if i == j:
                cells.append("      -      ")
            else:
                w, d, l = WDL[(i, j)]
                cells.append(f"{(w + d / 2) / max(1, w + d + l):.2f}({w}-{d}-{l})")
        print(f"  {names[i][:14]:14s} " + " ".join(cells))


if __name__ == "__main__":
    main()
