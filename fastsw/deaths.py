"""Death-cause breakdown with timing: failed hyperspace re-entry (ship reset to exactly (0,0)), star crash,
missile hit, time-out / ammo-out draw.
    python -m fastsw.deaths A B [--games 2048] [--rop 0.0]"""
import argparse
import numpy as np
import torch
from fastsw.env import BatchedSW
from fastsw.model import actor_logits, sample_actions, unsqueeze_params
from fastsw.evaluate import load_agent

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--games", type=int, default=2048)
ap.add_argument("--rop", type=float, default=0.0)
ap.add_argument("--seed", type=int, default=7)
args = ap.parse_args()
names, P = [], []
for p in (args.a, args.b):
    n, prm, _ = load_agent(p); names.append(n); P.append(unsqueeze_params(prm))
N = args.games
env = BatchedSW(N, random_orbit_prob=args.rop, seed=args.seed, compile=True)
o = env.obs()
done = torch.zeros(N, dtype=torch.bool, device="cuda")
cause = torch.full((N, 2), -1, dtype=torch.long, device="cuda")  # 0 hyperfail, 1 star, 2 missile
tdeath = torch.zeros(N, device="cuda")
res = torch.ones(N, dtype=torch.long, device="cuda")
with torch.no_grad():
    for t in range(900):
        acts = []
        for side in (0, 1):
            lg = actor_logits(P[side], {k: v[:, side].unsqueeze(0) for k, v in o.items()},
                              torch.randint(0, 2**31 - 1, (1, N), device="cuda"), 0.1)[0]
            acts.append(sample_actions(lg)[0])
        o, r, term, trunc, valid = env.step(torch.stack(acts, 1))
        fin = (term | trunc) & valid & ~done
        pos = env.s["pos"]
        dist = torch.sqrt((pos ** 2).sum(-1))
        exact0 = (pos == 0).all(-1)
        for side in (0, 1):
            dead = fin & term & ((r[:, side] < 0) | (r[:, 0] == 0))
            c = torch.where(exact0[:, side], 0, torch.where(dist[:, side] < 0.02, 1, 2))
            cause[:, side] = torch.where(dead, c, cause[:, side])
        tdeath = torch.where(fin, torch.full_like(tdeath, t + 1), tdeath)
        res = torch.where(fin, torch.where(r[:, 0] > 0, 0, torch.where(r[:, 0] < 0, 2, 1)), res)
        done |= fin
        if bool(done.all()):
            break
res, cause, tdeath = res.cpu().numpy(), cause.cpu().numpy(), tdeath.cpu().numpy()
cnt = np.bincount(res, minlength=3)
print(f"{names[0]} vs {names[1]} (rop {args.rop}): W-D-L {cnt.tolist()} score {(cnt[0] + cnt[1] / 2) / N:.3f}"
      f" mean len {tdeath.mean():.0f}")
bins = [0, 25, 50, 100, 200, 400, 900]
for side in (0, 1):
    parts = []
    for c, lab in enumerate(["hyperfail", "star", "missile"]):
        m = cause[:, side] == c
        h = np.histogram(tdeath[m], bins)[0]
        parts.append(f"{lab}={m.sum()} [" + ",".join(str(x) for x in h) + "]")
    print(f"  {names[side]:12s} deaths: " + "  ".join(parts))
print(f"  (death-time bins: {bins})")
