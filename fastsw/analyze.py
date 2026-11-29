"""Behavioural statistics of matchups: action frequencies, how games end, game length.
    python -m fastsw.analyze A B [--games 1024] [--rop 0.0]"""
import sys, argparse, torch
from fastsw.env import BatchedSW
from fastsw.model import actor_logits, sample_actions, unsqueeze_params
from fastsw.evaluate import load_agent

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b")
ap.add_argument("--games", type=int, default=1024)
ap.add_argument("--rop", type=float, default=0.0)
ap.add_argument("--no-hyper", type=int, default=-1, help="mask hyperspace for this side (0/1)")
args = ap.parse_args()
names, P = [], []
for p in (args.a, args.b):
    n, prm, _ = load_agent(p); names.append(n); P.append(unsqueeze_params(prm))
N = args.games
env = BatchedSW(N, random_orbit_prob=args.rop, seed=7, compile=True)
o = env.obs()
done = torch.zeros(N, dtype=torch.bool, device="cuda")
act_sum = torch.zeros(2, 7, device="cuda"); steps = torch.zeros(2, device="cuda")
end = torch.zeros(2, 3, device="cuda")  # per loser side: [star/hyper-fail, missile, (unused)]
lens = torch.zeros(N, device="cuda"); res = torch.ones(N, dtype=torch.long, device="cuda")
with torch.no_grad():
    for t in range(900):
        acts = []
        for side in (0, 1):
            lg = actor_logits(P[side], {k: v[:, side].unsqueeze(0) for k, v in o.items()},
                              torch.randint(0, 2**31 - 1, (1, N), device="cuda"), 0.1)[0]
            acts.append(sample_actions(lg)[0])
        act = torch.stack(acts, 1)
        if args.no_hyper >= 0:
            act[:, args.no_hyper, 3] = 0
        alive = ~done
        for side in (0, 1):
            a = act[:, side]
            feats = torch.stack([a[:, 0] == 1, a[:, 1] == 1, a[:, 1] == 2, a[:, 2] == 1, a[:, 3] == 1,
                                 (a[:, 2] == 1) & (env.s["stored"][:, side] > 0) & (env.s["reload"][:, side] <= 0),
                                 (a[:, 3] == 1) & (env.s["hch"][:, side] > 0) & (env.s["hrl"][:, side] == 0)], 1).float()
            act_sum[side] += (feats * alive[:, None]).sum(0)
        steps += alive.float().sum()
        o, r, term, trunc, valid = env.step(act)
        fin = (term | trunc) & valid & ~done
        star = torch.sqrt((env.s["pos"] ** 2).sum(-1)) < 0.02  # (N, 2) ship at the star (crash / failed jump)
        for side in (0, 1):
            dead = fin & term & ((r[:, side] < 0) | (r[:, 0] == 0))
            end[side, 0] += (dead & star[:, side]).sum(); end[side, 1] += (dead & ~star[:, side] & term).sum()
        lens = torch.where(fin, torch.full_like(lens, t + 1), lens)
        res = torch.where(fin, torch.where(r[:, 0] > 0, 0, torch.where(r[:, 0] < 0, 2, 1)), res)
        done |= fin
        if bool(done.all()):
            break
cnt = [(res == k).sum().item() for k in range(3)]
print(f"{names[0]} vs {names[1]}: W-D-L {cnt}  score {(cnt[0] + cnt[1] / 2) / N:.3f}  mean len {lens.mean().item():.0f} steps")
lab = ["thrust", "turnL", "turnR", "shoot-press", "hyper-press", "shots fired", "jumps made"]
for side in (0, 1):
    fr = (act_sum[side] / steps[side]).tolist()
    print(f"  {names[side]:12s} " + " ".join(f"{l}={f:.3f}" for l, f in zip(lab, fr)) +
          f" | deaths: star/hyperfail={int(end[side,0])} missile={int(end[side,1])}")
