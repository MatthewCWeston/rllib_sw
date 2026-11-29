"""Score many agents against a fixed set of opponents (both sides, batched in one GPU env per start mode).
    python -m fastsw.sweep --agents runs/S1/it01800.pt runs/S1/it01900.pt --opps checkpoints_release/pfsp \
        --games 2048 --rop 0 1
Prints score (W + D/2) and draw rate per (agent, opponent, start mode)."""
import argparse
import glob
import numpy as np
from fastsw.evaluate import load_agent, play


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", nargs="+", required=True, help="paths or globs")
    ap.add_argument("--opps", nargs="+", default=["checkpoints_release/pfsp", "checkpoints_release/1111",
                                                   "checkpoints_release/1110"])
    ap.add_argument("--games", type=int, default=2048, help="per (agent, opp, start mode), split over sides")
    ap.add_argument("--rop", nargs="+", type=float, default=[0.0])
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--max-envs", type=int, default=65536)
    args = ap.parse_args()
    paths = []
    for a in args.agents:
        paths += sorted(glob.glob(a)) if any(c in a for c in "*?[") else [a]
    agents = [load_agent(p) for p in paths]
    opps = [load_agent(p) for p in args.opps]
    params = [a[1] for a in agents] + [o[1] for o in opps]
    A, O = len(agents), len(opps)
    pairs = [(i, A + j) for i in range(A) for j in range(O)]
    pairs = pairs + [(j, i) for i, j in pairs]
    n_side = args.games // 2
    chunk = max(1, args.max_envs // n_side)
    res = {}
    for rop in args.rop:
        out = np.zeros((len(pairs), 3), dtype=np.int64)
        for c in range(0, len(pairs), chunk):
            out[c:c + chunk] = play(pairs[c:c + chunk], params, n_side, p_drop=0.1, random_orbit_prob=rop,
                                    seed=args.seed + c + int(rop * 7919))
        half = len(pairs) // 2
        for k in range(half):
            w, d, l = out[k] + out[half + k][::-1]
            res[(pairs[k][0], pairs[k][1] - A, rop)] = ((w + d / 2) / (w + d + l), d / (w + d + l))
    hdr = "".join(f"{o[0][:10]:>11s}@{r:g}" for r in args.rop for o in opps)
    print(f"{'agent':24s}{hdr}   mean    min")
    for i, a in enumerate(agents):
        cells = [res[(i, j, r)] for r in args.rop for j in range(O)]
        print(f"{a[0][:24]:24s}" + "".join(f"  {s:.3f}({d:.2f})" for s, d in cells) +
              f"   {np.mean([s for s, _ in cells]):.3f}  {np.min([s for s, _ in cells]):.3f}", flush=True)


if __name__ == "__main__":
    main()
