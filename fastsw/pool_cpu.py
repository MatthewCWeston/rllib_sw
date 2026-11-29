"""Score candidates against a fixed validation pool in the ORIGINAL env (CPU only). pfsp is not in the default
pool, so this can be used for model selection without touching the held-out benchmark agent.
    python -m fastsw.pool_cpu --cands runs/A1/it03000.pt runs/A2/it03000.pt [--games 960] [--rop 0 1]
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import multiprocessing as mp
import numpy as np
from fastsw.validate_cpu import worker

POOL = ["runs/S1/it01600.pt", "runs/S1/it02200.pt", "runs/S2/it02500.pt", "runs/S2/it02800.pt",
        "runs/A1/it02800.pt", "runs/league3/X3_it00100.pt", "checkpoints_release/1111"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cands", nargs="+", required=True)
    ap.add_argument("--pool", nargs="+", default=POOL)
    ap.add_argument("--games", type=int, default=960, help="per (candidate, pool member, start mode)")
    ap.add_argument("--rop", nargs="+", type=float, default=[0.0, 1.0])
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()
    M = max(1, args.games // args.workers)
    with mp.get_context("spawn").Pool(args.workers) as pool:
        for c in args.cands:
            cells = []
            for rop in args.rop:
                for b in args.pool:
                    if os.path.abspath(b) == os.path.abspath(c):
                        continue
                    jobs = [(w, c, b, M, rop, w % 2 == 1, (0, 0)) for w in range(args.workers)]
                    out = sum(pool.map(worker, jobs))
                    sc = (out[0] + out[1] / 2) / out.sum()
                    cells.append((os.path.basename(os.path.normpath(b)).replace(".pt", ""), rop, sc, out[1] / out.sum()))
            mean = np.mean([s for _, _, s, _ in cells])
            print(f"{c}: pool mean {mean:.3f} | " + " ".join(f"{n}@{r:g} {s:.2f}" for n, r, s, _ in cells), flush=True)


if __name__ == "__main__":
    main()
