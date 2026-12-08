#!/usr/bin/env python3
"""
Phase 1: Controlled Scratch Ablation on `simplex4_sym` + `random_orbit_only` + Diverse Seed Generation.
Ablates `(gae_lambda, rollout_steps)` from 100% random scratch initialization and selects the winning
hyperparameters + top-3 diverse seeds strictly via internal Dual-Mode Round-Robin Tournament (zero leakage!).
"""
import json
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")
OUT_DIR = SCRATCH / "ci_runs" / "phase1"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        # (run_id, gae_lambda, rollout_steps, ro_prob, seed, extra_args)
        ("P1_L80_T32", 0.80, 32, 0.60, 101, ["--sp-curriculum-steps", "0"]),
        ("P1_L90_T32", 0.90, 32, 0.60, 202, ["--sp-curriculum-steps", "0"]),
        ("P1_L95_T32", 0.95, 32, 0.60, 303, ["--sp-curriculum-steps", "0"]),
        ("P1_L80_T64", 0.80, 64, 0.50, 404, ["--sp-curriculum-steps", "0"]),
        ("P1_L80_BOT", 0.80, 32, 0.55, 505, ["--sp-curriculum-steps", "12000000", "--anchor-envs", "128", "--sp-envs", "384"]),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SCRATCH)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["JAX_COMPILATION_CACHE_DIR"] = str(SCRATCH / "jax_cache")
    (SCRATCH / "jax_cache").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for run_id, lam, T, ro, seed, extra in runs:
        final_pkl = OUT_DIR / run_id / "final.pkl"
        if final_pkl.exists():
            print(f"[PHASE1] Skipping completed {run_id}: {final_pkl}", flush=True)
            continue
        cmd = [
            sys.executable, "-m", "ci_tpu.train_ppo",
            "--run-id", run_id,
            "--out-dir", str(OUT_DIR),
            "--total-env-steps", "80000000",
            "--gae-lambda", str(lam),
            "--rollout-steps", str(T),
            "--random-orbit-prob", str(ro),
            "--seed", str(seed),
            "--log-every", "100",
            "--eval-every", "600",
            "--eval-games", "256",
            *extra,
        ]
        print(f"\n=== Launching {run_id} (lam={lam}, T={T}, ro={ro}, seed={seed}) ===", flush=True)
        subprocess.run(cmd, env=env, check=True)

    # Strictly Internal Dual-Mode Round-Robin Tournament (zero external leakage!)
    from ci_tpu.eval_tpu import make_pkl_agent, run_tournament
    agents = [make_pkl_agent(rid, str(OUT_DIR / rid / "final.pkl")) for rid, *_ in runs]
    res_c = run_tournament(agents, n_games=512, random_orbit_prob=0.0, seed=7001, title="Phase 1 Internal Classic (ro=0.0)")
    res_r = run_tournament(agents, n_games=512, random_orbit_prob=1.0, seed=7002, title="Phase 1 Internal Random (ro=1.0)")

    summary = []
    for rid, lam, T, ro, seed, _ in runs:
        ec = res_c["elo"][rid]
        er = res_r["elo"][rid]
        nc = res_c["nash"][rid]
        nr = res_r["nash"][rid]
        summary.append({
            "run_id": rid, "gae_lambda": lam, "rollout_steps": T, "ro_prob": ro,
            "comb_elo": round(0.5 * (ec + er), 2), "classic_elo": round(ec, 2), "random_elo": round(er, 2),
            "comb_nash": round(0.5 * (nc + nr), 4), "classic_nash": round(nc, 4), "random_nash": round(nr, 4),
            "ckpt": str(OUT_DIR / rid / "final.pkl"),
        })
    summary.sort(key=lambda x: x["comb_elo"], reverse=True)
    (OUT_DIR / "phase1_summary.json").write_text(json.dumps({
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "ranking": summary,
        "classic": res_c,
        "random": res_r,
    }, indent=2))
    print("\n=== PHASE 1 INTERNAL RANKING (ZERO LEAKAGE) ===", flush=True)
    for rank, s in enumerate(summary, 1):
        print(f"  #{rank} {s['run_id']:12s}: CombElo={s['comb_elo']:7.2f} (C={s['classic_elo']:7.2f} R={s['random_elo']:7.2f}) | Nash={s['comb_nash']*100:5.1f}%", flush=True)


if __name__ == "__main__":
    main()
