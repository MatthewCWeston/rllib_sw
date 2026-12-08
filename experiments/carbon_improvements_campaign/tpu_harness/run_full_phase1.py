#!/usr/bin/env python3
"""
Full Campaign Phase 1: 3 Diverse 100M-Step Scratch Seed Lineages on Validated `carbon_improvements` Recipe.
All 3 lineages use:
  - joint24, 2L Pre-LN SwiGLU Entity Transformer + Cross Readout + Physics Features
  - Shared Pi-Equivariant 4-Simplex Critic (`simplex4_sym`) FROM STEP 0
  - `gae_lambda = 0.80`, `rollout_steps = 32`, `allow_early_ammo_trunc = "random_orbit_only"`, `asym_res_prob = 0.15`
  - Distinct training regimes (`S1_BOT_BALANCED`, `S2_CLASSIC_HUNTER`, `S3_ORBITAL_PURE`) for genuine league diversity!

Ranks seeds strictly via Zero-Leakage Internal 3x3 Dual-Mode Round-Robin Tournament (512 g/pair/mode).
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")
OUT_DIR = SCRATCH / "ci_runs" / "full_campaign" / "phase1"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    runs = [
        # (run_id, ro_prob, seed, extra_args)
        ("S1_BOT_BALANCED", 0.55, 101, [
            "--num-envs", "1536", "--sp-envs", "384", "--anchor-envs", "128",
            "--sp-curriculum-steps", "12000000", "--draw-reward", "0.0", "--step-cost", "0.0",
        ]),
        ("S2_CLASSIC_HUNTER", 0.45, 202, [
            "--num-envs", "1536", "--sp-envs", "384", "--anchor-envs", "128",
            "--sp-curriculum-steps", "10000000", "--draw-reward", "-0.05", "--step-cost", "5e-5",
        ]),
        ("S3_ORBITAL_PURE", 0.65, 303, [
            "--num-envs", "1536", "--sp-envs", "512", "--anchor-envs", "0",
            "--sp-curriculum-steps", "0", "--draw-reward", "0.0", "--step-cost", "0.0",
        ]),
    ]

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SCRATCH)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["JAX_COMPILATION_CACHE_DIR"] = str(SCRATCH / "jax_cache")
    (SCRATCH / "jax_cache").mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    for run_id, ro, seed, extra in runs:
        final_pkl = OUT_DIR / run_id / "final.pkl"
        if final_pkl.exists():
            print(f"[PHASE1] Skipping completed {run_id}: {final_pkl}", flush=True)
            continue
        cmd = [
            sys.executable, "-m", "ci_tpu.train_ppo",
            "--run-id", run_id,
            "--out-dir", str(OUT_DIR),
            "--total-env-steps", "100000000",
            "--gae-lambda", "0.80",
            "--rollout-steps", "32",
            "--random-orbit-prob", str(ro),
            "--asym-res-prob", "0.15",
            "--seed", str(seed),
            "--log-every", "100",
            "--eval-every", "500",
            "--eval-games", "256",
            *extra,
        ]
        print(f"\n=== Launching {run_id} (100M steps, ro={ro}, seed={seed}) ===", flush=True)
        subprocess.run(cmd, env=env, check=True)

    # Lazy JAX import ONLY after all subprocesses have exited TPU cleanly!
    from ci_tpu.eval_tpu import eval_head_to_head, load_all_heldout_benchmarks, make_pkl_agent, run_tournament

    agents = [make_pkl_agent(rid, str(OUT_DIR / rid / "final.pkl")) for rid, *_ in runs]
    res_c = run_tournament(agents, n_games=512, random_orbit_prob=0.0, seed=7201, title="Full Campaign Phase 1 Internal Classic (ro=0.0)")
    res_r = run_tournament(agents, n_games=512, random_orbit_prob=1.0, seed=7202, title="Full Campaign Phase 1 Internal Random (ro=1.0)")

    # Read-only held-out telemetry (NEVER used for ranking or seed assignment!)
    benchmarks = load_all_heldout_benchmarks()
    ho_tel = {}
    for ag in agents:
        ho_tel[ag.name] = {}
        for bn in ("pfsp", "unified_main1", "carbon_final_agent", "carbon_final_agent_apex"):
            if bn not in benchmarks:
                continue
            rc = eval_head_to_head(ag, benchmarks[bn], n_games=256, random_orbit_prob=0.0, seed=7301)
            rr = eval_head_to_head(ag, benchmarks[bn], n_games=256, random_orbit_prob=1.0, seed=7302)
            ho_tel[ag.name][bn] = {"classic": round(rc["score"], 4), "random": round(rr["score"], 4)}

    summary = []
    for rid, ro, seed, _ in runs:
        ec, er = res_c["elo"][rid], res_r["elo"][rid]
        nc, nr = res_c["nash"][rid], res_r["nash"][rid]
        summary.append({
            "run_id": rid, "ro_prob": ro, "seed": seed,
            "comb_elo": round(0.5 * (ec + er), 2), "classic_elo": round(ec, 2), "random_elo": round(er, 2),
            "comb_nash": round(0.5 * (nc + nr), 4), "classic_nash": round(nc, 4), "random_nash": round(nr, 4),
            "ckpt": str(OUT_DIR / rid / "final.pkl"),
            "readonly_heldout": ho_tel[rid],
        })
    summary.sort(key=lambda x: x["comb_elo"], reverse=True)
    classic_top = max(summary, key=lambda x: x["classic_elo"])

    (OUT_DIR / "phase1_summary.json").write_text(json.dumps({
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "ranking": summary,
        "classic_leader": classic_top["run_id"],
        "classic": res_c,
        "random": res_r,
    }, indent=2))
    print("\n=== FULL CAMPAIGN PHASE 1 ZERO-LEAKAGE RANKING ===", flush=True)
    for rk, s in enumerate(summary, 1):
        ht = s["readonly_heldout"]
        print(f"  #{rk} {s['run_id']:18s}: CombElo={s['comb_elo']:7.2f} (C={s['classic_elo']:7.2f} R={s['random_elo']:7.2f}) | "
              f"Nash={s['comb_nash']*100:5.1f}% | [RO HO] pfsp={ht['pfsp']['classic']:.2f}/{ht['pfsp']['random']:.2f} "
              f"um1={ht['unified_main1']['classic']:.2f}/{ht['unified_main1']['random']:.2f} "
              f"cbF={ht['carbon_final_agent']['classic']:.2f}/{ht['carbon_final_agent']['random']:.2f} "
              f"cbA={ht['carbon_final_agent_apex']['classic']:.2f}/{ht['carbon_final_agent_apex']['random']:.2f}", flush=True)


if __name__ == "__main__":
    main()
