#!/usr/bin/env python3
"""
Clean Same-Settings Comparison of Unified Systems Optimizations (60M env steps each, 100% from scratch):
  - C1_unified_L8_ep3:       IDENTICAL ep=3 to neon_branch/A0/A1 -> isolates pure 7x systems speedup!
  - C2_unified_L8_ep2:       IDENTICAL ep=2 to A5_1L_ep2_ultra   -> tests L=8 (K_m=6) + cff=256 (~5.3 min!)
  - C3_unified_L10_ep2:      IDENTICAL ep=2 to A5_1L_ep2_ultra   -> tests L=10 (K_m=8) 95-98% lossless (~6.6 min!)
  - C4_unified_L8_ep2_s1337: Second independent seed (seed=1337) -> reproducibility + 2nd League seed (~5.3 min!)
Followed by a 512-game/pair Round-Robin Tournament against A5, A1, A0, neon_ab3_60M, neon_apex0/1, claude_final, master_pfsp.
"""
import subprocess
import sys
import time
from pathlib import Path

OUT_DIR = Path("/content/rllib_sw/unified_sw/runs/clean_comparison")
P2_DIR = Path("/content/rllib_sw/unified_sw/runs/phase2_ablations")

RUNS = [
    ("C1_unified_L8_ep3", "42", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "3", "--lr", "3e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "1831",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--compact-missiles", "6", "--pfsp-mode", "draw_aware",
    ]),
    ("C2_unified_L8_ep2", "42", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "2", "--lr", "3.5e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "1831",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--compact-missiles", "6", "--pfsp-mode", "draw_aware",
    ]),
    ("C3_unified_L10_ep2", "42", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "2", "--lr", "3.5e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "1831",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--compact-missiles", "8", "--pfsp-mode", "draw_aware",
    ]),
    ("C4_unified_L8_ep2_s1337", "1337", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "2", "--lr", "3.5e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "1831",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--compact-missiles", "6", "--pfsp-mode", "draw_aware",
    ]),
]


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()
    for name, seed, flags in RUNS:
        fp = OUT_DIR / name / "final.pkl"
        if fp.exists():
            print(f"[SKIP] {name} already complete", flush=True)
            continue
        print(f"\n{'='*90}\n[LAUNCH] {name} (seed={seed})\n{'='*90}", flush=True)
        t0 = time.time()
        subprocess.run([
            sys.executable, "/content/rllib_sw/unified_sw/train_ppo.py",
            "--run-id", name, "--out-dir", str(OUT_DIR),
            "--total-env-steps", "60000000", "--seed", seed, *flags,
        ], check=True)
        print(f"[DONE] {name} in {(time.time()-t0)/60:.2f} min", flush=True)

    run_args = [f"{name}={OUT_DIR / name / 'final.pkl'}" for name, _, _ in RUNS]
    for prev in ("A5_1L_ep2_ultra", "A1_epcons_id_1L", "A0_neon_recipe"):
        p = P2_DIR / prev / "final.pkl"
        if p.exists():
            run_args.append(f"{prev}={p}")

    print(f"\n{'='*90}\n[EVAL] Running Clean Same-Settings Round-Robin Tournament (512 g/pair)...\n{'='*90}", flush=True)
    subprocess.run([
        sys.executable, "/content/rllib_sw/unified_sw/eval_ablations.py",
        "--runs", *run_args, "--n-games", "512",
        "--out-json", str(OUT_DIR / "clean_comparison_tournament.json"),
    ], check=True)
    print(f"\n[CLEAN COMPARISON COMPLETE] Total elapsed: {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
