#!/usr/bin/env python3
"""
Phase-2 Controlled Cross-Branch Ablation Suite (60M env steps each, 100% from scratch).
Tests every algorithmic & engineering synthesis between claude_branch and neon_branch,
then evaluates all runs + prior-branch baselines in a full Round-Robin Tournament.
"""
import argparse
import subprocess
import sys
import time
from pathlib import Path

BASE_DIR = Path("/content/rllib_sw/unified_sw/runs/phase2_ablations")

ABLATIONS = [
    # 1. Core Synthesis #1: claude_branch ep-consistent switching + critic opp_id inheritance + L=14 single_pass-1L + T=32 (2x updates/step)
    ("A1_epcons_id_1L", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "3", "--lr", "3e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "610",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--pfsp-mode", "draw_aware",
    ]),
    # 2. Compute-Optimal Frontier B: 1-layer single-pass critic + 2 PPO epochs (~113k env_sps = ~5.2x faster than neon_branch!)
    ("A5_1L_ep2_ultra", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "2", "--lr", "3.5e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "610",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--pfsp-mode", "draw_aware",
    ]),
    # 3. Compute-Optimal Frontier A: 2-layer single-pass critic + 2 PPO epochs (~87k env_sps + deeper critic!)
    ("A4_2L_ep2_frontier", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "2", "--lr", "3.5e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "610",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "2", "--pfsp-mode", "draw_aware",
    ]),
    # 4. Core Synthesis #2: A1 + claude_branch anti-passivity shaping (draw_reward=-0.3, step_cost=3e-4) + hybrid win-only PFSP
    ("A2_shaping_pfsp", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "3", "--lr", "3e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "610",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1",
        "--draw-reward", "-0.3", "--step-cost", "3e-4", "--pfsp-mode", "hybrid",
    ]),
    # 5. Core Synthesis #3: A1 + claude_branch forgetting-guard scripted anchors (128 envs) + extra physics features
    ("A3_anchor_extraphys", [
        "--num-envs", "1024", "--sp-envs", "384", "--anchor-envs", "128", "--rollout-steps", "32", "--minibatch-size", "2048",
        "--ppo-epochs", "3", "--lr", "3e-4", "--snapshot-every", "40", "--log-every", "150", "--eval-every", "610",
        "--ep-consistent-opps", "--switch-every", "32", "--init-id-row",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--pfsp-mode", "draw_aware",
        "--extra-physics",
    ]),
    # 6. Control: exact neon_branch ab8 recipe on our fast M=6 engine (mid-ep swap, no init_id, antisym-2L, T=64)
    ("A0_neon_recipe", [
        "--num-envs", "1024", "--sp-envs", "512", "--rollout-steps", "64", "--minibatch-size", "2048",
        "--ppo-epochs", "3", "--lr", "3e-4", "--snapshot-every", "20", "--log-every", "75", "--eval-every", "305",
        "--critic-mode", "antisym", "--critic-layers", "2", "--pfsp-mode", "draw_aware",
    ]),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None, help="Run subset of ablation names")
    ap.add_argument("--steps", type=int, default=60_000_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-eval", action="store_true")
    args = ap.parse_args()

    BASE_DIR.mkdir(parents=True, exist_ok=True)
    selected = [a for a in ABLATIONS if (args.only is None or a[0] in args.only)]

    t_all = time.time()
    for name, flags in selected:
        final_pkl = BASE_DIR / name / "final.pkl"
        if final_pkl.exists():
            print(f"[SKIP] {name} already finished ({final_pkl})", flush=True)
            continue
        cmd = [
            sys.executable, "/content/rllib_sw/unified_sw/train_ppo.py",
            "--run-id", name,
            "--out-dir", str(BASE_DIR),
            "--total-env-steps", str(args.steps),
            "--seed", str(args.seed),
            *flags,
        ]
        print(f"\n{'='*90}\n[LAUNCH] {name}: {' '.join(flags)}\n{'='*90}", flush=True)
        t0 = time.time()
        subprocess.run(cmd, check=True)
        print(f"[DONE] {name} finished in {(time.time() - t0)/60:.2f} min", flush=True)

    if not args.skip_eval:
        run_args = [f"{name}={BASE_DIR / name / 'final.pkl'}" for name, _ in ABLATIONS if (BASE_DIR / name / "final.pkl").exists()]
        if run_args:
            print(f"\n{'='*90}\n[EVAL] Running Phase-2 Ablation Round-Robin Tournament...\n{'='*90}", flush=True)
            subprocess.run([
                sys.executable, "/content/rllib_sw/unified_sw/eval_ablations.py",
                "--runs", *run_args,
                "--n-games", "512",
                "--out-json", str(BASE_DIR / "ablation_tournament.json"),
            ], check=True)
    print(f"\n[PHASE-2 COMPLETE] Total elapsed: {(time.time() - t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
