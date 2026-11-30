#!/usr/bin/env python3
"""
Phase 1 Controlled Ablation Suite (runs sequentially on TPU v5e-1 with zero idle gap).
Each ablation trains 60M env steps (90M learner steps) in 1v1 Draw-Aware PFSP from scratch
(except ab6 which tests SP warmstart -> 1v1 PFSP) and evaluates strictly against held-out
checkpoints_release/{pfsp, 1111} + scripted bot_sniper.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

BASE_1V1 = [
    "--mode", "pfsp_1v1",
    "--total-env-steps", "60000000",
    "--num-envs", "1024",
    "--rollout-steps", "64",
    "--minibatch-size", "4096",
    "--ppo-epochs", "3",
    "--lr", "3e-4",
    "--gamma", "0.998",
    "--gae-lambda", "0.95",
    "--clip-param", "0.2",
    "--grad-clip", "0.5",
    "--ent-coef", "0.005",
    "--ent-coef-end", "0.001",
    "--random-orbit-prob", "0.65",
    "--asym-res-prob", "0.15",
    "--snapshot-every", "20",
    "--log-every", "25",
    "--eval-every", "150",
    "--eval-games", "256",
]

RUNS = [
    # 1. Exact original architecture + fixed PPO/PFSP/GAE/norm recipe
    ("ab1_orig_fixed_ppo", BASE_1V1 + [
        "--arch-type", "orig", "--no-physics-features",
        "--d-model", "128", "--num-layers", "1", "--ff-dim", "1024",
        "--action-mode", "multidiscrete", "--critic-mode", "scalar", "--no-antisym-critic",
    ]),
    # 2. Entity-v2 (Pre-LN 2L + Entity-Preserving Pool + Physics Features + Antisym HL-Gauss) + MultiDiscrete
    ("ab2_entity_v2_md", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "multidiscrete", "--critic-mode", "hl_gauss",
    ]),
    # 3. Entity-v2 + Joint Discrete(24) action space!
    ("ab3_entity_v2_joint24", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss",
    ]),
    # 4. Entity-v2 WITHOUT in-model physics features (isolates physics features vs architecture)
    ("ab4_entity_v2_nophys", BASE_1V1 + [
        "--arch-type", "entity_v2", "--no-physics-features",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss",
    ]),
    # 5. Entity-v2 + Joint24 + GRU recurrent memory (16-step BPTT!)
    ("ab5_entity_v2_gru_j24", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss", "--use-gru",
    ]),
    # 6. Single-player Stage 1 -> Stage 2 warmstart (20M + 20M) -> 1v1 PFSP (60M) with Entity-v2 + Joint24
    ("ab6_sp_stage1", [
        "--mode", "sp", "--target-ammo", "0.0",
        "--total-env-steps", "20000000",
        "--num-envs", "1024", "--rollout-steps", "64", "--minibatch-size", "8192", "--ppo-epochs", "3",
        "--lr", "3e-4", "--gamma", "0.998", "--gae-lambda", "0.95",
        "--arch-type", "entity_v2", "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24",
        "--log-every", "25", "--eval-every", "150", "--eval-games", "256",
    ]),
    ("ab6_sp_stage2", [
        "--mode", "sp", "--target-ammo", "1.0",
        "--total-env-steps", "20000000",
        "--num-envs", "1024", "--rollout-steps", "64", "--minibatch-size", "8192", "--ppo-epochs", "3",
        "--lr", "3e-4", "--gamma", "0.998", "--gae-lambda", "0.95",
        "--arch-type", "entity_v2", "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24",
        "--init-ckpt", "/content/sw_workspace/experiments/ab6_sp_stage1/final.pkl", "--reset-critic",
        "--log-every", "25", "--eval-every", "150", "--eval-games", "256",
    ]),
    ("ab6_sp_warmstart_1v1", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss",
        "--init-ckpt", "/content/sw_workspace/experiments/ab6_sp_stage2/final.pkl", "--reset-critic",
        "--critic-warmup-iters", "15",
    ]),
]


def main():
    start_from = sys.argv[1] if len(sys.argv) > 1 else None
    skipping = start_from is not None
    for run_id, flags in RUNS:
        if skipping:
            if run_id == start_from:
                skipping = False
            else:
                continue
        print(f"\n{'='*72}\n[PHASE 1] Launching {run_id}\n{'='*72}", flush=True)
        t0 = time.time()
        cmd = [sys.executable, "/content/sw_workspace/train/ppo_jax.py", "--run-id", run_id] + flags
        proc = subprocess.run(cmd)
        dt = (time.time() - t0) / 60.0
        print(f"[PHASE 1] Finished {run_id} (rc={proc.returncode}, {dt:.1f} min)", flush=True)
        if proc.returncode != 0:
            print(f"[PHASE 1] WARNING: {run_id} exited with code {proc.returncode}, continuing...", flush=True)
        # Print comparison table after every run
        subprocess.run([sys.executable, "/content/sw_workspace/eval/compare_ablations.py"])


if __name__ == "__main__":
    main()
