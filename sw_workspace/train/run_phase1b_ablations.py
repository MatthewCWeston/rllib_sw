#!/usr/bin/env python3
"""
Phase 1B Targeted Follow-up Ablations:
  - ab7_v2_j24_fixed_hl: Feedforward entity_v2 + physics + joint24 WITH fixed antisymmetric HL-Gauss critic (direct comparison vs ab3 and ab5 GRU!)
  - ab8_v2_j24_fixed_scalar: Same as ab7, with scalar MSE antisymmetric critic (clean HL-Gauss vs scalar comparison)
  - ab9_v2_j24_wide: Higher-capacity 3-layer d=192 ff=768 head=384 model (tests scaling law)
"""
import subprocess
import sys
import time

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
    ("ab7_v2_j24_fixed_hl", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512", "--head-hidden", "256",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss",
    ]),
    ("ab8_v2_j24_fixed_scalar", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "128", "--num-layers", "2", "--ff-dim", "512", "--head-hidden", "256",
        "--action-mode", "joint24", "--critic-mode", "scalar",
    ]),
    ("ab9_v2_j24_wide", BASE_1V1 + [
        "--arch-type", "entity_v2",
        "--d-model", "192", "--num-layers", "3", "--ff-dim", "768", "--head-hidden", "384",
        "--action-mode", "joint24", "--critic-mode", "hl_gauss",
    ]),
]


def main():
    for run_id, flags in RUNS:
        print(f"\n{'='*72}\n[PHASE 1B] Launching {run_id}\n{'='*72}", flush=True)
        t0 = time.time()
        proc = subprocess.run([sys.executable, "/content/sw_workspace/train/ppo_jax.py", "--run-id", run_id] + flags)
        print(f"[PHASE 1B] Finished {run_id} (rc={proc.returncode}, {(time.time()-t0)/60:.1f} min)", flush=True)
        subprocess.run([sys.executable, "/content/sw_workspace/eval/compare_ablations.py"])


if __name__ == "__main__":
    main()
