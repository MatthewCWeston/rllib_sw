#!/usr/bin/env python3
"""
Phase 3 Full Autonomous Suite:
  3A. Adversarial Red-Team Exploitability Audit:
      1) rt_vs_release_pfsp      (35M scratch, ro=0.50) vs frozen checkpoints_release/pfsp (baseline exploitability)
      2) rt_vs_league_5050       (45M scratch, ro=0.50) vs frozen league_v2/main_0_latest.pkl (apples-to-apples exploitability)
      3) rt_vs_league_classic    (35M warm-started from main_1, ro=0.0, lr=1.5e-4) vs frozen main_0 (Classic opening hunter)
      4) rt_vs_league_rand       (35M warm-started from main_1, ro=1.0, lr=1.5e-4) vs frozen main_0 (Random-Orbit hunter)
  3B. Hardening & Best-Response Consolidation:
      5) final_hardened          (75M steps, lr=5e-5, ent=0.0005->0.00012) starting from main_0_latest.pkl
                                 vs full 64-agent league_pool.pkl + ALL 3 harvested Red-Team Exploiters + main_1 + lg_best
  3C. Post-Hardening Verification Audit:
      6) rt_vs_hardened_final    (45M scratch, ro=0.50, seed=9999) vs frozen final_hardened/best.pkl
"""
import subprocess
import sys
import time
from pathlib import Path

CHAMP = "/content/sw_workspace/experiments/league_v2/main_0_latest.pkl"
MAIN1 = "/content/sw_workspace/experiments/league_v2/main_1_latest.pkl"
LG_BEST = "/content/sw_workspace/experiments/league_v2/best.pkl"
LG_POOL = "/content/sw_workspace/experiments/league_v2/league_pool.pkl"
RELEASE_PFSP = "/content/rllib_sw/checkpoints_release/pfsp"


def run_step(label: str, cmd: list):
    print(f"\n{'='*76}\n[PHASE 3] Launching {label}\n  CMD: {' '.join(cmd)}\n{'='*76}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd)
    print(f"[PHASE 3] Finished {label} (rc={proc.returncode}, {(time.time()-t0)/60:.1f} min)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Phase 3 step {label} failed with rc={proc.returncode}")


def main():
    py = sys.executable

    # --- Phase 3A: Adversarial Red-Team Exploitability Audit ---
    run_step("3A.1 rt_vs_release_pfsp (baseline exploitability, 35M scratch)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_release_pfsp",
        "--target", RELEASE_PFSP,
        "--target-is-release",
        "--critic-mode", "scalar",
        "--total-env-steps", "35000000",
        "--random-orbit-prob", "0.50",
        "--lr", "3e-4",
        "--eval-every", "100",
        "--seed", "9001",
    ])

    run_step("3A.2 rt_vs_league_5050 (Phase 2 champ exploitability, 45M scratch)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_league_5050",
        "--target", CHAMP,
        "--critic-mode", "scalar",
        "--total-env-steps", "45000000",
        "--random-orbit-prob", "0.50",
        "--lr", "3e-4",
        "--eval-every", "100",
        "--seed", "9002",
    ])

    run_step("3A.3 rt_vs_league_classic (Master Classic-Start opening hunter, 35M warm)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_league_classic",
        "--target", CHAMP,
        "--init-ckpt", MAIN1,
        "--critic-mode", "scalar",
        "--total-env-steps", "35000000",
        "--random-orbit-prob", "0.0",
        "--lr", "1.5e-4",
        "--eval-every", "100",
        "--seed", "9003",
    ])

    run_step("3A.4 rt_vs_league_rand (Master Random-Orbit hunter, 35M warm)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_league_rand",
        "--target", CHAMP,
        "--init-ckpt", MAIN1,
        "--critic-mode", "scalar",
        "--total-env-steps", "35000000",
        "--random-orbit-prob", "1.0",
        "--lr", "1.5e-4",
        "--eval-every", "100",
        "--seed", "9004",
    ])

    # --- Phase 3B: Final Hardening & Best-Response Consolidation ---
    run_step("3B final_hardened (75M hardening vs 64-snap league + 3 Red-Team exploiters)", [
        py, "/content/sw_workspace/train/harden_champion.py",
        "--run-id", "final_hardened",
        "--init-ckpt", CHAMP,
        "--league-pool", LG_POOL,
        "--extra-opps",
        "/content/sw_workspace/experiments/rt_vs_league_5050/best_exploiter.pkl",
        "/content/sw_workspace/experiments/rt_vs_league_classic/best_exploiter.pkl",
        "/content/sw_workspace/experiments/rt_vs_league_rand/best_exploiter.pkl",
        MAIN1,
        LG_BEST,
        "--total-env-steps", "75000000",
        "--num-envs", "1024",
        "--sp-envs", "256",
        "--rollout-steps", "64",
        "--minibatch-size", "4096",
        "--ppo-epochs", "3",
        "--lr", "5e-5",
        "--ent-coef", "0.0005",
        "--ent-coef-end", "0.00012",
        "--random-orbit-prob", "0.50",
        "--asym-res-prob", "0.10",
        "--eval-every", "100",
        "--eval-games", "256",
        "--seed", "7777",
    ])

    # --- Phase 3C: Post-Hardening Verification Red-Team Audit ---
    hardened_best = "/content/sw_workspace/experiments/final_hardened/best.pkl"
    if not Path(hardened_best).exists():
        hardened_best = "/content/sw_workspace/experiments/final_hardened/final.pkl"
    run_step("3C rt_vs_hardened_final (Post-hardening verification audit, 45M scratch)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_hardened_final",
        "--target", hardened_best,
        "--critic-mode", "scalar",
        "--total-env-steps", "45000000",
        "--random-orbit-prob", "0.50",
        "--lr", "3e-4",
        "--eval-every", "100",
        "--seed", "9999",
    ])

    print("\n[PHASE 3] ALL STEPS COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
