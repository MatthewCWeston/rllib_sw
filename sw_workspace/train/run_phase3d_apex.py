#!/usr/bin/env python3
"""
Phase 3D: Apex Mini-League Synthesis (league_v3_apex) + Post-Apex Dual Red-Team Audit.
Combines lg_main0_final (35.4% Classic exploitability) + final_hardened/best (23.7% Random exploitability)
+ ALL 4 harvested Phase 3 Red-Team Exploiters + LIVE main_exp & league_exp + healthy entropy floor (0.55-0.65).
Then runs apples-to-apples post-Apex scratch (45M) AND warm-master Classic (35M) Red-Team audits!
"""
import subprocess
import sys
import time
from pathlib import Path

EXP = Path("/content/sw_workspace/experiments")


def run_step(label: str, cmd: list):
    print(f"\n{'='*76}\n[PHASE 3D] Launching {label}\n{'='*76}", flush=True)
    t0 = time.time()
    proc = subprocess.run(cmd)
    print(f"[PHASE 3D] Finished {label} (rc={proc.returncode}, {(time.time()-t0)/60:.1f} min)", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Step {label} failed with rc={proc.returncode}")


def main():
    py = sys.executable

    run_step("league_v3_apex (25-round Apex AlphaStar League with ALL 4 Red-Team Exploiters + LIVE exploiters)", [
        py, "/content/sw_workspace/train/league_jax.py",
        "--run-id", "league_v3_apex",
        "--init-ckpts",
        str(EXP / "league_v2" / "main_0_latest.pkl"),
        str(EXP / "final_hardened" / "best.pkl"),
        str(EXP / "league_v2" / "best.pkl"),
        str(EXP / "league_v2" / "main_1_latest.pkl"),
        str(EXP / "rt_vs_league_5050" / "best_exploiter.pkl"),
        str(EXP / "rt_vs_league_classic" / "best_exploiter.pkl"),
        str(EXP / "rt_vs_league_rand" / "best_exploiter.pkl"),
        str(EXP / "rt_vs_hardened_final" / "best_exploiter.pkl"),
        str(EXP / "ab3_entity_v2_joint24" / "best.pkl"),
        str(EXP / "ab8_v2_j24_fixed_scalar" / "best.pkl"),
        str(EXP / "ab6_sp_stage2" / "best.pkl"),
        "--critic-mode", "scalar",
        "--total-rounds", "25",
        "--main-updates-per-round", "15",
        "--exp-updates-per-round", "14",
        "--num-envs", "1024",
        "--sp-envs", "384",
        "--rollout-steps", "64",
        "--minibatch-size", "4096",
        "--ppo-epochs", "3",
        "--lr", "4.5e-5",
        "--exp-lr", "1.5e-4",
        "--clip-param", "0.15",
        "--ent-coef", "0.0009",
        "--ent-coef-end", "0.0005",
        "--exp-ent-coef", "0.0015",
        "--exp-max-rounds", "10",
        "--exp-win-thresh", "0.56",
        "--random-orbit-prob", "0.50",
        "--asym-res-prob", "0.10",
        "--max-pool-size", "48",
        "--snapshot-every-rounds", "4",
        "--eval-every-rounds", "5",
        "--eval-games", "256",
        "--seed", "3030",
    ])

    # Target the internal League BT/Nash leader of league_v3_apex (falls back to main_0_latest)
    apex_target = str(EXP / "league_v3_apex" / "nash_latest.pkl")
    if not Path(apex_target).exists():
        apex_target = str(EXP / "league_v3_apex" / "main_0_latest.pkl")

    run_step("rt_vs_apex_5050 (Post-Apex 45M scratch exploitability audit)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_apex_5050",
        "--target", apex_target,
        "--critic-mode", "scalar",
        "--total-env-steps", "45000000",
        "--random-orbit-prob", "0.50",
        "--lr", "3e-4",
        "--eval-every", "100",
        "--seed", "9901",
    ])

    run_step("rt_vs_apex_classic (Post-Apex 35M warm-master Classic audit)", [
        py, "/content/sw_workspace/train/redteam_exploiter.py",
        "--run-id", "rt_vs_apex_classic",
        "--target", apex_target,
        "--init-ckpt", str(EXP / "league_v2" / "main_1_latest.pkl"),
        "--critic-mode", "scalar",
        "--total-env-steps", "35000000",
        "--random-orbit-prob", "0.0",
        "--lr", "1.5e-4",
        "--eval-every", "100",
        "--seed", "9903",
    ])

    print("\n[PHASE 3D] APEX SYNTHESIS & DUAL AUDIT COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
