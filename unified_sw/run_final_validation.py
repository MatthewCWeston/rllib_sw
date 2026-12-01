#!/usr/bin/env python3
"""
End-to-End Final Validation Suite for Unified SpaceWar! Champions:
  1. Adversarial Red-Team Exploitability Audits (45M scratch 50/50 vs Boss & Main + 35M warm Classic vs Boss)
  2. Grand Cross-Branch TPU Round-Robin Tournament (1,024 games/pair x Classic & Random)
  3. 100%-JAX-Free Official Unmodified Python SW_1v1_env.py Verification (1,000 games/matchup, 16 CPU workers)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path("/content/rllib_sw/unified_sw")
RUNS = ROOT / "runs"
RT_DIR = RUNS / "redteam_audits"
VAL_DIR = RUNS / "final_validation"
BOSS_PKL = ROOT / "final_agent/champion.pkl"
MAIN_PKL = ROOT / "final_agent_main/champion.pkl"
BOSS_ONNX = ROOT / "final_agent/actor.onnx"
MAIN_ONNX = ROOT / "final_agent_main/actor.onnx"


def run_cmd(title, cmd):
    print(f"\n{'='*90}\n[STAGE] {title}\n{'='*90}", flush=True)
    t0 = time.time()
    subprocess.run(cmd, check=True)
    print(f"[STAGE DONE] {title} in {(time.time()-t0)/60:.2f} min", flush=True)


def main():
    RT_DIR.mkdir(parents=True, exist_ok=True)
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.time()

    # 1. Adversarial Red-Team Exploitability Audits (~255k env-sps -> ~3 min each!)
    rt_jobs = [
        ("rt_vs_unified_boss_5050", [
            "--target", str(BOSS_PKL), "--target-kind", "unified",
            "--total-env-steps", "45000000", "--random-orbit-prob", "0.5",
            "--num-envs", "2048", "--rollout-steps", "32", "--minibatch-size", "2048",
            "--ppo-epochs", "2", "--lr", "3.5e-4", "--critic-layers", "1", "--critic-ff-dim", "256",
            "--compact-missiles", "6", "--eval-every", "170", "--seed", "9001",
        ]),
        ("rt_vs_unified_main_5050", [
            "--target", str(MAIN_PKL), "--target-kind", "unified",
            "--total-env-steps", "45000000", "--random-orbit-prob", "0.5",
            "--num-envs", "2048", "--rollout-steps", "32", "--minibatch-size", "2048",
            "--ppo-epochs", "2", "--lr", "3.5e-4", "--critic-layers", "1", "--critic-ff-dim", "256",
            "--compact-missiles", "6", "--eval-every", "170", "--seed", "9002",
        ]),
        ("rt_vs_unified_boss_warm_c", [
            "--target", str(BOSS_PKL), "--target-kind", "unified",
            "--init-ckpt", str(MAIN_PKL),
            "--total-env-steps", "35000000", "--random-orbit-prob", "0.0",
            "--num-envs", "2048", "--rollout-steps", "32", "--minibatch-size", "2048",
            "--ppo-epochs", "2", "--lr", "2.0e-4", "--critic-layers", "1", "--critic-ff-dim", "256",
            "--compact-missiles", "6", "--eval-every", "130", "--seed", "9003",
        ]),
    ]
    for rname, rflags in rt_jobs:
        if (RT_DIR / rname / "best_exploiter.pkl").exists():
            print(f"[SKIP] {rname} already complete", flush=True)
            continue
        run_cmd(f"Red-Team Audit: {rname}", [
            sys.executable, str(ROOT / "redteam.py"),
            "--run-id", rname, "--out-dir", str(RT_DIR), *rflags,
        ])

    # 2. Grand Cross-Branch TPU Round-Robin Tournament (1,024 games/pair x Classic & Random)
    grand_runs = [
        f"unified_boss={BOSS_PKL}",
        f"unified_main1={MAIN_PKL}",
        f"unified_main0={RUNS / 'unified_league_v2_precision/main0_r140.pkl'}",
        f"unified_C2_6m={RUNS / 'clean_comparison/C2_unified_L8_ep2/final.pkl'}",
        f"unified_A5_9m={RUNS / 'phase2_ablations/A5_1L_ep2_ultra/final.pkl'}",
        f"rt_boss_5050={RT_DIR / 'rt_vs_unified_boss_5050/best_exploiter.pkl'}",
        f"rt_boss_warmC={RT_DIR / 'rt_vs_unified_boss_warm_c/best_exploiter.pkl'}",
    ]
    run_cmd("Grand Cross-Branch TPU Tournament (1,024 g/pair)", [
        sys.executable, str(ROOT / "eval_ablations.py"),
        "--runs", *grand_runs, "--n-games", "1024",
        "--out-json", str(VAL_DIR / "grand_final_tournament.json"),
    ])

    # 3. 100%-JAX-Free Unmodified Python SW_1v1_env.py Official Verification (1,000 games/matchup, 16 CPU workers)
    run_cmd("100%-JAX-Free Official Python SW_1v1_env.py: unified_boss (ONNX)", [
        sys.executable, str(ROOT / "eval_python_official.py"),
        "--onnx", str(BOSS_ONNX), "--name", "unified_boss",
        "--n-games", "1000", "--workers", "16",
        "--out-json", str(VAL_DIR / "official_python_boss.json"),
    ])
    run_cmd("100%-JAX-Free Official Python SW_1v1_env.py: unified_main1 (ONNX)", [
        sys.executable, str(ROOT / "eval_python_official.py"),
        "--onnx", str(MAIN_ONNX), "--name", "unified_main1",
        "--n-games", "1000", "--workers", "16",
        "--out-json", str(VAL_DIR / "official_python_main1.json"),
    ])
    print(f"\n[ALL FINAL VALIDATION COMPLETE] Total elapsed: {(time.time()-t_all)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
