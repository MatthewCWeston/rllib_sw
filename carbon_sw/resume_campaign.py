#!/usr/bin/env python3
"""
One-Command Seamless Campaign Resumer for `carbon_sw`.

Whether invoked on the original machine or on a brand-new clone of the git branch
(where `runs/**/*.pkl` was gitignored and only `carbon_sw/resume_checkpoints/` is present),
this script automatically detects the exact completed milestone and executes all remaining
phases end-to-end:
  - Phase 3B: Finish remaining rounds of Grand League Wave 2 (`carbon_league_w2_apex`)
  - Phase 3C: Run Zero-Leakage Wave-2 Selection + 6-Exploiter Red-Team Gauntlet #2 (`rt_w2`)
  - Phase 3D: Run Grand League Wave 3 Grandmaster Consolidation (`carbon_league_w3_gm`, 350 rounds)
  - Phase 4:  Final Zero-Leakage Selection, Full 3-Way Export (`JAX==PyTorch==ONNX`), and
              1,000-game/matchup Official Verification on Unmodified Python `SW_1v1_env.py`.

Usage:
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=/content/rllib_sw python3 -u -m carbon_sw.resume_campaign
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import List

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
REPO_ROOT = Path(__file__).resolve().parent.parent
CARBON_DIR = REPO_ROOT / "carbon_sw"
BUNDLE_DIR = CARBON_DIR / "resume_checkpoints"


def _ensure_telemetry_daemon():
    pid_file = CARBON_DIR / "monitor/daemon.pid"
    if pid_file.exists():
        try:
            pid = int(pid_file.read_text().strip())
            os.kill(pid, 0)
            print(f"[RESUME] Telemetry daemon already active (PID={pid}).", flush=True)
            return
        except Exception:
            pass
    subprocess.Popen(
        [sys.executable, str(CARBON_DIR / "monitor/telemetry_daemon.py")],
        cwd=str(REPO_ROOT),
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    print("[RESUME] Started background 60s telemetry_daemon.py.", flush=True)


def _run(cmd: List[str]):
    print(f"\n[RESUME-EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "PYTHONPATH": str(REPO_ROOT)},
        check=True,
    )


def _sync_bundle():
    _run([sys.executable, "-m", "carbon_sw.sync_resume_bundle"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="Print detected state and planned commands without executing")
    args = ap.parse_args()

    manifest = json.loads((BUNDLE_DIR / "manifest.json").read_text())
    rt_w1_injs = [str(p) for p in sorted(BUNDLE_DIR.glob("rt_w1_inj_*.pkl"))]
    base_seeds = [
        str(BUNDLE_DIR / "w1_main0_r400.pkl"),
        str(BUNDLE_DIR / "w1_main1_r400.pkl"),
        str(BUNDLE_DIR / "w1_expp_r400.pkl"),
        str(BUNDLE_DIR / "w1_main0_r360.pkl"),
        str(BUNDLE_DIR / "p1_a2_cross_swiglu.pkl"),
        str(BUNDLE_DIR / "p1b_s1_orbital.pkl"),
    ]

    # 1. Detect Wave 2 state
    w2_orig = CARBON_DIR / "runs/carbon_league_w2_apex"
    w2_res = CARBON_DIR / "runs/carbon_league_w2_apex_resumed"
    active_w2_dir = w2_orig

    w2_done = (w2_orig / "main0_r400.pkl").exists() or (w2_orig / "league_pool.pkl").exists()
    if not w2_done and (w2_res / "league_pool.pkl").exists():
        w2_done = True
        active_w2_dir = w2_res

    if not w2_done:
        # Check latest milestone on local disk first, else resume_checkpoints bundle
        local_m0 = sorted(w2_orig.glob("main0_r*.pkl")) if w2_orig.exists() else []
        if local_m0:
            done_tag = local_m0[-1].stem.split("_")[-1]
            done_r = int(done_tag.lstrip("r"))
            expc_ck = str(w2_orig / f"expc_{done_tag}.pkl")
            init_w2 = [
                str(w2_orig / f"main0_{done_tag}.pkl"),
                str(w2_orig / f"main1_{done_tag}.pkl"),
                str(w2_orig / f"expp_{done_tag}.pkl"),
                expc_ck,
            ] + base_seeds[:4]
        elif (BUNDLE_DIR / "w2_main0_latest_milestone.pkl").exists():
            done_tag = manifest.get("latest_w2_milestone", "r120")
            done_r = int(done_tag.lstrip("r"))
            expc_ck = str(BUNDLE_DIR / "w2_expc_latest_milestone.pkl")
            init_w2 = [
                str(BUNDLE_DIR / "w2_main0_latest_milestone.pkl"),
                str(BUNDLE_DIR / "w2_main1_latest_milestone.pkl"),
                str(BUNDLE_DIR / "w2_expp_latest_milestone.pkl"),
                expc_ck,
            ] + base_seeds[:4]
        else:
            done_r = 0
            expc_ck = None
            init_w2 = base_seeds

        rem_rounds = max(400 - done_r, 40)
        print(f"[RESUME] Phase 3B (Wave 2 Apex): {done_r}/400 rounds completed -> {rem_rounds} rounds remaining.", flush=True)
        cmd_w2 = [
            sys.executable, "-u", "-m", "carbon_sw.train_league",
            "--run-id", "carbon_league_w2_apex_resumed",
            "--phase", "P3B_league_w2_resumed",
            "--init-ckpts", *init_w2,
            "--inject-exploiters", *rt_w1_injs,
            *(["--exp-classic-ckpt", expc_ck] if expc_ck else []),
            "--total-rounds", str(rem_rounds),
            "--main-updates-per-round", "16",
            "--exp-updates-per-round", "12",
            "--vf-warmup-updates", "6",
            "--num-envs", "1536", "--sp-envs", "384", "--anchor-envs", "128", "--num-slots", "8",
            "--exp-num-envs", "2048", "--exp-num-slots", "8",
            "--ppo-epochs", "2",
            "--lr", "5.2e-5", "--lr-min-ratio", "0.35", "--exp-lr", "1.25e-4",
            "--clip-param", "0.14",
            "--ent-coef", "0.00050", "--ent-coef-end", "0.00030", "--exp-ent-coef", "0.00070",
            "--random-orbit-prob", "0.60",
            "--max-pool-size", "160",
            "--snapshot-every-rounds", "4",
            "--persist-snap-every", "8",
            "--exp-max-rounds", "32",
            "--eval-every-rounds", "20",
            "--seed", "4242",
        ]
        if args.dry_run:
            print("[DRY-RUN] Would run:", " ".join(cmd_w2))
            return
        _ensure_telemetry_daemon()
        _run(cmd_w2)
        active_w2_dir = w2_res
        _sync_bundle()
    else:
        print(f"[RESUME] Phase 3B (Wave 2 Apex) already complete at {active_w2_dir}.", flush=True)

    if args.dry_run:
        print("[DRY-RUN] Subsequent phases queued: rt_w2 -> carbon_league_w3_gm (350r) -> Phase 4 Verification.")
        return

    _ensure_telemetry_daemon()

    # 2. Phase 3C: Adversarial Red-Team Gauntlet #2 (`rt_w2`)
    rt_w2_summary = CARBON_DIR / "runs/redteam/rt_w2/gauntlet_summary.json"
    if not rt_w2_summary.exists():
        extra_pool = base_seeds + rt_w1_injs
        if w2_orig.exists() and active_w2_dir != w2_orig:
            extra_pool.extend(str(p) for p in sorted(w2_orig.glob("main*_r*.pkl")))
        _run([
            sys.executable, "-u", "-m", "carbon_sw.run_redteam_gauntlet",
            "--league-dir", str(active_w2_dir),
            "--gauntlet-id", "rt_w2",
            "--extra-internal-ckpts", *extra_pool,
            "--steps-per-rt", "70000000",
            "--stage1-games", "256",
            "--stage2-games", "1024",
            "--seed", "9200",
        ])
        _sync_bundle()

    # 3. Phase 3D: Grand League Wave 3 — Grandmaster Consolidation (`carbon_league_w3_gm`, 350 rounds)
    w3_dir = CARBON_DIR / "runs/carbon_league_w3_gm"
    if not (w3_dir / "league_pool.pkl").exists():
        rt_w2_data = json.loads(rt_w2_summary.read_text())
        all_injs = rt_w1_injs + rt_w2_data.get("harvested_exploiters", [])
        w2_sel = CARBON_DIR / "runs/redteam/rt_w2/selected"
        init_w3 = [
            str(w2_sel / "champ0.pkl"),
            str(w2_sel / "champ1.pkl"),
            str(w2_sel / "top_expp.pkl"),
            str(w2_sel / "fortress.pkl"),
            str(BUNDLE_DIR / "w1_main0_r400.pkl"),
            str(BUNDLE_DIR / "w1_main1_r400.pkl"),
            str(BUNDLE_DIR / "p1_a2_cross_swiglu.pkl"),
        ]
        _run([
            sys.executable, "-u", "-m", "carbon_sw.train_league",
            "--run-id", "carbon_league_w3_gm",
            "--phase", "P3D_league_w3_gm",
            "--shared-simplex-critic",
            "--init-ckpts", *init_w3,
            "--inject-exploiters", *all_injs,
            "--total-rounds", "340",
            "--main-updates-per-round", "16",
            "--exp-updates-per-round", "12",
            "--vf-warmup-updates", "6",
            "--num-envs", "1536", "--sp-envs", "384", "--anchor-envs", "128", "--num-slots", "8",
            "--exp-num-envs", "2048", "--exp-num-slots", "8",
            "--ppo-epochs", "2",
            "--lr", "3.6e-5", "--lr-min-ratio", "0.35", "--exp-lr", "1.15e-4",
            "--clip-param", "0.12",
            "--ent-coef", "0.00042", "--ent-coef-end", "0.00025", "--exp-ent-coef", "0.00065",
            "--random-orbit-prob", "0.65",
            "--max-pool-size", "184",
            "--snapshot-every-rounds", "4",
            "--persist-snap-every", "8",
            "--exp-max-rounds", "32",
            "--eval-every-rounds", "20",
            "--seed", "8080",
        ])
        _sync_bundle()

    # 4. Phase 4: Final Zero-Leakage Selection, Audit & Official Python SW_1v1_env Verification
    final_rt = CARBON_DIR / "runs/redteam/rt_final_audit/gauntlet_summary.json"
    if not final_rt.exists():
        rt_w2_data = json.loads(rt_w2_summary.read_text())
        extra_final = base_seeds + rt_w1_injs + rt_w2_data.get("harvested_exploiters", [])
        _run([
            sys.executable, "-u", "-m", "carbon_sw.run_redteam_gauntlet",
            "--league-dir", str(w3_dir),
            "--gauntlet-id", "rt_final_audit",
            "--extra-internal-ckpts", *extra_final,
            "--steps-per-rt", "75000000",
            "--stage1-games", "256",
            "--stage2-games", "1024",
            "--seed", "9900",
        ])
        _run([
            sys.executable, "-u", "-m", "carbon_sw.eval_python_official",
            "--onnx", str(CARBON_DIR / "final_agent/actor.onnx"),
            "--name", "carbon_final_champ",
            "--n-games", "1000",
            "--workers", "20",
            "--out-json", str(CARBON_DIR / "runs/final_official_python_eval.json"),
        ])
        _sync_bundle()

    print("\n[RESUME] ALL CAMPAIGN PHASES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
