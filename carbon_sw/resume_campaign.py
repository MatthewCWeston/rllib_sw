#!/usr/bin/env python3
"""
One-Command Seamless Campaign Resumer for `carbon_sw`.

Works identically whether invoked on the original runtime or on a brand-new clone of `carbon_sw`
(where `runs/**/*.pkl` is gitignored and `carbon_sw/resume_checkpoints/` holds all learner states,
trajectory milestones, and harvested red-team exploiters).

Automatically detects the exact completed milestone from local `runs/` + `resume_checkpoints/manifest.json`
and executes all remaining phases end-to-end:
  - Phase 3B: Wave 2 Apex Hardening (`carbon_league_w2_apex`, 400 rounds — completed)
  - Phase 3C: Wave 2 Zero-Leakage Selection + 6-Exploiter Red-Team Gauntlet #2 (`rt_w2` — completed)
  - Phase 3D: Finish remaining rounds of Wave 3 Grandmaster Consolidation (`carbon_league_w3_gm`,
              340 total rounds with `--shared-simplex-critic` + unified bounded `emb_agent_id`)
  - Phase 4:  Full Grand Validation (`carbon_sw.run_phase4_validation`):
              1. Zero-Leakage Grand Selection + 6x70M Final Red-Team Audit (`rt_final_audit`)
              2. Matched 70M Scratch 50/50 Exploitability Benchmark across all prior branches
              3. 1,024-game/pair Dual-Mode Cross-Branch TPU Championship Tournament
              4. 45,000-game 100%-JAX-Free Official Unmodified Python `SW_1v1_env.py` Verification
              5. Publication-grade figure generation (`docs/figures/*.png`) & bundle sync.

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
    rt_w2_injs = [str(p) for p in sorted(BUNDLE_DIR.glob("rt_w2_inj_*.pkl"))]
    base_seeds = [
        str(BUNDLE_DIR / "w1_main0_r400.pkl"),
        str(BUNDLE_DIR / "w1_main1_r400.pkl"),
        str(BUNDLE_DIR / "w1_expp_r400.pkl"),
        str(BUNDLE_DIR / "w1_main0_r360.pkl"),
        str(BUNDLE_DIR / "p1_a2_cross_swiglu.pkl"),
        str(BUNDLE_DIR / "p1b_s1_orbital.pkl"),
    ]

    # 1. Detect Wave 2 + rt_w2 completion (from local runs/ OR tracked manifest/gauntlet_summary.json)
    w2_orig = CARBON_DIR / "runs/carbon_league_w2_apex"
    rt_w2_summary = CARBON_DIR / "runs/redteam/rt_w2/gauntlet_summary.json"
    w2_done = (
        (w2_orig / "league_pool.pkl").exists()
        or manifest.get("latest_w2_milestone") == "r400"
        or rt_w2_summary.exists()
    )
    print(f"[RESUME] Phase 3B (Wave 2 Apex, 400r = 1.89B): {'COMPLETED' if w2_done else 'PENDING'}")
    print(f"[RESUME] Phase 3C (Red-Team Gauntlet rt_w2):   {'COMPLETED' if rt_w2_summary.exists() else 'PENDING'}")

    # 2. Detect Wave 3 (`carbon_league_w3_gm`, 340 total rounds, `--shared-simplex-critic`)
    w3_orig = CARBON_DIR / "runs/carbon_league_w3_gm"
    w3_res = CARBON_DIR / "runs/carbon_league_w3_gm_resumed"
    active_w3_dir = w3_orig

    w3_done = (
        (w3_orig / "league_pool.pkl").exists()
        or (w3_orig / "main0_r340.pkl").exists()
        or (w3_res / "league_pool.pkl").exists()
        or bool(manifest.get("w3_completed", False))
    )
    if (w3_res / "league_pool.pkl").exists():
        active_w3_dir = w3_res

    if not w3_done:
        local_w3_m0 = sorted(w3_orig.glob("main0_r*.pkl")) if w3_orig.exists() else []
        if local_w3_m0:
            done_tag = local_w3_m0[-1].stem.split("_")[-1]
            done_r = int(done_tag.lstrip("r"))
            expc_ck = str(w3_orig / f"expc_{done_tag}.pkl")
            init_w3 = [
                str(w3_orig / f"main0_{done_tag}.pkl"),
                str(w3_orig / f"main1_{done_tag}.pkl"),
                str(w3_orig / f"expp_{done_tag}.pkl"),
            ]
        elif (BUNDLE_DIR / "w3_main0_latest_milestone.pkl").exists():
            done_tag = manifest.get("latest_w3_milestone", "r240")
            done_r = int(done_tag.lstrip("r"))
            expc_ck = str(BUNDLE_DIR / "w3_expc_latest_milestone.pkl")
            init_w3 = [
                str(BUNDLE_DIR / "w3_main0_latest_milestone.pkl"),
                str(BUNDLE_DIR / "w3_main1_latest_milestone.pkl"),
                str(BUNDLE_DIR / "w3_expp_latest_milestone.pkl"),
            ]
        else:
            done_r = 0
            expc_ck = None
            init_w3 = []

        # Append Wave-2, Wave-1, and Phase-1 diverse anchor seeds into protected pool slots
        for anc in [
            BUNDLE_DIR / "w2_rt_champ0.pkl",
            BUNDLE_DIR / "w2_rt_champ1.pkl",
            BUNDLE_DIR / "w2_snap_main1_r360.pkl",
            BUNDLE_DIR / "w1_main0_r400.pkl",
            BUNDLE_DIR / "p1_a2_cross_swiglu.pkl",
            *[p for p in sorted(BUNDLE_DIR.glob("w3_snap_*.pkl"))],
        ]:
            if anc.exists():
                init_w3.append(str(anc))

        rem_rounds = max(340 - done_r, 20)
        # Scale initial LR smoothly to match cosine schedule continuation from `done_r / 340`
        import math
        prog = min(max(done_r / 340.0, 0.0), 1.0)
        alpha = 0.35
        cur_lr = 3.6e-5 * (alpha + (1.0 - alpha) * 0.5 * (1.0 + math.cos(math.pi * prog)))
        next_min_ratio = (3.6e-5 * alpha) / max(cur_lr, 1e-8)

        all_injs = rt_w1_injs + rt_w2_injs
        cmd_w3 = [
            sys.executable, "-u", "-m", "carbon_sw.train_league",
            "--run-id", "carbon_league_w3_gm_resumed" if done_r > 0 else "carbon_league_w3_gm",
            "--phase", "P3D_league_w3_gm_resumed" if done_r > 0 else "P3D_league_w3_gm",
            "--shared-simplex-critic",
            "--init-ckpts", *init_w3,
            "--inject-exploiters", *all_injs,
            *(["--exp-classic-ckpt", expc_ck] if expc_ck and Path(expc_ck).exists() else []),
            "--total-rounds", str(rem_rounds),
            "--main-updates-per-round", "16",
            "--exp-updates-per-round", "12",
            "--vf-warmup-updates", "0" if done_r > 0 else "6",
            "--num-envs", "1536", "--sp-envs", "384", "--anchor-envs", "128", "--num-slots", "8",
            "--exp-num-envs", "2048", "--exp-num-slots", "8",
            "--ppo-epochs", "2",
            "--lr", f"{cur_lr:.6g}", "--lr-min-ratio", f"{next_min_ratio:.4f}", "--exp-lr", "1.15e-4",
            "--clip-param", "0.12",
            "--ent-coef", f"{0.00042 - (0.00042 - 0.00025) * prog:.6g}",
            "--ent-coef-end", "0.00025",
            "--exp-ent-coef", "0.00065",
            "--random-orbit-prob", "0.65",
            "--max-pool-size", "184",
            "--snapshot-every-rounds", "4",
            "--persist-snap-every", "8",
            "--exp-max-rounds", "32",
            "--eval-every-rounds", "20",
            "--seed", str(8080 + done_r),
        ]
        print(
            f"[RESUME] Phase 3D (Wave 3 Shared-Simplex Grandmaster): {done_r}/340 rounds completed "
            f"-> {rem_rounds} rounds remaining (resumed lr={cur_lr:.2e}, vf_warmup=0).",
            flush=True,
        )
        if args.dry_run:
            print("[DRY-RUN] Would run Wave 3 continuation:\n ", " ".join(cmd_w3))
            print("[DRY-RUN] Followed immediately by:\n ", f"{sys.executable} -u -m carbon_sw.run_phase4_validation --league-dir {w3_res if done_r > 0 else w3_orig}")
            return

        _ensure_telemetry_daemon()
        _run(cmd_w3)
        active_w3_dir = w3_res if done_r > 0 else w3_orig
        _sync_bundle()
    else:
        print(f"[RESUME] Phase 3D (Wave 3 Grandmaster) already complete at {active_w3_dir}.", flush=True)
        if args.dry_run:
            print("[DRY-RUN] Would run Phase 4 Grand Validation:\n ", f"{sys.executable} -u -m carbon_sw.run_phase4_validation --league-dir {active_w3_dir}")
            return

    _ensure_telemetry_daemon()
    _run([
        sys.executable, "-u", "-m", "carbon_sw.run_phase4_validation",
        "--league-dir", str(active_w3_dir),
    ])
    print("\n[RESUME] ALL CAMPAIGN PHASES COMPLETED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
