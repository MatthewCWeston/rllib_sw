#!/usr/bin/env python3
"""
From-scratch campaign, end to end, replaying the original pipeline:

  1. Phase 1   `run_full_phase1`: 3 diverse 100M-step scratch seeds (S1/S2/S3), ranked by internal round-robin.
  2. Wave 1    `train_league` with run_data/ci_league_w1/config.json verbatim. Seeds: Phase 1 ranks #1/#2/#3 ->
               main_0 / main_1 / exp_persist; Classic-Elo leader -> exp_classic.
  3. Gauntlet  `run_gauntlet` selection over Wave 1 + Phase 1 checkpoints, then (fresh process) the 8 red-team assassins.
  4. Wave 2    `train_league` with run_data/ci_league_w2/config.json verbatim. Seeds: champ0, top_expp, champ1, then the
               next-best exp_persist and next-best main of champ1's role by Stage-2 Elo; all harvested assassins
               injected; exp_classic <- the classic assassin with the highest peak Classic exploit rate.
               (These rules reproduce the archived Wave 2 config exactly from the archived rt_w1 gauntlet.)
  5. Finalists `run_gauntlet` selection (no red team) over Wave 2's checkpoints, with Wave 2's seeds as yardsticks the
               way Phase 1's seeds were in the Wave 1 gauntlet -> champ0 (Fortress), champ1 (Partner), apex (#1 Elo).
  6. Phase 5   `run_final_validation` with those finalists, in its documented order: grand cross-branch tournament,
               matched 70M-step red-team audit, then RLlib + ONNX export and the official Python env eval (CPU venv).

Safe to re-run at any point (designed for a supervisor service with autorestart): every stage is skipped once its
output exists, finished assassins/audits are skipped, leagues resume from their own resume_state.pkl, and
CAMPAIGN_COMPLETE (written after Phase 5) makes later starts exit immediately. Run from the repo root:
  python -m experiments.carbon_improvements_campaign.tpu_harness.run_scratch_campaign [--dry-run]
"""
import argparse
import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

from ci_tpu import CAMPAIGN_DIR, CPU_VENV_PYTHON, WORK_DIR, module_name, subprocess_env

CAMPAIGN_RUNS = WORK_DIR / "ci_runs" / "full_campaign"
PHASE1_DIR = CAMPAIGN_RUNS / "phase1"
GAUNTLET_ROOT = CAMPAIGN_RUNS / "gauntlets"
FINAL_VALIDATION_DIR = CAMPAIGN_RUNS / "final_validation"
W1_CONFIG = CAMPAIGN_DIR / "run_data" / "ci_league_w1" / "config.json"
W2_CONFIG = CAMPAIGN_DIR / "run_data" / "ci_league_w2" / "config.json"
CAMPAIGN_DONE = CAMPAIGN_RUNS / "CAMPAIGN_COMPLETE"

# Keys of an archived league config that are run-specific (paths/identity) rather than recipe hyperparameters.
_NON_RECIPE_KEYS = {"run_id", "out_dir", "init_ckpts", "inject_exploiters", "inject_classic_exploiters", "exp_classic_ckpt", "arch_cfg"}


def recipe_args(config_path: Path) -> List[str]:
    cfg = json.loads(config_path.read_text())
    out = []
    for k, v in cfg.items():
        if k in _NON_RECIPE_KEYS or v is None or isinstance(v, bool):
            continue
        out += [f"--{k.replace('_', '-')}", str(v)]
    return out


def trim_metrics_to_resume_point(run_dir: Path) -> None:
    """Drop metrics rows that a resumed league will re-run, so metrics.jsonl never holds duplicate rounds."""
    metrics = run_dir / "metrics.jsonl"
    if not metrics.exists():
        return
    rs = run_dir / "resume_state.pkl"
    if rs.exists():
        with rs.open("rb") as f:
            last_round = int(pickle.load(f)["round"])
    else:
        last_round = 0
    rows = [ln for ln in metrics.read_text().splitlines() if ln.strip()]
    keep = [ln for ln in rows if json.loads(ln)["round"] <= last_round]
    if len(keep) != len(rows):
        if last_round == 0:
            metrics.rename(run_dir / f"metrics.pre_restart_{int(time.time())}.jsonl")
        else:
            metrics.write_text("".join(ln + "\n" for ln in keep))
        print(f"[CAMPAIGN] Trimmed {run_dir.name}/metrics.jsonl to rounds <= {last_round} ({len(rows) - len(keep)} rows dropped)", flush=True)


def phase1_seeds(summary_path: Path) -> Dict:
    summary = json.loads(summary_path.read_text())
    ranked = [r["ckpt"] for r in summary["ranking"]]
    classic = next(r["ckpt"] for r in summary["ranking"] if r["run_id"] == summary["classic_leader"])
    return {"init_ckpts": ranked, "exp_classic_ckpt": classic, "inject_exploiters": [], "inject_classic_exploiters": [],
            "note": "seeds " + ", ".join(r["run_id"] for r in summary["ranking"]) + f" | exp_classic <- {summary['classic_leader']}"}


def gauntlet_seeds(gauntlet_dir: Path) -> Dict:
    """Wave 2 inputs from a finished gauntlet (selection.json + harvested.json + assassin summaries)."""
    sel = json.loads((gauntlet_dir / "selection.json").read_text())
    harvested = json.loads((gauntlet_dir / "harvested.json").read_text())
    sel_dir = gauntlet_dir / "selected"
    chosen = [sel["champ0"]["path"], sel["top_expp"]["path"], sel["champ1"]["path"]]
    init = [str(sel_dir / "champ0.pkl"), str(sel_dir / "top_expp.pkl"), str(sel_dir / "champ1.pkl")]
    extra_names = []
    for role in ("exp_persist", sel["champ1"]["role"]):
        nxt = next((r for r in sel["stage2"] if r["role"] == role and r["path"] not in chosen), None)  # stage2 is Elo-sorted
        if nxt is not None:
            chosen.append(nxt["path"])
            init.append(nxt["path"])
            extra_names.append(nxt["name"])

    def peak_classic(pkl_path: str) -> float:
        summ = Path(pkl_path).parent / "summary.json"
        return float(json.loads(summ.read_text()).get("peak_classic", -1.0)) if summ.exists() else -1.0

    classic = harvested["classic_exploiters"]
    exp_classic = max(classic, key=peak_classic) if classic else None
    return {"init_ckpts": init, "exp_classic_ckpt": exp_classic,
            "inject_exploiters": harvested["general_exploiters"], "inject_classic_exploiters": classic,
            "note": f"champ0={sel['champ0']['name']} top_expp={sel['top_expp']['name']} champ1={sel['champ1']['name']} "
                    f"+ {extra_names} | inject {len(harvested['general_exploiters'])}+{len(classic)}c | "
                    f"exp_classic <- {Path(exp_classic).parent.name if exp_classic else None}"}


def stage_league_seeds(league_dir: Path, dest: Path) -> None:
    """Copy a league's init checkpoints into `dest` as gauntlet yardsticks.

    The `seed<i>_` prefix keeps run_gauntlet from parsing them as main_0/main_1 (it would make them eligible to be
    picked as champions); they get role "other", as Phase 1's seeds (role "phase1") were only yardsticks for Wave 1.
    """
    cfg = json.loads((league_dir / "config.json").read_text())
    dest.mkdir(parents=True, exist_ok=True)
    for i, p in enumerate(cfg["init_ckpts"]):
        dst = dest / f"seed{i}_{Path(p).stem}.pkl"
        if not dst.exists():
            shutil.copy2(p, dst)


def finalists(selection_dir: Path) -> Dict[str, str]:
    """champ0/champ1/apex paths for run_final_validation; a duplicate apex is passed as its champion's own path,
    which is how run_final_validation recognises it (it skips a duplicate in the tournament, audit and export)."""
    sel = json.loads((selection_dir / "selection.json").read_text())
    s = selection_dir / "selected"
    out = {"champ0": str(s / "champ0.pkl"), "champ1": str(s / "champ1.pkl"), "apex": str(s / "apex.pkl")}
    for champ in ("champ0", "champ1"):
        if sel["apex"]["sha"] == sel[champ]["sha"]:
            out["apex"] = out[champ]
            break
    return out


def run_league(env, run_id: str, seeds: Dict, config_path: Path, dry_run: bool) -> None:
    run_dir = CAMPAIGN_RUNS / run_id
    if (run_dir / "COMPLETE").exists():
        print(f"[CAMPAIGN] {run_id} already complete.", flush=True)
        return
    print(f"[CAMPAIGN] {run_id}: {seeds['note']}", flush=True)
    cmd = [
        sys.executable, "-m", module_name("train_league"),
        "--run-id", run_id,
        "--out-dir", str(CAMPAIGN_RUNS),
        "--init-ckpts", *seeds["init_ckpts"],
        "--resume-dir", str(run_dir),
    ]
    if seeds["exp_classic_ckpt"]:
        cmd += ["--exp-classic-ckpt", seeds["exp_classic_ckpt"]]
    if seeds["inject_exploiters"]:
        cmd += ["--inject-exploiters", *seeds["inject_exploiters"]]
    if seeds["inject_classic_exploiters"]:
        cmd += ["--inject-classic-exploiters", *seeds["inject_classic_exploiters"]]
    cmd += recipe_args(config_path)
    print(f"[CAMPAIGN] League: {' '.join(cmd)}", flush=True)
    if dry_run:
        return
    run_dir.mkdir(parents=True, exist_ok=True)
    trim_metrics_to_resume_point(run_dir)
    subprocess.run(cmd, env=env, check=True)
    (run_dir / "COMPLETE").write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
    print(f"[CAMPAIGN] {run_id} COMPLETE -> {run_dir}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w1-id", default="ci_league_scratch")
    ap.add_argument("--gauntlet-id", default="rt_scratch")
    ap.add_argument("--w2-id", default="ci_league_scratch_w2")
    ap.add_argument("--final-gauntlet-id", default="rt_w2_scratch")
    ap.add_argument("--cpu-venv-wait-min", type=float, default=180.0,
                    help="How long the export stage waits for the CPU venv (CI_TPU_CPU_PYTHON) to appear")
    ap.add_argument("--dry-run", action="store_true", help="Print the stage commands without running them")
    args = ap.parse_args()

    if CAMPAIGN_DONE.exists():
        print(f"[CAMPAIGN] Already complete ({CAMPAIGN_DONE}); nothing to do.", flush=True)
        return
    env = subprocess_env(include_repo=True, jax_cache=True)
    t0 = time.time()

    def stage(title: str, done: bool, cmd: List[str]) -> None:
        if done:
            print(f"[CAMPAIGN] {title}: already done.", flush=True)
            return
        print(f"[CAMPAIGN] {title}: {' '.join(cmd)}", flush=True)
        if not args.dry_run:
            subprocess.run(cmd, env=env, check=True)

    # 1. Phase 1 scratch seeds
    p1_summary = PHASE1_DIR / "phase1_summary.json"
    stage("Phase 1", p1_summary.exists(), [sys.executable, "-m", module_name("run_full_phase1")])
    if not p1_summary.exists():
        print("[CAMPAIGN] (dry run) stopping before Wave 1: Phase 1 summary not present yet.", flush=True)
        return

    # 2. Wave 1 league
    run_league(env, args.w1_id, phase1_seeds(p1_summary), W1_CONFIG, args.dry_run)
    w1_dir = CAMPAIGN_RUNS / args.w1_id
    if not (w1_dir / "COMPLETE").exists():
        return

    # 3. Gauntlet: selection, then red team in a fresh process
    g_dir = GAUNTLET_ROOT / args.gauntlet_id
    g_base = [sys.executable, "-m", module_name("run_gauntlet"), "--name", args.gauntlet_id,
              "--out-dir", str(GAUNTLET_ROOT), "--cand-dirs", str(w1_dir), str(PHASE1_DIR)]
    stage("Gauntlet selection", (g_dir / "selection.json").exists(), g_base + ["--run-redteam"])
    stage("Gauntlet red team", (g_dir / "harvested.json").exists(), g_base + ["--redteam-only"])
    if not (g_dir / "harvested.json").exists():
        return

    # 4. Wave 2 league
    run_league(env, args.w2_id, gauntlet_seeds(g_dir), W2_CONFIG, args.dry_run)
    w2_dir = CAMPAIGN_RUNS / args.w2_id
    if not (w2_dir / "COMPLETE").exists():
        return

    # 5. Finalist selection over Wave 2 (+ Wave 2's seeds as yardsticks); no red team after the last wave
    f_dir = GAUNTLET_ROOT / args.final_gauntlet_id
    seeds_dir = f_dir / "w2_seeds"
    if not (f_dir / "selection.json").exists() and not args.dry_run:
        stage_league_seeds(w2_dir, seeds_dir)
    stage("Finalist selection", (f_dir / "selection.json").exists(),
          [sys.executable, "-m", module_name("run_gauntlet"), "--name", args.final_gauntlet_id,
           "--out-dir", str(GAUNTLET_ROOT), "--cand-dirs", str(w2_dir), str(seeds_dir)])
    if not (f_dir / "selection.json").exists():
        return

    # 6. Phase 5: run_final_validation in its documented order (each mode in its own process, like the gauntlet)
    fin = finalists(f_dir)
    print(f"[CAMPAIGN] Finalists: champ0={fin['champ0']} champ1={fin['champ1']} apex={fin['apex']}", flush=True)
    fv_base = [sys.executable, "-m", module_name("run_final_validation"), "--out-dir", str(FINAL_VALIDATION_DIR),
               "--champ0", fin["champ0"], "--champ1", fin["champ1"], "--apex", fin["apex"]]
    for mode in ("tourn", "audit", "export_and_py"):
        marker = FINAL_VALIDATION_DIR / f"{mode.upper()}_DONE"
        if mode == "export_and_py" and not marker.exists() and not args.dry_run:
            deadline = time.time() + 60 * args.cpu_venv_wait_min
            while not Path(CPU_VENV_PYTHON).exists():
                if time.time() > deadline:
                    raise SystemExit(f"[CAMPAIGN] CPU venv {CPU_VENV_PYTHON} still missing after {args.cpu_venv_wait_min} min")
                print(f"[CAMPAIGN] Waiting for CPU venv {CPU_VENV_PYTHON} ...", flush=True)
                time.sleep(300)
        stage(f"Final validation ({mode})", marker.exists(), fv_base + ["--mode", mode])
        if args.dry_run:
            continue
        if not marker.exists():
            FINAL_VALIDATION_DIR.mkdir(parents=True, exist_ok=True)
            marker.write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S")}))
    if args.dry_run:
        return
    CAMPAIGN_DONE.write_text(json.dumps({"finished": time.strftime("%Y-%m-%d %H:%M:%S"), "minutes_this_start": round((time.time() - t0) / 60, 1)}))
    print(f"[CAMPAIGN] ALL STAGES COMPLETE -> {CAMPAIGN_RUNS}", flush=True)


if __name__ == "__main__":
    main()
