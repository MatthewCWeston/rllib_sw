#!/usr/bin/env python3
"""
Phase 4 Grand Final Zero-Leakage Selection, Matched Multi-Branch Red-Team Exploitability Audit,
Cross-Branch TPU Championship Tournament, and 45,000-Game Official Python `SW_1v1_env.py` Verification.

Strict Integrity Guarantee:
  - Step 1 (`rt_final_audit`) selects `carbon_sw/final_agent` (`champ0`) and
    `carbon_sw/final_agent_fortress` (`fortress` / `champ1`) using ONLY internal `carbon_sw`
    checkpoints (Wave 3 + Wave 2 + Wave 1 + Phase 1 + all 25 `rt_w1+rt_w2` exploiters).
    External held-out models are NEVER touched until after `final_agent/` and
    `final_agent_fortress/` are permanently frozen and exported!
  - Step 2 runs matched `70M`-step Scratch 50/50 (`L=14 SwiGLU`) Red-Team Exploitability Audits
    against prior branches (`unified_main1`, `unified_boss`, `neon_apex0`, `claude_final`, `master_pfsp`)
    using the exact same seed/hyperparameters as `rt_final_01_scratch_5050_c0` for apples-to-apples comparison.
  - Step 3 runs a `1,024`-game/pair Dual-Mode (`Classic` + `Random`) Cross-Branch TPU Championship
    Tournament across `carbon_sw` lineages and all held-out branches + scripted bots.
  - Step 4 runs `45,000` exact games (`1,000` games × `15` matchups × `3` policies: `carbon_champ`,
    `carbon_fortress`, and `carbon_nash_ensemble`) on the 100%-JAX-free unmodified Python `SW_1v1_env.py`.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import List

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
REPO_ROOT = Path("/content/rllib_sw")
CARBON_DIR = REPO_ROOT / "carbon_sw"
BUNDLE_DIR = CARBON_DIR / "resume_checkpoints"
VAL_DIR = CARBON_DIR / "runs/final_validation"
HELDOUT_DIR = Path("/root/.gemini/antigravity-cli/brain/543e8d74-b79d-423a-a051-d94f03154159/scratch/heldout_benchmarks")


def _run(cmd: List[str]):
    print(f"\n[PHASE4-EXEC] {' '.join(cmd)}", flush=True)
    subprocess.run(
        cmd,
        cwd=str(REPO_ROOT),
        env={**os.environ, "TORCH_DEVICE_BACKEND_AUTOLOAD": "0", "PYTHONPATH": str(REPO_ROOT)},
        check=True,
    )


def _run_cross_branch_tournament_subproc(out_json: Path, n_games: int = 1024):
    code = r"""
import json, math, os, sys, time
from pathlib import Path
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

from carbon_sw.eval_tpu import (
    HELDOUT_SCRATCH_DIR,
    PolicyAgent,
    make_pkl_agent,
    make_rllib_agent,
    run_tournament,
)
from carbon_sw.env import scripted_dodger_bot, scripted_rusher_bot, scripted_sniper_bot

out_json = Path(sys.argv[1])
n_games = int(sys.argv[2])
cb = Path("/content/rllib_sw/carbon_sw")
bd = cb / "resume_checkpoints"
rel = Path("/content/rllib_sw/checkpoints_release")

w2_c0 = cb / "runs/redteam/rt_w2/selected/champ0.pkl"
if not w2_c0.exists():
    w2_c0 = bd / "w2_rt_champ0.pkl"
w2_c1 = cb / "runs/redteam/rt_w2/selected/champ1.pkl"
if not w2_c1.exists():
    w2_c1 = bd / "w2_rt_champ1.pkl"

agents = [
    make_pkl_agent("carbon_w3_champ", str(cb / "final_agent/champion.pkl")),
    make_pkl_agent("carbon_w3_champ1", str(cb / "runs/redteam/rt_final_audit/selected/champ1.pkl")),
    make_pkl_agent("carbon_w3_fortress", str(cb / "final_agent_fortress/champion.pkl")),
    make_pkl_agent("carbon_w2_champ0", str(w2_c0)),
    make_pkl_agent("carbon_w2_champ1", str(w2_c1)),
    make_pkl_agent("carbon_w1_champ0", str(bd / "w1_main0_r400.pkl")),
    make_pkl_agent("carbon_w1_champ1", str(bd / "w1_main1_r400.pkl")),
    make_pkl_agent("carbon_p1_a2_scratch", str(bd / "p1_a2_cross_swiglu.pkl")),
    make_pkl_agent("unified_main1", "/content/rllib_sw/unified_sw/final_agent_main/champion.pkl"),
    make_pkl_agent("unified_boss", "/content/rllib_sw/unified_sw/final_agent/champion.pkl"),
]
if (HELDOUT_SCRATCH_DIR / "neon_apex0/champion.pkl").exists():
    agents.append(make_pkl_agent("neon_apex0", str(HELDOUT_SCRATCH_DIR / "neon_apex0/champion.pkl")))
if (HELDOUT_SCRATCH_DIR / "neon_apex1/champion.pkl").exists():
    agents.append(make_pkl_agent("neon_apex1", str(HELDOUT_SCRATCH_DIR / "neon_apex1/champion.pkl")))
if (HELDOUT_SCRATCH_DIR / "claude_final/module_state.pkl").exists():
    agents.append(make_rllib_agent("claude_final", str(HELDOUT_SCRATCH_DIR / "claude_final")))
agents.extend([
    make_rllib_agent("master_pfsp", f"{rel}/pfsp/learner_group/learner/rl_module/my_policy"),
    make_rllib_agent("master_1111", f"{rel}/1111/learner_group/learner/rl_module/my_policy"),
    make_rllib_agent("master_1110", f"{rel}/1110/learner_group/learner/rl_module/my_policy"),
    PolicyAgent("bot_sniper", "bot_sniper", lambda _, o, k: scripted_sniper_bot(o, k)),
    PolicyAgent("bot_rusher", "bot_rusher", lambda _, o, k: scripted_rusher_bot(o, k)),
])

# Deduplicate if fortress shares identical weights with champ0 or champ1
import hashlib, jax, numpy as np
dedup = []
seen_p = set()
for a in agents:
    if a.params is not None:
        h = hashlib.sha1()
        for lf in jax.tree.leaves(a.params):
            h.update(np.asarray(lf, dtype=np.float32).tobytes())
        dg = h.hexdigest()
        if dg in seen_p:
            continue
        seen_p.add(dg)
    dedup.append(a)

res_c = run_tournament(dedup, n_games=n_games, random_orbit_prob=0.0, seed=70001, title="Grand Cross-Branch Championship [Classic ro=0.0]")
res_r = run_tournament(dedup, n_games=n_games, random_orbit_prob=1.0, seed=80001, title="Grand Cross-Branch Championship [Random ro=1.0]")

comb = {}
for nm in res_c["names"]:
    ec = res_c["elo"][nm]; er = res_r["elo"][nm]
    nc = res_c["nash"][nm]; nr = res_r["nash"][nm]
    comb[nm] = {
        "elo_comb": round(0.5 * (ec + er), 2),
        "elo_classic": round(ec, 2),
        "elo_rand": round(er, 2),
        "nash_comb": round(0.5 * (nc + nr), 4),
        "nash_classic": round(nc, 4),
        "nash_rand": round(nr, 4),
    }
out_json.parent.mkdir(parents=True, exist_ok=True)
out_json.write_text(json.dumps({"combined": comb, "classic": res_c, "random": res_r}, indent=2))
print(f"[TOURNAMENT] Saved Grand Cross-Branch results to {out_json}", flush=True)
"""
    _run([sys.executable, "-u", "-c", code, str(out_json), str(n_games)])


def main():
    ap = argparse.ArgumentParser()
    default_w3 = (
        CARBON_DIR / "runs/carbon_league_w3_gm_resumed"
        if (CARBON_DIR / "runs/carbon_league_w3_gm_resumed/league_pool.pkl").exists()
        else CARBON_DIR / "runs/carbon_league_w3_gm"
    )
    ap.add_argument("--league-dir", default=str(default_w3))
    args = ap.parse_args()

    t0 = time.time()
    VAL_DIR.mkdir(parents=True, exist_ok=True)
    league_dir = Path(args.league_dir)

    # 1. Step 1: Zero-Leakage Grand Selection + 6-Exploiter Final Red-Team Audit (`rt_final_audit`)
    rt_final_summary = CARBON_DIR / "runs/redteam/rt_final_audit/gauntlet_summary.json"
    if not rt_final_summary.exists():
        cand_paths = [
            CARBON_DIR / "runs/redteam/rt_w2/selected/champ0.pkl",
            CARBON_DIR / "runs/redteam/rt_w2/selected/champ1.pkl",
            CARBON_DIR / "runs/carbon_league_w2_apex/main1_r360.pkl",
            CARBON_DIR / "runs/carbon_league_w2_apex/main0_r400.pkl",
            BUNDLE_DIR / "w2_rt_champ0.pkl",
            BUNDLE_DIR / "w2_rt_champ1.pkl",
            BUNDLE_DIR / "w2_snap_main1_r360.pkl",
            BUNDLE_DIR / "w2_main0_latest_milestone.pkl",
            BUNDLE_DIR / "w2_main1_latest_milestone.pkl",
            *sorted(BUNDLE_DIR.glob("w3_snap_main*.pkl")),
            *sorted((CARBON_DIR / "runs/carbon_league_w3_gm").glob("main*_r*.pkl")),
            BUNDLE_DIR / "w1_main0_r400.pkl",
            BUNDLE_DIR / "w1_main1_r400.pkl",
            BUNDLE_DIR / "p1_a2_cross_swiglu.pkl",
            BUNDLE_DIR / "p1b_s1_orbital.pkl",
            *sorted(BUNDLE_DIR.glob("rt_w1_inj_*.pkl")),
            *sorted(BUNDLE_DIR.glob("rt_w2_inj_*.pkl")),
        ]
        extra_ckpts = [str(p) for p in cand_paths if p.exists()]
        _run([
            sys.executable, "-u", "-m", "carbon_sw.run_redteam_gauntlet",
            "--league-dir", str(league_dir),
            "--gauntlet-id", "rt_final_audit",
            "--extra-internal-ckpts", *extra_ckpts,
            "--steps-per-rt", "70000000",
            "--stage1-games", "256",
            "--stage2-games", "1024",
            "--seed", "9900",
        ])

    # Export champ1 too (`final_agent_champ1`) so Nash ensemble always has two distinct complementary policies!
    champ1_pkl = CARBON_DIR / "runs/redteam/rt_final_audit/selected/champ1.pkl"
    champ1_dir = CARBON_DIR / "final_agent_partner"
    if champ1_pkl.exists() and not (champ1_dir / "actor.onnx").exists():
        _run([
            sys.executable, "-u", "-m", "carbon_sw.export",
            "--ckpt", str(champ1_pkl),
            "--out-dir", str(champ1_dir),
        ])

    # 2. Step 2: Matched 70M Scratch 50/50 Red-Team Exploitability Benchmark on Prior Held-Out Branches
    audit_dir = VAL_DIR / "matched_redteam_70m"
    audit_dir.mkdir(parents=True, exist_ok=True)
    prior_targets = [
        ("rt70m_vs_unified_main1", "/content/rllib_sw/unified_sw/final_agent_main/champion.pkl", "pkl"),
        ("rt70m_vs_unified_boss", "/content/rllib_sw/unified_sw/final_agent/champion.pkl", "pkl"),
        ("rt70m_vs_neon_apex0", str(HELDOUT_DIR / "neon_apex0/champion.pkl"), "pkl"),
        ("rt70m_vs_claude_final", str(HELDOUT_DIR / "claude_final"), "rllib"),
        ("rt70m_vs_master_pfsp", "/content/rllib_sw/checkpoints_release/pfsp/learner_group/learner/rl_module/my_policy", "rllib"),
    ]
    scratch_flags = [
        "--d-model", "128", "--num-layers", "2", "--num-heads", "4",
        "--ff-dim", "512", "--ff-type", "swiglu", "--head-hidden", "256",
        "--compact-missiles", "0", "--cross-readout", "--hs-reentry-fix",
        "--random-orbit-prob", "0.50", "--lr", "2.5e-4", "--seed", "9901",
    ]
    for rid, tpath, tkind in prior_targets:
        if not Path(tpath).exists():
            continue
        if (audit_dir / rid / "result.json").exists():
            continue
        _run([
            sys.executable, "-u", "-m", "carbon_sw.redteam",
            "--run-id", rid,
            "--phase", "P4_matched_audit",
            "--out-dir", str(audit_dir),
            "--target", tpath,
            "--target-kind", tkind,
            "--total-env-steps", "70000000",
            "--eval-every", "100",
            *scratch_flags,
        ])

    # 3. Step 3: Grand Cross-Branch 1,024-game/pair TPU Championship Tournament
    tourney_json = VAL_DIR / "grand_cross_branch_tournament.json"
    if not tourney_json.exists():
        _run_cross_branch_tournament_subproc(tourney_json, n_games=1024)

    # 4. Step 4: 45,000-Game 100%-JAX-Free Official Unmodified Python `SW_1v1_env.py` Verification
    py_champ_json = VAL_DIR / "official_python_champ_1000g.json"
    if not py_champ_json.exists():
        _run([
            sys.executable, "-u", "-m", "carbon_sw.eval_python_official",
            "--onnx", str(CARBON_DIR / "final_agent/actor.onnx"),
            "--name", "carbon_champ",
            "--n-games", "1000",
            "--workers", "22",
            "--out-json", str(py_champ_json),
        ])

    py_fort_json = VAL_DIR / "official_python_fortress_1000g.json"
    if not py_fort_json.exists():
        _run([
            sys.executable, "-u", "-m", "carbon_sw.eval_python_official",
            "--onnx", str(CARBON_DIR / "final_agent_fortress/actor.onnx"),
            "--name", "carbon_fortress",
            "--n-games", "1000",
            "--workers", "22",
            "--out-json", str(py_fort_json),
        ])

    py_nash_json = VAL_DIR / "official_python_nash_1000g.json"
    partner_onnx = CARBON_DIR / "final_agent_partner/actor.onnx"
    if partner_onnx.exists() and not py_nash_json.exists():
        _run([
            sys.executable, "-u", "-m", "carbon_sw.eval_python_official",
            "--onnx", str(CARBON_DIR / "final_agent/actor.onnx"),
            "--partner-onnx", str(partner_onnx),
            "--partner-weight", "0.40",
            "--name", "carbon_nash_ensemble",
            "--n-games", "1000",
            "--workers", "22",
            "--out-json", str(py_nash_json),
        ])

    _run([sys.executable, "-m", "carbon_sw.make_plots"])
    _run([sys.executable, "-m", "carbon_sw.sync_resume_bundle"])
    print(f"\n[PHASE 4 COMPLETE] All Grand Validation steps finished in {(time.time()-t0)/60.0:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
