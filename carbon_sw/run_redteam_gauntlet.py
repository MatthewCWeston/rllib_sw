#!/usr/bin/env python3
"""
Automated Zero-Leakage End-of-Wave Champion Selector + 6-Exploiter Adversarial Red-Team Gauntlet (`carbon_sw`).

Workflow (100% Zero Held-Out Data Leakage):
  1. Collects ONLY internal checkpoints from `--league-dir` (`main0_r*`, `main1_r*`, `best_internal`,
     `best_fortress`, `expp_r*`, `expc_r*`, plus diverse exploiter snapshots from `league_pool.pkl`
     and any `--extra-internal-ckpts` from prior waves/gauntlets).
  2. Runs a Two-Stage Dual-Mode (`Classic ro=0.0` + `Random ro=1.0`) Batched TPU Round-Robin:
     - Stage 1: Full internal pool screen (`512` games/pair per mode = `1,024` games/pair total)
     - Stage 2: Championship Finals over Top 10 Main candidates + Top 8 toughest internal exploiters
       (`1,024` games/pair per mode = `2,048` games/pair total)
  3. Selects:
     - `champ0`: #1 Main candidate by robustness-weighted score (`elo_comb + 250 * worst_comb + 60 * nash_comb`)
     - `champ1`: #1 complementary Main candidate (opposite Main lineage `main1`/`main0` or distinct milestone)
     - `fortress`: #1 Main candidate by `worst_comb` (min H2H across all Classic & Random opponents)
     - `top_expp`: #1 persistent exploiter milestone (used as warm-start brawler seed)
  4. Exports `champ0` -> `carbon_sw/final_agent` and `fortress` -> `carbon_sw/final_agent_fortress`
     with full JAX == PyTorch == ONNX verification!
  5. Runs 6 diverse Adversarial Red-Team Exploiter attacks (`carbon_sw/redteam.py` subprocesses):
     - `rt01_scratch_5050_c0`    (Scratch 50/50 vs `champ0`)
     - `rt02_scratch_classic_c0` (Scratch Classic-Only vs `champ0`, draw-penalized)
     - `rt03_warm_classic_c0`    (Warm-started from `champ1`, Classic-Only vs `champ0`)
     - `rt04_warm_rand_c0`       (Warm-started from `champ1`, Random-Only vs `champ0`)
     - `rt05_scratch_5050_c1`    (Scratch 50/50 vs `champ1`)
     - `rt06_warm_brawler_c1`    (Warm-started from `top_expp`, Aggressive shaped vs `champ1`)
  6. Harvests all peak exploiter `.pkl` files (`best_exploiter.pkl`, `best_classic_exploiter.pkl`,
     `best_rand_exploiter.pkl`) into `gauntlet_summary.json` for `--inject-exploiters` in the next wave!
"""
import argparse
import hashlib
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")


def _select_and_export_in_subproc(
    league_dir: Path,
    out_dir: Path,
    extra_ckpts: List[str],
    stage1_games: int,
    stage2_games: int,
    seed: int,
) -> Dict[str, Any]:
    """Runs JAX/TPU Two-Stage Zero-Leakage Selection in an isolated Python process so TPU lock is released before redteam subprocesses."""
    code = r"""
import json, math, os, pickle, shutil, sys, time
from pathlib import Path
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

import jax
import jax.numpy as jnp
import numpy as np
from tabulate import tabulate

from carbon_sw.eval_tpu import compute_bradley_terry, compute_nash_meta, eval_round_robin_same_arch_fast
from carbon_sw.export import export_checkpoint
from carbon_sw.model import ArchConfig
from carbon_sw.train_ppo import save_checkpoint

cfg_arg = json.loads(sys.argv[1])
league_dir = Path(cfg_arg["league_dir"])
out_dir = Path(cfg_arg["out_dir"])
extra_ckpts = cfg_arg["extra_ckpts"]
s1_games = int(cfg_arg["stage1_games"])
s2_games = int(cfg_arg["stage2_games"])
seed = int(cfg_arg["seed"])

sel_dir = out_dir / "selected"
sel_dir.mkdir(parents=True, exist_ok=True)

# 1. Gather strictly internal candidates (ZERO held-out models!)
candidates = []  # (name, role, actor_params, full_pkl_path_or_None)
seen_names = set()
seen_actor_hashes = set()
base_arch_dict = None

def _ap_hash(ap_tree):
    import hashlib
    h = hashlib.sha1()
    for leaf in jax.tree.leaves(ap_tree):
        h.update(np.asarray(leaf, dtype=np.float32).tobytes())
    return h.hexdigest()

def add_pkl(name, role, pth):
    global base_arch_dict
    p = Path(pth)
    if not p.exists() or name in seen_names:
        return
    with p.open("rb") as f:
        ck = pickle.load(f)
    if base_arch_dict is None:
        base_arch_dict = ck["arch_cfg"]
    # Ensure identical actor architecture for fast batched round-robin
    ac = ck["arch_cfg"]
    if (ac.get("num_layers") != base_arch_dict.get("num_layers") or
        ac.get("d_model") != base_arch_dict.get("d_model") or
        ac.get("ff_type") != base_arch_dict.get("ff_type") or
        bool(ac.get("cross_readout")) != bool(base_arch_dict.get("cross_readout")) or
        bool(ac.get("hs_reentry_fix")) != bool(base_arch_dict.get("hs_reentry_fix")) or
        int(ac.get("compact_missiles", 0)) != int(base_arch_dict.get("compact_missiles", 0))):
        return
    ah = _ap_hash(ck["actor_params"])
    if ah in seen_actor_hashes:
        return
    seen_actor_hashes.add(ah)
    seen_names.add(name)
    candidates.append((name, role, jax.tree.map(jnp.asarray, ck["actor_params"]), str(p)))

for p in sorted(league_dir.glob("main0_r*.pkl")):
    add_pkl(p.stem, "main0", p)
for p in sorted(league_dir.glob("main1_r*.pkl")):
    add_pkl(p.stem, "main1", p)
add_pkl("best_internal_live", "main_best", league_dir / "best_internal.pkl")
add_pkl("best_fortress_live", "main_best", league_dir / "best_fortress.pkl")

expp_files = sorted(league_dir.glob("expp_r*.pkl"))
expc_files = sorted(league_dir.glob("expc_r*.pkl"))
# Take up to 5 evenly-spaced expp & expc milestones (weighted toward later rounds)
for p in expp_files[-5:]:
    add_pkl(p.stem, "exp_persist", p)
for p in expc_files[-5:]:
    add_pkl(p.stem, "exp_classic", p)

for idx, ep in enumerate(extra_ckpts):
    p = Path(ep)
    if p.exists():
        role = "prior_main" if "champ" in p.stem or "main" in p.stem or "P1" in str(p) else "exp_prior"
        add_pkl(f"ext_{idx}_{p.parent.name}_{p.stem}", role, p)

pool_pkl = league_dir / "league_pool.pkl"
if pool_pkl.exists():
    with pool_pkl.open("rb") as f:
        lp = pickle.load(f)
    exp_snaps = [(n, r, ap) for (n, r, ap) in lp["snaps"] if r.startswith("exp_")]
    # Add up to 8 diverse reset/league exploiters from pool
    step = max(len(exp_snaps) // 8, 1)
    for n, r, ap in exp_snaps[::step][:8]:
        nm = f"pool_{n}"
        if nm not in seen_names:
            seen_names.add(nm)
            candidates.append((nm, r, jax.tree.map(jnp.asarray, ap), None))

assert len(candidates) >= 4, f"Too few internal candidates found in {league_dir}"
cfg = ArchConfig(**{**base_arch_dict, "compute_bf16": True, "attn_impl": "vpu"})
print(f"[SELECT-S1] Screening {len(candidates)} strictly-internal agents ({s1_games} g/pair x Classic+Random)...", flush=True)

def eval_dual(sub_cands, n_g, sd):
    names = [c[0] for c in sub_cands]
    aps = [c[2] for c in sub_cands]
    t0 = time.time()
    sw_c, pay_c = eval_round_robin_same_arch_fast(aps, cfg, n_games=n_g, random_orbit_prob=0.0, seed=sd)
    sw_r, pay_r = eval_round_robin_same_arch_fast(aps, cfg, n_games=n_g, random_orbit_prob=1.0, seed=sd + 7919)
    bt_c = compute_bradley_terry(names, sw_c)
    bt_r = compute_bradley_terry(names, sw_r)
    nash_c = compute_nash_meta(pay_c)
    nash_r = compute_nash_meta(pay_r)
    elo_of = lambda bt, k: 1200.0 + 400.0 * math.log10(max(bt[k], 1e-6))
    stats = []
    K = len(sub_cands)
    for i, (nm, role, _, pth) in enumerate(sub_cands):
        ec = elo_of(bt_c, nm); er = elo_of(bt_r, nm); ecomb = 0.5 * (ec + er)
        wc = min(sw_c[i, j] / n_g for j in range(K) if j != i)
        wr = min(sw_r[i, j] / n_g for j in range(K) if j != i)
        wcomb = min(wc, wr)
        nc = float(nash_c[i]); nr = float(nash_r[i]); ncomb = 0.5 * (nc + nr)
        c_score = ecomb + 250.0 * wcomb + 60.0 * ncomb
        stats.append({
            "idx": i, "name": nm, "role": role, "path": pth,
            "elo_c": round(ec, 2), "elo_r": round(er, 2), "elo_comb": round(ecomb, 2),
            "worst_c": round(wc, 4), "worst_r": round(wr, 4), "worst_comb": round(wcomb, 4),
            "nash_c": round(nc, 4), "nash_r": round(nr, 4), "nash_comb": round(ncomb, 4),
            "champ_score": round(c_score, 2),
        })
    stats.sort(key=lambda x: x["champ_score"], reverse=True)
    print(f"[SELECT] Completed {K}x{K} Dual-Mode ({n_g} g/pair/mode) in {time.time()-t0:.1f}s:", flush=True)
    rows = [[s["name"], s["role"], s["elo_comb"], s["elo_c"], s["elo_r"],
             f"{s['worst_comb']*100:.1f}%", f"{s['nash_comb']*100:.1f}%", s["champ_score"]] for s in stats[:16]]
    print(tabulate(rows, headers=["Agent", "Role", "EloComb", "EloC", "EloR", "Worst", "Nash", "Score"], tablefmt="rounded_outline"), flush=True)
    return stats, sw_c / n_g, sw_r / n_g

s1_stats, s1_mc, s1_mr = eval_dual(candidates, s1_games, seed)

# Stage 2: Top 10 full-checkpoint Main candidates + Top 8 toughest internal exploiters
is_main_cand = lambda s: s["path"] is not None and (s["role"].startswith("main") or s["role"] == "prior_main")
main_s1 = [s for s in s1_stats if is_main_cand(s)][:10]
main_idxs = [s["idx"] for s in main_s1]

# Find toughest non-main opponents (lowest min score achieved by any top main against them, or highest elo)
other_s1 = [s for s in s1_stats if s["idx"] not in main_idxs]
def threat_score(s):
    j = s["idx"]
    if not main_idxs:
        return s["elo_comb"]
    worst_inflicted = min(min(s1_mc[i, j], s1_mr[i, j]) for i in main_idxs)
    return (1.0 - worst_inflicted) * 1000.0 + s["elo_comb"]
other_s1.sort(key=threat_score, reverse=True)
tough_opps = other_s1[:12]

s2_indices = [s["idx"] for s in main_s1] + [s["idx"] for s in tough_opps]
s2_cands = [candidates[i] for i in s2_indices]
print(f"[SELECT-S2] Finals over {len(s2_cands)} finalists ({s2_games} g/pair x Classic+Random)...", flush=True)
s2_stats, s2_mc, s2_mr = eval_dual(s2_cands, s2_games, seed + 50021)

main_s2 = [s for s in s2_stats if is_main_cand(s)]
champ0 = main_s2[0]

# Pick champ1: prefer opposite lineage (main1 vs main0) if within reasonable range, else #2 distinct path
def lineage_of(nm):
    if "main0" in nm: return "m0"
    if "main1" in nm: return "m1"
    return nm
l0 = lineage_of(champ0["name"])
opp_lin = [s for s in main_s2[1:] if s["path"] != champ0["path"] and lineage_of(s["name"]) != l0]
distinct = [s for s in main_s2[1:] if s["path"] != champ0["path"]]
champ1 = opp_lin[0] if opp_lin else (distinct[0] if distinct else champ0)

fortress = sorted(main_s2, key=lambda s: (s["worst_comb"], s["elo_comb"]), reverse=True)[0]

expp_s1 = [s for s in s1_stats if s["role"] == "exp_persist" and s["path"] is not None]
top_expp_path = expp_s1[0]["path"] if expp_s1 else (str(expp_files[-1]) if expp_files else champ1["path"])
expc_s1 = [s for s in s1_stats if s["role"] == "exp_classic" and s["path"] is not None]
top_expc_path = expc_s1[0]["path"] if expc_s1 else (str(expc_files[-1]) if expc_files else champ0["path"])

shutil.copy2(champ0["path"], sel_dir / "champ0.pkl")
shutil.copy2(champ1["path"], sel_dir / "champ1.pkl")
shutil.copy2(fortress["path"], sel_dir / "fortress.pkl")
shutil.copy2(top_expp_path, sel_dir / "top_expp.pkl")
shutil.copy2(top_expc_path, sel_dir / "top_expc.pkl")

# Update Safe-Harbor exports with full JAX == PyTorch == ONNX verification!
export_checkpoint(sel_dir / "champ0.pkl", Path("/content/rllib_sw/carbon_sw/final_agent"), verify_jax=True)
export_checkpoint(sel_dir / "fortress.pkl", Path("/content/rllib_sw/carbon_sw/final_agent_fortress"), verify_jax=True)

summary = {
    "champ0": {**champ0, "selected_pkl": str(sel_dir / "champ0.pkl")},
    "champ1": {**champ1, "selected_pkl": str(sel_dir / "champ1.pkl")},
    "fortress": {**fortress, "selected_pkl": str(sel_dir / "fortress.pkl")},
    "top_expp_pkl": str(sel_dir / "top_expp.pkl"),
    "top_expc_pkl": str(sel_dir / "top_expc.pkl"),
    "arch_cfg": base_arch_dict,
    "stage1_ranking": s1_stats,
    "stage2_ranking": s2_stats,
}
(out_dir / "selection_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[SELECT-DONE] champ0={champ0['name']} (Elo={champ0['elo_comb']}, Worst={champ0['worst_comb']}) | "
      f"champ1={champ1['name']} (Elo={champ1['elo_comb']}) | fortress={fortress['name']} (Worst={fortress['worst_comb']})", flush=True)
"""
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = json.dumps({
        "league_dir": str(league_dir),
        "out_dir": str(out_dir),
        "extra_ckpts": extra_ckpts,
        "stage1_games": stage1_games,
        "stage2_games": stage2_games,
        "seed": seed,
    })
    subprocess.run([sys.executable, "-u", "-c", code, payload], check=True)
    return json.loads((out_dir / "selection_summary.json").read_text())


def _file_sha1(p: Path) -> str:
    return hashlib.sha1(p.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league-dir", required=True)
    ap.add_argument("--gauntlet-id", required=True)
    ap.add_argument("--out-root", default="/content/rllib_sw/carbon_sw/runs/redteam")
    ap.add_argument("--extra-internal-ckpts", nargs="*", default=[])
    ap.add_argument("--steps-per-rt", type=int, default=65_000_000)
    ap.add_argument("--stage1-games", type=int, default=512)
    ap.add_argument("--stage2-games", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=9100)
    args = ap.parse_args()

    t0 = time.time()
    league_dir = Path(args.league_dir)
    out_dir = Path(args.out_root) / args.gauntlet_id
    out_dir.mkdir(parents=True, exist_ok=True)

    sel = _select_and_export_in_subproc(
        league_dir=league_dir,
        out_dir=out_dir,
        extra_ckpts=args.extra_internal_ckpts,
        stage1_games=args.stage1_games,
        stage2_games=args.stage2_games,
        seed=args.seed,
    )

    c0_pkl = sel["champ0"]["selected_pkl"]
    c1_pkl = sel["champ1"]["selected_pkl"]
    expp_pkl = sel["top_expp_pkl"]
    ac = sel["arch_cfg"]

    # Build matching scratch arch flags so harvested scratch exploiters stack directly into TPU HBM pool!
    scratch_arch_flags = [
        "--d-model", str(ac.get("d_model", 128)),
        "--num-layers", str(ac.get("num_layers", 2)),
        "--num-heads", str(ac.get("num_heads", 4)),
        "--ff-dim", str(ac.get("ff_dim", 512)),
        "--ff-type", str(ac.get("ff_type", "swiglu")),
        "--head-hidden", str(ac.get("head_hidden", 256)),
        "--compact-missiles", str(ac.get("compact_missiles", 0)),
    ]
    if ac.get("cross_readout", False):
        scratch_arch_flags.append("--cross-readout")
    if ac.get("hs_reentry_fix", False):
        scratch_arch_flags.append("--hs-reentry-fix")

    specs = [
        {
            "id": f"{args.gauntlet_id}_01_scratch_5050_c0",
            "target": c0_pkl,
            "extra": scratch_arch_flags + ["--random-orbit-prob", "0.50", "--lr", "2.5e-4", "--seed", str(args.seed + 1)],
        },
        {
            "id": f"{args.gauntlet_id}_02_scratch_classic_c0",
            "target": c0_pkl,
            "extra": scratch_arch_flags + ["--random-orbit-prob", "0.00", "--lr", "2.5e-4", "--draw-reward", "-0.10", "--step-cost", "1e-4", "--seed", str(args.seed + 2)],
        },
        {
            "id": f"{args.gauntlet_id}_03_warm_classic_c0",
            "target": c0_pkl,
            "extra": ["--init-ckpt", c1_pkl, "--vf-warmup-updates", "12", "--random-orbit-prob", "0.00", "--lr", "1.5e-4", "--draw-reward", "-0.12", "--step-cost", "1.5e-4", "--seed", str(args.seed + 3)],
        },
        {
            "id": f"{args.gauntlet_id}_04_warm_rand_c0",
            "target": c0_pkl,
            "extra": ["--init-ckpt", c1_pkl, "--vf-warmup-updates", "12", "--random-orbit-prob", "1.00", "--lr", "1.5e-4", "--seed", str(args.seed + 4)],
        },
        {
            "id": f"{args.gauntlet_id}_05_scratch_5050_c1",
            "target": c1_pkl,
            "extra": scratch_arch_flags + ["--random-orbit-prob", "0.50", "--lr", "2.5e-4", "--seed", str(args.seed + 5)],
        },
        {
            "id": f"{args.gauntlet_id}_06_warm_brawler_c1",
            "target": c1_pkl,
            "extra": ["--init-ckpt", expp_pkl, "--vf-warmup-updates", "12", "--random-orbit-prob", "0.35", "--lr", "1.6e-4", "--draw-reward", "-0.20", "--step-cost", "2e-4", "--seed", str(args.seed + 6)],
        },
    ]

    rt_results = []
    harvested: List[str] = []
    seen_hashes = set()

    for sp in specs:
        cmd = [
            sys.executable, "-u", "-m", "carbon_sw.redteam",
            "--run-id", sp["id"],
            "--phase", f"P3_{args.gauntlet_id}",
            "--out-dir", str(out_dir),
            "--target", sp["target"],
            "--target-kind", "pkl",
            "--total-env-steps", str(args.steps_per_rt),
            "--eval-every", "100",
        ] + sp["extra"]
        print(f"\n=== [GAUNTLET] Launching {sp['id']} ===", flush=True)
        subprocess.run(cmd, check=True)

        rdir = out_dir / sp["id"]
        res_json = json.loads((rdir / "result.json").read_text()) if (rdir / "result.json").exists() else {}
        rt_results.append({"id": sp["id"], **res_json})

        for cand_name in ("best_exploiter.pkl", "best_classic_exploiter.pkl", "best_rand_exploiter.pkl"):
            cp = rdir / cand_name
            if cp.exists():
                h = _file_sha1(cp)
                if h not in seen_hashes:
                    seen_hashes.add(h)
                    harvested.append(str(cp))

    # Also include top_expp and top_expc from the completed league wave!
    for p in (sel["top_expp_pkl"], sel["top_expc_pkl"]):
        pp = Path(p)
        if pp.exists():
            h = _file_sha1(pp)
            if h not in seen_hashes:
                seen_hashes.add(h)
                harvested.append(str(pp))

    gauntlet_out = {
        "gauntlet_id": args.gauntlet_id,
        "elapsed_min": round((time.time() - t0) / 60.0, 2),
        "selection": {
            "champ0": sel["champ0"],
            "champ1": sel["champ1"],
            "fortress": sel["fortress"],
        },
        "redteam_runs": rt_results,
        "harvested_exploiters": harvested,
    }
    (out_dir / "gauntlet_summary.json").write_text(json.dumps(gauntlet_out, indent=2))
    print(f"\n[GAUNTLET COMPLETE] {args.gauntlet_id} in {(time.time()-t0)/60.0:.1f}m | Harvested {len(harvested)} unique exploiters!", flush=True)


if __name__ == "__main__":
    main()
