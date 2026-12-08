#!/usr/bin/env python3
"""
Zero-Leakage Two-Stage Internal Tournament Selection + 6-Specialist Red-Team Gauntlet (`ci_tpu`).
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
from typing import Dict, List, Tuple

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np
from tabulate import tabulate

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")


def actor_sha1(actor_params) -> str:
    import jax
    h = hashlib.sha1()
    for leaf in jax.tree.leaves(actor_params):
        arr = np.asarray(leaf, dtype=np.float32)
        h.update(arr.tobytes())
    return h.hexdigest()[:16]


def discover_internal_candidates(cand_dirs: List[str]):
    import jax
    from ci_tpu.model import ArchConfig
    seen_sha = set()
    cands = []
    arch_cfg = None
    for d in cand_dirs:
        p = Path(d)
        if not p.exists():
            continue
        for f in sorted(p.rglob("*.pkl")):
            if f.name in ("league_pool.pkl",):
                continue
            try:
                with f.open("rb") as fh:
                    ck = pickle.load(fh)
                if "actor_params" not in ck or "arch_cfg" not in ck:
                    continue
            except Exception:
                continue
            sha = actor_sha1(ck["actor_params"])
            if sha in seen_sha:
                continue
            seen_sha.add(sha)
            if arch_cfg is None:
                ac = dict(ck["arch_cfg"])
                arch_cfg = ArchConfig(**ac)
            role = "other"
            nm = f.stem
            parent = f.parent.name
            if nm.startswith("main0") or nm == "main_0_latest":
                role = "main_0"
            elif nm.startswith("main1") or nm == "main_1_latest":
                role = "main_1"
            elif nm.startswith("expp") or nm == "exp_persist_latest":
                role = "exp_persist"
            elif nm.startswith("expc") or nm == "exp_classic_latest":
                role = "exp_classic"
            elif "exploiter" in nm or "rt_" in parent:
                role = "redteam"
            elif nm in ("best_internal", "best_fortress"):
                role = ck.get("meta", {}).get("leader", ck.get("meta", {}).get("fortress", "main_0"))
            elif parent.startswith(("P1_", "S1_", "S2_", "S3_")):
                role = "phase1"
            cands.append({
                "name": f"{parent}/{nm}",
                "short": f"{parent[:10]}_{nm}",
                "role": role,
                "path": str(f),
                "sha": sha,
                "params": jax.tree.map(jax.numpy.asarray, ck["actor_params"]),
            })
    assert arch_cfg is not None and len(cands) >= 2
    return cands, arch_cfg


def score_stage(cands: List[Dict], cfg, n_games: int, seed: int, title: str):
    from ci_tpu.eval_tpu import compute_bradley_terry, compute_nash_meta, eval_round_robin_same_arch_fast
    params = [c["params"] for c in cands]
    names = [c["name"] for c in cands]
    t0 = time.time()
    sw_c, pay_c = eval_round_robin_same_arch_fast(params, cfg, n_games=n_games, random_orbit_prob=0.0, seed=seed)
    sw_r, pay_r = eval_round_robin_same_arch_fast(params, cfg, n_games=n_games, random_orbit_prob=1.0, seed=seed + 100)
    bt_c = compute_bradley_terry(names, sw_c)
    bt_r = compute_bradley_terry(names, sw_r)
    nash_c = compute_nash_meta(pay_c)
    nash_r = compute_nash_meta(pay_r)
    elo_fn = lambda bt_d, k: 1200.0 + 400.0 * math.log10(max(bt_d[k], 1e-6))

    rows = []
    K = len(cands)
    for i, c in enumerate(cands):
        ec = elo_fn(bt_c, c["name"])
        er = elo_fn(bt_r, c["name"])
        wc = min(sw_c[i, j] / n_games for j in range(K) if j != i)
        wr = min(sw_r[i, j] / n_games for j in range(K) if j != i)
        rows.append({
            "name": c["name"], "role": c["role"], "path": c["path"], "sha": c["sha"],
            "comb_elo": round(0.5 * (ec + er), 2), "classic_elo": round(ec, 2), "random_elo": round(er, 2),
            "worst_c": round(wc, 4), "worst_r": round(wr, 4), "worst_min": round(min(wc, wr), 4),
            "nash_c": round(float(nash_c[i]), 4), "nash_r": round(float(nash_r[i]), 4),
            "nash_comb": round(0.5 * float(nash_c[i] + nash_r[i]), 4),
        })
    rows.sort(key=lambda r: r["comb_elo"], reverse=True)
    print(f"\n=== {title} ({K} agents, {n_games} g/pair/mode, {time.time()-t0:.1f}s) ===", flush=True)
    tbl = [[r["name"], r["role"], f"{r['comb_elo']:.1f}", f"{r['classic_elo']:.1f}", f"{r['random_elo']:.1f}",
            f"{r['worst_c']*100:.1f}%", f"{r['worst_r']*100:.1f}%", f"{r['nash_comb']*100:.1f}%"] for r in rows[:20]]
    print(tabulate(tbl, headers=["Candidate", "Role", "CombElo", "C-Elo", "R-Elo", "WorstC", "WorstR", "Nash"], tablefmt="rounded_outline"), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cand-dirs", nargs="+", required=True)
    ap.add_argument("--stage1-games", type=int, default=256)
    ap.add_argument("--stage2-games", type=int, default=1024)
    ap.add_argument("--run-redteam", action="store_true")
    ap.add_argument("--redteam-only", action="store_true")
    ap.add_argument("--rt-steps", type=int, default=70_000_000)
    ap.add_argument("--rt-gae-lambda", type=float, default=0.80)
    ap.add_argument("--rt-seed-base", type=int, default=9100)
    args = ap.parse_args()

    out = Path(args.out_dir) / args.name
    sel_dir = out / "selected"
    sel_dir.mkdir(parents=True, exist_ok=True)

    if not args.redteam_only:
        cands, cfg = discover_internal_candidates(args.cand_dirs)
        print(f"[GAUNTLET] Discovered {len(cands)} SHA-1 deduplicated internal candidates.", flush=True)

        s1_rows = score_stage(cands, cfg, n_games=args.stage1_games, seed=5001, title=f"{args.name} Stage-1 Screening")
        by_name = {c["name"]: c for c in cands}

        # Advance Top-10 Mains + Top-12 Exploiters/Others to Stage-2 high-precision final!
        s2_cands = []
        seen = set()
        for r in s1_rows:
            if r["role"] in ("main_0", "main_1") and len([x for x in s2_cands if x["role"] in ("main_0", "main_1")]) < 10:
                s2_cands.append(by_name[r["name"]]); seen.add(r["name"])
        for r in s1_rows:
            if r["name"] not in seen and len(s2_cands) < 22:
                s2_cands.append(by_name[r["name"]]); seen.add(r["name"])

        s2_rows = score_stage(s2_cands, cfg, n_games=args.stage2_games, seed=6001, title=f"{args.name} Stage-2 Championship Final")

        mains_s2 = [r for r in s2_rows if r["role"] in ("main_0", "main_1")]
        mains_by_fort = sorted(mains_s2, key=lambda r: r["comb_elo"] + 300.0 * r["worst_min"], reverse=True)
        champ0 = mains_by_fort[0]
        opp_role = "main_1" if champ0["role"] == "main_0" else "main_0"
        opp_mains = [r for r in mains_by_fort if r["role"] == opp_role]
        champ1 = opp_mains[0] if opp_mains else mains_by_fort[min(1, len(mains_by_fort) - 1)]
        apex = mains_s2[0]
        expps = [r for r in s2_rows if r["role"] == "exp_persist"]
        top_expp = expps[0] if expps else champ1

        for dst_nm, row in [("champ0.pkl", champ0), ("champ1.pkl", champ1), ("apex.pkl", apex), ("top_expp.pkl", top_expp)]:
            shutil.copy2(row["path"], sel_dir / dst_nm)

        selection = {"champ0": champ0, "champ1": champ1, "apex": apex, "top_expp": top_expp, "stage1": s1_rows, "stage2": s2_rows}
        (out / "selection.json").write_text(json.dumps(selection, indent=2))
        print(f"\n[GAUNTLET] ZERO-LEAKAGE SELECTED:\n"
              f"  champ0 (Fortress): {champ0['name']} (Elo={champ0['comb_elo']}, Worst={champ0['worst_min']*100:.1f}%, Nash={champ0['nash_comb']*100:.1f}%)\n"
              f"  champ1 (Partner) : {champ1['name']} (Elo={champ1['comb_elo']}, Worst={champ1['worst_min']*100:.1f}%, Nash={champ1['nash_comb']*100:.1f}%)\n"
              f"  apex   (#1 Elo)  : {apex['name']} (Elo={apex['comb_elo']}, Worst={apex['worst_min']*100:.1f}%, Nash={apex['nash_comb']*100:.1f}%)\n"
              f"  top_expp         : {top_expp['name']} (Elo={top_expp['comb_elo']})", flush=True)

        if not args.run_redteam:
            return
        print("[GAUNTLET] Re-run with --redteam-only in a fresh process to launch TPU red-team subprocesses cleanly.", flush=True)
        return

    # 6-Specialist Red-Team Gauntlet attacking champ0 & champ1!
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SCRATCH)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["JAX_COMPILATION_CACHE_DIR"] = str(SCRATCH / "jax_cache")
    (SCRATCH / "jax_cache").mkdir(parents=True, exist_ok=True)
    rt_dir = out / "assassins"
    rt_specs = [
        # (id, target, init_ckpt, ro, dr, sc, seed, is_classic_only)
        ("rt_01_c0_5050_scratch", sel_dir / "champ0.pkl", None, 0.50, 0.0, 0.0, args.rt_seed_base + 1, False),
        ("rt_02_c0_classic_dr",   sel_dir / "champ0.pkl", None, 0.00, -0.10, 1e-4, args.rt_seed_base + 2, True),
        ("rt_03_c0_classic_warm", sel_dir / "champ0.pkl", sel_dir / "champ1.pkl", 0.00, -0.15, 1.5e-4, args.rt_seed_base + 3, True),
        ("rt_04_c1_5050_scratch", sel_dir / "champ1.pkl", None, 0.50, 0.0, 0.0, args.rt_seed_base + 4, False),
        ("rt_05_c1_classic_warm", sel_dir / "champ1.pkl", sel_dir / "champ0.pkl", 0.00, -0.15, 1.5e-4, args.rt_seed_base + 5, True),
        ("rt_06_c1_brawler_warm", sel_dir / "champ1.pkl", sel_dir / "top_expp.pkl", 0.50, -0.20, 2e-4, args.rt_seed_base + 6, False),
        ("rt_07_ep_5050_scratch", sel_dir / "top_expp.pkl", None, 0.50, 0.0, 0.0, args.rt_seed_base + 7, False),
        ("rt_08_ep_classic_warm", sel_dir / "top_expp.pkl", sel_dir / "champ0.pkl", 0.00, -0.15, 1.5e-4, args.rt_seed_base + 8, True),
    ]
    harvested_gen, harvested_cl = [], []
    for rid, tgt, init_ck, ro, dr, sc, sd, is_cl in rt_specs:
        rdir = rt_dir / rid
        if not (rdir / "summary.json").exists():
            cmd = [
                sys.executable, "-m", "ci_tpu.redteam",
                "--run-id", rid, "--out-dir", str(rt_dir),
                "--target", str(tgt), "--target-kind", "pkl",
                "--total-env-steps", str(args.rt_steps),
                "--gae-lambda", str(args.rt_gae_lambda),
                "--random-orbit-prob", str(ro),
                "--draw-reward", str(dr), "--step-cost", str(sc),
                "--ff-type", "swiglu", "--cross-readout", "--hs-reentry-fix",
                "--seed", str(sd), "--eval-every", "100",
            ]
            if init_ck is not None:
                cmd += ["--init-ckpt", str(init_ck), "--vf-warmup-updates", "12"]
            print(f"\n=== Launching Red-Team Assassin {rid} (ro={ro}, dr={dr}, warm={init_ck is not None}) ===", flush=True)
            subprocess.run(cmd, env=env, check=True)
        if (rdir / "best_exploiter.pkl").exists():
            (harvested_cl if is_cl else harvested_gen).append(str(rdir / "best_exploiter.pkl"))
        if (rdir / "best_classic_exploiter.pkl").exists():
            harvested_cl.append(str(rdir / "best_classic_exploiter.pkl"))

    (out / "harvested.json").write_text(json.dumps({
        "general_exploiters": harvested_gen,
        "classic_exploiters": harvested_cl,
    }, indent=2))
    print(f"\n[GAUNTLET] Harvested {len(harvested_gen)} general + {len(harvested_cl)} classic assassins!", flush=True)


if __name__ == "__main__":
    main()
