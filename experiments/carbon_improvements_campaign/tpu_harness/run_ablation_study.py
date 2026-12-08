#!/usr/bin/env python3
"""
Controlled 13-Run Ablation Study of `carbon_improvements` over `master` (Matched Compute, 100% Scratch).
Runs:
  - M0_MASTER_BASE        : Faithful `master` baseline
  - C0_FULL_CARBON        : Full `carbon_improvements` (--carbon-recipe) reference
  - A1_NO_PHYSICS         : LOO - Analytical physics features
  - A2_MASTER_ARCH        : LOO - 2L Pre-LN SwiGLU / EmbedMLP / Entity+Cross / ResidualHead -> master 1L Post-LN MeanPool
  - A3_MULTIDISCRETE      : LOO - Joint-24 Categorical -> factored MultiDiscrete([2,3,2,2])
  - A4_SCALAR_MASTER_CRIT : LOO - Privileged 4-Simplex Critic -> master 1L scalar single-pass MSE critic (no time_frac/opp_ego)
  - A5_SCALAR_ANTISYM     : LOO - 4-Simplex CE decomposition only -> scalar antisym MSE with identical privileged inputs
  - A6_LEGACY_PFSP        : LOO - Draw-aware Hybrid PFSP -> master legacy win-only PFSP
  - A7_EARLY_TRUNC_SYM    : LOO - Classic post-ammo survival (`random_orbit_only`) & asym_res=0.15 -> early trunc + sym
  - A8_PPO_MASTER_OPT     : LOO - PPO recipe (dropout=0, ent bonus, gamma=0.998) -> master (dropout=0.1, ent=0, gamma=0.99)
  - F1_LAMBDA_95          : Forward check - gae_lambda=0.95 (carbon_sw) vs 0.80 (carbon_improvements)
  - F2_ROLLOUT_T64        : Forward check - rollout_steps=64 vs 32
  - F3_BOT_CURRICULUM     : Forward check - 10M bot curriculum + 128 forgetting-guard anchor envs

Followed by:
  1. Full 13x13 Dual-Mode Round-Robin Tournament (512 g/pair Classic + 512 g/pair Random = 79,872 games)
  2. Held-out Benchmark Evaluation vs master_pfsp, claude_final, neon_apex0, unified_main1, carbon_final_agent_apex, bot_sniper
"""
import argparse
import json
import math
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np
from tabulate import tabulate

SCRATCH = Path("/root/.gemini/antigravity-cli/brain/55b89ad2-b87c-4fa2-b3aa-0896479ad671/scratch")
OUT_DIR = SCRATCH / "ci_runs" / "ablation_study"


ABLATION_SPECS = [
    # (run_id, label, category, extra_cli_args)
    ("C0_FULL_CARBON", "Full carbon_improvements", "reference", []),
    ("M0_MASTER_BASE", "Master baseline (full revert)", "baseline", [
        "--arch-variant", "master", "--num-layers", "1", "--ff-dim", "2048", "--ff-type", "gelu", "--no-cross-readout",
        "--no-physics", "--action-mode", "multidiscrete",
        "--critic-mode", "single_pass", "--critic-head", "scalar", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--no-time-frac", "--no-unified-id",
        "--pfsp-mode", "legacy_win_only",
        "--allow-early-ammo-trunc", "true", "--asym-res-prob", "0.0",
        "--dropout", "0.1", "--ent-coef", "0.0", "--ent-coef-end", "0.0", "--gamma", "0.99",
    ]),
    ("A1_NO_PHYSICS", "-Physics features (raw 16/22/9)", "loo", [
        "--no-physics",
    ]),
    ("A2_MASTER_ARCH", "-Entity Transformer (master 1L)", "loo", [
        "--arch-variant", "master", "--num-layers", "1", "--ff-dim", "2048", "--ff-type", "gelu",
    ]),
    ("A3_MULTIDISCRETE", "-Joint-24 (factored MultiDisc)", "loo", [
        "--action-mode", "multidiscrete",
    ]),
    ("A4_SCALAR_MASTER_CRIT", "-Simplex4 critic (master 1L MSE)", "loo", [
        "--critic-mode", "single_pass", "--critic-head", "scalar", "--critic-layers", "1", "--critic-ff-dim", "256",
        "--no-time-frac", "--no-unified-id",
    ]),
    ("A5_SCALAR_ANTISYM", "-4-Simplex CE only (antisym MSE)", "loo", [
        "--critic-mode", "antisym", "--critic-head", "scalar",
    ]),
    ("A6_LEGACY_PFSP", "-Hybrid PFSP (legacy win-only)", "loo", [
        "--pfsp-mode", "legacy_win_only",
    ]),
    ("A7_EARLY_TRUNC_SYM", "-Classic survival & asym starts", "loo", [
        "--allow-early-ammo-trunc", "true", "--asym-res-prob", "0.0",
    ]),
    ("A8_PPO_MASTER_OPT", "-PPO recipe (drop=.1,ent=0,g=.99)", "loo", [
        "--dropout", "0.1", "--ent-coef", "0.0", "--ent-coef-end", "0.0", "--gamma", "0.99",
    ]),
    ("F1_LAMBDA_95", "Forward: gae_lambda=0.95", "forward", [
        "--gae-lambda", "0.95",
    ]),
    ("F2_ROLLOUT_T64", "Forward: rollout_steps=64", "forward", [
        "--rollout-steps", "64", "--snapshot-every", "10", "--switch-every", "16",
    ]),
    ("F3_BOT_CURRICULUM", "Forward: 10M bot curr + anchors", "forward", [
        "--sp-curriculum-steps", "10000000", "--anchor-envs", "128", "--sp-envs", "384",
    ]),
]


def summarize_metrics_jsonl(mp: Path) -> Dict:
    if not mp.exists():
        return {}
    rows = [json.loads(l) for l in mp.read_text().splitlines() if l.strip()]
    if not rows:
        return {}
    last = rows[-1]
    tail = rows[-min(5, len(rows)):]
    return {
        "env_steps": last.get("env_steps", 0),
        "elapsed_min": round(last.get("elapsed_sec", 0.0) / 60.0, 2),
        "env_sps": round(last.get("env_sps", 0.0), 0),
        "final_ev": round(float(np.mean([r.get("ev", 0.0) for r in tail])), 3),
        "final_ent": round(float(np.mean([r.get("entropy", 0.0) for r in tail])), 3),
        "final_kl": round(float(np.mean([r.get("approx_kl", 0.0) for r in tail])), 5),
        "final_sp_dr": round(float(np.mean([r.get("sp_dr", 0.0) for r in tail])), 3),
        "mean_sp_dr": round(float(np.mean([r.get("sp_dr", 0.0) for r in rows[len(rows)//3:]])), 3),
        "curve": [
            {
                "steps_m": round(r["env_steps"] / 1e6, 2),
                "ev": r.get("ev"),
                "ent": r.get("entropy"),
                "sp_dr": r.get("sp_dr"),
                "pfsp_c": r.get("pfsp_c"),
                "pfsp_r": r.get("pfsp_r"),
                "um1_c": r.get("unified_main1_c"),
                "um1_r": r.get("unified_main1_r"),
                "cb_c": r.get("carbon_final_agent_apex_c"),
                "cb_r": r.get("carbon_final_agent_apex_r"),
            }
            for r in rows
        ],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60_000_000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tourn-games", type=int, default=512)
    ap.add_argument("--ho-games", type=int, default=512)
    ap.add_argument("--eval-only", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache_dir = SCRATCH / "jax_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["PYTHONPATH"] = str(SCRATCH)
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    env["JAX_COMPILATION_CACHE_DIR"] = str(cache_dir)

    t_all = time.time()
    if not args.eval_only:
        for run_id, label, cat, extra in ABLATION_SPECS:
            final_pkl = OUT_DIR / run_id / "final.pkl"
            if final_pkl.exists():
                print(f"[ABLATION] Skipping already completed {run_id}", flush=True)
                continue
            # Ensure rollout_steps=64 evaluates at the same ~15M step intervals as T=32
            is_t64 = ("--rollout-steps" in extra and extra[extra.index("--rollout-steps") + 1] == "64")
            log_ev = "25" if is_t64 else "50"
            eval_ev = "150" if is_t64 else "300"
            cmd = [
                sys.executable, "-m", "ci_tpu.train_ppo",
                "--run-id", run_id,
                "--out-dir", str(OUT_DIR),
                "--total-env-steps", str(args.steps),
                "--num-envs", "1536",
                "--sp-envs", "512",
                "--gae-lambda", "0.80",
                "--random-orbit-prob", "0.60",
                "--asym-res-prob", "0.15",
                "--seed", str(args.seed),
                "--log-every", log_ev,
                "--eval-every", eval_ev,
                "--eval-games", "256",
                *extra,
            ]
            print(f"\n==================== [{run_id}] {label} ====================", flush=True)
            subprocess.run(cmd, env=env, check=True)

    # Phase B: Full 13x13 Cross-Ablation Dual-Mode Tournament (512 g/pair Classic + 512 g/pair Random)
    # Import JAX lazily ONLY after all training subprocesses have exited (TPU /dev/vfio/0 is single-process!)
    import jax
    from ci_tpu.eval_tpu import (
        eval_head_to_head,
        load_all_heldout_benchmarks,
        make_pkl_agent,
        run_tournament,
    )
    print("\n==================== CROSS-ABLATION 13x13 TOURNAMENT ====================", flush=True)
    agents = []
    param_counts = {}
    for run_id, label, cat, _ in ABLATION_SPECS:
        pkl_p = OUT_DIR / run_id / "final.pkl"
        with pkl_p.open("rb") as f:
            ck = pickle.load(f)
        param_counts[run_id] = {
            "actor_params": int(sum(np.asarray(x).size for x in jax.tree.leaves(ck["actor_params"]))),
            "critic_params": int(sum(np.asarray(x).size for x in jax.tree.leaves(ck["critic_params"]))),
        }
        agents.append(make_pkl_agent(run_id, str(pkl_p)))

    res_c = run_tournament(agents, n_games=args.tourn_games, random_orbit_prob=0.0, seed=7101, title="Ablation 13x13 Classic (ro=0.0)")
    res_r = run_tournament(agents, n_games=args.tourn_games, random_orbit_prob=1.0, seed=7102, title="Ablation 13x13 Random (ro=1.0)")

    # Phase C: Held-out Benchmark Evaluation (Classic & Random, 512 g/matchup)
    print("\n==================== HELD-OUT BENCHMARK EVALUATION ====================", flush=True)
    benchmarks = load_all_heldout_benchmarks()
    ho_names = [b for b in ("pfsp", "claude_final", "neon_apex0", "unified_main1", "carbon_final_agent_apex", "bot_sniper") if b in benchmarks]
    ho_results = {}
    for ag in agents:
        ho_results[ag.name] = {}
        for bn in ho_names:
            rc = eval_head_to_head(ag, benchmarks[bn], n_games=args.ho_games, random_orbit_prob=0.0, seed=7201)
            rr = eval_head_to_head(ag, benchmarks[bn], n_games=args.ho_games, random_orbit_prob=1.0, seed=7202)
            ho_results[ag.name][bn] = {
                "classic": rc,
                "random": rr,
            }
        print(
            f"  {ag.name:22s} | pfsp={ho_results[ag.name]['pfsp']['classic']['score']*100:5.1f}/{ho_results[ag.name]['pfsp']['random']['score']*100:5.1f}% "
            f"| claude={ho_results[ag.name]['claude_final']['classic']['score']*100:5.1f}/{ho_results[ag.name]['claude_final']['random']['score']*100:5.1f}% "
            f"| um1={ho_results[ag.name]['unified_main1']['classic']['score']*100:5.1f}/{ho_results[ag.name]['unified_main1']['random']['score']*100:5.1f}% "
            f"| cb_apex={ho_results[ag.name]['carbon_final_agent_apex']['classic']['score']*100:5.1f}/{ho_results[ag.name]['carbon_final_agent_apex']['random']['score']*100:5.1f}%",
            flush=True,
        )

    # Compile master structured summary JSON
    c0_ec = res_c["elo"]["C0_FULL_CARBON"]
    c0_er = res_r["elo"]["C0_FULL_CARBON"]
    c0_comb = 0.5 * (c0_ec + c0_er)

    rows = []
    idx_of = {nm: i for i, nm in enumerate(res_c["names"])}
    c0_i = idx_of["C0_FULL_CARBON"]
    m0_i = idx_of["M0_MASTER_BASE"]
    sc_c = np.asarray(res_c["score_matrix"])
    sc_r = np.asarray(res_r["score_matrix"])

    for run_id, label, cat, _ in ABLATION_SPECS:
        i = idx_of[run_id]
        ec, er = res_c["elo"][run_id], res_r["elo"][run_id]
        comb = 0.5 * (ec + er)
        nc, nr = res_c["nash"][run_id], res_r["nash"][run_id]
        # Behavioral stats from Classic & Random H2H vs C0 (or average across all opponents)
        diag = summarize_metrics_jsonl(OUT_DIR / run_id / "metrics.jsonl")
        # Average draw rate & episode length across tournament matchups
        c_draws, c_lens, r_draws, r_lens = [], [], [], []
        c_deaths = np.zeros(3, dtype=np.int64)
        r_deaths = np.zeros(3, dtype=np.int64)
        for j, onm in enumerate(res_c["names"]):
            if i == j:
                continue
            k_ab = f"{run_id}_vs_{onm}"
            k_ba = f"{onm}_vs_{run_id}"
            for det, dl, ll, darr in [(res_c["details"], c_draws, c_lens, c_deaths), (res_r["details"], r_draws, r_lens, r_deaths)]:
                if k_ab in det:
                    d = det[k_ab]; dl.append(d["draw_rate"]); ll.append(d["mean_len"]); darr += np.asarray(d["a_deaths"])
                else:
                    d = det[k_ba]; dl.append(d["draw_rate"]); ll.append(d["mean_len"]); darr += np.asarray(d["b_deaths"])
        ho_mean = float(np.mean([
            0.5 * (ho_results[run_id][bn]["classic"]["score"] + ho_results[run_id][bn]["random"]["score"])
            for bn in ("pfsp", "claude_final", "neon_apex0", "unified_main1", "carbon_final_agent_apex")
            if bn in ho_results[run_id]
        ]))
        rows.append({
            "run_id": run_id,
            "label": label,
            "category": cat,
            "actor_params": param_counts[run_id]["actor_params"],
            "critic_params": param_counts[run_id]["critic_params"],
            "comb_elo": round(comb, 2),
            "classic_elo": round(ec, 2),
            "random_elo": round(er, 2),
            "delta_comb_vs_c0": round(comb - c0_comb, 2),
            "delta_c_vs_c0": round(ec - c0_ec, 2),
            "delta_r_vs_c0": round(er - c0_er, 2),
            "h2h_vs_c0_c": round(float(sc_c[i, c0_i]), 4) if i != c0_i else 0.5,
            "h2h_vs_c0_r": round(float(sc_r[i, c0_i]), 4) if i != c0_i else 0.5,
            "h2h_vs_m0_c": round(float(sc_c[i, m0_i]), 4) if i != m0_i else 0.5,
            "h2h_vs_m0_r": round(float(sc_r[i, m0_i]), 4) if i != m0_i else 0.5,
            "nash_comb": round(0.5 * (nc + nr), 4),
            "nash_c": round(nc, 4),
            "nash_r": round(nr, 4),
            "tourn_draw_c": round(float(np.mean(c_draws)), 4),
            "tourn_draw_r": round(float(np.mean(r_draws)), 4),
            "tourn_len_c": round(float(np.mean(c_lens)), 1),
            "tourn_len_r": round(float(np.mean(r_lens)), 1),
            "deaths_c_hf_st_ms": c_deaths.tolist(),
            "deaths_r_hf_st_ms": r_deaths.tolist(),
            "ho_mean_5": round(ho_mean, 4),
            "ho_pfsp_c": round(ho_results[run_id]["pfsp"]["classic"]["score"], 4),
            "ho_pfsp_r": round(ho_results[run_id]["pfsp"]["random"]["score"], 4),
            "ho_claude_c": round(ho_results[run_id]["claude_final"]["classic"]["score"], 4),
            "ho_claude_r": round(ho_results[run_id]["claude_final"]["random"]["score"], 4),
            "ho_um1_c": round(ho_results[run_id]["unified_main1"]["classic"]["score"], 4),
            "ho_um1_r": round(ho_results[run_id]["unified_main1"]["random"]["score"], 4),
            "ho_cb_c": round(ho_results[run_id]["carbon_final_agent_apex"]["classic"]["score"], 4),
            "ho_cb_r": round(ho_results[run_id]["carbon_final_agent_apex"]["random"]["score"], 4),
            "ho_sniper_c": round(ho_results[run_id]["bot_sniper"]["classic"]["score"], 4),
            "ho_sniper_r": round(ho_results[run_id]["bot_sniper"]["random"]["score"], 4),
            "train_diag": diag,
        })

    rows_sorted = sorted(rows, key=lambda r: r["comb_elo"], reverse=True)
    print("\n==================== ABLATION SUMMARY TABLE ====================", flush=True)
    tbl = [[
        r["run_id"], f"{r['comb_elo']:.1f}", f"{r['delta_comb_vs_c0']:+.1f}",
        f"{r['classic_elo']:.1f}", f"{r['random_elo']:.1f}",
        f"{r['h2h_vs_c0_c']*100:.1f}/{r['h2h_vs_c0_r']*100:.1f}%",
        f"{r['ho_mean_5']*100:.1f}%",
        f"{r['train_diag'].get('final_ev', 0):.2f}",
        f"{r['tourn_draw_c']*100:.1f}/{r['tourn_draw_r']*100:.1f}%",
    ] for r in rows_sorted]
    print(tabulate(
        tbl,
        headers=["Variant", "CombElo", "dElo(C0)", "C-Elo", "R-Elo", "vsC0(C/R)", "HO-5Avg", "EV", "Draw(C/R)"],
        tablefmt="rounded_outline",
    ), flush=True)

    full_out = {
        "steps_per_run": args.steps,
        "seed": args.seed,
        "total_elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "summary": rows,
        "summary_sorted": rows_sorted,
        "tournament_classic": res_c,
        "tournament_random": res_r,
        "heldout": ho_results,
    }
    (OUT_DIR / "ablation_results.json").write_text(json.dumps(full_out, indent=2))
    print(f"\n[ABLATION] ALL DONE in {(time.time()-t_all)/60:.1f}m! Saved {OUT_DIR / 'ablation_results.json'}", flush=True)


if __name__ == "__main__":
    main()
