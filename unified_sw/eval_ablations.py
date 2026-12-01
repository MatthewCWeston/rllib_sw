#!/usr/bin/env python3
"""
Round-Robin Tournament & Compute-Efficiency Frontier Evaluator for Phase-2 Ablations (and Final Champions).
Evaluates checkpoints head-to-head against each other AND strictly held-out benchmarks from master,
claude_branch, and neon_branch across both Classic Start (ro=0.0) and Random Orbits (ro=1.0).
"""
import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
from tabulate import tabulate

sys.path.insert(0, "/content/rllib_sw")
from unified_sw.env import scripted_sniper_bot
from unified_sw.eval_tpu import (
    PolicyAgent,
    make_neon_agent,
    make_rllib_agent,
    make_scripted_agent,
    make_unified_agent,
    run_tournament,
)
from unified_sw.model import ArchConfig


def load_unified_ckpt(name: str, pkl_path: str, greedy: bool = False) -> PolicyAgent:
    with open(pkl_path, "rb") as f:
        ck = pickle.load(f)
    cfg = ArchConfig(**ck["arch_cfg"])
    return make_unified_agent(name, ck["actor_params"], cfg, greedy=greedy)


def load_metrics_summary(run_dir: Path) -> Dict[str, Any]:
    mf = run_dir / "metrics.jsonl"
    if not mf.exists():
        return {}
    lines = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
    if not lines:
        return {}
    last = lines[-1]
    tail = lines[-min(5, len(lines)):]
    return {
        "env_steps": last.get("env_steps", 0),
        "elapsed_min": round(last.get("elapsed_sec", 0.0) / 60.0, 2),
        "env_sps": int(last.get("env_sps", 0)),
        "ev_tail": round(float(np.mean([r.get("explained_var", 0.0) for r in tail])), 3),
        "ent_tail": round(float(np.mean([r.get("entropy", 0.0) for r in tail])), 3),
        "sp_dr_tail": round(float(np.mean([r.get("sp_dr", 0.0) for r in tail])), 3),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True, help="Pairs of name=path_to_pkl")
    ap.add_argument("--n-games", type=int, default=512)
    ap.add_argument("--include-baselines", action="store_true", default=True)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    agents: List[PolicyAgent] = []
    run_stats: Dict[str, Dict[str, Any]] = {}
    for spec in args.runs:
        name, pth = spec.split("=", 1)
        agents.append(load_unified_ckpt(name, pth))
        run_stats[name] = load_metrics_summary(Path(pth).parent)

    if args.include_baselines:
        rel = Path("/content/rllib_sw/checkpoints_release")
        neon_ws = Path("/content/wt_neon/sw_workspace")
        claude_dir = Path("/content/wt_claude/exported/final_agent")
        if (neon_ws / "final_agent/champion.pkl").exists():
            agents.append(make_neon_agent("neon_apex0", str(neon_ws / "final_agent/champion.pkl")))
        if (neon_ws / "final_agent_fortress/champion.pkl").exists():
            agents.append(make_neon_agent("neon_apex1", str(neon_ws / "final_agent_fortress/champion.pkl")))
        if (neon_ws / "runs/ab3_phys_j24/final.pkl").exists():
            agents.append(make_neon_agent("neon_ab3_60M", str(neon_ws / "runs/ab3_phys_j24/final.pkl")))
        if claude_dir.exists():
            agents.append(make_rllib_agent("claude_final", str(claude_dir)))
        agents.append(make_rllib_agent("master_pfsp", str(rel / "pfsp")))
        agents.append(make_rllib_agent("master_1111", str(rel / "1111")))
        agents.append(make_scripted_agent("bot_sniper", scripted_sniper_bot))

    res_c = run_tournament(agents, n_games=args.n_games, random_orbit_prob=0.0, seed=101, title="Classic Start (ro=0.0)")
    res_r = run_tournament(agents, n_games=args.n_games, random_orbit_prob=1.0, seed=202, title="Random Orbits (ro=1.0)")

    # Print Combined Efficiency Frontier Summary
    print("\n=== COMBINED EFFICIENCY FRONTIER SUMMARY ===", flush=True)
    rows = []
    for a in agents:
        nm = a.name
        ec, er = res_c["elo"][nm], res_r["elo"][nm]
        comb = 0.5 * (ec + er)
        st = run_stats.get(nm, {})
        rows.append([
            nm,
            f"{comb:.1f}",
            f"{ec:.1f}",
            f"{er:.1f}",
            f"{st.get('env_steps', 0)/1e6:.0f}M" if st else "-",
            f"{st.get('elapsed_min', 0):.1f}m" if st else "-",
            f"{st.get('env_sps', 0):,}" if st else "-",
            f"{st.get('ev_tail', 0):.3f}" if st else "-",
            f"{st.get('ent_tail', 0):.2f}" if st else "-",
            f"{st.get('sp_dr_tail', 0):.3f}" if st else "-",
        ])
    rows.sort(key=lambda r: float(r[1]), reverse=True)
    print(tabulate(
        rows,
        headers=["Agent", "Comb Elo", "Classic", "Random", "Steps", "Time", "Env-SPS", "EV", "Ent", "SP-Draw"],
        tablefmt="rounded_outline",
    ), flush=True)

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"classic": res_c, "random": res_r, "run_stats": run_stats}, indent=2))
        print(f"Saved tournament JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
