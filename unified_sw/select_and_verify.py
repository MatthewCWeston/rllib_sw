#!/usr/bin/env python3
"""
Strict Zero-Leakage Internal League Champion Selection.
Evaluates ONLY our own league checkpoints (mains + persistent exploiter + top pool snapshots + scripted bot_sniper)
with ZERO held-out agents (no release checkpoints, no claude_final, no neon_apex) to select the final champion(s)
by combined Bradley-Terry Elo, Nash meta-weight, worst-case H2H, and bot_sniper forgetting guard.
"""
import argparse
import json
import math
import pickle
import sys
from pathlib import Path
from typing import List

import numpy as np
from tabulate import tabulate

sys.path.insert(0, "/content/rllib_sw")
from unified_sw.env import scripted_sniper_bot
from unified_sw.eval_tpu import (
    PolicyAgent,
    compute_bradley_terry,
    compute_nash_meta,
    eval_head_to_head,
    make_scripted_agent,
    make_unified_agent,
    run_tournament,
)
from unified_sw.model import ArchConfig


def load_uni(name: str, pkl_path: Path) -> PolicyAgent:
    with pkl_path.open("rb") as f:
        ck = pickle.load(f)
    return make_unified_agent(name, ck["actor_params"], ArchConfig(**ck["arch_cfg"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--league-dir", required=True)
    ap.add_argument("--n-games", type=int, default=512)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    ldir = Path(args.league_dir)
    agents: List[PolicyAgent] = []
    # Load all milestone mains + latest mains + exp_persist
    cand_files = sorted(ldir.glob("main0_r*.pkl")) + sorted(ldir.glob("main1_r*.pkl")) + sorted(ldir.glob("expp_r*.pkl"))
    for p in cand_files:
        agents.append(load_uni(p.stem, p))
    # Also include 4 diverse snapshots from league_pool.pkl (early seeds + harvested exploiters)
    pool_pkl = ldir / "league_pool.pkl"
    if pool_pkl.exists():
        with pool_pkl.open("rb") as f:
            pd = pickle.load(f)
        cfg = ArchConfig(**pd["arch_cfg"])
        snaps = pd["snaps"]
        # Pick 2 seeds + 3 latest reset/league exploiters
        picked = [s for s in snaps if s[1] == "seed"][:2]
        exps = [s for s in snaps if s[1] in ("exp_reset", "exp_league")]
        picked += exps[-3:]
        for nm, role, ap_ in picked:
            agents.append(make_unified_agent(f"pool_{nm}", ap_, cfg))
    # Forgetting guard: scripted bot_sniper
    agents.append(make_scripted_agent("bot_sniper", scripted_sniper_bot))

    res_c = run_tournament(agents, n_games=args.n_games, random_orbit_prob=0.0, seed=501, title="Internal Selection Classic (ro=0.0)")
    res_r = run_tournament(agents, n_games=args.n_games, random_orbit_prob=1.0, seed=602, title="Internal Selection Random (ro=1.0)")

    names = [a.name for a in agents]
    sn_idx = names.index("bot_sniper")
    sc_c = np.array(res_c["score_matrix"])
    sc_r = np.array(res_r["score_matrix"])
    sc_avg = 0.5 * (sc_c + sc_r)

    rows = []
    for i, nm in enumerate(names):
        if not (nm.startswith("main0_") or nm.startswith("main1_") or nm.startswith("expp_")):
            continue
        ec, er = res_c["elo"][nm], res_r["elo"][nm]
        comb = 0.5 * (ec + er)
        wc = float(min(sc_avg[i, j] for j in range(len(names)) if j != i))
        sn_c = float(sc_c[i, sn_idx])
        nash_comb = 0.5 * (res_c["nash"][nm] + res_r["nash"][nm])
        rows.append([nm, f"{comb:.1f}", f"{ec:.1f}", f"{er:.1f}", f"{wc*100:.1f}%", f"{nash_comb*100:.1f}%", f"{sn_c*100:.1f}%"])
    rows.sort(key=lambda r: float(r[1]), reverse=True)
    print("\n=== STRICT ZERO-LEAKAGE INTERNAL CHAMPION RANKING ===", flush=True)
    print(tabulate(rows, headers=["Candidate", "Comb Elo", "Classic", "Random", "Worst Avg H2H", "Comb Nash", "vs Sniper (C)"], tablefmt="rounded_outline"), flush=True)

    Path(args.out_json).write_text(json.dumps({"classic": res_c, "random": res_r, "ranking": rows}, indent=2))
    print(f"Saved internal selection JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
