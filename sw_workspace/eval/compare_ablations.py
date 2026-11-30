#!/usr/bin/env python3
"""Summarizes all Phase 1 ablation runs from experiments/*/metrics.jsonl."""
import json
from pathlib import Path
from tabulate import tabulate

EXP_DIR = Path("/content/sw_workspace/experiments")


def main():
    rows = []
    for run_dir in sorted(EXP_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        m_path = run_dir / "metrics.jsonl"
        if not m_path.exists():
            continue
        lines = [json.loads(l) for l in m_path.read_text().splitlines() if l.strip()]
        if not lines:
            continue
        last = lines[-1]
        evals = [l for l in lines if "score_pfsp_classic" in l]
        best_c = max((l["score_pfsp_classic"] for l in evals), default=None)
        best_r = max((l.get("score_pfsp_rand", 0.0) for l in evals), default=None)
        best_comb_rec = max(
            evals,
            key=lambda l: 0.5 * l["score_pfsp_classic"] + 0.5 * l.get("score_pfsp_rand", 0.0),
            default=None,
        )
        hb_path = run_dir / "heartbeat.json"
        status = json.loads(hb_path.read_text()).get("status", "?") if hb_path.exists() else "?"
        rows.append([
            run_dir.name,
            status,
            f"{last.get('env_steps', 0)/1e6:.1f}M",
            f"{last.get('steps_per_sec', 0):,.0f}",
            f"{last.get('entropy', 0):.2f}",
            f"{last.get('explained_var', 0):.2f}",
            f"{best_comb_rec['score_pfsp_classic']*100:.1f}%" if best_comb_rec else "-",
            f"{best_comb_rec.get('score_pfsp_rand', 0)*100:.1f}%" if best_comb_rec else "-",
            f"{best_comb_rec.get('score_pfsp_classic_greedy', 0)*100:.1f}%" if best_comb_rec else "-",
            f"{best_comb_rec.get('score_bot_sniper_classic', 0)*100:.1f}%" if best_comb_rec else "-",
            f"{best_comb_rec.get('star_death_pfsp', 0)*100:.1f}%" if best_comb_rec else "-",
        ])
    print(tabulate(
        rows,
        headers=["Run", "Status", "Steps", "SPS", "Ent", "EV", "vs_pfsp(C)", "vs_pfsp(R)", "vs_pfsp(C-G)", "vs_sniper", "StarD"],
        tablefmt="rounded_outline",
    ))


if __name__ == "__main__":
    main()
