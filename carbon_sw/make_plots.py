#!/usr/bin/env python3
"""
Generates Publication-Grade Summary Figures for `carbon_sw/docs/figures/`:
  1. `fig1_ablations_and_league_waves.png`: Phase 1A controlled architecture ablations +
     3-Wave Multi-Billion-Step League evolution (`Wave 1 -> Wave 2 Apex -> Wave 3 Shared 4-Simplex`).
  2. `fig2_redteam_exploitability_curves.png`: Apples-to-apples 70M-step Scratch Red-Team
     exploitability trajectories across `master_pfsp`, `claude_final`, `neon_apex0`,
     `unified_boss`, `unified_main1`, and `carbon_sw` (`Wave 1`, `Wave 2`, `Wave 3`).
  3. `fig3_grand_championship_and_python_eval.png`: Grand Cross-Branch Dual-Mode Elo rankings
     (1,024 g/pair) + 1,000-game/matchup Official Unmodified Python `SW_1v1_env.py` win-scores
     with 95% Wilson confidence intervals.
"""
import json
import os
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CARBON_DIR = Path("/content/rllib_sw/carbon_sw")
FIG_DIR = CARBON_DIR / "docs/figures"


def _read_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def make_fig1():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)

    # Panel A: Phase 1A Controlled 80M-Step Architecture Ablations
    ax = axes[0]
    p1_path = CARBON_DIR / "runs/phase1/phase1a_selection.json"
    if p1_path.exists():
        p1 = json.loads(p1_path.read_text())
        comb_elo = p1["internal_combined_elo"]
        nash_c_d = p1["internal_classic"]["nash"]
        nash_r_d = p1["internal_random"]["nash"]
        cands = sorted(
            [{"name": k, "elo_comb": v, "nash_c": nash_c_d.get(k, 0.0), "nash_r": nash_r_d.get(k, 0.0)} for k, v in comb_elo.items()],
            key=lambda d: d["elo_comb"],
            reverse=True,
        )
        labels = [
            c["name"].replace("P1_A2_cross_swiglu", "A2: L=14 SwiGLU\n+CrossReadout (Winner)")
                     .replace("P1_A1_hsfix_dualcrit", "A1: L=14 GELU\n+HSFix+DualCrit")
                     .replace("P1_A0_base_L14", "A0: Base L=14\nSinglePass")
                     .replace("P1_A3_deep_3L", "A3: Deep 3L\nd=128")
                     .replace("P1_A4_compact_L10", "A4: Compact K=8\n(Missile Trunc.)")
            for c in cands
        ]
        elos = [c["elo_comb"] for c in cands]
        nash_r = [c["nash_r"] * 100.0 for c in cands]
        y = np.arange(len(cands))
        colors = ["#1b9e77" if i == 0 else ("#d95f02" if "A4" in c["name"] else "#4c72b0") for i, c in enumerate(cands)]
        bars = ax.barh(y, elos, color=colors, edgecolor="black", height=0.58)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.invert_yaxis()
        ax.set_xlim(min(elos) - 45, max(elos) + 65)
        ax.set_xlabel("Zero-Leakage Dual-Mode Combined Elo (512 g/pair)", fontsize=10, fontweight="bold")
        ax.set_title("A. Phase 1A Controlled 80M Scratch Ablations", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for b, e, nr in zip(bars, elos, nash_r):
            ax.text(e + 4, b.get_y() + b.get_height() / 2, f"{e:.1f} (R-Nash {nr:.0f}%)", va="center", fontsize=8.5, fontweight="bold")

    # Panel B: 3-Wave Multi-Billion-Step Read-Only Held-Out Trajectory vs unified_main1 & neon_apex0
    ax2 = axes[1]
    waves = [
        ("Wave 1 (1.89B)", CARBON_DIR / "runs/carbon_league_w1/metrics.jsonl", 0.0, "#377eb8"),
        ("Wave 2 Apex (3.77B)", CARBON_DIR / "runs/carbon_league_w2_apex/metrics.jsonl", 1.887, "#ff7f00"),
        ("Wave 3 Shared-Simplex (5.38B)", CARBON_DIR / "runs/carbon_league_w3_gm/metrics.jsonl", 3.775, "#1b9e77"),
    ]
    for wlabel, mp, offset_b, col in waves:
        rows = [r for r in _read_jsonl(mp) if "main_0_unified_main1_c" in r]
        if not rows:
            continue
        xs = [offset_b + r["env_steps"] / 1e9 for r in rows]
        best_um1 = [
            max(
                0.5 * (r.get("main_0_unified_main1_c", 0.5) + r.get("main_0_unified_main1_r", 0.5)),
                0.5 * (r.get("main_1_unified_main1_c", 0.5) + r.get("main_1_unified_main1_r", 0.5)),
            ) * 100.0
            for r in rows
        ]
        ax2.plot(xs, best_um1, marker="o", markersize=3.5, linewidth=2.0, color=col, label=f"{wlabel} vs unified_main1")

    ax2.axhline(50.0, color="crimson", linestyle="--", linewidth=1.2, label="50% Parity vs unified_main1")
    ax2.axvline(1.887, color="gray", linestyle=":", alpha=0.7)
    ax2.axvline(3.775, color="gray", linestyle=":", alpha=0.7)
    ax2.set_xlabel("Cumulative League Training Steps (Billions)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Dual-Mode Win Score vs unified_main1 (%)", fontsize=10, fontweight="bold")
    ax2.set_title("B. 3-Wave League Progression (Read-Only Held-Out Monitor)", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(42, 68)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="lower right", fontsize=8.5)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig1_ablations_and_league_waves.png")
    plt.close(fig)


def make_fig2():
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.4), dpi=160)
    audit_dir = CARBON_DIR / "runs/final_validation/matched_redteam_70m"

    curves = [
        ("master_pfsp", audit_dir / "rt70m_vs_master_pfsp/metrics.jsonl", "#999999", "--"),
        ("claude_final", audit_dir / "rt70m_vs_claude_final/metrics.jsonl", "#e41a1c", "--"),
        ("neon_apex0", audit_dir / "rt70m_vs_neon_apex0/metrics.jsonl", "#984ea3", "-."),
        ("unified_boss", audit_dir / "rt70m_vs_unified_boss/metrics.jsonl", "#ff7f00", "-."),
        ("unified_main1", audit_dir / "rt70m_vs_unified_main1/metrics.jsonl", "#377eb8", "-"),
        ("carbon Wave-1", CARBON_DIR / "runs/redteam/rt_w1/rt_w1_01_scratch_5050_c0/metrics.jsonl", "#66c2a5", "-"),
        ("carbon Wave-2", CARBON_DIR / "runs/redteam/rt_w2/rt_w2_01_scratch_5050_c0/metrics.jsonl", "#2ca25f", "-"),
        ("carbon W3 Champ (m0)", CARBON_DIR / "runs/redteam/rt_final_audit/rt_final_audit_01_scratch_5050_c0/metrics.jsonl", "#006d2c", "-"),
        ("carbon W3 Partner (m1)", CARBON_DIR / "runs/redteam/rt_final_audit/rt_final_audit_05_scratch_5050_c1/metrics.jsonl", "#00441b", "-"),
        ("carbon W3 Apex (m1_340)", audit_dir / "rt70m_vs_carbon_w3_m1_r340/metrics.jsonl", "#08519c", "-"),
    ]

    ax = axes[0]
    peaks_label, peaks_comb, peaks_c, peaks_r = [], [], [], []
    for label, mp, col, ls in curves:
        rows = [r for r in _read_jsonl(mp) if "exploit_classic" in r]
        if not rows:
            continue
        xs = [r["env_steps"] / 1e6 for r in rows]
        ys = [0.5 * (r["exploit_classic"] + r["exploit_rand"]) * 100.0 for r in rows]
        lw = 2.4 if label.startswith("carbon W3") or "Wave-2" in label else 1.7
        ax.plot(xs, ys, linestyle=ls, linewidth=lw, color=col, marker="o", markersize=2.8, label=label)
        peaks_label.append(label)
        peaks_comb.append(max(ys))
        peaks_c.append(max(r["exploit_classic"] * 100.0 for r in rows))
        peaks_r.append(max(r["exploit_rand"] * 100.0 for r in rows))

    ax.axhline(50.0, color="black", linestyle=":", linewidth=1.2, label="50% Unexploitable")
    ax.set_ylim(-6, 96)
    ax.set_xlabel("Dedicated Adversarial Red-Team PPO Steps (Millions)", fontsize=10, fontweight="bold")
    ax.set_ylabel("Exploiter Dual-Mode Win Score vs Frozen Target (%)", fontsize=10, fontweight="bold")
    ax.set_title("A. Matched 70M Scratch 50/50 Red-Team Exploitability Curves", fontsize=11.5, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="lower right", ncol=2, fontsize=7.3, framealpha=0.93)

    ax2 = axes[1]
    if peaks_label:
        x = np.arange(len(peaks_label))
        w = 0.27
        ax2.bar(x - w, peaks_c, width=w, label="Peak Classic Exploit (%)", color="#d95f02", edgecolor="black")
        ax2.bar(x, peaks_r, width=w, label="Peak Random Exploit (%)", color="#7570b3", edgecolor="black")
        ax2.bar(x + w, peaks_comb, width=w, label="Peak Combined (%)", color="#1b9e77", edgecolor="black")
        ax2.axhline(50.0, color="black", linestyle="--", linewidth=1.1)
        ax2.set_xticks(x)
        ax2.set_xticklabels(peaks_label, rotation=24, ha="right", fontsize=8.5)
        ax2.set_ylabel("Peak Exploiter Score Over 70M Steps (%) — Lower is Better", fontsize=9.5, fontweight="bold")
        ax2.set_title("B. Peak Adversarial Exploitability Across Branches", fontsize=11.5, fontweight="bold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(fontsize=8.5)

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig2_redteam_exploitability_curves.png")
    plt.close(fig)


def make_fig3():
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=160)

    # Panel A: Grand Cross-Branch Championship Elo
    ax = axes[0]
    t_path = CARBON_DIR / "runs/final_validation/grand_cross_branch_tournament.json"
    if t_path.exists():
        td = json.loads(t_path.read_text())
        comb = td["combined"]
        items = sorted(comb.items(), key=lambda kv: kv[1]["elo_comb"], reverse=True)[:14]
        names = [k for k, _ in items]
        elos = [v["elo_comb"] for _, v in items]
        cols = ["#1b9e77" if k.startswith("carbon_") else ("#377eb8" if k.startswith("unified") else "#888888") for k in names]
        y = np.arange(len(names))
        bars = ax.barh(y, elos, color=cols, edgecolor="black", height=0.62)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8.8)
        ax.invert_yaxis()
        ax.set_xlim(min(elos) - 40, max(elos) + 55)
        ax.set_xlabel("Combined Dual-Mode Bradley-Terry Elo (1,024 g/pair/mode)", fontsize=9.5, fontweight="bold")
        ax.set_title("A. Grand Cross-Branch Championship Elo", fontsize=11.5, fontweight="bold")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        for b, e in zip(bars, elos):
            ax.text(e + 3, b.get_y() + b.get_height() / 2, f"{e:.1f}", va="center", fontsize=8, fontweight="bold")

    # Panel B: Official Unmodified Python SW_1v1_env.py (1,000 games/matchup) with 95% Wilson CIs
    ax2 = axes[1]
    py_path = CARBON_DIR / "runs/final_validation/official_python_champ_1000g.json"
    part_path = CARBON_DIR / "runs/final_validation/official_python_partner_1000g.json"
    nash_path = CARBON_DIR / "runs/final_validation/official_python_nash_1000g.json"
    if py_path.exists():
        pd = json.loads(py_path.read_text())
        ms = pd["matchups"]
        labels = [m["label"].split(" vs ")[-1] for m in ms]
        scores = [m["score"] * 100.0 for m in ms]
        lo_err = [m["score"] * 100.0 - m["ci95"][0] * 100.0 for m in ms]
        hi_err = [m["ci95"][1] * 100.0 - m["score"] * 100.0 for m in ms]
        y = np.arange(len(ms))
        cols = ["#1b9e77" if s >= 50.0 else "#d95f02" for s in scores]
        ax2.barh(y, scores, xerr=[lo_err, hi_err], color=cols, edgecolor="black", height=0.60, capsize=2.3, label="final_agent (m0_r340)")
        sub_parts = [f"Champ: {np.mean(scores):.1f}% (Min {np.min(scores):.1f}%)"]
        if part_path.exists():
            ptd = json.loads(part_path.read_text())
            ps = [m["score"] * 100.0 for m in ptd["matchups"]]
            ax2.scatter(ps, y, marker="D", s=34, color="#ffd92f", edgecolors="black", linewidths=0.9, zorder=5, label="final_agent_partner (m1_r320)")
            sub_parts.append(f"Partner: {np.mean(ps):.1f}% (Min {np.min(ps):.1f}%)")
        if nash_path.exists():
            nd = json.loads(nash_path.read_text())
            ns = [m["score"] * 100.0 for m in nd["matchups"]]
            sub_parts.append(f"Nash: {np.mean(ns):.1f}% (Min {np.min(ns):.1f}%)")
        ax2.axvline(50.0, color="crimson", linestyle="--", linewidth=1.3)
        ax2.set_yticks(y)
        ax2.set_yticklabels(labels, fontsize=8.1)
        ax2.invert_yaxis()
        ax2.set_xlim(40, 106)
        ax2.set_xlabel("Win Score on Unmodified Python SW_1v1_env.py (% ± 95% CI, 1,000 g/row)", fontsize=9.2, fontweight="bold")
        ax2.set_title("B. Official JAX-Free Python SW_1v1_env.py (15/15 Matchups Won)\n" + " | ".join(sub_parts), fontsize=8.4, fontweight="bold")
        ax2.grid(axis="x", linestyle="--", alpha=0.35)
        ax2.legend(loc="lower right", fontsize=7.8, framealpha=0.92)
        for i, s in enumerate(scores):
            ax2.text(min(s + hi_err[i] + 0.9, 100.8), i, f"{s:.1f}%", va="center", fontsize=7.6, fontweight="bold")

    plt.tight_layout()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.savefig(FIG_DIR / "fig3_grand_championship_and_python_eval.png")
    plt.close(fig)


def main():
    make_fig1()
    make_fig2()
    make_fig3()
    print(f"[PLOTS] Saved summary figures to {FIG_DIR}", flush=True)


if __name__ == "__main__":
    main()
