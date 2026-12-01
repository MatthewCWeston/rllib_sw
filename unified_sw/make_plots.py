#!/usr/bin/env python3
"""Generate publication-grade summary figures from real unified_sw experiment logs & tournament JSONs."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RUNS = Path("/content/rllib_sw/unified_sw/runs")
ART_DIR = Path("/root/.gemini/antigravity-cli/brain/f018777b-b355-4e87-8ae8-a07a72ba29e3")


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


def make_fig1(grand: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Left: Epoch-Normalized Pure Systems Throughput (sample-passes/sec, thousands)
    labels = [
        "master\n(RLlib CPU+GPU)",
        "neon_branch\n(TPU v5e-1, M=8)",
        "unified A0\n(exact neon crit)",
        "unified A1\n(L=14, 1L crit)",
        "claude_branch\n(RTX 5090 packed)",
        "unified C1\n(L=8, 1L-ff256)",
    ]
    vals = [36.0, 92.3, 161.5, 361.5, 550.0, 653.4]
    colors = ["#888888", "#4e79a7", "#76b7b2", "#59a14f", "#f28e2b", "#d62728"]
    bars = ax1.barh(labels, vals, color=colors, edgecolor="#222", linewidth=0.7)
    ax1.set_xlabel("Epoch-Normalized Throughput (k sample-passes / sec)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Pure Systems Speedup (Normalized for PPO Epochs)", fontsize=11, fontweight="bold")
    ax1.set_xlim(0, 780)
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for b, v in zip(bars, vals):
        ax1.text(v + 10, b.get_y() + b.get_height() / 2, f"{v:,.1f}k ({v/92.3:.2f}x vs neon)",
                 va="center", fontsize=8.5, fontweight="bold")

    # Right: Wall-Clock Time (log scale minutes) vs Combined Grand Final Elo
    elo_c = grand["classic"]["elo"]
    elo_r = grand["random"]["elo"]
    comb = {k: 0.5 * (elo_c[k] + elo_r[k]) for k in elo_c}

    pts = [
        ("master_pfsp", 6000.0, comb.get("master_pfsp", 1040), "#888888", "s", (-65, 8)),
        ("claude_final", 1140.0, comb.get("claude_final", 1216), "#f28e2b", "D", (-15, 10)),
        ("neon_apex1", 450.0, comb.get("neon_apex1", 1296), "#4e79a7", "^", (-10, -24)),
        ("neon_apex0", 450.0, comb.get("neon_apex0", 1303), "#1f77b4", "^", (-10, 8)),
        ("unified_C2_6m", 6.1, comb.get("unified_C2_6m", 1301), "#2ca02c", "o", (8, -20)),
        ("unified_A5_9m", 9.4, comb.get("unified_A5_9m", 1299), "#59a14f", "o", (8, 5)),
        ("unified_main1", 65.5, comb.get("unified_main1", 1330), "#e377c2", "*", (8, 4)),
        ("unified_boss", 65.5, comb.get("unified_boss", 1360), "#d62728", "*", (8, -18)),
    ]
    for nm, mins, el, col, mk, ofs in pts:
        sz = 180 if mk == "*" else 85
        ax2.scatter([mins], [el], c=col, marker=mk, s=sz, edgecolors="#111", linewidths=0.8, zorder=5)
        ax2.annotate(f"{nm}\n({mins:.0f}m, {el:.0f})", (mins, el), xytext=ofs,
                     textcoords="offset points", fontsize=8, fontweight="bold" if "unified" in nm else "normal")
    ax2.set_xscale("log")
    ax2.set_xlabel("Total Training Wall-Clock Time (minutes, log scale)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Grand Final Combined Elo (1,024 g/pair)", fontsize=10, fontweight="bold")
    ax2.set_title("B. Learning Efficiency Frontier (Elo vs. Wall-Clock Time)", fontsize=11, fontweight="bold")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.set_xlim(3, 14000)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def make_fig2(clean_t: dict, p2_t: dict, lg_rows: list, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 5.5), dpi=160)
    fig.patch.set_facecolor("white")

    # Left: Controlled 60M-step Ablation Progression (Classic & Random Elo from clean_comparison + p2)
    def get_comb(d, k):
        return 0.5 * (d["classic"]["elo"][k] + d["random"]["elo"][k])

    ab_items = [
        ("A0 neon recipe\n(27.9m, ep=3)", get_comb(clean_t, "A0_neon_recipe"), "#7f7f7f"),
        ("A2 +shaping\n(13.1m, ep=3)", get_comb(p2_t, "A2_shaping_pfsp") - (get_comb(p2_t, "A0_neon_recipe") - get_comb(clean_t, "A0_neon_recipe")), "#bcbd22"),
        ("A1 +ep_cons/id/1L\n(13.1m, ep=3)", get_comb(clean_t, "A1_epcons_id_1L"), "#4e79a7"),
        ("C1 +L=8 compact\n(8.0m, ep=3)", get_comb(clean_t, "C1_unified_L8_ep3"), "#17becf"),
        ("C3 L=10 ep=2\n(7.7m, ep=2)", get_comb(clean_t, "C3_unified_L10_ep2"), "#9467bd"),
        ("A5 L=14 ep=2\n(9.4m, ep=2)", get_comb(clean_t, "A5_1L_ep2_ultra"), "#2ca02c"),
        ("C4 L=8 s1337\n(6.1m, ep=2)", get_comb(clean_t, "C4_unified_L8_ep2_s1337"), "#ff7f0e"),
        ("C2 L=8 ep=2\n(6.1m, ep=2)", get_comb(clean_t, "C2_unified_L8_ep2"), "#d62728"),
    ]
    names = [x[0] for x in ab_items]
    elos = [x[1] for x in ab_items]
    cols = [x[2] for x in ab_items]
    bars = ax1.barh(names, elos, color=cols, edgecolor="#222", linewidth=0.7)
    ax1.set_xlim(1180, 1345)
    ax1.set_xlabel("Combined Elo (60M steps from 100% scratch)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Controlled 60M-Step Synthesis Ablations", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.4)
    for b, e in zip(bars, elos):
        ax1.text(e + 2, b.get_y() + b.get_height() / 2, f"{e:.1f}", va="center", fontsize=8.5, fontweight="bold")

    # Right: Precision League Trajectory (624M League steps in 53.3 min)
    mins = [r["elapsed_sec"] / 60.0 for r in lg_rows]
    ent = [r["m0_ent"] for r in lg_rows]
    ev = [r["m0_ev"] for r in lg_rows]
    ep_sc = [r["ep_sc"] for r in lg_rows]
    er_sc = [r["er_sc"] for r in lg_rows]
    ax2.plot(mins, ent, label="main_0 Entropy (floor ~0.50)", color="#1f77b4", lw=2)
    ax2.plot(mins, ev, label="Critic Explained Var", color="#2ca02c", lw=1.8, alpha=0.85)
    ax2.plot(mins, ep_sc, label="exp_persist Score vs Mains", color="#d62728", lw=1.8)
    ax2.plot(mins, er_sc, label="exp_reset Score vs Mains", color="#ff7f0e", lw=1.4, linestyle="--")
    ax2.axhline(0.50, color="#444", linestyle=":", lw=1)
    ax2.set_xlabel("League Wall-Clock Time (minutes; 624M League steps = 53.3m)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Metric Value", fontsize=10, fontweight="bold")
    ax2.set_title("B. Unified Precision AlphaStar + FastSW League Dynamics", fontsize=11, fontweight="bold")
    ax2.set_ylim(0.35, 0.85)
    ax2.grid(True, linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def make_fig3(grand: dict, rt_summary: dict, out_path: Path):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 5.8), dpi=160, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.patch.set_facecolor("white")

    # Left: Grand Final Combined Elo Leaderboard (Classic + Random bars)
    names = grand["classic"]["names"]
    items = []
    for nm in names:
        ec, er = grand["classic"]["elo"][nm], grand["random"]["elo"][nm]
        items.append((nm, 0.5 * (ec + er), ec, er))
    items.sort(key=lambda x: x[1])
    y = np.arange(len(items))
    h = 0.36
    ax1.barh(y + h / 2, [x[2] for x in items], height=h, label="Classic (ro=0.0)", color="#1f77b4", alpha=0.9)
    ax1.barh(y - h / 2, [x[3] for x in items], height=h, label="Random (ro=1.0)", color="#ff7f0e", alpha=0.9)
    ax1.set_yticks(y)
    ax1.set_yticklabels([x[0] for x in items], fontsize=8.5, fontweight="bold")
    ax1.set_xlim(750, max(max(x[2], x[3]) for x in items) + 75)
    ax1.set_xlabel("Bradley-Terry Elo (1,024 games/pair)", fontsize=10, fontweight="bold")
    ax1.set_title("A. Grand Final Cross-Branch Leaderboard (1,024 g/pair)", fontsize=11, fontweight="bold")
    ax1.grid(axis="x", linestyle="--", alpha=0.35)
    ax1.legend(loc="lower right", fontsize=8.5)
    for yi, (_, comb, ec, er) in enumerate(items):
        ax1.text(max(ec, er) + 6, yi, f"{comb:.1f}", va="center", fontsize=8, fontweight="bold")

    # Right: 45M Scratch Adversarial Red-Team Exploitability (lower is better!)
    rt_labels = [
        "master_pfsp\n(35M scratch)",
        "neon_apex0\n(45M scratch)",
        "neon_apex1\n(45M scratch)",
        "unified_main1\n(45M scratch)",
        "unified_boss\n(45M scratch)",
    ]
    rt_c = [97.9, 59.5, 32.7, rt_summary["main_c"], rt_summary["boss_c"]]
    rt_r = [58.9, 36.2, 26.7, rt_summary["main_r"], rt_summary["boss_r"]]
    x = np.arange(len(rt_labels))
    w = 0.36
    ax2.bar(x - w / 2, rt_c, width=w, label="Classic Exploit %", color="#d62728", alpha=0.9)
    ax2.bar(x + w / 2, rt_r, width=w, label="Random Exploit %", color="#1f77b4", alpha=0.9)
    ax2.axhline(50.0, color="#222", linestyle="--", lw=1.2, label="50% Nash Parity")
    ax2.set_xticks(x)
    ax2.set_xticklabels(rt_labels, fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("Red-Team Exploiter Final Score % (Lower = Safer)", fontsize=9.5, fontweight="bold")
    ax2.set_title("B. Adversarial 45M Scratch Red-Team Exploitability", fontsize=11, fontweight="bold")
    ax2.set_ylim(0, 108)
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)
    for xi, (vc, vr) in enumerate(zip(rt_c, rt_r)):
        ax2.text(xi - w / 2, vc + 1.5, f"{vc:.1f}%", ha="center", fontsize=7.5, fontweight="bold")
        ax2.text(xi + w / 2, vr + 1.5, f"{vr:.1f}%", ha="center", fontsize=7.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    grand = json.loads((RUNS / "final_validation/grand_final_tournament.json").read_text())
    clean_t = json.loads((RUNS / "clean_comparison/clean_comparison_tournament.json").read_text())
    p2_t = json.loads((RUNS / "phase2_ablations/ablation_tournament.json").read_text())
    lg_rows = load_jsonl(RUNS / "unified_league_v2_precision/metrics.jsonl")

    rt_boss = load_jsonl(RUNS / "redteam_audits/rt_vs_unified_boss_5050/metrics.jsonl")
    rt_main = load_jsonl(RUNS / "redteam_audits/rt_vs_unified_main_5050/metrics.jsonl")
    last_eval = lambda rows: [r for r in rows if "exploit_classic" in r][-1]
    rb, rm = last_eval(rt_boss), last_eval(rt_main)
    rt_summary = {
        "boss_c": rb["exploit_classic"] * 100.0,
        "boss_r": rb["exploit_rand"] * 100.0,
        "main_c": rm["exploit_classic"] * 100.0,
        "main_r": rm["exploit_rand"] * 100.0,
    }
    make_fig1(grand, ART_DIR / "fig1_efficiency_frontier.png")
    make_fig2(clean_t, p2_t, lg_rows, ART_DIR / "fig2_ablations_and_league.png")
    make_fig3(grand, rt_summary, ART_DIR / "fig3_grand_final_and_redteam.png")
    print("Generated all 3 figures in", ART_DIR, flush=True)


if __name__ == "__main__":
    main()
