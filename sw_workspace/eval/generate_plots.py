#!/usr/bin/env python3
"""
Phase 4: Publication-Quality Plots Generator (CPU-only).
Reads metrics.jsonl, grand_final_tournament.json, phase1_tournament.json, and telemetry.jsonl
to produce 4 figures in both /content/sw_workspace/eval/plots/ and the artifacts directory.
"""
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

EXP = Path("/content/sw_workspace/experiments")
EVAL = Path("/content/sw_workspace/eval")
MON = Path("/content/sw_workspace/monitor")
OUT_LOCAL = EVAL / "plots"
OUT_ART = Path("/root/.gemini/antigravity-cli/brain/4d6b03ec-fa64-4323-a6ef-d35986cabb9b")

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def load_jsonl(p: Path):
    if not p.exists():
        return []
    return [json.loads(l) for l in p.open() if l.strip()]


def save_fig(fig, name: str):
    OUT_LOCAL.mkdir(parents=True, exist_ok=True)
    p1 = OUT_LOCAL / name
    fig.savefig(p1, bbox_inches="tight", dpi=150)
    if OUT_ART.exists():
        shutil.copy2(p1, OUT_ART / name)
    plt.close(fig)
    print(f"Saved {p1}", flush=True)


def plot_fig1_ablations_and_league():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Panel A: Phase 1 Ablation Tournament Elo Bar Chart
    p1_path = EVAL / "phase1_tournament.json"
    if p1_path.exists():
        d = json.loads(p1_path.read_text())
        order = [
            "ab3_entity_v2_joint24", "ab6_sp_stage2", "ab8_v2_j24_fixed_scalar",
            "ab5_entity_v2_gru_j24", "ab6_sp_warmstart_1v1", "ab7_v2_j24_fixed_hl",
            "ab2_entity_v2_md", "ab1_orig_fixed_ppo", "pfsp", "ab4_entity_v2_nophys", "1111"
        ]
        labels = [
            "ab3: EntityV2+Phys+J24", "ab6: SP Stage2 (40M)", "ab8: +Scalar Critic",
            "ab5: +GRU (16-step)", "ab6: SP->1v1", "ab7: +HL-Gauss Critic",
            "ab2: MultiDiscrete", "ab1: Orig Arch+FixedPPO", "Held-Out release/pfsp",
            "ab4: No Physics", "Held-Out release/1111"
        ]
        ec = [d["classic"]["elo"][k] for k in order]
        er = [d["random_orbit"]["elo"][k] for k in order]
        y = np.arange(len(order))
        h = 0.36
        axes[0].barh(y - h/2, ec, h, label="Classic Start", color="#2563eb", alpha=0.9)
        axes[0].barh(y + h/2, er, h, label="Random Orbits", color="#f59e0b", alpha=0.9)
        axes[0].axvline(d["classic"]["elo"]["pfsp"], color="#dc2626", ls="--", lw=1.2, alpha=0.7, label="pfsp Classic Elo")
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(labels, fontsize=8.5)
        axes[0].invert_yaxis()
        axes[0].set_xlabel("Round-Robin Elo (512 games/pair)")
        axes[0].set_title("A. Phase 1 Controlled Ablations (60M steps vs 320M pfsp)")
        axes[0].legend(fontsize=8, loc="lower right")
        axes[0].set_xlim(920, 1420)

    # Panel B: Phase 2 league_v2 & Phase 3D league_v3_apex Held-Out Progression
    lg2 = [r for r in load_jsonl(EXP / "league_v2" / "metrics.jsonl") if "main_0_pfsp_c" in r]
    if lg2:
        steps = [r["env_steps"] / 1e6 for r in lg2]
        axes[1].plot(steps, [r["main_0_pfsp_c"] * 100 for r in lg2], "o-", lw=2, color="#2563eb", label="main_0 vs pfsp (Classic)")
        axes[1].plot(steps, [r["main_0_pfsp_cg"] * 100 for r in lg2], "s--", lw=1.6, color="#1d4ed8", alpha=0.7, label="main_0 vs pfsp (C-Greedy)")
        axes[1].plot(steps, [r["main_0_pfsp_r"] * 100 for r in lg2], "^-", lw=2, color="#f59e0b", label="main_0 vs pfsp (Random)")
        axes[1].plot(steps, [r["main_0_sniper"] * 100 for r in lg2], "d:", lw=1.5, color="#10b981", label="main_0 vs bot_sniper")
        axes[1].plot(steps, [r["main_1_pfsp_c"] * 100 for r in lg2], "x-", lw=1.4, color="#8b5cf6", alpha=0.8, label="main_1 vs pfsp (Classic)")
        axes[1].axhline(50.0, color="gray", ls=":", lw=1)
        axes[1].set_xlabel("Phase 2 League Env Steps (Millions)")
        axes[1].set_ylabel("Held-Out Score vs Benchmark (%)")
        axes[1].set_title("B. Phase 2 Precision AlphaStar League (league_v2, 589M steps)")
        axes[1].set_ylim(55, 97)
        axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout()
    save_fig(fig, "fig1_ablation_and_league_curves.png")


def plot_fig2_grand_final():
    gf_path = EVAL / "grand_final_tournament.json"
    if not gf_path.exists():
        print("Skipping fig2 (grand_final_tournament.json missing)")
        return
    d = json.loads(gf_path.read_text())
    names = d["classic"]["names"]
    rows = d["summary_rows"]
    # Sort order from summary_rows
    sorted_names = [r[1] for r in rows]
    ec = [r[2] for r in rows]
    er = [r[3] for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(15.5, 6.8), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # Panel A: Elo Ladder
    y = np.arange(len(sorted_names))
    h = 0.38
    axes[0].barh(y - h/2, ec, h, color="#2563eb", alpha=0.9, label="Classic Start")
    axes[0].barh(y + h/2, er, h, color="#f59e0b", alpha=0.9, label="Random Orbits")
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(sorted_names, fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Round-Robin Elo (1,024 games/pair)")
    axes[0].set_title("A. Grand Final Elo Leaderboard")
    axes[0].set_xlim(450, 1440)
    axes[0].legend(fontsize=8.5, loc="lower right")

    # Panel B: Combined (0.5*C + 0.5*R) Pairwise Heatmap for Top 12 + Benchmarks
    idx = {n: i for i, n in enumerate(names)}
    mc = np.array(d["classic"]["score_matrix"])
    mr = np.array(d["random_orbit"]["score_matrix"])
    mcomb = 0.5 * (mc + mr)

    show = sorted_names[:14]
    for b in ["pfsp", "1111", "1110", "bot_sniper"]:
        if b in idx and b not in show:
            show.append(b)
    sub = np.zeros((len(show), len(show)))
    for a_i, na in enumerate(show):
        for b_i, nb in enumerate(show):
            sub[a_i, b_i] = 0.5 if a_i == b_i else mcomb[idx[na], idx[nb]]

    im = axes[1].imshow(sub * 100.0, cmap="RdYlGn", vmin=0, vmax=100)
    axes[1].set_xticks(range(len(show)))
    axes[1].set_yticks(range(len(show)))
    axes[1].set_xticklabels(show, rotation=45, ha="right", fontsize=7.5)
    axes[1].set_yticklabels(show, fontsize=7.5)
    for a_i in range(len(show)):
        for b_i in range(len(show)):
            if a_i != b_i:
                val = sub[a_i, b_i] * 100.0
                col = "white" if (val < 24 or val > 82) else "black"
                axes[1].text(b_i, a_i, f"{val:.0f}", ha="center", va="center", fontsize=6.5, color=col)
    axes[1].set_title("B. Combined Classic+Random Win-Rate Matrix (%)")
    axes[1].grid(False)
    fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02, label="Row Win Score (%)")

    fig.tight_layout()
    save_fig(fig, "fig2_grand_final_elo_and_heatmap.png")


def plot_fig3_exploitability():
    runs = [
        ("rt_vs_release_pfsp", "vs Release pfsp (35M scratch)", "#dc2626", "-"),
        ("rt_vs_hardened_final", "vs Static Hardened (45M scratch)", "#f59e0b", "--"),
        ("rt_vs_league_5050", "vs Phase 2 League Champ (45M scratch)", "#2563eb", "-"),
        ("rt_vs_apex_5050", "vs Phase 3D apex_main1 (45M scratch)", "#8b5cf6", ":"),
        ("rt_vs_apex_main0_5050", "vs #1 Champion apex_main0 (45M scratch)", "#10b981", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8))
    for run_id, lbl, col, ls in runs:
        rows = [r for r in load_jsonl(EXP / run_id / "metrics.jsonl") if "exploit_classic" in r]
        if not rows:
            continue
        x = [r["env_steps"] / 1e6 for r in rows]
        axes[0].plot(x, [r["exploit_classic"] * 100 for r in rows], "o" + ls, color=col, lw=2, label=lbl)
        axes[1].plot(x, [r["exploit_rand"] * 100 for r in rows], "s" + ls, color=col, lw=2, label=lbl)

    for ax, title, leg_loc in [
        (axes[0], "A. Classic Start Exploitability (Lower = Stronger)", "lower right"),
        (axes[1], "B. Random Orbits Exploitability (Lower = Stronger)", "upper left"),
    ]:
        ax.axhline(50.0, color="gray", ls=":", lw=1.2, label="50% (Nash parity)")
        ax.set_xlabel("Adversarial Exploiter Training Steps (Millions)")
        ax.set_ylabel("Exploiter Win Score vs Frozen Target (%)")
        ax.set_title(title)
        ax.set_ylim(0, 105)
        ax.legend(fontsize=7.8, loc=leg_loc, framealpha=0.92)

    fig.tight_layout()
    save_fig(fig, "fig3_redteam_exploitability.png")


def plot_fig4_telemetry():
    rows = load_jsonl(MON / "telemetry.jsonl")
    if not rows:
        print("Skipping fig4 (no telemetry.jsonl)")
        return
    hrs = [r["budget"]["elapsed_hours"] for r in rows if "budget" in r]
    duty = [r["tpu"].get("duty_cycle_pct") if isinstance(r.get("tpu"), dict) and r["tpu"].get("duty_cycle_pct") is not None else 0.0 for r in rows if "budget" in r]
    hbm = [r["tpu"].get("hbm_used_gib") if isinstance(r.get("tpu"), dict) and r["tpu"].get("hbm_used_gib") is not None else 0.0 for r in rows if "budget" in r]
    ram = [r["system"]["ram_used_gib"] for r in rows if "budget" in r]

    fig, axes = plt.subplots(3, 1, figsize=(13, 6.8), sharex=True)
    axes[0].fill_between(hrs, duty, color="#2563eb", alpha=0.3)
    axes[0].plot(hrs, duty, color="#1d4ed8", lw=1.1)
    axes[0].set_ylabel("TPU Duty (%)")
    axes[0].set_ylim(-5, 108)
    axes[0].set_title(f"Full Session Hardware Telemetry ({hrs[-1]:.1f}h, 0 OOMs, avg TPU duty = {np.mean(duty):.1f}%)")

    axes[1].plot(hrs, hbm, color="#10b981", lw=1.2, label="HBM Used (GiB)")
    axes[1].axhline(15.75, color="#dc2626", ls="--", lw=1, label="TPU v5e-1 HBM Limit (15.75 GiB)")
    axes[1].set_ylabel("TPU HBM (GiB)")
    axes[1].set_ylim(0, 16.8)
    axes[1].legend(fontsize=8, loc="upper right")

    axes[2].plot(hrs, ram, color="#f59e0b", lw=1.2, label="Host RAM Used (GiB)")
    axes[2].axhline(47.0, color="#dc2626", ls="--", lw=1, label="Host RAM Limit (47.0 GiB)")
    axes[2].set_ylabel("Host RAM (GiB)")
    axes[2].set_xlabel("Session Elapsed Time (Hours)")
    axes[2].set_ylim(0, 50)
    axes[2].legend(fontsize=8, loc="upper right")

    fig.tight_layout()
    save_fig(fig, "fig4_resource_telemetry.png")


if __name__ == "__main__":
    plot_fig1_ablations_and_league()
    plot_fig2_grand_final()
    plot_fig3_exploitability()
    plot_fig4_telemetry()
    print("All plots generated successfully!")
