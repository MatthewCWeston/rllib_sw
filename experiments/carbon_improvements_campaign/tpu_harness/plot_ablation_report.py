#!/usr/bin/env python3
"""
Generate publication-quality ablation study figures from `ablation_results.json`
directly into the artifact directory (`/root/.gemini/antigravity-cli/brain/<conv-id>/ablation_figures/`).
"""
import json
import os
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ci_tpu import CAMPAIGN_DIR, REPO_ROOT, WORK_DIR

RES_JSON = Path(os.environ.get("CI_TPU_ABLATION_JSON", str(CAMPAIGN_DIR / "run_data" / "ablation_study" / "ablation_results.json")))
if not RES_JSON.exists():
    RES_JSON = WORK_DIR / "ci_runs" / "ablation_study" / "ablation_results.json"
FIG_DIR = REPO_ROOT / "docs" / "ablation_figures"


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(RES_JSON.read_text())
    summary = data["summary"]
    by_id = {r["run_id"]: r for r in summary}

    # --- Figure 1: Leave-One-Out & Forward-Looking Delta Elo vs C0_FULL_CARBON ---
    order = [
        "M0_MASTER_BASE",
        "A1_NO_PHYSICS",
        "A2_MASTER_ARCH",
        "A3_MULTIDISCRETE",
        "A4_SCALAR_MASTER_CRIT",
        "A5_SCALAR_ANTISYM",
        "A6_LEGACY_PFSP",
        "A7_EARLY_TRUNC_SYM",
        "A8_PPO_MASTER_OPT",
        "F1_LAMBDA_95",
        "F2_ROLLOUT_T64",
        "F3_BOT_CURRICULUM",
    ]
    rows = [by_id[k] for k in order if k in by_id]
    # Sort LOO ablations by impact (most negative delta first), keep M0 at top and F1..F3 at bottom
    m0 = [r for r in rows if r["category"] == "baseline"]
    loo = sorted([r for r in rows if r["category"] == "loo"], key=lambda r: r["delta_comb_vs_c0"])
    fwd = sorted([r for r in rows if r["category"] == "forward"], key=lambda r: r["delta_comb_vs_c0"])
    ordered = m0 + loo + fwd

    labels = [f"{r['run_id']}\n({r['label']})" for r in ordered]
    dc = [r["delta_c_vs_c0"] for r in ordered]
    dr = [r["delta_r_vs_c0"] for r in ordered]
    dcomb = [r["delta_comb_vs_c0"] for r in ordered]

    fig, ax = plt.subplots(figsize=(12, 8.2), dpi=160)
    y = np.arange(len(ordered))
    h = 0.26
    ax.barh(y - h, dc, height=h, label="Classic Orbit (ro=0.0)", color="#2b6cb0", alpha=0.88)
    ax.barh(y, dcomb, height=h, label="Combined Elo", color="#1a202c", alpha=0.95)
    ax.barh(y + h, dr, height=h, label="Random Orbit (ro=1.0)", color="#dd6b20", alpha=0.88)
    ax.axvline(0.0, color="#4a5568", linewidth=1.3, linestyle="--")
    if len(m0) and len(loo):
        ax.axhline(len(m0) - 0.5, color="#cbd5e0", linewidth=1.0, linestyle=":")
    if len(fwd):
        ax.axhline(len(m0) + len(loo) - 0.5, color="#cbd5e0", linewidth=1.0, linestyle=":")

    for yi, val in zip(y, dcomb):
        offset = -5 if val < 0 else 5
        ha = "right" if val < 0 else "left"
        ax.text(val + offset, yi, f"{val:+.1f}", va="center", ha=ha, fontsize=8.5, fontweight="bold", color="#1a202c")

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Δ Bradley-Terry Elo relative to Full carbon_improvements (C0_FULL_CARBON)", fontsize=10, fontweight="bold")
    c0_elo = by_id["C0_FULL_CARBON"]["comb_elo"]
    ax.set_title(
        f"Controlled Ablation Study (Matched {data['steps_per_run']//1_000_000}M Scratch Steps): Impact Relative to C0_FULL_CARBON (Elo = {c0_elo:.1f})",
        fontsize=11.5, fontweight="bold", pad=12,
    )
    ax.grid(axis="x", alpha=0.25)
    ax.set_xlim(min(min(dc), min(dr), min(dcomb)) - 35, max(max(dc), max(dr), max(dcomb)) + 30)
    ax.legend(loc="lower left", frameon=True, fontsize=9)
    plt.tight_layout()
    plt.savefig(FIG_DIR / "fig1_ablation_elo_impact.png")
    plt.close(fig)

    # --- Figure 2: Learning Curves (EV, Self-Play Draw Rate, Held-Out vs PFSP, Held-Out vs unified_main1) ---
    highlight = [
        ("C0_FULL_CARBON", "#1a202c", "-", 2.4),
        ("M0_MASTER_BASE", "#e53e3e", "--", 2.0),
        ("A1_NO_PHYSICS", "#3182ce", "-", 1.6),
        ("A2_MASTER_ARCH", "#805ad5", "-", 1.6),
        ("A4_SCALAR_MASTER_CRIT", "#d69e2e", "--", 1.6),
        ("A6_LEGACY_PFSP", "#38a169", ":", 1.8),
        ("A8_PPO_MASTER_OPT", "#dd6b20", "-.", 1.6),
        ("F1_LAMBDA_95", "#00b5d8", "--", 1.5),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=160)
    panels = [
        (axes[0, 0], "ev", "Critic Explained Variance (Higher = Better)", (0.0, 1.0)),
        (axes[0, 1], "sp_dr", "Self-Play Draw Rate (Lower = Less Truce Drift)", (0.0, 0.85)),
        (axes[1, 0], "pfsp_avg", "Held-Out Score vs master_pfsp (Classic+Random Avg)", (0.0, 1.0)),
        (axes[1, 1], "um1_avg", "Held-Out Score vs unified_main1 (Classic+Random Avg)", (0.0, 0.75)),
    ]
    for rid, col, ls, lw in highlight:
        if rid not in by_id:
            continue
        curve = by_id[rid]["train_diag"].get("curve", [])
        if not curve:
            continue
        xs = [p["steps_m"] for p in curve]
        for ax, key, title, ylim in panels:
            if key == "pfsp_avg":
                pts = [(p["steps_m"], 0.5 * (p["pfsp_c"] + p["pfsp_r"])) for p in curve if p.get("pfsp_c") is not None]
            elif key == "um1_avg":
                pts = [(p["steps_m"], 0.5 * (p["um1_c"] + p["um1_r"])) for p in curve if p.get("um1_c") is not None]
            else:
                pts = [(p["steps_m"], p[key]) for p in curve if p.get(key) is not None]
            if pts:
                ax.plot([a for a, _ in pts], [b for _, b in pts], label=rid, color=col, linestyle=ls, linewidth=lw, marker="o" if "avg" in key else None, markersize=4)
    for ax, _, title, ylim in panels:
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.set_xlabel("Environment Steps (Millions)", fontsize=9)
        ax.set_ylim(*ylim)
        ax.grid(alpha=0.25)
    axes[1, 0].axhline(0.5, color="#718096", linestyle=":", linewidth=1.0)
    axes[1, 1].axhline(0.5, color="#718096", linestyle=":", linewidth=1.0)
    handles, lbls = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, lbls, loc="upper center", ncol=4, fontsize=8.5, frameon=True, bbox_to_anchor=(0.5, 0.995))
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    plt.savefig(FIG_DIR / "fig2_ablation_learning_curves.png")
    plt.close(fig)

    # --- Figure 3: 13x13 Head-to-Head Win-Rate Heatmaps (Classic & Random) ---
    sorted_names = [r["run_id"] for r in data["summary_sorted"]]
    orig_idx = {nm: i for i, nm in enumerate(data["tournament_classic"]["names"])}
    perm = [orig_idx[nm] for nm in sorted_names]
    mc = np.asarray(data["tournament_classic"]["score_matrix"])[np.ix_(perm, perm)] * 100.0
    mr = np.asarray(data["tournament_random"]["score_matrix"])[np.ix_(perm, perm)] * 100.0
    np.fill_diagonal(mc, 50.0)
    np.fill_diagonal(mr, 50.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 6.8), dpi=160, gridspec_kw={"wspace": 0.08})
    for idx_ax, (ax, mat, title) in enumerate([(ax1, mc, "Classic Orbit (ro=0.0) Score %"), (ax2, mr, "Random Orbit (ro=1.0) Score %")]):
        im = ax.imshow(mat, cmap="RdYlGn", vmin=0.0, vmax=100.0)
        ax.set_xticks(range(len(sorted_names)))
        ax.set_yticks(range(len(sorted_names)))
        ax.set_xticklabels(sorted_names, rotation=45, ha="right", fontsize=7.5)
        ax.set_yticklabels(sorted_names if idx_ax == 0 else [], fontsize=7.5)
        ax.set_title(title, fontsize=11, fontweight="bold")
        for i in range(len(sorted_names)):
            for j in range(len(sorted_names)):
                txt = "—" if i == j else f"{mat[i, j]:.0f}"
                c = "white" if (mat[i, j] < 22 or mat[i, j] > 82) else "black"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6.5, color=c)
    fig.colorbar(im, ax=[ax1, ax2], shrink=0.82, pad=0.02, label="Row Win+0.5*Draw (%)")
    fig.suptitle("13x13 Controlled Ablation Head-to-Head Matrices (512 Games/Pair/Mode)", fontsize=12.5, fontweight="bold")
    plt.savefig(FIG_DIR / "fig3_ablation_h2h_heatmaps.png", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 3 ablation figures to {FIG_DIR}")


if __name__ == "__main__":
    main()
