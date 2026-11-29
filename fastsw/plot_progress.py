"""Figure for REPORT.md: the main lineage's score vs the held-out pfsp agent over training iterations
(in-training GPU evals, 1024 games, fixed start; S1 -> S2 -> A1 -> A2 stitched at the fork points), plus the
pfsp-free selection-pool mean (original env, CPU) of the final phase.
    python -m fastsw.plot_progress [out.png]
"""
import json
import re
import sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1] if len(sys.argv) > 1 else "figures/progress.png"
SEGMENTS = [("S1", 0, 1890), ("S2", 1890, 2575), ("A1", 2575, 2800), ("A2", 2800, 10 ** 9)]
EVENTS = [(1890, "draw reward −0.5"), (2575, "step cost"), (3930, "exploiters X4/X5"),
          (4950, "15% exploiter games"), (6440, "5% basic games")]
INK, INK2, GRID, AXIS, SURF = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#ffffff"
BLUE, ORANGE = "#257de0", "#f47230"


def lineage():
    xs, ys = [], []
    for run, lo, hi in SEGMENTS:
        for line in open(f"runs/{run}/log.jsonl"):
            r = json.loads(line)
            if "vs_pfsp" in r and lo < r["it"] <= hi:
                xs.append(r["it"]); ys.append(r["vs_pfsp"])
    return xs, ys


def pool():
    pts = {}
    for line in open("logs/pool_track.log"):
        m = re.search(r"runs/A2/it(\d+)\.pt: pool mean ([0-9.]+)", line)
        if m:
            pts[int(m.group(1))] = float(m.group(2))
    k = sorted(pts)
    return k, [pts[i] for i in k]


def main():
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)
    fig.patch.set_facecolor(SURF)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.text(30, 0.508, "parity with pfsp", color=INK2, fontsize=8.5)
    x, y = lineage()
    x, y = [0] + x, [0.34] + y  # it 0 = release stage-2 agent 1111 (pfsp beats it .66, GPU env, 2048 games)
    ax.plot(x, y, color=BLUE, lw=2, solid_joinstyle="round", solid_capstyle="round",
            label="vs held-out pfsp (GPU env, 1024 games, fixed start)")
    px, py = pool()
    if px:
        ax.plot(px, py, color=ORANGE, lw=2, marker="o", ms=5, mec=SURF, mew=1,
                label="selection-pool mean (13 own agents, original env)")
        ax.annotate(f"pool {py[-1]:.2f}", (px[-1], py[-1]), xytext=(8, 6), textcoords="offset points",
                    color=INK, fontsize=9)
    ax.annotate(f"pfsp {y[-1]:.2f}", (x[-1], y[-1]), xytext=(8, -14), textcoords="offset points", color=INK,
                fontsize=9)
    ax.annotate("start: release 1111", (0, 0.34), xytext=(8, 8), textcoords="offset points", color=INK2,
                fontsize=8.5)
    try:  # the selected final agent
        fin = int(re.search(r"it(\d+)\.pt", open("logs/final_choice.txt").read()).group(1))
        if fin in px:
            ax.plot([fin], [py[px.index(fin)]], "o", ms=10, mfc="none", mec=INK, mew=1.5, zorder=5)
            ax.annotate(f"selected: it{fin}", (fin, py[px.index(fin)]), xytext=(-20, 22),
                        textcoords="offset points", color=INK, fontsize=9, ha="right",
                        arrowprops=dict(arrowstyle="-", color=INK2, lw=1))
    except FileNotFoundError:
        pass
    for it, lab in EVENTS:
        ax.axvline(it, color=GRID, lw=1, zorder=0)
        ax.text(it + 25, 0.02, lab, rotation=90, color=INK2, fontsize=8, va="bottom")
    ax.set_xlim(0, max(x) * 1.06)
    ax.set_ylim(0, 1)
    ax.set_xlabel("PPO iteration (131k env steps each; S1 → S2 → A1 → A2)")
    ax.set_ylabel("score (win = 1, draw = ½)")
    ax.set_title("Main lineage: score vs the release pfsp agent (never trained against)", color=INK,
                 loc="left", fontsize=11)
    leg = ax.legend(loc="upper left", frameon=False, fontsize=9)
    for t in leg.get_texts():
        t.set_color(INK)
    fig.tight_layout()
    fig.savefig(OUT, facecolor=SURF)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
