"""
The full training campaign, from scratch. Each stage runs in its own process, and is
skipped if its output exists, so the campaign can resume after an interruption.
  1. Phase 1: three agents trained from scratch with different settings (train_ppo.py), then rated (evaluate.py).
  2. Wave 1: a league (train_league.py) seeded with them, best first; exp_classic starts from the one with the best Elo
     from classic starts.
  3. Selection (gauntlet.py) over Wave 1 and Phase 1, then eight red-team exploiters (redteam.py) of the selected agents.
  4. Wave 2: a league seeded with the selected agents and the next-best exp_persist and main of champ1's lineage, with
     the exploiters added to its pool; exp_classic starts from the best exploiter from classic starts.
  5. Selection over Wave 2, with Wave 2's seeds as yardsticks: its champ0 is the final agent, copied to final_agent.pkl.

  python -m jax_harness.run_campaign --out-dir runs
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHASE1 = [ # Run, seed, random-orbit probability, other arguments of train_ppo.py
    ("S1_BOT_BALANCED", 101, 0.55, ["--bot-curriculum-steps", 12_000_000]),
    ("S2_CLASSIC_HUNTER", 202, 0.45, ["--bot-curriculum-steps", 10_000_000, "--draw-reward", -0.05, "--step-cost", 5e-5]),
    ("S3_ORBITAL_PURE", 303, 0.65, ["--sp-envs", 512, "--anchor-envs", 0]),
]
WAVES = { # Arguments of train_league.py
    "W1": "--seed 2026 --lr 8e-5 --lr-min-ratio 0.3 --exp-lr 1.4e-4 --critic-lr 1.1e-4 --ent-coef 1e-3 3e-4 --exp-ent-coef 7e-4",
    "W2": "--seed 3026 --lr 6e-5 --lr-min-ratio 0.25 --exp-lr 1.3e-4 --critic-lr 9e-5 --ent-coef 6e-4 2e-4 --exp-ent-coef 6e-4",
}
RED_TEAM = [ # Run, target, warm start, random-orbit probability, draw reward, step cost, specialist in classic starts
    ("rt_01_c0_5050_scratch", "champ0", None, 0.5, 0.0, 0.0, False),
    ("rt_02_c0_classic_dr", "champ0", None, 0.0, -0.1, 1e-4, True),
    ("rt_03_c0_classic_warm", "champ0", "champ1", 0.0, -0.15, 1.5e-4, True),
    ("rt_04_c1_5050_scratch", "champ1", None, 0.5, 0.0, 0.0, False),
    ("rt_05_c1_classic_warm", "champ1", "champ0", 0.0, -0.15, 1.5e-4, True),
    ("rt_06_c1_brawler_warm", "champ1", "top_expp", 0.5, -0.2, 2e-4, False),
    ("rt_07_ep_5050_scratch", "top_expp", None, 0.5, 0.0, 0.0, False),
    ("rt_08_ep_classic_warm", "top_expp", "champ0", 0.0, -0.15, 1.5e-4, True),
]


def run(module, *args):
    subprocess.run([sys.executable, "-m", f"jax_harness.{module}", *map(str, args)], cwd=REPO, check=True)


def league(out, wave, init_ckpts, exp_classic, inject=(), inject_classic=()):
    if not (out / wave / "DONE").exists():
        run("train_league", "--run-id", wave, "--out-dir", out, "--init-ckpts", *init_ckpts, "--exp-classic-ckpt", exp_classic,
            "--inject-exploiters", *inject, "--inject-classic-exploiters", *inject_classic, *WAVES[wave].split())
        (out / wave / "DONE").touch()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    out = Path(ap.parse_args().out_dir).resolve()

    # 1. Phase 1
    p1 = out / "phase1"
    for run_id, seed, ro, extra in PHASE1:
        if not (p1 / run_id / "final.pkl").exists():
            run("train_ppo", "--run-id", run_id, "--out-dir", p1, "--seed", seed, "--random-orbit-prob", ro, *extra)
    if not (p1 / "ratings.json").exists():
        run("evaluate", "--out", p1 / "ratings.json", "--games", 512, "--seeds", 7201, 7202, *[p1 / r[0] / "final.pkl" for r in PHASE1])
    ratings = json.loads((p1 / "ratings.json").read_text())

    # 2. Wave 1
    league(out, "W1", [r["ckpt"] for r in sorted(ratings, key=lambda r: r["elo"], reverse=True)],
           max(ratings, key=lambda r: r["classic_elo"])["ckpt"])

    # 3. Selection, and exploiters of the selected agents
    g1 = out / "gauntlet_W1"
    if not (g1 / "selection.json").exists():
        run("gauntlet", "--out-dir", g1, "--cand-dirs", out / "W1", p1)
    general, classic = [], []
    for i, (run_id, target, init, ro, draw_reward, step_cost, classic_only) in enumerate(RED_TEAM):
        rt = g1 / "red_team" / run_id
        if not (rt / "summary.json").exists():
            run("redteam", "--run-id", run_id, "--out-dir", rt.parent, "--target", g1 / "selected" / f"{target}.pkl", "--seed", 9101 + i,
                "--random-orbit-prob", ro, "--draw-reward", draw_reward, "--step-cost", step_cost,
                *(["--init-ckpt", g1 / "selected" / f"{init}.pkl"] if init else []))
        if not classic_only and (rt / "best_exploiter.pkl").exists():
            general.append(rt / "best_exploiter.pkl")
        if (rt / "best_classic_exploiter.pkl").exists():
            classic.append(rt / "best_classic_exploiter.pkl")

    # 4. Wave 2
    selection = json.loads((g1 / "selection.json").read_text())
    picked = [selection[k]["path"] for k in ["champ0", "top_expp", "champ1"]]
    seeds = [g1 / "selected" / f"{k}.pkl" for k in ["champ0", "top_expp", "champ1"]]
    for role in ["exp_persist", selection["champ1"]["role"]]: # The next best by stage-2 Elo
        path = next((c["path"] for c in selection["stage2"] if c["role"] == role and c["path"] not in picked), None)
        if path:
            picked.append(path)
            seeds.append(path)
    peak_classic = lambda p: json.loads((p.parent / "summary.json").read_text())["peak_classic"]
    league(out, "W2", seeds, max(classic, key=peak_classic), general, classic)

    # 5. Final selection
    g2 = out / "gauntlet_W2"
    if not (g2 / "selection.json").exists():
        (g2 / "w2_seeds").mkdir(parents=True, exist_ok=True)
        for i, path in enumerate(seeds): # Named so as not to be taken for mains
            shutil.copy2(path, g2 / "w2_seeds" / f"seed{i}_{Path(path).stem}.pkl")
        run("gauntlet", "--out-dir", g2, "--cand-dirs", out / "W2", g2 / "w2_seeds")
    shutil.copy2(g2 / "selected" / "champ0.pkl", out / "final_agent.pkl")
    print(f"Final agent: {out / 'final_agent.pkl'}. Export it for RLlib with\n"
          f"  python -m jax_harness.export_rllib {out / 'final_agent.pkl'} <output dir>", flush=True)


if __name__ == "__main__":
    main()
