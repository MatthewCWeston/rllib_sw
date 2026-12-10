#!/usr/bin/env python3
"""Standoff diagnostic: how often matchups are drawn, and whether those draws are standoffs.

A standoff is a drawn game in which both ships are still alive at the end. In Classic starts the only way
to reach one is the 4096-tick time limit (about 820 decision steps); in Random starts a standoff can also
end early once both ships are out of ammo. The other kind of draw is a mutual kill.

Each subject plays itself, every `--panel-pkl` agent, and every held-out `--panel` benchmark from Classic
and Random starts, using the same JAX game loop as `eval_tpu.eval_head_to_head` (both seat orders).

usage (from the repo root):
  python -m experiments.carbon_improvements_campaign.tpu_harness.eval_standoffs \\
      --agent NAME=PATH.pkl [--agent ...] [--heldout BENCHMARK ...] \\
      [--panel BENCHMARK ...] [--panel-pkl NAME=PATH.pkl ...] [--games 1024] --out standoffs.json
"""
import argparse
import json
import math
import os
import time
import zlib
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import jax
import jax.numpy as jnp
import numpy as np

from ci_tpu.env import DEFAULT_MAX_TIME
from ci_tpu.eval_tpu import _get_compiled_side, load_all_heldout_benchmarks, make_pkl_agent

DEFAULT_PANEL = ["carbon_final_agent", "carbon_final_agent_apex", "carbon_final_agent_partner",
                 "unified_main1", "neon_apex0", "pfsp"]
MAX_STEPS = 825                                  # eval_head_to_head's loop cap
TIME_LIMIT_STEPS = math.ceil(DEFAULT_MAX_TIME / 5)  # 5 physics ticks per decision step
MODES = {"classic": 0.0, "random": 1.0}


def play(a, b, n_games: int, ro: float, seed: int) -> dict:
    """Outcomes from `a`'s side over n_games, half with `a` in each seat."""
    half = n_games // 2
    fn_ab = _get_compiled_side(a, b, half, MAX_STEPS)
    fn_ba = _get_compiled_side(b, a, half, MAX_STEPS)
    ka, kb = jax.random.split(jax.random.PRNGKey(seed))
    ro_arr = jnp.asarray(ro, dtype=jnp.float32)
    o1 = [np.asarray(x) for x in fn_ab(a.params, b.params, ka, ro_arr)]
    o2 = [np.asarray(x) for x in fn_ba(b.params, a.params, kb, ro_arr)]
    # run_side returns: r0, steps, p0 deaths (hf, st, ms), p1 deaths (hf, st, ms), shots0, shots1, jumps0, jumps1
    res = np.concatenate([o1[0], -o2[0]])
    steps = np.concatenate([o1[1], o2[1]])
    a_dead = np.concatenate([o1[2] | o1[3] | o1[4], o2[5] | o2[6] | o2[7]])
    b_dead = np.concatenate([o1[5] | o1[6] | o1[7], o2[2] | o2[3] | o2[4]])
    a_shots = np.concatenate([o1[8], o2[9]])
    b_shots = np.concatenate([o1[9], o2[8]])
    win, loss = res > 0.5, res < -0.5
    draw = ~(win | loss)
    standoff = draw & ~a_dead & ~b_dead
    n = float(len(res))
    return {
        "games": int(n),
        "score": round(float((win.sum() + 0.5 * draw.sum()) / n), 4),
        "win_rate": round(float(win.mean()), 4),
        "draw_rate": round(float(draw.mean()), 4),
        "standoff_rate": round(float(standoff.mean()), 4),
        "time_limit_rate": round(float((standoff & (steps >= TIME_LIMIT_STEPS)).mean()), 4),
        "mutual_kill_rate": round(float((draw & a_dead & b_dead).mean()), 4),
        "mean_len": round(float(steps.mean()), 1),
        "a_shots": round(float(a_shots.mean()), 2),
        "b_shots": round(float(b_shots.mean()), 2),
    }


def parse_named(items):
    out = []
    for it in items or []:
        name, _, path = it.partition("=")
        if not path:
            raise SystemExit(f"expected NAME=PATH, got {it!r}")
        out.append((name, path))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--agent", action="append", default=[], help="NAME=PATH.pkl subject (repeatable)")
    ap.add_argument("--heldout", nargs="*", default=[], help="held-out benchmarks to evaluate as subjects too")
    ap.add_argument("--panel", nargs="*", default=DEFAULT_PANEL, help="held-out benchmarks every subject plays")
    ap.add_argument("--panel-pkl", action="append", default=[], help="NAME=PATH.pkl opponent every subject plays")
    ap.add_argument("--games", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=7100)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    bench = load_all_heldout_benchmarks()
    missing = [b for b in list(args.panel) + list(args.heldout) if b not in bench]
    if missing:
        raise SystemExit(f"held-out benchmarks not found: {missing}")
    subjects = [make_pkl_agent(n, p) for n, p in parse_named(args.agent)] + [bench[b] for b in args.heldout]
    panel = [make_pkl_agent(n, p) for n, p in parse_named(args.panel_pkl)] + [bench[b] for b in args.panel]

    rows, t0 = [], time.time()
    for s in subjects:
        opponents = [("self", s)] + [(o.name, o) for o in panel if o.name != s.name]
        for oname, opp in opponents:
            for mode, ro in MODES.items():
                seed = args.seed + zlib.crc32(f"{s.name}|{oname}|{mode}".encode()) % 1_000_000
                r = play(s, opp, args.games, ro, seed)
                rows.append({"agent": s.name, "opponent": oname, "mode": mode, **r})
                print(f"{s.name:>14} vs {oname:<26} {mode:<7} score {r['score']*100:5.1f}%  draws {r['draw_rate']*100:5.1f}%"
                      f"  standoffs {r['standoff_rate']*100:5.1f}%  len {r['mean_len']:5.0f}"
                      f"  shots {r['a_shots']:4.1f}/{r['b_shots']:4.1f}", flush=True)
    out = {"games_per_matchup": args.games, "time_limit_steps": TIME_LIMIT_STEPS,
           "elapsed_sec": round(time.time() - t0, 1), "results": rows}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"Saved {len(rows)} matchups to {args.out} ({out['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
