"""
Selection of agents after a league wave: a round robin between every checkpoint in --cand-dirs (repeats removed),
from classic and from random-orbit starts, then a longer one between the 10 best mains and the 12 best of the rest.
champ0 is the main with the best Elo + 300 x worst score (its lowest score against any candidate in either mode);
champ1 is the best main of the other lineage by the same measure, and top_expp the exp_persist with the best Elo.
They are copied to <out-dir>/selected/, and the rankings written to <out-dir>/selection.json.

  python -m jax_harness.gauntlet --out-dir runs/gauntlet_W1 --cand-dirs runs/W1 runs/phase1
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import jax
import numpy as np

from jax_harness.evaluate import rate
from jax_harness.ppo import load_checkpoint

ROLES = {"main0": "main_0", "main1": "main_1", "expp": "exp_persist", "expc": "exp_classic"} # By checkpoint name


def candidates(dirs):
    """Every checkpoint in dirs, mains first, without repeats of an actor: an exploiter reset to a main in an evaluation
    round is saved as a copy of the main's snapshot, and counts as the main."""
    paths = [path for d in dirs for path in sorted(Path(d).rglob("*.pkl"))]
    role = lambda path: ROLES.get(path.stem.split("_r")[0], "other")
    seen, out = set(), []
    for path in sorted(paths, key=lambda path: role(path) not in ("main_0", "main_1")):
        actor = load_checkpoint(path)[0]
        sha = hashlib.sha1()
        for x in jax.tree.leaves(actor):
            sha.update(np.asarray(x, np.float32).tobytes())
        if sha.digest() not in seen:
            seen.add(sha.digest())
            out.append({"name": f"{path.parent.name}/{path.stem}", "role": role(path), "path": str(path), "actor": actor})
    return out


def ranked(cands, n_games, seeds, title):
    """Rates candidates by round robins; returns them by Elo (mean of both modes), best first."""
    r = rate([c["actor"] for c in cands], n_games, seeds)
    cands = [{**c, **{k: float(r[k][i]) for k in ["elo", "classic_elo", "random_elo", "worst", "nash"]}} for i, c in enumerate(cands)]
    cands = sorted(cands, key=lambda c: c["elo"], reverse=True)
    print(f"\n{title}: {len(cands)} candidates, {n_games} games per pair and mode", flush=True)
    for c in cands[:20]:
        print(f"  {c['name']:40s} {c['role']:12s} Elo {c['elo']:7.1f} (classic {c['classic_elo']:7.1f}, random "
              f"{c['random_elo']:7.1f})  worst {c['worst']:.3f}  Nash {c['nash']:.3f}", flush=True)
    return cands


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--cand-dirs", nargs="+", required=True)
    ap.add_argument("--stage1-games", type=int, default=256)
    ap.add_argument("--stage2-games", type=int, default=1024)
    args = ap.parse_args()
    out = Path(args.out_dir)
    (out / "selected").mkdir(parents=True, exist_ok=True)

    stage1 = ranked(candidates(args.cand_dirs), args.stage1_games, (5001, 5101), "Stage 1")
    finalists = [c for c in stage1 if c["role"] in ("main_0", "main_1")][:10]
    chosen = {c["name"] for c in finalists}
    finalists += [c for c in stage1 if c["name"] not in chosen][:22 - len(finalists)]
    stage2 = ranked(finalists, args.stage2_games, (6001, 6101), "Stage 2")

    mains = [c for c in stage2 if c["role"] in ("main_0", "main_1")]
    fortress = lambda c: c["elo"] + 300.0 * c["worst"]
    champ0 = max(mains, key=fortress)
    partners = [c for c in mains if c["role"] != champ0["role"]]
    champ1 = max(partners, key=fortress) if partners else sorted(mains, key=fortress, reverse=True)[min(1, len(mains) - 1)]
    top_expp = next((c for c in stage2 if c["role"] == "exp_persist"), champ1)

    selection = {"champ0": champ0, "champ1": champ1, "top_expp": top_expp, "stage1": stage1, "stage2": stage2}
    for name in ["champ0", "champ1", "top_expp"]:
        shutil.copy2(selection[name]["path"], out / "selected" / f"{name}.pkl")
        print(f"{name}: {selection[name]['name']}", flush=True)
    strip = lambda c: {k: v for k, v in c.items() if k != "actor"}
    (out / "selection.json").write_text(json.dumps({k: [strip(c) for c in v] if isinstance(v, list) else strip(v)
                                                    for k, v in selection.items()}, indent=2))


if __name__ == "__main__":
    main()
