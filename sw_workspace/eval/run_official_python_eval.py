#!/usr/bin/env python3
"""
Phase 4B: Official 100%-JAX-Free Verification Suite on the EXACT UNMODIFIED
/content/rllib_sw/environments/SW_1v1_env.py (10,000 total games across 10 matchups).
Also verifies rllib_bridge.SpaceWarChampionPlayer (.pt) direct compatibility & exact parity with actor.onnx.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/content/sw_workspace")
from eval.verify_python_env import (
    OnnxPolicy,
    _install_ray_stubs,
    evaluate_in_python_env,
)
from models.rllib_bridge import SpaceWarChampionPlayer

FINAL_DIR = Path("/content/sw_workspace/final_agent")
RELEASE_DIR = Path("/content/rllib_sw/checkpoints_release")
OUT_PATH = Path("/content/sw_workspace/eval/python_env_verification.json")


def verify_rllib_bridge_parity(n_steps: int = 200):
    """Verify SpaceWarChampionPlayer (.pt) and OnnxPolicy (.onnx) on real unmodified SW_1v1_env obs."""
    _install_ray_stubs()
    sys.path.insert(0, "/content/rllib_sw")
    from environments.SW_1v1_env import SW_1v1_env

    env = SW_1v1_env({"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True})
    pt_player = SpaceWarChampionPlayer(str(FINAL_DIR / "actor.pt"), greedy=True)
    onnx_player = OnnxPolicy(str(FINAL_DIR / "actor.onnx"), greedy=True)

    obs, _ = env.reset(seed=12345)
    pt_player.reset()
    onnx_player.reset_state()
    matches = 0
    for step in range(n_steps):
        a_pt = pt_player.act(obs[0])
        a_ox = onnx_player.act(obs[0], np.random.default_rng(0))
        if a_pt == a_ox:
            matches += 1
        a1 = pt_player.act(obs[1])
        obs, _, term, trunc, _ = env.step({0: a_pt, 1: a1})
        if term["__all__"] or trunc["__all__"]:
            obs, _ = env.reset(seed=12345 + step)
    print(f"[BRIDGE PARITY] SpaceWarChampionPlayer (.pt) vs OnnxPolicy (.onnx) on unmodified SW_1v1_env: {matches}/{n_steps} identical greedy actions", flush=True)
    return {"steps_tested": n_steps, "exact_greedy_action_matches": matches}


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--games", type=int, default=1000)
    args = parser.parse_args()

    t_all = time.time()
    bridge_check = verify_rllib_bridge_parity(200)

    onnx_path = str(FINAL_DIR / "actor.onnx")
    matchups = [
        ("champ_vs_pfsp_classic",        onnx_path, str(RELEASE_DIR / "pfsp"), 0.0, False, False, 10000),
        ("champ_vs_pfsp_classic_greedy", onnx_path, str(RELEASE_DIR / "pfsp"), 0.0, False, True,  11000),
        ("champ_vs_pfsp_random",         onnx_path, str(RELEASE_DIR / "pfsp"), 1.0, False, False, 12000),
        ("champ_vs_pfsp_random_greedy",  onnx_path, str(RELEASE_DIR / "pfsp"), 1.0, False, True,  13000),
        ("champ_greedy_vs_pfsp_classic", onnx_path, str(RELEASE_DIR / "pfsp"), 0.0, True,  False, 14000),
        ("champ_greedy_vs_pfsp_random",  onnx_path, str(RELEASE_DIR / "pfsp"), 1.0, True,  False, 15000),
        ("champ_vs_1111_classic",        onnx_path, str(RELEASE_DIR / "1111"), 0.0, False, False, 16000),
        ("champ_vs_1111_random",         onnx_path, str(RELEASE_DIR / "1111"), 1.0, False, False, 17000),
        ("champ_vs_1110_classic",        onnx_path, str(RELEASE_DIR / "1110"), 0.0, False, False, 18000),
        ("champ_vs_1110_random",         onnx_path, str(RELEASE_DIR / "1110"), 1.0, False, False, 19000),
    ]

    results = {}
    print(f"\n=== OFFICIAL 100%-JAX-FREE UNMODIFIED SW_1v1_env.py VERIFICATION ({args.games} games/matchup, {args.workers} workers) ===", flush=True)
    for label, a, b, ro, ga, gb, seed in matchups:
        res = evaluate_in_python_env(
            a, b,
            n_games=args.games,
            random_orbit_prob=ro,
            greedy_a=ga,
            greedy_b=gb,
            num_workers=args.workers,
            seed=seed,
        )
        results[label] = res
        print(
            f"  {label:30s} | Score: {res['score']*100:5.2f}% [95% CI: {res['ci95'][0]*100:5.2f}%-{res['ci95'][1]*100:5.2f}%] "
            f"| W/D/L: {res['wins']:4d}/{res['draws']:3d}/{res['losses']:4d} | Len: {res['mean_len']:5.1f} | {res['elapsed_sec']:.1f}s",
            flush=True,
        )

    payload = {
        "champion_source": "/content/sw_workspace/experiments/league_v3_apex/main_0_latest.pkl",
        "onnx_path": onnx_path,
        "env_file": "/content/rllib_sw/environments/SW_1v1_env.py",
        "games_per_matchup": args.games,
        "total_games": args.games * len(matchups),
        "total_elapsed_sec": round(time.time() - t_all, 1),
        "bridge_parity": bridge_check,
        "matchups": results,
    }
    OUT_PATH.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved Official Python Verification ({payload['total_games']} games, {payload['total_elapsed_sec']}s) to {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
