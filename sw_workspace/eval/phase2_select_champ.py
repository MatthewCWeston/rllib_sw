#!/usr/bin/env python3
"""
Fast Phase 2 Champion Selection Round-Robin Tournament on TPU.
Compares all league_v2 milestones & final mains against Phase 1 elites and
held-out benchmarks (512 games/pair on both Classic Start and Random Orbits).
Because all 9 improved agents share ONE arch_key, compilation is minimal (~3-4 min total!).
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/content/sw_workspace")
import jax
import jax.numpy as jnp
from env.spacewar_jax import scripted_rusher_bot, scripted_sniper_bot
from eval.tournament_jax import make_release_agent, make_scripted_agent, run_tournament
from models.improved_arch_jax import ArchConfig
from train.ppo_jax import load_checkpoint, make_policy_agent_from_params

EXP_DIR = Path("/content/sw_workspace/experiments")
RELEASE_DIR = Path("/content/rllib_sw/checkpoints_release")


def main():
    jax.config.update("jax_default_matmul_precision", "highest")
    candidates = [
        ("lg_main0_final", EXP_DIR / "league_v2" / "main_0_latest.pkl"),
        ("lg_main1_final", EXP_DIR / "league_v2" / "main_1_latest.pkl"),
        ("lg_best_ho", EXP_DIR / "league_v2" / "best.pkl"),
        ("lg_r120", EXP_DIR / "league_v2" / "milestone_r120.pkl"),
        ("lg_r080", EXP_DIR / "league_v2" / "milestone_r080.pkl"),
        ("lg_r040", EXP_DIR / "league_v2" / "milestone_r040.pkl"),
        ("ab3_p1_champ", EXP_DIR / "ab3_entity_v2_joint24" / "best.pkl"),
        ("ab8_p1_scalar", EXP_DIR / "ab8_v2_j24_fixed_scalar" / "best.pkl"),
        ("ab6_sp_stage2", EXP_DIR / "ab6_sp_stage2" / "best.pkl"),
    ]
    agents = []
    for name, p in candidates:
        if p.exists():
            ck = load_checkpoint(p)
            cfg = ArchConfig(**ck["arch_cfg"])
            ap = jax.tree.map(jnp.asarray, ck["actor_params"])
            agents.append(make_policy_agent_from_params(name, ap, cfg, greedy=False))

    agents.extend([
        make_release_agent("pfsp", str(RELEASE_DIR / "pfsp")),
        make_release_agent("pfsp_greedy", str(RELEASE_DIR / "pfsp"), greedy=True),
        make_release_agent("1111", str(RELEASE_DIR / "1111")),
        make_scripted_agent("bot_sniper", scripted_sniper_bot),
        make_scripted_agent("bot_rusher", scripted_rusher_bot),
    ])

    res_c = run_tournament(agents, n_games=512, random_orbit_prob=0.0, seed=700, title="Phase 2 Selection — Classic Start")
    res_r = run_tournament(agents, n_games=512, random_orbit_prob=1.0, seed=800, title="Phase 2 Selection — Random Orbits")

    print("\n=== PHASE 2 COMBINED CLASSIC + RANDOM ORBITS LEADERBOARD ===")
    names = [a.name for a in agents]
    idx = {n: i for i, n in enumerate(names)}
    mat_c = res_c["score_matrix"]
    mat_r = res_r["score_matrix"]
    comb = []
    for a in agents:
        ec = res_c["elo"][a.name]
        er = res_r["elo"][a.name]
        nc = res_c["nash"][a.name]
        nr = res_r["nash"][a.name]
        # Direct score vs pfsp
        sc_c = mat_c[idx[a.name]][idx["pfsp"]] if a.name != "pfsp" else 0.5
        sc_r = mat_r[idx[a.name]][idx["pfsp"]] if a.name != "pfsp" else 0.5
        comb.append((0.5 * (ec + er), a.name, ec, er, 0.5 * (nc + nr), sc_c, sc_r))
    comb.sort(reverse=True)
    for avg_e, name, ec, er, avg_n, sc_c, sc_r in comb:
        print(f"  {name:18s} | Avg Elo: {avg_e:6.1f} (C:{ec:6.1f} R:{er:6.1f}) | AvgNash:{avg_n*100:5.1f}% | vs pfsp C:{sc_c*100:5.1f}% R:{sc_r*100:5.1f}%")

    out_path = Path("/content/sw_workspace/eval/phase2_selection.json")
    out_path.write_text(json.dumps({"classic": res_c, "random_orbit": res_r}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
