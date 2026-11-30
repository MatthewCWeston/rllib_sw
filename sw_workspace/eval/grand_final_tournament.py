#!/usr/bin/env python3
"""
Phase 4: Grand Final 1,024-Game/Pair Round-Robin TPU Tournament.
Evaluates ALL Apex, Hardened, League, Red-Team Exploiter, Phase 1, and Held-Out Benchmark agents
across BOTH Classic Start (ro=0.0) and Random Orbits (ro=1.0) — ~430,000 total games!
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/content/sw_workspace")
import jax
import jax.numpy as jnp
from env.spacewar_jax import scripted_random_bot, scripted_rusher_bot, scripted_sniper_bot
from eval.tournament_jax import make_release_agent, make_scripted_agent, run_tournament
from models.improved_arch_jax import ArchConfig
from train.ppo_jax import load_checkpoint, make_policy_agent_from_params

EXP_DIR = Path("/content/sw_workspace/experiments")
RELEASE_DIR = Path("/content/rllib_sw/checkpoints_release")


def main():
    jax.config.update("jax_default_matmul_precision", "highest")
    candidates = [
        ("apex_main0", EXP_DIR / "league_v3_apex" / "main_0_latest.pkl"),
        ("apex_main1", EXP_DIR / "league_v3_apex" / "main_1_latest.pkl"),
        ("apex_best", EXP_DIR / "league_v3_apex" / "best.pkl"),
        ("final_hardened", EXP_DIR / "final_hardened" / "best.pkl"),
        ("lg_main0_r155", EXP_DIR / "league_v2" / "main_0_latest.pkl"),
        ("lg_best_r110", EXP_DIR / "league_v2" / "best.pkl"),
        ("lg_main1_r155", EXP_DIR / "league_v2" / "main_1_latest.pkl"),
        ("lg_r080", EXP_DIR / "league_v2" / "milestone_r080.pkl"),
        ("lg_r040", EXP_DIR / "league_v2" / "milestone_r040.pkl"),
        ("rt_classic_exp", EXP_DIR / "rt_vs_league_classic" / "best_exploiter.pkl"),
        ("rt_rand_exp", EXP_DIR / "rt_vs_league_rand" / "best_exploiter.pkl"),
        ("rt_hard_exp", EXP_DIR / "rt_vs_hardened_final" / "best_exploiter.pkl"),
        ("rt_apex_5050", EXP_DIR / "rt_vs_apex_5050" / "best_exploiter.pkl"),
        ("rt_apex_classic", EXP_DIR / "rt_vs_apex_classic" / "best_exploiter.pkl"),
        ("ab3_p1_champ", EXP_DIR / "ab3_entity_v2_joint24" / "best.pkl"),
        ("ab1_orig_fixed", EXP_DIR / "ab1_orig_fixed_ppo" / "best.pkl"),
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
        make_release_agent("1110", str(RELEASE_DIR / "1110")),
        make_scripted_agent("bot_sniper", scripted_sniper_bot),
        make_scripted_agent("bot_rusher", scripted_rusher_bot),
        make_scripted_agent("bot_random", scripted_random_bot),
    ])

    res_c = run_tournament(agents, n_games=1024, random_orbit_prob=0.0, seed=4200, title="GRAND FINAL — Classic Start (1,024 games/pair)")
    res_r = run_tournament(agents, n_games=1024, random_orbit_prob=1.0, seed=4300, title="GRAND FINAL — Random Orbits (1,024 games/pair)")

    names = [a.name for a in agents]
    idx = {n: i for i, n in enumerate(names)}
    mat_c = res_c["score_matrix"]
    mat_r = res_r["score_matrix"]

    print("\n=== GRAND FINAL COMBINED LEADERBOARD (CLASSIC + RANDOM ORBITS, 1,024 GAMES/PAIR) ===")
    rows = []
    for n in names:
        i = idx[n]
        ec, er = res_c["elo"][n], res_r["elo"][n]
        nc, nr = res_c["nash"][n], res_r["nash"][n]
        vs_pfsp_c = mat_c[i][idx["pfsp"]] if n != "pfsp" else 0.5
        vs_pfsp_r = mat_r[i][idx["pfsp"]] if n != "pfsp" else 0.5
        vs_1111_c = mat_c[i][idx["1111"]] if n != "1111" else 0.5
        vs_snip_c = mat_c[i][idx["bot_sniper"]] if n != "bot_sniper" else 0.5
        # Worst-case head-to-head score across ALL other agents (combined C+R avg)
        worst = min(0.5 * (mat_c[i][j] + mat_r[i][j]) for j in range(len(names)) if j != i)
        rows.append((0.5 * (ec + er), n, ec, er, 0.5 * (nc + nr), worst, vs_pfsp_c, vs_pfsp_r, vs_1111_c, vs_snip_c))
    rows.sort(reverse=True)
    for rank, (avg_e, n, ec, er, avg_n, worst, pc, pr, v11, vsn) in enumerate(rows, 1):
        print(
            f"  #{rank:2d} {n:16s} | AvgElo:{avg_e:6.1f} (C:{ec:6.1f} R:{er:6.1f}) "
            f"| Nash:{avg_n*100:5.1f}% | Worst:{worst*100:5.1f}% "
            f"| pfsp(C:{pc*100:5.1f}% R:{pr*100:5.1f}%) 1111:{v11*100:5.1f}% snip:{vsn*100:5.1f}%"
        )

    out_path = Path("/content/sw_workspace/eval/grand_final_tournament.json")
    out_path.write_text(json.dumps({"classic": res_c, "random_orbit": res_r, "summary_rows": rows}, indent=2))
    print(f"\nSaved Grand Final Tournament to {out_path}")


if __name__ == "__main__":
    main()
