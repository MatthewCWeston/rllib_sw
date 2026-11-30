#!/usr/bin/env python3
"""
Full Phase 1 Round-Robin Tournament across all completed Phase 1/1B ablation checkpoints
+ held-out benchmarks (pfsp, pfsp_greedy, 1111, bot_sniper, bot_rusher) on Classic & Random Orbits!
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
    candidate_names = [
        "ab1_orig_fixed_ppo",
        "ab2_entity_v2_md",
        "ab3_entity_v2_joint24",
        "ab4_entity_v2_nophys",
        "ab5_entity_v2_gru_j24",
        "ab6_sp_stage2",
        "ab6_sp_warmstart_1v1",
        "ab7_v2_j24_fixed_hl",
        "ab8_v2_j24_fixed_scalar",
    ]
    agents = []
    for name in candidate_names:
        p = EXP_DIR / name / "best.pkl"
        if not p.exists():
            p = EXP_DIR / name / "final.pkl"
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

    res_c = run_tournament(agents, n_games=512, random_orbit_prob=0.0, seed=500, title="Phase 1 Tournament — Classic Start")
    res_r = run_tournament(agents, n_games=512, random_orbit_prob=1.0, seed=600, title="Phase 1 Tournament — Random Orbits")

    # Print combined average Elo leaderboard
    print("\n=== COMBINED CLASSIC + RANDOM ORBITS LEADERBOARD ===")
    comb = []
    for a in agents:
        ec = res_c["elo"][a.name]
        er = res_r["elo"][a.name]
        comb.append((0.5 * (ec + er), a.name, ec, er))
    comb.sort(reverse=True)
    for avg_e, name, ec, er in comb:
        print(f"  {name:26s} | Avg Elo: {avg_e:6.1f} | Classic: {ec:6.1f} | Random: {er:6.1f}")

    out_path = Path("/content/sw_workspace/eval/phase1_tournament.json")
    out_path.write_text(json.dumps({"classic": res_c, "random_orbit": res_r}, indent=2))
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
