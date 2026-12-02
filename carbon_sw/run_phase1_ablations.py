#!/usr/bin/env python3
"""
Phase 1A Controlled Architectural Ablations + Zero-Leakage Selection + Safe-Harbor Export
+ Phase 1B Multi-Lineage Scratch Seed Generation (`carbon_sw`).

Strictly zero held-out leakage:
  - Architectural winner is selected strictly via an INTERNAL 1,024-game/pair Classic+Random
    Round-Robin over `P1_A0..A4` + pure-JAX scripted bots (`sniper`, `rusher`, `dodger`).
  - Cross-branch held-out benchmarks (`master_pfsp`, `claude_final`, `neon_apex0`, `neon_apex1`, `unified_main1`)
    are evaluated in a separate read-only reference tournament for reporting only.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

RUNS_DIR = Path("/content/rllib_sw/carbon_sw/runs/phase1")
FINAL_AGENT_DIR = Path("/content/rllib_sw/carbon_sw/final_agent")


PHASE1A_SPECS: List[Tuple[str, List[str]]] = [
    # A0: Full zero-loss L=14 baseline (2L d=128 gelu, 1L-ff256 single_pass critic, ep=2)
    ("P1_A0_base_L14", [
        "--compact-missiles", "0", "--num-layers", "2", "--d-model", "128", "--ff-type", "gelu",
        "--critic-mode", "single_pass", "--critic-layers", "1", "--critic-ff-dim", "256",
    ]),
    # A1: + hs_reentry_fix (exact in-hs survival & countdown + resource diff) + dual_concat 2L-ff384 privileged critic
    ("P1_A1_hsfix_dualcrit", [
        "--compact-missiles", "0", "--hs-reentry-fix", "--num-layers", "2", "--d-model", "128", "--ff-type", "gelu",
        "--critic-mode", "dual_concat", "--critic-layers", "2", "--critic-ff-dim", "384",
    ]),
    # A2: A1 + cross_readout ([h_self*h_opp, h_self-h_opp]) + SwiGLU FFN
    ("P1_A2_cross_swiglu", [
        "--compact-missiles", "0", "--hs-reentry-fix", "--cross-readout",
        "--num-layers", "2", "--d-model", "128", "--ff-type", "swiglu",
        "--critic-mode", "dual_concat", "--critic-layers", "2", "--critic-ff-dim", "384",
    ]),
    # A3: A1 + Deeper 3-Layer Entity Transformer (3L d=128)
    ("P1_A3_deep_3L", [
        "--compact-missiles", "0", "--hs-reentry-fix", "--num-layers", "3", "--d-model", "128", "--ff-type", "gelu",
        "--critic-mode", "dual_concat", "--critic-layers", "2", "--critic-ff-dim", "384",
    ]),
    # A4: A1 + Compact L=10 (top-8 threat-sorted missiles) speed vs accuracy test
    ("P1_A4_compact_L10", [
        "--compact-missiles", "8", "--hs-reentry-fix", "--num-layers", "2", "--d-model", "128", "--ff-type", "gelu",
        "--critic-mode", "dual_concat", "--critic-layers", "2", "--critic-ff-dim", "384",
    ]),
]


def run_ppo_job(run_id: str, phase: str, total_steps: int, seed: int, extra_args: List[str]):
    final_pkl = RUNS_DIR / run_id / "final.pkl"
    if final_pkl.exists():
        print(f"[SKIP] {run_id} already completed ({final_pkl})", flush=True)
        return
    cmd = [
        sys.executable, "-m", "carbon_sw.train_ppo",
        "--run-id", run_id,
        "--phase", phase,
        "--out-dir", str(RUNS_DIR),
        "--seed", str(seed),
        "--total-env-steps", str(total_steps),
        "--ppo-epochs", "2",
        "--eval-every", "400",
        *extra_args,
    ]
    print(f"\n>>> LAUNCHING {run_id}: {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = "/content/rllib_sw"
    env["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    subprocess.run(cmd, env=env, check=True)


def evaluate_and_select_phase1a() -> Tuple[str, List[str]]:
    """Run tournament in a subprocess so TPU lock is cleanly released afterwards!"""
    sel_json = RUNS_DIR / "phase1a_selection.json"
    if not sel_json.exists():
        code = r"""
import json
from pathlib import Path
from carbon_sw.env import scripted_dodger_bot, scripted_rusher_bot, scripted_sniper_bot
from carbon_sw.eval_tpu import load_all_heldout_benchmarks, make_pkl_agent, make_scripted_agent, run_tournament

runs_dir = Path("/content/rllib_sw/carbon_sw/runs/phase1")
cand_names = ["P1_A0_base_L14", "P1_A1_hsfix_dualcrit", "P1_A2_cross_swiglu", "P1_A3_deep_3L", "P1_A4_compact_L10"]
cands = [make_pkl_agent(nm, str(runs_dir / nm / "final.pkl")) for nm in cand_names]

# 1. Strictly ZERO-LEAKAGE internal selection tournament
int_agents = cands + [
    make_scripted_agent("bot_sniper", scripted_sniper_bot),
    make_scripted_agent("bot_rusher", scripted_rusher_bot),
    make_scripted_agent("bot_dodger", scripted_dodger_bot),
]
tc_int = run_tournament(int_agents, n_games=1024, random_orbit_prob=0.0, seed=101, title="Phase1A Internal Classic (ro=0.0)")
tr_int = run_tournament(int_agents, n_games=1024, random_orbit_prob=1.0, seed=202, title="Phase1A Internal Random (ro=1.0)")

comb_int = {nm: 0.5 * tc_int["elo"][nm] + 0.5 * tr_int["elo"][nm] for nm in cand_names}
winner = max(cand_names, key=lambda k: comb_int[k])
print(f"\n[PHASE 1A INTERNAL WINNER]: {winner} (Combined Internal Elo = {comb_int[winner]:.2f}) | All: {comb_int}", flush=True)

# 2. Read-only Cross-Branch Reference Tournament (for scientific reporting only!)
bms = load_all_heldout_benchmarks()
ref_agents = cands + [bms[k] for k in ("unified_main1", "neon_apex0", "neon_apex1", "claude_final", "pfsp", "1111", "bot_sniper") if k in bms]
tc_ref = run_tournament(ref_agents, n_games=512, random_orbit_prob=0.0, seed=303, title="Phase1A Cross-Branch Classic (ro=0.0)")
tr_ref = run_tournament(ref_agents, n_games=512, random_orbit_prob=1.0, seed=404, title="Phase1A Cross-Branch Random (ro=1.0)")

out = {
    "winner": winner,
    "internal_combined_elo": comb_int,
    "internal_classic": tc_int,
    "internal_random": tr_int,
    "crossbranch_classic": tc_ref,
    "crossbranch_random": tr_ref,
}
(runs_dir / "phase1a_selection.json").write_text(json.dumps(out, indent=2))
"""
        env = dict(os.environ, PYTHONPATH="/content/rllib_sw", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
        subprocess.run([sys.executable, "-c", code], env=env, check=True)

    data = json.loads(sel_json.read_text())
    winner = data["winner"]
    spec_map: Dict[str, List[str]] = dict(PHASE1A_SPECS)
    return winner, spec_map[winner]


def main():
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Run 5 controlled 80M-step architectural ablations
    for run_id, arch_flags in PHASE1A_SPECS:
        run_ppo_job(run_id, "P1A_ablation", 80_000_000, seed=42, extra_args=arch_flags)

    # 2. Evaluate & select winning architecture strictly via zero-leakage internal tournament
    winner_id, winner_arch_flags = evaluate_and_select_phase1a()
    winner_pkl = RUNS_DIR / winner_id / "final.pkl"

    # 3. Export Phase-1A Winner as initial Safe-Harbor Champion!
    env = dict(os.environ, PYTHONPATH="/content/rllib_sw", TORCH_DEVICE_BACKEND_AUTOLOAD="0")
    subprocess.run([
        sys.executable, "-m", "carbon_sw.export",
        "--ckpt", str(winner_pkl),
        "--out-dir", str(FINAL_AGENT_DIR),
    ], env=env, check=True)
    print(f"[SAFE-HARBOR] Exported initial verified Phase-1A champion ({winner_id}) -> {FINAL_AGENT_DIR}", flush=True)

    # 4. Phase 1B: Train 3 additional diverse 90M-step scratch lineages sharing the winning architecture!
    phase1b_seeds = [
        ("P1B_S1_orbital", 1337, ["--random-orbit-prob", "0.75", "--anchor-envs", "128", *winner_arch_flags]),
        ("P1B_S2_classic_duel", 2027, ["--random-orbit-prob", "0.35", "--anchor-envs", "128", *winner_arch_flags]),
        ("P1B_S3_botcurr_sharp", 7777, ["--sp-curriculum-steps", "25000000", "--random-orbit-prob", "0.55", "--anchor-envs", "128", *winner_arch_flags]),
    ]
    for s_id, seed_val, s_flags in phase1b_seeds:
        run_ppo_job(s_id, "P1B_seed_lineage", 90_000_000, seed=seed_val, extra_args=s_flags)

    print(f"\n[PHASE 1 COMPLETE] Winner arch = {winner_id} + 3 diverse 90M lineages ready for Grand League Wave 1!", flush=True)


if __name__ == "__main__":
    main()
