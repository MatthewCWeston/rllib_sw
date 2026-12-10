# `carbon_improvements` Campaign

This folder holds the JAX training and evaluation harness for the `carbon_improvements` recipe, the final agents of the complete campaign, and the telemetry of both campaign runs:

- **From-scratch run (complete).** The full pipeline (Phase 1 seeds → Wave 1 league → red-team gauntlet → Wave 2 league → finalist selection → final validation) ran end to end on one RTX 4090 from 2026-12-09 16:12 to 2026-12-10 08:09 UTC, driven by `tpu_harness/run_scratch_campaign.py`. Final agents: `checkpoints/final/`. Telemetry: `run_data/scratch_campaign/`.
- **Original TPU run (interrupted at Wave 2 round 180).** The ablation study (`ABLATION_REPORT.md` at the repo root) and the campaign through Wave 2 round 180. Agents: `checkpoints/wave2_r180/`. Telemetry: the rest of `run_data/`. See the [last section](#original-tpu-run-interrupted-at-wave-2-round-180).

## Final agents (`checkpoints/final/`)

All three are snapshots of Wave 2's `main_0`, the draw-neutral main (draw reward 0, step cost 0):

| Name | Snapshot | Selected as | Grand-tournament Elo | Official Python eval (mean of 21 matchups) |
| :--- | :--- | :--- | :---: | :---: |
| `final_agent` | `main_0` r300 | Champion: highest Elo + 300 × worst-case score among mains | 1460.0 | 75.6% |
| `final_agent_partner` | `main_0` r280 | Partner: best main of the other role; no `main_1` snapshot reached the shortlist, so the runner-up by the same rule | 1462.2 | 76.3% |
| `final_agent_apex` | `main_0` r320 | Highest Elo | 1462.5 | 75.4% |

Each agent comes in three formats:

- `<name>.pkl`: JAX/Flax actor and shared 4-simplex critic, the harness format (`eval_tpu.make_pkl_agent`, continued training).
- `<name>_actor.onnx`: the actor for ONNX Runtime on CPU, about 1 ms per decision on one thread.
- `<name>_rllib/`: native RLlib checkpoint (`my_policy` + `shared_critic`) for `classes/inference_helpers.load_checkpoint` and `run_training_MA.py --carbon-recipe --restore-checkpoint`. `rllib_export.py` also writes `actor_rllib.pt`, a copy of the actor weights that nothing reads; it is left out here.

## From-scratch run

| Stage | Run ID | Decision steps | Wall time | Notes |
| :--- | :--- | :---: | :---: | :--- |
| Phase 1 | `S1`, `S2`, `S3` | 3 × 100M | 64 min | Ranked S3 > S2 > S1 |
| Wave 1 | `ci_league_scratch` | 1.55B (320 rounds) | 274 min | About 95k steps/s |
| Gauntlet | `rt_scratch` | 8 × 70M | 22 + 55 min | Picked Wave 1 `main_0` r320, `main_1` r320 and `exp_persist` r280; the eight assassins reached up to 86% against them in Classic, and all 12 harvested exploiters were injected into Wave 2 |
| Wave 2 | `ci_league_scratch_w2` | 1.55B (320 rounds) | 275 min | About 95k steps/s |
| Finalist selection | `rt_w2_scratch` | — | 22 min | 66 candidates: Wave 2 snapshots, with Wave 2's seeds as yardsticks |
| Final validation | `final_validation` | 3 × 70M (audit) | 7 + 21 + 201 min | Grand tournament, red-team audit, then RLlib/ONNX export and the official Python eval (CPU-bound) |

Training used 3.96B decision steps (19.8B physics ticks), plus 210M for the audit.

**Fidelity to the original run.** Phase 1, the eight assassins and both waves used the original run's configs (`run_data/phase1/*`, `run_data/rt_w1/assassins/*`, `run_data/ci_league_w1|w2/config.json`) and the same RNG seeds. The only changed setting is `attn_impl="auto"` (XLA dot-product attention on GPU instead of the TPU `vpu` path). The hardware differs, so the numbers differ, and the data-driven choices took different branches of the same rules:

- Phase 1 ranked S3 > S2 > S1 (original: S3 > S1 > S2), so S2 rather than S1 seeded Wave 1's `main_1` and `exp_classic`.
- Wave 2's `exp_classic` came from `rt_03_c0_classic_warm` (original: `rt_05_c1_classic_warm`).
- Wave 2 got four seeds instead of five, because the gauntlet's Stage-2 shortlist had only one `exp_persist`. Seeds after the first three only enter the opponent pool.
- No `main_1` snapshot reached the finalist shortlist, so the partner is a second `main_0` snapshot.

### Results

**Grand tournament** (`final_validation/grand_tournament.json`). 15 agents, 1,024 games per pair from Classic starts and 1,024 from Random starts (215,040 games), Bradley–Terry Elo:

| Agent | Combined | Classic | Random | Nash weight |
| :--- | :---: | :---: | :---: | :---: |
| `final_agent_apex` | 1462.5 | 1486.7 | 1438.4 | 55.2% |
| `final_agent_partner` | 1462.2 | 1487.8 | 1436.7 | 6.7% |
| `final_agent` | 1460.0 | 1485.1 | 1434.9 | 36.0% |
| `carbon_final_agent_apex` (`carbon_sw`) | 1379.5 | 1441.1 | 1317.8 | 0.4% |
| `carbon_final_agent_partner` (`carbon_sw`) | 1378.0 | 1439.7 | 1316.3 | 0.6% |
| `carbon_final_agent` (`carbon_sw`) | 1373.5 | 1403.4 | 1343.5 | 0.4% |
| `unified_main1` | 1297.0 | 1358.5 | 1235.6 | 0.1% |
| `neon_apex0` | 1277.7 | 1325.0 | 1230.4 | 0.1% |
| `unified_boss` | 1275.0 | 1309.0 | 1240.8 | 0.1% |
| `neon_apex1` | 1272.5 | 1312.7 | 1232.4 | 0.1% |
| `claude_final` | 1218.4 | 1246.7 | 1190.1 | 0.1% |
| `pfsp` (`master`) | 1080.4 | 1101.3 | 1059.5 | 0.1% |

The scripted `bot_sniper` (1001.4), `master`'s `1111` (808.9) and `bot_rusher` (253.0) complete the field.

**Red-team audit** (`final_validation/redteam_70m_audit/`). A fresh 70M-step exploiter trained against each finalist (50% Random starts, λ = 0.95, seed 9901) peaked at 0.50 in Classic and 0.27–0.28 in Random. This is a from-scratch attacker. The gauntlet's specialists warm-started from a champion checkpoint, which found the largest holes in the Wave 1 champions, were not rerun against the finalists.

**Official Python evaluation** (`final_validation/official_python_*.json`). Unmodified `SW_1v1_env.py`, 21 matchups × 1,000 games per agent, ONNX actors:

| Agent | Mean score | Lowest matchup | Matchups won at 95% confidence |
| :--- | :---: | :--- | :---: |
| `final_agent` | 75.6% | 53.7% vs `carbon_final_agent_partner`, Classic | 21 / 21 |
| `final_agent_partner` | 76.3% | 55.8% vs `carbon_final_agent_partner`, Classic | 21 / 21 |
| `final_agent_apex` | 75.4% | 51.2% vs `carbon_final_agent_partner`, Classic (92% draws) | 20 / 21 |

**Against the original run's Wave 2 r180 agents** (`h2h_vs_prior/h2h_confirm_8k.json`). `eval_tpu.eval_head_to_head`, 8,192 games per mode (pair *i*: Classic seed 9101 + 10*i*, Random seed 9102 + 10*i*):

| Pair | Combined | Classic | Random |
| :--- | :---: | :---: | :---: |
| `final_agent_apex` vs original `main_1` | 50.8% ± 0.8 | 51.8% | 49.9% |
| `final_agent` vs original `main_1` | 50.2% ± 0.8 | 51.4% | 49.0% |
| `final_agent_apex` vs original `main_0` | 54.8% ± 0.8 | 51.9% | 57.8% |
| Wave 2 `main_1` r320 vs original `main_1` | 44.9% ± 0.8 | 46.6% | 43.1% |

The rerun matched the original run's strongest agent (its `main_1` at round 180); this run's own `main_1` came out weaker. `h2h_final_r320.json` is the screening round that chose these pairs (`eval_tpu.run_tournament`, 1,024 games per pair, seeds 8001/8002).

**RLlib/ONNX verification** (`final_validation/parity_*.json`). `verify_rllib_compat.py` passed for all three: each checkpoint loads through `inference_helpers` and restores into `run_training_MA.py --carbon-recipe`. `check_onnx_parity.py` ran 8 lockstep episodes per agent, about 15,000 decisions in all:

- Largest logit difference: 3.6e-5 (`final_agent`), 1.3e-4 (`final_agent_partner`), 3.9e-5 (`final_agent_apex`).
- Largest action-probability difference: 1.2e-5.
- Top action: identical in every state.
- The env with RLlib observation settings and the env the Python eval uses never diverged.

### Standoffs (`final_validation/standoffs.json`)

A standoff is a drawn game with both ships still alive. From Classic starts it always runs to the 4096-tick time limit (about 820 decisions), and it accounts for 96% of Classic draws. `tpu_harness/eval_standoffs.py` played 22 agents against themselves, `final_agent_apex`, the three `carbon_sw` agents, `unified_main1`, `neon_apex0` and `pfsp`, with 1,024 games per matchup and start mode. The agents:

- Wave 2 `main_0` and `main_1` snapshots, and Wave 2's final exploiters.
- Wave 1's final mains and `exp_persist`, and the Phase 1 seeds.
- The original run's r180 agents and the three `carbon_sw` agents.

Classic standoff rate (%), selected agents:

| Agent | vs itself | vs `carbon_sw` apex | vs `carbon_sw` partner | vs `carbon_sw` final_agent | vs unified/neon/pfsp (mean) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Wave 2 `main_0` r160 | 99.7 | 82.9 | 89.5 | 0.2 | 0.0 |
| Wave 2 `main_0` r200 | 61.0 | 66.6 | 72.0 | 0.0 | 0.1 |
| Wave 2 `main_0` r240 | 1.1 | 16.4 | 19.8 | 0.5 | 0.1 |
| Wave 2 `main_0` r280 (`final_agent_partner`) | 23.1 | 10.4 | 43.0 | 0.0 | 0.1 |
| Wave 2 `main_0` r300 (`final_agent`) | 83.8 | 35.5 | 75.9 | 0.0 | 0.1 |
| Wave 2 `main_0` r320 (`final_agent_apex`) | 0.9 | 83.6 | 91.2 | 0.4 | 0.1 |
| Wave 2 `main_1` r320 | 8.1 | 2.9 | 20.0 | 0.1 | 0.6 |
| Wave 2 `exp_persist` | 0.0 | 0.0 | 0.2 | 0.0 | 0.1 |
| Wave 1 `main_0` r320 | 0.2 | 0.6 | 0.7 | 0.1 | 0.1 |
| Original `main_0` r180 | 99.8 | 77.9 | 93.5 | 0.1 | 1.7 |
| Original `main_1` r180 | 0.6 | 0.1 | 0.1 | 0.1 | 0.1 |
| `carbon_sw` apex | 88.4 | — | 87.9 | 0.3 | 0.4 |
| `carbon_sw` partner | 87.7 | 83.7 | — | 1.1 | 0.3 |

- **Standoffs depend on the pairing, not just the agent.** Against `unified_main1`, `neon_apex0`, `pfsp` and the `carbon_sw` final_agent, no final agent stalemates more than 0.4% of Classic games. From Random starts the `main_0` snapshots stalemate 5–20% of games against every opponent.
- **They cluster among fortress-style agents.** The `carbon_sw` apex and partner stalemate with themselves and with each other in 84–88% of Classic games, and with most `main_0` snapshots.
  - Agents trained with draw penalties stalemate less. Wave 2's `exp_persist` (draw reward −0.2, step cost 2e-4) and the original run's `main_1` (−0.04, 3e-5) almost never do.
  - The penalty doesn't rule it out: Wave 2's `exp_classic` still stalemates in 35–46% of Classic games against the `carbon_sw` apex and partner.
- **`main_0`'s tendency oscillates.** Wave 2's `main_0` alternates between engaging (r240) and stalemating (r160, r200, r300, r320). Its training-time self-play draw rate (`m0_sp_dr` in `metrics.jsonl`) swings between 0.15 and 0.6. In the original run, `main_0` stayed at 0.50–0.77 throughout Wave 2. Other learners go through such phases too: Wave 2's `main_1` stalemated in every self-play game at r160, and in 66% of games against `final_agent_apex` at r320.
- **Standoffs cost points against fortress-style opponents.** Against the `carbon_sw` apex and partner in Classic, the stalemating snapshots score 52–58%. The engaging agents score 57–64%: Wave 2 `main_0` r240 and r280, Wave 2 `exp_persist`, Wave 2 `main_1` r320 and the original `main_1`.

## Reproducing

```bash
# From the repo root. Needs JAX on a GPU or TPU (tested: jax/jaxlib 0.12.1 with the CUDA 12 plugin, flax 0.12.12,
# optax 0.2.9, tabulate). The export and Python-eval stage also needs a CPU-only venv with the repo's
# requirements.txt plus onnx and onnxruntime, at local_runs/cpu_venv or $CI_TPU_CPU_PYTHON.
python -m experiments.carbon_improvements_campaign.tpu_harness.run_scratch_campaign [--dry-run]
```

Every stage is skipped once its output exists, and the leagues resume from their `resume_state.pkl`, so the driver can run under a supervisor with autorestart. On one RTX 4090 the whole pipeline takes about 16 hours. Outputs, the JAX compile cache and the held-out benchmarks live in the git-ignored `local_runs/` (override with `CI_TPU_WORK_DIR`, `CI_TPU_HELDOUT_DIR`, `CI_TPU_CPU_PYTHON`).

The held-out benchmarks go in `local_runs/heldout_benchmarks/<name>/` as `champion.pkl` and `actor.onnx`; `claude_final` is an RLlib module directory. They are copies of files committed on other branches. `pfsp` and `1111` come from this repo's `checkpoints_release/`.

| Benchmark | Branch | Source |
| :--- | :--- | :--- |
| `carbon_final_agent`, `carbon_final_agent_apex`, `carbon_final_agent_partner` | `carbon_sw` | `carbon_sw/final_agent/`, `carbon_sw/final_agent_apex/`, `carbon_sw/final_agent_partner/` |
| `neon_apex0` | `neon_branch` | `sw_workspace/experiments/league_v3_apex/main_0_latest.pkl` → `champion.pkl`; `sw_workspace/final_agent/actor.onnx` |
| `neon_apex1` | `neon_branch` | `sw_workspace/experiments/league_v3_apex/main_1_latest.pkl` → `champion.pkl`; `sw_workspace/final_agent_fortress/actor.onnx` |
| `unified_boss`, `unified_main1` | `unified_sw` | `unified_sw/final_agent/`, `unified_sw/final_agent_main/` |
| `claude_final` | `claude_branch` | `exported/final_agent/` |

## Directory layout

- **`checkpoints/final/`**: the three final agents (above).
- **`checkpoints/wave2_r180/`**: the original run's Wave 2 r180 agents.
- **`run_data/scratch_campaign/`**: the from-scratch run.
  - `phase1/`, `ci_league_scratch/`, `ci_league_scratch_w2/`: configs and per-round metrics.
  - `rt_scratch/`: the gauntlet's selection, harvest list and eight assassin logs.
  - `rt_w2_scratch/`: the finalist selection.
  - `final_validation/`: grand tournament, audit, official Python eval, parity and standoff results.
  - `h2h_vs_prior/`: head-to-head results against the original run's agents.
- **`run_data/{ablation_study, phase1, ci_league_w1, rt_w1, ci_league_w2}`**: the original run.
- **`tpu_harness/`**: run modules from the repo root as `python -m experiments.carbon_improvements_campaign.tpu_harness.<module>`.

  | Purpose | Modules |
  | :--- | :--- |
  | Training | `train_ppo`, `train_league`, `run_full_phase1` |
  | Selection and red team | `run_gauntlet`, `redteam` |
  | Evaluation | `eval_tpu`, `eval_standoffs`, `eval_python_official` |
  | Export and verification | `rllib_export`, `export_onnx`, `verify_rllib_compat`, `check_onnx_parity` |
  | Campaign drivers | `run_scratch_campaign`, `run_final_validation`, `run_ablation_study` |

## Usage examples

### 1. Native RLlib (`classes/inference_helpers.py`)
```python
import os
from environments.SW_1v1_env import SW_1v1_env
from classes.inference_helpers import load_checkpoint, query_model

env = SW_1v1_env({
    "speed": 5.0, "ep_length": 4096, "aug_obs": True,
    "physics_obs": True, "compact_missile_buffer": True, "stochastic_hspace": True,
})
# RLModule.from_checkpoint needs an absolute path.
agent = load_checkpoint(os.path.abspath("experiments/carbon_improvements_campaign/checkpoints/final/final_agent_rllib"), "my_policy")
obs, _ = env.reset(seed=0)
action = query_model(agent, obs[0], env.action_spaces[0])
```

### 2. ONNX on CPU (the official Python eval's player)
```python
import numpy as np
from environments.SW_1v1_env import SW_1v1_env
from experiments.carbon_improvements_campaign.tpu_harness.export_onnx import CarbonOnnxPlayer

env = SW_1v1_env({"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True})
player = CarbonOnnxPlayer("experiments/carbon_improvements_campaign/checkpoints/final/final_agent_actor.onnx")
obs, _ = env.reset(seed=0)
action = player.act(obs[0], np.random.default_rng(0))
```

### 3. Fine-tune in RLlib (`run_training_MA.py`)
```bash
python3 run_training_MA.py --carbon-recipe \
  --restore-checkpoint "$PWD/experiments/carbon_improvements_campaign/checkpoints/final/final_agent_rllib"
```

## Original TPU run (interrupted at Wave 2 round 180)

Telemetry as archived at the time:

| Stage | Run ID | Steps (Decision / Physics) | Status | Key Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Ablation Study** | `ablation_study` (13 runs) | `780M` / `3.90B` | Complete | Validated `+352.9` Elo over `master`, `+78.7` Elo for `gae_lambda=0.80`, `+32.1` Elo for bot warmup + anchors (`ABLATION_REPORT.md`) |
| **Phase 1** | `S1`, `S2`, `S3` (`3 × 100M`) | `300M` / `1.50B` | Complete | 3 diverse scratch seeds (`S3` `#1` 95% Nash, `S1` `#1` Classic Elo, `S2` `#1` Random Elo) |
| **Phase 2 (Wave 1)** | `ci_league_w1` (`320` rounds) | `1.55B` / `7.76B` | Complete | Shared $\Delta^3$ 4-simplex critic EV `0.90–0.91`; `exp_persist_latest` reached `#1` Stage-2 Elo (`1237.6`) & `85%` Nash with `expp_r300` |
| **Phase 3A (Gauntlet)** | `rt_w1` (`8 × 70M`, `λ=0.80`) | `560M` / `2.80B` | Complete | `champ0` (`<=50.0%`) & `top_expp` (`<=48.6%`) held all scratch & warm-Classic `λ=0.80` assassins; harvested 4 general + 8 Classic assassins |
| **Phase 3B (Wave 2)** | `ci_league_w2` (`r=180/320`) | `873M` / `4.36B` | Interrupted at `r=189` | Promoted `top_expp` $\rightarrow$ `main_1`; live exploiters held `<50%` (`ep=0.42`, `ec=0.43`) |

Wave 2 round 180 held-out telemetry (`256` games/mode, Classic% / Random%):

| Agent (`wave2_r180`) | Role | Critic EV | Self-Play `dr` | `master_pfsp` | `unified_main1` | `carbon_final_agent` (Fortress) | `carbon_final_agent_apex` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_1`** | Apex Hunter (`dr=-0.04, sc=3e-5`) | `0.89` | `0.16` | **96% / 89%** | **66% / 76%** *(peak `71/76%` at `r=160`)* | **63% / 62%** | **61% / 68%** *(peak `63/68%` at `r=160`)* |
| **`main_0`** | Minimax Fortress (`dr=0.0, sc=0.0`) | `0.93` | `0.62` | **86% / 84%** | **60% / 74%** | **62% / 54%** | **51% / 64%** *(peak `62/63%` at `r=160`)* |

`checkpoints/wave2_r180/` holds `main_0`/`main_1` as native RLlib checkpoints (`*_rllib/`), ONNX actors (`*_actor.onnx`) and JAX snapshots (`main_0_latest.pkl`, `main_1_latest.pkl`, `exp_persist_latest.pkl`, `exp_classic_latest.pkl`); the RLlib and ONNX actors were verified to `max_logit_diff <= 8.6e-6` at the time.
