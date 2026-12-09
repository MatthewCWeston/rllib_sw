# `carbon_improvements` Full Campaign Snapshot (Wave 2, Round 180)

Mid-campaign checkpoint, telemetry archive, and reproducible TPU training/evaluation harness committed while Grand League Wave 2 (`ci_league_w2`) is actively training toward `r=320`.

## Cumulative Campaign Compute Through This Snapshot (`~3.28B` Decision Steps / `16.4B` Physics Ticks)

| Stage | Run ID | Steps (Decision / Physics) | Status | Key Outcome |
| :--- | :--- | :---: | :---: | :--- |
| **Ablation Study** | `ablation_study` (13 runs) | `780M` / `3.90B` | Complete | Validated `+352.9` Elo over `master`, `+78.7` Elo for `gae_lambda=0.80`, `+32.1` Elo for bot warmup + anchors (`ABLATION_REPORT.md`) |
| **Phase 1** | `S1`, `S2`, `S3` (`3 × 100M`) | `300M` / `1.50B` | Complete | 3 diverse scratch seeds (`S3` `#1` 95% Nash, `S1` `#1` Classic Elo, `S2` `#1` Random Elo) |
| **Phase 2 (Wave 1)** | `ci_league_w1` (`320` rounds) | `1.55B` / `7.76B` | Complete | Shared $\Delta^3$ 4-simplex critic EV `0.90–0.91`; `exp_persist_latest` reached `#1` Stage-2 Elo (`1237.6`) & `85%` Nash with `expp_r300` |
| **Phase 3A (Gauntlet)** | `rt_w1` (`8 × 70M`, `λ=0.80`) | `560M` / `2.80B` | Complete | `champ0` (`<=50.0%`) & `top_expp` (`<=48.6%`) held all scratch & warm-Classic `λ=0.80` assassins; harvested 4 general + 8 Classic assassins |
| **Phase 3B (Wave 2)** | `ci_league_w2` (`r=180/320`) | `873M` / `4.36B` *(running)* | Active (`~59%`) | Promoted `top_expp` $\rightarrow$ `main_1`; live exploiters held `<50%` (`ep=0.42`, `ec=0.43`) |

### Wave 2 Round 180 Read-Only Held-Out Telemetry (`256` games/mode, Classic% / Random%)

| Agent (`wave2_r180`) | Role | Critic EV | Self-Play `dr` | `master_pfsp` | `unified_main1` | `carbon_final_agent` (Fortress) | `carbon_final_agent_apex` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`main_1`** | Apex Hunter (`dr=-0.04, sc=3e-5`) | `0.89` | `0.16` | **96% / 89%** | **66% / 76%** *(peak `71/76%` at `r=160`)* | **63% / 62%** | **61% / 68%** *(peak `63/68%` at `r=160`)* |
| **`main_0`** | Minimax Fortress (`dr=0.0, sc=0.0`) | `0.93` | `0.62` | **86% / 84%** | **60% / 74%** | **62% / 54%** | **51% / 64%** *(peak `62/63%` at `r=160`)* |

---

## Directory Layout

- **`checkpoints/wave2_r180/`** — Learning agent weights at Wave 2 `r=180` (all files `<= 7.2 MB`, verified exact parity `max_logit_diff <= 8.6e-6` between RLlib & ONNX):
  - `main_1_rllib/`, `main_0_rllib/`: Native `carbon_improvements` RLlib checkpoints containing both `my_policy` (`946,072` params) and `shared_critic` (`921,092` params).
  - `main_1_actor.onnx`, `main_0_actor.onnx`: CPU ONNXRuntime models (`~0.83 ms/step`, 1 thread).
  - `main_0_latest.pkl`, `main_1_latest.pkl`, `exp_persist_latest.pkl`, `exp_classic_latest.pkl`: Complete JAX/Flax actor + shared 4-simplex critic snapshots for TPU continuation or weight analysis.
- **`run_data/`** — Complete JSON/JSONL configs, training trajectories, tournament matrices, and Red-Team audit logs (`1.2 MB` total):
  - `ablation_study/`: `ablation_results.json` + all 13 run configs & `metrics.jsonl`.
  - `phase1/`: `phase1_summary.json` + `S1_BOT_BALANCED`, `S2_CLASSIC_HUNTER`, `S3_ORBITAL_PURE`.
  - `ci_league_w1/`: `config.json` + full 320-round `metrics.jsonl`.
  - `rt_w1/`: `selection.json`, `harvested.json`, and all 8 assassin logs (`rt_01..rt_08`).
  - `ci_league_w2/`: `config.json` + `metrics.jsonl` through `r=189`.
- **`tpu_harness/`** — Complete reproducible JAX (TPU/GPU) training, tournament, Red-Team, RLlib/ONNX export, and official Python evaluation scripts. Run from the repo root as `python -m experiments.carbon_improvements_campaign.tpu_harness.<script>` (the package self-aliases as `ci_tpu`; no symlink needed). Outputs, held-out benchmarks, and the JAX compile cache default to the git-ignored `local_runs/` (override via `CI_TPU_WORK_DIR`, `CI_TPU_HELDOUT_DIR`, `CI_TPU_CPU_PYTHON`).

---

## Usage Examples

### 1. Load in Native `carbon_improvements` (`classes/inference_helpers.py`)
```python
from environments.SW_1v1_env import SW_1v1_env
from classes.inference_helpers import load_checkpoint, query_model

env = SW_1v1_env({
    "speed": 5.0, "ep_length": 4096, "aug_obs": True,
    "physics_obs": True, "compact_missile_buffer": True, "stochastic_hspace": True,
})
agent = load_checkpoint("experiments/carbon_improvements_campaign/checkpoints/wave2_r180/main_1_rllib", "my_policy")
obs, _ = env.reset(seed=0)
action = query_model(agent, obs[0], env.action_spaces[0])
```

### 2. Resume Fine-Tuning in Native RLlib (`run_training_MA.py`)
```bash
python3 run_training_MA.py --carbon-recipe \
  --restore-checkpoint experiments/carbon_improvements_campaign/checkpoints/wave2_r180/main_1_rllib
```
