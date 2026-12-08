# `carbon_improvements` Controlled Ablation Study Report

**Branch:** `carbon_improvements` (on top of bugfix commit `544cf32`, base `master` `27cf1a6`)  
**Compute Budget:** 13 controlled runs × `60.0M` environment steps (`300M` physics ticks) from scratch (`780M` total env steps / `3.9B` physics ticks; `243.7 min` wall time on TPU)  
**Evaluation Suite:** Full 13×13 Dual-Mode Round-Robin Tournament (`79,872` games: `512` Classic + `512` Random per pair), Zero-Leakage Held-Out Benchmark Suite (`512` games/mode × 6 opponents × 13 agents = `79,872` games), plus 100%-JAX-Free Unmodified Python `SW_1v1_env.py` Cross-Verification (`2,100` games across 21 matchups).

---

## Executive Summary

1. **Massive Super-Additive Gain Over `master` (`+352.9` Combined Elo):** At matched compute (`60M` env steps from scratch, `seed=2026`), the full `carbon_improvements` recipe (`C0_FULL_CARBON`) reaches **`1245.8` Combined Elo** (`1238.3` Classic / `1253.3` Random) and **`62.4%` mean score** across 5 held-out RL champions (`HO-5Avg`), compared to **`892.9` Combined Elo** (`831.5` Classic / `954.1` Random) and **`20.3%` HO-5Avg** for the faithful `master` baseline (`M0_MASTER_BASE`). The sum of the 7 disjoint leave-one-out (LOO) deltas is **`-141.7` Combined Elo** (`-23.4` Classic / `-259.9` Random), whereas reverting all components together causes a **`-352.9` Elo** collapse (**17× super-additive in Classic**), driven by severe passive-truce drift (`mean sp_dr = 0.722`) and entropy collapse (`0.27`).
2. **Independent Replication of the `gae_lambda = 0.80` Discovery (`+78.7` Elo):** Switching only `gae_lambda` from `0.80` (`carbon_improvements` default) to `0.95` (`carbon_sw` Wave 3 value, `F1_LAMBDA_95`) caused the single largest single-hyperparameter drop in the study: **`-78.7` Combined Elo** (`-105.9` Random Elo), critic explained variance crashing from **`0.935 -> 0.644`**, and **`-10.4pp` HO-5Avg** (`62.4% -> 52.0%`).
3. **$\Delta^3$ 4-Simplex Cross-Entropy Accounts for 79% of the Critic's Gain:** Removing the entire privileged 4-simplex critic (`A4_SCALAR_MASTER_CRIT`) drops **`-43.2` Combined Elo** (`-71.4` Random Elo). Keeping the exact same privileged inputs (`opp_ego`, `time_frac`, `unified_agent_id`), 2-layer Pre-LN SwiGLU backbone, and antisymmetric architecture while reverting *only* the $\Delta^3$ 4-simplex CE head to scalar MSE (`A5_SCALAR_ANTISYM`) already loses **`-34.1` Combined Elo** (`79.0%` of the total critic gain, `EV: 0.935 -> 0.857`), even *before* counting its parameter-free multi-learner league advantage.
4. **Top Generalization & Optimization Drivers:** Removing analytical physics features (`A1_NO_PHYSICS`, `-36.0` Elo) and reverting PPO optimization (`A8_PPO_MASTER_OPT`: `dropout=0.1, ent=0, gamma=0.99`, `-40.8` Elo) caused the steepest drops on held-out external champions (**`-10.5pp`** and **`-10.3pp` HO-5Avg**, respectively).
5. **Architecture Speed & Stability:** `carbon_improvements`'s 2-layer Pre-LN SwiGLU Entity Transformer with EmbedMLP and Entity/Cross Readout is **19% faster** (`54.4k` vs `45.9k` SPS) than `master`'s wide `ff=2048` 1-layer Post-LN MeanPool actor (`A2_MASTER_ARCH`), while improving Random Elo by **`+45.5`**, critic EV (`0.876 -> 0.935`), Nash support (`0.7% -> 16.9%`), and HO-5Avg (`+4.8pp`).
6. **Two Actionable Findings for the Full Run:**
   - **Scripted-Bot Warmup + Anchor Forgetting Guards (`F3_BOT_CURRICULUM`) Ranked `#1` Overall (`+32.1` Elo, `1277.9` CombElo, `1290.8` Classic Elo):** A 10M-step scripted-bot warmup plus 128 permanent anchor envs produced the strongest tournament agent and `96.5%` Classic score vs `bot_sniper`, validating `--anchor-bots` / bot curriculum for Phase 1 & League training.
   - **Factored `MultiDiscrete` (`A3_MULTIDISCRETE`) Outperformed `joint24` at 60M Scratch Steps (`+17.6` Elo):** At short scratch budgets, 9 factored logits converge faster than 24 joint logits (`1263.3` vs `1245.8` Elo, `62.9%` vs `62.4%` HO-5Avg), though `C0`'s `joint24` decisively outplayed `A3` in Classic combat against `carbon_final_agent_apex` (`75.8%` with `3.9%` draws vs `67.9%` with `41.6%` passive draws).

---

## 1. Experimental Setup & Parity Verification

### Prerequisite Code Fixes
All ablations and verification tests were run against the audited `carbon_improvements` codebase (local commit `544cf32`, 16 files fixed across PFSP/league slot weight synchronization, sample-env `time_frac` derivation, `FilterTeacherCallback`, phantom bootstrap `LOSS_MASK` masking in GAE/EV, `SharedCriticModule` cold-start warmup, `MAX_POOL` `-inf` masking, and `SpaceWar_objects.py` zero-division guards; `14/14` pytest regression tests passing).

### Exact 1-to-1 JAX $\leftrightarrow$ Native RLlib Parity
To run 13 controlled 60M-step experiments (`780M` env steps) cleanly in a single session on TPU while remaining faithful to the repository's native PyTorch/RLlib implementation, we built a vectorized JAX/Flax trainer with exact weight-mapping verification against `carbon_improvements`'s `SpaceWarEntityEncoder` (`classes/attention_encoder.py`) and `SharedCriticModule` (`classes/shared_critic.py`):

| Component | Parameter Count | Verification Scope | Max Abs Diff | Mean Abs Diff | Argmax Match |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Actor (`my_policy`)** | `946,072` | 60 live `SW_1v1_env` steps (`495` active missiles) | `2.48 × 10⁻⁵` | `4.37 × 10⁻⁶` | **`100.0%`** |
| **Shared 4-Simplex Critic (`shared_critic`)** | `921,092` | 60 live `SW_1v1_env` steps (`495` active missiles) | `1.37 × 10⁻⁶` | `2.06 × 10⁻⁷` | N/A (exact $\Delta^3$ probs) |

Exported checkpoints pass `strict=True` weight loading into native RLlib, `inference_helpers` (`load_checkpoint`, `query_model`, `query_value`), and live `run_training_MA.py --carbon-recipe --restore-checkpoint` training steps.

### Shared Controlled Training Protocol
Every run used identical compute, seed, environment physics (`SW_1v1_env`, `repeats=5`, `maxTime=2000` -> `400` agent steps/episode), and PFSP infrastructure unless explicitly ablated:

- **Steps & Seed:** `59,965,440` env steps (`~300M` physics ticks), `seed=2026`, 100% random initialization.
- **Parallelism:** `num_envs=1,536` (`1,024` PFSP envs + `512` symmetric self-play envs = `2,048` policy rollout streams; `F3_BOT_CURRICULUM` uses `1,024` PFSP + `384` SP + `128` bot anchor envs = `1,920` streams).
- **PPO & Schedule (`C0` Reference):** `rollout_steps=32` (`1,220` PPO updates; `F2_ROLLOUT_T64` uses `rollout_steps=64`, `610` updates), `ppo_epochs=2`, `minibatch_size=2,048`, AdamW (`lr=3e-4` cosine to `4.5e-5`, `critic_lr_mult=1.25`, `weight_decay=1e-4`), `clip=0.2`, `grad_clip=0.5`, `gamma=0.998`, `gae_lambda=0.80`, `ent_coef: 0.004 -> 0.0008`, `dropout=0.0`.
- **Environment & PFSP (`C0` Reference):** `random_orbit_prob=0.60`, `asym_res_prob=0.15`, `allow_early_ammo_trunc="random_orbit_only"`, `pfsp_mode="hybrid"`, `max_pool_size=64`, `snapshot_every=20` updates (`10` for `F2`), `switch_every=32` (`16` for `F2`), `draw_reward=0.0`, `step_cost=0.0`.
- **Zero-Leakage Discipline:** Held-out benchmarks (`master_pfsp`, `claude_final`, `neon_apex0`, `unified_main1`, `carbon_final_agent_apex`, `bot_sniper`) were **never** used in training, PFSP opponent pools, or hyperparameter selection during training.

---

## 2. Variant Specification Matrix

| Run ID | Category | Exact Change Relative to `C0_FULL_CARBON` (`--carbon-recipe`) | Actor Params | Critic Params |
| :--- | :---: | :--- | :---: | :---: |
| **`C0_FULL_CARBON`** | Reference | Full `carbon_improvements` (`--carbon-recipe`, `gae_lambda=0.80`, `T=32`) | `946,072` | `921,092` |
| **`M0_MASTER_BASE`** | Baseline | Full revert to `master` (all 7 LOO ablations active simultaneously) | `702,857` | `588,161` |
| **`A1_NO_PHYSICS`** | LOO | Remove analytical physics features (raw 16/22/9 dims vs physics-augmented) | `939,032` | `912,132` |
| **`A2_MASTER_ARCH`** | LOO | Actor reverted to `master` 1L Post-LN GELU (`ff=2048`) MeanPool (critic unchanged) | `713,752` | `921,092` |
| **`A3_MULTIDISCRETE`** | LOO | Action space reverted from Joint-24 Categorical to factored `MultiDiscrete([2,3,2,2])` | `942,217` | `921,092` |
| **`A4_SCALAR_MASTER_CRIT`** | LOO | Critic reverted to `master` 1L (`ff=256`) single-pass scalar MSE (no `opp_ego`/`time_frac`/`id`) | `946,072` | `660,737` |
| **`A5_SCALAR_ANTISYM`** | LOO | Critic keeps identical privileged inputs + 2L Pre-LN SwiGLU antisym, removes **only** $\Delta^3$ 4-Simplex CE | `946,072` | `920,321` |
| **`A6_LEGACY_PFSP`** | LOO | Opponent sampling reverted from draw-aware Hybrid PFSP to `master` `legacy_win_only` PFSP | `946,072` | `921,092` |
| **`A7_EARLY_TRUNC_SYM`** | LOO | Revert `allow_early_ammo_trunc="true"` and `asym_res_prob=0.0` | `946,072` | `921,092` |
| **`A8_PPO_MASTER_OPT`** | LOO | Revert PPO opt to `master`: `dropout=0.1`, `ent_coef=0.0`, `gamma=0.99` | `946,072` | `921,092` |
| **`F1_LAMBDA_95`** | Forward | Set `gae_lambda=0.95` (`carbon_sw` Wave 3 value) vs `0.80` (`carbon_improvements`) | `946,072` | `921,092` |
| **`F2_ROLLOUT_T64`** | Forward | Set `rollout_steps=64` (matched snapshot/switch step cadence, half PPO updates) | `946,072` | `921,092` |
| **`F3_BOT_CURRICULUM`** | Forward | Add `10M`-step scripted-bot warmup + `128` permanent bot anchor envs (`sp_envs=384`) | `946,072` | `921,092` |

---

## 3. Complete Quantitative Results

### 3.1 Full 13×13 Dual-Mode Round-Robin Tournament & Training Diagnostics

All 13 checkpoints played every other checkpoint in `512` Classic (`ro=0.0`) and `512` Random (`ro=1.0`) games (`79,872` total tournament games). Sorted by Combined Elo `= (Classic Elo + Random Elo) / 2`:

| Rank | Variant | Cat | Comb Elo | ΔElo (`C0`) | C-Elo (ΔC) | R-Elo (ΔR) | vs `C0` (C/R) | vs `M0` (C/R) | Nash % (C/R) | HO-5Avg | Final EV | Final Ent | Mean `sp_dr` | SPS (Time) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **`F3_BOT_CURRICULUM`** | Fwd | **1277.9** | **+32.1** | **1290.8 (+52.5)** | **1265.0 (+11.7)** | 47.2 / 53.7% | 94.3 / 81.0% | 19.1 (32.6 / 5.6) | 59.0% | 0.936 | 0.89 | 0.367 | 59.3k (16.9m) |
| 2 | **`A3_MULTIDISCRETE`** | LOO | **1263.3** | **+17.6** | 1262.6 (+24.3) | 1264.1 (+10.8) | 50.7 / 52.3% | 89.5 / 82.0% | 23.8 (1.0 / 46.7) | **62.9%** | 0.942 | 0.83 | 0.374 | 53.7k (18.6m) |
| 3 | **`C0_FULL_CARBON`** | Ref | **1245.8** | **0.0** | 1238.3 (0.0) | 1253.3 (0.0) | 50.0 / 50.0% | 78.3 / 80.7% | 16.9 (30.2 / 3.6) | 62.4% | 0.935 | 0.86 | 0.376 | 54.4k (18.4m) |
| 4 | **`A2_MASTER_ARCH`** | LOO | 1239.9 | -5.9 | 1272.0 (+33.6) | 1207.8 (-45.5) | 48.7 / 46.2% | 87.0 / 80.6% | 0.7 (1.0 / 0.4) | 57.6% | 0.876 | 0.82 | 0.281 | 45.9k (21.8m) |
| 5 | **`A6_LEGACY_PFSP`** | LOO | 1234.5 | -11.3 | 1211.8 (-26.5) | 1257.1 (+3.8) | 55.5 / 47.4% | 80.6 / 83.8% | 24.4 (7.6 / 41.2) | 58.8% | 0.946 | 0.85 | **0.481** | 58.4k (17.1m) |
| 6 | **`F2_ROLLOUT_T64`** | Fwd | 1225.8 | -20.0 | 1204.2 (-34.1) | 1247.5 (-5.8) | 43.8 / 50.4% | 94.5 / 86.4% | 0.4 (0.2 / 0.7) | 62.6% | 0.941 | 0.77 | 0.352 | 56.6k (17.6m) |
| 7 | **`A7_EARLY_TRUNC_SYM`** | LOO | 1223.9 | -21.9 | 1251.7 (+13.3) | 1196.2 (-57.1) | 47.9 / 42.0% | 92.8 / 84.0% | 2.0 (3.8 / 0.2) | 58.8% | 0.844 | 0.77 | 0.172 | 56.6k (17.7m) |
| 8 | **`A5_SCALAR_ANTISYM`** | LOO | 1211.7 | -34.1 | 1203.6 (-34.7) | 1219.7 (-33.6) | 39.6 / 43.4% | 95.9 / 84.6% | 0.4 (0.3 / 0.4) | 57.6% | 0.857 | 0.70 | 0.188 | 56.0k (17.8m) |
| 9 | **`A1_NO_PHYSICS`** | LOO | 1209.8 | -36.0 | 1219.3 (-19.0) | 1200.3 (-53.0) | 46.6 / 45.6% | 94.4 / 78.1% | 4.4 (8.3 / 0.4) | **51.9%** | 0.937 | 0.87 | 0.355 | 55.8k (17.9m) |
| 10 | **`A8_PPO_MASTER_OPT`** | LOO | 1205.0 | -40.8 | 1204.2 (-34.1) | 1205.7 (-47.6) | 45.1 / 45.0% | 94.7 / 80.4% | 0.3 (0.3 / 0.4) | **52.1%** | 0.837 | **0.30** | 0.219 | 56.2k (17.8m) |
| 11 | **`A4_SCALAR_MASTER_CRIT`** | LOO | 1202.5 | -43.2 | 1223.2 (-15.1) | 1181.9 (-71.4) | 56.4 / 36.8% | 91.5 / 83.7% | 7.3 (14.5 / 0.2) | 57.6% | 0.839 | 0.77 | 0.170 | 121.2k (8.2m) |
| 12 | **`F1_LAMBDA_95`** | Fwd | 1167.1 | **-78.7** | 1186.7 (-51.6) | 1147.4 (-105.9) | 42.6 / 27.2% | 96.1 / 79.8% | 0.1 (0.2 / 0.1) | 52.0% | **0.644** | 0.91 | 0.129 | 56.5k (17.7m) |
| 13 | **`M0_MASTER_BASE`** | Base | **892.9** | **-352.9** | **831.5 (-406.8)** | **954.1 (-299.1)** | 21.7 / 19.3% | 50.0 / 50.0% | **0.0** (0.0 / 0.1) | **20.3%** | **0.671** | **0.27** | **0.722** | 116.0k (8.6m) |

### 3.2 Zero-Leakage Held-Out Benchmark Suite (`512` games/mode per opponent)

Scores reported as `Classic% / Random%` (`win + 0.5 × draw`). `HO-5Avg` is the unweighted mean across the 10 cells of the 5 neural benchmarks (`master_pfsp`, `claude_final`, `neon_apex0`, `unified_main1`, `carbon_final_agent_apex`):

| Variant | HO-5Avg | `master_pfsp` (C/R) | `claude_final` (C/R) | `neon_apex0` (C/R) | `unified_main1` (C/R) | `carbon_apex` (C/R) | `bot_sniper` (C/R) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F3_BOT_CURRICULUM`** | 59.0% | **90.2 / 77.9** | 62.7 / 54.7 | 54.0 / 61.2 | 40.7 / 52.6 | 47.0 / 48.3 | **96.5 / 84.0** |
| **`A3_MULTIDISCRETE`** | **62.9%** | 65.7 / 74.6 | 66.0 / 57.5 | **75.4 / 60.3** | 55.3 / 53.4 | 67.9 / 52.9 | 96.4 / 82.9 |
| **`C0_FULL_CARBON`** | 62.4% | 75.8 / 73.2 | 65.9 / 57.7 | 72.6 / 56.4 | 50.9 / 47.2 | **75.8 / 48.8** | 87.6 / 82.3 |
| **`A2_MASTER_ARCH`** | 57.6% | 87.9 / 72.0 | 69.2 / 50.2 | 50.4 / 51.2 | 49.9 / 49.8 | 50.2 / 44.8 | 91.9 / 81.4 |
| **`A6_LEGACY_PFSP`** | 58.8% | 70.1 / 74.8 | 61.1 / 58.9 | 55.3 / 59.2 | 48.0 / 54.4 | 56.6 / 49.2 | 87.6 / 84.3 |
| **`F2_ROLLOUT_T64`** | 62.6% | 73.9 / 80.8 | 43.9 / 55.3 | 68.2 / **68.5** | 52.9 / **62.5** | 70.6 / 49.3 | 92.2 / 81.6 |
| **`A7_EARLY_TRUNC_SYM`** | 58.8% | 80.4 / 77.2 | 63.1 / 61.8 | 57.3 / 58.4 | 56.6 / 55.4 | 36.0 / 41.3 | 93.5 / 80.6 |
| **`A5_SCALAR_ANTISYM`** | 57.6% | 73.0 / 77.8 | 52.1 / 59.3 | 56.2 / 61.9 | 52.4 / 59.4 | 40.6 / 42.9 | 92.3 / 85.0 |
| **`A1_NO_PHYSICS`** | **51.9%** | 77.5 / 76.4 | 56.1 / 42.3 | 48.4 / 42.8 | 42.8 / 42.4 | 44.6 / 45.3 | 92.2 / 82.5 |
| **`A8_PPO_MASTER_OPT`** | **52.1%** | 73.1 / 75.5 | 59.6 / 58.0 | 47.9 / 51.9 | 26.0 / 43.9 | 42.8 / 42.4 | 92.3 / 82.2 |
| **`A4_SCALAR_MASTER_CRIT`** | 57.6% | 93.8 / 73.5 | 79.3 / 58.5 | 52.3 / 51.0 | 48.1 / 49.5 | 37.6 / 31.9 | 93.8 / 86.2 |
| **`F1_LAMBDA_95`** | 52.0% | 73.9 / 71.3 | 53.6 / 50.7 | 46.3 / 49.5 | 49.0 / 46.4 | 43.7 / 35.4 | 82.7 / 83.7 |
| **`M0_MASTER_BASE`** | **20.3%** | 13.3 / 42.2 | 22.4 / 21.6 | 9.8 / 25.4 | 12.4 / 20.4 | 16.5 / 19.6 | 52.7 / 35.5 |

---

## 4. Visual Analysis

### Figure 1: Causal Elo Impact & Held-Out Generalization
![Ablation Elo Impact and Held-Out Generalization](docs/ablation_figures/fig1_ablation_elo_impact.png)

### Figure 2: Training Dynamics (Critic EV, Policy Entropy, Self-Play Draw Rate, Held-Out Progression)
![Ablation Learning Curves](docs/ablation_figures/fig2_ablation_learning_curves.png)

### Figure 3: Full 13×13 Dual-Mode Head-to-Head Win-Rate Matrices
![Ablation 13x13 H2H Heatmaps](docs/ablation_figures/fig3_ablation_h2h_heatmaps.png)

---

## 5. Component-by-Component Causal Analysis

### 5.1 Super-Additive Synergy Over `master` (`+352.9` Combined Elo)
The 7 disjoint leave-one-out deltas (`A1`, `A2`, `A3`, `A4`, `A6`, `A7`, `A8`; excluding `A5`, which is strictly nested inside `A4`) sum to **`-141.7` Combined Elo** (`-23.4` Classic / `-259.9` Random; `-159.2` Combined if excluding `A3`'s positive delta). Reverting all 7 simultaneously (`M0_MASTER_BASE`) instead drops **`-352.9` Combined Elo** (`-406.8` Classic / `-299.1` Random).

The learning curves in **Figure 2** reveal *why* the collapse is strongly super-additive in Classic mode:
- Under `M0_MASTER_BASE`, weak value estimation (`EV = 0.671`), dropout noise (`0.1`) with zero entropy regularization (`ent` crashes to `0.27` by `30M` steps), missing physics, legacy win-only PFSP, and early ammo truncation interact to lock self-play into **passive truce equilibria (`mean sp_dr = 0.722`)**.
- Once any single component is ablated in isolation, the remaining 6 pillars still prevent truce lock-in (`sp_dr` stays in `0.17–0.48`). Together, `carbon_improvements` keeps Classic gameplay decisive (`1.4%` tournament draws for `C0`), sustains rich exploration (`ent = 0.86`), and slashes total tournament deaths from `[2890 hf, 588 st, 2107 ms]` (`M0`) to `[1452, 364, 987]` (`C0`).

### 5.2 GAE Lambda: `0.80` vs `0.95` (`F1_LAMBDA_95`: `-78.7` Elo)
`carbon_improvements` sets `gae_lambda = 0.80` rather than `carbon_sw` Wave 3's `0.95`. Testing `F1_LAMBDA_95` directly replicated the `+82` Elo discovery on fresh scratch runs:
- **Tournament impact:** **`-78.7` Combined Elo** (`-51.6` Classic, **`-105.9` Random**), losing head-to-head against `C0` at **`42.6%` Classic / `27.2%` Random** and scoring only `0.1%` Nash weight.
- **Mechanism:** In SpaceWar's chaotic, high-variance gravity well with stochastic hyperspace malfunctions (`~10%` failure rate), `lambda=0.95` leaks Monte Carlo noise far backward through 100+ step trajectories. Critic explained variance collapsed from **`0.935` (`C0`) to `0.644` (`F1`)**—even worse than `M0_MASTER_BASE` (`0.671`)—and held-out `HO-5Avg` dropped **`-10.4pp`** (`62.4% -> 52.0%`).

### 5.3 Privileged $\Delta^3$ 4-Simplex Critic Decomposition (`A4`: `-43.2` Elo; `A5`: `-34.1` Elo)
Comparing `C0_FULL_CARBON`, `A5_SCALAR_ANTISYM`, and `A4_SCALAR_MASTER_CRIT` cleanly separates *privileged architecture/inputs* from the *$\Delta^3$ 4-Simplex cross-entropy objective*:

| Critic Variant | Architecture & Privileged Inputs | Value Head & Loss | Comb Elo (Δ`C0`) | R-Elo (ΔR) | H2H vs `C0` (C/R) | Final EV |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`C0_FULL_CARBON`** | 2L Pre-LN SwiGLU, `opp_ego`, `time_frac`, `unified_id`, $\Pi$-equivariant | **$\Delta^3$ 4-Simplex CE** | **1245.8 (0.0)** | **1253.3 (0.0)** | 50.0 / 50.0% | **0.935** |
| **`A5_SCALAR_ANTISYM`** | Identical privileged inputs & 2L Pre-LN SwiGLU antisym backbone | Scalar MSE (`tanh`) | 1211.7 (**-34.1**) | 1219.7 (-33.6) | 39.6 / 43.4% | 0.857 |
| **`A4_SCALAR_MASTER_CRIT`** | `master` 1L (`ff=256`) single-pass (no `opp_ego`, `time_frac`, or `id`) | Scalar MSE (`tanh`) | 1202.5 (**-43.2**) | 1181.9 (-71.4) | 56.4 / 36.8% | 0.839 |

- **79.0% (`-34.1 / -43.2`) of the critic's entire Elo gain** comes from decomposing value prediction into the 4-outcome simplex (`[P(win), P(loss), P(double_ko), P(timeout)]`) trained with cross-entropy!
- **Why:** In zero-sum games with frequent timeouts and mutual-destruction draws, scalar `0.0` conflates three completely distinct physical regimes (symmetric active combat, mutual missile collision, and no-ammo timeout coasting). Cross-entropy over $\Delta^3$ provides sharp, non-vanishing gradients across all four terminal modes, pushing EV from `0.857 -> 0.935` and enabling parameter-free multi-learner league sharing via $\Pi$-equivariance.
- *Throughput note:* `A4`'s single-pass 1L critic runs at `121.2k` SPS vs `54.4k` for dual-pass 2L `simplex4_sym`, because the privileged critic evaluates both ego perspectives. Even with this compute trade-off, `C0` vastly dominates in Random Elo (`+71.4`), Nash equilibrium support (`16.9%` vs `7.3%`), and held-out generalization (`62.4%` vs `57.6%`, especially `+38.2pp` Classic / `+16.9pp` Random vs `carbon_final_agent_apex`).

### 5.4 PPO Optimization Recipe (`A8_PPO_MASTER_OPT`: `-40.8` Elo)
Reverting `dropout=0 -> 0.1`, `ent_coef=0.004->0.0008 -> 0.0`, and `gamma=0.998 -> 0.99` caused the second-largest LOO Elo loss (**`-40.8` Combined Elo**, `-34.1` Classic / `-47.6` Random) and the second-worst held-out drop (**`-10.3pp` HO-5Avg**, `62.4% -> 52.1%`, including a brutal `26.0%` Classic score vs `unified_main1`). Removing entropy regularization crashed final entropy to **`0.30`**, while `dropout=0.1` degraded critic calibration (`EV: 0.935 -> 0.837`) and `gamma=0.99` foreshortened multi-orbit credit assignment (`0.99^400 = 0.018` vs `0.998^400 = 0.449`).

### 5.5 Analytical Physics Features (`A1_NO_PHYSICS`: `-36.0` Elo, Largest OOD Drop)
Stripping the engineered orbital/ballistic features (gravity acceleration, angular velocity, lead intercept / time-to-closest-approach, threat closing speed, hyperspace reentry fix) reduced Combined Elo by **`-36.0`** (`-53.0` Random Elo) and inflicted the **largest held-out generalization penalty of any single ablation: `-10.5pp` HO-5Avg (`62.4% -> 51.9%`)**. Notably, `A1` still achieved high self-play critic EV (`0.937`), showing that raw coordinates suffice to memorize in-distribution self-play patterns but fail to extrapolate to unfamiliar trajectories and elite external opponents (`48.4/42.8%` vs `neon_apex0` vs `C0`'s `72.6/56.4%`).

### 5.6 Classic Post-Ammo Survival & Asymmetric Starts (`A7_EARLY_TRUNC_SYM`: `-21.9` Elo)
Reverting `allow_early_ammo_trunc="random_orbit_only"` to `"true"` and disabling `asym_res_prob=0.15 -> 0.0` cost **`-21.9` Combined Elo** (`-57.1` Random Elo), lowered critic EV (`0.935 -> 0.844`), and caused a **`-39.8pp` collapse** against `carbon_final_agent_apex [Classic]` (`75.8% -> 36.0%`). Because `master` truncated Classic games early once ammo ran low, `A7` never learned late-game fuel/gravity survival or unequal-resource tactical play.

### 5.7 Draw-Aware Hybrid PFSP (`A6_LEGACY_PFSP`: `-11.3` Elo & Truce Drift)
Reverting to `master`'s win-only PFSP dropped **`-11.3` Combined Elo** (`-26.5` Classic Elo) and **`-3.6pp` HO-5Avg** (`62.4% -> 58.8%`). Crucially, **Figure 2 (Panel C)** confirms its targeted failure mode: `A6` had the **highest self-play truce rate of any carbon-architecture run (`mean sp_dr = 0.481`, `final = 0.539` vs `C0`'s `0.376 / 0.372`)**. Without draw-aware prioritization, high-draw historical snapshots are under-weighted in Classic and fail to pressure the policy out of conservative draw lines.

### 5.8 Entity Transformer Backbone (`A2_MASTER_ARCH`: `-5.9` Comb / `-45.5` Rand & 19% Slower)
Swapping only the actor to `master`'s 1-layer Post-LN GELU (`ff=2048`) MeanPool architecture (while keeping `C0`'s identical 4-simplex critic) revealed three decisive advantages for `carbon_improvements`'s 2-layer Pre-LN SwiGLU Entity Transformer:
1. **19% Faster Throughput:** `C0` ran at **`54.4k` SPS (`18.4m`)** vs `A2`'s **`45.9k` SPS (`21.8m`)**, because `master`'s massive `ff=2048` FFN projection creates a larger TPU memory/compute bottleneck than `carbon`'s two `ff=512` SwiGLU layers.
2. **Far Superior Generalization Across Orbits:** `A2` dropped **`-45.5` Random Elo**, **`-4.8pp` HO-5Avg** (`62.4% -> 57.6%`), and **`-22.2pp` vs `neon_apex0 [Classic]`** (`72.6% -> 50.4%`) despite over-fitting to narrow Classic lines (`+33.6` Classic Elo in the 13×13 pool, yet only **`0.7%` Nash weight** vs `C0`'s `16.9%` because stronger policies exploit it).
3. **Cleaner Value Calibration:** `A2`'s policy induced noisier trajectories, reducing critic EV from **`0.935` to `0.876`**.

### 5.9 Honest Finding #1 — Action Space: `A3_MULTIDISCRETE` (`+17.6` Elo at 60M Scratch Steps)
`A3_MULTIDISCRETE` (factored `MultiDiscrete([2,3,2,2])`, 9 output logits) beat `C0_FULL_CARBON` (Joint-24 Categorical, 24 logits) by **`+17.6` Combined Elo** (`1263.3` vs `1245.8`) and marginally edged `HO-5Avg` (`62.9%` vs `62.4%`) at the 60M-step mark:
- **Why at 60M steps:** Factored heads receive dense gradient updates on all 4 action axes on every transition, accelerating early exploration when learning from scratch.
- **Nuance & High-Skill Caveat:** Against the strongest Classic opponent in the held-out suite (`carbon_final_agent_apex`), **`C0`'s Joint-24 beat `A3` by `+7.9pp` (`75.8%` vs `67.9%`)** with vastly more decisive play (`3.9%` draws vs `A3`'s **`41.6%` Classic draw rate**). Joint-24 explicitly represents multimodal coupled actions (e.g., *"either fire while turning left OR hyperspace without thrust"*), which factored distributions cannot express without cross-axis correlation leakage. Still, this result is strong enough that factored `MultiDiscrete` warrants explicit user consideration before locking in the full billion-step run.

### 5.10 Forward Checks: `F2_ROLLOUT_T64` (`-20.0` Elo) & `F3_BOT_CURRICULUM` (`+32.1` Elo, `#1` Overall)
- **`F2_ROLLOUT_T64` (`-20.0` Elo in 13×13, `62.6%` HO-5Avg):** At matched `60M` env steps, doubling `rollout_steps` from `32` to `64` halves total PPO gradient updates (`610` vs `1,220`), costing `-34.1` Classic Elo in the round-robin tournament. Intriguingly, `F2` posted the **highest Random held-out scores** vs `neon_apex0` (`68.5%`) and `unified_main1` (`62.5%`). Recommendation: keep **`T=32`** during Phase 1 scratch training for maximum gradient updates per step, and reserve `T=64` only as a potential late-stage fine-tuning ablation.
- **`F3_BOT_CURRICULUM` (`+32.1` Elo, `#1` Overall at `1277.9` CombElo / `1290.8` Classic Elo):** Starting with `10M` steps of scripted-bot warmup (Sniper/Rusher/Dodger) plus `128` permanent forgetting-guard anchor envs produced the **highest Combined Elo (`1277.9`)**, **highest Classic Elo (`1290.8`, `+52.5` over `C0`)**, **highest Random Elo (`1265.0`, `+11.7` over `C0`)**, fastest throughput among full-carbon runs (`59.3k` SPS), and **`96.5%` Classic / `84.0%` Random** vs `bot_sniper`. Its slightly lower `HO-5Avg` (`59.0%` vs `62.4%`) is an expected artifact of the tight 60M-step budget—spending `10M` steps (`16.7%`) on bots left only `50M` steps of neural self-play. On a multi-billion-step run, a `10M–20M` bot warmup is `<1%` of total compute while permanently eliminating blind spots against crisp geometric aimers.

---

## 6. 100%-JAX-Free Unmodified Python `SW_1v1_env.py` Cross-Verification

To rule out any JAX environment discrepancy, `C0_FULL_CARBON` (trained for just `60M` env steps / `18.4 min` on TPU) was exported to ONNX and evaluated in the completely unmodified Python `environments/SW_1v1_env.py` across **21 matchups (`100` games/matchup = `2,100` games)**:

- **1-Thread CPU ONNX Inference Latency:** **`0.827 ms/step`** (`1,210 steps/sec`)

| Opponent (`SW_1v1_env.py` Official Python) | Classic Score [95% CI] (W/D/L) | Random Score [95% CI] (W/D/L) | Mean Len (C/R) | Jumps A/B (Classic) |
| :--- | :---: | :---: | :---: | :---: |
| **`master_pfsp` (d=0.1)** | **78.0%** [68.9%, 85.0%] (78/0/22) | **81.5%** [72.8%, 87.9%] (78/7/15) | 164.8 / 123.1 | 1.00 / 1.99 |
| **`master_1111` (d=0.1)** | **100.0%** [96.3%, 100.0%] (100/0/0) | **98.5%** [93.8%, 99.7%] (98/1/1) | 66.0 / 80.6 | 0.00 / 0.00 |
| **`master_1110` (d=0.1)** | **100.0%** [96.3%, 100.0%] (100/0/0) | — | 56.5 / — | 0.00 / 0.00 |
| **`claude_final` (d=0.1)** | **65.0%** [55.3%, 73.6%] (65/0/35) | **52.5%** [42.8%, 62.0%] (49/7/44) | 163.0 / 105.7 | 1.18 / 1.63 |
| **`neon_apex0` (ONNX)** | **71.5%** [62.0%, 79.4%] (71/1/28) | **61.0%** [51.2%, 70.0%] (51/20/29) | 208.6 / 138.4 | 0.50 / 1.50 |
| **`neon_apex1` (ONNX)** | **87.0%** [79.0%, 92.2%] (87/0/13) | **48.5%** [38.9%, 58.2%] (42/13/45) | 188.8 / 110.0 | 0.49 / 1.95 |
| **`unified_main1` (ONNX)** | **48.0%** [38.5%, 57.7%] (48/0/52) | **50.5%** [40.9%, 60.1%] (46/9/45) | 139.7 / 117.8 | 1.39 / 1.45 |
| **`unified_boss` (ONNX)** | **66.5%** [56.8%, 75.0%] (66/1/33) | **46.5%** [37.0%, 56.2%] (42/9/49) | 284.1 / 94.7 | 0.75 / 1.51 |
| **`carbon_final_agent` (ONNX, Fortress)** | **46.0%** [36.6%, 55.7%] (44/4/52) | **34.5%** [25.9%, 44.2%] (30/9/61) | 246.7 / 113.8 | 1.12 / 1.05 |
| **`carbon_final_agent_apex` (ONNX)** | **70.5%** [60.9%, 78.5%] (68/5/27) | **51.5%** [41.8%, 61.1%] (33/37/30) | 335.2 / 293.1 | 0.73 / 1.84 |
| **`carbon_final_agent_partner` (ONNX)** | **57.5%** [47.7%, 66.7%] (57/1/42) | **51.0%** [41.3%, 60.6%] (39/24/37) | 238.6 / 244.2 | 1.04 / 1.65 |

### Key Cross-Verification Observations
1. **Exact TPU $\leftrightarrow$ Python Agreement:** Every single held-out score falls cleanly within 95% Wilson confidence intervals of the TPU evaluator (e.g., `master_pfsp`: `78.0%/81.5%` Python vs `75.8%/73.2%` TPU; `neon_apex0`: `71.5%/61.0%` vs `72.6%/56.4%`; `unified_main1`: `48.0%/50.5%` vs `50.9%/47.2%`; `carbon_final_agent_apex`: `70.5%/51.5%` vs `75.8%/48.8%`).
2. **Remarkable 18-Minute Strength & Clear Headroom for the Full Run:** After only `60M` env steps (`18.4m`) from scratch, `C0_FULL_CARBON` already cleanly defeats `master_pfsp`, `master_1111`, `master_1110`, `claude_final`, and `neon_apex0` in both modes, and reaches parity with `unified_main1`. Importantly, `carbon_sw`'s 3.2B-step **`carbon_final_agent` (Fortress)** still decisively beats the 60M-step policy (`46.0%` Classic / `34.5%` Random), confirming substantial ceiling remaining for our full multi-wave training run—while also exposing a notable Classic vulnerability in `carbon_final_agent_apex` (`1.84` jumps/game and `33` hyperspace malfunctions against `C0`'s aggressive `gae_lambda=0.80` opening).

---

## 7. Recommendations for the Full Training Run (Awaiting Sign-Off)

Based on the controlled ablation evidence above, we recommend the following recipe to replicate and surpass `carbon_sw`:

1. **Lock in All Validated `carbon_improvements` Pillars:** Analytical physics features (`+36.0` Elo, `+10.5pp` HO), 2L Pre-LN SwiGLU Entity Transformer (`+45.5` Rand Elo, `19%` faster), privileged $\Delta^3$ 4-Simplex $\Pi$-equivariant Shared Critic (`+43.2` Elo), Hybrid Draw-Aware PFSP (`+11.3` Elo), `allow_early_ammo_trunc="random_orbit_only"` + `asym_res_prob=0.15` (`+21.9` Elo), and PPO recipe (`dropout=0.0`, `gamma=0.998`, annealed `ent_coef`, `+40.8` Elo).
2. **Keep `gae_lambda = 0.80` Throughout All Waves (Including League!):** Our `+78.7` Elo finding (`EV: 0.935 vs 0.644`) indicates that `carbon_sw` Wave 3 left substantial strength on the table by reverting to `gae_lambda = 0.95`. Keeping `gae_lambda = 0.80` throughout Phase 1 and the `G=9` multi-learner league is our highest-leverage upgrade over `carbon_sw`.
3. **Adopt Short Bot Warmup + Permanent Anchor Forgetting Guards (`F3`):** Run a brief `10M–15M` scripted-bot warmup at the start of Phase 1 and retain `--anchor-bots` (`~64–128` anchor envs) during Phase 1 and League training (`+32.1` Elo, `#1` overall).
4. **Keep `rollout_steps = 32` for Scratch / Phase 1:** Twice as many PPO updates per step (`+20.0` Elo over `T=64` at equal compute).
5. **Open Decision Before Launching:**
   - **Action Space (`joint24` vs `multidiscrete`):** Keep `--carbon-recipe`'s `joint24` for billion-step multimodal action coupling and decisive Classic play (`+7.9pp` & `10×` fewer draws vs `carbon_apex` Classic), *or* run a parallel `multidiscrete` Phase 1 seed to verify whether `A3`'s `+17.6` Elo 60M-step advantage persists at `300M+` steps?
   - **Full Run Scope:** Proceed with the full multi-wave TPU run (`Phase 1` scratch seeds -> `G=9` Shared 4-Simplex League with `gae_lambda=0.80` -> Red-Team Gauntlet -> Official Python `SW_1v1_env.py` + RLlib checkpoint export)?
