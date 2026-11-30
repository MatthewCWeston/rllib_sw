# SpaceWar! Autonomous RL Research & Engineering Report (`rllib_sw`)

> **Session Summary**: 21.82 hours autonomous TPU v5e-1 execution | **1.741 billion** environment steps across **23 experiments** | **704,512** TPU tournament games + **14,000** 100%-JAX-free games on unmodified [SW_1v1_env.py](file:///content/rllib_sw/environments/SW_1v1_env.py) | **91.2%** mean TPU duty cycle | **0 OOM kills** | **0 edits** to `environments/` or `checkpoints_release/`.

---

## Executive Summary

We audited [MatthewCWeston/rllib_sw](file:///content/rllib_sw), built a bit-faithful JAX/TPU training and evaluation stack with continuous autonomous monitoring, systematically ablated every modeling and optimization bottleneck, trained a 589M-step Precision AlphaStar League followed by Adversarial Red-Team Auditing and an Apex Mini-League Synthesis (`league_v3_apex`), and independently verified the exported final champions on the exact unmodified Python [SW_1v1_env.py](file:///content/rllib_sw/environments/SW_1v1_env.py).

> [!IMPORTANT]
> **Headline Result**: Our #1 Champion **`apex_main0`** ([final_agent/](file:///content/sw_workspace/final_agent/metadata.json)) achieves **1370.1 Avg Elo (+242.3 Elo over the author's 320M-step `checkpoints_release/pfsp`)** across a 518,144-game 23-agent Grand Final Tournament, holds the **highest worst-case head-to-head score (48.9%)** across all 22 opponents (beating all 5 specialized Red-Team exploiters), and scores **91.15% (909W–5D–86L, 10.6:1 win-loss ratio)** against `pfsp` on Classic Start, **98.40%** against `1111`, and **99.55%** against `1110` in **100%-JAX-free unmodified Python evaluation**. Its complementary #1 Nash partner **`apex_main1`** ([final_agent_fortress/](file:///content/sw_workspace/final_agent_fortress/metadata.json), **1368.3 Elo**, **30.1% Nash weight**) slashes 45M scratch adversarial exploitability from **97.1% Classic / 59.8% Random (`pfsp`)** down to **32.7% Classic / 26.7% Random (29.7% combined)** — well below 50% Nash parity on both modes. Both export to **3.07 MB ONNX** running at **0.681 ms/step (1,468 steps/sec on 1 CPU thread)** — faster than the author's smaller PyTorch `pfsp` (`0.693 ms/step`).

| Final Deliverable | Grand Final Elo (C / R) | Combined Nash Wt | Worst H2H (22 opps) | 45M Scratch Exploitability (C / R / Comb) | Unmodified Python `SW_1v1_env.py` vs `pfsp` (C / R, 1,000g each) |
|---|---:|---:|---:|---:|---:|
| **`apex_main0`** ([final_agent/](file:///content/sw_workspace/final_agent/metadata.json)) | **1370.1** (**1376.2** / **1364.0**) | 20.9% | **48.9%** | 59.5% / 36.2% (47.9%) | **91.15%** / **71.05%** (`74.65%` greedy) |
| **`apex_main1` Fortress** ([final_agent_fortress/](file:///content/sw_workspace/final_agent_fortress/metadata.json)) | **1368.3** (1375.0 / 1361.6) | **30.1%** | 47.0% | **32.7%** / **26.7%** (**29.7%**) | **90.55%** / **70.60%** |
| *Author's Held-Out `pfsp`* (`checkpoints_release/pfsp`) | 1127.8 (1083.7 / 1171.9) | 0.0% | 15.9% | 97.1% / 59.8% (78.4%) | 50.00% / 50.00% |

---

## 1. Root-Cause Audit of `rllib_sw`

Manual inspection of `rllib_sw` (full initial audit in [audit_and_plan.md](file://../eval/plots/audit_and_plan.md)) uncovered seven high-impact bugs and invalidated assumptions left behind during iterative manual development:

1. **Hidden RLlib Default `num_epochs=30`**: `run_training.py` did not override RLlib's default `num_epochs=30` (`kl_coeff=0.2`), causing massive off-policy staleness, clip saturation, and premature entropy collapse. Fixing PPO (`epochs=3`, `clip=0.2 -> 0.15`, exact GAE) on the **author's exact architecture** (`ab1_orig_fixed_ppo`) beat the author's 320M-step `pfsp` by **+72.6 Elo in just 60M steps** (5.3× fewer frames).
2. **Myopic Credit Assignment (`lambda_=0.8`)**: A 5-step effective GAE horizon cannot credit a missile launch whose flight time averages **19.2 decision steps** (~96 physics ticks). Raising `gamma=0.995`, `lambda_=0.95` restored long-range orbital & missile credit assignment.
3. **Drifting `ObsNorm` & Asymmetric Surgery**: Running mean/variance normalization inside `AttentionEncoder` drifted during league play and broke warm-starting across curriculum stages. Replacing it with fixed, bounded physics-scale normalization eliminated drift permanently.
4. **Mean-Pooling Token Dilution**: The original 1-layer Transformer mean-pooled `self`, `opponent`, and up to 64 missiles into a single 128-d vector — diluting critical `self`/`opponent` kinematics whenever multiple missiles entered flight. Replacing it with an **entity-preserving 6-slot readout** (`[h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]`) preserved dedicated ship and threat channels.
5. **Factorized MultiDiscrete Action Space (`[2, 3, 2, 2]`)**: SpaceWar! maneuvers strongly couple thrust, rotation, firing, and hyperspace (e.g., *thrust+turn-left+shoot* vs *coast+turn-right+hyperspace*). A factorized head cannot represent correlated joint maneuvers; switching to exact **Joint-24 Categorical** over all $2 \times 3 \times 2 \times 2 = 24$ combinations added **+95.5 Elo** (`ab3` vs `ab2`).
6. **Missing Explicit Ballistic/Orbital Physics Features**: Computing invariant Newtonian/Keplerian kinematics (specific orbital energy, angular momentum, radial/tangential velocity, gravity-compensated lead-aim vector, and per-missile time-to-closest-point-of-approach `t_cpa` & `d_cpa`) **strictly inside the neural network forward pass** (requiring zero environment changes) delivered **+205 Elo** (`ab3` vs `ab4`).
7. **Draw-Blind PFSP & Classic-Start Overfitting**: `SW_1v1_env` spawns identically on Classic Start (`random_orbit_prob=0.0`), causing pure self-play and static-pool PFSP agents to memorize narrow deterministic openings — verified in Phase 3 when a 35M scratch Red-Team exploiter crushed `checkpoints_release/pfsp` **97.1% (98.4% peak)** on Classic Start.

---

## 2. Exact JAX/TPU Engine & Compute-Optimal Architecture

### Verified Numerical Parity & TPU Optimization
- **Exact JAX Physics Port** ([spacewar_jax.py](file:///content/sw_workspace/env/spacewar_jax.py)) & **Exact Release Model Port** ([original_arch_jax.py](file:///content/sw_workspace/models/original_arch_jax.py)): Verified step-for-step against unmodified [SW_1v1_env.py](file:///content/rllib_sw/environments/SW_1v1_env.py) and PyTorch `pfsp` (`max_obs_err = 6.19e-6`, `max_logit_err = 4.29e-4`; 309k env steps/sec raw rollout throughput).
- **TPU v5e-1 Short-Sequence Attention Optimization**: Native MXU attention padded length-18 sequences to 128×128 tiles, consuming 15 GiB HBM at ~3k sps. Implementing exact FP32 VPU `_short_seq_attn` with native BF16 Dense layers boosted training throughput **6.3×** to **20–22k sps** (and **47–49k sps** for Red-Team exploiters) while slashing HBM usage to **3.80 GiB median / 15.75 GiB** (visible as the early drop in Figure 4).

### Phase 1 & 1B Controlled Ablations (93,184-Game Round-Robin Tournament)

![Phase 1 Controlled Ablations and Phase 2 League Progression](../eval/plots/fig1_ablation_and_league_curves.png)

Every architectural hypothesis was isolated under identical 60M-step budgets and evaluated in a 14-agent × 512-game/pair Round-Robin Tournament ([phase1_tournament.json](file:///content/sw_workspace/eval/phase1_tournament.json)):

| Rank | Experiment | Key Factor Tested | Avg Elo | Classic Elo | Random Elo | Key Empirical Conclusion |
|---:|---|---|---:|---:|---:|---|
| 1 | **`ab3_entity_v2_joint24`** | 2L EntityV2 + Physics + **Joint-24** | **1343.2** | 1357.1 | **1329.2** | **+171 Elo** over 320M `pfsp` in 60M steps (`70.4%` Classic Nash) |
| 2 | `ab6_sp_stage2` | 2-stage Single-Player Curriculum (40M) | 1333.3 | **1361.7** | 1304.9 | Strong specialist, useful league seed |
| 3 | **`ab8_v2_j24_fixed_scalar`** | **Scalar Antisymmetric Critic** | **1320.3** | 1317.9 | 1322.6 | **+64.0 Elo** over HL-Gauss (`ab7`); adopted for all League runs |
| 4 | `ab5_entity_v2_gru_j24` | 16-step BPTT GRU Memory | 1298.1 | 1285.3 | 1310.9 | Feedforward `ab3` outperformed GRU by **+45.1 Elo** & faster |
| 5 | `ab6_sp_warmstart_1v1` | SP Warm-Start → 1v1 Self-Play | 1295.8 | 1305.6 | 1286.0 | Diverse counter-style for league seeding |
| 6 | `ab7_v2_j24_fixed_hl` | HL-Gauss Distributional Critic | 1256.3 | 1260.1 | 1252.5 | Inferior to Scalar Antisymmetric Critic (-64.0 Elo) |
| 7 | `ab2_entity_v2_md` | MultiDiscrete Action Head | 1247.7 | 1247.2 | 1248.2 | Joint-24 (`ab3`) gave **+95.5 Elo** |
| 8 | `ab1_orig_fixed_ppo` | Author's Exact Arch + Fixed PPO/Norm | 1220.9 | 1238.3 | 1203.4 | Fixing PPO/norm alone beat 320M `pfsp` by **+48.5 Elo** |
| 9–10 | `pfsp_greedy` / `pfsp` | Held-Out Author Release (320M) | 1174.0 / 1172.4 | 1156.1 / 1147.8 | 1191.8 / 1197.1 | Strictly held-out benchmark |
| 11 | `ab4_entity_v2_nophys` | Ablated Physics Features | 1138.4 | 1146.2 | 1130.7 | In-model physics features are worth **+205 Elo** |
| — | `ab9_v2_j24_wide` | 3L `d=192` Wider Transformer | *Stopped @11.5M* | — | — | 2.4× slower (`8.5k` vs `20.5k sps`), noisy KL (`0.031`); **2L `d=128` compute-optimal** |

**Compute-Optimal Architecture (`entity_v2`, 747,672 actor params)**: 2-layer Pre-LN Transformer (`d_model=128`, `num_heads=4`, `ff_dim=512`, `head_hidden=256`), in-model Keplerian + lead-aim + missile CPA features, 6-slot entity-preserving readout, Joint-24 Categorical actor head, feedforward stateless, **Scalar Antisymmetric Privileged Critic** (with separate `emb_self_id`/`emb_opp_id` tables to preserve exact zero-sum antisymmetry $V(s, o) = -V(o, s)$).

---

## 3. Phase 2 Precision AlphaStar League & Phase 3 Red-Team / Apex Synthesis

### Phase 2: Precision AlphaStar League (`league_v2` — 155 Rounds, 589.2M Env Steps)
- Early `league_v1` (stopped @r=36) revealed that standard scratch LR (`2e-4`) and entropy (`0.0025`) overheat converged elites (`kl=0.022`, `ent` rose `0.84 -> 1.14`).
- Pivoting to **`league_v2`** (`lr=8e-5 -> 1.2e-5`, `clip=0.15`, `ent_coef=0.0010 -> 0.00015`, 2 co-evolving Main Agents + live `main_exp` + live `league_exp`, 64-snapshot PFSP/Nash pool, 50/50 Classic+Random starts) drove smooth monotonic scaling over **589.2M env steps (~884M learner frames)** at `21.8k sps` and `3.90 GiB` HBM (Figure 1B).
- Held-out `pfsp` peaks reached **91.6% Classic**, **92.0% C-Greedy**, **80.3% Random Orbits**, and **93.0% vs `bot_sniper`**. In the 93,184-game Phase 2 Selection Tournament, `lg_main0_r155` won **25/26** head-to-head matchups (`+53.5 Elo` over `ab3`, `+253 Elo` over `pfsp`).

### Phase 3A–3C: Adversarial Red-Team Discovery — Live Exploiters vs. Static Hardening

![Adversarial Red-Team Exploitability Curves](../eval/plots/fig3_redteam_exploitability.png)

We trained fresh adversarial PPO exploiters ([redteam_exploiter.py](file:///content/sw_workspace/train/redteam_exploiter.py)) directly against frozen checkpoints (`47–49k sps`), yielding a striking scientific finding:

| Red-Team Audit Run | Frozen Target | Init / Mode | Steps | Final Exploit (C / R) | Peak Combined | Finding |
|---|---|---|---:|---:|---:|---|
| `rt_vs_release_pfsp` | Author's `pfsp` | Scratch, 50/50 | 35M | **97.9% / 58.9%** | **78.4%** (`98.4%` C max) | Author's `pfsp` is severely exploitable on Classic Start |
| `rt_vs_league_5050` | `lg_main0_r155` | Scratch, 50/50 | 45M | **35.4% / 24.8%** | **30.1%** | **-62.5% Classic / -48.3% combined exploitability drop!** |
| `rt_vs_league_classic` | `lg_main0_r155` | Warm (`main_1`), `ro=0` | 35M | 64.8% / 42.6% | 53.7% | Warm-master uncovered Classic opening counter |
| `rt_vs_league_rand` | `lg_main0_r155` | Warm (`main_1`), `ro=1` | 35M | 43.6% / 54.2% | 49.1% | Near-Nash equilibrium already reached on Random Orbits |
| `rt_vs_hardened_final` | Static `final_hardened` | Scratch, 50/50 | 45M | **80.1% / 23.7%** | 54.2% (`81.6%` C max) | **Critical**: Static hardening without live exploiters overfit Classic opening! |
| **`rt_vs_apex_5050`** | **`apex_main1`** | Scratch, 50/50 | 45M | **32.7% / 26.7%** | **33.3%** (`29.7%` end) | **Live Apex League repaired Classic overfitting (-48.9% vs Static Hardened!)** |
| `rt_vs_apex_classic` | `apex_main1` | Warm (`main_1`), `ro=0` | 35M | 66.4% / 42.3% | 54.5% | Classic specialist still loses on Random Orbits (`42.3%`) |
| **`rt_vs_apex_main0_5050`** | **`apex_main0`** | Scratch, 50/50 | 45M | **59.5% / 36.2%** | **47.9%** | Much stronger than `pfsp` (`78.4%`), complements `apex_main1` (`29.7%`) |

> [!TIP]
> **Key Lesson for Multi-Agent RL**: Static-pool hardening (`final_hardened`, trained for 75M steps against 70 frozen opponents including all 3 Phase 3A Red-Team exploiters) crushed all 70 static opponents (`pool_min=0.52`, `min_rt=0.549`) and achieved the lowest Random Orbit exploitability (**23.7%**), **yet collapsed to 81.6% Classic Start exploitability** because low entropy (`0.41`) + frozen opponents allowed deterministic opening overfitting. Launching **Phase 3D `league_v3_apex`** (25 rounds, 95.0M steps, co-evolving `lg_main0_r155` + `final_hardened` against **all 4 harvested Red-Team exploiters + LIVE `main_exp` & `league_exp`** with a maintained entropy floor) immediately repaired Classic exploitability from **81.6% → 32.7%** while pushing Elo to an all-time high (**1370.1**) and driving the live `main_exp` down to **45.9%** (`< 50%`!).

---

## 4. Phase 4A: Grand Final 518,144-Game Round-Robin Tournament

All **23 agents** spanning every phase of development, all 5 Red-Team exploiters, all held-out `checkpoints_release` models, and scripted bots competed in **1,024 games/pair × 2 modes = 518,144 total games** on TPU ([grand_final_tournament.json](file:///content/sw_workspace/eval/grand_final_tournament.json)):

![Grand Final Elo Leaderboard and Combined Pairwise Win-Rate Heatmap](../eval/plots/fig2_grand_final_elo_and_heatmap.png)

| Rank | Agent | Avg Elo | Classic Elo | Random Elo | Combined Nash Wt | Worst H2H (22 opps) | vs `pfsp` (C / R) | vs `1111` (C) | vs `bot_sniper` (C) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`apex_main0`** | **1370.1** | **1376.2** | **1364.0** | 20.9% | **48.9%** | **92.6% / 75.7%** | **98.4%** | **90.2%** |
| **2** | **`apex_main1`** | **1368.3** | 1375.0 | 1361.6 | **30.1%** | 47.0% | **90.7% / 75.5%** | 93.6% | 77.9% |
| **3** | **`apex_best`** | **1362.6** | 1368.1 | 1357.2 | 23.6% | 48.1% | 91.1% / 73.0% | 96.8% | 85.4% |
| 4 | `lg_main1_r155` | 1350.8 | 1347.3 | 1354.3 | 1.7% | 39.6% | 73.9% / 70.9% | 99.9% | 89.9% |
| 5 | `lg_main0_r155` | 1350.5 | 1346.1 | 1354.9 | 1.8% | 39.7% | 89.0% / 74.9% | 96.7% | 89.2% |
| 6 | `final_hardened` | 1349.1 | 1337.4 | 1360.8 | 13.7% | 47.8% | 78.8% / 75.1% | 96.3% | 67.3% |
| 7 | `lg_best_r110` | 1344.8 | 1337.5 | 1352.1 | 1.2% | 39.5% | 88.8% / 74.0% | 85.4% | 87.9% |
| 8 | `lg_r080` | 1343.3 | 1345.7 | 1340.9 | 1.2% | 44.5% | 88.8% / 73.7% | 97.2% | 69.7% |
| 9 | `rt_apex_classic` | 1333.1 | 1357.3 | 1308.9 | 4.1% | 41.4% | 83.3% / 70.7% | 91.9% | 86.8% |
| 10 | `lg_r040` | 1325.7 | 1326.6 | 1324.8 | 0.5% | 44.0% | 86.7% / 72.9% | 98.5% | 69.1% |
| 13 | `ab3_p1_champ` | 1305.8 | 1301.8 | 1309.9 | 0.2% | 41.0% | 84.9% / 71.7% | 83.6% | 87.5% |
| 14 | `ab1_orig_fixed` | 1200.4 | 1204.8 | 1195.9 | 0.1% | 24.4% | 66.9% / 52.2% | 75.4% | 81.4% |
| 16 | `pfsp_greedy` | 1132.3 | 1088.1 | 1176.4 | 0.0% | 16.4% | 53.2% / 50.0% | 61.5% | 61.8% |
| **17** | **`pfsp` (Held-Out)** | **1127.8** | **1083.7** | **1171.9** | **0.0%** | **15.9%** | **50.0% / 50.0%** | **60.6%** | **64.8%** |
| 19 | `bot_sniper` | 1077.7 | 1047.6 | 1107.8 | 0.0% | 15.1% | 35.2% / 39.3% | 72.8% | 50.0% |
| 20 | `1111` (Held-Out) | 972.5 | 971.3 | 973.8 | 0.0% | 4.2% | 39.4% / 21.8% | 50.0% | 27.2% |
| 22 | `1110` (Held-Out) | 880.5 | 864.1 | 896.8 | 0.0% | 3.4% | 44.0% / 24.7% | 1.5% | 78.4% |

- **Top-3 Phase 3D Sweep**: `apex_main0`, `apex_main1`, and `apex_best` capture **74.6% of total combined Nash weight** (reducing all Phase 2 agents to `<2%` each and all release models to `0.0%`).
- **Zero Weaknesses**: `apex_main0` defeats **all 5 Phase 2 milestones** AND **all 5 Red-Team exploiters** (`rt_classic_exp` 57.0% C / 61.3% R, `rt_rand_exp` 65.4% C / 54.4% R, `rt_hard_exp` 69.2% C / 76.6% R, `rt_apex_5050` 67.1% C / 73.2% R, `rt_apex_classic` 57.8% C / 59.5% R) on both Classic Start and Random Orbits.

---

## 5. Phase 4B: Official 14,000-Game 100%-JAX-Free Unmodified Python Verification

To eliminate any possibility of simulator divergence or export discrepancy, we evaluated our standalone ONNX exports directly inside the **exact unmodified** `/content/rllib_sw/environments/SW_1v1_env.py` (verified `git diff master..HEAD -- environments/ checkpoints_release/` = 0 lines) against the author's original PyTorch checkpoints using [run_official_python_eval.py](file:///content/sw_workspace/eval/run_official_python_eval.py) ([python_env_verification.json](file:///content/sw_workspace/eval/python_env_verification.json)):

- **Export Numerical Parity**:
  - `final_agent/` (`apex_main0`): `JAX(FP32) vs PyTorch(FP32) = 5.72e-6`, `PyTorch vs ONNX = 9.54e-6`, **`200/200` identical greedy actions** between `SpaceWarChampionPlayer (.pt)` and `SpaceWarOnnxPlayer (.onnx)` on live `SW_1v1_env` frames.
  - `final_agent_fortress/` (`apex_main1`): `JAX(FP32) vs PyTorch(FP32) = 1.50e-5`, `PyTorch vs ONNX = 9.54e-6`.
- **Single-Thread CPU Latency**: `apex_main0` ONNX (**3.07 MB**, `747,672` params) runs at **0.681 ms/step (1,468 steps/sec)** — faster than `checkpoints_release/pfsp` PyTorch (`0.693 ms/step`, `439,690` params).

| Agent vs Opponent (1,000 Games Each on Exact Unmodified `SW_1v1_env.py`) | Mode | Official Score | 95% Wilson CI | W / D / L | Mean Steps |
|---|---|---:|---:|---:|---:|
| **`apex_main0` ONNX vs `pfsp`** | Classic Start | **91.15%** | 89.23%–92.76% | **909 / 5 / 86** | 172.0 |
| **`apex_main0` ONNX vs `pfsp` (Greedy)** | Classic Start | **91.10%** | 89.17%–92.71% | **907 / 8 / 85** | 172.7 |
| **`apex_main0` (Greedy) vs `pfsp`** | Classic Start | **91.00%** | 89.07%–92.62% | **909 / 2 / 89** | 164.4 |
| **`apex_main0` ONNX vs `pfsp`** | Random Orbits | **71.05%** | 68.16%–73.78% | **648 / 125 / 227** | 118.2 |
| **`apex_main0` ONNX vs `pfsp` (Greedy)** | Random Orbits | **73.75%** | 70.94%–76.38% | **670 / 135 / 195** | 114.1 |
| **`apex_main0` (Greedy) vs `pfsp`** | Random Orbits | **74.65%** | 71.86%–77.25% | **678 / 137 / 185** | 114.1 |
| **`apex_main0` ONNX vs `1111`** | Classic / Random | **98.40% / 92.35%** | 97.4–99.0% / 90.5–93.8% | 983/2/15 & 907/33/60 | 77.6 / 92.0 |
| **`apex_main0` ONNX vs `1110`** | Classic / Random | **99.55% / 94.25%** | 98.9–99.8% / 92.6–95.5% | **994/3/3** & 933/19/48 | 62.8 / 95.3 |
| **`apex_main1` Fortress ONNX vs `pfsp`** | Classic / C-Greedy | **90.55% / 90.70%** | 88.6–92.2% / 88.7–92.4% | 902/7/91 & 903/8/89 | — |
| **`apex_main1` Fortress ONNX vs `pfsp` / `1111`** | Random / Classic | **70.60% / 95.05%** | 67.7–73.3% / 93.5–96.2% | 634/144/222 & 948/5/47 | — |

*(Note: On Random Orbits, `SW_1v1_env.py` produces ~12.5–14.4% star-collision draws; excluding draws, `apex_main0` achieves **74.1% stochastic / 78.6% greedy** decisive win rate against `pfsp` on Random Orbits and **91.4%** decisive win rate on Classic Start.)*

---

## 6. Autonomous Monitoring & Hardware Telemetry

![Full Session Hardware Telemetry](../eval/plots/fig4_resource_telemetry.png)

- **Autonomous Heartbeat & Telemetry**: Custom TPU-non-locking monitor ([usage_monitor.py](file:///content/sw_workspace/monitor/usage_monitor.py)) + 60-second background daemon ([telemetry_daemon.py](file:///content/sw_workspace/monitor/telemetry_daemon.py)) + 20-minute cron check-ins (65 heartbeats logged in [heartbeat_log.md](file:///content/sw_workspace/monitor/heartbeat_log.md)) autonomously detected and terminated suboptimal runs (`ab9_v2_j24_wide` @11.5M, `league_v1` @r=36) and diagnosed the Phase 3C static-hardening Classic exploitability spike, pivoting seamlessly into the winning Phase 3D Apex League.
- **Utilization**: Across **21.82 hours** (1,435 telemetry samples), average TPU v5e-1 duty cycle was **91.2%**, median HBM was **3.80 / 15.75 GiB**, peak host RAM was **23.18 / 47.05 GiB**, and cgroup OOM kills were **0**.

---

## 7. Drop-In Usage in `rllib_sw`

Both exported champions are 100% compatible with unmodified `SW_1v1_env` observation dicts and `MultiDiscrete([2, 3, 2, 2])` actions via [rllib_bridge.py](file:///content/sw_workspace/models/rllib_bridge.py):

```python
import sys
sys.path.insert(0, "/content/rllib_sw/sw_workspace")
from models.rllib_bridge import SpaceWarOnnxPlayer, SpaceWarChampionPlayer, SpaceWarNashEnsemblePlayer

# Option A (Recommended — Zero PyTorch dependency, 0.68 ms/step on 1 CPU thread):
# #1 Overall Champion (Elo 1370.1, 91.15% Classic vs pfsp, 48.9% worst-case H2H):
player = SpaceWarOnnxPlayer("/content/rllib_sw/sw_workspace/final_agent/actor.onnx", greedy=False)

# Option B (Lowest Exploitability Fortress — 29.7% scratch exploitability, #1 Nash weight 30.1%):
fortress = SpaceWarOnnxPlayer("/content/rllib_sw/sw_workspace/final_agent_fortress/actor.onnx", greedy=False)

# Option C (Game-Theoretic Nash Mixture — samples per episode from Top-2 Apex Nash partners):
nash_player = SpaceWarNashEnsemblePlayer(
    [
        "/content/rllib_sw/sw_workspace/final_agent/actor.onnx",
        "/content/rllib_sw/sw_workspace/final_agent_fortress/actor.onnx",
    ],
    weights=[0.41, 0.59],
    greedy=False,
)

# Standard unmodified SW_1v1_env loop:
obs, _ = env.reset()
player.reset()
action = player.act(obs[0])  # returns [thrust, turn, shoot, hyperspace]
```
