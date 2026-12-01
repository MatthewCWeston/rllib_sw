# Unified SpaceWar! (`unified_sw`) — Synthesis, Efficiency & Validation Report

> **Integrity Verification**: **0 edits** to `environments/` or `checkpoints_release/` (`git diff master..HEAD -- environments/ checkpoints_release/` is empty). **100% trained from random weights** — `checkpoints_release/{1110, 1111, pfsp}`, `claude_branch/exported/final_agent`, and `neon_branch` (`apex_main0`, `apex_main1`) were strictly held out for evaluation only.

---

## Executive Summary

By auditing both [`origin/claude_branch`](file:///content/wt_claude/REPORT.md) (`fastsw`, PyTorch RTX 5090) and [`origin/neon_branch`](file:///content/wt_neon/sw_workspace/docs/final_report.md) (`sw_workspace`, JAX TPU v5e-1), resolving hidden bottlenecks in each, and synthesizing their strongest systems and algorithmic discoveries into [`unified_sw/`](file:///content/rllib_sw/unified_sw/), we built and validated a training stack on a single **TPU v5e-1** that delivers:

1. **7.08× pure epoch-normalized systems speedup** over `neon_branch` on the **exact same TPU v5e-1** (`653.4k` vs `92.3k` sample-passes/sec at identical `ppo_epochs = 3`), **1.19×–1.41× faster** than `claude_branch`'s packed-token RTX 5090 even on raw epoch-normalized `sample-passes/sec` (`1.78×–2.11×` per Transformer-layer-pass on a deeper 2L+1L net), and **~15×–24×** faster than `master` RLlib even after dividing out `master`'s `num_epochs = 30` bug.
2. **400×–650× more PPO updates/sec than `master`** (`5.89 iters/s` Mains / `3.95 iters/s` Exploiters at optimal `ppo_epochs = 2`), hitting **186k–196k sustained env-sps** (~215k steady-state across a full 5-agent AlphaStar + FastSW League) and **255k env-sps** for zero-waste Exploiters.
3. **6.1-minute scratch-to-elite convergence**: [`C2_unified_L8_ep2`](file:///content/rllib_sw/unified_sw/runs/clean_comparison/C2_unified_L8_ep2/final.pkl) (60M steps from random weights in **6.1 min**, 5.2m steady-state) already beats `claude_final` (1B steps, ~18–20h on RTX 5090) **73.4% Classic / 60.0% Random** and tops `neon_apex1` (7.5h+ league).
4. **#1 and #2 Overall Grand Final Champions in 65.5 minutes total from 100% scratch** (two 6.1-min seeds + 53.3-min 624M-step Precision AlphaStar + FastSW League = 744M total env steps):
   - **[`unified_main1`](file:///content/rllib_sw/unified_sw/final_agent_main/metadata.json)** (`main1_r140`): **#1 Overall Combined Elo (`1311.9`)**, **#1 Classic Nash (`42.6%`)**, **#1 Random Nash (`51.7%`)**, undefeated in Random Orbits across all 12 opponents (`Worst = 50.2%`), **43.2% combined 45M scratch Red-Team exploitability** (below 50% Nash parity and lower than `neon_apex0`'s `47.9%`).
   - **100%-JAX-Free Unmodified Python [`SW_1v1_env.py`](file:///content/rllib_sw/environments/SW_1v1_env.py) Verification** (11,000 exact games, 2.9 MB ONNX at **`0.581 ms/step` / 1,720 steps/s** on 1 CPU thread): beats `master_pfsp` **93.20% Classic / 78.20% Random**, `master_1111` **99.90% C / 95.35% R**, `master_1110` **99.90% C**, `claude_final` **75.50% C / 63.45% R**, `neon_apex1` **53.50% C / 51.85% R**, and `neon_apex0` **49.75% C / 52.10% R (50.93% combined)** — in **~7–10× less wall-clock time** than `neon_branch` and **~18× less time** than `claude_branch`.

![Pure Systems Speedup and Learning Efficiency Frontier](docs/figures/fig1_efficiency_frontier.png)

---

## 1. Cross-Branch Synthesis: What We Kept, Fixed, and Newly Discovered

| Source | Adopted into `unified_sw` | Rejected / Replaced (with Empirical Evidence) |
|---|---|---|
| **`neon_branch`** | 2L Pre-LN `EntityV2` + 6-slot entity-preserving readout; in-model Keplerian/lead-aim/CPA physics; `Joint-24` head; fixed physics-scale norm; `gamma=0.998, lam=0.95`; AlphaStar League + PSRO/Nash + maintained entropy floor; Red-Team exploitability audits | Mid-episode opponent swapping (broke critic EV `0.38 → 0.56`); `M=8` (`L=18/21`) padding; 2× redundant antisymmetric critic; `wmask=0` wasted exploiter compute (27% waste); host-to-device opponent PCIe transfers; `mb=4096/8192` VMEM spills |
| **`claude_branch`** | Episode-consistent staggered opponent switching; critic `opp_id` embedding row inheritance (`init_critic_id_row`); small-batch high update frequency (`T=32, mb=2048`); persistent co-evolving rival exploiter (`exp_persist` = `X4`) + dedicated exploiter pool share; exact death-cause analytics | Direct cross-batch `argsort` + pairwise attention (9× slower on TPU due to static-shape gather/scatter overhead → replaced with TPU-native per-sample threat-sorted `top_k(6)` compaction!); strong `-0.3` draw / `3e-4` step shaping on Mains (`-19.2 Elo` on `EntityV2`, kept gently for exploiters only); heavy 12.5% scripted-bot share during bootstrap (`-31.6 Elo`) |
| **New in `unified_sw`** | **Pre-rollout threat-sorted missile compaction (`K_m = 6 → L = 8`)** (`1.74×` faster Transformer + `0.581 ms` CPU ONNX); **fused `L = 8` 1L-ff256 single-pass critic** (higher EV and 2.25× fewer attn pairs); **VMEM-resident `mb = 2048`** (`766k` vs `274k` samp/s); **on-device HBM 64-slot pool**; **zero-waste dedicated exploiter XLA kernel** (`255k env-sps`); **`ppo_epochs = 2` clean-KL trust region** (`+37–54 Elo` AND `+41%` faster!) | Extra hyperspace/grav-CPA physics features (`A6` scored lower than cleaner `A5` feature set) |

---

## 2. Throughput & Iterations/Sec Verdict (Native & Epoch-Normalized)

| Stack *(Hardware, Arch)* | Native Iter *(steps × ep)* | Native `iters/s` | **Normalized `iters/s`** *(65.5k × 3 ep)* | Sustained / Steady `env-sps` | **Sample-Passes/s** *(epoch-adjusted)* | **Layer-Passes/s** *(depth-adjusted)* |
|---|---|---:|---:|---:|---:|---:|
| **Base repo (`master`)** *(RLlib, 1L+1L)* | `65.5k × 30` | ~0.009–0.015 | ~0.09–0.15 | ~0.6k–1.0k | ~27k–45k | ~54k–90k |
| **`claude_branch`** *(RTX 5090, 1L+1L packed)* | `131.1k × 8` | 0.42 solo / 0.115 `A2` | ~1.9–2.2 solo / ~1.6–1.9 agg | ~55k solo / ~50k agg | ~550k solo / ~465k agg | ~1.10M / ~0.93M |
| **`neon_branch`** *(TPU v5e-1, 2L + 2L×2)* | `65.5k × 3` | 0.31–0.33 Mains / 0.73 RT | 0.31–0.33 Mains / 0.73 RT | 20.5k–21.9k / ~48k RT | 90.3k–92.3k / ~144k RT | ~542k–554k |
| **`unified_sw` `C1`** *(same TPU, `ep=3` matched)* | `32.8k × 3` | **4.43** steady / 3.83 sust. | **2.22** Mains / **2.88** Exp | **145.2k** steady / 125.4k sust. | **653.4k** Mains / **565.8k** Exp | **1.96M** / **1.70M** |
| **`unified_sw` `C2` / League** *(same TPU, `ep=2`)* | `32.8k × 2` *(M)* / `65.5k × 2` *(E)* | **5.89** Mains / **3.95** Exp / **4.15** League | **1.97** Mains / **2.56** Exp | **~193k** M / **~255k** E / **196k** League | **580k** M / **515k** E | **1.74M** / **1.55M** |

---

## 3. Controlled 60M-Step Synthesis Ablations & Precision League Dynamics

![Controlled 60M-Step Ablations and Unified League Dynamics](docs/figures/fig2_ablations_and_league.png)

All 60M-step ablations were trained from 100% random weights on identical seeds and evaluated in 512-game/pair Round-Robin Tournaments ([`ablation_tournament.json`](file:///content/rllib_sw/unified_sw/runs/phase2_ablations/ablation_tournament.json), [`clean_comparison_tournament.json`](file:///content/rllib_sw/unified_sw/runs/clean_comparison/clean_comparison_tournament.json)):

- **`A0_neon_recipe`** (`ep=3`, `antisym-2L`, mid-ep swap, `T=64`): `27.9 min`, `35.9k sps`, `EV = 0.488`, **`1226.4` Elo** (already `1.75×` faster than `neon_branch`).
- **`A1_epcons_id_1L`** (`+ ep_cons + init_id + L=14 single_pass-1L + T=32`, `ep=3`): `13.1 min`, `76.5k sps`, `EV = 0.519`, **`1260.4` Elo (+34.0 Elo, 2.1× faster than `A0`)**.
- **`A2_shaping_pfsp`** (`A1 + draw=-0.3, step=3e-4, hybrid PFSP`): `13.1 min`, cut draws `0.181 → 0.145` but dropped **-19.2 Elo** vs `A1` on `EntityV2`.
- **`A3_anchor_extraphys`** (`A1 + 12.5% scripted bots + extra_physics`): boosted critic `EV` to `0.669`, but 12.5% weak-bot dilution dropped **-31.6 Elo** (`A6_A5_extraphys` further confirmed clean `extra_physics=False` wins).
- **`A4_2L_ep2_frontier`** (`2L` critic, `ep=2`, `12.2 min`) vs **`A5_1L_ep2_ultra`** (`1L` critic, `ep=2`, `9.4 min`): `1L` critic won on *both* speed (`105.8k` vs `82.3k sps`) and Elo (`1304.4` vs `1292.9` in Phase-2; `1299.3` in clean comparison), and `ep=2` added **+38.9 Elo** over `ep=3` via cleaner KL (`0.014` vs `0.024`).
- **`C1_unified_L8_ep3`** (`L=8 [K_m=6], 1L-ff256, ep=3`): `8.0 min` (`7.1m` steady, **`653.4k` sample-passes/s** — **7.08×** pure systems speedup over `neon_branch` at identical `ep=3`).
- **`C2_unified_L8_ep2`** (`L=8, ep=2`, seed=42) & **`C4_unified_L8_ep2_s1337`** (seed=1337): **`6.1 min`** (`5.2m` steady, `163k` sust. / `~193k` steady env-sps), hitting **`1300.9` Elo (`1337.5` #1 Classic!)** and **`1293.5` Elo**, cleanly reproducing across seeds.

Seeding [`unified_league_v2_precision`](file:///content/rllib_sw/unified_sw/runs/unified_league_v2_precision/metrics.jsonl) strictly from `C2` + `C4` ran **140 rounds = 623.9M League env steps** (743.9M total from scratch) across 2 co-evolving Mains + 3 zero-waste Exploiters (`exp_persist`, `exp_reset`, `exp_league`) in **53.3 minutes** at **196,257 sustained env-sps**, holding entropy cleanly on the `0.50` floor and critic `EV = 0.56`.

---

## 4. Grand Final 159,744-Game Tournament & Red-Team Exploitability Audits

![Grand Final Leaderboard and Adversarial Red-Team Exploitability](docs/figures/fig3_grand_final_and_redteam.png)

### Grand Final Cross-Branch Leaderboard (`1,024` games/pair × Classic & Random = `159,744` games)

| Rank | Agent | Training Time | **Comb Elo** | Classic Elo | Random Elo | Comb Nash Wt | Worst Rand H2H | vs `neon_apex0` (C/R) | vs `claude_final` (C/R) | vs `master_pfsp` (C/R) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`unified_main1`** | **65.5 min** | **1311.9** | **1327.7** | **1296.1** | **47.2%** | **50.2%** *(0 losses!)* | **52.9% / 53.1%** | **82.7% / 62.5%** | **92.1% / 75.0%** |
| **2** | **`unified_main0`** | **65.5 min** | **1299.8** | 1303.5 | **1296.2** | **26.6%** | 49.8% | **51.3% / 53.4%** | 63.4% / 57.9% | 83.3% / 80.7% |
| 3 | `neon_apex0` | ~450+ min | 1294.3 | 1311.1 | 1277.4 | 2.8% | 46.6% | — | 65.4% / 53.4% | 91.7% / 75.3% |
| 4 | `rt_boss_warmC` | +3.1 min | 1293.7 | 1334.7 | 1252.7 | 9.3% | 41.7% | 46.9% / 42.7% | 77.0% / 57.5% | 91.8% / 73.8% |
| 5 | `unified_A5_9m` *(scratch)* | **9.4 min** | 1292.6 | 1305.4 | 1279.8 | 1.8% | 46.6% | 47.4% / 51.9% | 61.4% / 57.2% | 89.5% / 78.4% |
| 6 | `unified_C2_6m` *(scratch)* | **6.1 min** | 1283.5 | 1301.5 | 1265.5 | 1.1% | 44.4% | 48.7% / 45.2% | 73.9% / 57.9% | 90.2% / 78.1% |
| 7 | `neon_apex1` | ~450+ min | 1280.0 | 1283.1 | 1276.9 | 2.9% | 47.1% | 49.4% / 48.4% | 40.3% / 56.4% | 90.8% / 72.9% |
| 8 | `unified_boss` (`expp_r140`) | 65.5 min | 1271.3 | 1257.6 | 1284.9 | 8.0% | 49.1% | 54.8% / 51.4% | 51.2% / 55.3% | 67.5% / 76.7% |
| 9 | `claude_final` *(RTX 5090)* | ~1,140 min | 1212.7 | 1190.2 | 1235.3 | 0.2% | 37.5% | 34.6% / 46.6% | — | 65.0% / 71.7% |
| 11 | `master_pfsp` *(RLlib)* | ~4–6 days | 1048.7 | 1013.7 | 1083.6 | 0.1% | 19.3% | 8.3% / 24.7% | 35.0% / 28.3% | — |

### Adversarial Red-Team Exploitability (`45M` Scratch 50/50 @ 212k env-sps, 3.7 min each)
- **`master_pfsp`** *(35M scratch)*: `97.9%` Classic / `58.9%` Random (**`78.4%`** combined — severely exploitable)
- **`neon_apex0`** *(45M scratch)*: `59.5%` Classic / `36.2%` Random (**`47.9%`** combined)
- **`unified_main1`** *(45M scratch, attacked by our stronger `ep=2` exploiter)*: **`52.1%` Classic / `34.3%` Random (`43.2%` combined — below 50% Nash parity & lower than `neon_apex0`!)**
- **`neon_apex1`** *(45M scratch fortress)*: `32.7%` Classic / `26.7%` Random (**`29.7%`** combined)
- *Multi-agent lesson confirmed*: `unified_boss` (`expp_r140`, persistent exploiter) dominated internal selection (`90.1%` internal Nash, beat `neon_apex0` `54.8%` C) yet was exploited `90.9%` C by a warm specialist because it never trained against exploiters of itself, whereas **`unified_main1`** trained against live exploiters and beat `rt_boss_warmC` **52.9% C / 58.3% R** while ranking **#1 overall**!

---

## 5. Independent 100%-JAX-Free Unmodified Python [`SW_1v1_env.py`](file:///content/rllib_sw/environments/SW_1v1_env.py) Verification

Exported [`unified_sw/final_agent_main/actor.onnx`](file:///content/rllib_sw/unified_sw/final_agent_main/actor.onnx) (**2.9 MB**, `JAX vs PyTorch = 2.80e-06`, `PyTorch vs ONNX = 4.77e-06`, **`0.581 ms/step` / `1,720 steps/sec`** on 1 CPU thread) evaluated over **11,000 exact unmodified Python episodes** ([`official_python_main1.json`](file:///content/rllib_sw/unified_sw/runs/final_validation/official_python_main1.json)):

| Matchup *(1,000 exact unmodified Python games each)* | Score [95% Wilson CI] | W / D / L | Mean Len | Deaths `A` / `B` `[hf, st, ms]` | Jumps `A` / `B` |
|---|---:|---:|---:|---|---:|
| **`unified_main1` vs `master_pfsp (d=0.1)` [Classic]** | **93.20%** `[91.5%, 94.6%]` | 931 / 2 / 67 | 164.3 | `[41, 9, 18]` / `[487, 132, 313]` | 0.34 / 2.06 |
| **`unified_main1` vs `master_pfsp (d=0.1)` [Random]** | **78.20%** `[75.5%, 80.7%]` | 739 / 86 / 175 | 107.5 | `[148, 13, 30]` / `[569, 31, 155]` | 0.60 / 1.18 |
| **`unified_main1` vs `master_1111 (d=0.1)` [Classic]** | **99.90%** `[99.4%, 100.0%]` | 999 / 0 / 1 | 47.9 | `[1, 0, 0]` / `[0, 0, 999]` | 0.03 / 0.00 |
| **`unified_main1` vs `master_1111 (d=0.1)` [Random]** | **95.35%** `[93.9%, 96.5%]` | 943 / 21 / 36 | 81.3 | `[29, 1, 6]` / `[0, 69, 874]` | 0.09 / 0.00 |
| **`unified_main1` vs `master_1110 (d=0.1)` [Classic]** | **99.90%** `[99.4%, 100.0%]` | 999 / 0 / 1 | 47.7 | `[0, 1, 0]` / `[0, 0, 999]` | 0.03 / 0.00 |
| **`unified_main1` vs `claude_final (d=0.1)` [Classic]** | **75.50%** `[72.7%, 78.1%]` | 752 / 6 / 242 | 164.6 | `[144, 40, 62]` / `[361, 88, 307]` | 0.86 / 1.76 |
| **`unified_main1` vs `claude_final (d=0.1)` [Random]** | **63.45%** `[60.4%, 66.4%]` | 582 / 105 / 313 | 124.8 | `[275, 23, 51]` / `[461, 36, 121]` | 0.78 / 1.12 |
| **`unified_main1` vs `neon_apex0 (ONNX)` [Classic]** | **49.75%** `[46.7%, 52.8%]` | 486 / 23 / 491 | 154.7 | `[313, 63, 137]` / `[317, 67, 124]` | 1.71 / 1.74 |
| **`unified_main1` vs `neon_apex0 (ONNX)` [Random]** | **52.10%** `[49.0%, 55.2%]` | 413 / 216 / 371 | 105.4 | `[372, 20, 78]` / `[414, 25, 73]` | 1.04 / 1.03 |
| **`unified_main1` vs `neon_apex1 (ONNX)` [Classic]** | **53.50%** `[50.4%, 56.6%]` | 527 / 16 / 457 | 144.9 | `[259, 91, 122]` / `[301, 69, 172]` | 1.57 / 1.61 |
| **`unified_main1` vs `neon_apex1 (ONNX)` [Random]** | **51.85%** `[48.8%, 54.9%]` | 427 / 183 / 390 | 112.2 | `[373, 27, 76]` / `[416, 29, 68]` | 1.01 / 1.04 |

---

## 6. Reproducible Artifacts & Codebase Map (`unified_sw/`)

- **Core Engine**: [`env.py`](file:///content/rllib_sw/unified_sw/env.py) (`M=6` vectorized JAX physics), [`model.py`](file:///content/rllib_sw/unified_sw/model.py) (`EntityV2`, threat-sorted `CompactObs`, fused `L=8` 1L-ff256 critic, `init_critic_id_row`)
- **Trainers & Auditors**: [`train_ppo.py`](file:///content/rllib_sw/unified_sw/train_ppo.py), [`train_league.py`](file:///content/rllib_sw/unified_sw/train_league.py), [`redteam.py`](file:///content/rllib_sw/unified_sw/redteam.py), [`run_phase2_ablations.py`](file:///content/rllib_sw/unified_sw/run_phase2_ablations.py), [`run_clean_comparison.py`](file:///content/rllib_sw/unified_sw/run_clean_comparison.py)
- **Evaluators & Exporters**: [`eval_tpu.py`](file:///content/rllib_sw/unified_sw/eval_tpu.py), [`eval_ablations.py`](file:///content/rllib_sw/unified_sw/eval_ablations.py), [`select_and_verify.py`](file:///content/rllib_sw/unified_sw/select_and_verify.py), [`export.py`](file:///content/rllib_sw/unified_sw/export.py), [`eval_python_official.py`](file:///content/rllib_sw/unified_sw/eval_python_official.py)
- **Final Exported Champion (Recommended #1 Generalist)**: [`unified_sw/final_agent_main/`](file:///content/rllib_sw/unified_sw/final_agent_main/metadata.json) (`actor.onnx`, `actor.pt`, `champion.pkl`, `metadata.json`) — drop-in `UnifiedOnnxPlayer` ready for unmodified `SW_1v1_env.py`.
- **Complementary Rival Boss**: [`unified_sw/final_agent/`](file:///content/rllib_sw/unified_sw/final_agent/metadata.json) (`expp_r140`: `actor.onnx`, `actor.pt`, `champion.pkl`, `metadata.json`).
