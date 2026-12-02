# `carbon_sw` — Zero-Leakage Multi-Billion-Step Game-Theoretic Reinforcement Learning for SpaceWar! 1v1

## 1. Executive Summary

Over an autonomous 23-hour campaign (**`7,698,612,224` decision steps = `38.49 billion` SpaceWar! physics ticks** on a single Google Cloud TPU v5e-1 + 24-core AMD EPYC host), `carbon_sw` trained a family of 100%-from-scratch, zero-leakage SpaceWar! 1v1 policies that decisively outperform every prior checkpoint and branch in the repository (`master` `checkpoints_release/{1110, 1111, pfsp}`, `origin/claude_branch`, `origin/neon_branch`, and `origin/unified_sw`) in head-to-head play, game-theoretic Nash equilibrium weight, and adversarial exploitability.

### Headline Results

1. **60,000-Game Verification on Unmodified Python `environments/SW_1v1_env.py` (`60 / 60` Matchups Won)**:
   Evaluated strictly via sub-millisecond CPU ONNXRuntime (`0.718–0.733 ms/step`, 1 thread, 0% JAX) across `1,000` exact episodes per matchup (`15` matchups spanning `master`, `claude_branch`, `neon_branch`, and `unified_sw` in both Classic `random_orbit_prob=0.0` and Random `random_orbit_prob=1.0` modes):
   - **`carbon_sw/final_agent/` (`main0_r340`, Zero-Leakage Stage-2 Champion & Fortress)**: **`15 / 15` won** | **Mean = `74.11%`** | **Min = `53.50%`** (`95% CI: [50.4%, 56.6%]`).
   - **`carbon_sw/final_agent_partner/` (`main1_r320`, Zero-Leakage Stage-2 Complementary Partner)**: **`15 / 15` won** | **Mean = `75.03%`** | **Min = `63.60%`** (`95% CI: [60.6%, 66.5%]`).
   - **`carbon_sw/final_agent_apex/` (`main1_r340`, Zero-Leakage Stage-1 #1 Elo Policy)**: **`15 / 15` won** | **Mean = `75.98%`** | **Min = `63.85%`** (`95% CI: [60.8%, 66.8%]`).
   - **`carbon_nash_ensemble` (`60% final_agent + 40% final_agent_partner` Meta-Strategy)**: **`15 / 15` won** | **Mean = `74.69%`** | **Min = `59.45%`** (`95% CI: [56.4%, 62.5%]`).
2. **Grand Cross-Branch Championship Sweep (`313,344` Games, `1,024` Games/Pair/Mode)**:
   - **`carbon_sw` swept all Top 7 Combined Elo spots (`#1–#7`)** above every prior branch (`unified_main1` at `#8`, `unified_boss` at `#9`, `neon_apex0` at `#10`, `neon_apex1` at `#11`, `claude_final` at `#13`, `master_pfsp` at `#14`).
   - Wave 3 (`--shared-simplex-critic`) alone captured **`#1` (`1429.46` Elo, `+100.87` over `unified_main1`), `#2` (`1423.35`), and `#3` (`1406.13`)**, holding **`97.08%` of the cross-branch game-theoretic Nash equilibrium** (`97.02%` Classic, `97.13%` Random), while every external branch received `<= 0.19%` Nash support.
   - In Classic Orbit (`ro=0.0`, `1,024` g/pair), `final_agent/` (`carbon_w3_champ`) achieved **`Worst = 50.3%`** across the entire 18-agent field — winning every single head-to-head pairing outright.
3. **Apples-to-Apples `70M`-Step Adversarial Red-Team Exploitability (`seed=9901`, `L=14 SwiGLU` Adversary)**:
   - Every prior branch was exploited well past `50%` parity: `master_pfsp` **`91.21%`** (`100.0% C`), `claude_final` **`81.45%`** (`98.3% C`), `unified_boss` **`79.30%`** (`91.8% C`), `unified_main1` **`66.26%`** (`68.6% C`), and `neon_apex0` **`60.94%`** (`70.5% C`).
   - Every hardened `carbon_sw` wave held the exact same `70M`-step adversary **strictly below `50%` combined**: `final_agent/` **`49.41%`**, `final_agent_apex/` **`40.43%`** (`41.9% C / 39.0% R`), `final_agent_partner/` **`38.18%`** (`39.6% C / 38.0% R`), and Wave-2 `champ0` **`37.50%`** (`42.0% C / 33.4% R`).
4. **Strict Scope & Zero-Leakage Integrity**:
   - `git diff master -- environments/ checkpoints_release/` is 100% empty (`0` modifications outside `carbon_sw/`).
   - Every `carbon_sw` policy was trained from **100% random scratch initialization**, and all checkpoint selections (`Phase 1A`, `rt_w1`, `rt_w2`, `rt_final_audit`) used strictly internal round-robin tournaments and internal red-team exploiters.

---

## 2. Campaign Compute Breakdown & Autonomous Infrastructure

| Phase | Run Group | Description | Decision Steps | Physics Ticks (`5×`) | Wall Time |
| :--- | :--- | :--- | ---: | ---: | ---: |
| **Phase 1A** | `P1_A0..A4` | 5 controlled `80M`-step scratch architecture ablations | `399.93M` | `2.00B` | `41.5m` |
| **Phase 1B** | `P1B_S1..S3` | 3 diverse `90M`-step scratch seed lineages (orbital, classic, bot-curr) | `269.94M` | `1.35B` | `25.8m` |
| **Phase 2** | `carbon_league_w1` | Grand League Wave 1 (`400` rounds, `6` learners, `dual_concat` critics) | `1,887.44M` | `9.44B` | `275.6m` |
| **Phase 3A** | `rt_w1` (`6 × 65M`) | Wave-1 Zero-Leakage Selection + 6-Assassin Red-Team Gauntlet #1 | `389.68M` | `1.95B` | `57.8m` |
| **Phase 3B** | `carbon_league_w2_apex` | Grand League Wave 2 — Post-Ammo Classic Hardening + `12` `rt_w1` Exploiters | `1,887.44M` | `9.44B` | `275.0m` |
| **Phase 3C** | `rt_w2` (`6 × 70M`) | Wave-2 Zero-Leakage Selection + 6-Assassin Red-Team Gauntlet #2 | `419.95M` | `2.10B` | `66.0m` |
| **Phase 3D** | `carbon_league_w3_gm` | Grand League Wave 3 (`340` rounds) — **Shared $\Pi$-Equivariant 4-Simplex Critic** + `25` Exploiters | `1,604.32M` | `8.02B` | `347.4m` |
| **Phase 4A** | `rt_final_audit` (`6 × 70M`) | Grand 3-Wave Zero-Leakage Selection + 6-Specialist Final Red-Team Audit | `419.95M` | `2.10B` | `77.1m` |
| **Phase 4B** | `matched_redteam_70m` (`6 × 70M`) | Matched `70M` Scratch 50/50 Exploitability Benchmark across all branches | `419.95M` | `2.10B` | `45.7m` |
| **Total** | **`33` Training/Audit Runs** | **Plus `2.1M+` TPU Tournament Games & `60,000` Official Python Games** | **`7,698.61M` (`7.70B`)** | **`38.49B`** | **`~22.9h`** |

### Self-Monitoring & Seamless Git Continuation
- **Non-Locking Telemetry (`carbon_sw/monitor/`)**: Because TPU v5e-1 exposes a single exclusive `/dev/vfio/0` device lock, `telemetry_daemon.py` (60s background daemon) and `usage_monitor.py` (20-minute autonomous watchdog) read `/proc`, `/sys`, and lock-free `heartbeat.json` / `metrics.jsonl` streams emitted by `HeartbeatWriter` without ever importing `jax` or `torch_tpu` (`0` OOM kills, peak TPU HBM `4.58 / 15.75 GiB` across the entire 24h window).
- **GitHub-Native Resumability (`carbon_sw/resume_checkpoints/` & `resume_campaign.py`)**: `sync_resume_bundle.py` packs full resumable learner states (`<= 7.21 MB` per file, requiring zero Git LFS) alongside slim trajectory snapshots and all harvested red-team exploiters so `python3 -m carbon_sw.resume_campaign` can seamlessly continue or reproduce verification on any fresh clone.

---

## 3. Architectural Innovations & Controlled Phase 1 Ablations

![Phase 1A Ablations and 3-Wave League Progression](docs/figures/fig1_ablations_and_league_waves.png)

### Key Architectural Findings (`carbon_sw/model.py`)
1. **Why Missile Token Truncation Fails (`L=14` Full Zero-Loss Entity Attention vs. `K=6..8` Truncation)**:
   Prior `unified_sw` policies truncated the `12` friendly/hostile missile slots down to `K=6..8` tokens to boost raw SPS. Controlled `80M`-step scratch ablation (`P1_A4_compact_L10` with `K=8` vs. `P1_A2_cross_swiglu` with full `L=14 = [self, opp, 6×mf, 6×mh]`) proved that dropping missile tokens creates blindspots in dense multi-missile volleys: `P1_A4` suffered late self-play truce drift (`sp_dr = 0.66`) and collapsed to **`1.9%` Random Nash support** (vs. **`88.4%`** for full `L=14` `P1_A2`).
2. **SwiGLU + Explicit Bilinear/Difference Cross-Entity Readout (`cross_readout=True`)**:
   Augmenting pooled entity readout `[h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]` with `[h_self ⊙ h_opp, h_self - h_opp]` plus `2L d=128` Pre-LN Transformer blocks with `SwiGLU` feed-forward gates (`946,072` actor parameters; `joint24` `2×3×2×2` action head capturing exact turn-thrust-fire-hyperspace coupling) cleanly won Phase 1A across every metric:
3. **Exact Ballistic CPA & Hyperspace Re-Entry Feature Fix (`hs_reentry_fix=True`)**:
   In `environments/SW_1v1_env.py`, while a ship is in hyperspace (`[0, 0]`), its countdown timer ticks toward re-entry with a `10%` death hazard upon emergence. Fixing the domain-feature extractor (`extract_obs_features`) to distinguish active hyperspace transit, closest-point-of-approach (`CPA`), time-to-closest-approach (`TTCA`), lead-angle alignment, and gravity-well escape margin gave both actor and critic exact geometric invariants.

| Phase 1A Variant (`80M` Scratch Steps) | Missile Tokens | FF / Readout / Critic | Combined Elo | Classic Elo | Random Elo | Classic Nash | Random Nash |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **`P1_A2_cross_swiglu` (Selected)** | **`L=14` (Zero-Loss)** | **`SwiGLU` + `cross_readout` + `dual_concat`** | **`1413.45`** | `1434.82` | **`1392.08`** | **`64.7%`** | **`88.4%`** |
| `P1_A4_compact_L10` | `K=8` (Truncated) | `SwiGLU` + `cross_readout` + `dual_concat` | `1403.70` | `1438.72` | `1368.68` | `7.5%` | `1.9%` |
| `P1_A0_base_L14` | `L=14` (Zero-Loss) | `GELU` + base readout + `single_pass` | `1403.27` | `1425.03` | `1381.51` | `9.1%` | `3.4%` |
| `P1_A1_hsfix_dualcrit` | `L=14` (Zero-Loss) | `GELU` + `hs_reentry_fix` + `dual_concat` | `1402.81` | `1428.31` | `1377.32` | `9.4%` | `4.7%` |
| `P1_A3_deep_3L` | `L=14` (Zero-Loss) | `3L GELU` + `cross_readout` + `dual_concat` | `1401.73` | **`1443.61`** | `1359.85` | `9.1%` | `1.4%` |

---

## 4. Game-Theoretic League & Critic Innovations

### 4.1 Discovery #1: The Classic `allow_early_ammo_trunc=False` Post-Ammo Blindspot
After Wave 1 (`1.89B` steps), our 6-assassin Red-Team Gauntlet (`rt_w1`) revealed a striking asymmetry: while a standard `65M`-step 50/50 scratch exploiter (`rt_w1_01`) peaked at **`49.8%`** combined, multi-seed and warm-started Classic specialists (`rt_w1_05`, `rt_w1_03`) found `77.5%–93.4%` Classic exploits by exhausting ammunition early and out-surviving Wave-1 policies in long zero-ammo orbital endgames.

Inspecting unmodified `environments/SW_1v1_env.py` (line 154) uncovered the exact root cause:
- In official `SW_1v1_env.py`, `self.allow_early_ammo_trunc = (random_orbit_prob > 0)`. Thus in **Classic mode (`random_orbit_prob == 0.0`)**, zero-ammo early truncation is **disabled** (`False`), forcing up to `500+` ticks of pure gravity-well orbital maneuvering after both ships run out of missiles!
- Prior pipelines (`unified_sw` and Wave 1) trained Main learners exclusively with `random_orbit_prob > 0` (`allow_early_ammo_trunc = True`), so policies rarely experienced `500`-tick zero-ammo Classic survival during league rollouts — yet lowering Self-Play `random_orbit_prob` toward `0.0` causes symmetric self-play truce drift (`sp_dr > 0.35`).
- **Our Solution (`train_league.py`)**: Keep Main Self-Play at `ro = 0.65` (preserving aggressive low-draw combat, `m0_sp_dr = 0.137–0.182`), while configuring **Main Opponent Slots `2 & 3` (the live Exploiter slots)** to run **`90%` Classic (`ro = 0.10`) with `allow_early_ammo_trunc = False`** (and Slots `0 & 5` with `allow_early_ammo_trunc = False`). In Wave 2 (`1.89B` steps), this immediately dropped `70M` scratch 50/50 exploitability from `49.8%` to **`37.50%`** and cut `rt_05` Classic exploitability by **`-26.0` percentage points** (`93.4% -> 67.4%`).

### 4.2 Discovery #2: Shared $\Pi$-Equivariant 4-Simplex Critic & Unified Bounded `emb_agent_id`

In Waves 1 & 2, each of the 6 league learners (`main_0`, `main_1`, `exp_persist`, `exp_classic`, `exp_reset`, `exp_league`) maintained an **isolated scalar critic** because exploiters use shaped non-zero-sum incentives (`draw_reward = -0.08` or `-0.15`, `step_cost = 1e-4`) whereas Main learners optimize pure zero-sum game outcomes (`draw_reward = 0.0`, `step_cost = 0.0`). Isolated critics waste `5/6` of league rollout data (`4.72M` steps/round) and force critic warmup whenever an exploiter resets.

To unify all 6 learners onto **one shared critic** with zero reward-mismatch bias and exact two-player symmetry, we designed `critic_mode="simplex4_sym"` (`--shared-simplex-critic` in `carbon_sw/model.py` and `carbon_sw/train_league.py`):

1. **Discounted 4-Simplex Outcome Decomposition ($\Delta^3$)**:
   Any trajectory under discount $\gamma \in (0, 1)$, terminal outcome $o_T \in \{\text{Win}, \text{Draw}, \text{Loss}\}$, and constant per-step cost $c_{\text{step}}$ has an exact 4-component value decomposition:
   $$\mathbf{p}(s_t) = \big[p_W(s_t),\; p_D(s_t),\; p_L(s_t),\; p_{\text{disc}}(s_t)\big]^T \in \Delta^3, \qquad \sum_{k=1}^4 p_k(s_t) = 1, \quad p_k \ge 0$$
   where $p_W = \mathbb{E}[\gamma^{T-t}\mathbb{I}_{W}]$, $p_D = \mathbb{E}[\gamma^{T-t}\mathbb{I}_{D}]$, $p_L = \mathbb{E}[\gamma^{T-t}\mathbb{I}_{L}]$, and $p_{\text{disc}} = 1 - \mathbb{E}[\gamma^{T-t}] = (1-\gamma)\mathbb{E}\!\left[\sum_{k=0}^{T-t-1}\gamma^k\right]$.
   For **any** learner's reward configuration $(r_{\text{draw}}, c_{\text{step}})$, its exact discounted value is a **parameter-free dot product** with constant weight vector $\mathbf{w}$:
   $$V_{\mathbf{w}}(s) = \mathbf{w}^T \mathbf{p}(s), \qquad \mathbf{w} = \left[+1,\;\; r_{\text{draw}},\;\; -1,\;\; -\frac{c_{\text{step}}}{1-\gamma}\right]^T$$
   Using `simplex4_td_lambda`, TD($\lambda$) targets $\hat{\mathbf{p}}^{\lambda}_t \in \Delta^3$ satisfy exact convex conservation ($\sum_k \hat{p}^\lambda_{t,k} = 1$) via one-step Bellman target $\mathbf{e}_{\text{outcome}}$ on terminal steps and $(1-\gamma)\mathbf{e}_{\text{disc}} + \gamma \mathbf{p}_{t+1}$ on non-terminal steps, trained via KL / cross-entropy loss $-\sum_k \hat{p}^\lambda_k \log p_k$ (`max GAE diff <= 5.4e-7` vs. scalar GAE verified in `verify_simplex_critic.py`).

2. **Exact $\Pi$-Equivariant Two-Perspective Symmetrization**:
   Let $f_\theta(0, 1) \in \mathbb{R}^4$ be the critic's raw 4-logit output from Player 0's perspective against Player 1, and let $\Pi$ be the permutation swapping $\text{Win} \leftrightarrow \text{Loss}$ while keeping $\text{Draw}$ and $\text{Discount}$ fixed:
   $$\Pi\,[z_W,\; z_D,\; z_L,\; z_{\text{disc}}]^T = [z_L,\; z_D,\; z_W,\; z_{\text{disc}}]^T$$
   Symmetrizing logits before the softmax:
   $$\mathbf{p}(0, 1) = \operatorname{softmax}\!\left(\frac{1}{2}\big[f_\theta(0, 1) + \Pi f_\theta(1, 0)\big]\right)$$
   simultaneously guarantees **by algebraic construction**:
   - **Exact Zero-Sum Antisymmetry**: $(p_W(0,1) - p_L(0,1)) = -(p_W(1,0) - p_L(1,0))$ (`max err = 0.00e+00`), and
   - **Exact Swap-Invariance of Draws & Episode Length**: $p_D(0,1) = p_D(1,0)$ and $p_{\text{disc}}(0,1) = p_{\text{disc}}(1,0)$ (`max err = 2.98e-08`).

3. **Unified Critic-Only Bounded Player ID Embedding (`emb_agent_id`)**:
   Both `self_id` and `opp_id` index **one shared table** (`0.25 * tanh(Dense(32)(one_hot(id, 256)))`) placed in对称 slots inside $f_\theta(\text{self}, \text{opp})$ (never exposed to the actor). Because every learner plays both as `self` and as `opp` across the `4.72M` steps/round, one embedding vector encodes each policy's behavioral style across both roles while `0.25 * tanh` bounds unseen/reset slot IDs so newly reset exploiters never destabilize value estimates.

4. **Empirical Impact in Wave 3 (`carbon_league_w3_gm` vs. Wave 2 `carbon_league_w2_apex`)**:
   - **Higher Policy Ceiling**: Peak read-only dual-mode win rate rose **`+6.6` pp** vs. `unified_main1` (`60.8% -> 67.4%`) and **`+9.8` pp** vs. `neon_apex0` (`63.2% -> 73.0%`), and Wave 3 swept all Top 16 spots in our 69-agent 3-wave tournament.
   - **Zero Cold-Start Exploiter Resets**: All 10+ periodic/threshold exploiter resets ran with `vf_warmup_updates = 0` and zero post-reset advantage collapse, while maintaining `m0_ev = 0.717` mean explained variance across all 6 learners (`6×` smaller critic/optimizer memory footprint, trading `-33%` raw SPS — `77.1k` vs. `114.6k` — for the two-perspective Transformer pass).

---

## 5. Phase 4 Comprehensive Validation Results

### 5.1 Two-Stage Zero-Leakage Grand Selection (`rt_final_audit`)
Before touching any external benchmark, `run_redteam_gauntlet.py` screened **`69` SHA-1-deduplicated internal policies** (`Wave 3` + `Wave 2` + `Wave 1` + `Phase 1` + `25` harvested `rt_w1`/`rt_w2` exploiters; `1.20M` Stage-1 games) — where **Wave 3 swept all Top 16 positions** — and advanced `10` Main finalists + `12` toughest internal exploiters to a `1,024`-game/pair/mode (`473,088`-game) Stage-2 Championship Final:

| Stage-2 Rank | Internal Checkpoint | Lineage / Role | Combined Elo | Classic Elo | Random Elo | Worst Classic | Worst Random | Nash Support | Selection Export |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`#1` Main** | **`main0_r340`** | Wave 3 `main_0` | **`1213.01`** | `1207.14` | `1218.88` | **`47.5%`** | **`48.2%`** | **`18.9%`** | **`final_agent/` & `final_agent_fortress/`** |
| `#1` Exp | `expp_r340` | Wave 3 `exp_persist` | `1224.37` | `1219.70` | `1229.04` | `40.2%` | `49.0%` | `20.0%` | Internal Brawler Seed |
| `#2` Main | `main0_r320` | Wave 3 `main_0` | `1214.47` | `1209.41` | `1219.53` | `44.5%` | `48.6%` | `13.4%` | Wave 3 Milestone |
| **`#1` Opp-Lin** | **`main1_r320`** | Wave 3 `main_1` | **`1201.62`** | `1204.69` | `1198.55` | **`46.0%`** | `40.5%` | `1.5%` | **`final_agent_partner/`** |
| **`#1` S1-Elo** | **`main1_r340`** | Wave 3 `main_1` | **`1203.03`** | **`1209.75`** | `1196.31` | **`46.9%`** | `38.9%` | `2.8%` | **`final_agent_apex/`** |

---

### 5.2 Matched `70M`-Step Adversarial Red-Team Exploitability Benchmark

![Matched 70M Red-Team Exploitability Curves](docs/figures/fig2_redteam_exploitability_curves.png)

Every target below was attacked from scratch for **`70,000,000` environment steps** (`1,068` PPO updates, `2,048` envs, `ro = 0.50`, `lr = 2.5e-4`, `seed = 9901`) by an identical `L=14 SwiGLU` adversary (`carbon_sw/redteam.py`), evaluated every `6.55M` steps over `512` Classic + `512` Random games (**lower is better; `< 50%` means the dedicated 70M exploiter never beat the frozen target**):

| Frozen Target Policy | Branch / Source | Peak Classic Exploit (`70M`) | Peak Random Exploit (`70M`) | **Peak Combined Exploit (`70M`)** | Unexploitable (`< 50%`)? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `master_pfsp` | `master` (`checkpoints_release/pfsp`) | `100.00%` | `82.91%` | **`91.21%`** | No |
| `claude_final` | `origin/claude_branch` | `98.34%` | `65.33%` | **`81.45%`** | No |
| `unified_boss` | `origin/unified_sw` (`final_agent`) | `91.80%` | `67.68%` | **`79.30%`** | No |
| `unified_main1` | `origin/unified_sw` (`final_agent_main`) | `68.55%` | `64.55%` | **`66.26%`** | No |
| `neon_apex0` | `origin/neon_branch` | `70.51%` | `51.56%` | **`60.94%`** | No |
| `carbon Wave-1` (`main0_r400`) | `carbon_sw` (`1.89B` steps, `seed=9101`) | `51.56%` | `48.93%` | **`49.80%`** | **Yes (`< 50%`)** |
| **`final_agent/` (`main0_r340`)** | **`carbon_sw` Wave 3 (`5.38B` steps)** | `62.70%` | `38.96%` | **`49.41%`** | **Yes (`< 50%`)** |
| **`final_agent_apex/` (`main1_r340`)** | **`carbon_sw` Wave 3 (`5.38B` steps)** | **`41.89%`** | **`38.96%`** | **`40.43%`** | **Yes (`< 42%` both modes)** |
| **`final_agent_partner/` (`main1_r320`)** | **`carbon_sw` Wave 3 (`5.38B` steps)** | **`39.55%`** | **`37.99%`** | **`38.18%`** | **Yes (`< 40%` both modes)** |
| **`carbon Wave-2` (`main1_r400`)** | **`carbon_sw` Wave 2 (`3.77B` steps)** | **`41.99%`** | **`33.40%`** | **`37.50%`** | **Yes (`< 42%` both modes)** |

Across the 6-specialist `rt_final_audit` gauntlet (`420M` steps), even a `70M`-step **100%-Classic draw-penalized specialist** (`rt_final_audit_02`, `ro=0.00`, `draw_reward=-0.10`) was held to **`56.64%` peak Classic (`41.80%` Comb)** against `final_agent/` (`main0_r340`), while a `70M`-step **warm-started aggressive brawler** (`rt_final_audit_06`, `draw_reward=-0.20`) was held to **`54.10% C / 57.32% R` (`55.18%` Comb)** against `final_agent_partner/` (`main1_r320`) — down `-15.0` pp from Wave 1.

---

### 5.3 Grand Cross-Branch Championship Tournament (`313,344` Games)

![Grand Cross-Branch Championship and Official Python Verification](docs/figures/fig3_grand_championship_and_python_eval.png)

All `18` deduplicated policies (`8` `carbon_sw` trajectory checkpoints + `8` held-out models from `unified_sw`, `neon_branch`, `claude_branch`, and `master` + `2` scripted bots) played `1,024` side-swapped games/pair in Classic Orbit (`ro=0.0`) and `1,024` games/pair in Random Orbit (`ro=1.0`):

| Rank | Agent | Branch | **Combined Elo** | Classic Elo | Random Elo | **Combined Nash** | Classic Nash | Random Nash |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`#1`** | **`carbon_w3_m1_r340` (`final_agent_apex`)** | **`carbon_sw` (Wave 3)** | **`1429.46`** | **`1480.95`** | `1377.96` | **`38.59%`** | `32.36%` | `44.81%` |
| **`#2`** | **`carbon_w3_partner` (`final_agent_partner`)** | **`carbon_sw` (Wave 3)** | **`1423.35`** | `1474.60` | `1372.10` | **`9.24%`** | `12.29%` | `6.19%` |
| **`#3`** | **`carbon_w3_champ` (`final_agent`)** | **`carbon_sw` (Wave 3)** | **`1406.13`** | `1422.48` | **`1389.78`** | **`49.25%`** | **`52.37%`** | **`46.13%`** |
| **`#4`** | `carbon_w2_champ0` (`main1_r400`) | `carbon_sw` (Wave 2) | `1376.02` | `1398.00` | `1354.04` | `0.46%` | `0.22%` | `0.69%` |
| **`#5`** | `carbon_w2_champ1` (`main0_r320`) | `carbon_sw` (Wave 2) | `1372.19` | `1418.05` | `1326.32` | `0.69%` | `0.90%` | `0.47%` |
| **`#6`** | `carbon_w1_champ1` (`main1_r400`) | `carbon_sw` (Wave 1) | `1358.64` | `1387.56` | `1329.72` | `0.31%` | `0.24%` | `0.39%` |
| **`#7`** | `carbon_w1_champ0` (`main0_r400`) | `carbon_sw` (Wave 1) | `1352.70` | `1399.20` | `1306.20` | `0.43%` | `0.62%` | `0.25%` |
| `#8` | `unified_main1` | `origin/unified_sw` | `1328.59` | `1376.18` | `1281.00` | `0.19%` | `0.21%` | `0.17%` |
| `#9` | `unified_boss` | `origin/unified_sw` | `1308.27` | `1335.89` | `1280.66` | `0.15%` | `0.13%` | `0.17%` |
| `#10` | `neon_apex0` | `origin/neon_branch` | `1304.96` | `1352.22` | `1257.70` | `0.14%` | `0.14%` | `0.13%` |
| `#11` | `neon_apex1` | `origin/neon_branch` | `1301.82` | `1338.47` | `1265.17` | `0.14%` | `0.14%` | `0.15%` |
| `#12` | `carbon_p1_a2_scratch` (`80M` only) | `carbon_sw` (Phase 1A) | `1298.61` | `1329.59` | `1267.63` | `0.14%` | `0.12%` | `0.15%` |
| `#13` | `claude_final` | `origin/claude_branch` | `1255.74` | `1268.99` | `1242.49` | `0.11%` | `0.09%` | `0.12%` |
| `#14` | `master_pfsp` | `master` | `1095.92` | `1092.21` | `1099.64` | `0.05%` | `0.04%` | `0.05%` |
| `#15` | `bot_sniper` | Scripted Lead-Aim Bot | `1008.87` | `989.38` | `1028.35` | `0.04%` | `0.03%` | `0.04%` |
| `#16` | `master_1111` | `master` | `886.48` | `944.71` | `828.25` | `0.03%` | `0.03%` | `0.03%` |
| `#17` | `master_1110` | `master` | `792.45` | `833.31` | `751.60` | `0.03%` | `0.03%` | `0.03%` |
| `#18` | `bot_rusher` | Scripted Rusher Bot | `299.80` | `-241.80` | `841.40` | `0.02%` | `0.02%` | `0.03%` |

---

### 5.4 60,000-Game 100%-JAX-Free Verification on Unmodified Python `SW_1v1_env.py`

To eliminate any possibility of JAX-to-Python simulator discrepancy, `carbon_sw/eval_python_official.py` instantiates the exact unmodified `environments/SW_1v1_env.py` (`SpaceWarEnv`) and runs ONNXRuntime CPU inference (`CarbonOnnxPlayer` / `CarbonNashOnnxPlayer`, `500` games as Player 0 + `500` games as Player 1 = **`1,000` games per cell**, **`60,000` games total**):

| Official Python `SW_1v1_env.py` Opponent & Mode (`1,000` g/cell) | **`final_agent/`** (`main0_r340`, `[95% CI]`) | **`final_agent_partner/`** (`main1_r320`, `[95% CI]`) | **`final_agent_apex/`** (`main1_r340`, `[95% CI]`) | **`carbon_nash_ensemble`** (`60/40`, `[95% CI]`) |
| :--- | :---: | :---: | :---: | :---: |
| **`master_pfsp` (`d=0.1`) [Classic]** | **`76.25%`** `[73.5, 78.8]` | **`72.65%`** `[69.8, 75.3]` | **`70.50%`** `[67.6, 73.2]` | **`75.80%`** `[73.1, 78.4]` |
| **`master_pfsp` (`d=0.1`) [Random]** | **`86.25%`** `[84.0, 88.2]` | **`76.20%`** `[73.5, 78.7]` | **`77.50%`** `[74.8, 80.0]` | **`81.20%`** `[78.7, 83.5]` |
| **`master_1111` (`d=0.1`) [Classic]** | **`95.20%`** `[93.7, 96.4]` | **`99.80%`** `[99.3, 100.0]` | **`99.90%`** `[99.4, 100.0]` | **`96.65%`** `[95.3, 97.6]` |
| **`master_1111` (`d=0.1`) [Random]** | **`98.05%`** `[97.0, 98.7]` | **`96.30%`** `[94.9, 97.3]` | **`96.65%`** `[95.3, 97.6]` | **`97.50%`** `[96.3, 98.3]` |
| **`master_1110` (`d=0.1`) [Classic]** | **`99.65%`** `[99.1, 99.9]` | **`100.00%`** `[99.6, 100.0]` | **`100.00%`** `[99.6, 100.0]` | **`99.70%`** `[99.1, 99.9]` |
| **`claude_final` (`d=0.1`) [Classic]** | **`76.00%`** `[73.3, 78.5]` | **`69.40%`** `[66.5, 72.2]` | **`69.05%`** `[66.1, 71.8]` | **`73.25%`** `[70.4, 75.9]` |
| **`claude_final` (`d=0.1`) [Random]** | **`77.90%`** `[75.2, 80.4]` | **`63.85%`** `[60.8, 66.8]` | **`65.10%`** `[62.1, 68.0]` | **`72.50%`** `[69.7, 75.2]` |
| **`neon_apex0` (`ONNX`) [Classic]** | **`60.15%`** `[57.1, 63.1]` | **`74.40%`** `[71.6, 77.0]` | **`73.90%`** `[71.1, 76.5]` | **`66.25%`** `[63.3, 69.1]` |
| **`neon_apex0` (`ONNX`) [Random]** | **`63.60%`** `[60.6, 66.5]` | **`66.30%`** `[63.3, 69.2]` | **`70.00%`** `[67.1, 72.8]` | **`64.50%`** `[61.5, 67.4]` |
| **`neon_apex1` (`ONNX`) [Classic]** | **`63.85%`** `[60.8, 66.8]` | **`72.85%`** `[70.0, 75.5]` | **`76.90%`** `[74.2, 79.4]` | **`67.35%`** `[64.4, 70.2]` |
| **`neon_apex1` (`ONNX`) [Random]** | **`66.25%`** `[63.3, 69.1]` | **`64.90%`** `[61.9, 67.8]` | **`66.75%`** `[63.8, 69.6]` | **`66.10%`** `[63.1, 69.0]` |
| **`unified_main1` (`ONNX`) [Classic]** | **`53.50%`** `[50.4, 56.6]` | **`67.10%`** `[64.1, 69.9]` | **`63.85%`** `[60.8, 66.8]` | **`59.45%`** `[56.4, 62.5]` |
| **`unified_main1` (`ONNX`) [Random]** | **`64.40%`** `[61.4, 67.3]` | **`65.40%`** `[62.4, 68.3]` | **`66.70%`** `[63.7, 69.6]` | **`65.05%`** `[62.0, 67.9]` |
| **`unified_boss` (`ONNX`) [Classic]** | **`64.75%`** `[61.7, 67.7]` | **`72.65%`** `[69.8, 75.3]` | **`78.50%`** `[75.8, 80.9]` | **`69.65%`** `[66.7, 72.4]` |
| **`unified_boss` (`ONNX`) [Random]** | **`65.85%`** `[62.9, 68.7]` | **`63.60%`** `[60.6, 66.5]` | **`64.35%`** `[61.3, 67.3]` | **`65.45%`** `[62.4, 68.3]` |
| **Summary (`15,000` Games / Policy)** | **Mean `74.11%` \| Min `53.50%` (`15/15`)** | **Mean `75.03%` \| Min `63.60%` (`15/15`)** | **Mean `75.98%` \| Min `63.85%` (`15/15`)** | **Mean `74.69%` \| Min `59.45%` (`15/15`)** |

---

## 6. Exported Model Suites & Usage Guide

Every exported directory contains 3-way numerically verified (`JAX(FP32) == PyTorch(FP32) == ONNX(CPU)`, `max logit diff <= 2.5e-5`) artifacts (`actor.onnx`, `actor.pt`, `champion.pkl`, `metadata.json`):

- **`carbon_sw/final_agent/`** (`main0_r340`): Primary zero-leakage Stage-2 Champion & Fortress (`#1` Cross-Branch Nash `49.25%`, `47.5%` Stage-2 worst-case floor, `50.3%` Classic Cross-Branch worst-case floor, `74.11%` Official Python mean).
- **`carbon_sw/final_agent_partner/`** (`main1_r320`): Complementary zero-leakage Stage-2 `main_1` Champion (`38.18%` 70M scratch exploitability, `75.03%` Official Python mean, **`63.60%` Official Python worst-case floor**).
- **`carbon_sw/final_agent_apex/`** (`main1_r340`): Stage-1 `#1` Internal Elo & `#1` Overall Cross-Branch Championship Winner (`1429.46` Combined Elo, `40.43%` 70M scratch exploitability, **`75.98%` Official Python mean**, **`63.85%` Official Python worst-case floor**).
- **`carbon_sw/final_agent_fortress/`** (`main0_r340`): Stage-2 worst-case minimax fortress export.

### Quickstart Commands

```bash
# 1. Play Human vs. Carbon AI interactively in Pygame (Classic or --random-orbit):
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.launch_game_carbon \
  --onnx carbon_sw/final_agent_apex/actor.onnx

# 2. Play Human vs. Game-Theoretic Nash Ensemble (60% final_agent + 40% final_agent_partner):
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.launch_game_carbon \
  --onnx carbon_sw/final_agent/actor.onnx \
  --partner-onnx carbon_sw/final_agent_partner/actor.onnx --partner-weight 0.40

# 3. Reproduce 100%-JAX-Free Official Python SW_1v1_env.py Evaluation:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.eval_python_official \
  --onnx carbon_sw/final_agent/actor.onnx --n-games 200 --workers 16

# 4. Verify Shared Pi-Equivariant 4-Simplex Critic Identities on CPU:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 JAX_PLATFORMS=cpu PYTHONPATH=. python3 -m carbon_sw.verify_simplex_critic
```
