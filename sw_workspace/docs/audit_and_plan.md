# SpaceWar! (`rllib_sw`) Audit, Monitoring Infrastructure & 24-Hour Development Plan

## 1. Environment & Hardware Discovery
- **Accelerator**: Google Cloud **TPU v5e-1** (16 GiB HBM, `jax 0.11.2`, `optax 0.2.8`, `flax 0.11.2`, `torch_tpu 0.2.0`)
- **Host**: 24-core AMD EPYC 7B13 CPU, 47 GiB RAM, 226 GiB disk
- **Key Strategic Insight**: Running unmodified CPU RLlib on 24 cores with 30 PPO epochs would yield only ~50–90M steps over 24h. By porting the **exact** `SW_1v1_env` physics/observations and release checkpoints to JAX on TPU v5e-1 (verified to `< 6.2e-6` obs error, `< 1.6e-5` missile error, `< 4.3e-4` logit error vs PyTorch `checkpoints_release/pfsp`), we achieve **~310,000 env steps/sec (~620,000 agent steps/sec, ~495 complete games/sec)** — over **1.1 billion env steps/hour** — while maintaining **100% unmodified `SW_1v1_env` compatibility** and exporting final agents back to PyTorch, RLlib, and ONNX.

---

## 2. Autonomous Monitoring & Heartbeat Infrastructure (Completed)
Implemented in `/content/sw_workspace/monitor/`:
- [usage_monitor.py](file:///content/sw_workspace/monitor/usage_monitor.py): Safe TPU-non-locking monitor querying `tpu-info` (PID, HBM GiB, duty cycle, TensorCore util), `psutil` (CPU/RAM/disk/active worker RSS & uptime), `/sys/fs/cgroup/memory.events` (OOM detection), elapsed vs 23.5h budget, and active experiment heartbeats with automatic alerts for stalls (>10m), crashes, OOMs, NaNs, and entropy collapse.
- [heartbeat_writer.py](file:///content/sw_workspace/monitor/heartbeat_writer.py): Atomic `heartbeat.json` + append-only `metrics.jsonl` writer used by every training run.
- [telemetry_daemon.py](file:///content/sw_workspace/monitor/telemetry_daemon.py): Background 60s telemetry sampler logging to [telemetry.jsonl](file:///content/sw_workspace/monitor/telemetry.jsonl).
- **Active Heartbeat Cron**: Scheduled via Antigravity `schedule` (`*/20 * * * *`, up to 75 iterations = 25h) to wake up automatically, inspect [usage_monitor.py](file:///content/sw_workspace/monitor/usage_monitor.py), verify learning health & tournament metrics, prune weak runs, and launch subsequent phases.

---

## 3. Audit of Bugs & Invalidated Assumptions in `rllib_sw`

### A. Training & PPO Recipe Issues
1. **Hidden `num_epochs = 30` (RLlib default!)**: Neither [run_training.py](file:///content/rllib_sw/run_training.py) nor [run_training_MA.py](file:///content/rllib_sw/run_training_MA.py) sets `num_epochs`. Confirmed via `obs_norm` counts in `checkpoints_release/{1110,1111,pfsp}` (`1.59e9`, `2.98e9`, `9.71e9` = `iters * 65536 * 30`). Doing 30 passes per batch causes severe batch overfitting and plasticity loss, which forced the author to use an ultra-low `lr=3e-5`, high `clip_param=0.3`, virtually disabled `grad_clip=100.0`, and **10% rollout dropout** to prevent collapse.
   - *Fix*: Standard 3–4 PPO epochs, `lr ~ 3e-4` with cosine annealing, `grad_clip = 0.5`, AdamW (`1e-4`), `dropout = 0.0` (eliminating train/eval mismatch).
2. **Short GAE Horizon (`lambda_ = 0.8`) vs Missile Flight Time (`19.2` steps)**: At `speed=5` and `MISSILE_LIFE=96` ticks, a missile flies for **19.2 decision steps**. With `lambda_=0.8`, `0.8^19.2 = 0.0138` — 98.6% of Monte Carlo credit for firing a killing shot is bootstrapped away! Even the author's own HP search ([trial_info_v3.csv](file:///content/rllib_sw/hyperparameter_opt/analysis/trial_info_v3.csv)) preferred `lambda_ ~ 0.977`.
   - *Fix*: Ablate `lambda_ ∈ {0.95, 0.97}` and `gamma ∈ {0.997, 0.998, 0.999}`.
3. **`ObsNorm` Weight Crushing & Feature Zeroing ([obs_norm.py](file:///content/rllib_sw/classes/obs_norm.py))**:
   - On iteration 1, velocity std drops from dummy `1.0` to `~0.0015`; line 46 multiplies `emb.weight[:, vel] *= 0.0015/1.0`, shrinking velocity embedding weights by ~600× while leaving Adam's second moment unscaled.
   - Line 49 zeroes `emb.weight[:, ~active] = 0` for inactive features in Stages 1–2 (`opponent.h_reload`, `opponent.in_hspace`), leaving visibly depressed column norms (`0.37`, `0.44` vs `~1.5`) even in the released `pfsp` checkpoint!
   - *Fix*: Exact deterministic physics-scale normalization (`v * 500`, `v_m * 250`, positions `x2`) — zero drift, zero weight surgery, zero dead features from step 0.
4. **Actor Frozen During PFSP Cloning & Stale EnvRunner Critic**:
   - `--vf-cold-start 25000` freezes the actor for ~104 iterations (`25000 / 240`), yet [pfsp_callback.py](file:///content/rllib_sw/callbacks/pfsp_callback.py) ignores `vf_cold_start` and clones the frozen actor at iters 50 & 100.
   - `clone_agent` calls `algorithm.get_module(to_clone)` (EnvRunner copy without trained critic weights — confirmed by `critic obs_norm count = 0` and default init `vf` weights inside `checkpoints_release/pfsp`).

### B. Self-Play, PFSP & Evaluation Flaws ([pfsp_callback.py](file:///content/rllib_sw/callbacks/pfsp_callback.py))
5. **Draws Ignored as Wins/Half-Wins**: In `on_sample_end`, draws increment `match_count` but neither player's `win_count`. An opponent forcing 90% draws + 10% losses gets `wr[opp][main] = 0.10` (PFSP weight `0.01`), so PFSP stops training against opponents it cannot beat!
   - *Fix*: Draw-aware PFSP (`score = (wins + 0.5*draws) / matches`), mixing hard-PFSP `(1-score)^2`, variance-PFSP `score*(1-score)`, and exploration floor.
6. **No Exploiters & Star-Graph Stale Bradley-Terry**: `checkpoints_release/pfsp` used plain PFSP without AlphaStar Main Exploiters or League Exploiters, and tracked BT only on decaying star-graph counts (historical agents never played each other).
   - *Fix*: Full **AlphaStar-style League** with multiple Main Agents, Main Exploiters, League Exploiters, exact TPU round-robin tournaments, Bradley-Terry + **Nash Equilibrium (PSRO)** meta-strategy weighting, and dedicated **Red-Team Exploitability Testing**.

### C. Architecture & Credit-Assignment Bottlenecks ([attention_encoder.py](file:///content/rllib_sw/classes/attention_encoder.py))
7. **Mean-Pool Ship Dilution Bug**: `AttentionEncoder` mean-pools across ALL tokens (`self`, `opponent`, + up to 12+ missiles). During firefights, `self` and `opponent` representations are diluted by 5–10×! (Also `CLS_TOKEN` indexing at line 210 uses raw dict key index `i`, which breaks when repeated spaces precede `self` or are empty.)
   - *Fix*: **Entity-Preserving Multi-Slot Readout** concatenating `[h_self, h_opp, mean_mf, max_mf, mean_mh, max_mh]` after **2 Pre-LN Transformer layers** — zero ship dilution, and `max` pool explicitly isolates the most lethal incoming missile.
8. **Missing In-Model Physics Geometry**: Computed **purely inside the model from unmodified `SW_1v1_env` obs**: exact Newtonian orbital energy $E$, angular momentum $L$, **Keplerian periapsis** $r_p$ (instant star-crash predictor for both ships), **gravity-compensated lead-aim intercept**, **missile CPA $(t^*, d_{\text{cpa}}, \text{threat})$** to both ships, and exact next-hyperspace survival probability (`max(h_charges - 1, 0) / 8`, catching the 100% lethal final jump).
9. **Action Space Factorization**: `MultiDiscrete([2, 3, 2, 2])` has only **24 joint actions** (`2×3×2×2`)! Assuming independence prevents correlated policies (e.g., "turn-left+shoot OR turn-right+thrust", "thrust-dodge OR hyperspace, never both"). We will directly ablate **Factorized (9 logits)** vs **Joint `Discrete(24)`** (24 logits).
10. **Critic Variance & EPPO Instability**: Unbounded `exp()` in Normal-Inverse-Gamma EPPO caused instability. Replacing it with a **Privileged Antisymmetric 21-bin HL-Gauss Distributional Critic** ($V_{\text{logits}}(s_0,s_1,t,\text{id}_0,\text{id}_1) = \frac{1}{2}(f_0 + \text{reverse}(f_1))$) enforces exact zero-sum symmetry, gives the critic `time_remaining` and opponent ID, and stabilizes value learning.
11. **Environment Nuance Note**: `gr_helper` in [SpaceWar_objects.py](file:///content/rllib_sw/environments/SpaceWar_objects.py) has a `tan(±90°)` cancellation artifact in float32 (exact limit derived cleanly without `tan()` in our JAX port); `Missile.get_obs` lacks a `dist == 0` guard. All evaluations run strictly against the **unmodified canonical `SW_1v1_env`** observation/action spec, and `checkpoints_release/{1110,1111,pfsp}` are **strictly held out** (never trained against!).

---

## 4. 24-Hour Autonomous Execution Roadmap
| Phase | Window | Objective |
|---|---|---|
| **P0: Setup & Baselines** | 0.0–1.5h | Monitoring/heartbeat, exact JAX env/model verification (`<1e-5`), baseline round-robin tournament of `pfsp`, `1111`, `1110`, scripted bots on Classic Start & Random Orbits. |
| **P1: Controlled Ablations** | 1.5–5.0h | Rapid 150M-step TPU ablations (~8–12 min each): (1) PPO fixes on original arch, (2) Entity-v2 + Physics Features, (3) Joint-24 vs MultiDiscrete, (4) HL-Gauss + Antisymmetric Critic, (5) Feedforward vs GRU, (6) Single-player warmstart vs direct 1v1, (7) Model scale (`d=128/192/256`). |
| **P2: AlphaStar League at Scale** | 5.0–15.0h | Multi-billion-step league with Main Agents + Main Exploiters + League Exploiters + draw-aware PFSP & PSRO/Nash meta-solver + scripted diversity bots. |
| **P3: Red-Teaming & Hardening** | 15.0–20.5h | Train fresh dedicated exploiters from scratch against frozen champions to quantify exploitability; consolidate & harden best response against all discovered exploits with large-batch LR annealing. |
| **P4: Export & Canonical Python Eval** | 20.5–23.5h | Export champion to PyTorch, RLlib checkpoint (with clean `rllib_sw` integration), and ONNX; verify 1,000+ games on unmodified Python `SW_1v1_env` vs `pfsp`, `1111`, `1110`, bots, and exploiters. |
