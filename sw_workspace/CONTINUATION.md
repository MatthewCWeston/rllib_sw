# Seamless Continuation Guide (`neon_branch`)

> **Snapshot Timestamp**: `2026-11-30T10:37Z` (`+12.76h` elapsed / `10.74h` remaining in 23.5h TPU v5e-1 budget)  
> **Hardware**: TPU v5e-1 (15.75 GiB HBM), 47 GiB RAM, Linux Python 3.13 (`jax 0.11.2`, `flax 0.11.2`, `optax 0.2.8`, `torch 2.14.1+cpu`, `onnxruntime 1.32.0`).  
> **Strict Rule**: NEVER train against `checkpoints_release/{1110, 1111, pfsp}` — they are strictly held-out evaluation benchmarks. Never modify `environments/SW_1v1_env.py` rules/observations.

---

## 1. Completed Work & Key Empirical Findings

### Verified Exact JAX Engine & Monitoring
- `sw_workspace/env/spacewar_jax.py`: Exact JAX port of `SW_1v1_env` / `SW_1v1_env_singleplayer` (verified via `env/verify_env.py`: `max_obs_err=6.19e-6`, `max_logit_err=4.29e-4` vs PyTorch `pfsp`; 309k env_steps/sec rollout).
- `sw_workspace/models/original_arch_jax.py`: Exact FP32-matmul JAX port of `checkpoints_release/{1110, 1111, pfsp}`.
- `sw_workspace/monitor/`: TPU-non-locking `usage_monitor.py` (`tpu-info` + `psutil` + cgroup OOM counter), `heartbeat_writer.py`, `telemetry_daemon.py`, plus full `telemetry.jsonl` & `heartbeat_log.md`.
- `sw_workspace/docs/audit_and_plan.md`: Full audit of `rllib_sw` bugs/invalidated assumptions (hidden RLlib default `num_epochs=30`, `lambda_=0.8` 5-step horizon vs 19.2-step missile flight, `ObsNorm` drift/surgery bugs, draw-blind PFSP, mean-pooling token dilution, hyperspace decrement-before-survival rule).

### Phase 1 & 1B Controlled Ablations + Round-Robin Tournament (`eval/phase1_tournament.json`, 93,184 games)
| Rank | Agent | Avg Elo | Classic Elo | Random Elo | Key Takeaway |
|---:|---|---:|---:|---:|---|
| 1 | **`ab3_entity_v2_joint24`** | **1343.2** | 1357.1 | **1329.2** | **+171 Elo** vs `pfsp` (`84.4% C / 70.7% R`, `70.4%` Classic Nash weight) |
| 2 | **`ab6_sp_stage2`** | **1333.3** | **1361.7** | 1304.9 | Strong non-transitivity; crushes `ab5_gru` (77.8% C) & `ab2` (73.3% C) |
| 3 | **`ab8_v2_j24_fixed_scalar`** | **1320.3** | 1317.9 | 1322.6 | **+64.0 Elo** over HL-Gauss `ab7` (`1256.3`), `#1` vs `pfsp` Random (`71.8%`) |
| 4 | `ab5_entity_v2_gru_j24` | 1298.1 | 1285.3 | 1310.9 | Feedforward `ab3` outperformed 16-step BPTT GRU |
| 5 | `ab6_sp_warmstart_1v1` | 1295.8 | 1305.6 | 1286.0 | Beats `ab6_sp_stage2` (`55.4% C / 65.0% R`) |
| 6 | `ab7_v2_j24_fixed_hl` | 1256.3 | 1260.1 | 1252.5 | Scalar antisymmetric critic decisively beat HL-Gauss |
| 7 | `ab2_entity_v2_md` | 1247.7 | 1247.2 | 1248.2 | Joint-24 (`ab3`) gave **+95.5 Elo** over MultiDiscrete (`ab2`) |
| 8 | `ab1_orig_fixed_ppo` | 1220.9 | 1238.3 | 1203.4 | Author's exact arch + fixed PPO/norm: **+48.5 Elo** over 320M-step `pfsp` in 60M steps |
| 9–10 | `pfsp_greedy` / `pfsp` | 1174.0 / 1172.4 | 1156.1 / 1147.8 | 1191.8 / 1197.1 | Held-out release benchmark |
| 11 | `ab4_entity_v2_nophys` | 1138.4 | 1146.2 | 1130.7 | In-model physics features are worth **+205 Elo** |
| — | `ab9_v2_j24_wide` (3L `d=192`) | — | — | — | Stopped early @11.5M: 2.4× slower (`8.5k` vs `20.5k sps`), noisier KL (`0.031`), `-23.7% C` vs `ab8` |

**Winning Compute-Optimal Architecture**: `entity_v2` (`d_model=128`, `num_layers=2`, `num_heads=4`, `ff_dim=512`, `head_hidden=256`, `use_physics_features=True`, `action_mode="joint24"`, `use_gru=False`, **scalar antisymmetric critic**, native TPU BF16 + exact FP32 VPU short-sequence attention).

### Phase 2 Status (`league_v2` — Precision AlphaStar League, Round 61/155, 231.9M env steps)
- `league_v1` (stopped @r36): Diagnosed `lr=2e-4` & `ent_coef=0.0025` as too hot for converged elites (`kl=0.022`, `ent` rose `0.84 -> 1.14`).
- `league_v2` trajectory (`lr=8e-5 -> 1.2e-5`, `clip=0.15`, `ent_coef=0.0010 -> 0.00015`, `exp_lr=1.5e-4`, `exp_ent_coef=0.0015`, `random_orbit_prob=0.50`, `21.9k sps`, `3.90/15.75 GiB` HBM):
  | Round | Steps | `ent (m0,m1)` | `kl` | `BT (m0,m1)` | `main_0` vs `pfsp` (C / R / C-G / Sniper) | `main_1` vs `pfsp` (C / R / C-G / Sniper) |
  |---:|---:|---:|---:|---:|---|---|
  | 10 | 38.0M | 0.86, 0.90 | 0.0078 | 1.17, 1.08 | 88.1% / 69.3% / **89.6%** / 86.3% | 68.5% / 68.8% / 68.4% / 83.0% |
  | 20 | 76.0M | 0.85, 0.83 | 0.0078 | **1.20**, 1.00 | 84.0% / 69.7% / 89.3% / 81.0% | 67.6% / 67.6% / **79.3%** / 86.3% |
  | 30 | 114.0M | 0.77, 0.79 | 0.0075 | 1.10, 0.98 | 88.5% / 70.3% / 85.7% / 77.5% | 71.9% / 64.1% / 72.1% / **87.7%** |
  | 40 | 152.0M | 0.76, 0.76 | 0.0071 | 1.09, 0.97 | **90.4%** / 74.0% / 88.7% / 69.1% | 67.4% / 68.5% / 78.3% / 86.5% |
  | 50 | 190.1M | 0.74, 0.74 | 0.0068 | 1.08, 1.03 | 86.9% / 72.9% / 85.2% / 71.1% | 74.4% / 69.1% / 61.1% / 81.2% |
  | **60** | **228.1M** | **0.71, 0.70** | **0.0063** | **1.13, 1.14** | **89.1% / 74.4% / 88.1% / 84.2%** | **75.4% / 70.1% / 70.3% / 87.5%** |

- **Saved Live Checkpoints & Harvested Exploiters** in `sw_workspace/experiments/league_v2/`:
  - `best.pkl` (r=40: `90.4% C / 74.0% R`), `main_0_latest.pkl` (r=60: `89.1% C / 74.4% R / 84.2% sniper`), `main_1_latest.pkl` (r=60: `75.4% C / 70.1% R / 87.5% sniper`, `bt=1.14`), `nash_latest.pkl` (r=60 BT leader), `milestone_r040.pkl`.
  - `pool_snapshots/`: 4 harvested League Exploiters (`mexp_r016.pkl`, `lexp_r020.pkl`, `mexp_r032.pkl`, `lexp_r040.pkl`) + 4 historical Main milestones (`main0_r020.pkl`, `main1_r020.pkl`, `main0_r040.pkl`, `main1_r040.pkl`), each ~2.8 MB and directly loadable via `--init-ckpts` or `--extra-opps`.
- **Verified PyTorch & ONNX Exports** (`< 1e-5` max logit err vs JAX FP32):
  - `sw_workspace/checkpoints_export/league_v2_r40_best/{actor.pt, actor.onnx}` (`90.4% C / 74.0% R`)
  - `sw_workspace/checkpoints_export/league_v2_r60_main0/{actor.pt, actor.onnx}` (`89.1% C / 74.4% R / 84.2% sniper`)
  - `sw_workspace/checkpoints_export/league_v2_r10/{actor.pt, actor.onnx}`

---

## 2. Exact Commands to Resume Seamlessly (If Machine Is Deleted)

### Step 0: Environment Bootstrap (on a fresh TPU v5e-1 VM)
```bash
git clone -b neon_branch https://github.com/MatthewCWeston/rllib_sw.git /content/rllib_sw
bash /content/rllib_sw/sw_workspace/setup_continue.sh
# Start 60s background telemetry daemon:
python3 /content/sw_workspace/monitor/telemetry_daemon.py 60 &
```
*(Remember: ONLY ONE process may hold `/dev/vfio/0` on TPU v5e-1 at a time. Use `JAX_PLATFORMS=cpu` for CPU verification/export while TPU training is running.)*

### Step 1: Continue Phase 2 Precision AlphaStar League (Remaining ~95 rounds ≈ 4.5h)
Initializes `main_0` & `main_1` directly from Round-60 checkpoints (`main_0_latest.pkl`, `main_1_latest.pkl`) and immediately restores ALL 4 harvested League Exploiters + historical milestones + Phase 1 elites into the Round-1 pool, continuing the exact cosine-annealed schedule (`lr=5.5e-5 -> 1e-5`, `ent_coef=0.00065 -> 0.00015`):
```bash
python3 /content/sw_workspace/train/league_jax.py \
  --run-id league_v2_cont \
  --init-ckpts \
    /content/sw_workspace/experiments/league_v2/main_0_latest.pkl \
    /content/sw_workspace/experiments/league_v2/main_1_latest.pkl \
    /content/sw_workspace/experiments/league_v2/best.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/mexp_r016.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/lexp_r020.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/mexp_r032.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/lexp_r040.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/main0_r020.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/main1_r020.pkl \
    /content/sw_workspace/experiments/ab3_entity_v2_joint24/best.pkl \
    /content/sw_workspace/experiments/ab8_v2_j24_fixed_scalar/best.pkl \
    /content/sw_workspace/experiments/ab6_sp_stage2/best.pkl \
    /content/sw_workspace/experiments/ab6_sp_warmstart_1v1/best.pkl \
    /content/sw_workspace/experiments/ab7_v2_j24_fixed_hl/best.pkl \
  --critic-mode scalar \
  --total-rounds 95 \
  --main-updates-per-round 15 \
  --exp-updates-per-round 14 \
  --num-envs 1024 \
  --sp-envs 384 \
  --rollout-steps 64 \
  --minibatch-size 4096 \
  --ppo-epochs 3 \
  --lr 5.5e-5 \
  --exp-lr 1.5e-4 \
  --clip-param 0.15 \
  --ent-coef 0.00065 \
  --ent-coef-end 0.00015 \
  --exp-ent-coef 0.0015 \
  --exp-max-rounds 16 \
  --exp-win-thresh 0.58 \
  --random-orbit-prob 0.50 \
  --asym-res-prob 0.15 \
  --max-pool-size 64 \
  --snapshot-every-rounds 4 \
  --eval-every-rounds 10 \
  --eval-games 256 \
  --seed 2028
```
*(If continuing on this SAME VM where `league_v2` is still running as `task-570`, simply let `league_v2` finish all 155 rounds — ~4.5h left!)*

### Step 2: Phase 3A — Adversarial Red-Team Exploitability Audit (~2.0h)
Measure worst-case exploitability of BOTH the author's release `pfsp` baseline and our Phase 2 League Champion (`CHAMP` = best of `nash_latest.pkl`, `main_0_latest.pkl`, `best.pkl`):
```bash
# 1) Baseline exploitability of release pfsp (40M steps, ~33 min)
python3 /content/sw_workspace/train/redteam_exploiter.py \
  --run-id rt_vs_release_pfsp \
  --target /content/rllib_sw/checkpoints_release/pfsp \
  --target-is-release \
  --critic-mode scalar \
  --total-env-steps 40000000 \
  --random-orbit-prob 0.50

# 2) Red-Team Exploiter #1 (50/50 Classic+Random) vs League Champion (50M steps, ~40 min)
python3 /content/sw_workspace/train/redteam_exploiter.py \
  --run-id rt_vs_league_5050 \
  --target "$CHAMP" \
  --critic-mode scalar \
  --total-env-steps 50000000 \
  --random-orbit-prob 0.50

# 3) Red-Team Exploiter #2 (Classic Start Opening Specialist) vs League Champion (40M steps, ~33 min)
python3 /content/sw_workspace/train/redteam_exploiter.py \
  --run-id rt_vs_league_classic \
  --target "$CHAMP" \
  --critic-mode scalar \
  --total-env-steps 40000000 \
  --random-orbit-prob 0.0
```

### Step 3: Phase 3B — Hardening Consolidation & Post-Hardening Audit (~1.8h)
```bash
# Fine-tune champion against full League pool + ALL harvested Red-Team Exploiters (80M steps, ~65 min)
python3 /content/sw_workspace/train/harden_champion.py \
  --run-id final_hardened \
  --init-ckpt "$CHAMP" \
  --league-pool /content/sw_workspace/experiments/league_v2_cont/league_pool.pkl \
  --extra-opps \
    /content/sw_workspace/experiments/rt_vs_league_5050/best_exploiter.pkl \
    /content/sw_workspace/experiments/rt_vs_league_classic/best_exploiter.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/mexp_r016.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/lexp_r020.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/mexp_r032.pkl \
    /content/sw_workspace/experiments/league_v2/pool_snapshots/lexp_r040.pkl \
  --total-env-steps 80000000 \
  --lr 5e-5 \
  --ent-coef 0.0006 \
  --ent-coef-end 0.00012 \
  --random-orbit-prob 0.50

# Verify post-hardening exploitability dropped (40M steps, ~33 min)
python3 /content/sw_workspace/train/redteam_exploiter.py \
  --run-id rt_vs_hardened_final \
  --target /content/sw_workspace/experiments/final_hardened/best.pkl \
  --critic-mode scalar \
  --total-env-steps 40000000 \
  --random-orbit-prob 0.50 \
  --seed 9999
```

### Step 4: Phase 4 — Final Export & 100%-JAX-Free Unmodified Python Verification (~1.5h)
```bash
# Export verified PyTorch (.pt) & ONNX (.onnx) champion (< 1e-4 max logit err vs JAX FP32)
JAX_PLATFORMS=cpu python3 /content/sw_workspace/models/export_rllib_onnx.py \
  --ckpt /content/sw_workspace/experiments/final_hardened/best.pkl \
  --out-dir /content/sw_workspace/final_agent

# Canonical 1,000-game 100%-JAX-free verification on exact unmodified SW_1v1_env.py
for ro in 0.0 1.0; do
  python3 /content/sw_workspace/eval/verify_python_env.py \
    --agent-a /content/sw_workspace/final_agent/actor.onnx \
    --agent-b /content/rllib_sw/checkpoints_release/pfsp \
    --games 1000 --random-orbit-prob $ro --workers 16 --seed 2026
done
```
And run a 1,024-game/pair Final TPU Round-Robin Tournament across Final Champion, Phase 2 milestones, Red-Team Exploiters, Phase 1 winners, `pfsp`, `pfsp_greedy`, `1111`, `1110`, `bot_sniper`, `bot_rusher`, `bot_random`!
