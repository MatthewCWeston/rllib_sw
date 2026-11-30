# Seamless Continuation Guide (`neon_branch`)

> **Snapshot Timestamp**: `2026-11-30T17:52Z` (`+20.0h` elapsed / `3.5h` remaining in 23.5h TPU v5e-1 budget)  
> **Hardware**: TPU v5e-1 (15.75 GiB HBM), 47 GiB RAM, Linux Python 3.13 (`jax 0.11.2`, `flax 0.11.2`, `optax 0.2.8`, `torch 2.14.1+cpu`, `onnxruntime 1.32.0`).  
> **Strict Rule**: NEVER train against `checkpoints_release/{1110, 1111, pfsp}` — they are strictly held-out evaluation benchmarks. Never modify `environments/SW_1v1_env.py` rules/observations.

---

## 1. Completed Work & Key Empirical Findings

### Verified Exact JAX Engine & Monitoring
- `sw_workspace/env/spacewar_jax.py`: Exact JAX port of `SW_1v1_env` / `SW_1v1_env_singleplayer` (verified via `env/verify_env.py`: `max_obs_err=6.19e-6`, `max_logit_err=4.29e-4` vs PyTorch `pfsp`; 309k env_steps/sec rollout).
- `sw_workspace/models/original_arch_jax.py`: Exact FP32-matmul JAX port of `checkpoints_release/{1110, 1111, pfsp}`.
- `sw_workspace/models/export_rllib_onnx.py` & `rllib_bridge.py`: Verified `< 1.0e-5` max logit error JAX(FP32)==PyTorch(FP32)==ONNX; 100%-JAX-free evaluation verified via `eval/verify_python_env.py` on unmodified `SW_1v1_env.py`.
- `sw_workspace/monitor/`: TPU-non-locking `usage_monitor.py`, `heartbeat_writer.py`, `telemetry_daemon.py`, plus full `telemetry.jsonl` & `heartbeat_log.md` (0 OOMs over 20.0h!).

### Phase 1 & 1B Controlled Ablations (`eval/phase1_tournament.json`, 93,184 games)
- **Winning Compute-Optimal Architecture**: `entity_v2` (2L Pre-LN Transformer, `d_model=128`, `num_heads=4`, `ff_dim=512`, `head_hidden=256`, entity-preserving 6-slot readout, in-model Newtonian/Keplerian + lead-aim + missile CPA physics features, `action_mode="joint24"`, feedforward stateless, **scalar antisymmetric privileged critic**, native TPU BF16 + FP32 VPU short-sequence attention).
- **Ablation Elo Gains**: Fixed PPO/norm alone (`+48.5` over 320M `pfsp`), In-model physics (`+205 Elo`), Joint-24 action space (`+95.5 Elo`), Scalar antisymmetric critic vs HL-Gauss (`+64.0 Elo`), Feedforward > GRU (`+45.1 Elo`), 2L `d=128` > 3L `d=192` (`ab9` 2.4× slower, noisier KL).

### Phase 2 Precision AlphaStar League (`league_v2` — COMPLETED 155/155 rounds, 589.2M env steps / ~884M learner frames)
- `21.85k sps`, `3.90/15.75 GiB` HBM, 0 OOMs. Cosine schedule `lr=8e-5 -> 1.2e-5`, `clip=0.15`, `ent_coef=0.0010 -> 0.00015`.
- Held-out `pfsp` peaks: `91.6%` Classic (r=100), `92.0%` C-Greedy (r=140), `79.3–80.3%` Random Orbits (r=110–130), `93.0%` vs `bot_sniper` (r=150).
- **Phase 2 Champion Selection Round-Robin Tournament (14 agents × 512 games/pair = 93,184 games)**:
  - **#1 Undisputed Phase 2 Champion: `lg_main0_final` (`league_v2/main_0_latest.pkl`)**: **Avg Elo 1345.5** (`Classic 1362 [64.5% Nash]` | `Random 1329 [61.9% Nash]`), **+253 Elo over `pfsp` (1092.5)**, **+53.5 Elo over `ab3` (1292.0)**, won 25/26 head-to-head matchups (`13-0` Random, `12-0-1` Classic; `87.4% C / 72.1% R` vs `pfsp`, `97.9% C / 91.7% R` vs `1111`, `90.0% C / 78.1% R` vs `bot_sniper`).
  - **#2 `lg_best_ho` (`league_v2/best.pkl`, r=110)**: **Avg Elo 1344.5** (`92.4% C / 72.9% R` vs `pfsp`).
  - Monotonic league scaling confirmed: `ab3 1292.0 → lg_r040 1308.0 → lg_r080 1317.0 → lg_r120 1334.5 → lg_best_ho 1344.5 → lg_main0_final 1345.5`.

### Phase 3A–3C Adversarial Red-Team Exploitability Audit & Hardening (ALL COMPLETED)
| Experiment | Target | Init / Mode | Steps | Peak Combined | Classic Exploit | Random Exploit | Finding |
|---|---|---|---:|---:|---:|---:|---|
| `rt_vs_release_pfsp` | Release `pfsp` | Scratch, 50/50 | 35M | **78.4%** | **97.1% (98.4% max)** | **59.8%** | Author's `pfsp` is heavily exploitable! |
| `rt_vs_league_5050` | `lg_main0_final` | Scratch, 50/50 | 45M | **30.1%** | **35.4% (36.1% max)** | **24.8%** | **-62.5% Classic / -48.3% overall exploitability vs `pfsp`!** |
| `rt_vs_league_classic` | `lg_main0_final` | Warm (`main_1`), `ro=0` | 35M | 53.7% | **64.8% (65.0% max)** | 42.6% | Warm-started master found Classic opening counter |
| `rt_vs_league_rand` | `lg_main0_final` | Warm (`main_1`), `ro=1` | 35M | 49.1% | 44.9% | **53.3% (54.2% max)** | `lg_main0_final` already near-Nash on Random Orbits |
| `final_hardened` | Hardening vs 70-opp pool | From `lg_main0_final` | 75M | — | — | — | `best.pkl`: beats all 3 RT exploiters (`min_rt=0.549`), `pool_min=0.52` |
| `rt_vs_hardened_final` | `final_hardened/best.pkl` | Scratch, 50/50 | 45M | 54.2% | **81.6%** | **26.8% (23.7% end)** | Static-pool hardening + low ent (`0.41`) overfit Classic opening! |

**Critical Scientific Discovery**: Static-pool hardening (`final_hardened`, no live exploiters) improved Random Orbit robustness (`23.7%` exploitability) and crushed all static exploiters, but overfit a deterministic Classic Start opening (`81.6%` scratch exploitability) — proving why **live AlphaStar exploiters** are essential!

### Phase 3D In Progress (`league_v3_apex` — Round 10/25, 38.0M env steps)
- `train/run_phase3d_apex.py` co-evolves **`lg_main0_final`** (`main_0`, `35.4%` Classic exploitability) + **`final_hardened/best.pkl`** (`main_1`, `23.7%` Random exploitability) against **ALL 4 harvested Red-Team Exploiters** + **LIVE `main_exp` & `league_exp`** with a maintained entropy floor (`ent_coef=0.0009 -> 0.0005`).
- At Round 10/25: `20.1k sps`, `ent=(0.47, 0.44)`, `kl=0.0041`, `ev=0.42–0.50`, `mexp=0.55`, `lexp=0.55`, `pool=16`, HBM `3.90/15.75 GiB`, 0 OOMs.
- Followed automatically by Post-Apex Dual Red-Team Audits: `rt_vs_apex_5050` (45M scratch) + `rt_vs_apex_classic` (35M warm-master Classic).

### Ready-to-Use Verified Exports (`sw_workspace/checkpoints_export/`, `< 1e-5` JAX FP32==PyTorch==ONNX)
- `league_v2_main0_final/{actor.pt, actor.onnx}` — Phase 2 #1 Champion (`Avg Elo 1345.5`, `35.4% C / 24.8% R` scratch exploitability)
- `league_v2_r110_best/{actor.pt, actor.onnx}` — Peak held-out `pfsp` (`92.4% C / 72.9% R`, `Avg Elo 1344.5`)
- `final_hardened_best/{actor.pt, actor.onnx}` — Peak Random Orbit robustness (`23.7% R` exploitability, beats all 3 Phase 3A exploiters)
- Plus `league_v2/pool_snapshots/` containing 12 extracted ~2.9 MB checkpoints (`mexp_r016`, `lexp_r020`, `mexp_r032`, `lexp_r040`, `mexp_r096`, `mexp_r128`, `lexp_r140`, `mexp_r144`, `main0/1_r020`, `main0/1_r040`).

---

## 2. Exact Commands to Resume Seamlessly (If Machine Is Deleted)

### Step 0: Environment Bootstrap (on a fresh TPU v5e-1 VM)
```bash
git clone -b neon_branch https://github.com/MatthewCWeston/rllib_sw.git /content/rllib_sw
bash /content/rllib_sw/sw_workspace/setup_continue.sh
python3 /content/sw_workspace/monitor/telemetry_daemon.py 60 &
```
*(ONLY ONE process may hold `/dev/vfio/0` on TPU v5e-1 at a time. Use `JAX_PLATFORMS=cpu` for CPU export/checks during TPU runs.)*

### Step 1: Finish Phase 3D — Apex Synthesis & Post-Apex Dual Red-Team Audit (~1.5h from scratch, or ~1.0h remaining on current VM)
*(Note: If continuing on this SAME VM where `task-830` is running, simply let `task-830` finish! On a fresh VM, either run `run_phase3d_apex.py` from scratch or resume remaining 15 rounds starting from `league_v3_apex/main_0_latest.pkl` & `main_1_latest.pkl`.)*
```bash
python3 /content/sw_workspace/train/run_phase3d_apex.py
```

### Step 2: Phase 4A — Grand Final 1,024-Game/Pair Round-Robin TPU Tournament (~20 min, ~430,000 games)
```bash
python3 /content/sw_workspace/eval/grand_final_tournament.py
```
Inspect `eval/grand_final_tournament.json` alongside Red-Team exploitability (`rt_vs_apex_5050` / `rt_vs_apex_classic` vs `rt_vs_league_5050` / `rt_vs_league_classic`) to select the **#1 Overall Champion** (`CHAMP_PKL`, comparing `league_v3_apex/{main_0_latest,main_1_latest,nash_latest,best}.pkl` vs `league_v2/main_0_latest.pkl`).

### Step 3: Phase 4B — Final Export & 100%-JAX-Free Unmodified Python Verification (~15 min)
```bash
# Export #1 Champion to /content/sw_workspace/final_agent/
JAX_PLATFORMS=cpu python3 /content/sw_workspace/models/export_rllib_onnx.py \
  --ckpt "$CHAMP_PKL" \
  --out-dir /content/sw_workspace/final_agent

# Official 1,000-game/matchup 100%-JAX-free verification on exact unmodified SW_1v1_env.py
for opp in pfsp 1111 1110; do
  for ro in 0.0 1.0; do
    python3 /content/sw_workspace/eval/verify_python_env.py \
      --agent-a /content/sw_workspace/final_agent/actor.onnx \
      --agent-b "/content/rllib_sw/checkpoints_release/$opp" \
      --games 1000 --random-orbit-prob "$ro" --workers 16 --seed 2026
  done
done
```

### Step 4: Phase 4C — Publication Figures & Final Report
```bash
python3 /content/sw_workspace/eval/generate_plots.py
```
Outputs 4 figures into `sw_workspace/eval/plots/` (`fig1_ablation_and_league_curves.png`, `fig2_grand_final_elo_and_heatmap.png`, `fig3_redteam_exploitability.png`, `fig4_resource_telemetry.png`).
