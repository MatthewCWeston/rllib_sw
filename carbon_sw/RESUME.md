# `carbon_sw` — Autonomous Campaign State & Seamless Resume Guide

## 1. Snapshot Summary (`2026-12-02T06:50Z`, `~10.3h` Elapsed)

- **Strict Integrity Constraints**:
  - `0` edits to `environments/` or `checkpoints_release/` (`git diff master -- environments/ checkpoints_release/` is empty).
  - **100% Zero Data Leakage**: Every `carbon_sw` model is initialized strictly from random scratch weights. External checkpoints (`checkpoints_release/*`, `claude_final`, `neon_apex*`, `unified_*`) are never used in league pools, warm-starts, or checkpoint selection.
- **Completed Phases**:
  1. **Phase 0 & Monitoring Infrastructure** (`100%`): Non-locking `telemetry_daemon.py`, `usage_monitor.py`, `heartbeat_writer.py`, and exact 3-way `JAX(FP32) == PyTorch(FP32) == ONNX(CPU)` exporter (`max logit err <= 3.2e-5`, 1-thread CPU ONNX latency **`0.718 ms/step`**).
  2. **Phase 1A & 1B Scratch Ablations & Lineages** (`100%`, `670M` steps): Selected `#1` zero-leakage architecture `P1_A2_cross_swiglu` (`L=14` full zero-loss missiles `compact_missiles=0`, `hs_reentry_fix=True`, `cross_readout=True`, `2L d=128 SwiGLU`, `dual_concat 2L-ff384` privileged critic; `1413.45` Combined Elo, `64.7%` Classic Nash, `88.4%` Random Nash).
  3. **Phase 2: Grand League Wave 1 (`carbon_league_w1`)** (`100%`, `400` rounds = `1.887B` steps @ `114.4k` sps): Reached `(1233.4, 1226.7)` internal Elo (`48.44%` worst H2H across 18 finalists in Stage-2 1,024 g/pair selection; read-only `r=400` check: `60.6% C / 63.9% R` vs `unified_main1`).
  4. **Phase 3A: 6-Exploiter Adversarial Red-Team Gauntlet #1 (`rt_w1`)** (`100%`, `390M` steps): Verified `<50%` combined scratch 50/50 exploitability (`49.8%`), caught deep multi-seed & warm-started Classic/Random opening traps (`rt_w1_03` `77.5% C`, `rt_w1_04` `66.0% R`, `rt_w1_05` `93.4% C`, `rt_w1_06` `70.1% C`), and harvested **12 unique exploiter checkpoints**.
  5. **Root-Cause Distribution Fix (`SW_1v1_env.py` `allow_early_ammo_trunc=False`)**: Matched official Classic `SW_1v1_env.py` (`random_orbit_prob == 0 -> allow_early_ammo_trunc = False`) in `train_league.py` Exploiter Slots `2 & 3` (`90%` Classic) + Slots `0 & 5`, teaching full post-ammo orbital survival while keeping Self-Play at `ro >= 0.55` to prevent Classic truce drift.
  6. **Shared $\Pi$-Equivariant 4-Simplex Critic + Unified Bounded `emb_agent_id` (`--shared-simplex-critic`)**: Implemented in `model.py` & `train_league.py` (verified in `verify_simplex_critic.py`) and wired into Wave 3 (`carbon_league_w3_gm`). Predicts $\mathbf{p}(0, 1) = [p_W, p_D, p_L, p_{\text{disc}}] \in \Delta^3$ via $\tilde{z}(0,1) = \frac{1}{2}(f_\theta(0,1) + \Pi f_\theta(1,0))$, unifying zero-sum Mains and shaped Exploiters under constant weight dot products $V_{\mathbf{w}}(s) = \mathbf{w}^T \mathbf{p}(s)$ across all `4.7M` steps/round with zero cold-start on exploiter resets.
- **In-Progress Phase**:
  - **Phase 3B: Grand League Wave 2 — Apex Hardening (`carbon_league_w2_apex`)**: Bundled at **Round `120 / 400`** (`566.2M / 1,887.4M` steps @ `113.0k` sps; `worst_int` vs injected `rt_w1` assassins already raised from `6.6%` to `41%–43%`, `main_1` at `95.1% C / 82.4% R` vs `pfsp` and `62.5% R` vs `neon_apex0`, `main_0` hitting `63.5% C / 54.7% R` vs `unified_main1` at `r=80`).

---

## 2. Seamless One-Command Resume (Fresh Clone or Existing Machine)

All essential learner checkpoints (`actor_params` + `critic_params`) and all 12 harvested `rt_w1` exploiters are bundled inside `carbon_sw/resume_checkpoints/` (`22` files, `<= 7.21 MB` each, `115.3 MB` total — no Git LFS required).

To seamlessly resume all remaining phases (`Wave 2 remaining rounds -> Phase 3C rt_w2 -> Phase 3D Wave 3 Grandmaster -> Phase 4 Final Tournament & 1,000-game/matchup Official Python Verification`):

```bash
cd /path/to/rllib_sw
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -u -m carbon_sw.resume_campaign
```

Preview detected state without running training:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.resume_campaign --dry-run
```

Check hardware/training status at any time:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.monitor.usage_monitor
```

Refresh `carbon_sw/resume_checkpoints/` after new milestones:

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.sync_resume_bundle
```

---

## 3. Ready-to-Use Safe-Harbor Champions (Play or Evaluate Immediately)

Verified multi-format exports (`actor.onnx`, `actor.pt`, `champion.pkl`, `metadata.json`) are tracked at:
- `carbon_sw/final_agent/` (Current Zero-Leakage Champion)
- `carbon_sw/final_agent_fortress/` (Current Low-Exploitability Fortress)

**Run 100%-JAX-Free Official Python `SW_1v1_env.py` Evaluation:**
```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.eval_python_official \
  --onnx carbon_sw/final_agent/actor.onnx --n-games 200 --workers 16
```

**Play Interactively in Pygame (Human vs Carbon AI):**
```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.launch_game_carbon \
  --onnx carbon_sw/final_agent/actor.onnx
```
