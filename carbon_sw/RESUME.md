# `carbon_sw` — Autonomous Campaign State & Seamless Resume Guide

## 1. Snapshot Summary (`2026-12-02T15:08Z`, `~18.6h` Elapsed)

- **Strict Integrity Constraints**:
  - `0` edits to `environments/` or `checkpoints_release/` (`git diff master -- environments/ checkpoints_release/` is empty).
  - **100% Zero Data Leakage**: Every `carbon_sw` model is initialized strictly from random scratch weights. External checkpoints (`checkpoints_release/*`, `claude_final`, `neon_apex*`, `unified_*`) are never used in league pools, warm-starts, or checkpoint selection.
- **Completed Phases**:
  1. **Phase 0 & Monitoring Infrastructure** (`100%`): Non-locking `telemetry_daemon.py`, `usage_monitor.py`, `heartbeat_writer.py`, and exact 3-way `JAX(FP32) == PyTorch(FP32) == ONNX(CPU)` exporter (`max logit err <= 3.2e-5`, 1-thread CPU ONNX latency **`0.718 ms/step`**).
  2. **Phase 1A & 1B Scratch Ablations & Lineages** (`100%`, `670M` steps): Selected `#1` zero-leakage architecture `P1_A2_cross_swiglu` (`L=14` full zero-loss missiles `compact_missiles=0`, `hs_reentry_fix=True`, `cross_readout=True`, `2L d=128 SwiGLU`, `dual_concat 2L-ff384` privileged critic; `1413.45` Combined Elo, `64.7%` Classic Nash, `88.4%` Random Nash).
  3. **Phase 2: Grand League Wave 1 (`carbon_league_w1`)** (`100%`, `400` rounds = `1.887B` steps @ `114.4k` sps): Reached `(1233.4, 1226.7)` internal Elo (`48.44%` worst H2H across 18 finalists in Stage-2 1,024 g/pair selection).
  4. **Phase 3A: 6-Exploiter Adversarial Red-Team Gauntlet #1 (`rt_w1`)** (`100%`, `390M` steps): Verified `<50%` combined scratch 50/50 exploitability (`49.8%`), caught multi-seed & warm-started Classic/Random opening traps, and harvested **12 unique exploiter checkpoints**.
  5. **Phase 3B: Grand League Wave 2 — Apex Hardening (`carbon_league_w2_apex`)** (`100%`, `400` rounds = `1.887B` steps @ `114.6k` sps): Hardened `main_0` & `main_1` against all 12 `rt_w1` assassins with official Classic `allow_early_ammo_trunc=False` post-ammo survival (`ro=0.10` in Exploiter Slots `2 & 3`).
  6. **Phase 3C: Wave-2 Selection & 6-Exploiter Red-Team Gauntlet #2 (`rt_w2`)** (`100%`, `420M` steps): Wave 2 swept the top 11 internal positions (`+24` Elo over Wave 1). **70M scratch 50/50 exploitability dropped from `49.8%` to `37.50%` (`41.99% C / 33.40% R`)**, while peak `rt_05` Classic exploitability plunged `-26.0` pts (`93.4% -> 67.4%`). Harvested **13 additional unique exploiters** (`25` total).
- **In-Progress Phase**:
  - **Phase 3D: Grand League Wave 3 — Shared $\Pi$-Equivariant 4-Simplex Grandmaster Consolidation (`carbon_league_w3_gm`, `--shared-simplex-critic`)**: Bundled at **Round `240 / 340`** (`1.132B / 1.604B` steps @ `76.8k` sps = **`4.91B` cumulative league steps**, `100` rounds / `~98m` remaining). Shares a single $\Pi$-equivariant 4-simplex outcome probability critic $\mathbf{p}(0,1) \in \Delta^3$ + unified bounded `emb_agent_id` across all 6 learners with zero cold-start on resets. Read-only probes hit **`67.0% C / 60.2% R` (`m1`)** and **`56.5% C / 68.4% R` (`m0`)** vs `unified_main1` and **`65%–69%`** vs `neon_apex0`.

---

## 2. Seamless One-Command Resume (Fresh Clone or Existing Machine)

All essential resumable learner checkpoints (`actor_params` + shared 4-simplex `critic_params`), intermediate Wave 1–3 trajectory milestones, and all **25** harvested `rt_w1 + rt_w2` exploiters are bundled inside `carbon_sw/resume_checkpoints/` (`<= 7.21 MB` per file — no Git LFS required).

To seamlessly finish the remaining `100` rounds of Wave 3 (`--shared-simplex-critic` resumed with exact cosine LR continuation and `vf_warmup=0`) and run the complete Phase 4 Grand Validation (`rt_final_audit` + Matched 70M Multi-Branch Exploitability Benchmark + Cross-Branch Tournament + 45,000-Game Official Python `SW_1v1_env.py` Verification + Figures):

```bash
cd /path/to/rllib_sw
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -u -m carbon_sw.resume_campaign
```

Preview detected state and exact continuation command without running training:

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
