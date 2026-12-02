# `carbon_sw` — Autonomous Campaign State & Seamless Resume Guide

## 1. Final Campaign Summary (`2026-12-02T19:38Z`, `100%` Complete — `7.70B` Env Steps)

- **Strict Integrity Constraints Verified**:
  - `0` edits to `environments/` or `checkpoints_release/` (`git diff master -- environments/ checkpoints_release/` is empty).
  - **100% Zero Data Leakage**: Every `carbon_sw` policy was initialized from random scratch weights. External checkpoints (`checkpoints_release/*`, `claude_final`, `neon_apex*`, `unified_*`) were never used in league pools, warm-starts, or checkpoint selection.
- **All Campaign Phases Completed (`7,698,612,224` decision steps = `38.49B` physics ticks)**:
  1. **Phase 0 & Monitoring Infrastructure (`100%`)**: Non-locking `telemetry_daemon.py`, `usage_monitor.py`, `heartbeat_writer.py`, and 3-way `JAX == PyTorch == ONNX` exporter (`0.718–0.733 ms/step` 1-thread CPU ONNX).
  2. **Phase 1A & 1B Scratch Ablations & Lineages (`100%`, `670M` steps)**: Selected `#1` zero-leakage architecture `P1_A2_cross_swiglu` (`L=14` zero-loss missiles, `hs_reentry_fix=True`, `cross_readout=True`, `2L d=128 SwiGLU`).
  3. **Phase 2: Grand League Wave 1 (`carbon_league_w1`, `100%`, `1.89B` steps)** + **Phase 3A: Red-Team Gauntlet #1 (`rt_w1`, `100%`, `390M` steps, `12` exploiters)**.
  4. **Phase 3B: Grand League Wave 2 — Apex Hardening (`carbon_league_w2_apex`, `100%`, `1.89B` steps)** + **Phase 3C: Red-Team Gauntlet #2 (`rt_w2`, `100%`, `420M` steps, `37.50%` scratch exploitability, `13` exploiters)**.
  5. **Phase 3D: Grand League Wave 3 — Shared $\Pi$-Equivariant 4-Simplex Grandmaster (`carbon_league_w3_gm`, `100%`, `340` rounds = `1.60B` steps)**: Single shared $\Pi$-equivariant 4-simplex critic + unified bounded `emb_agent_id` across all 6 learners + all `25` `rt_w1+rt_w2` exploiters (`5.38B` cumulative league steps).
  6. **Phase 4: Grand Zero-Leakage Selection, Matched `70M` Multi-Branch Exploitability Benchmark, `313k`-Game Cross-Branch Tournament & `60,000`-Game Official Python `SW_1v1_env.py` Verification (`100%`, `840M` audit steps)**:
     - **`60 / 60` Official Python `SW_1v1_env.py` matchups won** (`final_agent/`: Mean `74.11%`, Min `53.50%`; `final_agent_partner/`: Mean `75.03%`, Min `63.60%`; `final_agent_apex/`: Mean `75.98%`, Min `63.85%`; `carbon_nash_ensemble`: Mean `74.69%`, Min `59.45%`).
     - **`#1–#7` Cross-Branch Combined Elo sweep** (`97.08%` Nash equilibrium weight).
     - See full details and plots in [REPORT.md](REPORT.md).

---

## 2. Exported Ready-to-Use Champions & Verification Commands

All 4 exported directories (`final_agent/`, `final_agent_partner/`, `final_agent_apex/`, `final_agent_fortress/`) contain 3-way verified `actor.onnx`, `actor.pt`, `champion.pkl`, and `metadata.json`, and `resume_checkpoints/` bundles `74` milestone & red-team files (`<= 7.21 MB` each, zero Git LFS required).

```bash
# Check completed campaign status:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.resume_campaign --dry-run

# Run 100%-JAX-Free Official Python SW_1v1_env.py Evaluation:
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.eval_python_official \
  --onnx carbon_sw/final_agent_apex/actor.onnx --n-games 200 --workers 16

# Play Interactively in Pygame (Human vs Carbon AI):
TORCH_DEVICE_BACKEND_AUTOLOAD=0 PYTHONPATH=. python3 -m carbon_sw.launch_game_carbon \
  --onnx carbon_sw/final_agent_apex/actor.onnx
```
