# SpaceWar! Final Deliverables & Reproduction Guide (`neon_branch`)

> **Campaign Status**: **COMPLETE** (`2026-11-30T19:42Z`, `21.85h` / `23.5h` budget, **1.741B** env steps across **23 experiments**, **91.2%** mean TPU duty, **0 OOMs**).  
> **Full Technical Report**: See [docs/final_report.md](docs/final_report.md) and figures in `eval/plots/`.  
> **Strict Rule Preserved**: Zero modifications to `environments/SW_1v1_env.py` or `checkpoints_release/`; `checkpoints_release/{1110, 1111, pfsp}` were strictly held-out evaluation benchmarks only.

---

## 1. Final Verified Champion Deliverables (Drop-In Ready)

| Deliverable Directory | Checkpoint Origin | Grand Final Elo (C / R) | Combined Nash Wt | Worst H2H (22 opps) | 45M Scratch Exploitability (C / R) | Official 100%-JAX-Free `SW_1v1_env.py` vs `pfsp` (1,000g each) |
|---|---|---:|---:|---:|---:|---:|
| **`sw_workspace/final_agent/`** | `league_v3_apex/main_0_latest.pkl` (`apex_main0`) | **1370.1** (**1376.2** / **1364.0**) | 20.9% | **48.9%** | 59.5% / 36.2% | **91.15% C** (909W/5D/86L) / **71.05% R** (`74.65%` greedy) |
| **`sw_workspace/final_agent_fortress/`** | `league_v3_apex/main_1_latest.pkl` (`apex_main1`) | **1368.3** (1375.0 / 1361.6) | **30.1%** | 47.0% | **32.7% / 26.7% (29.7%)** | **90.55% C** (902W/7D/91L) / **70.60% R** |
| *Held-Out Author Baseline* | `checkpoints_release/pfsp` | 1127.8 (1083.7 / 1171.9) | 0.0% | 15.9% | 97.1% / 59.8% (78.4%) | 50.00% / 50.00% |

Both exports include `actor.onnx` (**3.07 MB**, **0.681 ms/step = 1,468 steps/sec** on 1 CPU thread), `actor.pt` (**3.01 MB**, `747,672` params), `champion.pkl`, and `metadata.json` — verified `< 1.5e-5` max logit error JAX(FP32)==PyTorch(FP32)==ONNX and `200/200` identical greedy actions via `models/rllib_bridge.py`.

---

## 2. Quickstart: Drop-In Usage & Verification on Unmodified `SW_1v1_env.py`

```bash
# Bootstrap on a fresh machine (installs gymnasium, onnxruntime, tabulate, pygame; links /content/sw_workspace):
bash /content/rllib_sw/sw_workspace/setup_continue.sh

# Reproduce 10,000-game 100%-JAX-free official verification on unmodified SW_1v1_env.py (~5 min on 12 CPUs):
python3 /content/sw_workspace/eval/run_official_python_eval.py --workers 12 --games 1000

# Reproduce 518,144-game 23-agent Grand Final Tournament on TPU (~18 min):
python3 /content/sw_workspace/eval/grand_final_tournament.py

# Regenerate all 4 publication figures into sw_workspace/eval/plots/:
python3 /content/sw_workspace/eval/generate_plots.py
```

```python
import sys
sys.path.insert(0, "/content/rllib_sw/sw_workspace")
from models.rllib_bridge import SpaceWarOnnxPlayer, SpaceWarNashEnsemblePlayer

# Drop-in single-file ONNX champion (0.68 ms/step on 1 CPU core, zero PyTorch required):
champ = SpaceWarOnnxPlayer("/content/rllib_sw/sw_workspace/final_agent/actor.onnx", greedy=False)
# Or game-theoretic Nash mixture over Top-2 Apex champions:
nash = SpaceWarNashEnsemblePlayer(
    [
        "/content/rllib_sw/sw_workspace/final_agent/actor.onnx",
        "/content/rllib_sw/sw_workspace/final_agent_fortress/actor.onnx",
    ],
    weights=[0.41, 0.59],
)
```
