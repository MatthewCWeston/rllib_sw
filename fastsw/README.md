# fastsw — GPU-batched SPACEWAR! training toolkit

A faster re-implementation of this repo's training stack (environment, network and league PPO). It is
verified against the originals and produces checkpoints in the repo's RLlib RLModule format.

| file | what it is |
|---|---|
| `env.py` | `BatchedSW`: batched torch port of `environments/SW_1v1_env.py` (speed 5, stochastic hyperspace, egocentric augmented obs, early truncation when `random_orbit_prob > 0`, delayed resets). float64 by default. ~8.7M agent-steps/s on an RTX 5090 (compiled, 16k envs). |
| `test_env.py` | lockstep test vs the original env with a stubbed RNG: random-orbit, fixed-start and hyperspace-heavy episodes match exactly. |
| `model.py` | `SWNet`: functional port of `classes/attention_encoder.py` (attention encoder, seeded hash dropout, obs-norm, LN eps 1e-3 heads). Logits match RLlib to ≤4e-5. Packed-token encoder (only the ~2.5 valid tokens of 14 are computed). Stacked-parameter forward evaluates many networks in one call. `export_rllib()` writes an RLModule checkpoint. |
| `test_model.py` | compares `SWNet` against the RLlib modules of the release checkpoints, plus an export round-trip. |
| `train.py` | league PPO (see below). |
| `evaluate.py` | batched GPU matches and Bradley–Terry round robins (`python -m fastsw.evaluate --agents ...`). |
| `sweep.py` | scores many agents vs fixed opponents, fixed and random-orbit starts. |
| `validate_cpu.py` | runs matches in the **original** CPU env (multiprocessing, 640 games in ~30 s with 20 workers). |
| `analyze.py`, `deaths.py` | behaviour statistics: action frequencies, and causes and timing of death (failed hyperspace re-entry / star / missile). |
| `export.py`, `verify_export.py` | `.pt` → RLlib checkpoint dir; `verify_export` also checks the exported module's logits against the `.pt`. |
| `cpu_track.sh` | background loop: evaluates each new `it??00.pt` snapshot of given runs vs pfsp in the original env. |
| `launch_exploiter.sh` | main-exploiter launcher: follows a main run, publishes into its league dir. |
| `fork.sh`, `restart.sh` | fork a run under a new name with changed flags / restart a run from `latest.pt` with its saved `args.json` (+ overrides). |
| `pool_cpu.py`, `pool_track.sh` | pfsp-free selection: score candidates against a fixed pool of our own agents in the original env; the tracker scores every new `it??00.pt`. |
| `select_final.sh` | the same pool in the GPU env with 2048 games per cell (final selection). |
| `final_eval.sh` | full evaluation of one agent vs the release agents (original env + GPU env, sampled and greedy), round robin, export + check of the exported checkpoint. |
| `probe_exploit.sh` | exploitability probe: train a copy of a frozen agent against it and see how far its score rises. |
| `endgame.sh` | the unattended end of the run: selection → final evaluation → probes → repo-tool check. |
| `bt_repo_check.sh` | runs the repo's own `agent_comparison/BradleyTerry_rllib.py` on the exported agent and the release agents. |
| `soup.py`, `ens_cpu.py` | weight averaging / probability-averaged ensembles of snapshots (tested, no gain). |
| `plot_progress.py` | the training-progress figure of `REPORT.md`. |

## Trainer (`train.py`)
* Side 0 of every env is the learner. Envs are split into 32 blocks. Each block's side 1 is either the learner
  itself (self-play: both sides give training data) or a frozen league member.
* Opponents switch per block on a staggered schedule. Mid-episode envs keep the previous opponent until their
  episode ends, so no episode changes opponent. All side-1 networks run in one stacked forward.
* Opponent sampling: self-play with probability `p_self`, otherwise PFSP over the league. A member's weight is
  P(member beats learner)² + floor, mixed with a uniform share. Draws do *not* count as losses; counting them
  (as 0.5) caused the passivity collapse.
* `--id-critic`: the critic gets an opponent-identity embedding token. New members start from the "self" row,
  as in the original pipeline.
* `--draw-reward`: reward given to both sides at a draw, which is then treated as terminal.
* `--league-dir`/`--publish-dir`: runs exchange snapshots through a directory. `--follow`/`--reset-every` give
  the exploiter mode.
* Checkpoints: `runs/<name>/itNNNNN.pt` league snapshots, `latest.pt` (resume), `final.pt`, `log.jsonl`.
