# A new training regimen for SPACEWAR! — 24-hour run report

## TL;DR
* **Final agent:** `exported/final_agent` (RLlib RLModule checkpoint, same architecture, observations and action
  space as the release checkpoints). Verified to load and play in `agent_comparison/BradleyTerry_rllib.py` and
  through `launch_game_MA.py`'s loader (`classes/inference_helpers.py`). Also `runs/final_agent.pt` (fastsw format).
* **Headline (original environment, 3840 games per row):** the final agent beats the release **pfsp** agent
  **.645 ± .008** from the fixed start and **.719 ± .007** from random orbits, without ever having played it
  in training, and beats the stage-2/stage-1 release agents **.94–.99** (pfsp itself: .66 / .56). It ranks first in a
  7-agent Bradley–Terry round robin (+211 Elo vs pfsp −25, fixed start) and in the repo's own
  `agent_comparison/BradleyTerry_rllib.py` (4.64 vs pfsp 0.99). It is *not* unexploitable: an exploiter trained
  only against it reaches ≈.7 within ≈150 iterations, as one does against pfsp.
* The release `pfsp` checkpoint was **never** used as a training opponent, as an initialisation or in the
  selection pool. It was only used to *monitor* runs and in the final evaluation.
* **What changed vs the original regimen:** small-batch league PPO (5× more policy updates per hour); a draw
  penalty (−0.5) and a step cost (1e-3) against the self-play truce collapse; PFSP weights by the opponent's *win*
  probability (draws are not half-wins); two main exploiters with a dedicated 15% share of the main agent's games, and a
  5% share for simple old agents against forgetting; a verified GPU port of the environment and network that trains
  at ~50k env-steps/s on one RTX 5090.

## 1. What was built (`fastsw/`, see `fastsw/README.md`)
| component | what | verification |
|---|---|---|
| `env.py` | batched torch port of `SW_1v1_env` (float64) | lockstep test vs the original with a stubbed RNG: 110/110 episodes bit-exact (random-orbit, fixed-start, hyperspace-heavy); match outcomes agree with the original env (pfsp vs 1111: 0.657±0.019 original, 0.66 GPU; 20 trained-agent snapshots: mean GPU−CPU difference +0.001) |
| `model.py` | functional port of the RLlib attention module (seeded dropout, obs-norm) with a packed-token encoder and pairwise attention over valid tokens only | logits match the RLlib modules of all three release checkpoints to ≤4e-5 *with* seeded dropout; export round-trip exact |
| `train.py` | league PPO trainer; everything on one GPU | — |
| `validate_cpu.py`, `deaths_cpu.py`, `pool_cpu.py` | evaluation in the **original** python env on CPU (1920 games/min) | — |

Throughput: the original env runs ~1000 agent-steps/s per CPU core; `BatchedSW` runs 8.7M agent-steps/s on the
RTX 5090. The trainer reaches ~50–55k env-steps/s (with 8 PPO epochs per batch), i.e. the whole original
3-stage pipeline's sample count (~360M env steps) takes ~2 h.

## 2. What was wrong with the old regimen (diagnosis)
1. **Passivity / truce collapse.** Every lineage trained from 1111 drifted within 50–200 PPO iterations into
   a pacifist equilibrium: self-play games end in draws 60–93% of the time, ships barely fire.
   Reason: between two equal copies, attacking has expected value 0 = the value of a draw, so nothing
   pushes the policy out of the truce. The agent remains reactive (fights only when attacked).
2. **PFSP weighting with draws as half-wins** (weight (1−score)²) feeds draw-heavy mirror matches back into
   training and accelerates the collapse. (The original callback weights by the opponent's *win* rate².)
3. **Too few policy updates.** The original pipeline makes one update per 65k samples × 30 epochs; a
   small-batch regime (131k env steps per iteration, 8 epochs, lr 1e-4) gives ~5× more policy updates per hour
   and was the first setting in which the agent escaped the passive phase on its own (after ~1200 iterations).
4. **Games are decided by the hyperspace lottery.** A jump fails with probability 1 − charges_left/8. Between
   strong agents ~30% of games end with a failed re-entry; the player who is forced to jump more loses
   (A2 it3900 vs pfsp: score .84 when it jumps 2 fewer times, .68 with 1 fewer, .52 equal, .39 one more).
5. **Strong non-transitivity.** e.g. A1 beats pfsp .58, pfsp beats S2 .53, S2 beats A1 .53. A score against
   one opponent (including pfsp) is not a measure of general strength; selection uses a pool.

## 3. The regimen
Single lineage, built incrementally (PBT-style "fork the best run and change one thing"); iteration counters
continue across forks. One PPO iteration = 4096 envs × 32 steps = 131k env steps (both sides of self-play
games give data), 8 epochs, minibatch 16384.

| iterations | run | change | why |
|---|---|---|---|
| 0–1890 | S1 | init release `1111` (stage 2); small-batch league PPO; opponent-id critic; PFSP weight = P(opp wins)² + 0.02 floor, 20% uniform; snapshot every 25 its | escapes the passive phase after ~1200 its (§2.1–2.3) |
| 1890–2575 | S2 | draw reward −0.5 (both sides, terminal) | self-play truce relapsed (draws .46) — a draw must be worse than fighting |
| 2575–2800 | A1 | step cost 5e-4 | pressure for decisive games; S2 (same parent, no step cost) relapsed to .35 self-play draws and fell vs pfsp |
| 2800–end | A2 | step cost 1e-3 | stronger than A1 on the selection pool |
| ~3900– | X4, X5 | two *main exploiters* (copies of A2 trained only against the live A2; X5 is reset to A2 every 200 its) publish snapshots into A2's league every 100 its | individual A2 snapshots were very exploitable (a frozen copy: .72 after 50 exploiter its) |
| 4950– | A2 | `--p-exploit 0.15`: dedicated 15% of games vs the exploiter group (PFSP within it) | exploiters were the hardest opponents but got only ~9% of games under plain PFSP; vs pfsp (original env) .59–.61 → .63–.65 within 600 its |
| 6440– | A2 | `--p-basic 0.05`: dedicated 5% vs simple/old agents (1110, 1111, B1) | forgetting: A2 had learned to jump at every incoming missile, vs 1111 .99 → .88 (GPU eval); restored to .96–.99 |

Final A2 opponent mixture: 35% self-play, 15% exploiters, 5% basic, 45% PFSP over the whole league
(≈390 members: own snapshots, X4/X5, other lineages S1/S2/A1/A3/A4/B1, X1–X3). Rewards: ±1 win/loss (zero-sum),
−0.5 draw, −1e-3 per step. Other hyperparameters: lr 1e-4, clip 0.3, γ 0.999, λ 0.8, grad clip 10, no entropy
bonus, vf coef 1, 75% random-orbit starts. Unchanged from the release: architecture, observation, action space,
environment dynamics.

**What did not help** (all A/B'd against the running lineage): lr 5e-5 (A3), less self-play / more uniform
sampling (A4), random-orbit share 0.5 instead of 0.75 (S2f), logit temperature scaling, weight averaging of
snapshots, probability-averaged snapshot ensembles, a second lineage from stage-1 `1110` (B1: plateaued at .42 vs
pfsp), larger batches (1M steps/iteration: too few policy updates).

**Model selection** never uses pfsp. Every A2 snapshot from it6600 on (each 100 its) was scored in the original env against a
fixed pool of 13 of our own agents (A2 it5000/6000/6500, X4 it2000/3000/3900, X5 it2000/3400, S2, A1, B1, release
1110/1111; 480 games per member and start mode; `fastsw/pool_track.sh`). At the end, the top 6 by that score plus
the newest snapshots were re-scored on the same pool with 2048 games per cell in the GPU env
(`fastsw/select_final.sh`), and the final agent is the best pool mean among candidates that score ≥ .9 against
both 1110 and 1111 in both start modes (a forgetting guard). The rule was fixed (in `fastsw/endgame.sh`) at
18:20 (A2 at it ~7330), before the last ~1100 iterations.

## 4. Results
![training progress](figures/progress.png)

### 4.1 The final agent and its selection
`exported/final_agent` = **A2 iteration 7800** (`runs/final_agent.pt`; 7800 × 131k ≈ 1.0B env steps along the
lineage, on top of the release stage-2 agent it started from). Selection (pool of 13 own agents, GPU env, 2048 games
per member and start mode, `logs/endgame_select.txt`):

| candidate (A2 it) | 7500 | **7800** | 7900 | 8000 | 8100 | 8300 | 8400 | 8415 (last) |
|---|---|---|---|---|---|---|---|---|
| pool mean | .673 | **.689** | .683 | .676 | .679 | .673 | .683 | .680 |
| worst cell | .396 | **.500** | .494 | .497 | .417 | .492 | .501 | .483 |
| worst vs 1110/1111 | .934 | **.945** | .917 | .923 | .928 | .938 | .950 | .918 |

it7800 was also the best of all 18 snapshots it6600–8300 on the CPU pool tracker (.698; original env, 480 games per cell). Its worst pool cells are
≈.50 (random-orbit starts vs the exploiters X4/X5 and vs older A2 snapshots): no pool member beats it.

### 4.2 Against the release agents (original env, sampled actions, 3840 games per row)
| opponent | fixed start | random-orbit start |
|---|---|---|
| **pfsp** (stage 3, held out) | **2447-62-1331 → .645 ± .008** | **2615-292-933 → .719 ± .007** |
| 1111 (stage 2) | 3750-0-90 → .977 ± .002 | 3601-40-199 → .943 ± .004 |
| 1110 (stage 1) | 3784-1-55 → .986 ± .002 | 3622-30-188 → .947 ± .004 |

(W-D-L from the final agent's side; score = (W + D/2)/n.) For scale: pfsp itself beats 1111 only .66 and 1110
.56 (GPU env, fixed start), so the final agent is both ahead of pfsp and far more decisive against the earlier stages.

GPU env (8192 games per cell): vs pfsp .653 fixed / .716 random-orbit, vs 1111 .976 / .945, vs 1110 .990 / .951.
With greedy (argmax) actions for both sides, fixed start: vs pfsp .638, vs 1111 .980, vs 1110 .986, i.e. the
result does not depend on sampling. The exported RLlib checkpoint reproduces the `.pt` logits to 6e-5 and scores
.648 ± .011 vs pfsp in the original env (1920 games).

### 4.3 Round robin (GPU env, 2048 games per pair, Bradley–Terry Elo)
| agent | fixed start | random-orbit start |
|---|---|---|
| **final agent (A2 it7800)** | **+211** | **+190** |
| X4 it5400 (exploiter of A2, final) | +174 | +184 |
| A2 it5000 | +148 | +138 |
| S1 it2200 (first lineage to pass pfsp) | +42 | +65 |
| pfsp (release, stage 3) | −25 | −1 |
| 1111 (release, stage 2) | −237 | −256 |
| 1110 (release, stage 1) | −312 | −320 |

The final agent ranks first in both start modes. The one agent that beats it head-to-head is X4, the exploiter
trained for 5400 iterations specifically against A2 (.43 fixed / .46 random-orbit from the final agent's side);
X4 is weaker against everything else (vs 1111 .88, vs 1110 .93–.94 in this round robin; pool score .66 at its
it5000 vs .69 for the final agent).

### 4.4 Exploitability
An exploitability probe initialises a learner from the agent's own weights and trains it *only* against the frozen
agent (`fastsw/probe_exploit.sh`: exploiter shaping, draw −0.5 and step cost 1e-3; 30 critic-only warm-up
iterations; score vs the frozen target every 25 its, 1024 games, fixed start; 131k env steps per iteration):

| probe iteration | 25 | 50 | 75 | 100 | 125 | 150 | 175 |
|---|---|---|---|---|---|---|---|
| probe vs **final agent** (`logs/Q_final_w30.log`) | .50 | .56 | .63 | .62 | **.74** | .63 | .66 |
| probe vs **pfsp** (`logs/Q_pfsp_w30.log`) | .50 | .36 | .39 | .37 | .41 | .48 | **.71** |

**Neither agent is unexploitable**: an exploiter trained only against it reaches ≈.7 against either one within
≈150 iterations (≈20M env steps). The two curves differ in shape (fine-tuning pfsp's weights with this trainer
first *degrades* the copy, then it finds an exploit), so they do not rank the two agents. Within our lineage, A2 at
it3930 was exploited to .72 within 50 iterations (that is how X4 started), the final agent to .63 after 75 and .74
after 125: somewhat harder to exploit, but not robust to a dedicated counter-strategy, consistent with X4 beating
it .57 in the round robin. A first probe of the final agent with only 10 warm-up iterations (`logs/P_final.log`)
found nothing within 150 iterations (max .56): single probe runs are noisy, and we report the matched pair.
Continued to 300 iterations, the probe of the final agent levels off at .74–.77 (its 200–300: .761, .758, .771,
.754, .742). Closing this gap (e.g. longer runs of the main-exploiter scheme, more exploiters, or exploiter
snapshots weighted more strongly) is the most direct next step toward a more robust agent.

### 4.5 The repo's own tool
`agent_comparison/BradleyTerry_rllib.py` (the README command, original env through RLlib, 1200 episodes over the
4 agents, `logs/bt_repo.log`): Bradley–Terry ratings **final agent 4.64**, pfsp 0.99, 1111 0.80, 1110 0.27.

### 4.6 How it wins (original env, vs pfsp, fixed start, 3840 games)
| | final agent | pfsp |
|---|---|---|
| deaths: failed hyperspace re-entry | 754 | 1180 |
| deaths: star | 331 | 326 |
| deaths: missile | **309** | **922** |
| hyperspace jumps / game | 1.32 | 1.59 |
| shots / game | 20.8 | 16.6 |

It kills pfsp with missiles three times as often as it is killed by them, and forces pfsp to jump more. Since every
jump can fail (P = 1 − charges_left/8), the jump difference decides much of the rest: the final agent scores .89
when it jumps two fewer times than pfsp, .80 with one fewer, .57 with as many, and .83 in games where it never
jumps at all (A2 at it3900 scored only .42 in such games: it could not survive pfsp's missiles without jumping).

### Caveats and side findings
* **Fixed-start results are volatile.** From the fixed start the game opens with an almost deterministic duel,
  so a snapshot's particular opening habit decides many games: consecutive A2 snapshots (100 its apart) differ by
  up to ±.04 vs pfsp (SE .011) and by up to .3 in single fixed-start pool cells, while random-orbit cells move
  smoothly (pool random-orbit mean: it6600 .587 → it7700 .658). The A2 score vs pfsp at fixed start peaked at
  it7100 (.727) and drifted to .62–.65 by it7600–8000, while the pfsp-free pool score rose (.671 at it7100 → .698 at it7800).
  We did not switch the selection to pfsp (it is held out); the final numbers are reported as they came out.
* **A specialist is not a robust agent.** The co-evolving exploiter X4 (trained only against the live A2)
  reaches .73 vs pfsp at its it5000, as high as the best A2 snapshot, but only .79–.83 against release 1111 and .66 on
  the pool (A2 ≈ .68–.70): a counter-strategy to A2 that happens to beat pfsp too. It fails the selection rule.
* **Lost time.** The container rebooted silently at ~13:40 and all runs stood still until ~16:55 (≈3 h of the
  24 h budget); they resumed from their last checkpoints without other loss.

## 5. Reproduce
All runs share one league directory (`runs/league3`) through which they exchange snapshots; every run's full
argument list is in `runs/<run>/args.json` and its per-iteration log in `runs/<run>/log.jsonl`
(`logs/*.log` = stdout). The actual path, in order (iteration numbers continue across forks):
```bash
# S1: small-batch league PPO from release stage 2 (1111), opponent-id critic, PFSP P(win)^2
python -m fastsw.train --name S1 --init checkpoints_release/1111 --league-init checkpoints_release/1111 --id-critic \
  --n-envs 4096 --T 32 --blocks 32 --switch-every 28 --epochs 8 --minibatch 16384 --lr 1e-4 --clip 0.3 \
  --max-grad-norm 10 --lam 0.8 --pfsp-floor 0.02 --pfsp-uniform 0.2 --snapshot-every 25 --vf-warmup 15 \
  --league-dir runs/league3 --hours 8
bash fastsw/fork.sh S1 S2 54                        # at it 1890: draw reward -0.5 (fork.sh default)
bash fastsw/fork.sh S2 A1 81 --step-cost 5e-4 --publish-dir runs/league3 --publish-every 100   # at it 2575
bash fastsw/fork.sh A1 A2 <seed> --step-cost 1e-3 --publish-dir runs/league3 --publish-every 100   # at it 2800
# main exploiters of A2 (X4 from A2 it ~3930, later --reset-every 0; X5 from it ~4330, reset every 200)
bash fastsw/launch_exploiter.sh X4 runs/A2 runs/league3 13 0 --step-cost 1e-3
bash fastsw/launch_exploiter.sh X5 runs/A2 runs/league3 11 200 --step-cost 1e-3 --mem-frac 0.28
# A2 restarts (fastsw/restart.sh keeps all other args): it ~4950 and ~6440
bash fastsw/restart.sh A2 7 --p-exploit 0.15 --exploit-prefix ext:X4 ext:X5
bash fastsw/restart.sh A2 7 --p-basic 0.05 --basic-prefix checkpoints_release/ ext:1110 ext:B1
```
Side runs whose snapshots are league members (A1, A3, A4, B1, X1–X3) are documented in `NOTES_claude.md`.
Throughput with three concurrent runs on the RTX 5090: ~15k env-steps/s for A2 and ~18k for each exploiter.
Evaluate / export: `bash fastsw/final_eval.sh <ckpt.pt>` (original env + GPU env + export + exported-checkpoint
check), `python -m fastsw.export <ckpt.pt> <out_dir>`.
