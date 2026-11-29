# Claude's working notes (24h SPACEWAR! agent task)

Start: 2026-11-28 22:30. Deadline ~2026-11-29 22:30.
Hardware: RTX 5090 (32GB), cgroup quota 23 CPUs (nproc shows 192 - host is shared).

## Baseline facts
- Original env (pure python): ~1000 env-steps/s/core with random actions.
- Original pipeline: stage1 800 it, stage2 700 it, PFSP 4000 it, batch 65536 env-steps, num_epochs=30 (RLlib default),
  minibatch 8192, lr 3e-5, clip 0.3, gamma .999, lambda .8, no entropy, grad clip 100.
- Release ckpts: 1110 = stage 1, 1111 = stage 2, pfsp = stage 3 (critic has opponent-id embedding).
- Arch: attn dim 128, ff 1024, 1 layer, 4 heads, seeded dropout 0.1, mean pool, heads 256x256 LN+LeakyReLU, obs-norm.

## Plan
GPU-batched env (fastsw/env.py) + same-arch torch model (fastsw/model.py) + league PPO (fastsw/train.py).
Release pfsp agent is HELD OUT (eval only), never a training opponent.

## Built (verified)
- fastsw/env.py: batched GPU env, float64. Lockstep test vs original (fastsw/test_env.py): 40/40 random-orbit,
  30/30 fixed-start, 40/40 hyperspace-heavy episodes bit-exact (RNG stubbed). Compiled: 8.7M env-steps/s fp64.
- fastsw/model.py: port of RLlib module (note RLlib MLP LayerNorm eps=1e-3!), logits match RLlib <=4e-5 incl.
  seeded dropout; pfsp actor has token ids shifted +1 (extra CRITIC_ONLY key in its obs space). Packed encoder
  (only valid tokens; avg 2.5 of 14 tokens valid) exact vs padded.
- Outcome validation: pfsp vs 1111 in ORIGINAL env 0.657+-0.019 (n=640) vs GPU env 0.66.
- Release round robin (GPU env, fixed start, 2048 g/pair): pfsp>1111 0.66, pfsp>1110 0.56, 1111>1110 0.74.
- Trainer fastsw/train.py: ~116k env-steps/s alone, ~75k each with 2 concurrent runs.
- 1111's critic comes from single-player reward structure -> needs critic-only warmup (--vf-warmup 15).

## 00:30 Lesson: draw collapse
- Runs A/B (init 1111, league {1110,1111}+snapshots, PFSP weight (1-score)^2 with draws=0.5) drifted into
  PACIFISM by it~100: B vs B 92% draws, fires 0.3% of steps; vs pfsp fell to 0.05.
- pfsp's style: aggressive shooter, ~110-step games, uses hyperspace, crashes into star ~23% of games.
  Hyperspace is NOT its main edge (masked hyperspace: still 0.63-0.67). Our 1111-lineage never presses hyperspace.
- Fix: PFSP weight = P(opponent wins)^2 (original's formula, draws excluded) + floor. Restart from 1111, fresh league.
- 00:20 M1 (fixed PFSP, lr1.5e-4) and M2 (+step cost 3e-4) ALSO drifted: sp_draw 0.1 -> 0.6-0.7 by it 50,
  vs pfsp 0.00-0.07. Step cost backfired (dump-ammo -> early-truncation draw is the fastest way to end a game).
- All lineages (A,B,M1,M2) show the same passivity drift (low thrust ~14%, fire ~0.4%, 650+ step games) within
  50-100 iterations, independent of lr. Original pipeline ran ~4000 updates and only reached 36% sp draws (pfsp).
- Hypothesis: opponent-unaware critic + lambda=0.8 bootstrapping -> critic values "safe/far" states by the
  league average (weak opponents crash) -> bootstrapped advantages push toward safety even in mirror matches.
  Original used --identity-aug (opponent-id critic). Tests: I1 = id critic (lam .8), L1 = no id, lam .95.
- 00:50 I1 (id critic) and L1 (lam .95) both still drift / specialise vs 1111 by it 50 (pfsp 0.18 / 0.08).
  New view: the problem is the NUMBER OF POLICY UPDATES. Original: ~4000 PPO iterations. My 1M-step iterations
  take ~10s each -> only ~100 updates so far = original's earliest phase. Switch to small batches
  (65-131k env steps/iter, 8 epochs, ~2s/iter) => ~5x faster policy evolution.

## 02:50 Small-batch S1 lineage: breakthrough + truce relapse
- S1 = init 1111, --id-critic, N=4096 T=32 (131k steps/it), 8 epochs, mb 16384, lr 1e-4, clip .3, grad clip 10,
  PFSP floor .02 + 20% uniform, snapshot every 25 (league grows to ~80), X1/X2 exploiter snapshots via league3.
  vs pfsp (1024 g, fixed start): it100 .29, 300 .04, 500-1100 .01-.09, 1200 .27, 1500 .23, 1600 .47, 1700 .44.
  vs 1111/1110 ~0.99. Self-play draws: .93 (it300) -> .09-.16 (it 900-1500) -> .46 (it 1700, relapse).
- F1 (from scratch, 8192x64) OOM'd at it 9 when sharing the GPU (18 GB); not restarted.
- fastsw/deaths.py: death cause by exact state (failed hyperspace re-entry puts ship at exactly (0,0)).
  S1 it1775 vs pfsp (2048 g): S1 dies hyperfail 683 / star 218 / missile 264; pfsp: hyperfail 491 / star 145 /
  missile 239. => games vs pfsp are a HYPERSPACE LOTTERY (P(fail) = 1 - charges_left/8 per jump).
  Masking S1's hyperspace: score vs pfsp 0.43 -> 0.09 (S1 relies on jumping to dodge missiles).
  S1 vs itself: fires 0.000, jumps 0.000 -> pure truce (all draws). S1 is reactive: fights only if attacked.
- Truce logic: between equal copies attacking has EV 0 = draw value 0, so nothing breaks the truce.
  02:50 S2 = fork of S1 at it 1890 (same league copy), --draw-reward -0.5 (draw = -0.5 for both, terminal).
- 03:25 A/B result (vs pfsp; GPU 1024 g / original-env CPU 1920 g):
  S1 it2000 .491/.501, 2100 .538/.519, 2200 .522/.532 | S2 it2000 .471/.496, 2100 .560/.529, 2200 .519/-.
  Equal strength, but S2's self-play draw rate stayed .15 while S1's relapsed to .35 -> keep S2 (draw penalty).
  S1 stopped at it 2220 (snapshots kept). Original-env CPU eval (validate_cpu, 20 workers) = 1920 games/min:
  fastsw/cpu_track.sh scores each new it??00 snapshot vs pfsp in the original env.
- Temperature scaling of S1's logits (x0.7..x3) and weight-averaging 5 snapshots: no effect (+-0.01).
- 03:27 X3 = main exploiter of S2 (fastsw/launch_exploiter.sh): init = S2 it2200, plays only S2's live
  latest.pt (--follow), draw -0.5, publishes into runs/league3 every 100 its (S2 reads it), resyncs every 400.
- 03:38 X3 result: vs S2-live score .51-.55 throughout its 0-100, but draws rose .06 -> .64 (truce again, despite
  draw -0.5 for X3): a copy of S2 trained against S2 finds no profitable attack -> S2 locally hard to exploit.
  X3 stopped at it ~110 (X3_it00100 is in league3).
- S2 vs pfsp by start mode (4096 g): it2200 fixed .531 / random-orbit .596; it2275 .532/.588. Training uses
  rop .75, i.e. only 25% fixed starts, but the benchmark (original eval) uses fixed starts.
- 03:39 S2f = fork of S2 at it 2320 with --random-orbit-prob 0.5 (everything else equal). A/B vs S2.
- pfsp's native dropout token ids are shifted +1; all evals used shift 0. Check (original env, 1920 g each):
  S2 it2300 vs pfsp shift0 .522, shift1 .531 -> no effect; evaluations are fair to pfsp.
- CAUTION: GPU evals next to two training runs can OOM (cap .47 each) -> do side evals on CPU (validate_cpu).
- 04:05 S2f (rop .5) vs S2, inconclusive: vs pfsp it2400 .533/.539 vs .541/.512, it2500 .509/.517 vs .541/.532
  (GPU/CPU); head-to-head S2f-S2 it2400 .515 fixed/.527 rop1, it2500 .504/.465. -> no effect, S2f stopped.
- Ensemble of 4 snapshots (prob-averaged, fastsw/ens_cpu.py) vs pfsp .514: no gain.
- KEY: S2 keeps improving vs its own lineage (it2500 vs S2 it2200 .604, vs S1 it2000 .673, vs S1 it1600 .616)
  but vs pfsp it is flat at ~.53 since it 2100 -> lineage-specific gains; the league lacks pfsp-like styles.
- 04:10 Diversity: A1 = fork of S2 it2575 with --step-cost 5e-4 (+draw -.5): pressure for fast wins (aggressive
  style). A1 and S2 (restarted, resumed it2580) both --publish-dir runs/league3 every 100 its and read league3
  -> two-population league with cross-play.
- 04:40 STEP COST WORKS (with draw -.5): A1 vs pfsp it2600 .499/.503, it2700 .563/.557, it2800 .584 (GPU/CPU);
  S2 (same parent, no step cost) it2600 .527/.519, it2700 .508/.471, it2800 .470 (truce relapse, sp_draw .35).
  A1 has fewer self-play draws (.16-.28) and shorter games (more eps/iter).
  -> S2 stopped at ~2800. A2 = fork of A1 it2800 with --step-cost 1e-3 (PBT-style exploit+explore).
  A1 and A2 both publish to/read runs/league3.
- 04:45 GPU-OOM root cause: validate_cpu's 20 spawned workers each opened a CUDA context (~0.5 GB) -> fixed
  (CUDA_VISIBLE_DEVICES="" in validate_cpu/ens_cpu/pool_cpu/cpu_track). A2 had OOM'd at start; relaunched.
- NON-TRANSITIVITY: head-to-head A1 it2800 vs S2 it2800 = .470 fixed / .489 rop1, although A1 beats pfsp .58 and
  S2 only .47-.50 => A1 > pfsp > S2 > A1. pfsp score alone is not general strength.
- fastsw/pool_cpu.py: pfsp-free selection pool (S1 1600/2200, S2 2500/2800, A1 2800, X3_100, 1111), original env.
  fixed start, 960 g/pair: A1 it2800 mean .641 (S2_2800 .47, X3 .49); S2 it2800 mean .631 (A1_2800 .52).
- A1 it2900 vs pfsp .559 (GPU) / .573 (CPU).
- 05:10 it3000: vs pfsp A1 .580/.564, A2 .524/.541 (GPU/CPU). pfsp-free: pool mean (fixed) A1 .621, A2 .637;
  head-to-head A2 vs A1 .561 fixed / .525 rop1. => A2 stronger in general, A1 slightly better vs pfsp.
  Keep both (diversity; cross-play), re-check ~3500. Note step cost 1e-3 makes a full-length draw (-1.32)
  worse than a quick loss (-1.1): don't go higher.
- GPU env vs original env on trained agents: 20 snapshot pairs (in-training GPU eval 1024 g vs CPU 1920 g),
  mean(GPU - CPU) = +0.001, SD 0.023 (expected 0.019 from sampling) -> no systematic bias.
- 05:20 A1 drifting vs pfsp: 2800 .584, 3000 .58/.564, 3100 .551/.534, 3200 .52/.547; A2 3100 .569/.545.
- 05:21 B1 = diversity lineage from checkpoints_release/1110 (stage 1), isolated league {1110,1111}+own snaps,
  draw -.5, step 5e-4, N=2048 mb 8192, mem-frac .25 (8.1 GB); publishes to runs/leagueB (not read yet).
  3 processes on GPU: A1/A2 drop to ~14k sps each.
- 05:44 deaths in original env (fastsw/deaths_cpu.py), A2 it3300 vs pfsp 1920 g: score .560, len 184;
  A2 dies hyperfail 502 / star 163 / missile 181; pfsp hyperfail 607 / star 148 / missile 323.
  (S1 it1775 lost 683/2048 to hyperfail.) Hyperspace lottery still dominates; A2 out-shoots pfsp.
- A1 3300 .535/.533, sd .30 (drifting to draws); A2 3200 .554/.566, 3300 .534/.560.
- 05:46 A1 stopped (snapshots in league3). A3 = fork of A2 it3320 with lr 5e-5 (vs 1e-4). Tracker: A2, A3.
- 06:00 SPEEDUP (fastsw/model.py): (1) packed pairwise attention: attention only over (query,key) pairs of
  valid tokens of the same sample (~10 pairs/sample instead of 15x15 padded), same seeded-dropout hash ids;
  (2) fused seeded dropout (custom autograd fn, compiled where(mask, x/(1-p), 0), mask recomputed in bwd);
  (3) LN affine fused for G==1; (4) unbind for q/k/v. Verified: logits vs encode_padded reference 5e-5
  (fp32), hetero stacked G=3 5e-5, critic id-token 1e-6, grads rel 6e-7; RLlib parity test (test_model)
  still <=3.8e-5 with seeded dropout. Update minibatch 85 -> 47 ms (contended); end-to-end ~1.3x
  (aggregate ~50k vs 38k env-steps/s). Flags FUSED_DROPOUT/PACKED_ATTN select the old paths.
  A2/A3 restarted on new code at it ~3520/3530 (fastsw/restart.sh), B1 resumed at 330.
- it3500 vs pfsp: A2 .597/.568, A3 .576/.559 (GPU/CPU).
- 06:30 A3 (lr 5e-5) = A2: H2H A3-A2 it3600 .490 fixed/.516 rop1; vs pfsp A3 3600 .535/.533, A2 3600 .552/.559.
  A2 3600 vs A2 3000: .546 fixed / .499 rop1 -> slow general progress. A2's PFSP mass: 82% on opponents it
  scores <.70 against. A3 stopped. A4 = fork of A2 it3650 with --p-self .2 --pfsp-uniform .1.
- B1 it400: vs 1111 .70, 1110 .95, pfsp .14 (recovering from the passive phase).
- 06:55 A4 (p_self .2, uniform .1) = A2 within noise: vs pfsp A4 3700 .567/.576, 3800 .585/.602, 3900 .519/.542;
  A2 3700 .566/.578, 3800 .539/.567, 3900 .557/.564. A-lineage plateau ~.55-.58 vs pfsp.
- B1 it600-700: style shift to very short decisive games (~90 steps, sp_draw .11), vs pfsp .11; A2 beats it .957.
- 06:57 A4 stopped. X4 = main exploiter of A2 (init A2 it3910, follows runs/A2, step 1e-3 + draw -.5,
  publishes to league3 every 100, resets to A2 every 400). Idea: exploiter shaped to attack (X3 truce'd).
- 07:05 game stats (deaths_cpu --stats), A2 it3900 vs pfsp 1920 g, score .559, len 188: A2 jumps 1.37/game,
  pfsp 1.63; A2 deaths hyperfail 398 / star 138 / missile 310, pfsp 605 / 153 / 314.
  score by jumps(A2)-jumps(pfsp): -2 .844 (77 g), -1 .675 (471), 0 .517 (1200), +1 .392 (134).
  A2 with 0 jumps scores only .416 (when it doesn't jump it is often hit) -> forcing the opponent to jump is key.
- 07:00 X4 first launch OOM'd: pairwise attention memory ~ samples x tokens^2; the no-grad value/logp chunk
  (65536) peaked at >2 GB per tensor in missile-heavy states. CH -> 16384 in train.py. X4 relaunched (init A2
  it3930); A2 + B1 restarted with the new CH: GPU 24.3 GB total (A2 8.6, B1 4.5, X4 11.3).
- 07:15 X4 (exploiter, step cost) does NOT truce: vs frozen A2 it3930 .721 (it50), .720 (it100); vs live A2
  (follow) only .50-.54; vs pfsp .55-.56. => individual A2 snapshots are quite exploitable (0.72 after 50 its),
  the moving A2 is not. X4 snapshots now enter league3 (A2 trains against them).
- A2 it4000 vs pfsp .554/.594 (GPU/CPU).
- 07:25 B1 (from 1110, step 5e-4 from the start) vs pfsp: it800 .164, it900 .349, it1000 .42 (GPU) / .461 (CPU).
  A2 it4100 vs B1 it1000 = .766 (B1 style: short, no draws). B1 snapshots now published into league3 (one-way:
  B1 still trains only vs its own league). X4 it250: vs pfsp .598, vs live A2 .50, vs A2-3930 .47 (cycling).
- 07:30 EXPLOITER BEATS pfsp BEST: X4 (trained only vs live A2) vs pfsp: it200 .584, it250 .598, it300 .600 GPU
  / .613 CPU, it350 .644 GPU. A2 it4200 .559/.586. -> X4 restarted with --reset-every 0 (co-evolving rival
  of A2, keeps publishing to league3). Tracker for runs/league3/X4_it*.pt added.
- B1 it1100 vs pfsp .391 (GPU).
- 07:45 ROBUSTNESS CHECK (pool_cpu, fixed start, 960 g/pair): X4 it400 pool mean .583 (S1_2200 .53, S2_2800 .53,
  A1_3000 .57, A3_3600 .45, B1_1000 .62, 1111 .78!) vs A2 it4300 pool mean .671 (.62/.57/.58/.54/.73/.99).
  => X4 is a pfsp-beating SPECIALIST (vs pfsp .59-.62) but not robust; A2 is robust and also ~.6 vs pfsp
  (it4300 GPU .624). Final selection must be on the pool, not on pfsp. X4 stays as A2's sparring partner.
- B1 plateau: it1000 .42/.461, 1100 .391/.390, 1200 .37 vs pfsp.
- 07:50 B1 stopped (it ~1230; snapshots B1_it0900/1000 in league3). X5 = 2nd main exploiter of A2 (init A2 it4330, resets every 200, step 1e-3), publishes to league3.
- 08:00 MAIN + EXPLOITERS WORKS: A2 vs pfsp (original env) 3600-3900 ~.56-.57 -> 4200 .586, 4300 .614,
  4400 .618 (GPU .559/.624/.599) since X4's snapshots entered its league (~it4000). X4 500 .599, 600 .620.
- 09:15 A2 vs pfsp (CPU) 4500 .597, 4600 .586; GPU 4700 .552, 4800 .610, 4900 .587. Plateau ~.59-.61.
  A2 league (241 members): PFSP mass own snapshots .757 (196 members, A2 mean score .74), X4 .086 (A2 .55),
  X5 .055 (A2 .52). Exploiters are the hardest opponents but get only ~9% of games.
  -> new train.py option --p-exploit/--exploit-prefix (AlphaStar-style dedicated exploiter share: PFSP within
  the exploiter group). A2 restarted at ~it4950 with --p-exploit .15 (X4/X5).
- X5 had grown to 13.5 GB (GPU 31.5/32.6 GB) -> restarted with --mem-frac .28.
- 09:50 A2 it5000 vs pfsp, original env: fixed .600, RANDOM-ORBIT .672 (175 draws/1920). A2 CPU 4900 .596, 5100 .562; X4 1200-1400 .58-.61.
- 11:06 A2 with --p-exploit .15 (from ~4950) improving: CPU vs pfsp 5500 .627, 5600 .650, 5700 .643 (GPU 5400 .637, 5600 .645, 5700 .623). X4 1900 .613, 2000 .612, 2100 .562.
- 11:58 A2 CPU vs pfsp 5800 .648, 5900 .637, 6000 .638 (GPU .604/.624/.603). Exploiters vs live A2: X4 .65-.67 (persistent), X5 .52-.60; X4 vs pfsp 2300-2500 .58-.60.
- 12:50 A2 CPU vs pfsp 6200 .601, 6300 .607, 6400 .634. Pool (same 6-member pool as 07:45): A2 it6400 .820
  (S1_2200 .87, S2_2800 .82, A1_3000 .83, A3_3600 .79, B1_1000 .70, 1111 .90) vs it4400 .695 -> big general gain,
  BUT regression vs 1111 (GPU evals .98-.99 until 5900, then .96-.97, 6400 .876; CPU .850):
  A2 6400 jumps .35/game vs 1111 (5600: .01) and dies hyperfail 62 / star 62 per 960 g -> learned to jump at
  every incoming missile (vs aggressive exploiters) = forgetting of simple opponents.
- 12:55 new --p-basic/--basic-prefix (dedicated share for simple/old opponents). runs/league3/1110.pt added.
  A2 restarted at it6440 with --p-basic .05 (1111, 1110, B1 snapshots) [+ --p-exploit .15 kept].
  Selection must also check worst-case (min over pool, esp. vs 1110/1111), not only the pool mean.
- 16:53 FOUND CONTAINER REBOOTED at ~13:40 (uptime 3h11): all runs dead since 13:39 (A2 it6749, X4 3443, X5 2949),
  ~3h of GPU lost. Restarted A2/X4/X5 with fastsw/restart.sh <name> 4.1 (stop ~21:00) + cpu_track (A2, X4).
  Plan: 21:00 select_final.sh on A2 snapshots (pool + worst-case vs 1110/1111), final_eval, export, REPORT by 22:30.
- 17:20 runs healthy (A2 6855, X4 3581, X5 3073). CPU vs pfsp: A2 6800 .668, X4 3500 .664. Dry-run export of A2 it6800 (verify_export, logits diff 5e-5) + exported ckpt plays in original env (.73, n=96) -> final pipeline OK.
- 17:35 A2 CPU vs pfsp 6900 .695 (best), 7000 .676; X4 3700 .636.
- 17:52 GPU evals in A2 log show --p-basic fixed the forgetting: vs 1111 .96-.985, vs 1110 .97-1.0 (it6500-7100).
  CPU vs pfsp: 6900 .695, 7000 .676, 7100 .727. Started fastsw/pool_track.sh (pool P2 = 13 own/old agents, no pfsp,
  480 g x 2 start modes per member, 16 workers, ~8 min per snapshot) on A2 it6600+. select_final.sh now uses P2.
  FINAL TIMELINE: 20:45 stop X5 -> probe_exploit vs pfsp (measurement only); ~21:00 A2/X4 stop (hours 4.1);
  select_final.sh on last A2 snaps + pool_track top -> final_eval.sh + probe of FINAL; REPORT by 22:15.
- 18:17 pool P2 (CPU, 480 g x 2 starts per member): A2 6600 .610, 6700 .654, 6800 .637, 6900 .647, 7000 .656,
  7100 .671 (slow real gain; hardest cells X4_3900 .42-.44, X5_3400 .49-.51, A2_6500 .48-.53).
  vs pfsp CPU 7200 .641 (7100 .727): consecutive snapshots fluctuate +-.04 (SE .011).
  SOUP (fastsw/soup.py, uniform weight avg of A2 7000..7100, 5 snaps): pool .677 (= 7100's .671) but H2H vs it7100
  .406 +- .019 -> no gain, not used.
- 18:20 ENDGAME AUTOMATED: fastsw/endgame.sh running (logs/endgame.log). Waits for A2/X4/X5 to end (~21:01), kills
  trackers, select_final.sh (GPU, pool P2, 2048 g/cell) on runs/A2/it0[7-9]?00.pt + final.pt -> pick best pool mean
  with >= .9 vs 1110 and 1111 -> logs/final_choice.txt, runs/final_agent.pt; probes P_final + P_pfsp (150 its,
  draw -.5, step 1e-3, mem .3) || ONLY=cpu final_eval; then ONLY=gpu final_eval (sweep, greedy, RR, export to
  exported/final_agent + CPU check). Selection parser tested on mock output. figures/progress.png via
  fastsw/plot_progress.py (re-run at the end). REPORT §3 + §5 drafted; §4 results + TL;DR left.
- 18:23 exported checkpoint (test export of A2 it6800) loads + plays in the repo's own
  agent_comparison/BradleyTerry_rllib.py (README command): BT ratings A2 4.48 / pfsp .84 / 1111 .27 (120 episodes).
  fastsw/bt_repo_check.sh added; endgame.sh runs it on exported/final_agent (1200 episodes) at the very end.
  (CAREFUL: `pkill -f "<pattern>"` also kills the tool's own shell if the pattern is in the command line.)
- 18:25 BEHAVIOUR it7300 vs pfsp (deaths_cpu --stats, 1920 g, fixed start): score .672, len 187.
  A2 deaths hyperfail 358 / star 116 / MISSILE 149 (it3900: 398/138/310); pfsp deaths 634/171/MISSILE 479 (it3900: 605/153/314).
  jumps A2 1.32 vs pfsp 1.65; shots 18.3 vs 16.7. A2 with 0 jumps scores .825 (it3900: .416); equal jumps .593 (.517).
  => gains since it3900 = missile dodging without hyperspace (missile deaths halved) + better shooting.
  Pool P2: 7200 .663.
- 18:26 endgame.sh relaunched (pid via `pgrep -f "^bash fastsw/endgame.sh"`): selection candidates = top-6 A2
  snapshots (it>=7000) by CPU pool score + 2 newest + final.pt (GPU sweep ~5 min instead of ~10).
- 19:35 A2 pool P2 plateau: 7400 .676, 7500 .677, 7600 .677, 7700 .676; vs pfsp (CPU, fixed start) DECLINING:
  7100 .727, 7300 .682, 7400 .675, 7500 .646, 7600 .616, 7700 .625. Fixed-start cells are very volatile between
  snapshots (vs X5_2000@0 .50 -> .88; X4_3000@0 .55-.85): the fixed start is a near-deterministic opening duel.
  Random-orbit cells are stable and still improving: mean @1 cells 6600 .587 -> 7700 .658.
  X4 (exploiter) vs pfsp 4500 .676, 4600 .694 but pool X4_4600 .668 with 1111 .79/.83 -> fails the pre-registered
  basic check (>= .9 vs 1110/1111): stays excluded; selection protocol unchanged (decided 18:20, pfsp-free).
- 20:20 A2 pool P2: 7800 .698 (best), 7900 .687, 8000 .680; vs pfsp 7800 .648, 7900 .652, 8000 .634; GPU vs 1111
  .95-.97, 1110 .98-.99. X4 vs pfsp 4900 .697, 5000 .728, but X4_5000 pool .660 with 1111 .79/.83 (same as 4600)
  -> pfsp-specialist, not robust; confirms A2 as the selection lineage.
- 21:07 SELECTION (GPU, pool P2, 2048 g/cell): it7800 .689 (min .500, basic .945) > 7900/8400 .683 > 8415 .680 ...
  FINAL = A2 it7800 -> runs/final_agent.pt, exported/final_agent (logits 5.8e-5).
- FINAL EVAL (original env, 3840 g): vs pfsp .645/.719 (fixed/rop1), 1111 .977/.943, 1110 .986/.947.
  GPU 8192 g: pfsp .653/.716; greedy both vs pfsp .638. Exported ckpt vs pfsp (orig env) .648.
  RR BT-Elo fixed: final +211, X4_5400 +174, A2_5000 +148, S1_2200 +42, pfsp -25, 1111 -237, 1110 -312
  (rop1: +190, +184, +138, +65, -1, -256, -320). X4_5400 beats final .57/.54 (dedicated counter of A2).
  Deaths vs pfsp (3840 g): final hyperfail 754 / star 331 / missile 309; pfsp 1180 / 326 / 922.
  Probe P_final (150 its, frozen target): .561 .494 .458 .449 .510 .458 -> no exploit.
  P_pfsp (vf-warmup 10): .30 -> .46 (critic-mismatch damage, confounded); rerun Q_pfsp_w30 (vf-warmup 30) running.
  launch_game_MA loader (classes/inference_helpers.load_checkpoint + query_model) plays a full game with the export.
- 21:38 Q_pfsp_w30 (pfsp probe, vf-warmup 30, 180 its): .503 .360 .388 .369 .409 .482 .707 (it175) -> pfsp IS
  exploitable within ~150 policy its after an initial dip. Launched the matched probe Q_final_w30 on the final
  agent (same settings, 300 its). BT repo check (20 runners) slow: load 46, running since 21:24.
- 21:45 MATCHED PROBE Q_final_w30 (same as Q_pfsp_w30): .502 .564 .630 .622 .736 (it125) .630 .656 -> the final
  agent IS exploitable (~.7 within ~150 its), like pfsp (.71 at it175). Earlier P_final (warm-up 10) found nothing
  (max .56) -> single probe runs are noisy. REPORT corrected (no "no exploit" claim).
  Repo tool BT (agent_comparison/BradleyTerry_rllib.py, 1200 episodes): final 4.64, pfsp .99, 1111 .80, 1110 .27.
- 21:52 Q_final_w30 to 300 its: 200 .761, 225 .758, 250 .771, 275 .754, 300 .742 (plateau ~.75).
