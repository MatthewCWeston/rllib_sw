#!/bin/bash
# Final evaluation of one agent (.pt). Run with training stopped (uses the GPU and 20 CPU workers).
#   bash fastsw/final_eval.sh runs/A2/it0XXXX.pt [extra round-robin agents...]
# Writes logs/final_eval.log. Exploitability probes are separate (fastsw/probe_exploit.sh).
# ONLY=cpu runs just part 1 (original env, CPU), ONLY=gpu just parts 2-5.
set -e
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
FINAL=$1; shift
EXTRA="$@"
OUT=logs/final_eval.log
echo "=== final eval of $FINAL  $(date)" | tee -a $OUT
# 1. original env (CPU), 3840 games per matchup, fixed and random-orbit starts
[ "$ONLY" != gpu ] && for opp in checkpoints_release/pfsp checkpoints_release/1111 checkpoints_release/1110; do
  for rop in 0 1; do
    python -m fastsw.validate_cpu --a $FINAL --b $opp --random-orbit-prob $rop --workers 20 --envs 192 2>&1 \
      | grep ORIGINAL | sed "s/^/[orig env, rop=$rop] /" | tee -a $OUT
  done
done
[ "$ONLY" = cpu ] && { echo "=== cpu part done $(date)" | tee -a $OUT; exit 0; }
# 2. GPU env, 8192 games per matchup, sampled actions (native mode)
python -m fastsw.sweep --agents $FINAL --opps checkpoints_release/pfsp checkpoints_release/1111 checkpoints_release/1110 \
  --games 8192 --rop 0 1 2>&1 | grep -v -i warn | sed "s/^/[gpu env, sampled] /" | tee -a $OUT
# 3. GPU env, greedy (argmax) actions for both sides, fixed start
python - $FINAL << 'PY' 2>&1 | grep -v -i warn | tee -a $OUT
import sys
from fastsw.evaluate import load_agent, play
f = load_agent(sys.argv[1])[1]
for opp in ("checkpoints_release/pfsp", "checkpoints_release/1111", "checkpoints_release/1110"):
    o = load_agent(opp)[1]
    out = play([(0, 1), (1, 0)], [f, o], 2048, p_drop=0.1, random_orbit_prob=0.0, seed=99, greedy=True)
    w, d, l = out[0] + out[1][::-1]
    print(f"[gpu env, greedy both] vs {opp.split('/')[-1]}: W-D-L {w}-{d}-{l} score {(w + d / 2) / (w + d + l):.3f}")
PY
# 4. Bradley-Terry round robin (GPU), fixed and random-orbit starts
for rop in 0 1; do
  python -m fastsw.evaluate --agents checkpoints_release/1110 checkpoints_release/1111 checkpoints_release/pfsp \
    $EXTRA $FINAL --games 2048 --random-orbit-prob $rop 2>&1 | grep -v -i warn | sed "s/^/[RR rop=$rop] /" | tee -a $OUT
done
# 5. export to the repo's RLlib format and verify
python -m fastsw.verify_export $FINAL exported/final_agent 2>&1 | grep -v -i warn | tee -a $OUT
python -m fastsw.validate_cpu --a exported/final_agent --b checkpoints_release/pfsp --workers 20 --envs 96 2>&1 \
  | grep ORIGINAL | sed "s/^/[exported RLlib ckpt, orig env] /" | tee -a $OUT
echo "=== done $(date)" | tee -a $OUT
