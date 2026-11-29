#!/bin/bash
# pfsp-free selection tracker (ORIGINAL env, CPU): scores every new runs/<run>/it?????.pt (multiple of 100, >= MIN_IT)
# against the fixed pool P2 below (older main-agent snapshots, exploiters, other lineages, stage-1/2 agents),
# fixed and random-orbit starts, GAMES games per (pool member, start mode). The held-out pfsp agent is not used.
#   MIN_IT=6500 bash fastsw/pool_track.sh A2 [more runs or quoted globs]    -> logs/pool_track.log
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
export CUDA_VISIBLE_DEVICES=""
L=runs/league3
POOL="$L/A2_it05000.pt $L/A2_it06000.pt $L/A2_it06500.pt $L/X4_it02000.pt $L/X4_it03000.pt $L/X4_it03900.pt \
 $L/X5_it02000.pt $L/X5_it03400.pt $L/S2_it02800.pt $L/A1_it03000.pt $L/B1_it01000.pt $L/1110.pt checkpoints_release/1111"
echo "# $(date +%H:%M) pool P2: $POOL" >> logs/pool_track.log
while true; do
  for r in "$@"; do
    if [[ "$r" == */* ]]; then files=$(ls $r 2>/dev/null | sort); else files=$(ls runs/$r/it*00.pt 2>/dev/null | sort); fi
    for f in $files; do
      key="$r $(basename $f) P2"
      grep -qxF "$key" logs/pool_track.done 2>/dev/null && continue
      [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 5 ] && continue
      it=$(basename $f .pt); it=${it##*it}; [ $((10#$it)) -lt ${MIN_IT:-6500} ] && continue
      res=$(python -m fastsw.pool_cpu --cands $f --pool $POOL --games ${GAMES:-480} --workers ${WORKERS:-16} 2>&1 | grep "pool mean")
      echo "$(date +%H:%M) $res" >> logs/pool_track.log
      echo "$key" >> logs/pool_track.done
    done
  done
  sleep 60
done
