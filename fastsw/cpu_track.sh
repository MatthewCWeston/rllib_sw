#!/bin/bash
# Evaluate every new it?????.pt (multiple of 100) of the given runs vs pfsp in the ORIGINAL env (CPU only).
#   bash fastsw/cpu_track.sh S1 S2   -> appends to logs/cpu_track.log
#   a quoted glob (containing /) is also accepted, e.g. "runs/league3/X4_it*.pt"
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
export CUDA_VISIBLE_DEVICES=""
OPP=${OPP:-checkpoints_release/pfsp}
while true; do
  for r in "$@"; do
    if [[ "$r" == */* ]]; then files=$(ls $r 2>/dev/null | sort); else files=$(ls runs/$r/it*00.pt 2>/dev/null | sort); fi
    for f in $files; do
      key="$r $(basename $f) $(basename $OPP)"
      grep -qxF "$key " logs/cpu_track.done 2>/dev/null && continue
      [ $(( $(date +%s) - $(stat -c %Y $f) )) -lt 5 ] && continue
      it=$(basename $f .pt); it=${it##*it}; [ $((10#$it)) -lt ${MIN_IT:-2000} ] && continue
      res=$(python -m fastsw.validate_cpu --a $f --b $OPP --workers 20 --envs 96 2>&1 | grep ORIGINAL)
      echo "$(date +%H:%M) $r $res" >> logs/cpu_track.log
      echo "$key " >> logs/cpu_track.done
    done
  done
  sleep 60
done
