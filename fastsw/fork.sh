#!/bin/bash
# Fork a running/finished S-regime run: copy latest.pt (taken right after a save) + snapshots, then resume under a
# new name with the S-regime settings plus overrides (later flags win in argparse).
#   bash fastsw/fork.sh <src-run> <dst-run> <seed> [extra train.py args...]
set -e
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
SRC=$1; DST=$2; SEED=$3; shift 3
mkdir -p runs/$DST
until a=$(( $(date +%s) - $(stat -c %Y runs/$SRC/latest.pt) )); [ $a -ge 3 ] && [ $a -le 30 ]; do sleep 1; done
cp runs/$SRC/latest.pt runs/$DST/latest.pt
cp --update=none runs/$SRC/it*.pt runs/$DST/
python - "$DST" << 'PY'
import sys, os, torch
d = sys.argv[1]
ck = torch.load(f"runs/{d}/latest.pt", map_location="cpu")
miss = [n for n in ck["league"] if (n.startswith("snap:") and not os.path.exists(f"runs/{d}/{n[5:]}.pt")) or
        (n.startswith("ext:") and not os.path.exists(f"runs/league3/{n[4:]}.pt"))]
print("fork at iter", ck["iter"], "league", len(ck["league"]), "missing", miss)
assert not miss
PY
COMMON="--n-envs 4096 --T 32 --blocks 32 --switch-every 28 --epochs 8 --minibatch 16384 --lr 1e-4 --clip 0.3 --max-grad-norm 10 --lam 0.8 --mem-frac 0.47"
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup python -m fastsw.train --name $DST --resume runs/$DST --id-critic \
  $COMMON --league-init checkpoints_release/1111 --pfsp-floor 0.02 --pfsp-uniform 0.2 --snapshot-every 25 \
  --eval-every 100 --hours 10 --seed $SEED --league-dir runs/league3 --draw-reward -0.5 "$@" > logs/$DST.log 2>&1 &
echo "launched $DST from $SRC with: $*"
