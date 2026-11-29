#!/bin/bash
# pfsp-free model selection: score candidate snapshots against a fixed, diverse pool of our own agents
# (other lineages, exploiters, older main-agent snapshots) plus the stage-1/2 release agents, in the GPU env,
# fixed and random-orbit starts. The held-out benchmark agent (pfsp) is NOT used here.
#   bash fastsw/select_final.sh <candidate .pt files...>      -> logs/selection.log
set -e
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
L=runs/league3
POOL="$L/A2_it05000.pt $L/A2_it06000.pt $L/A2_it06500.pt $L/X4_it02000.pt $L/X4_it03000.pt $L/X4_it03900.pt \
 $L/X5_it02000.pt $L/X5_it03400.pt $L/S2_it02800.pt $L/A1_it03000.pt $L/B1_it01000.pt $L/1110.pt checkpoints_release/1111"
# (pool P2, identical to fastsw/pool_track.sh)
echo "=== selection $(date)  pool: $POOL" | tee -a logs/selection.log
python -m fastsw.sweep --agents "$@" --opps $POOL --games 2048 --rop 0 1 2>&1 | grep -v -i warn | tee -a logs/selection.log
