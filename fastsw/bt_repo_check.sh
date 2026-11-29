#!/bin/bash
# Check the exported agent with the repo's own tool (agent_comparison/BradleyTerry_rllib.py, RLlib, original env):
# Bradley-Terry ratings of the exported agent and the three release agents. CPU only.
#   bash fastsw/bt_repo_check.sh exported/final_agent [episodes]     -> logs/bt_repo.log
cd /workspace/rllib_sw
source /venv/main/bin/activate >/dev/null
EXP=$(realpath $1); N=${2:-1200}
D=runs/bt_agents; rm -rf $D; mkdir -p $D
ln -s $EXP $D/final_agent
for r in pfsp 1111 1110; do ln -s $(realpath checkpoints_release/$r) $D/release_$r; done
echo "=== $(date) BradleyTerry_rllib, $N episodes: $EXP vs release agents" >> logs/bt_repo.log
CUDA_VISIBLE_DEVICES="" python -m agent_comparison.BradleyTerry_rllib \
  --env-config '{"speed": 5.0, "ep_length": 4096, "aug_obs": true, "stochastic_hspace": true}' \
  --attn-dim 128 --attn-ff-dim 1024 --use-layernorm --activation-fn leakyrelu --envs-per-env-runner 4 \
  --evaluation-duration $N --eval-batch-size $N --evaluation-num-env-runners 20 --agent-folder $D 2>&1 \
  | grep -v -i warn | sed 's/\x1b\[[0-9;]*m//g' | grep -E "│|DIFF|Error|Traceback" | tee -a logs/bt_repo.log
