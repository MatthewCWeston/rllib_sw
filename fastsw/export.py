"""Export a fastsw .pt checkpoint to the RLlib RLModule checkpoint format used by this repo.
    python -m fastsw.export runs/X/final.pt exported/my_agent
The result loads with classes.inference_helpers.load_checkpoint / launch_game_MA.py --ckpt-path and works in
agent_comparison/BradleyTerry_rllib.py --agent-folder.
"""
import sys
import torch
from fastsw.model import SWNet

src, dst = sys.argv[1], sys.argv[2]
ck = torch.load(src, map_location="cpu")
net = SWNet(**ck["cfg"])
net.load_state_dict(ck["state"], strict=False)
net.export_rllib(dst, "checkpoints_release/1111")
print("exported", src, "->", dst)
