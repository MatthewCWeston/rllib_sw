"""Uniform weight average ("model soup" / SWA-style) of several snapshots of one lineage.
    python -m fastsw.soup out.pt runs/A2/it07000.pt runs/A2/it07025.pt ...
All float tensors (weights and obs-norm statistics) are averaged; the cfg of the last snapshot is kept.
"""
import os
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
import sys
import torch

out, srcs = sys.argv[1], sys.argv[2:]
cks = [torch.load(p, map_location="cpu") for p in srcs]
state = {}
for k, v in cks[-1]["state"].items():
    if v.is_floating_point():
        state[k] = torch.stack([c["state"][k].double() for c in cks]).mean(0).to(v.dtype)
    else:
        state[k] = v.clone()
torch.save({"cfg": cks[-1]["cfg"], "state": state}, out)
print(f"soup of {len(srcs)} -> {out}")
