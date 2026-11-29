"""Export a fastsw .pt to the repo's RLlib RLModule format and check the exported module against the .pt network
(logits with seeded dropout and without dropout) on real observations.
    python -m fastsw.verify_export runs/S1/it02000.pt exported/S1_it02000
"""
import os
import sys
import torch
from ray.rllib.core.columns import Columns
from classes.inference_helpers import load_checkpoint
from classes.attention_encoder import DROPOUT_SEED
from fastsw.env import BatchedSW
from fastsw.model import SWNet, actor_logits, unsqueeze_params
from fastsw.test_model import compact, to_rllib


def main():
    src, dst = sys.argv[1], os.path.abspath(sys.argv[2])
    ck = torch.load(src, map_location="cpu")
    net = SWNet(**ck["cfg"])
    net.load_state_dict(ck["state"], strict=False)
    net.export_rllib(dst, "checkpoints_release/1111")
    torch.manual_seed(0)
    env = BatchedSW(512, device="cuda", random_orbit_prob=0.75, seed=5)
    for _ in range(40):
        a = torch.stack([torch.randint(0, n, (512, 2), device="cuda") for n in (2, 3, 2, 2)], -1)
        a[..., 3] = (torch.rand(512, 2, device="cuda") < 0.02).long()
        o, *_ = env.step(a)
    o = {k: v[:, 0].cpu() for k, v in o.items()}
    for k in ("mf", "mh"):
        o[k + "_mask"], o[k] = compact(o[k + "_mask"], o[k])
    rl = load_checkpoint(dst, "my_policy")
    rl.eval()
    P = unsqueeze_params({k: v.detach() for k, v in net.actor_params().items()})
    ob = {k: v.unsqueeze(0) for k, v in o.items()}
    seeds = torch.randint(0, 0x7FFFFFFF, (512,))
    with torch.no_grad():
        ref = rl._forward({Columns.OBS: to_rllib(o), DROPOUT_SEED: seeds})[Columns.ACTION_DIST_INPUTS]
        mine = actor_logits(P, ob, seeds.unsqueeze(0), p_drop=net.cfg["dropout"])[0]
        ref0 = rl._forward({Columns.OBS: to_rllib(o)})[Columns.ACTION_DIST_INPUTS]
        mine0 = actor_logits(P, ob, None, 0.0)[0]
    e1, e0 = (ref - mine).abs().max().item(), (ref0 - mine0).abs().max().item()
    print(f"exported {src} -> {dst}: logits max|diff| seeded-dropout {e1:.2e}, no-dropout {e0:.2e}")
    assert e1 < 1e-3 and e0 < 1e-3, "export mismatch"


if __name__ == "__main__":
    main()
