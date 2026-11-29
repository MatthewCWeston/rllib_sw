"""Check fastsw.model against the RLlib module on real observations from the batched env.
    python -m fastsw.test_model
"""
import os
import numpy as np
import torch
from ray.rllib.core.columns import Columns
from classes.inference_helpers import load_checkpoint
from classes.attention_encoder import DROPOUT_SEED
from fastsw.env import BatchedSW
from fastsw.model import SWNet, actor_logits, critic_value, unsqueeze_params


def compact(mask, x):
    """(B, K, 9) ring-buffer layout -> (B, K, 9) with active rows first (stable order)."""
    order = torch.argsort((~mask).to(torch.int8), dim=1, stable=True)
    return torch.gather(mask, 1, order), torch.gather(x, 1, order[..., None].expand_as(x))


def to_rllib(o):
    B = o["self"].shape[0]
    out = {"self": o["self"], "opponent": o["opp"]}
    for key, ok, mk in (("missiles_friendly", "mf", "mf_mask"), ("missiles_hostile", "mh", "mh_mask")):
        m, x = o[mk], o[ok]
        enc = torch.zeros(B, 32 + 32 * 9)
        enc[:, :m.shape[1]] = m.float()
        enc[:, 32:32 + m.shape[1] * 9] = (x * m[..., None]).reshape(B, -1)
        out[key] = enc
    return dict(sorted(out.items()))


def main():
    torch.manual_seed(0)
    env = BatchedSW(512, device="cuda", random_orbit_prob=0.75, seed=3)
    # play random actions to get diverse states with missiles in flight
    for _ in range(40):
        a = torch.stack([torch.randint(0, n, (512, 2), device="cuda") for n in (2, 3, 2, 2)], -1)
        a[..., 3] = (torch.rand(512, 2, device="cuda") < 0.02).long()
        o, *_ = env.step(a)
    o = {k: v[:, 0].cpu() for k, v in o.items()}  # observer 0
    for k in ("mf", "mh"):
        o[k + "_mask"], o[k] = compact(o[k + "_mask"], o[k])
    print("missiles in batch: friendly", int(o["mf_mask"].sum()), "hostile", int(o["mh_mask"].sum()))
    for ck in ("1110", "1111", "pfsp"):
        path = os.path.abspath(f"checkpoints_release/{ck}")
        rl = load_checkpoint(path, "my_policy")
        net = SWNet.from_rllib(path)
        P = unsqueeze_params({**net.actor_params(), **net.critic_params()})
        ob = {k: v.unsqueeze(0) for k, v in o.items()}
        seeds = torch.randint(0, 0x7FFFFFFF, (512,))
        with torch.no_grad():
            rl.eval()
            ref = rl._forward({Columns.OBS: to_rllib(o), DROPOUT_SEED: seeds})[Columns.ACTION_DIST_INPUTS]
            mine = actor_logits(P, ob, seeds.unsqueeze(0), p_drop=0.1, id_shift=1 if ck == "pfsp" else 0)[0]
            ref0 = rl._forward({Columns.OBS: to_rllib(o)})[Columns.ACTION_DIST_INPUTS]
            mine0 = actor_logits(P, ob, None, 0.0)[0]
            e1, e0 = (ref - mine).abs().max().item(), (ref0 - mine0).abs().max().item()
            dd = (ref - ref0).abs().max().item()
            msg = f"{ck}: logits max|diff| seeded-dropout {e1:.2e}, no-dropout {e0:.2e} (dropout effect {dd:.2e})"
            if ck != "pfsp":
                v_ref = rl.compute_values({Columns.OBS: to_rllib(o)})
                v_mine = critic_value(P, ob)[0]
                msg += f", value {(v_ref - v_mine).abs().max().item():.2e}"
            print(msg)
    # export round-trip
    net = SWNet.from_rllib("checkpoints_release/1111")
    net.export_rllib("/tmp/claude-0/export_test", "checkpoints_release/1111")
    rl2 = load_checkpoint("/tmp/claude-0/export_test", "my_policy")
    rl2.eval()
    with torch.no_grad():
        a = rl2._forward({Columns.OBS: to_rllib(o)})[Columns.ACTION_DIST_INPUTS]
        b = load_checkpoint(os.path.abspath("checkpoints_release/1111"), "my_policy").eval()._forward({Columns.OBS: to_rllib(o)})[Columns.ACTION_DIST_INPUTS]
    print("export round-trip max|diff|", (a - b).abs().max().item())


if __name__ == "__main__":
    main()
