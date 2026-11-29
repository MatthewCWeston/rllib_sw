"""
Cross-check GPU-env match statistics in the ORIGINAL environments/SW_1v1_env.py (CPU), using the verified
model port for (batched, CPU) inference. Each worker runs M original envs in lockstep.

    python -m fastsw.validate_cpu --a checkpoints_release/pfsp --b checkpoints_release/1111 --workers 20 --envs 32
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU-only: never create CUDA contexts in the worker pool
import argparse
import multiprocessing as mp
import os
import numpy as np


def worker(args):
    wid, pa, pb, M, rop, swap, shifts = args
    import torch
    torch.set_num_threads(1)
    from environments.SW_1v1_env import SW_1v1_env
    from fastsw.model import SWNet, actor_logits, sample_actions, unsqueeze_params
    def load(p):
        if p.endswith(".pt"):
            ck = torch.load(p, map_location="cpu")
            net = SWNet(**ck["cfg"])
            net.load_state_dict(ck["state"], strict=False)
            return net
        return SWNet.from_rllib(os.path.abspath(p))
    nets = [unsqueeze_params({k: v.detach() for k, v in load(p).actor_params().items()}) for p in (pa, pb)]
    shifts = list(shifts)
    if swap:
        nets = nets[::-1]
        shifts = shifts[::-1]
    cfg = {"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True, "random_orbit_prob": rop}
    envs = [SW_1v1_env(cfg) for _ in range(M)]
    obs = []
    for k, e in enumerate(envs):
        e.rng = np.random.default_rng(10_000 * wid + k + (500 if swap else 0))
        obs.append(e.reset()[0])
    done = np.zeros(M, bool)
    res = np.ones(M, int)
    torch.manual_seed(wid + (1000 if swap else 0))

    def batch(side):
        o = {"self": [], "opp": [], "mf": [], "mh": [], "mf_mask": [], "mh_mask": []}
        for ob in obs:
            d = ob[side]
            o["self"].append(d["self"]); o["opp"].append(d["opponent"])
            for key, k2 in (("missiles_friendly", "mf"), ("missiles_hostile", "mh")):
                enc = d[key]
                o[k2 + "_mask"].append(enc[:6] > 0.5)
                o[k2].append(enc[32:32 + 6 * 9].reshape(6, 9))
        return {k: torch.tensor(np.array(v)).unsqueeze(0).float() if "mask" not in k else
                torch.tensor(np.array(v)).unsqueeze(0) for k, v in o.items()}

    with torch.no_grad():
        for t in range(900):
            acts = []
            for side in (0, 1):
                b = batch(side)
                s = torch.randint(0, 0x7FFFFFFF, (1, M))
                lg = actor_logits(nets[side], b, s, 0.1, id_shift=shifts[side])[0]
                a, _ = sample_actions(lg)
                acts.append(a.numpy())
            for k, e in enumerate(envs):
                if done[k]:
                    continue
                ob, r, te, tr, _ = e.step({0: acts[0][k], 1: acts[1][k]})
                obs[k] = ob
                if te["__all__"] or tr["__all__"]:
                    done[k] = True
                    res[k] = 0 if r[0] > 0 else (2 if r[0] < 0 else 1)
            if done.all():
                break
    if swap:
        res = 2 - res  # report from the perspective of agent a
    return np.bincount(res, minlength=3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--envs", type=int, default=32)
    ap.add_argument("--random-orbit-prob", type=float, default=0.0)
    ap.add_argument("--a-shift", type=int, default=0, help="dropout token-id shift for a (pfsp natively uses 1)")
    ap.add_argument("--b-shift", type=int, default=0)
    args = ap.parse_args()
    jobs = [(w, args.a, args.b, args.envs, args.random_orbit_prob, w % 2 == 1, (args.a_shift, args.b_shift))
            for w in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        out = sum(pool.map(worker, jobs))
    n = out.sum()
    sc = (out[0] + out[2] * 0 + out[1] / 2) / n
    se = np.sqrt(sc * (1 - sc) / n)
    print(f"ORIGINAL ENV: {os.path.basename(args.a)} vs {os.path.basename(args.b)}: W-D-L {out[0]}-{out[1]}-{out[2]} "
          f"score {sc:.3f} +- {se:.3f} (n={n})")


if __name__ == "__main__":
    main()
