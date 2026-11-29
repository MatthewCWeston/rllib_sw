"""Per-game statistics + death-cause breakdown in the ORIGINAL env (CPU only): failed hyperspace re-entry (ship exactly at (0,0)),
star collision, missile hit; plus draws. Same match setup as validate_cpu (both sides, sampled actions).
    python -m fastsw.deaths_cpu --a runs/A2/it03300.pt --b checkpoints_release/pfsp
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import argparse
import multiprocessing as mp
import numpy as np


def worker(args):
    wid, pa, pb, M, rop, swap = args
    import torch
    torch.set_num_threads(1)
    from environments.SW_1v1_env import SW_1v1_env
    from environments.SpaceWar_constants import PLAYER_SIZE
    from fastsw.model import SWNet, actor_logits, sample_actions, unsqueeze_params

    def load(p):
        if p.endswith(".pt"):
            ck = torch.load(p, map_location="cpu")
            net = SWNet(**ck["cfg"])
            net.load_state_dict(ck["state"], strict=False)
            return net
        return SWNet.from_rllib(os.path.abspath(p))
    nets = [unsqueeze_params({k: v.detach() for k, v in load(p).actor_params().items()}) for p in (pa, pb)]
    if swap:
        nets = nets[::-1]
    cfg = {"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True, "random_orbit_prob": rop}
    envs = [SW_1v1_env(cfg) for _ in range(M)]
    obs = []
    for k, e in enumerate(envs):
        e.rng = np.random.default_rng(10_000 * wid + k + (500 if swap else 0) + 31)
        obs.append(e.reset()[0])
    done = np.zeros(M, bool)
    # per game: outcome for agent a (0 win, 1 draw, 2 loss), cause of a's death, cause of b's death, length
    rec = []
    torch.manual_seed(wid + (1000 if swap else 0) + 31)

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

    a_idx = 1 if swap else 0
    with torch.no_grad():
        for t in range(900):
            acts = []
            for side in (0, 1):
                b = batch(side)
                s = torch.randint(0, 0x7FFFFFFF, (1, M))
                acts.append(sample_actions(actor_logits(nets[side], b, s, 0.1)[0])[0].numpy())
            for k, e in enumerate(envs):
                if done[k]:
                    continue
                ob, r, te, tr, _ = e.step({0: acts[0][k], 1: acts[1][k]})
                obs[k] = ob
                if te["__all__"] or tr["__all__"]:
                    done[k] = True
                    causes = []
                    for i in range(2):
                        p = np.asarray(e.playerShips[i].pos, dtype=float)
                        dead = te["__all__"] and (r[i] < 0 or (r[0] == 0 and r[1] == 0))
                        if not dead:
                            causes.append("-")
                        elif np.all(p == 0):
                            causes.append("hyperfail")
                        elif np.linalg.norm(p) < PLAYER_SIZE:
                            causes.append("star")
                        else:
                            causes.append("missile")
                    ra = r[a_idx]
                    res = 0 if ra > 0 else (2 if ra < 0 else 1)
                    sh = e.playerShips
                    rec.append((res, causes[a_idx], causes[1 - a_idx], t + 1,
                                8 - sh[a_idx].h_charges, 8 - sh[1 - a_idx].h_charges,
                                32 - sh[a_idx].stored_missiles, 32 - sh[1 - a_idx].stored_missiles))
            if done.all():
                break
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True)
    ap.add_argument("--b", required=True)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--envs", type=int, default=96)
    ap.add_argument("--random-orbit-prob", type=float, default=0.0)
    ap.add_argument("--stats", action="store_true")
    args = ap.parse_args()
    jobs = [(w, args.a, args.b, args.envs, args.random_orbit_prob, w % 2 == 1) for w in range(args.workers)]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        rec = sum(pool.map(worker, jobs), [])
    n = len(rec)
    res = np.array([r[0] for r in rec])
    lens = np.array([r[3] for r in rec])
    sc = ((res == 0).sum() + (res == 1).sum() / 2) / n
    print(f"ORIGINAL ENV {os.path.basename(args.a)} vs {os.path.basename(args.b)} (rop {args.random_orbit_prob}): "
          f"W-D-L {(res == 0).sum()}-{(res == 1).sum()}-{(res == 2).sum()} score {sc:.3f} mean len {lens.mean():.0f}")
    for who, j in (("A", 1), ("B", 2)):
        cnt = {c: sum(1 for r in rec if r[j] == c) for c in ("hyperfail", "star", "missile")}
        print(f"  {who} deaths: " + " ".join(f"{c}={v}" for c, v in cnt.items()))
    if args.stats:
        R = np.array([(r[0], r[3], r[4], r[5], r[6], r[7]) for r in rec], dtype=float)
        res, L, ja, jb, sa, sb = R.T
        print(f"  mean jumps A {ja.mean():.2f} B {jb.mean():.2f} | mean shots A {sa.mean():.1f} B {sb.mean():.1f}")
        for k in range(0, 5):
            m = ja == k
            if m.sum() > 20:
                print(f"  A made {k} jumps: {int(m.sum()):4d} games, A score {((res[m] == 0).sum() + (res[m] == 1).sum() / 2) / m.sum():.3f}")
        d = ja - jb
        for k in (-2, -1, 0, 1, 2):
            m = d == k
            if m.sum() > 20:
                print(f"  jumps(A)-jumps(B)={k:+d}: {int(m.sum()):4d} games, A score {((res[m] == 0).sum() + (res[m] == 1).sum() / 2) / m.sum():.3f}")
        hf = [r for r in rec if r[1] == "hyperfail"]
        print("  A's hyperfail deaths by jump number:", np.bincount([r[4] for r in hf], minlength=9)[1:6].tolist())
        hfb = [r for r in rec if r[2] == "hyperfail"]
        print("  B's hyperfail deaths by jump number:", np.bincount([r[5] for r in hfb], minlength=9)[1:6].tolist())


if __name__ == "__main__":
    main()
