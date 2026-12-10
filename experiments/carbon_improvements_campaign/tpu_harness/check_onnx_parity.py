"""RLlib checkpoint vs ONNX actor on identical game states (run in the CPU venv).

Two SW_1v1_env instances run in lockstep from the same seed and actions: one with the observation settings the RLlib
module was exported for (physics_obs + compact_missile_buffer, as in rllib_export.py), one with the settings the
official Python eval feeds the ONNX player. Each step both players' logits are computed from their own env's view.
Reports the largest logit and action-probability differences, how often the two pick different top actions, and
whether the two envs ever diverge; exits 0 when probabilities agree within 1e-4, top actions always match and the
envs never diverge.

usage (from the repo root, with the CPU venv's python):
  python -m experiments.carbon_improvements_campaign.tpu_harness.check_onnx_parity RLLIB_CKPT_DIR ACTOR_ONNX \\
      [--episodes 8] [--out OUT.json]
"""
import argparse
import json
import os
import sys

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import numpy as np
import onnxruntime as ort
import torch
from ray.rllib.core.columns import Columns

from classes.inference_helpers import load_checkpoint, obs_to_tensor
from environments.SW_1v1_env import SW_1v1_env

BASE = {"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True}
RL_CFG = {**BASE, "physics_obs": True, "compact_missile_buffer": True}   # rllib_export.py's env_cfg


def onnx_inputs(py_obs, M):
    """Same conversion as export_onnx.CarbonOnnxPlayer.act."""
    def buf(raw):
        raw = np.asarray(raw, dtype=np.float32)
        idx = np.where(raw[:32] > 0.5)[0][:M]
        mask = np.zeros((1, M), np.float32); obs = np.zeros((1, M, 9), np.float32)
        if len(idx):
            mask[0, :len(idx)] = 1.0
            obs[0, :len(idx)] = raw[32:].reshape(32, 9)[idx]
        return obs, mask
    mf, mfm = buf(py_obs["missiles_friendly"])
    mh, mhm = buf(py_obs["missiles_hostile"])
    return {"self_obs": np.asarray(py_obs["self"], np.float32)[None], "opp_obs": np.asarray(py_obs["opponent"], np.float32)[None],
            "mf_obs": mf, "mf_mask": mfm, "mh_obs": mh, "mh_mask": mhm}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("rllib_ckpt")
    ap.add_argument("onnx")
    ap.add_argument("--episodes", type=int, default=8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.rllib_ckpt = os.path.abspath(args.rllib_ckpt)  # RLModule.from_checkpoint needs an absolute path

    torch.set_num_threads(1)  # single-threaded, as the official eval runs the ONNX player; also lets checks run side by side
    module = load_checkpoint(args.rllib_ckpt, "my_policy")
    module.eval()
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(args.onnx, sess_options=so, providers=["CPUExecutionProvider"])
    M = int([i for i in sess.get_inputs() if i.name == "mf_obs"][0].shape[1])
    rng = np.random.default_rng(0)
    max_diff, n_states, max_desync = 0.0, 0, 0.0
    max_pdiff, argmax_mismatch = 0.0, 0
    for ep in range(args.episodes):
        ro = float(ep % 2)  # alternate Classic / Random-orbit starts
        env_rl, env_py = SW_1v1_env({**RL_CFG, "random_orbit_prob": ro}), SW_1v1_env({**BASE, "random_orbit_prob": ro})
        obs_rl, _ = env_rl.reset(seed=1000 + ep)
        obs_py, _ = env_py.reset(seed=1000 + ep)
        for _ in range(4096):
            acts = {}
            for i in (0, 1):
                with torch.no_grad():
                    lr = module.forward_inference({Columns.OBS: obs_to_tensor(obs_rl[i])})["action_dist_inputs"][0].numpy()
                lo = sess.run(None, onnx_inputs(obs_py[i], M))[0][0]
                max_diff = max(max_diff, float(np.max(np.abs(lr - lo))))
                pr, po = np.exp(lr - lr.max()), np.exp(lo - lo.max())
                max_pdiff = max(max_pdiff, float(np.max(np.abs(pr / pr.sum() - po / po.sum()))))
                argmax_mismatch += int(np.argmax(lr) != np.argmax(lo))
                n_states += 1
                e = np.exp(lo - lo.max()); idx = int(rng.choice(24, p=e / e.sum()))
                acts[i] = [idx // 12, (idx // 4) % 3, (idx // 2) % 2, idx % 2]
            obs_rl, _, term_rl, trunc_rl, _ = env_rl.step(acts)
            obs_py, _, term_py, trunc_py, _ = env_py.step(acts)
            desync = max(float(np.max(np.abs(np.asarray(env_rl.playerShips[k].pos) - np.asarray(env_py.playerShips[k].pos)))) for k in (0, 1))
            max_desync = max(max_desync, desync)
            done_rl = term_rl["__all__"] or trunc_rl["__all__"]
            if done_rl != (term_py["__all__"] or trunc_py["__all__"]):
                max_desync = float("inf")
            if done_rl:
                break
    res = {"rllib_ckpt": args.rllib_ckpt, "onnx": args.onnx, "states": n_states, "episodes": args.episodes,
           "max_logit_diff": max_diff, "max_prob_diff": max_pdiff, "argmax_mismatches": argmax_mismatch,
           "max_env_desync": max_desync}
    print(json.dumps(res), flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(res, f, indent=2)
    # float32 PyTorch-vs-ONNXRuntime kernels differ by ~1e-5..1e-4 in logits; what matters for play is the policy
    sys.exit(0 if (max_pdiff < 1e-4 and argmax_mismatch == 0 and max_desync == 0.0) else 1)


if __name__ == "__main__":
    main()
