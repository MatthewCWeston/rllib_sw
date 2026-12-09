#!/usr/bin/env python3
"""
Verify that an exported native `carbon_improvements` RLlib checkpoint (`my_policy` + `shared_critic`)
works seamlessly across ALL native `carbon_improvements` entry points:
  1. `classes.inference_helpers.load_checkpoint` + `query_model` + `query_value` on `SW_1v1_env`
  2. `run_training_MA.py --carbon-recipe --restore-checkpoint ...` (restores BOTH actor & shared_critic!)
"""
import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
from ci_tpu import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from environments.SW_1v1_env import SW_1v1_env
from classes.inference_helpers import load_checkpoint, query_model, query_value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="Path to exported native RLlib checkpoint root")
    args = ap.parse_args()
    ckpt = os.path.abspath(args.ckpt)

    # 1. Verify inference_helpers on SW_1v1_env
    env = SW_1v1_env({
        "speed": 5.0, "ep_length": 4096, "aug_obs": True,
        "physics_obs": True, "compact_missile_buffer": True, "stochastic_hspace": True,
    })
    agent = load_checkpoint(ckpt, "my_policy")
    obs, _ = env.reset(seed=0)
    for _ in range(10):
        a0 = query_model(agent, obs[0], env.action_spaces[0])
        a1 = query_model(agent, obs[1], env.action_spaces[1])
        v0 = query_value(agent, obs[0], env)
        assert len(a0) == 4 and len(a1) == 4 and np.isfinite(v0)
        obs, _, term, trunc, _ = env.step({0: a0, 1: a1})
        if term["__all__"] or trunc["__all__"]:
            break
    print("[VERIFY-RLLIB] 1/2 inference_helpers (load_checkpoint / query_model / query_value): PASSED!")

    # 2. Verify run_training_MA.py --carbon-recipe --restore-checkpoint loads BOTH my_policy & shared_critic!
    with tempfile.TemporaryDirectory() as td:
        cmd = [
            sys.executable, str(REPO_ROOT / "run_training_MA.py"),
            "--carbon-recipe",
            "--restore-checkpoint", ckpt,
            "--no-vf-reset",
            "--results-path", td,
            "--experiment-name", "verify_compat",
            "--trial-name", "t0",
            "--num-env-runners", "0",
            "--gpus-per-learner", "0",
            "--envs-per-env-runner", "2",
            "--batch-size", "256",
            "--minibatch-size", "128",
            "--critic-batch-size", "128",
            "--stop-iters", "1",
            "--checkpoint-freq", "0",
        ]
        env_d = dict(os.environ)
        env_d["PYTHONPATH"] = str(REPO_ROOT)
        env_d["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
        subprocess.run(cmd, env=env_d, check=True)
    print("[VERIFY-RLLIB] 2/2 run_training_MA.py --carbon-recipe --restore-checkpoint: PASSED!")


if __name__ == "__main__":
    main()
