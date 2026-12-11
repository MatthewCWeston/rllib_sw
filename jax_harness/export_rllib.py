"""
Converts the actor of a JAX harness checkpoint into an RLlib module, which plays in SW_1v1_env configured with
ENV_CONFIG (e.g. launch_game_MA.py). Run from the repo root, in the RLlib environment (JAX isn't needed):
    python -m jax_harness.export_rllib runs/final_agent.pkl runs/final_agent
"""
import argparse
import os
import pickle

import numpy as np
import torch
from ray.rllib.core.rl_module.rl_module import RLModuleSpec

from classes.attention_encoder import ENTITY_POOL, AttentionPPOCatalog, DeterministicTorchModule
from environments.SW_1v1_env import SW_1v1_env

ENV_CONFIG = {"speed": 5, "stochastic_hspace": True, "physics_obs": True} # The rules of jax_harness/env.py
MODEL_CONFIG = {
    "attention_emb_dim": 128,
    "attn_ff_dim": 512,
    "attn_layers": 2,
    "pre_ln": True,
    "embed_mlp": True,
    "dropout": 0.0,
    "pool_operation": ENTITY_POOL,
    "head_fcnet_hiddens": (256, 256),
    "residual_pi_head": True,
    "joint_actions": True,
    "vf_share_layers": False,
    "shared_critic": True, # Only the actor is exported
}


def actor_state_dict(params):
    """Flax actor parameters -> state dict of the RLlib module."""
    sd = {}
    def add(name, p, sep="."): # Dense kernels are (in, out); torch weights are (out, in)
        for k, v in ({"weight": p["kernel"].T, "bias": p["bias"]} if "kernel" in p else {"weight": p["scale"], "bias": p["bias"]}).items():
            sd[f"{name}{sep}{k}"] = torch.tensor(np.asarray(v, dtype=np.float32))
    enc, e = params["encoder"], "encoder.actor_encoder"
    for key, name in [("self", "emb_self"), ("opponent", "emb_opp"), ("missiles_friendly", "emb_mf"), ("missiles_hostile", "emb_mh")]:
        for i, layer in [(0, "l1"), (1, "ln"), (3, "l2")]:
            add(f"{e}.embs.{key}.{i}", enc[f"{name}_{layer}"])
    for i in range(MODEL_CONFIG["attn_layers"]):
        block, b = enc[f"block_{i}"], f"{e}.mha.{i}"
        add(f"{b}.norm_attn", block["LayerNorm_0"])
        add(f"{b}.mha.in_proj", block["Dense_0"], sep="_")
        add(f"{b}.mha.out_proj", block["Dense_1"])
        add(f"{b}.norm_ff", block["LayerNorm_1"])
        add(f"{b}.l1", block["ff_gu"])
        add(f"{b}.l2", block["ff_out"])
    add(f"{e}.final_norm", enc["final_ln"])
    for i in range(2):
        add(f"pi.layers.{i}.0", params[f"fc{i}"])
        add(f"pi.layers.{i}.1", params[f"ln{i}"])
    add("pi.out", params["logits"])
    return sd


def export(ckpt_path, out_dir):
    with open(ckpt_path, "rb") as f:
        params = pickle.load(f)["actor_params"]["params"]
    env = SW_1v1_env(ENV_CONFIG)
    module = RLModuleSpec(
        catalog_class=AttentionPPOCatalog,
        module_class=DeterministicTorchModule,
        observation_space=env.observation_spaces[0],
        action_space=env.action_spaces[0],
        model_config=MODEL_CONFIG,
    ).build()
    module.load_state_dict(actor_state_dict(params), strict=True)
    module.save_to_path(os.path.abspath(out_dir)) # RLlib takes absolute paths or URIs


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="A checkpoint (.pkl) saved by the JAX harness")
    parser.add_argument("out_dir")
    args = parser.parse_args()
    export(args.checkpoint, args.out_dir)
