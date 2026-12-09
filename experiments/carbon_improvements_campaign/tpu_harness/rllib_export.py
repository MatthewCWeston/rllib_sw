"""
Lossless Exporter from `ci_tpu` JAX `.pkl` checkpoints -> Native `carbon_improvements` RLlib Checkpoints
(`DeterministicTorchModule` + optional `SharedCriticModule` simplex4_sym).

Run under the RLlib Python 3.12 venv (CPU PyTorch, zero TPU contention):
  TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    <cpu_venv>/bin/python -m experiments.carbon_improvements_campaign.tpu_harness.rllib_export \
    --pkl <ckpt.pkl> --out-dir <rllib_ckpt_dir>
"""
import argparse
import json
import os
import pickle
from pathlib import Path
from typing import Any, Dict, Optional

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")

import numpy as np
import torch


def _t(arr) -> torch.Tensor:
    return torch.tensor(np.asarray(arr, dtype=np.float32), dtype=torch.float32)


def _copy_dense(sd: Dict[str, torch.Tensor], prefix: str, node: Dict[str, Any]):
    sd[f"{prefix}.weight"] = _t(node["kernel"]).T.contiguous()
    sd[f"{prefix}.bias"] = _t(node["bias"]).contiguous()


def _copy_ln(sd: Dict[str, torch.Tensor], prefix: str, node: Dict[str, Any]):
    sd[f"{prefix}.weight"] = _t(node["scale"]).contiguous()
    sd[f"{prefix}.bias"] = _t(node["bias"]).contiguous()


def _copy_embed_mlp(sd: Dict[str, torch.Tensor], prefix: str, enc: Dict[str, Any], jname: str):
    _copy_dense(sd, f"{prefix}.l1", enc[f"{jname}_l1"])
    _copy_ln(sd, f"{prefix}.ln", enc[f"{jname}_ln"])
    _copy_dense(sd, f"{prefix}.l2", enc[f"{jname}_l2"])


def jax_actor_to_rllib_state_dict(actor_params: Dict[str, Any], arch_cfg: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    p = actor_params["params"] if "params" in actor_params else actor_params
    enc = p["encoder"]
    sd: Dict[str, torch.Tensor] = {}
    ep = "encoder.actor_encoder"

    _copy_embed_mlp(sd, f"{ep}.embs.self", enc, "emb_self")
    _copy_embed_mlp(sd, f"{ep}.embs.opponent", enc, "emb_opp")
    _copy_embed_mlp(sd, f"{ep}.embs.missiles_friendly", enc, "emb_mf")
    _copy_embed_mlp(sd, f"{ep}.embs.missiles_hostile", enc, "emb_mh")

    n_layers = int(arch_cfg.get("num_layers", 2))
    ff_type = arch_cfg.get("ff_type", "swiglu")
    for i in range(n_layers):
        blk = enc[f"block_{i}"]
        bp = f"{ep}.mha.{i}"
        _copy_ln(sd, f"{bp}.norm_attn", blk["LayerNorm_0"])
        _copy_dense(sd, f"{bp}.qkv", blk["Dense_0"])
        _copy_dense(sd, f"{bp}.out_proj", blk["Dense_1"])
        _copy_ln(sd, f"{bp}.norm_ff", blk["LayerNorm_1"])
        if ff_type == "swiglu":
            _copy_dense(sd, f"{bp}.ff_gu", blk["ff_gu"])
            _copy_dense(sd, f"{bp}.ff_out", blk["ff_out"])
        else:
            _copy_dense(sd, f"{bp}.l1", blk["Dense_2"])
            _copy_dense(sd, f"{bp}.l2", blk["Dense_3"])

    _copy_ln(sd, f"{ep}.final_ln", enc["final_ln"])
    _copy_dense(sd, "pi.fc0", p["fc0"])
    _copy_ln(sd, "pi.ln0", p["ln0"])
    _copy_dense(sd, "pi.fc1", p["fc1"])
    _copy_ln(sd, "pi.ln1", p["ln1"])
    _copy_dense(sd, "pi.out", p["logits"])
    return sd


def jax_critic_to_rllib_state_dict(
    critic_params: Dict[str, Any], arch_cfg: Dict[str, Any], max_opponents: int = 200
) -> Dict[str, torch.Tensor]:
    p = critic_params["params"] if "params" in critic_params else critic_params
    base = p["base"]
    enc = base["encoder"]
    sd: Dict[str, torch.Tensor] = {}
    ep = "encoder.critic_encoder"

    _copy_embed_mlp(sd, f"{ep}.embs.self", enc, "emb_self")
    _copy_embed_mlp(sd, f"{ep}.embs.opponent", enc, "emb_opp")
    _copy_embed_mlp(sd, f"{ep}.embs.missiles_friendly", enc, "emb_mf")
    _copy_embed_mlp(sd, f"{ep}.embs.missiles_hostile", enc, "emb_mh")
    if "emb_opp_priv_l1" in enc:
        _copy_embed_mlp(sd, f"{ep}.emb_opp_priv", enc, "emb_opp_priv")
    if "emb_time" in enc:
        _copy_dense(sd, f"{ep}.emb_time", enc["emb_time"])
    if "emb_agent_id" in enc:
        emb = _t(enc["emb_agent_id"]["embedding"])
        out_emb = torch.zeros((max_opponents, emb.shape[1]), dtype=torch.float32)
        n_copy = min(max_opponents, emb.shape[0])
        out_emb[:n_copy] = emb[:n_copy]
        sd[f"{ep}.emb_agent_id.weight"] = out_emb

    n_layers = int(arch_cfg.get("critic_layers", 2))
    for i in range(n_layers):
        blk = enc[f"block_{i}"]
        bp = f"{ep}.mha.{i}"
        _copy_ln(sd, f"{bp}.norm_attn", blk["LayerNorm_0"])
        _copy_dense(sd, f"{bp}.qkv", blk["Dense_0"])
        _copy_dense(sd, f"{bp}.out_proj", blk["Dense_1"])
        _copy_ln(sd, f"{bp}.norm_ff", blk["LayerNorm_1"])
        _copy_dense(sd, f"{bp}.l1", blk["Dense_2"])
        _copy_dense(sd, f"{bp}.l2", blk["Dense_3"])

    _copy_ln(sd, f"{ep}.final_ln", enc["final_ln"])
    _copy_dense(sd, "vf.fc0", base["fc0"])
    _copy_ln(sd, "vf.ln0", base["ln0"])
    _copy_dense(sd, "vf.fc1", base["fc1"])
    _copy_ln(sd, "vf.ln1", base["ln1"])
    if "vf_logits" in base:
        _copy_dense(sd, "vf.out", base["vf_logits"])
    else:
        _copy_dense(sd, "vf.out", base["vf_out"])
    return sd


def export_to_rllib_checkpoint(
    pkl_path: str,
    out_dir: str,
    export_critic: bool = True,
    max_opponents: int = 200,
) -> Dict[str, Any]:
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    from environments.SW_1v1_env import SW_1v1_env
    from classes.attention_encoder import AttentionPPOCatalog, DeterministicTorchModule, ENTITY_POOL
    from classes.shared_critic import SharedCriticModule, SHARED_CRITIC_ID
    from callbacks.augment_critic_with_id import AugmentCriticWithOpponentID

    with open(pkl_path, "rb") as f:
        ck = pickle.load(f)
    ac = ck["arch_cfg"]

    env_cfg = {
        "speed": 5.0,
        "ep_length": 4096,
        "aug_obs": True,
        "physics_obs": True,
        "compact_missile_buffer": True,
        "stochastic_hspace": True,
    }
    env = SW_1v1_env(env_cfg)
    obs_space = env.observation_spaces[0]
    act_space = env.action_spaces[0]

    mc = {
        "attention_emb_dim": int(ac.get("d_model", 128)),
        "attn_ff_dim": int(ac.get("ff_dim", 512)),
        "attn_layers": int(ac.get("num_layers", 2)),
        "critic_layers": int(ac.get("critic_layers", 2)),
        "critic_ff_dim": int(ac.get("critic_ff_dim", 384)),
        "pre_ln": True,
        "ff_type": ac.get("ff_type", "swiglu"),
        "use_embed_mlp": True,
        "pool_operation": ENTITY_POOL,
        "cross_readout": bool(ac.get("cross_readout", True)),
        "residual_head": True,
        "ortho_init": True,
        "joint_actions": (ac.get("action_mode", "joint24") == "joint24"),
        "head_fcnet_hiddens": (int(ac.get("head_hidden", 256)), int(ac.get("head_hidden", 256))),
        "head_fcnet_activation": "relu",
        "override_activation_fn": True,
        "vf_share_layers": False,
        "head_fcnet_use_layernorm": True,
        "full_transformer": False,
        "recursive": False,
        "dropout": 0.0,
        "normalize_observations": False,
        "shared_critic": True,
        "critic_head": ac.get("critic_head", "simplex4"),
        "unified_agent_id": bool(ac.get("unified_agent_id", True)),
        "use_opp_ego": True,
    }

    actor_mod = RLModuleSpec(
        catalog_class=AttentionPPOCatalog,
        module_class=DeterministicTorchModule,
        observation_space=obs_space,
        action_space=act_space,
        model_config=dict(mc),
    ).build()
    actor_sd = jax_actor_to_rllib_state_dict(ck["actor_params"], ac)
    missing, unexpected = actor_mod.load_state_dict(actor_sd, strict=True)
    assert not missing and not unexpected, f"Actor mismatch: {missing=} {unexpected=}"

    out = Path(out_dir)
    rl_root = out / "learner_group" / "learner" / "rl_module"
    actor_dir = rl_root / "my_policy"
    actor_dir.mkdir(parents=True, exist_ok=True)
    actor_mod.save_to_path(actor_dir)
    n_actor_params = sum(p.numel() for p in actor_mod.parameters())

    n_critic_params = 0
    if export_critic and ck.get("critic_params") is not None and ac.get("critic_head") == "simplex4":
        aug = AugmentCriticWithOpponentID(
            max_opponents=max_opponents,
            module_name_to_id=lambda m: 0,
            shared_critic=True,
            vf_symmetry=True,
            pair_opp_obs=True,
            add_time_frac=True,
            env_speed=5.0,
            ep_length=4096.0,
        )
        c_obs_s = aug.recompute_output_observation_space(env.observation_spaces, None)[0]
        crit_mod = RLModuleSpec(
            catalog_class=AttentionPPOCatalog,
            module_class=SharedCriticModule,
            observation_space=c_obs_s,
            action_space=act_space,
            model_config={**mc, "vf_symmetry": True},
        ).build()
        crit_sd = jax_critic_to_rllib_state_dict(ck["critic_params"], ac, max_opponents=max_opponents)
        cmiss, cunexp = crit_mod.load_state_dict(crit_sd, strict=True)
        assert not cmiss and not cunexp, f"Critic mismatch: {cmiss=} {cunexp=}"
        crit_dir = rl_root / SHARED_CRITIC_ID
        crit_dir.mkdir(parents=True, exist_ok=True)
        crit_mod.save_to_path(crit_dir)
        n_critic_params = sum(p.numel() for p in crit_mod.parameters())

    # Also save standalone PyTorch actor weights + metadata
    torch.save({"state_dict": actor_mod.state_dict(), "model_config": mc, "arch_cfg": ac, "meta": ck.get("meta", {})}, out / "actor_rllib.pt")
    (out / "metadata.json").write_text(json.dumps({
        "source_pkl": str(pkl_path),
        "n_actor_params": n_actor_params,
        "n_critic_params": n_critic_params,
        "arch_cfg": ac,
        "meta": ck.get("meta", {}),
    }, indent=2, default=str))
    return {"actor_dir": str(actor_dir), "n_actor_params": n_actor_params, "n_critic_params": n_critic_params}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pkl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-critic", action="store_true")
    args = ap.parse_args()
    info = export_to_rllib_checkpoint(args.pkl, args.out_dir, export_critic=not args.no_critic)
    print(f"Exported native carbon_improvements RLlib checkpoint: {info}")
