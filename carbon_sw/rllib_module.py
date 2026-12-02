#!/usr/bin/env python3
"""
Optional Ray RLlib `TorchRLModule` wrapper (`CarbonRLModule`) for `carbon_sw`.

On machines with `ray[rllib]` installed, `export_rllib_checkpoint` produces an RLlib
checkpoint compatible with `launch_game_MA.py --ckpt-path <rllib_out_dir>` while preserving
100% of `carbon_sw`'s exact 24-way joint action distribution (`joint24`).
On machines without `ray`, use `python -m carbon_sw.launch_game_carbon` directly.
"""
import os
from pathlib import Path
from typing import Any, Dict

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F

from carbon_sw.export import MAX_ACTIVE_MISSILES, CarbonTorchActor

try:
    from ray.rllib.core.columns import Columns
    from ray.rllib.core.rl_module.rl_module import RLModuleSpec
    from ray.rllib.core.rl_module.torch.torch_rl_module import TorchRLModule
    HAS_RAY = True
except ImportError:
    HAS_RAY = False
    TorchRLModule = object  # type: ignore


class CarbonRLModule(TorchRLModule):  # type: ignore[misc]
    def setup(self):
        cfg = dict(self.model_config["arch_cfg"])
        self.greedy = bool(self.model_config.get("greedy", False))
        self.actor = CarbonTorchActor(cfg)
        if "actor_state_dict_np" in self.model_config:
            sd = {k: torch.tensor(v, dtype=torch.float32) for k, v in self.model_config["actor_state_dict_np"].items()}
            self.actor.load_state_dict(sd)
        self.actor.eval()

    def _parse_obs_dict(self, obs: Dict[str, torch.Tensor]):
        s = obs["self"].float()
        o = obs["opponent"].float()
        if s.ndim == 1:
            s = s.unsqueeze(0)
            o = o.unsqueeze(0)
        B = s.shape[0]
        dev = s.device
        M = MAX_ACTIVE_MISSILES

        def _unpack_missiles(m_raw: torch.Tensor):
            if m_raw.ndim == 1:
                m_raw = m_raw.unsqueeze(0)
            m_raw = m_raw.float()
            flags = m_raw[:, :32]
            feats = m_raw[:, 32:].reshape(B, 32, 9)
            idx_grid = torch.arange(32, device=dev, dtype=torch.float32).unsqueeze(0)
            score = torch.where(flags > 0.5, 100.0 - idx_grid, -1000.0 - idx_grid)
            top_scores, top_idx = torch.topk(score, M, dim=1)
            mask = (top_scores > 0.0).float()
            picked = torch.gather(feats, 1, top_idx.unsqueeze(-1).expand(-1, -1, 9)) * mask.unsqueeze(-1)
            return picked, mask

        mf_obs, mf_mask = _unpack_missiles(obs["missiles_friendly"])
        mh_obs, mh_mask = _unpack_missiles(obs["missiles_hostile"])
        return s, o, mf_obs, mf_mask, mh_obs, mh_mask

    def _encode_joint24_to_9(self, logits: torch.Tensor, deterministic: bool) -> torch.Tensor:
        if logits.shape[-1] == 9:
            return logits
        if deterministic or self.greedy:
            idx = torch.argmax(logits, dim=-1)
        else:
            idx = torch.distributions.Categorical(logits=logits).sample()
        a0 = torch.div(idx, 12, rounding_mode="floor")
        a1 = torch.remainder(torch.div(idx, 4, rounding_mode="floor"), 3)
        a2 = torch.remainder(torch.div(idx, 2, rounding_mode="floor"), 2)
        a3 = torch.remainder(idx, 2)
        oh = torch.cat([
            F.one_hot(a0, 2),
            F.one_hot(a1, 3),
            F.one_hot(a2, 2),
            F.one_hot(a3, 2),
        ], dim=-1).float()
        return oh * 100.0 - 50.0

    def _forward_inference(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        with torch.no_grad():
            s, o, mf_o, mf_m, mh_o, mh_m = self._parse_obs_dict(batch[Columns.OBS])
            logits = self.actor(s, o, mf_o, mf_m, mh_o, mh_m)
            out9 = self._encode_joint24_to_9(logits, deterministic=False)
            return {Columns.ACTION_DIST_INPUTS: out9}

    def _forward_exploration(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._forward_inference(batch, **kwargs)

    def _forward_train(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._forward_inference(batch, **kwargs)

    def compute_values(self, batch: Dict[str, Any], embeddings=None) -> torch.Tensor:
        with torch.no_grad():
            s, o, _, _, _, _ = self._parse_obs_dict(batch[Columns.OBS])
            return torch.tanh(0.6 * (s[:, 6] - o[:, 6]) + 0.8 * (s[:, 9] - o[:, 9]) + 0.3 * (s[:, 8] - o[:, 8]))


def export_rllib_checkpoint(pt_actor_path: Path, rllib_out_dir: Path, greedy: bool = False):
    if not HAS_RAY:
        raise RuntimeError("Ray RLlib is not installed in this Python environment; use CarbonOnnxPlayer or launch_game_carbon.py.")
    blob = torch.load(pt_actor_path, map_location="cpu", weights_only=False)
    cfg = blob["arch_cfg"]
    sd = blob["state_dict"]

    obs_space = gym.spaces.Dict({
        "self": gym.spaces.Box(-np.inf, np.inf, shape=(16,), dtype=np.float64),
        "opponent": gym.spaces.Box(-np.inf, np.inf, shape=(22,), dtype=np.float64),
        "missiles_friendly": gym.spaces.Box(-np.inf, np.inf, shape=(320,), dtype=np.float64),
        "missiles_hostile": gym.spaces.Box(-np.inf, np.inf, shape=(320,), dtype=np.float64),
    })
    act_space = gym.spaces.MultiDiscrete([2, 3, 2, 2])
    spec = RLModuleSpec(
        module_class=CarbonRLModule,
        observation_space=obs_space,
        action_space=act_space,
        model_config={"arch_cfg": cfg, "greedy": greedy},
    )
    mod = spec.build()
    mod.actor.load_state_dict(sd)
    mod.eval()
    mod_dir = rllib_out_dir / "learner_group" / "learner" / "rl_module" / "my_policy"
    mod_dir.mkdir(parents=True, exist_ok=True)
    mod.save_to_checkpoint(str(mod_dir))
    return mod_dir
