"""
Drop-in PyTorch/ONNX inference wrapper compatible with rllib_sw's SW_1v1_env observation dict
and MultiDiscrete([2, 3, 2, 2]) action space.
Can be imported directly into rllib_sw's launch_game_MA.py or wrapped in an RLlib TorchRLModule.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import torch

from models.export_rllib_onnx import SpaceWarTorchActor


class SpaceWarChampionPlayer:
    """Self-contained player loading actor.pt and acting directly on SW_1v1_env obs dicts."""
    def __init__(self, pt_path: str, greedy: bool = False, device: str = "cpu"):
        ckpt = torch.load(pt_path, map_location=device, weights_only=False)
        self.arch_cfg = ckpt["arch_cfg"]
        self.meta = ckpt.get("meta", {})
        self.device = torch.device(device)
        self.greedy = greedy
        self.model = SpaceWarTorchActor(self.arch_cfg).to(self.device).eval()
        self.model.load_state_dict(ckpt["state_dict"])
        self.use_gru = bool(self.arch_cfg.get("use_gru", False))
        self.action_mode = self.arch_cfg.get("action_mode", "multidiscrete")
        self.carry: Optional[torch.Tensor] = None
        self.reset()

    def reset(self):
        if self.use_gru:
            self.carry = torch.zeros((1, self.arch_cfg["head_hidden"]), dtype=torch.float32, device=self.device)
        else:
            self.carry = None

    @torch.no_grad()
    def act(self, obs_dict: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> List[int]:
        s = torch.tensor(np.asarray(obs_dict["self"], dtype=np.float32), device=self.device).unsqueeze(0)
        o = torch.tensor(np.asarray(obs_dict["opponent"], dtype=np.float32), device=self.device).unsqueeze(0)

        mf_raw = np.asarray(obs_dict["missiles_friendly"], dtype=np.float32)
        mh_raw = np.asarray(obs_dict["missiles_hostile"], dtype=np.float32)
        # Compact active missiles into 8 slots (at most 6 can ever be in flight simultaneously)
        mf_mask_all = mf_raw[:32]
        mf_vals_all = mf_raw[32:].reshape(32, 9)
        mf_idx = np.where(mf_mask_all > 0.5)[0][:8]
        mf_mask = np.zeros((1, 8), dtype=np.float32)
        mf_obs = np.zeros((1, 8, 9), dtype=np.float32)
        mf_mask[0, :len(mf_idx)] = 1.0
        if len(mf_idx) > 0:
            mf_obs[0, :len(mf_idx)] = mf_vals_all[mf_idx]

        mh_mask_all = mh_raw[:32]
        mh_vals_all = mh_raw[32:].reshape(32, 9)
        mh_idx = np.where(mh_mask_all > 0.5)[0][:8]
        mh_mask = np.zeros((1, 8), dtype=np.float32)
        mh_obs = np.zeros((1, 8, 9), dtype=np.float32)
        mh_mask[0, :len(mh_idx)] = 1.0
        if len(mh_idx) > 0:
            mh_obs[0, :len(mh_idx)] = mh_vals_all[mh_idx]

        t_mf = torch.tensor(mf_obs, device=self.device)
        t_mfm = torch.tensor(mf_mask, device=self.device)
        t_mh = torch.tensor(mh_obs, device=self.device)
        t_mhm = torch.tensor(mh_mask, device=self.device)

        if self.use_gru:
            logits, self.carry = self.model(s, o, t_mf, t_mfm, t_mh, t_mhm, self.carry)
        else:
            logits = self.model(s, o, t_mf, t_mfm, t_mh, t_mhm)
        lg = logits[0].cpu().numpy()

        if rng is None:
            rng = np.random.default_rng()

        if self.action_mode == "joint24":
            if self.greedy:
                idx = int(np.argmax(lg))
            else:
                e = np.exp(lg - np.max(lg))
                idx = int(rng.choice(24, p=e / np.sum(e)))
            return [idx // 12, (idx // 4) % 3, (idx // 2) % 2, idx % 2]
        else:
            acts, p = [], 0
            for n in (2, 3, 2, 2):
                sub = lg[p:p + n]
                if self.greedy:
                    acts.append(int(np.argmax(sub)))
                else:
                    e = np.exp(sub - np.max(sub))
                    acts.append(int(rng.choice(n, p=e / np.sum(e))))
                p += n
            return acts


class SpaceWarOnnxPlayer:
    """Zero-PyTorch, ultra-fast (~0.68 ms/step on 1 CPU thread) ONNXRuntime drop-in player for SW_1v1_env."""
    def __init__(self, onnx_path: str, greedy: bool = False, num_threads: int = 1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.greedy = greedy

    def reset(self):
        pass

    def act(self, obs_dict: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> List[int]:
        mf_raw = np.asarray(obs_dict["missiles_friendly"], dtype=np.float32)
        mh_raw = np.asarray(obs_dict["missiles_hostile"], dtype=np.float32)
        mf_idx = np.where(mf_raw[:32] > 0.5)[0][:8]
        mf_mask = np.zeros((1, 8), dtype=np.float32)
        mf_obs = np.zeros((1, 8, 9), dtype=np.float32)
        if len(mf_idx) > 0:
            mf_mask[0, :len(mf_idx)] = 1.0
            mf_obs[0, :len(mf_idx)] = mf_raw[32:].reshape(32, 9)[mf_idx]
        mh_idx = np.where(mh_raw[:32] > 0.5)[0][:8]
        mh_mask = np.zeros((1, 8), dtype=np.float32)
        mh_obs = np.zeros((1, 8, 9), dtype=np.float32)
        if len(mh_idx) > 0:
            mh_mask[0, :len(mh_idx)] = 1.0
            mh_obs[0, :len(mh_idx)] = mh_raw[32:].reshape(32, 9)[mh_idx]

        logits = self.sess.run(None, {
            "self_obs": np.asarray(obs_dict["self"], dtype=np.float32)[None, :],
            "opp_obs": np.asarray(obs_dict["opponent"], dtype=np.float32)[None, :],
            "mf_obs": mf_obs, "mf_mask": mf_mask,
            "mh_obs": mh_obs, "mh_mask": mh_mask,
        })[0][0]

        if rng is None:
            rng = np.random.default_rng()
        if logits.shape[0] == 24:
            if self.greedy:
                idx = int(np.argmax(logits))
            else:
                e = np.exp(logits - np.max(logits))
                idx = int(rng.choice(24, p=e / np.sum(e)))
            return [idx // 12, (idx // 4) % 3, (idx // 2) % 2, idx % 2]
        acts, p = [], 0
        for n in (2, 3, 2, 2):
            sub = logits[p:p + n]
            if self.greedy:
                acts.append(int(np.argmax(sub)))
            else:
                e = np.exp(sub - np.max(sub))
                acts.append(int(rng.choice(n, p=e / np.sum(e))))
            p += n
        return acts


class SpaceWarNashEnsemblePlayer:
    """Samples one ONNX policy per episode according to the Grand Final Nash equilibrium weights."""
    def __init__(self, onnx_paths: List[str], weights: List[float], greedy: bool = False):
        self.players = [SpaceWarOnnxPlayer(p, greedy=greedy) for p in onnx_paths]
        w = np.asarray(weights, dtype=np.float64)
        self.probs = w / np.sum(w)
        self.active = self.players[0]

    def reset(self, rng: Optional[np.random.Generator] = None):
        if rng is None:
            rng = np.random.default_rng()
        idx = int(rng.choice(len(self.players), p=self.probs))
        self.active = self.players[idx]
        self.active.reset()

    def act(self, obs_dict: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> List[int]:
        return self.active.act(obs_dict, rng=rng)

