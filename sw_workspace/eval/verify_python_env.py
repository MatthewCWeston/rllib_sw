#!/usr/bin/env python3
"""
Independent, 100%-JAX-free verification harness running on the EXACT UNMODIFIED
/content/rllib_sw/environments/SW_1v1_env.py across multiple CPU workers!
Supports evaluating:
  - rllib_sw release checkpoints (pfsp, 1111, 1110) in pure PyTorch
  - Exported PyTorch (.pt) or ONNX (.onnx) improved agents
"""
import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import pickle
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def _install_ray_stubs():
    if "ray" in sys.modules:
        return
    ray_mod = types.ModuleType("ray")
    rllib_mod = types.ModuleType("ray.rllib")
    env_mod = types.ModuleType("ray.rllib.env")
    ma_mod = types.ModuleType("ray.rllib.env.multi_agent_env")
    utils_mod = types.ModuleType("ray.rllib.utils")
    ann_mod = types.ModuleType("ray.rllib.utils.annotations")

    class _MultiAgentEnv:
        def __init__(self):
            self.metadata = {"render_modes": []}

    ma_mod.MultiAgentEnv = _MultiAgentEnv
    ann_mod.PublicAPI = lambda x: x
    sys.modules["ray"] = ray_mod
    sys.modules["ray.rllib"] = rllib_mod
    sys.modules["ray.rllib.env"] = env_mod
    sys.modules["ray.rllib.env.multi_agent_env"] = ma_mod
    sys.modules["ray.rllib.utils"] = utils_mod
    sys.modules["ray.rllib.utils.annotations"] = ann_mod

    cls_mod = types.ModuleType("classes")
    ae_mod = types.ModuleType("classes.attention_encoder")
    ae_mod.SELF = "self"
    ae_mod.CRITIC_ONLY = "CRITIC_ONLY"
    sys.modules["classes"] = cls_mod
    sys.modules["classes.attention_encoder"] = ae_mod

    spec = importlib.util.spec_from_file_location(
        "classes.repeated_space", "/content/rllib_sw/classes/repeated_space.py"
    )
    rep_mod = importlib.util.module_from_spec(spec)
    sys.modules["classes.repeated_space"] = rep_mod
    spec.loader.exec_module(rep_mod)


class ReleaseTorchPolicy:
    """Exact PyTorch inference for checkpoints_release/{1110,1111,pfsp}."""
    def __init__(self, ckpt_dir: str, greedy: bool = False):
        self.greedy = greedy
        with open(Path(ckpt_dir) / "module_state.pkl", "rb") as f:
            sd = pickle.load(f)
        self.t = {k: torch.tensor(np.asarray(v, dtype=np.float32)) for k, v in sd.items()}

    @torch.no_grad()
    def act(self, py_obs: dict, rng: np.random.Generator):
        t = self.t
        embs, masks = [], []
        for k in ["self", "opponent", "missiles_friendly", "missiles_hostile"]:
            v = torch.tensor(np.asarray(py_obs[k], dtype=np.float32))
            if k in ("missiles_friendly", "missiles_hostile"):
                mask = v[:32].unsqueeze(0)
                vals = v[32:].view(1, 32, 9)
                ml = int(mask.sum().item())
                if ml == 0:
                    continue
                vals, mask = vals[:, :ml, :], mask[:, :ml]
            else:
                vals = v.view(1, 1, -1)
                mask = torch.ones((1, 1))
            mean = t[f"encoder.actor_encoder.obs_norm.{k}_mean"]
            var = t[f"encoder.actor_encoder.obs_norm.{k}_var"]
            vals = ((vals - mean) / torch.sqrt(var + 1e-8)).clamp(-10.0, 10.0)
            embs.append(F.linear(vals, t[f"encoder.actor_encoder.embs.{k}.weight"], t[f"encoder.actor_encoder.embs.{k}.bias"]))
            masks.append(mask)

        x = torch.cat(embs, dim=1)
        mask = torch.cat(masks, dim=1)
        B, L, D = x.shape
        H = 4
        q, k_, v_ = F.linear(
            x,
            t["encoder.actor_encoder.mha.0.mha.in_proj_weight"],
            t["encoder.actor_encoder.mha.0.mha.in_proj_bias"],
        ).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4)
        scores = (q @ k_.transpose(-2, -1)) / math.sqrt(D // H)
        attn = scores.masked_fill((1 - mask).bool()[:, None, None, :], float("-inf")).softmax(-1)
        xa = F.linear(
            (attn @ v_).transpose(1, 2).reshape(B, L, D),
            t["encoder.actor_encoder.mha.0.mha.out_proj.weight"],
            t["encoder.actor_encoder.mha.0.mha.out_proj.bias"],
        )
        x = F.layer_norm(xa + x, (D,), t["encoder.actor_encoder.mha.0.norm_attn.weight"], t["encoder.actor_encoder.mha.0.norm_attn.bias"])
        xff = F.gelu(F.linear(x, t["encoder.actor_encoder.mha.0.l1.weight"], t["encoder.actor_encoder.mha.0.l1.bias"]))
        xff = F.linear(xff, t["encoder.actor_encoder.mha.0.l2.weight"], t["encoder.actor_encoder.mha.0.l2.bias"])
        x = F.layer_norm(xff + x, (D,), t["encoder.actor_encoder.mha.0.norm_ff.weight"], t["encoder.actor_encoder.mha.0.norm_ff.bias"])
        m3 = mask.unsqueeze(2)
        pooled = (x * m3).mean(dim=1) * m3.shape[1] / m3.sum(dim=1)
        h = F.linear(pooled, t["pi.net.mlp.0.weight"], t["pi.net.mlp.0.bias"])
        h = F.layer_norm(h, (256,), t["pi.net.mlp.1.weight"], t["pi.net.mlp.1.bias"])
        h = F.leaky_relu(h, 0.01)
        h = F.linear(h, t["pi.net.mlp.3.weight"], t["pi.net.mlp.3.bias"])
        h = F.layer_norm(h, (256,), t["pi.net.mlp.4.weight"], t["pi.net.mlp.4.bias"])
        h = F.leaky_relu(h, 0.01)
        logits = F.linear(h, t["pi.net.mlp.6.weight"], t["pi.net.mlp.6.bias"])[0].numpy()

        acts = []
        p = 0
        for n in (2, 3, 2, 2):
            sub = logits[p:p + n]
            if self.greedy:
                acts.append(int(np.argmax(sub)))
            else:
                e = np.exp(sub - np.max(sub))
                probs = e / np.sum(e)
                acts.append(int(rng.choice(n, p=probs)))
            p += n
        return acts

    def reset_state(self):
        pass


class OnnxPolicy:
    """Runs an exported ONNX SpaceWar! policy (supports both MultiDiscrete-9 and Joint-24)."""
    def __init__(self, onnx_path: str, greedy: bool = False):
        import onnxruntime as ort
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = 1
        sess_opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(onnx_path, sess_opts, providers=["CPUExecutionProvider"])
        self.greedy = greedy
        self.input_names = [i.name for i in self.sess.get_inputs()]
        self.has_carry = "carry" in self.input_names
        if self.has_carry:
            c_shape = [i for i in self.sess.get_inputs() if i.name == "carry"][0].shape
            self.carry_dim = int(c_shape[-1])
        else:
            self.carry_dim = 0
        self.carry = None
        self.reset_state()

    def reset_state(self):
        if self.has_carry:
            self.carry = np.zeros((1, self.carry_dim), dtype=np.float32)

    def act(self, py_obs: dict, rng: np.random.Generator):
        mf_raw = np.asarray(py_obs["missiles_friendly"], dtype=np.float32)
        mh_raw = np.asarray(py_obs["missiles_hostile"], dtype=np.float32)
        # Defensively compact active missiles into 8 slots regardless of index placement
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

        feed = {
            "self_obs": np.asarray(py_obs["self"], dtype=np.float32)[None, :],
            "opp_obs": np.asarray(py_obs["opponent"], dtype=np.float32)[None, :],
            "mf_obs": mf_obs,
            "mf_mask": mf_mask,
            "mh_obs": mh_obs,
            "mh_mask": mh_mask,
        }
        if self.has_carry:
            feed["carry"] = self.carry
        outs = self.sess.run(None, feed)
        logits = outs[0][0]
        if self.has_carry:
            self.carry = outs[1]

        if logits.shape[0] == 24:
            if self.greedy:
                idx = int(np.argmax(logits))
            else:
                e = np.exp(logits - np.max(logits))
                idx = int(rng.choice(24, p=e / np.sum(e)))
            return [idx // 12, (idx // 4) % 3, (idx // 2) % 2, idx % 2]
        else:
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


def _load_policy(spec_str: str, greedy: bool = False):
    if spec_str.endswith(".onnx"):
        return OnnxPolicy(spec_str, greedy=greedy)
    return ReleaseTorchPolicy(spec_str, greedy=greedy)


def _worker_run(args_tuple):
    spec_a, spec_b, greedy_a, greedy_b, env_cfg, game_seeds, swap_sides = args_tuple
    torch.set_num_threads(1)
    _install_ray_stubs()
    sys.path.insert(0, "/content/rllib_sw")
    from environments.SW_1v1_env import SW_1v1_env

    env = SW_1v1_env(env_cfg)
    pol_a = _load_policy(spec_a, greedy=greedy_a)
    pol_b = _load_policy(spec_b, greedy=greedy_b)

    wins = draws = losses = 0
    lens = []
    for idx, seed in enumerate(game_seeds):
        a_is_p0 = (idx % 2 == 0) if swap_sides else True
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=int(seed))
        pol_a.reset_state()
        pol_b.reset_state()
        steps = 0
        while True:
            if a_is_p0:
                a0 = pol_a.act(obs[0], rng)
                a1 = pol_b.act(obs[1], rng)
            else:
                a0 = pol_b.act(obs[0], rng)
                a1 = pol_a.act(obs[1], rng)
            obs, rew, term, trunc, _ = env.step({0: a0, 1: a1})
            steps += 1
            if term["__all__"] or trunc["__all__"]:
                r_a = rew[0] if a_is_p0 else rew[1]
                if r_a > 0.5:
                    wins += 1
                elif r_a < -0.5:
                    losses += 1
                else:
                    draws += 1
                lens.append(steps)
                break
    return wins, draws, losses, lens


def wilson_ci(score: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    denom = 1.0 + z * z / n
    center = (score + z * z / (2 * n)) / denom
    half = z * math.sqrt((score * (1 - score) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def evaluate_in_python_env(
    spec_a: str,
    spec_b: str,
    n_games: int = 200,
    random_orbit_prob: float = 0.0,
    greedy_a: bool = False,
    greedy_b: bool = False,
    num_workers: int = 16,
    seed: int = 1000,
) -> Dict[str, Any]:
    env_cfg = {
        "speed": 5.0,
        "ep_length": 4096,
        "aug_obs": True,
        "stochastic_hspace": True,
        "random_orbit_prob": random_orbit_prob,
    }
    all_seeds = [seed + i for i in range(n_games)]
    chunks = [all_seeds[i::num_workers] for i in range(num_workers) if all_seeds[i::num_workers]]
    t0 = time.time()
    with mp.Pool(len(chunks)) as pool:
        outs = pool.map(
            _worker_run,
            [(spec_a, spec_b, greedy_a, greedy_b, env_cfg, ch, True) for ch in chunks],
        )
    wins = sum(o[0] for o in outs)
    draws = sum(o[1] for o in outs)
    losses = sum(o[2] for o in outs)
    lens = [l for o in outs for l in o[3]]
    total = wins + draws + losses
    score = (wins + 0.5 * draws) / total
    lo, hi = wilson_ci(score, total)
    return {
        "games": total,
        "wins": wins,
        "draws": draws,
        "losses": losses,
        "win_rate": round(wins / total, 4),
        "draw_rate": round(draws / total, 4),
        "loss_rate": round(losses / total, 4),
        "score": round(score, 4),
        "ci95": [round(lo, 4), round(hi, 4)],
        "mean_len": round(float(np.mean(lens)), 1),
        "elapsed_sec": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent-a", required=True)
    parser.add_argument("--agent-b", required=True)
    parser.add_argument("--games", type=int, default=200)
    parser.add_argument("--random-orbit-prob", type=float, default=0.0)
    parser.add_argument("--greedy-a", action="store_true")
    parser.add_argument("--greedy-b", action="store_true")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1000)
    args = parser.parse_args()
    res = evaluate_in_python_env(
        args.agent_a, args.agent_b,
        n_games=args.games,
        random_orbit_prob=args.random_orbit_prob,
        greedy_a=args.greedy_a,
        greedy_b=args.greedy_b,
        num_workers=args.workers,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
