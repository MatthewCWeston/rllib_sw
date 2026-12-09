#!/usr/bin/env python3
"""
100%-JAX-Free Official Verification on Unmodified Python `environments/SW_1v1_env.py`.
Evaluates any exported `carbon_sw` ONNX (or Nash mixture) against ALL prior held-out champions:
  - `master_pfsp`, `master_1111`, `master_1110` (`checkpoints_release/*`)
  - `claude_final` (`origin/claude_branch`)
  - `neon_apex0`, `neon_apex1` (`origin/neon_branch`)
  - `unified_main1`, `unified_boss` (`origin/unified_sw`)
"""
import argparse
import importlib.util
import json
import math
import multiprocessing as mp
import os
import pickle
import sys
import time
import types
from pathlib import Path
from typing import Any, Dict, List, Tuple

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import numpy as np
import torch
import torch.nn.functional as F

from ci_tpu import HELDOUT_DIR, REPO_ROOT
from ci_tpu.export_onnx import CarbonNashOnnxPlayer, CarbonOnnxPlayer

if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

HELDOUT_SCRATCH_DIR = HELDOUT_DIR


def _install_ray_stubs():
    if "ray" in sys.modules:
        return
    ray_mod = types.ModuleType("ray")
    rllib_mod = types.ModuleType("ray.rllib")
    env_mod = types.ModuleType("ray.rllib.env")
    ma_mod = types.ModuleType("ray.rllib.env.multi_agent_env")

    class MultiAgentEnv:
        def __init__(self, *args, **kwargs):
            self.metadata = {"render_modes": []}

    ma_mod.MultiAgentEnv = MultiAgentEnv
    env_mod.multi_agent_env = ma_mod
    utils_mod = types.ModuleType("ray.rllib.utils")
    ann_mod = types.ModuleType("ray.rllib.utils.annotations")
    ann_mod.PublicAPI = lambda obj=None, *a, **k: (obj if obj is not None else (lambda x: x))
    ann_mod.override = lambda cls: (lambda fn: fn)
    utils_mod.annotations = ann_mod
    rllib_mod.env = env_mod
    rllib_mod.utils = utils_mod
    ray_mod.rllib = rllib_mod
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
    spec = importlib.util.spec_from_file_location("classes.repeated_space", str(REPO_ROOT / "classes" / "repeated_space.py"))
    rep_mod = importlib.util.module_from_spec(spec)
    sys.modules["classes.repeated_space"] = rep_mod
    spec.loader.exec_module(rep_mod)


class ExactRLlibCpuPlayer:
    def __init__(self, ckpt_dir: str, p_drop: float = 0.1, greedy: bool = False):
        with open(Path(ckpt_dir) / "module_state.pkl", "rb") as f:
            sd = pickle.load(f)
        t = lambda k: torch.as_tensor(np.asarray(sd[k], dtype=np.float32))
        self.norm = {
            k: (t(f"encoder.actor_encoder.obs_norm.{k}_mean"),
                torch.sqrt(t(f"encoder.actor_encoder.obs_norm.{k}_var") + 1e-8))
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        }
        self.embs = {
            k: (t(f"encoder.actor_encoder.embs.{k}.weight"), t(f"encoder.actor_encoder.embs.{k}.bias"))
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        }
        self.in_w = t("encoder.actor_encoder.mha.0.mha.in_proj_weight")
        self.in_b = t("encoder.actor_encoder.mha.0.mha.in_proj_bias")
        self.out_w = t("encoder.actor_encoder.mha.0.mha.out_proj.weight")
        self.out_b = t("encoder.actor_encoder.mha.0.mha.out_proj.bias")
        self.na_w = t("encoder.actor_encoder.mha.0.norm_attn.weight")
        self.na_b = t("encoder.actor_encoder.mha.0.norm_attn.bias")
        self.nf_w = t("encoder.actor_encoder.mha.0.norm_ff.weight")
        self.nf_b = t("encoder.actor_encoder.mha.0.norm_ff.bias")
        self.l1_w = t("encoder.actor_encoder.mha.0.l1.weight")
        self.l1_b = t("encoder.actor_encoder.mha.0.l1.bias")
        self.l2_w = t("encoder.actor_encoder.mha.0.l2.weight")
        self.l2_b = t("encoder.actor_encoder.mha.0.l2.bias")
        self.pi_w0 = t("pi.net.mlp.0.weight"); self.pi_b0 = t("pi.net.mlp.0.bias")
        self.pi_ln1_w = t("pi.net.mlp.1.weight"); self.pi_ln1_b = t("pi.net.mlp.1.bias")
        self.pi_w3 = t("pi.net.mlp.3.weight"); self.pi_b3 = t("pi.net.mlp.3.bias")
        self.pi_ln4_w = t("pi.net.mlp.4.weight"); self.pi_ln4_b = t("pi.net.mlp.4.bias")
        self.pi_w6 = t("pi.net.mlp.6.weight"); self.pi_b6 = t("pi.net.mlp.6.bias")
        self.p_drop = p_drop
        self.greedy = greedy

    def reset_state(self):
        pass

    def _drop(self, x: torch.Tensor, rng: np.random.Generator) -> torch.Tensor:
        if self.p_drop <= 0.0:
            return x
        keep = torch.from_numpy((rng.random(x.shape) >= self.p_drop).astype(np.float32))
        return x * keep * (1.0 / (1.0 - self.p_drop))

    @torch.no_grad()
    def act(self, py_obs: Dict[str, Any], rng: np.random.Generator) -> List[int]:
        def norm_emb(arr, key):
            m, s = self.norm[key]
            w, b = self.embs[key]
            z = torch.clamp((arr - m) / s, -10.0, 10.0)
            return F.linear(z, w, b)

        s_t = torch.from_numpy(np.asarray(py_obs["self"], dtype=np.float32)).view(1, 16)
        o_t = torch.from_numpy(np.asarray(py_obs["opponent"], dtype=np.float32)).view(1, 22)
        toks = [norm_emb(s_t, "self"), norm_emb(o_t, "opponent")]
        for raw_k, nk in (("missiles_friendly", "missiles_friendly"), ("missiles_hostile", "missiles_hostile")):
            mr = np.asarray(py_obs[raw_k], dtype=np.float32)
            idx = np.where(mr[:32] > 0.5)[0]
            if len(idx):
                mt = torch.from_numpy(mr[32:].reshape(32, 9)[idx])
                toks.append(norm_emb(mt, nk))
        x = torch.cat(toks, dim=0)
        L, D = x.shape
        H, hd = 4, D // 4
        qkv = F.linear(x, self.in_w, self.in_b).view(L, 3, H, hd).permute(1, 2, 0, 3)
        q, k, v = qkv[0], qkv[1], qkv[2]
        sc = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        attn = torch.softmax(sc, dim=-1)
        out = torch.matmul(attn, v).transpose(0, 1).reshape(L, D)
        out = F.linear(out, self.out_w, self.out_b)
        x = F.layer_norm(x + self._drop(out, rng), (D,), self.na_w, self.na_b, eps=1e-5)
        ff = F.linear(self._drop(F.gelu(F.linear(x, self.l1_w, self.l1_b)), rng), self.l2_w, self.l2_b)
        x = F.layer_norm(x + self._drop(ff, rng), (D,), self.nf_w, self.nf_b, eps=1e-5)
        pooled = x.mean(dim=0)
        h = F.leaky_relu(F.layer_norm(F.linear(pooled, self.pi_w0, self.pi_b0), (256,), self.pi_ln1_w, self.pi_ln1_b, eps=1e-3), 0.01)
        h = F.leaky_relu(F.layer_norm(F.linear(h, self.pi_w3, self.pi_b3), (256,), self.pi_ln4_w, self.pi_ln4_b, eps=1e-3), 0.01)
        logits = F.linear(h, self.pi_w6, self.pi_b6).numpy()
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


def _make_player(spec):
    kind = spec[0]
    if kind == "onnx":
        _, path, _, greedy = spec
        return CarbonOnnxPlayer(path, greedy=greedy, num_threads=1)
    elif kind == "nash_onnx":
        _, paths, weights, greedy = spec
        return CarbonNashOnnxPlayer(paths, weights, greedy=greedy, num_threads=1)
    _, path, p_drop, greedy = spec
    return ExactRLlibCpuPlayer(path, p_drop=p_drop, greedy=greedy)


def _worker(args):
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    spec_a, spec_b, ro, seeds = args
    torch.set_num_threads(1)
    _install_ray_stubs()
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from environments.SW_1v1_env import SW_1v1_env
    env = SW_1v1_env({"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True, "random_orbit_prob": ro})
    pa, pb = _make_player(spec_a), _make_player(spec_b)
    w = d = l = 0
    da = [0, 0, 0]
    db = [0, 0, 0]
    shots_a = shots_b = jumps_a = jumps_b = 0.0
    lens = []
    for idx, seed in enumerate(seeds):
        a0_side = (idx % 2 == 0)
        rng = np.random.default_rng(seed)
        obs, _ = env.reset(seed=int(seed))
        pa.reset_state(); pb.reset_state()
        init_m0, init_m1 = env.playerShips[0].stored_missiles, env.playerShips[1].stored_missiles
        init_h0, init_h1 = env.playerShips[0].h_charges, env.playerShips[1].h_charges
        steps = 0
        while True:
            if a0_side:
                act0, act1 = pa.act(obs[0], rng), pb.act(obs[1], rng)
            else:
                act0, act1 = pb.act(obs[0], rng), pa.act(obs[1], rng)
            obs, rew, term, trunc, _ = env.step({0: act0, 1: act1})
            steps += 1
            if term["__all__"] or trunc["__all__"]:
                ra = rew[0] if a0_side else rew[1]
                if ra > 0.5: w += 1
                elif ra < -0.5: l += 1
                else: d += 1
                lens.append(steps)
                ia, ib = (0, 1) if a0_side else (1, 0)
                shots_a += (init_m0 if a0_side else init_m1) - env.playerShips[ia].stored_missiles
                shots_b += (init_m1 if a0_side else init_m0) - env.playerShips[ib].stored_missiles
                jumps_a += (init_h0 if a0_side else init_h1) - env.playerShips[ia].h_charges
                jumps_b += (init_h1 if a0_side else init_h0) - env.playerShips[ib].h_charges
                if term["__all__"]:
                    for side_i, arr in ((ia, da), (ib, db)):
                        if (rew[side_i] < -0.5) or (rew[0] == 0):
                            pos = env.playerShips[side_i].pos
                            if pos[0] == 0.0 and pos[1] == 0.0:
                                arr[0] += 1
                            elif float(np.linalg.norm(pos)) < 0.02:
                                arr[1] += 1
                            else:
                                arr[2] += 1
                break
    return w, d, l, da, db, shots_a, shots_b, jumps_a, jumps_b, lens


def wilson_ci(score: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    denom = 1.0 + z * z / n
    center = (score + z * z / (2.0 * n)) / denom
    half = z * math.sqrt((score * (1.0 - score) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def run_matchup(label: str, spec_a, spec_b, ro: float, n_games: int = 1000, workers: int = 20, seed: int = 10000) -> Dict[str, Any]:
    seeds = [seed + i for i in range(n_games)]
    chunks = [seeds[i::workers] for i in range(workers)]
    t0 = time.time()
    with mp.Pool(workers) as pool:
        outs = pool.map(_worker, [(spec_a, spec_b, ro, ch) for ch in chunks])
    w = sum(o[0] for o in outs); d = sum(o[1] for o in outs); l = sum(o[2] for o in outs)
    da = [sum(o[3][k] for o in outs) for k in range(3)]
    db = [sum(o[4][k] for o in outs) for k in range(3)]
    sa = sum(o[5] for o in outs) / n_games; sb = sum(o[6] for o in outs) / n_games
    ja = sum(o[7] for o in outs) / n_games; jb = sum(o[8] for o in outs) / n_games
    ml = float(np.mean([x for o in outs for x in o[9]]))
    sc = (w + 0.5 * d) / (w + d + l)
    lo, hi = wilson_ci(sc, n_games)
    dt = time.time() - t0
    print(f"{label:48s} | {sc*100:5.2f}% [{lo*100:4.1f}%,{hi*100:4.1f}%] | W/D/L={w:3d}/{d:3d}/{l:3d} | "
          f"len={ml:5.1f} | A(hf/st/ms)={da} B={db} | sh={sa:.1f}/{sb:.1f} jp={ja:.2f}/{jb:.2f} | {dt:.1f}s", flush=True)
    return {
        "label": label, "random_orbit_prob": ro, "n_games": n_games,
        "score": round(sc, 4), "ci95": [round(lo, 4), round(hi, 4)],
        "wins": w, "draws": d, "losses": l, "mean_len": round(ml, 1),
        "a_deaths": da, "b_deaths": db, "a_shots": round(sa, 2), "b_shots": round(sb, 2),
        "a_jumps": round(ja, 3), "b_jumps": round(jb, 3), "elapsed_sec": round(dt, 1),
    }


def bench_onnx_latency(onnx_path: str, n_steps: int = 2000) -> float:
    _install_ray_stubs()
    from environments.SW_1v1_env import SW_1v1_env
    env = SW_1v1_env({"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": True, "random_orbit_prob": 0.0})
    obs, _ = env.reset(seed=0)
    player = CarbonOnnxPlayer(onnx_path, greedy=False, num_threads=1)
    rng = np.random.default_rng(0)
    for _ in range(50):
        player.act(obs[0], rng)
    t0 = time.time()
    for _ in range(n_steps):
        player.act(obs[0], rng)
    ms = (time.time() - t0) / n_steps * 1000.0
    print(f"[LATENCY] 1-thread CPU ONNX inference: {ms:.3f} ms/step ({1000.0/ms:,.0f} steps/sec)", flush=True)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--partner-onnx", default=None, help="Optional Nash partner ONNX for ensemble eval")
    ap.add_argument("--partner-weight", type=float, default=0.5)
    ap.add_argument("--greedy", action="store_true", default=False)
    ap.add_argument("--name", default="carbon_champ")
    ap.add_argument("--n-games", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=min(20, os.cpu_count() or 8))
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args()

    lat_ms = bench_onnx_latency(args.onnx)
    if args.partner_onnx:
        cand = ("nash_onnx", [args.onnx, args.partner_onnx], [1.0 - args.partner_weight, args.partner_weight], args.greedy)
    else:
        cand = ("onnx", args.onnx, 0.0, args.greedy)

    rel = REPO_ROOT / "checkpoints_release"
    opponents = [
        ("master_pfsp(d=0.1)", ("rllib", str(rel / "pfsp"), 0.1, False), [0.0, 1.0]),
        ("master_1111(d=0.1)", ("rllib", str(rel / "1111"), 0.1, False), [0.0, 1.0]),
        ("master_1110(d=0.1)", ("rllib", str(rel / "1110"), 0.1, False), [0.0]),
    ]
    cl_dir = HELDOUT_SCRATCH_DIR / "claude_final"
    if cl_dir.exists():
        opponents.append(("claude_final(d=0.1)", ("rllib", str(cl_dir), 0.1, False), [0.0, 1.0]))
    n0 = HELDOUT_SCRATCH_DIR / "neon_apex0" / "actor.onnx"
    if n0.exists():
        opponents.append(("neon_apex0(ONNX)", ("onnx", str(n0), 0.0, False), [0.0, 1.0]))
    n1 = HELDOUT_SCRATCH_DIR / "neon_apex1" / "actor.onnx"
    if n1.exists():
        opponents.append(("neon_apex1(ONNX)", ("onnx", str(n1), 0.0, False), [0.0, 1.0]))
    u_m1 = HELDOUT_SCRATCH_DIR / "unified_main1" / "actor.onnx"
    if u_m1.exists():
        opponents.append(("unified_main1(ONNX)", ("onnx", str(u_m1), 0.0, False), [0.0, 1.0]))
    u_bs = HELDOUT_SCRATCH_DIR / "unified_boss" / "actor.onnx"
    if u_bs.exists():
        opponents.append(("unified_boss(ONNX)", ("onnx", str(u_bs), 0.0, False), [0.0, 1.0]))
    for cname in ("carbon_final_agent", "carbon_final_agent_apex", "carbon_final_agent_partner"):
        cp = HELDOUT_SCRATCH_DIR / cname / "actor.onnx"
        if cp.exists():
            opponents.append((f"{cname}(ONNX)", ("onnx", str(cp), 0.0, False), [0.0, 1.0]))

    print(f"\n=== 100%-JAX-FREE UNMODIFIED PYTHON SW_1v1_env.py VERIFICATION ({args.n_games} games/matchup) ===", flush=True)
    results = []
    seed_base = 30000
    for oname, ospec, ros in opponents:
        for ro in ros:
            mode = "Classic" if ro == 0.0 else "Random"
            res = run_matchup(f"{args.name} vs {oname} [{mode}]", cand, ospec, ro, n_games=args.n_games, workers=args.workers, seed=seed_base)
            results.append(res)
            seed_base += args.n_games + 100

    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps({"name": args.name, "onnx": args.onnx, "latency_ms": round(lat_ms, 4), "matchups": results}, indent=2))
        print(f"Saved official Python eval JSON to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
