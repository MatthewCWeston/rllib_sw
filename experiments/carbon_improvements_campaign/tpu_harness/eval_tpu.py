"""
Fast TPU-Vectorized Cross-Branch Evaluator, Death-Cause Analyzer, Bradley-Terry & Dual-Mode Nash Solver.
Supports:
  - `carbon_sw` agents (any ArchConfig: L=14/L=8, 2L/3L, gelu/swiglu, cross_readout, hs_reentry_fix)
  - `unified_sw` held-out champions (`unified_main1`, `unified_main0`, `unified_boss`)
  - `neon_branch` held-out champions (`neon_apex0`, `neon_apex1`)
  - `claude_branch` held-out champion (`claude_final`)
  - `master` held-out release checkpoints (`pfsp`, `1111`, `1110`)
  - Scripted bots (`bot_sniper`, `bot_rusher`, `bot_dodger`)
"""
import math
import pickle
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from tabulate import tabulate

from ci_tpu import HELDOUT_DIR, REPO_ROOT
from ci_tpu.env import (
    EnvObs,
    PLAYER_SIZE,
    get_both_obs,
    reset_1v1,
    scripted_dodger_bot,
    scripted_rusher_bot,
    scripted_sniper_bot,
    step_1v1,
)
from ci_tpu.model import (
    ArchConfig,
    SpaceWarActor,
    sample_action_and_logp,
)

HELDOUT_SCRATCH_DIR = HELDOUT_DIR


def load_rllib_actor_params(ckpt_dir: str) -> Dict[str, Any]:
    with open(f"{ckpt_dir}/module_state.pkl", "rb") as f:
        sd = pickle.load(f)
    arr = lambda k: jnp.asarray(np.asarray(sd[k], dtype=np.float32))
    return {
        "obs_norm": {
            k: {"mean": arr(f"encoder.actor_encoder.obs_norm.{k}_mean"),
                "var": arr(f"encoder.actor_encoder.obs_norm.{k}_var")}
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        },
        "embs": {
            k: {"w": arr(f"encoder.actor_encoder.embs.{k}.weight"),
                "b": arr(f"encoder.actor_encoder.embs.{k}.bias")}
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        },
        "mha": {
            "in_proj_w": arr("encoder.actor_encoder.mha.0.mha.in_proj_weight"),
            "in_proj_b": arr("encoder.actor_encoder.mha.0.mha.in_proj_bias"),
            "out_proj_w": arr("encoder.actor_encoder.mha.0.mha.out_proj.weight"),
            "out_proj_b": arr("encoder.actor_encoder.mha.0.mha.out_proj.bias"),
            "norm_attn_w": arr("encoder.actor_encoder.mha.0.norm_attn.weight"),
            "norm_attn_b": arr("encoder.actor_encoder.mha.0.norm_attn.bias"),
            "norm_ff_w": arr("encoder.actor_encoder.mha.0.norm_ff.weight"),
            "norm_ff_b": arr("encoder.actor_encoder.mha.0.norm_ff.bias"),
            "l1_w": arr("encoder.actor_encoder.mha.0.l1.weight"),
            "l1_b": arr("encoder.actor_encoder.mha.0.l1.bias"),
            "l2_w": arr("encoder.actor_encoder.mha.0.l2.weight"),
            "l2_b": arr("encoder.actor_encoder.mha.0.l2.bias"),
        },
        "pi": {
            "w0": arr("pi.net.mlp.0.weight"), "b0": arr("pi.net.mlp.0.bias"),
            "ln1_w": arr("pi.net.mlp.1.weight"), "ln1_b": arr("pi.net.mlp.1.bias"),
            "w3": arr("pi.net.mlp.3.weight"), "b3": arr("pi.net.mlp.3.bias"),
            "ln4_w": arr("pi.net.mlp.4.weight"), "ln4_b": arr("pi.net.mlp.4.bias"),
            "w6": arr("pi.net.mlp.6.weight"), "b6": arr("pi.net.mlp.6.bias"),
        },
    }


def _ln(x, w, b, eps=1e-5):
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * w + b


def _mm(a, b):
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def rllib_actor_logits(p: Dict[str, Any], obs: EnvObs, mlp_ln_eps: float = 1e-3) -> jnp.ndarray:
    B = obs.self_obs.shape[0]
    on, embs = p["obs_norm"], p["embs"]
    norm = lambda v, k: jnp.clip((v - on[k]["mean"]) / jnp.sqrt(on[k]["var"] + 1e-8), -10.0, 10.0)
    e_s = _mm(norm(obs.self_obs[:, None, :], "self"), embs["self"]["w"].T) + embs["self"]["b"]
    e_o = _mm(norm(obs.opp_obs[:, None, :], "opponent"), embs["opponent"]["w"].T) + embs["opponent"]["b"]
    e_mf = _mm(norm(obs.mf_obs, "missiles_friendly"), embs["missiles_friendly"]["w"].T) + embs["missiles_friendly"]["b"]
    e_mh = _mm(norm(obs.mh_obs, "missiles_hostile"), embs["missiles_hostile"]["w"].T) + embs["missiles_hostile"]["b"]
    x = jnp.concatenate([e_s, e_o, e_mf, e_mh], axis=1)
    mask = jnp.concatenate([jnp.ones((B, 2), dtype=jnp.float32), obs.mf_mask, obs.mh_mask], axis=1)
    m = p["mha"]
    L, D = x.shape[1], x.shape[2]
    H, hd = 4, D // 4
    qkv = (_mm(x, m["in_proj_w"].T) + m["in_proj_b"]).reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]
    scores = jnp.sum(q[:, :, :, None, :] * k[:, :, None, :, :], axis=-1) / math.sqrt(hd)
    scores = jnp.where((mask < 0.5)[:, None, None, :], -1e30, scores)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.sum(attn[:, :, :, :, None] * v[:, :, None, :, :], axis=3).transpose(0, 2, 1, 3).reshape(B, L, D)
    out = _mm(out, m["out_proj_w"].T) + m["out_proj_b"]
    x = _ln(out + x, m["norm_attn_w"], m["norm_attn_b"], eps=1e-5)
    xff = jax.nn.gelu(_mm(x, m["l1_w"].T) + m["l1_b"], approximate=False)
    xff = _mm(xff, m["l2_w"].T) + m["l2_b"]
    x = _ln(xff + x, m["norm_ff_w"], m["norm_ff_b"], eps=1e-5)
    m3 = mask[:, :, None]
    pooled = jnp.sum(x * m3, axis=1) / jnp.maximum(jnp.sum(m3, axis=1), 1.0)
    pi = p["pi"]
    h = jax.nn.leaky_relu(_ln(_mm(pooled, pi["w0"].T) + pi["b0"], pi["ln1_w"], pi["ln1_b"], eps=mlp_ln_eps), 0.01)
    h = jax.nn.leaky_relu(_ln(_mm(h, pi["w3"].T) + pi["b3"], pi["ln4_w"], pi["ln4_b"], eps=mlp_ln_eps), 0.01)
    return _mm(h, pi["w6"].T) + pi["b6"]


class PolicyAgent:
    def __init__(self, name: str, arch_key: str, act_fn: Callable, params: Any = None):
        self.name = name
        self.arch_key = arch_key
        self.act_fn = act_fn
        self.params = params


def make_rllib_agent(name: str, ckpt_dir: str, greedy: bool = False) -> PolicyAgent:
    params = load_rllib_actor_params(ckpt_dir)
    key = f"rllib_gr{int(greedy)}"
    def act_fn(p, obs: EnvObs, rng: jnp.ndarray):
        logits = rllib_actor_logits(p, obs, mlp_ln_eps=1e-3)
        return sample_action_and_logp(logits, rng, action_mode="multidiscrete", greedy=greedy)[0]
    return PolicyAgent(name=name, arch_key=key, act_fn=act_fn, params=params)


def make_carbon_agent(name: str, actor_params: Any, cfg: ArchConfig, greedy: bool = False) -> PolicyAgent:
    actor = SpaceWarActor(cfg)
    key = (
        f"cb_{cfg.arch_variant}_{cfg.action_mode}_p{int(cfg.use_physics_features)}_hs{int(cfg.hs_reentry_fix)}"
        f"_cm{cfg.compact_missiles}_d{cfg.d_model}_l{cfg.num_layers}_h{cfg.num_heads}"
        f"_ff{cfg.ff_dim}_{cfg.ff_type}_cr{int(cfg.cross_readout)}_hh{cfg.head_hidden}_gr{int(greedy)}"
    )
    def act_fn(p, obs: EnvObs, rng: jnp.ndarray):
        logits = actor.apply(p, obs)
        return sample_action_and_logp(logits, rng, action_mode=cfg.action_mode, greedy=greedy)[0]
    return PolicyAgent(name=name, arch_key=key, act_fn=act_fn, params=jax.tree.map(jnp.asarray, actor_params))


def make_pkl_agent(name: str, pkl_path: str, greedy: bool = False) -> PolicyAgent:
    """Loads any `carbon_sw`, `unified_sw`, or `neon_branch` .pkl checkpoint cleanly."""
    with open(pkl_path, "rb") as f:
        ck = pickle.load(f)
    ac = ck["arch_cfg"]
    cfg = ArchConfig(
        action_mode=ac.get("action_mode", "joint24"),
        use_physics_features=ac.get("use_physics_features", True),
        hs_reentry_fix=ac.get("hs_reentry_fix", False),
        compact_missiles=int(ac.get("compact_missiles", 0)),
        d_model=int(ac.get("d_model", 128)),
        num_layers=int(ac.get("num_layers", 2)),
        num_heads=int(ac.get("num_heads", 4)),
        ff_dim=int(ac.get("ff_dim", 512)),
        ff_type=ac.get("ff_type", "gelu"),
        cross_readout=bool(ac.get("cross_readout", False)),
        head_hidden=int(ac.get("head_hidden", 256)),
        arch_variant=ac.get("arch_variant", "carbon"),
        dropout_rate=0.0,
        compute_bf16=bool(ac.get("compute_bf16", True)),
        attn_impl="auto",
    )
    return make_carbon_agent(name, ck["actor_params"], cfg, greedy=greedy)


def make_scripted_agent(name: str, bot_fn: Callable) -> PolicyAgent:
    return PolicyAgent(name=name, arch_key=f"bot_{name}", act_fn=lambda p, o, r: bot_fn(o, r), params=jnp.zeros((1,)))


def load_all_heldout_benchmarks() -> Dict[str, PolicyAgent]:
    """Strictly held-out benchmarks spanning master, claude_branch, neon_branch, and unified_sw."""
    rel = REPO_ROOT / "checkpoints_release"
    b: Dict[str, PolicyAgent] = {
        "pfsp": make_rllib_agent("pfsp", str(rel / "pfsp")),
        "1111": make_rllib_agent("1111", str(rel / "1111")),
        "bot_sniper": make_scripted_agent("bot_sniper", scripted_sniper_bot),
    }
    cl_dir = HELDOUT_SCRATCH_DIR / "claude_final"
    if cl_dir.exists():
        b["claude_final"] = make_rllib_agent("claude_final", str(cl_dir))
    n0 = HELDOUT_SCRATCH_DIR / "neon_apex0" / "champion.pkl"
    if n0.exists():
        b["neon_apex0"] = make_pkl_agent("neon_apex0", str(n0))
    n1 = HELDOUT_SCRATCH_DIR / "neon_apex1" / "champion.pkl"
    if n1.exists():
        b["neon_apex1"] = make_pkl_agent("neon_apex1", str(n1))
    u_m1 = HELDOUT_SCRATCH_DIR / "unified_main1" / "champion.pkl"
    if u_m1.exists():
        b["unified_main1"] = make_pkl_agent("unified_main1", str(u_m1))
    u_bs = HELDOUT_SCRATCH_DIR / "unified_boss" / "champion.pkl"
    if u_bs.exists():
        b["unified_boss"] = make_pkl_agent("unified_boss", str(u_bs))
    for cname in ("carbon_final_agent", "carbon_final_agent_apex", "carbon_final_agent_partner"):
        cp = HELDOUT_SCRATCH_DIR / cname / "champion.pkl"
        if cp.exists():
            b[cname] = make_pkl_agent(cname, str(cp))
    return b


_PAIR_CACHE: Dict[tuple, Callable] = {}
_BATCH_PAIR_CACHE: Dict[tuple, Callable] = {}


def _get_compiled_side(agent_p0: PolicyAgent, agent_p1: PolicyAgent, half: int, max_steps: int):
    ckey = (agent_p0.arch_key, agent_p1.arch_key, half, max_steps)
    if ckey in _PAIR_CACHE:
        return _PAIR_CACHE[ckey]
    f0, f1 = agent_p0.act_fn, agent_p1.act_fn

    @jax.jit
    def run_side(p0, p1, rng_key, ro_prob):
        k_reset, k_loop = jax.random.split(rng_key)
        init_states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=ro_prob))(jax.random.split(k_reset, half))
        init_m0 = init_states.stored_missiles[:, 0]
        init_m1 = init_states.stored_missiles[:, 1]
        init_h0 = init_states.h_charges[:, 0]
        init_h1 = init_states.h_charges[:, 1]

        def cond_fn(carry):
            _, active, _, _, step_i, _ = carry
            return (step_i < max_steps) & jnp.any(active)

        def body_fn(carry):
            states, active, final_r0, ep_steps, step_i, key = carry
            k0, k1, ks, key = jax.random.split(key, 4)
            obs0, obs1 = jax.vmap(get_both_obs)(states)
            a0 = f0(p0, obs0, k0)
            a1 = f1(p1, obs1, k1)
            acts = jnp.stack([a0, a1], axis=1)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: step_1v1(s, a, k, repeats=5, stochastic_hspace=True, allow_early_ammo_trunc="random_orbit_only")
            )(states, acts, jax.random.split(ks, half))
            done = terms | truncs
            just_done = active & done
            final_r0 = jnp.where(just_done, rews[:, 0], final_r0)
            ep_steps = ep_steps + active.astype(jnp.int32)
            active = active & (~done)
            return (next_st, active, final_r0, ep_steps, step_i + 1, key)

        init_carry = (init_states, jnp.ones((half,), jnp.bool_), jnp.zeros((half,), jnp.float32), jnp.zeros((half,), jnp.int32), jnp.int32(0), k_loop)
        fs, _, final_r0, ep_steps, _, _ = jax.lax.while_loop(cond_fn, body_fn, init_carry)

        def death_causes(side_i, lost_or_both):
            pos_i = fs.pos[:, side_i]
            exact0 = (pos_i[:, 0] == 0.0) & (pos_i[:, 1] == 0.0)
            dist = jnp.linalg.norm(pos_i, axis=-1)
            dead = fs.terminated & lost_or_both
            hf = dead & exact0
            st = dead & (~exact0) & (dist < PLAYER_SIZE)
            ms = dead & (~exact0) & (dist >= PLAYER_SIZE)
            return hf, st, ms

        p0_hf, p0_st, p0_ms = death_causes(0, (final_r0 < -0.5) | (final_r0 == 0.0))
        p1_hf, p1_st, p1_ms = death_causes(1, (final_r0 > 0.5) | (final_r0 == 0.0))
        shots0 = init_m0 - fs.stored_missiles[:, 0]
        shots1 = init_m1 - fs.stored_missiles[:, 1]
        jumps0 = init_h0 - fs.h_charges[:, 0]
        jumps1 = init_h1 - fs.h_charges[:, 1]
        return final_r0, ep_steps, p0_hf, p0_st, p0_ms, p1_hf, p1_st, p1_ms, shots0, shots1, jumps0, jumps1

    _PAIR_CACHE[ckey] = run_side
    return run_side


def eval_head_to_head(
    agent_a: PolicyAgent,
    agent_b: PolicyAgent,
    n_games: int = 512,
    random_orbit_prob: float = 0.0,
    seed: int = 0,
    max_steps: int = 825,
) -> Dict[str, Any]:
    half = n_games // 2
    fn_ab = _get_compiled_side(agent_a, agent_b, half, max_steps)
    fn_ba = _get_compiled_side(agent_b, agent_a, half, max_steps)
    ka, kb = jax.random.split(jax.random.PRNGKey(seed))
    ro = jnp.asarray(random_orbit_prob, dtype=jnp.float32)

    o1 = fn_ab(agent_a.params, agent_b.params, ka, ro)
    o2 = fn_ba(agent_b.params, agent_a.params, kb, ro)

    all_r = np.concatenate([np.asarray(o1[0]), -np.asarray(o2[0])])
    all_l = np.concatenate([np.asarray(o1[1]), np.asarray(o2[1])])
    a_hf = int(np.sum(o1[2]) + np.sum(o2[5]))
    a_st = int(np.sum(o1[3]) + np.sum(o2[6]))
    a_ms = int(np.sum(o1[4]) + np.sum(o2[7]))
    b_hf = int(np.sum(o1[5]) + np.sum(o2[2]))
    b_st = int(np.sum(o1[6]) + np.sum(o2[3]))
    b_ms = int(np.sum(o1[7]) + np.sum(o2[4]))
    a_shots = float(np.mean(np.concatenate([np.asarray(o1[8]), np.asarray(o2[9])])))
    b_shots = float(np.mean(np.concatenate([np.asarray(o1[9]), np.asarray(o2[8])])))
    a_jumps = float(np.mean(np.concatenate([np.asarray(o1[10]), np.asarray(o2[11])])))
    b_jumps = float(np.mean(np.concatenate([np.asarray(o1[11]), np.asarray(o2[10])])))

    wins = int(np.sum(all_r > 0.5))
    losses = int(np.sum(all_r < -0.5))
    draws = len(all_r) - wins - losses
    n = float(len(all_r))
    return {
        "games": int(n), "wins": wins, "draws": draws, "losses": losses,
        "win_rate": wins / n, "draw_rate": draws / n, "loss_rate": losses / n,
        "score": (wins + 0.5 * draws) / n,
        "mean_len": float(np.mean(all_l)),
        "a_deaths": [a_hf, a_st, a_ms], "b_deaths": [b_hf, b_st, b_ms],
        "a_shots": round(a_shots, 2), "b_shots": round(b_shots, 2),
        "a_jumps": round(a_jumps, 3), "b_jumps": round(b_jumps, 3),
    }


def eval_round_robin_same_arch_fast(
    params_list: List[Any],
    cfg: ArchConfig,
    n_games: int = 128,
    random_orbit_prob: float = 0.0,
    seed: int = 0,
    max_steps: int = 825,
) -> Tuple[np.ndarray, np.ndarray]:
    """Batched ONE-COMPILE round-robin over K agents sharing `cfg`."""
    K = len(params_list)
    pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
    P = len(pairs)
    half = n_games // 2
    chunk = max(4, min(24, 6144 // max(half, 1)))
    ckey = (cfg, half, max_steps, chunk)

    if ckey not in _BATCH_PAIR_CACHE:
        actor = SpaceWarActor(cfg)

        def run_one_pair(p0, p1, rng_key, ro_prob):
            k_reset, k_loop = jax.random.split(rng_key)
            init_states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=ro_prob))(jax.random.split(k_reset, half))

            def step_fn(carry, _):
                states, active, final_r0, key = carry
                k0, k1, ks, key = jax.random.split(key, 4)
                obs0, obs1 = jax.vmap(get_both_obs)(states)
                a0, _, _ = sample_action_and_logp(actor.apply(p0, obs0), k0, cfg.action_mode)
                a1, _, _ = sample_action_and_logp(actor.apply(p1, obs1), k1, cfg.action_mode)
                acts = jnp.stack([a0, a1], axis=1)
                next_st, rews, terms, truncs = jax.vmap(
                    lambda s, a, k: step_1v1(s, a, k, repeats=5, stochastic_hspace=True, allow_early_ammo_trunc="random_orbit_only")
                )(states, acts, jax.random.split(ks, half))
                done = terms | truncs
                final_r0 = jnp.where(active & done, rews[:, 0], final_r0)
                return (next_st, active & (~done), final_r0, key), None

            (_, _, final_r0, _), _ = jax.lax.scan(
                step_fn, (init_states, jnp.ones((half,), jnp.bool_), jnp.zeros((half,), jnp.float32), k_loop),
                None, length=max_steps,
            )
            w = jnp.sum(final_r0 > 0.5)
            l = jnp.sum(final_r0 < -0.5)
            d = half - w - l
            return w, d, l

        @jax.jit
        def run_batch(p0_stack, p1_stack, keys, ro_prob):
            return jax.vmap(lambda a, b, k: run_one_pair(a, b, k, ro_prob))(p0_stack, p1_stack, keys)

        _BATCH_PAIR_CACHE[ckey] = run_batch

    run_batch = _BATCH_PAIR_CACHE[ckey]
    ro = jnp.asarray(random_orbit_prob, dtype=jnp.float32)
    score_wins = np.zeros((K, K), dtype=np.float64)
    payoff = np.zeros((K, K), dtype=np.float64)
    all_keys = jax.random.split(jax.random.PRNGKey(seed), 2 * P)

    dir_pairs = [(i, j) for i, j in pairs] + [(j, i) for i, j in pairs]
    ws_all, ds_all, ls_all = [], [], []
    for s in range(0, len(dir_pairs), chunk):
        sub = dir_pairs[s:s + chunk]
        valid = len(sub)
        if valid < chunk:
            sub = sub + [sub[-1]] * (chunk - valid)
            k_sub = jnp.concatenate([all_keys[s:s + valid], jnp.repeat(all_keys[s + valid - 1:s + valid], chunk - valid, axis=0)], axis=0)
        else:
            k_sub = all_keys[s:s + chunk]
        p0_s = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[params_list[i] for i, _ in sub])
        p1_s = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[params_list[j] for _, j in sub])
        w, d, l = run_batch(p0_s, p1_s, k_sub, ro)
        ws_all.append(np.asarray(w)[:valid]); ds_all.append(np.asarray(d)[:valid]); ls_all.append(np.asarray(l)[:valid])
    ws = np.concatenate(ws_all); ds = np.concatenate(ds_all); ls = np.concatenate(ls_all)

    for idx, (i, j) in enumerate(pairs):
        w = float(ws[idx] + ls[P + idx])
        l = float(ls[idx] + ws[P + idx])
        d = float(ds[idx] + ds[P + idx])
        score_wins[i, j] = w + 0.5 * d
        score_wins[j, i] = l + 0.5 * d
        payoff[i, j] = (w - l) / n_games
        payoff[j, i] = -payoff[i, j]
    return score_wins, payoff


def compute_bradley_terry(names: List[str], score_matrix: np.ndarray, max_iter: int = 2000, tol: float = 1e-10) -> Dict[str, float]:
    n = len(names)
    w = score_matrix.astype(np.float64) + 0.25 * (1.0 - np.eye(n))
    skill = np.ones(n, dtype=np.float64)
    for _ in range(max_iter):
        prev = skill.copy()
        for i in range(n):
            num = 0.0
            den = 1e-12
            for j in range(n):
                if i == j:
                    continue
                num += w[i, j]
                den += (w[i, j] + w[j, i]) / (skill[i] + skill[j])
            skill[i] = num / den
        skill /= np.exp(np.mean(np.log(np.maximum(skill, 1e-12))))
        if np.sum(np.abs(skill - prev)) < tol:
            break
    return {name: float(s) for name, s in zip(names, skill)}


def compute_nash_meta(payoff_matrix: np.ndarray, iters: int = 5000, lr: float = 0.05) -> np.ndarray:
    n = payoff_matrix.shape[0]
    p = np.ones(n, dtype=np.float64) / n
    p_avg = np.zeros(n, dtype=np.float64)
    for _ in range(iters):
        u = payoff_matrix @ p
        p = p * np.exp(lr * u)
        p /= np.sum(p)
        p_avg += p
    return p_avg / iters


def run_tournament(agents: List[PolicyAgent], n_games: int = 512, random_orbit_prob: float = 0.0, seed: int = 0, title: str = "Tournament"):
    n = len(agents)
    names = [a.name for a in agents]
    score_wins = np.zeros((n, n), dtype=np.float64)
    payoff = np.zeros((n, n), dtype=np.float64)
    details = {}
    t0 = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            r = eval_head_to_head(agents[i], agents[j], n_games=n_games, random_orbit_prob=random_orbit_prob, seed=seed + i * 997 + j * 31)
            details[f"{names[i]}_vs_{names[j]}"] = r
            score_wins[i, j] = r["wins"] + 0.5 * r["draws"]
            score_wins[j, i] = r["losses"] + 0.5 * r["draws"]
            payoff[i, j] = r["win_rate"] - r["loss_rate"]
            payoff[j, i] = -payoff[i, j]
    bt = compute_bradley_terry(names, score_wins)
    nash = compute_nash_meta(payoff)
    elos = {k: 1200.0 + 400.0 * math.log10(max(v, 1e-6)) for k, v in bt.items()}
    print(f"\n=== {title} (ro={random_orbit_prob}, {n_games} g/pair, {time.time()-t0:.1f}s) ===", flush=True)
    rows = []
    for i, nm in enumerate(names):
        avg_s = np.sum(score_wins[i]) / max((n - 1) * n_games, 1)
        worst = min(score_wins[i, j] / n_games for j in range(n) if j != i)
        rows.append([nm, f"{elos[nm]:.1f}", f"{bt[nm]:.3f}", f"{avg_s*100:.1f}%", f"{worst*100:.1f}%", f"{nash[i]*100:.1f}%"])
    rows.sort(key=lambda r: float(r[1]), reverse=True)
    print(tabulate(rows, headers=["Agent", "Elo", "BT", "Avg", "Worst", "Nash"], tablefmt="rounded_outline"), flush=True)
    return {
        "title": title, "random_orbit_prob": random_orbit_prob, "n_games": n_games,
        "names": names, "elo": elos, "bt": bt, "nash": {k: float(v) for k, v in zip(names, nash)},
        "score_matrix": (score_wins / n_games).tolist(), "details": details,
    }
