#!/usr/bin/env python3
"""
Fast TPU-vectorized Round-Robin Tournament, Bradley-Terry, Elo, & Nash Evaluator for SpaceWar!.
Caches compiled XLA executables by (arch_key_a, arch_key_b, n_games) so evaluating 20+ agents
compiles ONCE and runs 500+ games/sec!
"""
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List

import jax
import jax.numpy as jnp
import numpy as np
from tabulate import tabulate

sys.path.insert(0, "/content/sw_workspace")
from env.spacewar_jax import (
    EnvObs,
    get_both_obs,
    reset_1v1,
    scripted_random_bot,
    scripted_rusher_bot,
    scripted_sniper_bot,
    step_1v1,
)
from models.original_arch_jax import (
    load_release_actor_params,
    original_actor_logits,
    sample_multidiscrete,
)


class PolicyAgent:
    """Wrapper holding a JAX policy_fn(params, obs_batch, rng) -> action_batch (B, 4)."""
    def __init__(
        self,
        name: str,
        arch_key: str,
        act_fn: Callable,
        params: Any = None,
        stateful: bool = False,
        init_carry_fn: Callable = None,
    ):
        self.name = name
        self.arch_key = arch_key
        self.act_fn = act_fn
        self.params = params
        self.stateful = stateful
        self.init_carry_fn = init_carry_fn


def make_release_agent(name: str, ckpt_dir: str, greedy: bool = False) -> PolicyAgent:
    params = load_release_actor_params(ckpt_dir)
    key = "orig_release_greedy" if greedy else "orig_release_stoch"

    def act_fn(p, obs: EnvObs, rng: jnp.ndarray):
        logits = original_actor_logits(p, obs)
        return sample_multidiscrete(logits, rng, greedy=greedy)

    return PolicyAgent(name=name, arch_key=key, act_fn=act_fn, params=params)


def make_scripted_agent(name: str, bot_fn: Callable) -> PolicyAgent:
    def act_fn(p, obs: EnvObs, rng: jnp.ndarray):
        return bot_fn(obs, rng)

    return PolicyAgent(name=name, arch_key=f"scripted_{name}", act_fn=act_fn, params=jnp.zeros((1,), dtype=jnp.float32))


_COMPILED_CACHE: Dict[tuple, Callable] = {}


def _get_compiled_side(agent_p0: PolicyAgent, agent_p1: PolicyAgent, half: int, max_steps: int):
    cache_key = (agent_p0.arch_key, agent_p1.arch_key, half, max_steps)
    if cache_key in _COMPILED_CACHE:
        return _COMPILED_CACHE[cache_key]

    f0, f1 = agent_p0.act_fn, agent_p1.act_fn
    s0, s1 = agent_p0.stateful, agent_p1.stateful
    ic0, ic1 = agent_p0.init_carry_fn, agent_p1.init_carry_fn

    @jax.jit
    def run_side(p0, p1, rng_key, ro_prob):
        k_reset, k_loop = jax.random.split(rng_key)
        r_keys = jax.random.split(k_reset, half)
        init_states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=ro_prob))(r_keys)

        c0 = ic0(half) if s0 else jnp.zeros((half, 1), dtype=jnp.float32)
        c1 = ic1(half) if s1 else jnp.zeros((half, 1), dtype=jnp.float32)

        def step_fn(carry, _):
            states, hc0, hc1, active, final_r0, ep_steps, key = carry
            k0, k1, ks, key = jax.random.split(key, 4)
            obs0, obs1 = jax.vmap(get_both_obs)(states)

            if s0:
                a0, hc0 = f0(p0, obs0, hc0, k0)
            else:
                a0 = f0(p0, obs0, k0)
            if s1:
                a1, hc1 = f1(p1, obs1, hc1, k1)
            else:
                a1 = f1(p1, obs1, k1)

            acts = jnp.stack([a0, a1], axis=1)
            s_keys = jax.random.split(ks, half)
            next_states, rews, terms, truncs = jax.vmap(
                lambda s, a, k: step_1v1(s, a, k, repeats=5, stochastic_hspace=True, allow_early_ammo_trunc=False)
            )(states, acts, s_keys)

            done = terms | truncs
            just_done = active & done
            final_r0 = jnp.where(just_done, rews[:, 0], final_r0)
            ep_steps = ep_steps + active.astype(jnp.int32)
            active = active & (~done)
            return (next_states, hc0, hc1, active, final_r0, ep_steps, key), None

        init_carry = (
            init_states, c0, c1,
            jnp.ones((half,), dtype=jnp.bool_),
            jnp.zeros((half,), dtype=jnp.float32),
            jnp.zeros((half,), dtype=jnp.int32),
            k_loop,
        )
        (final_states, _, _, _, final_r0, ep_steps, _), _ = jax.lax.scan(step_fn, init_carry, None, length=max_steps)
        p0_star_death = (final_r0 < -0.5) & (jnp.linalg.norm(final_states.pos[:, 0], axis=-1) < 0.025)
        p1_star_death = (final_r0 > 0.5) & (jnp.linalg.norm(final_states.pos[:, 1], axis=-1) < 0.025)
        p0_ammo_used = 32.0 - final_states.stored_missiles[:, 0]
        p1_ammo_used = 32.0 - final_states.stored_missiles[:, 1]
        p0_hspace_used = 8.0 - final_states.h_charges[:, 0]
        p1_hspace_used = 8.0 - final_states.h_charges[:, 1]
        return final_r0, ep_steps, final_states.truncated, p0_star_death, p1_star_death, p0_ammo_used, p1_ammo_used, p0_hspace_used, p1_hspace_used

    _COMPILED_CACHE[cache_key] = run_side
    return run_side


def eval_head_to_head(
    agent_a: PolicyAgent,
    agent_b: PolicyAgent,
    n_games: int = 512,
    random_orbit_prob: float = 0.0,
    seed: int = 0,
    max_steps: int = 825,
) -> Dict[str, float]:
    half = n_games // 2
    assert half * 2 == n_games and half > 0
    fn_ab = _get_compiled_side(agent_a, agent_b, half, max_steps)
    fn_ba = _get_compiled_side(agent_b, agent_a, half, max_steps)
    ka, kb = jax.random.split(jax.random.PRNGKey(seed))
    ro = jnp.asarray(random_orbit_prob, dtype=jnp.float32)

    r1, l1, t1, sd0_1, _, am0_1, _, hs0_1, _ = fn_ab(agent_a.params, agent_b.params, ka, ro)
    r2, l2, t2, _, sd1_2, _, am1_2, _, hs1_2 = fn_ba(agent_b.params, agent_a.params, kb, ro)

    all_r = np.concatenate([np.asarray(r1), -np.asarray(r2)])
    all_l = np.concatenate([np.asarray(l1), np.asarray(l2)])
    all_t = np.concatenate([np.asarray(t1), np.asarray(t2)])
    all_sd = np.concatenate([np.asarray(sd0_1), np.asarray(sd1_2)])
    all_am = np.concatenate([np.asarray(am0_1), np.asarray(am1_2)])
    all_hs = np.concatenate([np.asarray(hs0_1), np.asarray(hs1_2)])

    wins = float(np.sum(all_r > 0.5))
    losses = float(np.sum(all_r < -0.5))
    draws = float(len(all_r) - wins - losses)
    n = float(len(all_r))
    return {
        "games": int(n),
        "wins": int(wins),
        "draws": int(draws),
        "losses": int(losses),
        "win_rate": wins / n,
        "draw_rate": draws / n,
        "loss_rate": losses / n,
        "score": (wins + 0.5 * draws) / n,
        "decisive_wr": wins / max(wins + losses, 1.0),
        "mean_len": float(np.mean(all_l)),
        "timeout_rate": float(np.mean(all_t)),
        "a_star_death_rate": float(np.mean(all_sd)),
        "a_ammo_used": float(np.mean(all_am)),
        "a_hspace_used": float(np.mean(all_hs)),
    }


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
                n_ij = w[i, j] + w[j, i]
                num += w[i, j]
                den += n_ij / (skill[i] + skill[j])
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


def run_tournament(
    agents: List[PolicyAgent],
    n_games: int = 512,
    random_orbit_prob: float = 0.0,
    seed: int = 0,
    title: str = "Tournament",
) -> Dict[str, Any]:
    n = len(agents)
    names = [a.name for a in agents]
    score_wins = np.zeros((n, n), dtype=np.float64)
    payoff = np.zeros((n, n), dtype=np.float64)
    details = {}

    t0 = time.time()
    for i in range(n):
        for j in range(i + 1, n):
            res = eval_head_to_head(
                agents[i], agents[j],
                n_games=n_games,
                random_orbit_prob=random_orbit_prob,
                seed=seed + i * 997 + j * 31,
            )
            details[f"{names[i]}_vs_{names[j]}"] = res
            score_wins[i, j] = res["wins"] + 0.5 * res["draws"]
            score_wins[j, i] = res["losses"] + 0.5 * res["draws"]
            payoff[i, j] = res["win_rate"] - res["loss_rate"]
            payoff[j, i] = -payoff[i, j]

    bt = compute_bradley_terry(names, score_wins)
    nash = compute_nash_meta(payoff)
    elos = {k: 1200.0 + 400.0 * math.log10(max(v, 1e-6)) for k, v in bt.items()}

    print(f"\n=== {title} (random_orbit_prob={random_orbit_prob}, {n_games} games/pair, {time.time()-t0:.1f}s) ===", flush=True)
    rows = []
    for i, name in enumerate(names):
        avg_score = np.sum(score_wins[i]) / max((n - 1) * n_games, 1)
        rows.append([name, f"{elos[name]:.0f}", f"{bt[name]:.3f}", f"{avg_score*100:.1f}%", f"{nash[i]*100:.1f}%"])
    rows.sort(key=lambda r: float(r[1]), reverse=True)
    print(tabulate(rows, headers=["Agent", "Elo", "BT Skill", "Avg Score", "Nash Wt"], tablefmt="rounded_outline"), flush=True)

    mat_rows = []
    for i, ni in enumerate(names):
        row = [ni]
        for j, nj in enumerate(names):
            row.append("-" if i == j else f"{score_wins[i, j] / n_games * 100:.1f}%")
        mat_rows.append(row)
    print(tabulate(mat_rows, headers=[""] + names, tablefmt="simple"), flush=True)

    return {
        "title": title,
        "random_orbit_prob": random_orbit_prob,
        "n_games": n_games,
        "names": names,
        "elo": elos,
        "bt": bt,
        "nash": {k: float(v) for k, v in zip(names, nash)},
        "score_matrix": (score_wins / n_games).tolist(),
        "details": details,
    }


if __name__ == "__main__":
    release = Path("/content/rllib_sw/checkpoints_release")
    agents = [
        make_release_agent("pfsp", str(release / "pfsp")),
        make_release_agent("pfsp_greedy", str(release / "pfsp"), greedy=True),
        make_release_agent("1111", str(release / "1111")),
        make_release_agent("1110", str(release / "1110")),
        make_scripted_agent("bot_sniper", scripted_sniper_bot),
        make_scripted_agent("bot_rusher", scripted_rusher_bot),
        make_scripted_agent("bot_random", scripted_random_bot),
    ]
    res_classic = run_tournament(agents, n_games=512, random_orbit_prob=0.0, seed=100, title="Baseline Classic Start")
    res_random = run_tournament(agents, n_games=512, random_orbit_prob=1.0, seed=200, title="Baseline Random Orbits")
    out_path = Path("/content/sw_workspace/eval/baseline_tournament.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"classic": res_classic, "random_orbit": res_random}, indent=2))
    print(f"\nSaved baseline tournament to {out_path}")
