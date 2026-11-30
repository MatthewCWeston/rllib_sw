#!/usr/bin/env python3
"""
Ultra-fast TPU-jitted PPO Trainer for SpaceWar! (Singleplayer warmstart & 1v1 Self-Play / Draw-Aware PFSP).
Designed for rapid, clean controlled ablations and high-throughput training on TPU v5e-1.
"""
import argparse
import dataclasses
import json
import math
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, "/content/sw_workspace")
from env.spacewar_jax import (
    DEFAULT_MAX_TIME,
    EnvObs,
    EnvState,
    auto_reset_step_1v1,
    get_both_obs,
    get_obs_for_player,
    reset_1v1,
    reset_sp,
    scripted_rusher_bot,
    scripted_sniper_bot,
    step_sp,
)
from eval.tournament_jax import (
    PolicyAgent,
    eval_head_to_head,
    make_release_agent,
    make_scripted_agent,
)
from models.improved_arch_jax import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    hl_gauss_loss,
    hl_gauss_value,
    sample_action_and_logp,
)
from monitor.heartbeat_writer import RunTracker


def save_checkpoint(path: Path, actor_params, critic_params, arch_cfg: ArchConfig, meta: Dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "actor_params": jax.device_get(actor_params),
        "critic_params": jax.device_get(critic_params),
        "arch_cfg": dataclasses.asdict(arch_cfg),
        "meta": meta,
    }
    tmp = path.with_suffix(".pkl.tmp")
    with tmp.open("wb") as f:
        pickle.dump(payload, f)
    os.replace(tmp, path)


def load_checkpoint(path: Path) -> Dict[str, Any]:
    with Path(path).open("rb") as f:
        return pickle.load(f)


def make_policy_agent_from_params(name: str, actor_params, arch_cfg: ArchConfig, greedy: bool = False) -> PolicyAgent:
    actor = SpaceWarActor(arch_cfg)
    arch_key = f"{arch_cfg.arch_type}_{arch_cfg.action_mode}_p{int(arch_cfg.use_physics_features)}_d{arch_cfg.d_model}_l{arch_cfg.num_layers}_g{int(arch_cfg.use_gru)}_gr{int(greedy)}"

    if arch_cfg.use_gru:
        def init_carry_fn(batch_size: int):
            return jnp.zeros((batch_size, arch_cfg.head_hidden), dtype=jnp.float32)

        def act_fn(p, obs: EnvObs, carry: jnp.ndarray, rng: jnp.ndarray):
            logits, new_carry = actor.apply(p, obs, carry=carry)
            a_md, _, _ = sample_action_and_logp(logits, rng, arch_cfg.action_mode, greedy=greedy)
            return a_md, new_carry

        return PolicyAgent(name=name, arch_key=arch_key, act_fn=act_fn, params=actor_params, stateful=True, init_carry_fn=init_carry_fn)
    else:
        def act_fn(p, obs: EnvObs, rng: jnp.ndarray):
            logits, _ = actor.apply(p, obs)
            a_md, _, _ = sample_action_and_logp(logits, rng, arch_cfg.action_mode, greedy=greedy)
            return a_md

        return PolicyAgent(name=name, arch_key=arch_key, act_fn=act_fn, params=actor_params, stateful=False)


def compute_gae(rewards, values, dones, last_value, gamma: float, gae_lambda: float):
    """
    rewards, values, dones: (T, B) float32 (dones=1.0 on terminal/trunc step)
    last_value: (B,)
    Returns advantages (T, B), returns (T, B)
    """
    def scan_fn(carry, inp):
        gae, next_val = carry
        r, v, d = inp
        not_done = 1.0 - d
        delta = r + gamma * next_val * not_done - v
        gae = delta + gamma * gae_lambda * not_done * gae
        return (gae, v), gae

    init = (jnp.zeros_like(last_value), last_value)
    _, advs = jax.lax.scan(scan_fn, init, (rewards, values, dones), reverse=True)
    returns = advs + values
    return advs, returns


def evaluate_against_benchmarks(
    actor_params,
    arch_cfg: ArchConfig,
    benchmarks: Dict[str, PolicyAgent],
    n_games: int = 256,
    seed: int = 777,
) -> Dict[str, float]:
    """Strict held-out evaluation (benchmarks are NEVER in training pool)."""
    cand = make_policy_agent_from_params("cand", actor_params, arch_cfg, greedy=False)
    cand_g = make_policy_agent_from_params("cand_g", actor_params, arch_cfg, greedy=True)
    results = {}
    for bname, bagent in benchmarks.items():
        r_c = eval_head_to_head(cand, bagent, n_games=n_games, random_orbit_prob=0.0, seed=seed)
        results[f"score_{bname}_classic"] = round(r_c["score"], 4)
        results[f"wr_{bname}_classic"] = round(r_c["win_rate"], 4)
        results[f"dr_{bname}_classic"] = round(r_c["draw_rate"], 4)
        if bname == "pfsp":
            r_r = eval_head_to_head(cand, bagent, n_games=n_games, random_orbit_prob=1.0, seed=seed + 13)
            results["score_pfsp_rand"] = round(r_r["score"], 4)
            results["wr_pfsp_rand"] = round(r_r["win_rate"], 4)
            results["dr_pfsp_rand"] = round(r_r["draw_rate"], 4)
            r_cg = eval_head_to_head(cand_g, bagent, n_games=n_games, random_orbit_prob=0.0, seed=seed + 29)
            results["score_pfsp_classic_greedy"] = round(r_cg["score"], 4)
            results["mean_len_pfsp"] = round(r_c["mean_len"], 1)
            results["star_death_pfsp"] = round(r_c["a_star_death_rate"], 4)
    return results


def train_singleplayer(args, arch_cfg: ArchConfig, run_dir: Path, tracker: RunTracker, benchmarks: Dict[str, PolicyAgent]):
    """Fast Stage-1/Stage-2 singleplayer warmstart on TPU."""
    sp_cfg = dataclasses.replace(arch_cfg, critic_mode="scalar", antisymmetric_critic=False, use_opp_id=False)
    actor = SpaceWarActor(sp_cfg)
    critic = SpaceWarCritic(sp_cfg)

    rng = jax.random.PRNGKey(args.seed)
    k_init_a, k_init_c, k_env, rng = jax.random.split(rng, 4)

    dummy_st = reset_sp(k_env, target_speed=1.0, target_ammo=args.target_ammo)
    dummy_obs = jax.tree.map(lambda x: x[None, ...], get_obs_for_player(dummy_st, 0))
    dummy_carry = jnp.zeros((1, sp_cfg.head_hidden), dtype=jnp.float32) if sp_cfg.use_gru else None

    if args.init_ckpt:
        ckpt = load_checkpoint(Path(args.init_ckpt))
        actor_params = ckpt["actor_params"]
        critic_params = ckpt["critic_params"] if (not args.reset_critic) else critic.init(k_init_c, dummy_obs, time_frac=jnp.zeros((1,)))
        print(f"Loaded init checkpoint from {args.init_ckpt} (reset_critic={args.reset_critic})", flush=True)
    else:
        actor_params = actor.init(k_init_a, dummy_obs, carry=dummy_carry)
        critic_params = critic.init(k_init_c, dummy_obs, time_frac=jnp.zeros((1,)))

    N = args.num_envs
    T = args.rollout_steps
    batch_size = N * T
    num_updates = args.total_env_steps // batch_size
    mb_size = args.minibatch_size
    num_mbs = batch_size // mb_size
    total_grad_steps = num_updates * args.ppo_epochs * num_mbs

    lr_sched = optax.cosine_decay_schedule(args.lr, max(total_grad_steps, 1), alpha=0.1)
    tx_a = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(lr_sched, eps=1e-5, weight_decay=args.weight_decay))
    tx_c = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(lr_sched, eps=1e-5, weight_decay=args.weight_decay))
    opt_a = tx_a.init(actor_params)
    opt_c = tx_c.init(critic_params)

    env_keys = jax.random.split(k_env, N)
    states = jax.vmap(lambda k: reset_sp(k, target_speed=1.0, target_ammo=args.target_ammo, randomize_ammo=True))(env_keys)
    carries = jnp.zeros((N, sp_cfg.head_hidden), dtype=jnp.float32)

    @jax.jit
    def update_step(actor_params, critic_params, opt_a, opt_c, states, carries, rng):
        # 1. Rollout T steps across N envs
        def step_fn(carry, _):
            st, hc, key = carry
            ka, ks, kr, key = jax.random.split(key, 4)
            obs = jax.vmap(lambda s: get_obs_for_player(s, 0))(st)
            t_frac = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
            logits, next_hc = actor.apply(actor_params, obs, carry=hc if sp_cfg.use_gru else None)
            a_md, raw_a, logp = sample_action_and_logp(logits, ka, sp_cfg.action_mode)
            val = critic.apply(critic_params, obs, time_frac=t_frac).squeeze(-1)

            s_keys = jax.random.split(ks, N)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: step_sp(s, a, k, repeats=5, target_speed=1.0, target_ammo=args.target_ammo, stochastic_hspace=True, no_respawn=False)
            )(st, a_md, s_keys)
            dones = (terms | truncs).astype(jnp.float32)
            r_keys = jax.random.split(kr, N)
            reset_st = jax.vmap(lambda k: reset_sp(k, target_speed=1.0, target_ammo=args.target_ammo, randomize_ammo=True))(r_keys)
            out_st = jax.tree.map(lambda a, b: jnp.where(dones.reshape((N,) + (1,) * (a.ndim - 1)) > 0.5, a, b), reset_st, next_st)
            if sp_cfg.use_gru:
                next_hc = jnp.where(dones[:, None] > 0.5, jnp.zeros_like(next_hc), next_hc)
            else:
                next_hc = hc
            trans = (obs, t_frac, raw_a, logp, val, rews, dones, hc)
            return (out_st, next_hc, key), trans

        k_roll, k_ppo = jax.random.split(rng)
        (states, carries, _), traj = jax.lax.scan(step_fn, (states, carries, k_roll), None, length=T)
        obs_b, tf_b, act_b, logp_b, val_b, rew_b, done_b, hc_b = traj

        last_obs = jax.vmap(lambda s: get_obs_for_player(s, 0))(states)
        last_tf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        last_val = critic.apply(critic_params, last_obs, time_frac=last_tf).squeeze(-1)
        adv_b, ret_b = compute_gae(rew_b, val_b, done_b, last_val, args.gamma, args.gae_lambda)
        adv_norm = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        # Flatten (T, N, ...) -> (B, ...)
        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_obs = jax.tree.map(flat, obs_b)
        f_tf = flat(tf_b)
        f_act = flat(act_b)
        f_logp = flat(logp_b)
        f_adv = flat(adv_norm)
        f_ret = flat(ret_b)
        f_hc = flat(hc_b)

        def ppo_epoch(carry, key):
            ap, cp, oa, oc = carry
            perm = jax.random.permutation(key, batch_size)
            perm_mbs = perm.reshape((num_mbs, mb_size))

            def mb_step(c2, idx):
                ap2, cp2, oa2, oc2 = c2
                mb_obs = jax.tree.map(lambda x: x[idx], f_obs)
                mb_tf = f_tf[idx]
                mb_act = f_act[idx]
                mb_old_lp = f_logp[idx]
                mb_adv = f_adv[idx]
                mb_ret = f_ret[idx]
                mb_hc = f_hc[idx]

                def a_loss_fn(p):
                    logits, _ = actor.apply(p, mb_obs, carry=mb_hc if sp_cfg.use_gru else None)
                    new_lp, ent = action_logp_and_entropy(logits, mb_act, sp_cfg.action_mode)
                    ratio = jnp.exp(new_lp - mb_old_lp)
                    pg1 = -mb_adv * ratio
                    pg2 = -mb_adv * jnp.clip(ratio, 1.0 - args.clip_param, 1.0 + args.clip_param)
                    pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                    ent_mean = jnp.mean(ent)
                    kl = jnp.mean((ratio - 1.0) - (new_lp - mb_old_lp))
                    clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > args.clip_param).astype(jnp.float32))
                    return pg_loss - args.ent_coef * ent_mean, (pg_loss, ent_mean, kl, clip_frac)

                def c_loss_fn(p):
                    v = critic.apply(p, mb_obs, time_frac=mb_tf).squeeze(-1)
                    vf_loss = 0.5 * jnp.mean((v - mb_ret) ** 2)
                    return vf_loss, vf_loss

                (_, (pg_l, ent_m, kl_m, cf_m)), ga = jax.value_and_grad(a_loss_fn, has_aux=True)(ap2)
                (_, vf_l), gc = jax.value_and_grad(c_loss_fn, has_aux=True)(cp2)
                ua, oa2 = tx_a.update(ga, oa2, ap2)
                uc, oc2 = tx_c.update(gc, oc2, cp2)
                ap2 = optax.apply_updates(ap2, ua)
                cp2 = optax.apply_updates(cp2, uc)
                return (ap2, cp2, oa2, oc2), (pg_l, vf_l, ent_m, kl_m, cf_m)

            (ap, cp, oa, oc), stats = jax.lax.scan(mb_step, (ap, cp, oa, oc), perm_mbs)
            return (ap, cp, oa, oc), jax.tree.map(jnp.mean, stats)

        ep_keys = jax.random.split(k_ppo, args.ppo_epochs)
        (actor_params, critic_params, opt_a, opt_c), ep_stats = jax.lax.scan(
            ppo_epoch, (actor_params, critic_params, opt_a, opt_c), ep_keys
        )
        pg_l, vf_l, ent_m, kl_m, cf_m = [jnp.mean(x) for x in ep_stats]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        n_dones = jnp.maximum(jnp.sum(done_b), 1.0)
        mean_ep_ret = jnp.sum(rew_b) / n_dones
        metrics = {
            "pg_loss": pg_l, "vf_loss": vf_l, "entropy": ent_m, "approx_kl": kl_m,
            "clip_frac": cf_m, "explained_var": ev, "mean_return": mean_ep_ret,
            "episodes": jnp.sum(done_b),
        }
        return actor_params, critic_params, opt_a, opt_c, states, carries, metrics

    print(f"[SP] Starting {args.run_id}: {num_updates} updates x {batch_size:,} steps = {num_updates*batch_size:,} steps (target_ammo={args.target_ammo})", flush=True)
    t_start = time.time()
    best_score = -1e9
    for u in range(1, num_updates + 1):
        rng, k_u = jax.random.split(rng)
        actor_params, critic_params, opt_a, opt_c, states, carries, m = update_step(
            actor_params, critic_params, opt_a, opt_c, states, carries, k_u
        )
        env_steps = u * batch_size
        if u == 1 or u % args.log_every == 0 or u == num_updates:
            m_py = {k: float(v) for k, v in m.items()}
            sps = env_steps / max(time.time() - t_start, 1e-6)
            rec = {"iter": u, "env_steps": env_steps, "steps_per_sec": sps, **m_py}
            if args.eval_every > 0 and (u % args.eval_every == 0 or u == num_updates):
                ev_res = evaluate_against_benchmarks(actor_params, sp_cfg, benchmarks, n_games=args.eval_games)
                rec.update(ev_res)
                rec["wr_vs_pfsp"] = ev_res.get("score_pfsp_classic", 0.0)
                if ev_res.get("score_pfsp_classic", 0.0) > best_score:
                    best_score = ev_res["score_pfsp_classic"]
                    save_checkpoint(run_dir / "best.pkl", actor_params, critic_params, arch_cfg, rec)
            summary = f"sp_ret={m_py['mean_return']:.2f} ent={m_py['entropy']:.2f} ev={m_py['explained_var']:.2f}"
            if "score_pfsp_classic" in rec:
                summary += f" pfsp_c={rec['score_pfsp_classic']:.3f} pfsp_r={rec.get('score_pfsp_rand',0):.3f}"
            tracker.log_metrics(rec, summary=summary)
            print(f"[SP u={u:4d}/{num_updates}] steps={env_steps:>10,} sps={sps:>8,.0f} | {summary}", flush=True)

    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, arch_cfg, {"env_steps": num_updates * batch_size})
    tracker.finish(status="completed", env_steps=num_updates * batch_size, summary=f"best_pfsp={best_score:.3f}")


def train_1v1_pfsp(args, arch_cfg: ArchConfig, run_dir: Path, tracker: RunTracker, benchmarks: Dict[str, PolicyAgent]):
    """
    High-throughput 1v1 Self-Play + Draw-Aware PFSP on TPU v5e-1.
    Splits N envs into:
      - N_sp self-play envs (both P0 and P1 learn -> 2x transitions!)
      - G_opp opponent groups of size N_g each (half P0=main/P1=opp, half P0=opp/P1=main).
    All G_opp opponents run in parallel in ONE fused vmap!
    """
    actor = SpaceWarActor(arch_cfg)
    critic = SpaceWarCritic(arch_cfg)

    rng = jax.random.PRNGKey(args.seed)
    k_init_a, k_init_c, k_env, rng = jax.random.split(rng, 4)

    dummy_st = reset_1v1(k_env, random_orbit_prob=0.0)
    d_o0, d_o1 = get_both_obs(dummy_st)
    d_o0 = jax.tree.map(lambda x: x[None, ...], d_o0)
    d_o1 = jax.tree.map(lambda x: x[None, ...], d_o1)
    d_tf = jnp.zeros((1,), dtype=jnp.float32)
    d_id = jnp.zeros((1,), dtype=jnp.int32)
    d_hc = jnp.zeros((1, arch_cfg.head_hidden), dtype=jnp.float32) if arch_cfg.use_gru else None

    actor_params = actor.init(k_init_a, d_o0, carry=d_hc)
    critic_params = critic.init(k_init_c, d_o0, d_o1, time_frac=d_tf, self_id=d_id, opp_id=d_id)
    if args.init_ckpt:
        ckpt = load_checkpoint(Path(args.init_ckpt))
        actor_params = ckpt["actor_params"]
        if not args.reset_critic:
            try:
                # Only load critic if tree structure matches (e.g. 1v1 -> 1v1)
                if jax.tree.structure(ckpt["critic_params"]) == jax.tree.structure(critic_params):
                    critic_params = ckpt["critic_params"]
                    print("Loaded both actor & critic from init_ckpt", flush=True)
                else:
                    print("Loaded actor from init_ckpt (fresh 1v1 antisymmetric/HL-Gauss critic)", flush=True)
            except Exception:
                print("Loaded actor from init_ckpt (fresh critic)", flush=True)
        else:
            print(f"Loaded actor from {args.init_ckpt} with fresh critic", flush=True)

    N = args.num_envs
    T = args.rollout_steps
    # Partition N envs: 50% pure self-play (both sides train), 50% PFSP across G=8 slots
    G = 8
    N_sp = N // 2
    N_opp_total = N - N_sp
    assert N_opp_total % G == 0
    N_g = N_opp_total // G
    # Total learner transitions per update: T * (2 * N_sp + N_opp_total) = T * (1.5 * N)
    learner_envs = 2 * N_sp + N_opp_total
    batch_size = T * learner_envs
    mb_size = args.minibatch_size
    assert batch_size % mb_size == 0, f"batch_size={batch_size} not divisible by mb_size={mb_size}"
    num_mbs = batch_size // mb_size
    num_updates = args.total_env_steps // (N * T)
    total_grad_steps = num_updates * args.ppo_epochs * num_mbs

    lr_sched = optax.cosine_decay_schedule(args.lr, max(total_grad_steps, 1), alpha=args.lr_min_ratio)
    tx_a = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(lr_sched, eps=1e-5, weight_decay=args.weight_decay))
    tx_c = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.critic_lr_mult * lr_sched if False else optax.cosine_decay_schedule(args.lr * args.critic_lr_mult, max(total_grad_steps, 1), alpha=args.lr_min_ratio), eps=1e-5, weight_decay=args.weight_decay))
    opt_a = tx_a.init(actor_params)
    opt_c = tx_c.init(critic_params)

    # League pool on host/device: list of frozen actor_params snapshots + draw-aware win stats
    pool_params: List[Any] = [jax.tree.map(lambda x: x.copy(), actor_params)]
    pool_wins = [0.0]
    pool_draws = [0.0]
    pool_losses = [0.0]

    env_keys = jax.random.split(k_env, N)
    states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=args.random_orbit_prob, asymmetric_res_prob=args.asym_res_prob))(env_keys)
    # GRU carries for P0 and P1 across all N envs
    carries0 = jnp.zeros((N, arch_cfg.head_hidden), dtype=jnp.float32)
    carries1 = jnp.zeros((N, arch_cfg.head_hidden), dtype=jnp.float32)

    # Side mask for PFSP envs: first half of each group main=P0, second half main=P1
    half_g = N_g // 2
    main_is_p0_slot = jnp.tile(jnp.concatenate([jnp.ones(half_g, dtype=jnp.bool_), jnp.zeros(N_g - half_g, dtype=jnp.bool_)]), G)  # (N_opp_total,)

    @jax.jit
    def update_step(
        actor_params, critic_params, opt_a, opt_c,
        opp_slot_params, opp_slot_ids,  # pytree with leading dim G, int32 (G,)
        states, carries0, carries1,
        rng,
        critic_only: jnp.ndarray,       # bool scalar for optional brief critic warmup
        ent_coef: jnp.ndarray,
    ):
        # Expand opp_slot_ids (G,) -> per-opp-env (N_opp_total,)
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        self_id_sp = jnp.zeros((N_sp,), dtype=jnp.int32)
        self_id_opp = jnp.zeros((N_opp_total,), dtype=jnp.int32)

        def step_fn(carry, _):
            st, hc0, hc1, key = carry
            k_sp0, k_sp1, k_op_m, k_op_o, ks, kr, key = jax.random.split(key, 7)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            t_frac = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)

            # --- A) Self-Play slice [0:N_sp] ---
            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            sp_tf = t_frac[:N_sp]
            sp_hc0, sp_hc1 = hc0[:N_sp], hc1[:N_sp]

            logits_sp0, nhc_sp0 = actor.apply(actor_params, sp_o0, carry=sp_hc0 if arch_cfg.use_gru else None)
            logits_sp1, nhc_sp1 = actor.apply(actor_params, sp_o1, carry=sp_hc1 if arch_cfg.use_gru else None)
            a_sp0, raw_sp0, lp_sp0 = sample_action_and_logp(logits_sp0, k_sp0, arch_cfg.action_mode)
            a_sp1, raw_sp1, lp_sp1 = sample_action_and_logp(logits_sp1, k_sp1, arch_cfg.action_mode)

            vf_sp0 = hl_gauss_value(critic.apply(critic_params, sp_o0, sp_o1, time_frac=sp_tf, self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
            vf_sp1 = -vf_sp0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(critic_params, sp_o1, sp_o0, time_frac=sp_tf, self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)

            # --- B) PFSP Opponent slice [N_sp:N] ---
            op_o0 = jax.tree.map(lambda x: x[N_sp:], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:], obs1)
            op_tf = t_frac[N_sp:]
            op_hc0, op_hc1 = hc0[N_sp:], hc1[N_sp:]

            # Route main's obs/carry and opp's obs/carry according to main_is_p0_slot
            def pick(x0, x1, m):
                mm = m.reshape((N_opp_total,) + (1,) * (x0.ndim - 1))
                return jnp.where(mm, x0, x1)

            main_obs = jax.tree.map(lambda a, b: pick(a, b, main_is_p0_slot), op_o0, op_o1)
            opp_obs = jax.tree.map(lambda a, b: pick(b, a, main_is_p0_slot), op_o0, op_o1)
            main_hc = pick(op_hc0, op_hc1, main_is_p0_slot)
            opp_hc = pick(op_hc1, op_hc0, main_is_p0_slot)

            logits_m, nhc_m = actor.apply(actor_params, main_obs, carry=main_hc if arch_cfg.use_gru else None)
            a_m, raw_m, lp_m = sample_action_and_logp(logits_m, k_op_m, arch_cfg.action_mode)
            vf_m = hl_gauss_value(critic.apply(critic_params, main_obs, opp_obs, time_frac=op_tf, self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)

            # Batched vmap over G opponent slots!
            opp_obs_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), opp_obs)
            opp_hc_g = opp_hc.reshape((G, N_g, arch_cfg.head_hidden))
            k_op_g = jax.random.split(k_op_o, G)

            def run_slot(p_slot, o_slot, hc_slot, k_slot):
                lg, nhc = actor.apply(p_slot, o_slot, carry=hc_slot if arch_cfg.use_gru else None)
                amd, _, _ = sample_action_and_logp(lg, k_slot, arch_cfg.action_mode)
                return amd, (nhc if arch_cfg.use_gru else hc_slot)

            a_opp_g, nhc_opp_g = jax.vmap(run_slot)(opp_slot_params, opp_obs_g, opp_hc_g, k_op_g)
            a_opp = a_opp_g.reshape((N_opp_total, 4))
            nhc_opp = nhc_opp_g.reshape((N_opp_total, arch_cfg.head_hidden))

            a_op0 = jnp.where(main_is_p0_slot[:, None], a_m, a_opp)
            a_op1 = jnp.where(main_is_p0_slot[:, None], a_opp, a_m)
            nhc_op0 = jnp.where(main_is_p0_slot[:, None], nhc_m if arch_cfg.use_gru else op_hc0, nhc_opp)
            nhc_op1 = jnp.where(main_is_p0_slot[:, None], nhc_opp, nhc_m if arch_cfg.use_gru else op_hc1)

            # Combine actions and step all N envs
            a0_all = jnp.concatenate([a_sp0, a_op0], axis=0)
            a1_all = jnp.concatenate([a_sp1, a_op1], axis=0)
            acts_all = jnp.stack([a0_all, a1_all], axis=1)  # (N, 2, 4)

            s_keys = jax.random.split(ks, N)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=(args.random_orbit_prob > 0.0),
                )
            )(st, acts_all, s_keys)
            dones_all = (terms | truncs).astype(jnp.float32)

            if arch_cfg.use_gru:
                nhc0_all = jnp.concatenate([nhc_sp0, nhc_op0], axis=0)
                nhc1_all = jnp.concatenate([nhc_sp1, nhc_op1], axis=0)
                nhc0_all = jnp.where(dones_all[:, None] > 0.5, jnp.zeros_like(nhc0_all), nhc0_all)
                nhc1_all = jnp.where(dones_all[:, None] > 0.5, jnp.zeros_like(nhc1_all), nhc1_all)
            else:
                nhc0_all, nhc1_all = hc0, hc1

            # Pack learner transitions: [sp_p0 (N_sp), sp_p1 (N_sp), pfsp_main (N_opp_total)]
            rew_sp0 = rews[:N_sp, 0]
            rew_sp1 = rews[:N_sp, 1]
            rew_m = jnp.where(main_is_p0_slot, rews[N_sp:, 0], rews[N_sp:, 1])

            l_obs = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o0, sp_o1, main_obs)
            l_opp_obs = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o1, sp_o0, opp_obs)
            l_tf = jnp.concatenate([sp_tf, sp_tf, op_tf], axis=0)
            l_oid = jnp.concatenate([self_id_sp, self_id_sp, opp_env_ids], axis=0)
            l_act = jnp.concatenate([raw_sp0, raw_sp1, raw_m], axis=0)
            l_lp = jnp.concatenate([lp_sp0, lp_sp1, lp_m], axis=0)
            l_val = jnp.concatenate([vf_sp0, vf_sp1, vf_m], axis=0)
            l_rew = jnp.concatenate([rew_sp0, rew_sp1, rew_m], axis=0)
            l_done = jnp.concatenate([dones_all[:N_sp], dones_all[:N_sp], dones_all[N_sp:]], axis=0)
            l_hc = jnp.concatenate([sp_hc0, sp_hc1, main_hc], axis=0)

            # Per-slot W/D/L outcomes on PFSP slice
            op_done = dones_all[N_sp:].reshape((G, N_g)) > 0.5
            op_rew_m = rew_m.reshape((G, N_g))
            slot_w = jnp.sum(op_done & (op_rew_m > 0.5), axis=1)
            slot_l = jnp.sum(op_done & (op_rew_m < -0.5), axis=1)
            slot_d = jnp.sum(op_done & (jnp.abs(op_rew_m) <= 0.5), axis=1)

            trans = (l_obs, l_opp_obs, l_tf, l_oid, l_act, l_lp, l_val, l_rew, l_done, l_hc, slot_w, slot_d, slot_l)
            return (next_st, nhc0_all, nhc1_all, key), trans

        k_roll, k_ppo = jax.random.split(rng)
        (states, carries0, carries1, _), traj = jax.lax.scan(step_fn, (states, carries0, carries1, k_roll), None, length=T)
        obs_b, opp_obs_b, tf_b, oid_b, act_b, lp_b, val_b, rew_b, done_b, hc_b, sw_b, sd_b, sl_b = traj

        # Bootstrap last values
        last_o0, last_o1 = jax.vmap(get_both_obs)(states)
        last_tf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        sp_lo0 = jax.tree.map(lambda x: x[:N_sp], last_o0)
        sp_lo1 = jax.tree.map(lambda x: x[:N_sp], last_o1)
        op_lo0 = jax.tree.map(lambda x: x[N_sp:], last_o0)
        op_lo1 = jax.tree.map(lambda x: x[N_sp:], last_o1)

        def pick_l(x0, x1, m):
            mm = m.reshape((N_opp_total,) + (1,) * (x0.ndim - 1))
            return jnp.where(mm, x0, x1)

        l_main_o = jax.tree.map(lambda a, b: pick_l(a, b, main_is_p0_slot), op_lo0, op_lo1)
        l_opp_o = jax.tree.map(lambda a, b: pick_l(b, a, main_is_p0_slot), op_lo0, op_lo1)
        lv_sp0 = hl_gauss_value(critic.apply(critic_params, sp_lo0, sp_lo1, time_frac=last_tf[:N_sp], self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
        lv_sp1 = -lv_sp0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(critic_params, sp_lo1, sp_lo0, time_frac=last_tf[:N_sp], self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
        lv_m = hl_gauss_value(critic.apply(critic_params, l_main_o, l_opp_o, time_frac=last_tf[N_sp:], self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)
        last_val = jnp.concatenate([lv_sp0, lv_sp1, lv_m], axis=0)

        adv_b, ret_b = compute_gae(rew_b, val_b, done_b, last_val, args.gamma, args.gae_lambda)
        adv_norm = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        if arch_cfg.use_gru:
            # Proper sequence-chunk BPTT for GRU: split T into chunks of length chunk_len=16
            chunk_len = 16
            assert T % chunk_len == 0, f"T={T} must be divisible by chunk_len={chunk_len} for GRU BPTT"
            num_t_chunks = T // chunk_len
            num_seq = num_t_chunks * learner_envs
            mb_seqs = mb_size // chunk_len
            assert num_seq % mb_seqs == 0, f"num_seq={num_seq} not divisible by mb_seqs={mb_seqs}"
            num_seq_mbs = num_seq // mb_seqs

            def to_chunks(x):
                # x: (T, learner_envs, ...) -> (num_seq, chunk_len, ...)
                x = x.reshape((num_t_chunks, chunk_len, learner_envs) + x.shape[2:])
                x = jnp.swapaxes(x, 1, 2)  # (num_t_chunks, learner_envs, chunk_len, ...)
                return x.reshape((num_seq, chunk_len) + x.shape[3:])

            c_obs = jax.tree.map(to_chunks, obs_b)
            c_opp = jax.tree.map(to_chunks, opp_obs_b)
            c_tf = to_chunks(tf_b)
            c_oid = to_chunks(oid_b)
            c_act = to_chunks(act_b)
            c_lp = to_chunks(lp_b)
            c_adv = to_chunks(adv_norm)
            c_ret = to_chunks(ret_b)
            c_done = to_chunks(done_b)
            c_init_hc = to_chunks(hc_b)[:, 0, :]  # (num_seq, H)

            def ppo_epoch(carry, key):
                ap, cp, oa, oc = carry
                perm = jax.random.permutation(key, num_seq)
                shuf = lambda x: x[perm].reshape((num_seq_mbs, mb_seqs) + x.shape[1:])
                mb_data = (
                    jax.tree.map(shuf, c_obs),
                    jax.tree.map(shuf, c_opp),
                    shuf(c_tf), shuf(c_oid), shuf(c_act), shuf(c_lp),
                    shuf(c_adv), shuf(c_ret), shuf(c_done), shuf(c_init_hc),
                )

                def mb_step(c2, mb):
                    ap2, cp2, oa2, oc2 = c2
                    m_obs, m_opp, m_tf, m_oid, m_act, m_old_lp, m_adv, m_ret, m_done, m_hc0 = mb
                    # Transpose time to axis 0: (chunk_len, mb_seqs, ...)
                    t_obs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), m_obs)
                    t_done = jnp.swapaxes(m_done, 0, 1)

                    def a_loss_fn(p):
                        def seq_scan(hc, inp):
                            o_t, d_prev = inp
                            hc = jnp.where(d_prev[:, None] > 0.5, jnp.zeros_like(hc), hc)
                            lg_t, nhc = actor.apply(p, o_t, carry=hc)
                            return nhc, lg_t

                        # Done masks the NEXT step's carry!
                        d_prev = jnp.concatenate([jnp.zeros((1, mb_seqs), dtype=jnp.float32), t_done[:-1]], axis=0)
                        _, t_logits = jax.lax.scan(seq_scan, m_hc0, (t_obs, d_prev))
                        m_logits = jnp.swapaxes(t_logits, 0, 1)  # (mb_seqs, chunk_len, A)
                        new_lp, ent = action_logp_and_entropy(m_logits, m_act, arch_cfg.action_mode)
                        ratio = jnp.exp(new_lp - m_old_lp)
                        pg1 = -m_adv * ratio
                        pg2 = -m_adv * jnp.clip(ratio, 1.0 - args.clip_param, 1.0 + args.clip_param)
                        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                        ent_mean = jnp.mean(ent)
                        kl = jnp.mean((ratio - 1.0) - (new_lp - m_old_lp))
                        clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > args.clip_param).astype(jnp.float32))
                        return pg_loss - ent_coef * ent_mean, (pg_loss, ent_mean, kl, clip_frac)

                    def c_loss_fn(p):
                        fl = lambda x: x.reshape((mb_size,) + x.shape[2:])
                        vf_out = critic.apply(
                            p, jax.tree.map(fl, m_obs), jax.tree.map(fl, m_opp),
                            time_frac=fl(m_tf),
                            self_id=jnp.zeros((mb_size,), dtype=jnp.int32),
                            opp_id=fl(m_oid),
                        )
                        loss = jnp.mean(hl_gauss_loss(vf_out, fl(m_ret), arch_cfg))
                        return loss, loss

                    (_, (pg_l, ent_m, kl_m, cf_m)), ga = jax.value_and_grad(a_loss_fn, has_aux=True)(ap2)
                    (_, vf_l), gc = jax.value_and_grad(c_loss_fn, has_aux=True)(cp2)
                    ua, oa_new = tx_a.update(ga, oa2, ap2)
                    ap_new = optax.apply_updates(ap2, ua)
                    ap2 = jax.tree.map(lambda a, b: jnp.where(critic_only, a, b), ap2, ap_new)
                    oa2 = jax.tree.map(lambda a, b: jnp.where(critic_only, a, b), oa2, oa_new)
                    uc, oc2 = tx_c.update(gc, oc2, cp2)
                    cp2 = optax.apply_updates(cp2, uc)
                    return (ap2, cp2, oa2, oc2), (pg_l, vf_l, ent_m, kl_m, cf_m)

                (ap, cp, oa, oc), stats = jax.lax.scan(mb_step, (ap, cp, oa, oc), mb_data)
                return (ap, cp, oa, oc), jax.tree.map(jnp.mean, stats)
        else:
            flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
            f_obs = jax.tree.map(flat, obs_b)
            f_opp_obs = jax.tree.map(flat, opp_obs_b)
            f_tf = flat(tf_b)
            f_oid = flat(oid_b)
            f_act = flat(act_b)
            f_lp = flat(lp_b)
            f_adv = flat(adv_norm)
            f_ret = flat(ret_b)

            def ppo_epoch(carry, key):
                ap, cp, oa, oc = carry
                perm = jax.random.permutation(key, batch_size)
                shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
                mb_data = (
                    jax.tree.map(shuf, f_obs),
                    jax.tree.map(shuf, f_opp_obs),
                    shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret),
                )

                def mb_step(c2, mb):
                    ap2, cp2, oa2, oc2 = c2
                    mb_obs, mb_opp, mb_tf, mb_oid, mb_act, mb_old_lp, mb_adv, mb_ret = mb
                    mb_sid = jnp.zeros((mb_size,), dtype=jnp.int32)

                    def a_loss_fn(p):
                        logits, _ = actor.apply(p, mb_obs)
                        new_lp, ent = action_logp_and_entropy(logits, mb_act, arch_cfg.action_mode)
                        ratio = jnp.exp(new_lp - mb_old_lp)
                        pg1 = -mb_adv * ratio
                        pg2 = -mb_adv * jnp.clip(ratio, 1.0 - args.clip_param, 1.0 + args.clip_param)
                        pg_loss = jnp.mean(jnp.maximum(pg1, pg2))
                        ent_mean = jnp.mean(ent)
                        kl = jnp.mean((ratio - 1.0) - (new_lp - mb_old_lp))
                        clip_frac = jnp.mean((jnp.abs(ratio - 1.0) > args.clip_param).astype(jnp.float32))
                        return pg_loss - ent_coef * ent_mean, (pg_loss, ent_mean, kl, clip_frac)

                    def c_loss_fn(p):
                        vf_out = critic.apply(p, mb_obs, mb_opp, time_frac=mb_tf, self_id=mb_sid, opp_id=mb_oid)
                        loss = jnp.mean(hl_gauss_loss(vf_out, mb_ret, arch_cfg))
                        return loss, loss

                    (_, (pg_l, ent_m, kl_m, cf_m)), ga = jax.value_and_grad(a_loss_fn, has_aux=True)(ap2)
                    (_, vf_l), gc = jax.value_and_grad(c_loss_fn, has_aux=True)(cp2)
                    ua, oa_new = tx_a.update(ga, oa2, ap2)
                    ap_new = optax.apply_updates(ap2, ua)
                    ap2 = jax.tree.map(lambda a, b: jnp.where(critic_only, a, b), ap2, ap_new)
                    oa2 = jax.tree.map(lambda a, b: jnp.where(critic_only, a, b), oa2, oa_new)

                    uc, oc2 = tx_c.update(gc, oc2, cp2)
                    cp2 = optax.apply_updates(cp2, uc)
                    return (ap2, cp2, oa2, oc2), (pg_l, vf_l, ent_m, kl_m, cf_m)

                (ap, cp, oa, oc), stats = jax.lax.scan(mb_step, (ap, cp, oa, oc), mb_data)
                return (ap, cp, oa, oc), jax.tree.map(jnp.mean, stats)

        ep_keys = jax.random.split(k_ppo, args.ppo_epochs)
        (actor_params, critic_params, opt_a, opt_c), ep_stats = jax.lax.scan(
            ppo_epoch, (actor_params, critic_params, opt_a, opt_c), ep_keys
        )
        pg_l, vf_l, ent_m, kl_m, cf_m = [jnp.mean(x) for x in ep_stats]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        metrics = {
            "pg_loss": pg_l, "vf_loss": vf_l, "entropy": ent_m, "approx_kl": kl_m,
            "clip_frac": cf_m, "explained_var": ev,
            "episodes": jnp.sum(done_b[: , :N_sp]) + jnp.sum(done_b[:, 2 * N_sp:]),
            "slot_w": jnp.sum(sw_b, axis=0),
            "slot_d": jnp.sum(sd_b, axis=0),
            "slot_l": jnp.sum(sl_b, axis=0),
        }
        return actor_params, critic_params, opt_a, opt_c, states, carries0, carries1, metrics

    def sample_pfsp_slots(np_rng) -> Tuple[Any, jnp.ndarray, List[int]]:
        """Draw-aware PFSP sampling: mix of hard-PFSP (1-score)^2 and variance-PFSP score*(1-score)."""
        K = len(pool_params)
        if K == 1:
            chosen = [0] * G
        else:
            scores = np.array([
                (pool_wins[i] + 0.5 * pool_draws[i] + 1.0) / (pool_wins[i] + pool_draws[i] + pool_losses[i] + 2.0)
                for i in range(K)
            ])
            w_hard = (1.0 - scores) ** 2 + 0.02
            w_hard /= w_hard.sum()
            w_var = scores * (1.0 - scores) + 0.02
            w_var /= w_var.sum()
            # 70% hard-PFSP, 20% balanced-var, 10% uniform
            probs = 0.70 * w_hard + 0.20 * w_var + 0.10 / K
            probs /= probs.sum()
            chosen = list(np_rng.choice(K, size=G, replace=True, p=probs))
            # Always include the latest snapshot in at least 1 slot for freshness
            chosen[0] = K - 1
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[pool_params[i] for i in chosen])
        slot_ids = jnp.array([min(i + 1, arch_cfg.max_opponents - 1) for i in chosen], dtype=jnp.int32)
        return stacked, slot_ids, chosen

    np_rng = np.random.default_rng(args.seed + 999)
    print(f"[1v1-PFSP] Starting {args.run_id}: {num_updates} updates x {N*T:,} env_steps ({batch_size:,} learner_steps/upd) = {num_updates*N*T:,} env_steps", flush=True)
    print(f"  Arch: {arch_cfg}", flush=True)

    t_start = time.time()
    best_combined = -1e9
    for u in range(1, num_updates + 1):
        opp_slot_params, opp_slot_ids, chosen_idx = sample_pfsp_slots(np_rng)
        rng, k_u = jax.random.split(rng)
        critic_only = jnp.asarray(u <= args.critic_warmup_iters)
        # Anneal entropy linearly from ent_coef to ent_coef_end
        frac = min(1.0, (u - 1) / max(num_updates - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)

        actor_params, critic_params, opt_a, opt_c, states, carries0, carries1, m = update_step(
            actor_params, critic_params, opt_a, opt_c,
            opp_slot_params, opp_slot_ids,
            states, carries0, carries1, k_u, critic_only, cur_ent,
        )

        # Update draw-aware win/draw/loss counts with exponential decay (0.985/update)
        sw = np.asarray(m["slot_w"])
        sd = np.asarray(m["slot_d"])
        sl = np.asarray(m["slot_l"])
        for i in range(len(pool_params)):
            pool_wins[i] *= 0.985
            pool_draws[i] *= 0.985
            pool_losses[i] *= 0.985
        for s_idx, pool_i in enumerate(chosen_idx):
            pool_wins[pool_i] += float(sw[s_idx])
            pool_draws[pool_i] += float(sd[s_idx])
            pool_losses[pool_i] += float(sl[s_idx])

        # Periodically add snapshot to PFSP pool (after critic warmup)
        if u > args.critic_warmup_iters and (u % args.snapshot_every == 0):
            if len(pool_params) < args.max_pool_size:
                pool_params.append(jax.tree.map(lambda x: x.copy(), actor_params))
                pool_wins.append(0.0)
                pool_draws.append(0.0)
                pool_losses.append(0.0)
            else:
                # Replace oldest non-v0 snapshot with highest main win-rate (easiest)
                scores = [(pool_wins[i] + 0.5 * pool_draws[i] + 0.5) / (pool_wins[i] + pool_draws[i] + pool_losses[i] + 1.0) for i in range(1, len(pool_params))]
                rep_i = 1 + int(np.argmax(scores))
                pool_params[rep_i] = jax.tree.map(lambda x: x.copy(), actor_params)
                pool_wins[rep_i] = pool_draws[rep_i] = pool_losses[rep_i] = 0.0

        env_steps = u * N * T
        if u == 1 or u % args.log_every == 0 or u == num_updates:
            sps = env_steps / max(time.time() - t_start, 1e-6)
            pfsp_w = float(np.sum(sw))
            pfsp_d = float(np.sum(sd))
            pfsp_l = float(np.sum(sl))
            pfsp_tot = max(pfsp_w + pfsp_d + pfsp_l, 1.0)
            rec = {
                "iter": u,
                "env_steps": env_steps,
                "steps_per_sec": sps,
                "pg_loss": float(m["pg_loss"]),
                "vf_loss": float(m["vf_loss"]),
                "entropy": float(m["entropy"]),
                "approx_kl": float(m["approx_kl"]),
                "clip_frac": float(m["clip_frac"]),
                "explained_var": float(m["explained_var"]),
                "pool_size": len(pool_params),
                "pfsp_score": round((pfsp_w + 0.5 * pfsp_d) / pfsp_tot, 4),
            }
            if args.eval_every > 0 and (u % args.eval_every == 0 or u == num_updates):
                ev_res = evaluate_against_benchmarks(actor_params, arch_cfg, benchmarks, n_games=args.eval_games)
                rec.update(ev_res)
                rec["wr_vs_pfsp"] = ev_res.get("score_pfsp_classic", 0.0)
                rec["wr_vs_pfsp_rand"] = ev_res.get("score_pfsp_rand", 0.0)
                comb = 0.5 * ev_res.get("score_pfsp_classic", 0.0) + 0.5 * ev_res.get("score_pfsp_rand", 0.0)
                if comb > best_combined:
                    best_combined = comb
                    save_checkpoint(run_dir / "best.pkl", actor_params, critic_params, arch_cfg, rec)
            summary = f"ent={rec['entropy']:.2f} ev={rec['explained_var']:.2f} kl={rec['approx_kl']:.4f} pool={len(pool_params)} pfsp_s={rec['pfsp_score']:.2f}"
            if "score_pfsp_classic" in rec:
                summary += f" | vs_pfsp: C={rec['score_pfsp_classic']:.3f}(G={rec['score_pfsp_classic_greedy']:.3f}) R={rec['score_pfsp_rand']:.3f} vs_sniper={rec.get('score_bot_sniper_classic',0):.3f}"
            tracker.log_metrics(rec, summary=summary)
            print(f"[1v1 u={u:4d}/{num_updates}] steps={env_steps:>11,} sps={sps:>8,.0f} | {summary}", flush=True)

    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, arch_cfg, {"env_steps": num_updates * N * T, "best_combined": best_combined})
    tracker.finish(status="completed", env_steps=num_updates * N * T, summary=f"best_comb={best_combined:.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--mode", choices=["sp", "pfsp_1v1"], default="pfsp_1v1")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--total-env-steps", type=int, default=100_000_000)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=8192)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--lr-min-ratio", type=float, default=0.1)
    parser.add_argument("--critic-lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-param", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.005)
    parser.add_argument("--ent-coef-end", type=float, default=0.001)
    # Env & PFSP
    parser.add_argument("--target-ammo", type=float, default=0.0)
    parser.add_argument("--random-orbit-prob", type=float, default=0.65)
    parser.add_argument("--asym-res-prob", type=float, default=0.15)
    parser.add_argument("--snapshot-every", type=int, default=25)
    parser.add_argument("--max-pool-size", type=int, default=48)
    parser.add_argument("--critic-warmup-iters", type=int, default=0)
    # Architecture
    parser.add_argument("--arch-type", choices=["orig", "entity_v2"], default="entity_v2")
    parser.add_argument("--action-mode", choices=["multidiscrete", "joint24"], default="multidiscrete")
    parser.add_argument("--no-physics-features", action="store_true")
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--ff-dim", type=int, default=512)
    parser.add_argument("--head-hidden", type=int, default=256)
    parser.add_argument("--use-gru", action="store_true")
    parser.add_argument("--critic-mode", choices=["scalar", "hl_gauss"], default="hl_gauss")
    parser.add_argument("--no-antisym-critic", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    # Checkpointing / eval
    parser.add_argument("--init-ckpt", type=str, default=None)
    parser.add_argument("--reset-critic", action="store_true")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--eval-games", type=int, default=256)
    args = parser.parse_args()

    arch_cfg = ArchConfig(
        arch_type=args.arch_type,
        action_mode=args.action_mode,
        use_physics_features=not args.no_physics_features,
        d_model=args.d_model,
        num_layers=args.num_layers,
        ff_dim=args.ff_dim,
        head_hidden=args.head_hidden,
        use_gru=args.use_gru,
        critic_mode=args.critic_mode,
        antisymmetric_critic=not args.no_antisym_critic,
        compute_bf16=not args.no_bf16,
    )

    run_dir = Path("/content/sw_workspace/experiments") / args.run_id
    tracker = RunTracker(run_dir, args.run_id, vars(args))

    # Held-out evaluation benchmarks (NEVER used for training!)
    release = Path("/content/rllib_sw/checkpoints_release")
    benchmarks = {
        "pfsp": make_release_agent("pfsp", str(release / "pfsp")),
        "1111": make_release_agent("1111", str(release / "1111")),
        "bot_sniper": make_scripted_agent("bot_sniper", scripted_sniper_bot),
    }

    try:
        if args.mode == "sp":
            train_singleplayer(args, arch_cfg, run_dir, tracker, benchmarks)
        else:
            train_1v1_pfsp(args, arch_cfg, run_dir, tracker, benchmarks)
    except Exception as e:
        tracker.finish(status="failed", summary=f"EXCEPTION: {e}")
        raise


if __name__ == "__main__":
    main()
