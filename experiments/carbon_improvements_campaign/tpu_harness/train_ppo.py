#!/usr/bin/env python3
"""
High-Throughput TPU Scratch PPO + PFSP Trainer (`ci_tpu`) for `carbon_improvements`.
Upgrades over `carbon_sw/train_ppo.py`:
  1. Supports Shared/Pi-Equivariant 4-Simplex Critic (`simplex4_sym`) FROM STEP 0!
  2. Exact per-episode `allow_early_ammo_trunc="random_orbit_only"` (matching `SW_1v1_env.py`).
  3. Fixed `scripted_dodger_bot` empty-missile guard.
  4. Configurable `gae_lambda` (for ablating 0.80 vs 0.90 vs 0.95) & `rollout_steps` (32 vs 64).
  5. Read-only held-out monitoring including `carbon_sw` champions (ZERO leakage into training/selection).
"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any, Dict

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"

import jax
import jax.numpy as jnp
import numpy as np
import optax

from ci_tpu.env import (
    DEFAULT_MAX_TIME,
    auto_reset_step_1v1,
    get_both_obs,
    reset_1v1,
    scripted_dodger_bot,
    scripted_rusher_bot,
    scripted_sniper_bot,
)
from ci_tpu.eval_tpu import (
    PolicyAgent,
    eval_head_to_head,
    load_all_heldout_benchmarks,
    make_carbon_agent,
)
from ci_tpu.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    init_critic_id_row,
    sample_action_and_logp,
    simplex4_cross_entropy_loss,
    simplex4_reward_weights,
    simplex4_td_lambda,
)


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


def evaluate_heldout(
    actor_params,
    cfg: ArchConfig,
    benchmarks: Dict[str, PolicyAgent],
    n_games: int = 256,
    seed: int = 777,
    subset: tuple = ("pfsp", "unified_main1"),
) -> Dict[str, float]:
    cand = make_carbon_agent("cand", actor_params, cfg, greedy=False)
    out = {}
    for bname in subset:
        if bname not in benchmarks:
            continue
        bag = benchmarks[bname]
        rc = eval_head_to_head(cand, bag, n_games=n_games, random_orbit_prob=0.0, seed=seed)
        rr = eval_head_to_head(cand, bag, n_games=n_games, random_orbit_prob=1.0, seed=seed + 13)
        out[f"{bname}_c"] = round(rc["score"], 4)
        out[f"{bname}_r"] = round(rr["score"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total-env-steps", type=int, default=100_000_000)
    ap.add_argument("--sp-curriculum-steps", type=int, default=0)
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--sp-envs", type=int, default=512)
    ap.add_argument("--anchor-envs", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--num-slots", type=int, default=8)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min-ratio", type=float, default=0.15)
    ap.add_argument("--critic-lr-mult", type=float, default=1.25)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.80)
    ap.add_argument("--clip-param", type=float, default=0.2)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--ent-coef-end", type=float, default=0.0008)
    ap.add_argument("--random-orbit-prob", type=float, default=0.60)
    ap.add_argument("--asym-res-prob", type=float, default=0.15)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--switch-every", type=int, default=32)
    ap.add_argument("--pfsp-mode", choices=["draw_aware", "win_only", "hybrid", "legacy_win_only"], default="hybrid")
    ap.add_argument("--allow-early-ammo-trunc", choices=["random_orbit_only", "true", "false"], default="random_orbit_only")
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--max-pool-size", type=int, default=64)
    # Architecture (defaults match carbon_improvements --carbon-recipe exactly!)
    ap.add_argument("--arch-variant", choices=["carbon", "master"], default="carbon")
    ap.add_argument("--action-mode", choices=["joint24", "multidiscrete"], default="joint24")
    ap.add_argument("--no-physics", action="store_true", default=False)
    ap.add_argument("--no-time-frac", action="store_true", default=False)
    ap.add_argument("--no-unified-id", action="store_true", default=False)
    ap.add_argument("--dropout", type=float, default=0.0)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=512)
    ap.add_argument("--ff-type", choices=["gelu", "swiglu"], default="swiglu")
    ap.add_argument("--cross-readout", action="store_true", default=True)
    ap.add_argument("--no-cross-readout", dest="cross_readout", action="store_false")
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--critic-layers", type=int, default=2)
    ap.add_argument("--critic-ff-dim", type=int, default=384)
    ap.add_argument("--critic-mode", choices=["single_pass", "dual_concat", "antisym", "simplex4_sym"], default="simplex4_sym")
    ap.add_argument("--critic-head", choices=["scalar", "simplex4"], default="simplex4")
    ap.add_argument("--unified-agent-id", action="store_true", default=True)
    ap.add_argument("--hs-reentry-fix", action="store_true", default=True)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--eval-games", type=int, default=256)
    args = ap.parse_args()

    early_trunc_arg = (
        "random_orbit_only" if args.allow_early_ammo_trunc == "random_orbit_only"
        else (args.allow_early_ammo_trunc == "true")
    )
    use_physics = not args.no_physics
    cfg = ArchConfig(
        action_mode=args.action_mode,
        use_physics_features=use_physics,
        hs_reentry_fix=(args.hs_reentry_fix and use_physics),
        compact_missiles=0,
        d_model=args.d_model,
        num_layers=args.num_layers,
        num_heads=args.num_heads,
        ff_dim=args.ff_dim,
        ff_type=args.ff_type,
        cross_readout=args.cross_readout,
        head_hidden=args.head_hidden,
        critic_layers=args.critic_layers,
        critic_ff_dim=args.critic_ff_dim,
        critic_mode=args.critic_mode,
        critic_head=args.critic_head,
        unified_agent_id=(args.unified_agent_id and not args.no_unified_id),
        max_opponents=200,
        use_opp_id=True,
        use_time_frac=(not args.no_time_frac),
        arch_variant=args.arch_variant,
        dropout_rate=args.dropout,
        compute_bf16=True,
        attn_impl="auto",
    )

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "arch_cfg": dataclasses.asdict(cfg)}, indent=2))
    metrics_path = run_dir / "metrics.jsonl"

    N = args.num_envs
    N_sp = args.sp_envs
    N_anc = args.anchor_envs
    N_opp = N - N_sp - N_anc
    G = args.num_slots
    assert N_opp > 0 and N_opp % G == 0
    N_g = N_opp // G
    T = args.rollout_steps
    learner_envs = 2 * N_sp + N_opp + N_anc
    batch_size = T * learner_envs
    mb_size = args.minibatch_size
    assert batch_size % mb_size == 0
    num_mbs = batch_size // mb_size
    num_updates = args.total_env_steps // (N * T)
    sp_curr_updates = args.sp_curriculum_steps // (N * T)
    total_grad_steps = num_updates * args.ppo_epochs * num_mbs

    use_simplex = (cfg.critic_head == "simplex4")
    need_full_opp = (cfg.critic_mode in ("antisym", "simplex4_sym"))
    use_dual_concat = (cfg.critic_mode == "dual_concat")
    need_opp_obs = need_full_opp or use_dual_concat

    actor = SpaceWarActor(cfg)
    critic = SpaceWarCritic(cfg)
    rng = jax.random.PRNGKey(args.seed)
    ka, kc, ke, rng = jax.random.split(rng, 4)
    st0 = reset_1v1(ke, 0.0)
    o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    actor_params = actor.init(ka, o0)
    critic_params = critic.init(
        kc, o0, o1 if need_opp_obs else None,
        time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32),
    )

    lr_a = optax.cosine_decay_schedule(args.lr, max(total_grad_steps, 1), alpha=args.lr_min_ratio)
    lr_c = optax.cosine_decay_schedule(args.lr * args.critic_lr_mult, max(total_grad_steps, 1), alpha=args.lr_min_ratio)
    tx_a = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(lr_a, eps=1e-5, weight_decay=args.weight_decay))
    tx_c = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(lr_c, eps=1e-5, weight_decay=args.weight_decay))
    opt_a, opt_c = tx_a.init(actor_params), tx_c.init(critic_params)

    max_pool = args.max_pool_size
    pool_buf = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (max_pool,) + x.shape).copy(), actor_params)
    pool_count = 1
    pool_w = np.zeros(max_pool, dtype=np.float64)
    pool_d = np.zeros(max_pool, dtype=np.float64)
    pool_l = np.zeros(max_pool, dtype=np.float64)

    states = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, args.asym_res_prob))(jax.random.split(ke, N))
    half_g = N_g // 2
    main_is_p0_opp = jnp.tile(jnp.concatenate([jnp.ones(half_g, jnp.bool_), jnp.zeros(N_g - half_g, jnp.bool_)]), G)
    bot_kind_opp = jnp.arange(N_opp) % 3
    if N_anc > 0:
        half_a = N_anc // 2
        main_is_p0_anc = jnp.concatenate([jnp.ones(half_a, jnp.bool_), jnp.zeros(N_anc - half_a, jnp.bool_)])
        anc_kind = jnp.arange(N_anc) % 3
    else:
        main_is_p0_anc = anc_kind = None

    sid_mb = jnp.zeros((mb_size,), dtype=jnp.int32)
    sid_l = jnp.zeros((learner_envs,), dtype=jnp.int32)
    anc_id_val = max_pool + 10

    @jax.jit
    def reset_slot_envs(states, slot_reset_mask, rng):
        env_mask = jnp.concatenate([
            jnp.zeros((N_sp,), dtype=jnp.bool_),
            jnp.repeat(slot_reset_mask, N_g),
            jnp.zeros((N_anc,), dtype=jnp.bool_),
        ], axis=0)
        fresh = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, args.asym_res_prob))(jax.random.split(rng, N))
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update_pool_slot(pool_buf, actor_params, idx):
        return jax.tree.map(lambda buf, x: buf.at[idx].set(x), pool_buf, actor_params)

    @jax.jit
    def update_step(ap, cp, oa, oc, pool_buf, slot_pool_idx, states, rng, ent_coef, use_bot_curriculum):
        opp_slot_params = jax.tree.map(lambda p: p[slot_pool_idx], pool_buf)
        opp_slot_ids = jnp.where(use_bot_curriculum, anc_id_val, (slot_pool_idx + 1).astype(jnp.int32))
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        if N_anc > 0:
            anc_env_ids = (anc_id_val + anc_kind).astype(jnp.int32)
            oid_l = jnp.concatenate([jnp.zeros((2 * N_sp,), jnp.int32), opp_env_ids, anc_env_ids], axis=0)
        else:
            oid_l = jnp.concatenate([jnp.zeros((2 * N_sp,), jnp.int32), opp_env_ids], axis=0)

        def step_fn(carry, _):
            st, key = carry
            k_a, k_o, k_b, ks, kd, key = jax.random.split(key, 6)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)

            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            op_o0 = jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], obs1)
            pick_op = lambda a, b: jnp.where(main_is_p0_opp.reshape((N_opp,) + (1,) * (a.ndim - 1)), a, b)
            main_obs = jax.tree.map(pick_op, op_o0, op_o1)
            opp_obs = jax.tree.map(pick_op, op_o1, op_o0)

            sp_in0 = extract_obs_features(sp_o0, cfg)
            sp_in1 = extract_obs_features(sp_o1, cfg)
            main_in = extract_obs_features(main_obs, cfg)
            opp_in = extract_obs_features(opp_obs, cfg)

            if N_anc > 0:
                an_o0 = jax.tree.map(lambda x: x[N_sp + N_opp:], obs0)
                an_o1 = jax.tree.map(lambda x: x[N_sp + N_opp:], obs1)
                pick_an = lambda a, b: jnp.where(main_is_p0_anc.reshape((N_anc,) + (1,) * (a.ndim - 1)), a, b)
                anc_m_obs = jax.tree.map(pick_an, an_o0, an_o1)
                anc_b_obs = jax.tree.map(pick_an, an_o1, an_o0)
                anc_m_in = extract_obs_features(anc_m_obs, cfg)
                l_in = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0), sp_in0, sp_in1, main_in, anc_m_in)
                if need_opp_obs:
                    anc_b_in = extract_obs_features(anc_b_obs, cfg)
                    l_opp_full = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0), sp_in1, sp_in0, opp_in, anc_b_in)
                    l_opp_in = l_opp_full if need_full_opp else l_opp_full.s_feat
                else:
                    l_opp_in = None
            else:
                l_in = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_in0, sp_in1, main_in)
                if need_opp_obs:
                    l_opp_full = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_in1, sp_in0, opp_in)
                    l_opp_in = l_opp_full if need_full_opp else l_opp_full.s_feat
                else:
                    l_opp_in = None

            d_seed = jax.random.randint(kd, (learner_envs,), 0, 0x7FFFFFFF, dtype=jnp.int32) if cfg.dropout_rate > 0.0 else jnp.zeros((learner_envs,), jnp.int32)
            l_amd, l_raw_act, l_lp = sample_action_and_logp(
                actor.apply(ap, l_in, drop_seed=d_seed if cfg.dropout_rate > 0.0 else None),
                k_a, cfg.action_mode,
            )
            a_sp0, a_sp1, a_m = l_amd[:N_sp], l_amd[N_sp:2 * N_sp], l_amd[2 * N_sp:2 * N_sp + N_opp]

            opp_in_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), opp_in)
            a_opp_net = jax.vmap(lambda ps, os_, ks_: sample_action_and_logp(actor.apply(ps, os_), ks_, cfg.action_mode)[0])(
                opp_slot_params, opp_in_g, jax.random.split(k_o, G)
            ).reshape((N_opp, 4))
            kb0, kb1, kb2, kb3 = jax.random.split(k_b, 4)
            a_opp_bots = jnp.where(
                (bot_kind_opp == 0)[:, None], scripted_sniper_bot(opp_obs, kb0),
                jnp.where((bot_kind_opp == 1)[:, None], scripted_rusher_bot(opp_obs, kb1), scripted_dodger_bot(opp_obs, kb2)),
            )
            a_opp = jnp.where(use_bot_curriculum, a_opp_bots, a_opp_net)
            a_op0 = jnp.where(main_is_p0_opp[:, None], a_m, a_opp)
            a_op1 = jnp.where(main_is_p0_opp[:, None], a_opp, a_m)

            if N_anc > 0:
                a_am = l_amd[2 * N_sp + N_opp:]
                ka1, ka2, ka3 = jax.random.split(kb3, 3)
                a_ab = jnp.where(
                    (anc_kind == 0)[:, None], scripted_sniper_bot(anc_b_obs, ka1),
                    jnp.where((anc_kind == 1)[:, None], scripted_rusher_bot(anc_b_obs, ka2), scripted_dodger_bot(anc_b_obs, ka3)),
                )
                a0_all = jnp.concatenate([a_sp0, a_op0, jnp.where(main_is_p0_anc[:, None], a_am, a_ab)], axis=0)
                a1_all = jnp.concatenate([a_sp1, a_op1, jnp.where(main_is_p0_anc[:, None], a_ab, a_am)], axis=0)
            else:
                a0_all = jnp.concatenate([a_sp0, a_op0], axis=0)
                a1_all = jnp.concatenate([a_sp1, a_op1], axis=0)

            next_st, raw_rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=early_trunc_arg,
                )
            )(st, jnp.stack([a0_all, a1_all], axis=1), jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)

            shaped_rews = raw_rews
            if args.step_cost != 0.0:
                shaped_rews = shaped_rews - args.step_cost
            if args.draw_reward != 0.0:
                is_draw = (dones > 0.5) & (jnp.abs(raw_rews[:, 0]) < 0.5)
                shaped_rews = shaped_rews + jnp.where(is_draw[:, None], args.draw_reward, 0.0)

            rew_m = jnp.where(main_is_p0_opp, shaped_rews[N_sp:N_sp + N_opp, 0], shaped_rews[N_sp:N_sp + N_opp, 1])
            raw_m = jnp.where(main_is_p0_opp, raw_rews[N_sp:N_sp + N_opp, 0], raw_rews[N_sp:N_sp + N_opp, 1])
            if N_anc > 0:
                rew_am = jnp.where(main_is_p0_anc, shaped_rews[N_sp + N_opp:, 0], shaped_rews[N_sp + N_opp:, 1])
                raw_am = jnp.where(main_is_p0_anc, raw_rews[N_sp + N_opp:, 0], raw_rews[N_sp + N_opp:, 1])
                l_rew = jnp.concatenate([shaped_rews[:N_sp, 0], shaped_rews[:N_sp, 1], rew_m, rew_am], axis=0)
                l_raw_rew = jnp.concatenate([raw_rews[:N_sp, 0], raw_rews[:N_sp, 1], raw_m, raw_am], axis=0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:N_sp + N_opp], dones[N_sp + N_opp:]], axis=0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:N_sp + N_opp], tf[N_sp + N_opp:]], axis=0)
            else:
                l_rew = jnp.concatenate([shaped_rews[:N_sp, 0], shaped_rews[:N_sp, 1], rew_m], axis=0)
                l_raw_rew = jnp.concatenate([raw_rews[:N_sp, 0], raw_rews[:N_sp, 1], raw_m], axis=0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:]], axis=0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:]], axis=0)

            op_done = dones[N_sp:N_sp + N_opp].reshape((G, N_g)) > 0.5
            op_r = raw_m.reshape((G, N_g))
            sw = jnp.sum(op_done & (op_r > 0.5), axis=1)
            sl = jnp.sum(op_done & (op_r < -0.5), axis=1)
            sd = jnp.sum(op_done & (jnp.abs(op_r) <= 0.5), axis=1)
            sp_done = dones[:N_sp] > 0.5
            sp_d = jnp.sum(sp_done & (jnp.abs(raw_rews[:N_sp, 0]) <= 0.5))
            sp_tot = jnp.sum(sp_done)
            return (next_st, key), (l_in, l_opp_in, l_tf, d_seed, l_raw_act, l_lp, l_rew, l_raw_rew, l_done, sw, sd, sl, sp_d, sp_tot)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, opp_in_b, tf_b, dseed_b, act_b, lp_b, rew_b, raw_rew_b, done_b, sw_b, sd_b, sl_b, spd_b, spt_b = traj

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        pick_op = lambda a, b: jnp.where(main_is_p0_opp.reshape((N_opp,) + (1,) * (a.ndim - 1)), a, b)
        lo_m = jax.tree.map(pick_op, jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], lo0), jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], lo1))
        lo_o = jax.tree.map(pick_op, jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], lo1), jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], lo0))
        if N_anc > 0:
            pick_an = lambda a, b: jnp.where(main_is_p0_anc.reshape((N_anc,) + (1,) * (a.ndim - 1)), a, b)
            lo_am = jax.tree.map(pick_an, jax.tree.map(lambda x: x[N_sp + N_opp:], lo0), jax.tree.map(lambda x: x[N_sp + N_opp:], lo1))
            lo_ab = jax.tree.map(pick_an, jax.tree.map(lambda x: x[N_sp + N_opp:], lo1), jax.tree.map(lambda x: x[N_sp + N_opp:], lo0))
            last_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0),
                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m, lo_am)
            last_opp_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0),
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o, lo_ab) if need_opp_obs else None
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:N_sp + N_opp], ltf[N_sp + N_opp:]], axis=0)
        else:
            last_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0),
                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m)
            last_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0),
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o) if need_opp_obs else None
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:]], axis=0)

        last_in = extract_obs_features(last_raw, cfg)
        if need_full_opp:
            last_opp_in = extract_obs_features(last_opp_raw, cfg)
        elif use_dual_concat:
            last_opp_in = extract_obs_features(last_opp_raw, cfg).s_feat
        else:
            last_opp_in = None

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp_in = jax.tree.map(flat, opp_in_b) if need_opp_obs else None
        f_tf, f_dseed, f_act, f_lp = flat(tf_b), flat(dseed_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(oid_l[None, :], (T, learner_envs)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp_in) if need_opp_obs else jnp.zeros((num_mbs,), jnp.int32)
        _, c_out = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1] if need_opp_obs else None, time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        last_out = critic.apply(cp, last_in, last_opp_in, time_frac=last_l_tf, self_id=sid_l, opp_id=oid_l)

        if use_simplex:
            probs_b = c_out.reshape((T, learner_envs, 4))
            ret_p_b = simplex4_td_lambda(raw_rew_b, done_b, probs_b, last_out, args.gamma, args.gae_lambda)
            w_m = simplex4_reward_weights(args.draw_reward, args.step_cost, args.gamma)
            val_b = jnp.einsum("tbk,k->tb", probs_b, w_m)
            ret_b = jnp.einsum("tbk,k->tb", ret_p_b, w_m)
            adv_b = ret_b - val_b
            f_target = flat(ret_p_b)
        else:
            val_b = c_out.reshape((T, learner_envs))
            def gae_fn(carry, inp):
                gae, nv = carry; r, v, d = inp; nd = 1.0 - d
                gae = (r + args.gamma * nv * nd - v) + args.gamma * args.gae_lambda * nd * gae
                return (gae, v), gae
            _, adv_b = jax.lax.scan(gae_fn, (jnp.zeros_like(last_out), last_out), (rew_b, val_b, done_b), reverse=True)
            ret_b = adv_b + val_b
            f_target = flat(ret_b)

        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
        f_adv = flat(adv_n)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (
                jax.tree.map(shuf, f_in),
                jax.tree.map(shuf, f_opp_in) if need_opp_obs else jnp.zeros((num_mbs,), jnp.int32),
                shuf(f_tf), shuf(f_dseed), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_target),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, mdseed, moid, ma, mlp, madv, mtarg = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(
                        actor.apply(p, mi, drop_seed=mdseed if cfg.dropout_rate > 0.0 else None),
                        ma, cfg.action_mode,
                    )
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent), jnp.mean((r - 1.0) - (nlp - mlp)))
                def cl(p):
                    if use_simplex:
                        lg = critic.apply(p, mi, mopp if need_opp_obs else None, time_frac=mtf, self_id=sid_mb, opp_id=moid, return_logits=True)
                        vl = simplex4_cross_entropy_loss(lg, mtarg)
                    else:
                        vl = 0.5 * jnp.mean((critic.apply(p, mi, mopp if need_opp_obs else None, time_frac=mtf, self_id=sid_mb, opp_id=moid) - mtarg) ** 2)
                    return vl, vl
                (_, (pgl, entm, klm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ua, oa3 = tx_a.update(ga, oa3, ap3)
                uc, oc3 = tx_c.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), (pgl, vfl, entm, klm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm, klm = [jnp.mean(x) for x in ep_st]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        return ap, cp, oa, oc, states, {
            "pg_loss": pgl, "vf_loss": vfl, "entropy": entm, "approx_kl": klm, "explained_var": ev,
            "slot_w": jnp.sum(sw_b, 0), "slot_d": jnp.sum(sd_b, 0), "slot_l": jnp.sum(sl_b, 0),
            "sp_d": jnp.sum(spd_b), "sp_t": jnp.sum(spt_b),
        }

    benchmarks = load_all_heldout_benchmarks()
    np_rng = np.random.default_rng(args.seed + 101)
    slot_pool_idx = np.zeros(G, dtype=np.int32)
    step_gap = max(args.switch_every // max(G, 1), 1)
    t_start = time.time()

    def pick_pfsp(k: int) -> int:
        w, d, l = pool_w[:k], pool_d[:k], pool_l[:k]
        if args.pfsp_mode == "legacy_win_only":
            raw_tot = np.maximum(w + d + l, 1.0)
            opp_wr = np.where((w + d + l) > 0, l / raw_tot, 1.0 / 3.0)
            wt = opp_wr ** 2
            p = (wt / wt.sum()) if wt.sum() > 0 else (np.ones(k) / k)
            return int(np_rng.choice(k, p=p))
        tot = w + d + l + 2.0
        sc = (w + 0.5 * d + 1.0) / tot
        lr_ = (l + 1.0) / tot
        wh = ((1.0 - sc) ** 2 + 0.02) if args.pfsp_mode == "draw_aware" else (lr_ ** 2 + 0.02)
        wh /= wh.sum()
        wv = sc * (1.0 - sc) + 0.02
        wv /= wv.sum()
        p = 0.60 * wh + 0.20 * wv + 0.20 / k
        p /= p.sum()
        return int(np_rng.choice(k, p=p))

    print(f"[CI-PPO] {args.run_id}: {args.total_env_steps/1e6:.1f}M steps ({num_updates} upd) | "
          f"N={N}(sp={N_sp},opp={N_opp},anc={N_anc}) T={T} mb={mb_size} lam={args.gae_lambda} "
          f"crit={cfg.critic_mode}:{cfg.critic_head} ro={args.random_orbit_prob}", flush=True)

    for upd in range(1, num_updates + 1):
        frac = min(1.0, (upd - 1) / max(num_updates - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, jnp.float32)
        use_bots = jnp.bool_(upd <= sp_curr_updates)

        if not bool(use_bots) and pool_count > 1:
            sw_mask = np.zeros(G, dtype=bool)
            for g in range(G):
                if (upd % args.switch_every) == (g * step_gap) % args.switch_every:
                    ni = (pool_count - 1) if g == G - 1 else pick_pfsp(pool_count)
                    if ni != slot_pool_idx[g]:
                        slot_pool_idx[g] = ni
                        sw_mask[g] = True
            if sw_mask.any():
                rng, kr = jax.random.split(rng)
                states = reset_slot_envs(states, jnp.asarray(sw_mask), kr)

        rng, ku = jax.random.split(rng)
        actor_params, critic_params, opt_a, opt_c, states, met = update_step(
            actor_params, critic_params, opt_a, opt_c, pool_buf, jnp.asarray(slot_pool_idx, jnp.int32),
            states, ku, cur_ent, use_bots,
        )

        if not bool(use_bots):
            sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
            for g in range(G):
                si = int(slot_pool_idx[g])
                pool_w[si] = pool_w[si] * 0.99 + float(sw[g])
                pool_d[si] = pool_d[si] * 0.99 + float(sd[g])
                pool_l[si] = pool_l[si] * 0.99 + float(sl[g])

            if upd % args.snapshot_every == 0:
                if pool_count < max_pool:
                    sl_idx = pool_count
                    pool_count += 1
                else:
                    tot = pool_w + pool_d + pool_l + 1.0
                    scs = (pool_w + 0.5 * pool_d + 0.5) / tot
                    sl_idx = int(np.argmax(scs))
                pool_buf = update_pool_slot(pool_buf, actor_params, sl_idx)
                critic_params = init_critic_id_row(critic_params, target_id=sl_idx + 1, source_id=0)
                pool_w[sl_idx] = pool_d[sl_idx] = pool_l[sl_idx] = 0.0

        env_steps = upd * N * T
        if upd % args.log_every == 0 or upd == 1 or upd == num_updates:
            elapsed = time.time() - t_start
            sps = env_steps / max(elapsed, 1e-6)
            rec: Dict[str, Any] = {
                "upd": upd, "env_steps": env_steps, "elapsed_sec": round(elapsed, 1), "env_sps": round(sps, 0),
                "vf_loss": round(float(met["vf_loss"]), 4), "entropy": round(float(met["entropy"]), 3),
                "approx_kl": round(float(met["approx_kl"]), 5), "ev": round(float(met["explained_var"]), 3),
                "sp_dr": round(float(met["sp_d"]) / max(float(met["sp_t"]), 1.0), 3), "pool": pool_count,
            }
            if upd % args.eval_every == 0 or upd == num_updates:
                rec.update(evaluate_heldout(actor_params, cfg, benchmarks, n_games=args.eval_games, seed=upd * 13))
                save_checkpoint(run_dir / "latest.pkl", actor_params, critic_params, cfg, rec)
            with metrics_path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            msg = (f"[{args.run_id} u={upd:4d}/{num_updates}] {env_steps/1e6:5.1f}M | {elapsed/60:4.1f}m | "
                   f"{sps:>7,.0f} sps | ev={rec['ev']:.2f} ent={rec['entropy']:.2f} kl={rec['approx_kl']:.4f} "
                   f"vf={rec['vf_loss']:.3f} sp_dr={rec['sp_dr']:.2f} p={pool_count}")
            if "pfsp_c" in rec:
                msg += (f" | HO(ro) pfsp={rec['pfsp_c']:.2f}/{rec['pfsp_r']:.2f} "
                        f"nx0={rec.get('neon_apex0_c',0):.2f}/{rec.get('neon_apex0_r',0):.2f} "
                        f"um1={rec.get('unified_main1_c',0):.2f}/{rec.get('unified_main1_r',0):.2f} "
                        f"cb={rec.get('carbon_final_agent_apex_c',0):.2f}/{rec.get('carbon_final_agent_apex_r',0):.2f}")
            print(msg, flush=True)

    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, cfg, {"env_steps": num_updates * N * T})
    print(f"[CI-PPO] COMPLETE {args.run_id} in {(time.time()-t_start)/60:.1f}m!", flush=True)


if __name__ == "__main__":
    main()
