#!/usr/bin/env python3
"""
High-Throughput TPU PPO + PFSP Bootstrap & Controlled Ablation Trainer (`carbon_sw`).
Supports:
  - Full zero-loss L=14 (`compact_missiles=0`) or compacted missile tokens
  - Configurable `hs_reentry_fix`, `num_layers` (2/3), `d_model`, `ff_type` (`gelu`/`swiglu`), `cross_readout`
  - Privileged Critic modes: `single_pass`, `dual_concat` (1-pass full symmetric info!), `antisym`
  - Clipped Huber/L2 value loss (`--vf-clip`) & separate critic LR multiplier
  - Optional 100%-scratch Stage-0 Bot Sparring Warmup (`--sp-curriculum-steps`) before 1v1 self-play/PFSP
  - Live `HeartbeatWriter` telemetry + strictly held-out zero-leakage benchmark monitoring.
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
sys.path.insert(0, "/content/rllib_sw")

import jax
import jax.numpy as jnp
import numpy as np
import optax

from carbon_sw.env import (
    DEFAULT_MAX_TIME,
    auto_reset_step_1v1,
    get_both_obs,
    reset_1v1,
    scripted_dodger_bot,
    scripted_rusher_bot,
    scripted_sniper_bot,
)
from carbon_sw.eval_tpu import (
    PolicyAgent,
    eval_head_to_head,
    load_all_heldout_benchmarks,
    make_carbon_agent,
)
from carbon_sw.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    init_critic_id_row,
    sample_action_and_logp,
)
from carbon_sw.monitor.heartbeat_writer import HeartbeatWriter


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


def evaluate_heldout(actor_params, cfg: ArchConfig, benchmarks: Dict[str, PolicyAgent], n_games: int = 256, seed: int = 777) -> Dict[str, float]:
    cand = make_carbon_agent("cand", actor_params, cfg, greedy=False)
    out = {}
    for bname, bag in benchmarks.items():
        rc = eval_head_to_head(cand, bag, n_games=n_games, random_orbit_prob=0.0, seed=seed)
        out[f"{bname}_c"] = round(rc["score"], 4)
        if bname in ("pfsp", "claude_final", "neon_apex0", "neon_apex1", "unified_main1"):
            rr = eval_head_to_head(cand, bag, n_games=n_games, random_orbit_prob=1.0, seed=seed + 13)
            out[f"{bname}_r"] = round(rr["score"], 4)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--phase", default="P1_ablation")
    ap.add_argument("--out-dir", default="/content/rllib_sw/carbon_sw/runs")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total-env-steps", type=int, default=80_000_000)
    ap.add_argument("--sp-curriculum-steps", type=int, default=0, help="Optional initial steps against 3 scripted bots from scratch")
    ap.add_argument("--num-envs", type=int, default=1024)
    ap.add_argument("--sp-envs", type=int, default=512)
    ap.add_argument("--anchor-envs", type=int, default=0)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--num-slots", type=int, default=8)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lr-min-ratio", type=float, default=0.15)
    ap.add_argument("--critic-lr-mult", type=float, default=1.0)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-param", type=float, default=0.2)
    ap.add_argument("--vf-clip", type=float, default=0.0, help="0=unclipped MSE; >0=PPO value clipping")
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.004)
    ap.add_argument("--ent-coef-end", type=float, default=0.0008)
    # Env & PFSP
    ap.add_argument("--random-orbit-prob", type=float, default=0.60)
    ap.add_argument("--asym-res-prob", type=float, default=0.15)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--ep-consistent-opps", action="store_true", default=True)
    ap.add_argument("--no-ep-consistent-opps", dest="ep_consistent_opps", action="store_false")
    ap.add_argument("--switch-every", type=int, default=32)
    ap.add_argument("--init-id-row", action="store_true", default=True)
    ap.add_argument("--pfsp-mode", choices=["draw_aware", "win_only", "hybrid"], default="hybrid")
    ap.add_argument("--snapshot-every", type=int, default=20)
    ap.add_argument("--max-pool-size", type=int, default=64)
    # Architecture
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=512)
    ap.add_argument("--ff-type", choices=["gelu", "swiglu"], default="gelu")
    ap.add_argument("--cross-readout", action="store_true", default=False)
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--critic-mode", choices=["single_pass", "dual_concat", "antisym"], default="single_pass")
    ap.add_argument("--critic-layers", type=int, default=1)
    ap.add_argument("--critic-ff-dim", type=int, default=256)
    ap.add_argument("--compact-missiles", type=int, default=0)
    ap.add_argument("--hs-reentry-fix", action="store_true", default=False)
    # Logging / Eval
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--eval-every", type=int, default=300)
    ap.add_argument("--eval-games", type=int, default=256)
    args = ap.parse_args()

    cfg = ArchConfig(
        action_mode="joint24",
        use_physics_features=True,
        hs_reentry_fix=args.hs_reentry_fix,
        compact_missiles=args.compact_missiles,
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
        max_opponents=160,
        use_opp_id=True,
        compute_bf16=True,
        attn_impl="vpu",
    )

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "arch_cfg": dataclasses.asdict(cfg)}, indent=2))
    hb = HeartbeatWriter(run_dir, args.run_id, args.phase, target_steps=args.total_env_steps)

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

    actor = SpaceWarActor(cfg)
    critic = SpaceWarCritic(cfg)
    rng = jax.random.PRNGKey(args.seed)
    ka, kc, ke, rng = jax.random.split(rng, 4)
    st0 = reset_1v1(ke, 0.0)
    o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    actor_params = actor.init(ka, o0)
    need_opp_obs = cfg.critic_mode in ("antisym", "dual_concat")
    critic_params = critic.init(
        kc, o0, o1 if need_opp_obs else None,
        time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32),
    )
    n_actor_params = sum(x.size for x in jax.tree.leaves(actor_params))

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
    bot_kind_opp = jnp.arange(N_opp) % 3  # 0=sniper, 1=rusher, 2=dodger for optional sp_curriculum_steps
    if N_anc > 0:
        half_a = N_anc // 2
        main_is_p0_anc = jnp.concatenate([jnp.ones(half_a, jnp.bool_), jnp.zeros(N_anc - half_a, jnp.bool_)])
        anc_kind = jnp.arange(N_anc) % 3
    else:
        main_is_p0_anc = anc_kind = None

    use_antisym = (cfg.critic_mode == "antisym")
    use_dual_concat = (cfg.critic_mode == "dual_concat")
    sid_mb = jnp.zeros((mb_size,), dtype=jnp.int32)
    sid_l = jnp.zeros((learner_envs,), dtype=jnp.int32)
    anc_id_val = max_pool + 4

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
            k_a, k_o, k_b, ks, key = jax.random.split(key, 5)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)

            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            op_o0 = jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:N_sp + N_opp], obs1)
            pick_op = lambda a, b: jnp.where(main_is_p0_opp.reshape((N_opp,) + (1,) * (a.ndim - 1)), a, b)
            main_obs = jax.tree.map(pick_op, op_o0, op_o1)
            opp_obs = jax.tree.map(pick_op, op_o1, op_o0)

            if N_anc > 0:
                an_o0 = jax.tree.map(lambda x: x[N_sp + N_opp:], obs0)
                an_o1 = jax.tree.map(lambda x: x[N_sp + N_opp:], obs1)
                pick_an = lambda a, b: jnp.where(main_is_p0_anc.reshape((N_anc,) + (1,) * (a.ndim - 1)), a, b)
                anc_m_obs = jax.tree.map(pick_an, an_o0, an_o1)
                anc_b_obs = jax.tree.map(pick_an, an_o1, an_o0)
                l_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0), sp_o0, sp_o1, main_obs, anc_m_obs)
                l_opp_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], axis=0), sp_o1, sp_o0, opp_obs, anc_b_obs) if need_opp_obs else None
            else:
                l_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o0, sp_o1, main_obs)
                l_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o1, sp_o0, opp_obs) if need_opp_obs else None

            l_in = extract_obs_features(l_raw, cfg)
            if use_antisym:
                l_opp_in = extract_obs_features(l_opp_raw, cfg)
            elif use_dual_concat:
                l_opp_in = extract_obs_features(l_opp_raw, cfg).s_feat
            else:
                l_opp_in = None

            l_logits = actor.apply(ap, l_in)
            l_amd, l_raw_act, l_lp = sample_action_and_logp(l_logits, k_a, cfg.action_mode)
            a_sp0 = l_amd[:N_sp]
            a_sp1 = l_amd[N_sp:2 * N_sp]
            a_m = l_amd[2 * N_sp:2 * N_sp + N_opp]

            opp_in = extract_obs_features(opp_obs, cfg)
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
                    allow_early_ammo_trunc=(args.random_orbit_prob > 0.0),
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
            raw_rew_m = jnp.where(main_is_p0_opp, raw_rews[N_sp:N_sp + N_opp, 0], raw_rews[N_sp:N_sp + N_opp, 1])
            if N_anc > 0:
                rew_am = jnp.where(main_is_p0_anc, shaped_rews[N_sp + N_opp:, 0], shaped_rews[N_sp + N_opp:, 1])
                l_rew = jnp.concatenate([shaped_rews[:N_sp, 0], shaped_rews[:N_sp, 1], rew_m, rew_am], axis=0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:N_sp + N_opp], dones[N_sp + N_opp:]], axis=0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:N_sp + N_opp], tf[N_sp + N_opp:]], axis=0)
            else:
                l_rew = jnp.concatenate([shaped_rews[:N_sp, 0], shaped_rews[:N_sp, 1], rew_m], axis=0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:]], axis=0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:]], axis=0)

            op_done = dones[N_sp:N_sp + N_opp].reshape((G, N_g)) > 0.5
            op_r = raw_rew_m.reshape((G, N_g))
            sw = jnp.sum(op_done & (op_r > 0.5), axis=1)
            sl = jnp.sum(op_done & (op_r < -0.5), axis=1)
            sd = jnp.sum(op_done & (jnp.abs(op_r) <= 0.5), axis=1)
            sp_done = dones[:N_sp] > 0.5
            sp_d = jnp.sum(sp_done & (jnp.abs(raw_rews[:N_sp, 0]) <= 0.5))
            sp_tot = jnp.sum(sp_done)
            return (next_st, key), (l_in, l_opp_in, l_tf, l_raw_act, l_lp, l_rew, l_done, sw, sd, sl, sp_d, sp_tot)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, opp_in_b, tf_b, act_b, lp_b, rew_b, done_b, sw_b, sd_b, sl_b, spd_b, spt_b = traj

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
        if use_antisym:
            last_opp_in = extract_obs_features(last_opp_raw, cfg)
        elif use_dual_concat:
            last_opp_in = extract_obs_features(last_opp_raw, cfg).s_feat
        else:
            last_opp_in = None

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp_in = jax.tree.map(flat, opp_in_b) if need_opp_obs else None
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(oid_l[None, :], (T, learner_envs)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp_in) if need_opp_obs else jnp.zeros((num_mbs,), jnp.int32)
        c_tf = f_tf.reshape((num_mbs, mb_size))
        c_oid = f_oid.reshape((num_mbs, mb_size))
        _, c_val = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1] if need_opp_obs else None, time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, c_tf, c_oid),
        )
        val_b = c_val.reshape((T, learner_envs))
        f_old_val = c_val.reshape((batch_size,))
        last_val = critic.apply(cp, last_in, last_opp_in, time_frac=last_l_tf, self_id=sid_l, opp_id=oid_l)

        def gae_fn(carry, inp):
            gae, nv = carry
            r, v, d = inp
            nd = 1.0 - d
            gae = (r + args.gamma * nv * nd - v) + args.gamma * args.gae_lambda * nd * gae
            return (gae, v), gae
        _, adv_b = jax.lax.scan(gae_fn, (jnp.zeros_like(last_val), last_val), (rew_b, val_b, done_b), reverse=True)
        ret_b = adv_b + val_b
        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
        f_adv, f_ret = flat(adv_n), flat(ret_b)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (
                jax.tree.map(shuf, f_in),
                jax.tree.map(shuf, f_opp_in) if need_opp_obs else jnp.zeros((num_mbs,), jnp.int32),
                shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret), shuf(f_old_val),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, moid, ma, mlp, madv, mret, mov = mb
                def al(p):
                    lg = actor.apply(p, mi)
                    nlp, ent = action_logp_and_entropy(lg, ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    ent_m = jnp.mean(ent)
                    kl = jnp.mean((r - 1.0) - (nlp - mlp))
                    cf = jnp.mean((jnp.abs(r - 1.0) > args.clip_param).astype(jnp.float32))
                    return pg - ent_coef * ent_m, (pg, ent_m, kl, cf)
                def cl(p):
                    v = critic.apply(p, mi, mopp if need_opp_obs else None, time_frac=mtf, self_id=sid_mb, opp_id=moid)
                    if args.vf_clip > 0.0:
                        v_clipped = mov + jnp.clip(v - mov, -args.vf_clip, args.vf_clip)
                        vl = 0.5 * jnp.mean(jnp.maximum((v - mret) ** 2, (v_clipped - mret) ** 2))
                    else:
                        vl = 0.5 * jnp.mean((v - mret) ** 2)
                    return vl, vl
                (_, (pgl, entm, klm, cfm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ua, oa3 = tx_a.update(ga, oa3, ap3)
                uc, oc3 = tx_c.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), (pgl, vfl, entm, klm, cfm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm, klm, cfm = [jnp.mean(x) for x in ep_st]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        return ap, cp, oa, oc, states, {
            "pg_loss": pgl, "vf_loss": vfl, "entropy": entm, "approx_kl": klm, "clip_frac": cfm,
            "explained_var": ev,
            "slot_w": jnp.sum(sw_b, axis=0), "slot_d": jnp.sum(sd_b, axis=0), "slot_l": jnp.sum(sl_b, axis=0),
            "sp_d": jnp.sum(spd_b), "sp_tot": jnp.sum(spt_b),
        }

    def pfsp_probs(K: int) -> np.ndarray:
        if K == 1:
            return np.array([1.0])
        w = pool_w[:K]; d = pool_d[:K]; l = pool_l[:K]
        tot = w + d + l + 2.0
        score = (w + 0.5 * d + 1.0) / tot
        loss_r = (l + 1.0) / tot
        if args.pfsp_mode == "draw_aware":
            wh = (1.0 - score) ** 2 + 0.02
            wv = score * (1.0 - score) + 0.02
            p = 0.70 * (wh / wh.sum()) + 0.20 * (wv / wv.sum()) + 0.10 / K
        elif args.pfsp_mode == "win_only":
            wh = loss_r ** 2 + 0.02
            p = 0.80 * (wh / wh.sum()) + 0.20 / K
        else:
            wh = loss_r ** 2 + 0.02
            wv = score * (1.0 - score) + 0.02
            p = 0.55 * (wh / wh.sum()) + 0.25 * (wv / wv.sum()) + 0.20 / K
        return p / p.sum()

    np_rng = np.random.default_rng(args.seed + 99)
    slot_pool_idx = np.zeros(G, dtype=np.int32)
    benchmarks = load_all_heldout_benchmarks()
    print(f"[CARBON-PPO] {args.run_id} ({n_actor_params:,} actor params): {num_updates} updates = {num_updates*N*T:,} steps | "
          f"L={2 + (cfg.compact_missiles if cfg.compact_missiles > 0 else 12)} {cfg.num_layers}L-d{cfg.d_model}-{cfg.ff_type} "
          f"hsfix={cfg.hs_reentry_fix} cr={cfg.cross_readout} crit={cfg.critic_mode}-{cfg.critic_layers}L ep={args.ppo_epochs}", flush=True)

    t_start = time.time()
    sp_d_acc = sp_t_acc = 0.0
    pf_w_acc = pf_d_acc = pf_l_acc = 0.0

    for u in range(1, num_updates + 1):
        in_bot_curr = (u <= sp_curr_updates)
        if not in_bot_curr and args.ep_consistent_opps:
            switch_mask = np.zeros(G, dtype=bool)
            if u == sp_curr_updates + 1 and sp_curr_updates > 0:
                switch_mask[:] = True
            step_gap = max(args.switch_every // G, 1)
            if u > 1 and pool_count > 1:
                probs = pfsp_probs(pool_count)
                for g in range(G):
                    if ((u - 1) % args.switch_every) == (g * step_gap) % args.switch_every:
                        new_idx = (pool_count - 1) if (g == 0) else int(np_rng.choice(pool_count, p=probs))
                        if new_idx != slot_pool_idx[g]:
                            slot_pool_idx[g] = new_idx
                            switch_mask[g] = True
            if switch_mask.any():
                rng, kr = jax.random.split(rng)
                states = reset_slot_envs(states, jnp.asarray(switch_mask), kr)
        elif not in_bot_curr:
            probs = pfsp_probs(pool_count)
            slot_pool_idx = np_rng.choice(pool_count, size=G, replace=True, p=probs).astype(np.int32)
            slot_pool_idx[0] = pool_count - 1

        frac = min(1.0, (u - 1) / max(num_updates - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)
        rng, ku = jax.random.split(rng)
        actor_params, critic_params, opt_a, opt_c, states, m = update_step(
            actor_params, critic_params, opt_a, opt_c, pool_buf, jnp.asarray(slot_pool_idx),
            states, ku, cur_ent, jnp.asarray(in_bot_curr, jnp.bool_),
        )

        sw = np.asarray(m["slot_w"]); sd = np.asarray(m["slot_d"]); sl = np.asarray(m["slot_l"])
        if not in_bot_curr:
            pool_w[:pool_count] *= 0.99; pool_d[:pool_count] *= 0.99; pool_l[:pool_count] *= 0.99
            for g_i, p_i in enumerate(slot_pool_idx):
                pool_w[p_i] += float(sw[g_i]); pool_d[p_i] += float(sd[g_i]); pool_l[p_i] += float(sl[g_i])
        sp_d_acc += float(m["sp_d"]); sp_t_acc += float(m["sp_tot"])
        pf_w_acc += float(sw.sum()); pf_d_acc += float(sd.sum()); pf_l_acc += float(sl.sum())

        if u % args.snapshot_every == 0:
            if pool_count < max_pool:
                ins_idx = pool_count
                pool_count += 1
            else:
                sc = (pool_w[1:pool_count] + 0.5 * pool_d[1:pool_count] + 0.5) / (pool_w[1:pool_count] + pool_d[1:pool_count] + pool_l[1:pool_count] + 1.0)
                ins_idx = 1 + int(np.argmax(sc))
            pool_buf = update_pool_slot(pool_buf, actor_params, ins_idx)
            pool_w[ins_idx] = pool_d[ins_idx] = pool_l[ins_idx] = 0.0
            if args.init_id_row:
                critic_params = init_critic_id_row(critic_params, target_id=ins_idx + 1, source_id=0)

        env_steps = u * N * T
        if u == 1 or u % args.log_every == 0 or u == num_updates:
            elapsed = time.time() - t_start
            sps = env_steps / max(elapsed, 1e-6)
            pf_tot = max(pf_w_acc + pf_d_acc + pf_l_acc, 1.0)
            rec = {
                "iter": u, "env_steps": env_steps, "elapsed_sec": round(elapsed, 1), "env_sps": round(sps, 0),
                "pg_loss": round(float(m["pg_loss"]), 5), "vf_loss": round(float(m["vf_loss"]), 5),
                "entropy": round(float(m["entropy"]), 3), "approx_kl": round(float(m["approx_kl"]), 5),
                "clip_frac": round(float(m["clip_frac"]), 4), "explained_var": round(float(m["explained_var"]), 4),
                "pool": pool_count, "bot_curr": in_bot_curr,
                "pfsp_sc": round((pf_w_acc + 0.5 * pf_d_acc) / pf_tot, 4),
                "sp_dr": round(sp_d_acc / max(sp_t_acc, 1.0), 4),
            }
            sp_d_acc = sp_t_acc = pf_w_acc = pf_d_acc = pf_l_acc = 0.0
            if args.eval_every > 0 and (u % args.eval_every == 0 or u == num_updates):
                ev_res = evaluate_heldout(actor_params, cfg, benchmarks, n_games=args.eval_games, seed=777 + u)
                rec.update(ev_res)
                save_checkpoint(run_dir / f"ckpt_u{u:04d}.pkl", actor_params, critic_params, cfg, rec)
            hb.beat(rec, status="running")
            s_out = (f"[u={u:4d}/{num_updates}] {env_steps/1e6:5.1f}M | {elapsed/60:4.1f}m | {sps:>7,.0f} sps | "
                     f"ev={rec['explained_var']:.3f} ent={rec['entropy']:.2f} kl={rec['approx_kl']:.4f} sp_dr={rec['sp_dr']:.3f}")
            if "pfsp_c" in rec:
                s_out += (f" || pfsp={rec['pfsp_c']:.3f}/{rec['pfsp_r']:.3f} cl={rec.get('claude_final_c',0):.3f}/{rec.get('claude_final_r',0):.3f} "
                          f"nx0={rec.get('neon_apex0_c',0):.3f}/{rec.get('neon_apex0_r',0):.3f} "
                          f"um1={rec.get('unified_main1_c',0):.3f}/{rec.get('unified_main1_r',0):.3f}")
            print(s_out, flush=True)

    final_meta = {"env_steps": num_updates * N * T, "elapsed_sec": round(time.time() - t_start, 1), "actor_params_count": n_actor_params}
    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, cfg, final_meta)
    hb.close(final_meta, status="completed")


if __name__ == "__main__":
    main()
