#!/usr/bin/env python3
"""
Unified High-Speed AlphaStar + FastSW League Trainer for SpaceWar! on TPU v5e-1.
Synthesizes every verified discovery from both claude_branch and neon_branch:
  1. M=6 vectorized JAX physics + pre-extracted features + VPU attention + 100% on-device HBM pool
  2. Dedicated zero-waste compiled XLA step for Exploiters (0% masked-out wmask=0 compute)
  3. 2 Co-Evolving Main Agents + 3 Complementary Exploiters:
       - exp_persist (persistent co-evolving rival, claude_branch X4)
       - exp_reset   (periodic-reset main exploiter, claude_branch X5 + neon_branch main_exp)
       - exp_league  (full-league blind-spot hunter, neon_branch league_exp)
  4. Dedicated opponent shares for Mains:
       - Self-Play (both sides train -> 2x samples)
       - Dedicated Exploiter share (live + snapshot exploiters via PFSP, claude_branch --p-exploit)
       - Dedicated Basic/Anchor forgetting guard (bot_sniper/bot_rusher + early seeds, claude_branch --p-basic)
       - Main League mixture: Hybrid PFSP + Exact PSRO/Nash Meta-Weights + Live Other Main
  5. Episode-consistent staggered opponent switching + Critic opp_id row inheritance (claude_branch)
  6. Maintained entropy floor (neon_branch Phase 3D anti-Classic-overfitting fix)
  7. Fast ONE-COMPILE batched multi-pair Nash-PSRO tournament solver (~3s per round-robin)
  8. Strict zero-leakage selection (held-out benchmarks monitored only, never used for training/selection).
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

sys.path.insert(0, "/content/rllib_sw")
from unified_sw.env import (
    DEFAULT_MAX_TIME,
    auto_reset_step_1v1,
    get_both_obs,
    reset_1v1,
    scripted_rusher_bot,
    scripted_sniper_bot,
)
from unified_sw.eval_tpu import (
    compute_bradley_terry,
    compute_nash_meta,
    eval_head_to_head,
    eval_round_robin_same_arch_fast,
    make_unified_agent,
)
from unified_sw.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    init_critic_id_row,
    sample_action_and_logp,
)
from unified_sw.train_ppo import evaluate_heldout, load_benchmarks, save_checkpoint


class Learner:
    def __init__(self, name: str, role: str, actor_params, critic_params, opt_a, opt_c, states, slot_pool_idx, self_id: int):
        self.name = name
        self.role = role
        self.actor_params = actor_params
        self.critic_params = critic_params
        self.opt_a = opt_a
        self.opt_c = opt_c
        self.states = states
        self.slot_pool_idx = slot_pool_idx  # np.ndarray (G,) int32
        self.self_id = self_id
        self.rounds_since_reset = 0
        self.steps = 0


def build_main_update_fn(cfg: ArchConfig, args, tx_a, tx_c):
    """Compiled zero-transfer PPO update for Main Agents (Self-Play + G opponent slots + scripted anchors)."""
    actor = SpaceWarActor(cfg)
    critic = SpaceWarCritic(cfg)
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

    half_g = N_g // 2
    main_is_p0_opp = jnp.tile(jnp.concatenate([jnp.ones(half_g, jnp.bool_), jnp.zeros(N_g - half_g, jnp.bool_)]), G)
    if N_anc > 0:
        half_a = N_anc // 2
        main_is_p0_anc = jnp.concatenate([jnp.ones(half_a, jnp.bool_), jnp.zeros(N_anc - half_a, jnp.bool_)])
        anc_is_sniper = jnp.tile(jnp.array([True, False], jnp.bool_), N_anc // 2)
    else:
        main_is_p0_anc = anc_is_sniper = None

    anc_id_val = args.max_pool_size + 6
    use_antisym = (cfg.critic_mode == "antisym")

    @jax.jit
    def reset_slots(states, slot_mask, rng):
        env_mask = jnp.concatenate([
            jnp.zeros((N_sp,), jnp.bool_),
            jnp.repeat(slot_mask, N_g),
            jnp.zeros((N_anc,), jnp.bool_),
        ], axis=0)
        fresh = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, args.asym_res_prob))(jax.random.split(rng, N))
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update_step(ap, cp, oa, oc, opp_slot_params, opp_slot_ids, self_id_scalar, states, rng, ent_coef):
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        sid_l = jnp.full((learner_envs,), self_id_scalar, dtype=jnp.int32)
        sid_mb = jnp.full((mb_size,), self_id_scalar, dtype=jnp.int32)
        if N_anc > 0:
            anc_ids = jnp.where(anc_is_sniper, anc_id_val, anc_id_val + 1).astype(jnp.int32)
            oid_l = jnp.concatenate([jnp.full((2 * N_sp,), self_id_scalar, jnp.int32), opp_env_ids, anc_ids], 0)
        else:
            oid_l = jnp.concatenate([jnp.full((2 * N_sp,), self_id_scalar, jnp.int32), opp_env_ids], 0)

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
                l_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], 0), sp_o0, sp_o1, main_obs, anc_m_obs)
                l_opp_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], 0), sp_o1, sp_o0, opp_obs, anc_b_obs) if use_antisym else None
            else:
                l_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0), sp_o0, sp_o1, main_obs)
                l_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0), sp_o1, sp_o0, opp_obs) if use_antisym else None

            l_in = extract_obs_features(l_raw, cfg)
            l_opp_in = extract_obs_features(l_opp_raw, cfg) if use_antisym else None
            l_amd, l_raw_act, l_lp = sample_action_and_logp(actor.apply(ap, l_in), k_a, cfg.action_mode)
            a_sp0, a_sp1, a_m = l_amd[:N_sp], l_amd[N_sp:2 * N_sp], l_amd[2 * N_sp:2 * N_sp + N_opp]

            opp_in_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), extract_obs_features(opp_obs, cfg))
            a_opp = jax.vmap(lambda ps, os_, ks_: sample_action_and_logp(actor.apply(ps, os_), ks_, cfg.action_mode)[0])(
                opp_slot_params, opp_in_g, jax.random.split(k_o, G)
            ).reshape((N_opp, 4))
            a_op0 = jnp.where(main_is_p0_opp[:, None], a_m, a_opp)
            a_op1 = jnp.where(main_is_p0_opp[:, None], a_opp, a_m)

            if N_anc > 0:
                a_am = l_amd[2 * N_sp + N_opp:]
                kb1, kb2 = jax.random.split(k_b)
                a_ab = jnp.where(anc_is_sniper[:, None], scripted_sniper_bot(anc_b_obs, kb1), scripted_rusher_bot(anc_b_obs, kb2))
                a0_all = jnp.concatenate([a_sp0, a_op0, jnp.where(main_is_p0_anc[:, None], a_am, a_ab)], 0)
                a1_all = jnp.concatenate([a_sp1, a_op1, jnp.where(main_is_p0_anc[:, None], a_ab, a_am)], 0)
            else:
                a0_all = jnp.concatenate([a_sp0, a_op0], 0)
                a1_all = jnp.concatenate([a_sp1, a_op1], 0)

            next_st, raw_r, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=True,
                )
            )(st, jnp.stack([a0_all, a1_all], 1), jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)

            sh_r = raw_r
            if args.step_cost != 0.0:
                sh_r = sh_r - args.step_cost
            if args.draw_reward != 0.0:
                sh_r = sh_r + jnp.where(((dones > 0.5) & (jnp.abs(raw_r[:, 0]) < 0.5))[:, None], args.draw_reward, 0.0)

            rew_m = jnp.where(main_is_p0_opp, sh_r[N_sp:N_sp + N_opp, 0], sh_r[N_sp:N_sp + N_opp, 1])
            raw_m = jnp.where(main_is_p0_opp, raw_r[N_sp:N_sp + N_opp, 0], raw_r[N_sp:N_sp + N_opp, 1])
            if N_anc > 0:
                rew_am = jnp.where(main_is_p0_anc, sh_r[N_sp + N_opp:, 0], sh_r[N_sp + N_opp:, 1])
                l_rew = jnp.concatenate([sh_r[:N_sp, 0], sh_r[:N_sp, 1], rew_m, rew_am], 0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:N_sp + N_opp], dones[N_sp + N_opp:]], 0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:N_sp + N_opp], tf[N_sp + N_opp:]], 0)
            else:
                l_rew = jnp.concatenate([sh_r[:N_sp, 0], sh_r[:N_sp, 1], rew_m], 0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:]], 0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:]], 0)

            op_done = dones[N_sp:N_sp + N_opp].reshape((G, N_g)) > 0.5
            op_r = raw_m.reshape((G, N_g))
            sw = jnp.sum(op_done & (op_r > 0.5), axis=1)
            sl = jnp.sum(op_done & (op_r < -0.5), axis=1)
            sd = jnp.sum(op_done & (jnp.abs(op_r) <= 0.5), axis=1)
            sp_done = dones[:N_sp] > 0.5
            sp_d = jnp.sum(sp_done & (jnp.abs(raw_r[:N_sp, 0]) <= 0.5))
            sp_t = jnp.sum(sp_done)
            return (next_st, key), (l_in, l_opp_in, l_tf, l_raw_act, l_lp, l_rew, l_done, sw, sd, sl, sp_d, sp_t)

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
            last_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], 0),
                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m, lo_am)
            last_opp_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], 0),
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o, lo_ab) if use_antisym else None
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:N_sp + N_opp], ltf[N_sp + N_opp:]], 0)
        else:
            last_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0),
                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m)
            last_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0),
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o) if use_antisym else None
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:]], 0)

        last_in = extract_obs_features(last_raw, cfg)
        last_opp_in = extract_obs_features(last_opp_raw, cfg) if use_antisym else None

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp_in = jax.tree.map(flat, opp_in_b) if use_antisym else None
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(oid_l[None, :], (T, learner_envs)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp_in) if use_antisym else jnp.zeros((num_mbs,), jnp.int32)
        _, c_val = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1] if use_antisym else None, time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        val_b = c_val.reshape((T, learner_envs))
        last_val = critic.apply(cp, last_in, last_opp_in, time_frac=last_l_tf, self_id=sid_l, opp_id=oid_l)

        def gae_fn(carry, inp):
            gae, nv = carry; r, v, d = inp; nd = 1.0 - d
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
                jax.tree.map(shuf, f_opp_in) if use_antisym else jnp.zeros((num_mbs,), jnp.int32),
                shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, moid, ma, mlp, madv, mret = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(actor.apply(p, mi), ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent), jnp.mean((r - 1.0) - (nlp - mlp)))
                def cl(p):
                    vl = 0.5 * jnp.mean((critic.apply(p, mi, mopp if use_antisym else None, time_frac=mtf, self_id=sid_mb, opp_id=moid) - mret) ** 2)
                    return vl, vl
                (_, (pgl, entm, klm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ua, oa3 = tx_a.update(ga, oa3, ap3); uc, oc3 = tx_c.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), (pgl, vfl, entm, klm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm, klm = [jnp.mean(x) for x in ep_st]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        return ap, cp, oa, oc, states, {
            "entropy": entm, "approx_kl": klm, "explained_var": ev,
            "slot_w": jnp.sum(sw_b, 0), "slot_d": jnp.sum(sd_b, 0), "slot_l": jnp.sum(sl_b, 0),
            "sp_d": jnp.sum(spd_b), "sp_t": jnp.sum(spt_b),
        }

    return update_step, reset_slots


def build_exploiter_update_fn(cfg: ArchConfig, args, tx_a, tx_c):
    """ZERO-WASTE dedicated compiled update for Exploiters (100% of N_exp envs are learner trajectories!)."""
    actor = SpaceWarActor(cfg)
    critic = SpaceWarCritic(cfg)
    N = args.exp_num_envs
    G = args.exp_num_slots
    assert N % G == 0
    N_g = N // G
    T = args.rollout_steps
    batch_size = T * N
    mb_size = args.exp_minibatch_size
    assert batch_size % mb_size == 0
    num_mbs = batch_size // mb_size

    half_g = N_g // 2
    exp_is_p0 = jnp.tile(jnp.concatenate([jnp.ones(half_g, jnp.bool_), jnp.zeros(N_g - half_g, jnp.bool_)]), G)
    use_antisym = (cfg.critic_mode == "antisym")

    @jax.jit
    def reset_exp_slots(states, slot_mask, rng):
        env_mask = jnp.repeat(slot_mask, N_g)
        fresh = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, args.asym_res_prob))(jax.random.split(rng, N))
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update_exp_step(ap, cp, oa, oc, opp_slot_params, opp_slot_ids, self_id_scalar, states, rng, ent_coef):
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        sid_n = jnp.full((N,), self_id_scalar, jnp.int32)
        sid_mb = jnp.full((mb_size,), self_id_scalar, jnp.int32)
        pick = lambda a, b: jnp.where(exp_is_p0.reshape((N,) + (1,) * (a.ndim - 1)), a, b)

        def step_fn(carry, _):
            st, key = carry
            ke_, ko_, ks, key = jax.random.split(key, 4)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
            e_obs = jax.tree.map(pick, obs0, obs1)
            o_obs = jax.tree.map(pick, obs1, obs0)

            e_in = extract_obs_features(e_obs, cfg)
            o_in = extract_obs_features(o_obs, cfg)
            a_e, raw_e, lp_e = sample_action_and_logp(actor.apply(ap, e_in), ke_, cfg.action_mode)

            o_in_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), o_in)
            a_o = jax.vmap(lambda ps, os_, ks_: sample_action_and_logp(actor.apply(ps, os_), ks_, cfg.action_mode)[0])(
                opp_slot_params, o_in_g, jax.random.split(ko_, G)
            ).reshape((N, 4))

            a0 = jnp.where(exp_is_p0[:, None], a_e, a_o)
            a1 = jnp.where(exp_is_p0[:, None], a_o, a_e)
            next_st, raw_r, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=True,
                )
            )(st, jnp.stack([a0, a1], 1), jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)
            r_raw = jnp.where(exp_is_p0, raw_r[:, 0], raw_r[:, 1])
            r_e = r_raw
            if args.exp_step_cost != 0.0:
                r_e = r_e - args.exp_step_cost
            if args.exp_draw_reward != 0.0:
                r_e = r_e + jnp.where((dones > 0.5) & (jnp.abs(r_raw) < 0.5), args.exp_draw_reward, 0.0)

            dm = dones.reshape((G, N_g)) > 0.5
            rm = r_raw.reshape((G, N_g))
            sw = jnp.sum(dm & (rm > 0.5), 1)
            sl = jnp.sum(dm & (rm < -0.5), 1)
            sd = jnp.sum(dm & (jnp.abs(rm) <= 0.5), 1)
            return (next_st, key), (e_in, o_in if use_antisym else None, tf, raw_e, lp_e, r_e, dones, sw, sd, sl)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, opp_b, tf_b, act_b, lp_b, rew_b, done_b, sw_b, sd_b, sl_b = traj

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        last_in = extract_obs_features(jax.tree.map(pick, lo0, lo1), cfg)
        last_opp = extract_obs_features(jax.tree.map(pick, lo1, lo0), cfg) if use_antisym else None

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp = jax.tree.map(flat, opp_b) if use_antisym else None
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(opp_env_ids[None, :], (T, N)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp) if use_antisym else jnp.zeros((num_mbs,), jnp.int32)
        _, c_val = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1] if use_antisym else None, time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        val_b = c_val.reshape((T, N))
        last_val = critic.apply(cp, last_in, last_opp, time_frac=ltf, self_id=sid_n, opp_id=opp_env_ids)

        def gae_fn(carry, inp):
            gae, nv = carry; r, v, d = inp; nd = 1.0 - d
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
                jax.tree.map(shuf, f_opp) if use_antisym else jnp.zeros((num_mbs,), jnp.int32),
                shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, moid, ma, mlp, madv, mret = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(actor.apply(p, mi), ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    return pg - ent_coef * jnp.mean(ent), jnp.mean(ent)
                def cl(p):
                    vl = 0.5 * jnp.mean((critic.apply(p, mi, mopp if use_antisym else None, time_frac=mtf, self_id=sid_mb, opp_id=moid) - mret) ** 2)
                    return vl, vl
                (_, entm), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ua, oa3 = tx_a.update(ga, oa3, ap3); uc, oc3 = tx_c.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), entm
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jnp.mean(st_)

        (ap, cp, oa, oc), ent_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        return ap, cp, oa, oc, states, {
            "entropy": jnp.mean(ent_st),
            "slot_w": jnp.sum(sw_b, 0), "slot_d": jnp.sum(sd_b, 0), "slot_l": jnp.sum(sl_b, 0),
        }

    return update_exp_step, reset_exp_slots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", default="/content/rllib_sw/unified_sw/runs")
    ap.add_argument("--init-ckpts", nargs="+", required=True, help="Seed checkpoints from our OWN bootstrap runs (NEVER release/external!)")
    ap.add_argument("--total-rounds", type=int, default=120)
    ap.add_argument("--main-updates-per-round", type=int, default=16)
    ap.add_argument("--exp-updates-per-round", type=int, default=12)
    # Main env geometry (100% MXU aligned!)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--sp-envs", type=int, default=896)
    ap.add_argument("--anchor-envs", type=int, default=128)
    ap.add_argument("--num-slots", type=int, default=8)        # N_opp = 1024 -> 8 x 128!
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    # Exploiter env geometry (zero-waste!)
    ap.add_argument("--exp-num-envs", type=int, default=2048)
    ap.add_argument("--exp-num-slots", type=int, default=8)    # 8 x 256!
    ap.add_argument("--exp-minibatch-size", type=int, default=2048)
    # Optimization
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=9e-5)
    ap.add_argument("--lr-min-ratio", type=float, default=0.15)
    ap.add_argument("--exp-lr", type=float, default=1.5e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--clip-param", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0012)
    ap.add_argument("--ent-coef-end", type=float, default=0.0005)  # Maintained entropy floor!
    ap.add_argument("--exp-ent-coef", type=float, default=0.0015)
    # Anti-passivity shaping
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--exp-draw-reward", type=float, default=-0.3)
    ap.add_argument("--exp-step-cost", type=float, default=3e-4)
    # League dynamics
    ap.add_argument("--random-orbit-prob", type=float, default=0.55)
    ap.add_argument("--asym-res-prob", type=float, default=0.12)
    ap.add_argument("--max-pool-size", type=int, default=64)
    ap.add_argument("--snapshot-every-rounds", type=int, default=4)
    ap.add_argument("--persist-snap-every", type=int, default=8)
    ap.add_argument("--exp-max-rounds", type=int, default=12)
    ap.add_argument("--exp-win-thresh", type=float, default=0.57)
    ap.add_argument("--switch-every", type=int, default=16)
    ap.add_argument("--pfsp-mode", choices=["draw_aware", "win_only", "hybrid"], default="hybrid")
    ap.add_argument("--eval-every-rounds", type=int, default=10)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--critic-layers", type=int, default=1)
    ap.add_argument("--critic-ff-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    with open(args.init_ckpts[0], "rb") as f:
        ck0_data = pickle.load(f)
    base_cfg_d = dict(ck0_data["arch_cfg"])
    base_cfg_d["max_opponents"] = 128
    base_cfg_d["critic_layers"] = args.critic_layers
    base_cfg_d["critic_ff_dim"] = args.critic_ff_dim
    base_cfg_d["critic_mode"] = "single_pass"
    base_cfg_d["use_opp_id"] = True
    cfg = ArchConfig(**base_cfg_d)

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "arch_cfg": dataclasses.asdict(cfg)}, indent=2))
    metrics_f = (run_dir / "metrics.jsonl").open("a")

    benchmarks = load_benchmarks()
    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed + 7)
    critic = SpaceWarCritic(cfg)

    N, T, G = args.num_envs, args.rollout_steps, args.num_slots
    N_exp, G_exp = args.exp_num_envs, args.exp_num_slots
    learner_envs = 2 * args.sp_envs + (N - args.sp_envs - args.anchor_envs) + args.anchor_envs
    num_mbs = (T * learner_envs) // args.minibatch_size
    main_grad_steps = args.total_rounds * args.main_updates_per_round * args.ppo_epochs * num_mbs
    main_lr = optax.cosine_decay_schedule(args.lr, max(main_grad_steps, 1), alpha=args.lr_min_ratio)

    tx_a_main = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(main_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_c_main = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(main_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_a_exp = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.exp_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_c_exp = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.exp_lr, eps=1e-5, weight_decay=args.weight_decay))

    update_main_fn, reset_main_slots = build_main_update_fn(cfg, args, tx_a_main, tx_c_main)
    update_exp_fn, reset_exp_slots = build_exploiter_update_fn(cfg, args, tx_a_exp, tx_c_exp)

    @jax.jit
    def set_pool_row(buf, p, idx):
        return jax.tree.map(lambda b, x: b.at[idx].set(x), buf, p)

    @jax.jit
    def gather_pool_rows(buf, indices):
        return jax.tree.map(lambda b: b[indices], buf)

    # Load all seed checkpoints into ON-DEVICE HBM pool!
    max_pool = args.max_pool_size
    seed_aps = []
    for pth in args.init_ckpts:
        with open(pth, "rb") as f:
            seed_aps.append(jax.tree.map(jnp.asarray, pickle.load(f)["actor_params"]))

    pool_buf = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (max_pool,) + x.shape).copy(), seed_aps[0])
    pool_meta: List[Dict[str, Any]] = []
    for i, ap in enumerate(seed_aps):
        pool_buf = set_pool_row(pool_buf, ap, i)
        pool_meta.append({"slot": i, "snap_id": i, "name": f"seed_{i}", "role": "seed", "round": 0})
    num_seeds = len(seed_aps)
    next_snap_id = num_seeds

    def make_learner(name: str, role: str, ckpt_path: str, self_id: int, is_exp: bool):
        nonlocal rng
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        ap = jax.tree.map(jnp.asarray, ck["actor_params"])
        rng, kc, ke = jax.random.split(rng, 3)
        st0 = reset_1v1(ke, 0.0)
        o0, _ = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
        cp = critic.init(kc, o0, None, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
        if jax.tree.structure(ck["critic_params"]) == jax.tree.structure(cp):
            # Also verify shapes match (e.g. max_opponents)
            try:
                if all(a.shape == b.shape for a, b in zip(jax.tree.leaves(ck["critic_params"]), jax.tree.leaves(cp))):
                    cp = jax.tree.map(jnp.asarray, ck["critic_params"])
            except Exception:
                pass
        tx_a = tx_a_exp if is_exp else tx_a_main
        tx_c = tx_c_exp if is_exp else tx_c_main
        n_env = N_exp if is_exp else N
        g_cnt = G_exp if is_exp else G
        sts = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, args.asym_res_prob))(jax.random.split(ke, n_env))
        return Learner(name, role, ap, cp, tx_a.init(ap), tx_c.init(cp), sts, np.zeros(g_cnt, dtype=np.int32), self_id)

    ck0 = args.init_ckpts[0]
    ck1 = args.init_ckpts[1] if len(args.init_ckpts) > 1 else ck0
    mains = [
        make_learner("main_0", "main", ck0, 0, is_exp=False),
        make_learner("main_1", "main", ck1, 1, is_exp=False),
    ]
    exp_persist = make_learner("exp_persist", "exp_persist", ck0, 2, is_exp=True)
    exp_reset = make_learner("exp_reset", "exp_reset", ck1, 3, is_exp=True)
    exp_league = make_learner("exp_league", "exp_league", ck0, 4, is_exp=True)
    all_learners = mains + [exp_persist, exp_reset, exp_league]

    # Per-learner W/D/L stats indexed by pool slot (0..max_pool-1)
    st_w = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    st_d = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    st_l = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    nash_slot_weights = np.zeros(max_pool, dtype=np.float64)

    def add_snapshot(prefix: str, role: str, ap, rnd: int, parent_self_id: int):
        nonlocal pool_buf, next_snap_id
        K = len(pool_meta)
        if K < max_pool:
            slot = K
            pool_meta.append({"slot": slot, "snap_id": next_snap_id, "name": f"{prefix}_r{rnd:03d}", "role": role, "round": rnd})
        else:
            # Prune easiest non-seed, non-recent, non-Nash snapshot (keep exploiter diversity!)
            best_sc, slot = -1.0, num_seeds
            for i in range(num_seeds, max_pool):
                if (rnd - pool_meta[i]["round"] < 14) or (nash_slot_weights[i] > 0.02):
                    continue
                ws = sum(st_w[m.name][i] for m in mains)
                ds = sum(st_d[m.name][i] for m in mains)
                ls = sum(st_l[m.name][i] for m in mains)
                sc = (ws + 0.5 * ds + 0.5) / (ws + ds + ls + 1.0)
                if sc > best_sc:
                    best_sc, slot = sc, i
            pool_meta[slot] = {"slot": slot, "snap_id": next_snap_id, "name": f"{prefix}_r{rnd:03d}", "role": role, "round": rnd}
        next_snap_id += 1
        pool_buf = set_pool_row(pool_buf, ap, slot)
        for a in all_learners:
            st_w[a.name][slot] = st_d[a.name][slot] = st_l[a.name][slot] = 0.0
            # Critic opp_id row inheritance from parent (claude_branch)!
            a.critic_params = init_critic_id_row(a.critic_params, target_id=slot + 10, source_id=parent_self_id)
        nash_slot_weights[slot] = 0.0
        print(f"  [LEAGUE] +snap {pool_meta[slot]['name']} ({role}) -> slot={slot} (pool={len(pool_meta)})", flush=True)

    def pick_pool_index(learner_name: str, allowed_indices: List[int], use_nash: bool = True) -> int:
        idx = np.array(allowed_indices, dtype=np.int32)
        w = st_w[learner_name][idx]; d = st_d[learner_name][idx]; l = st_l[learner_name][idx]
        tot = w + d + l + 2.0
        sc = (w + 0.5 * d + 1.0) / tot
        lr_ = (l + 1.0) / tot
        if args.pfsp_mode == "draw_aware":
            wh = (1.0 - sc) ** 2 + 0.02
        else:
            wh = lr_ ** 2 + 0.02
        wh /= wh.sum()
        wv = sc * (1.0 - sc) + 0.02
        wv /= wv.sum()
        wn = nash_slot_weights[idx]
        if use_nash and wn.sum() > 0.01:
            wn = wn / wn.sum()
            p = 0.45 * wh + 0.25 * wn + 0.15 * wv + 0.15 / len(idx)
        else:
            p = 0.60 * wh + 0.20 * wv + 0.20 / len(idx)
        p /= p.sum()
        return int(idx[int(np_rng.choice(len(idx), p=p))])

    def build_main_slot_params(m: Learner, other_m: Learner, rnd: int):
        """
        8 Opponent Slots for Main:
          slot 0: live other_main
          slot 1: live exploiter (alternates exp_persist & exp_reset)
          slots 2..3: dedicated Exploiter Pool (PFSP over harvested exploiters; fallback to full pool)
          slots 4..7: full pool via Hybrid PFSP + PSRO/Nash + latest snapshot
        Episode-consistent: slots 2..7 only change when their staggered switch fires!
        """
        live_exp = exp_persist if (rnd % 2 == 0) else exp_reset
        pool_slots_idx = jnp.asarray(m.slot_pool_idx[2:], dtype=jnp.int32)
        gathered = gather_pool_rows(pool_buf, pool_slots_idx)  # (G-2, ...)
        slot0 = jax.tree.map(lambda x: x[None, ...], other_m.actor_params)
        slot1 = jax.tree.map(lambda x: x[None, ...], live_exp.actor_params)
        stacked = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), slot0, slot1, gathered)
        ids = jnp.array([other_m.self_id, live_exp.self_id] + [int(x) + 10 for x in m.slot_pool_idx[2:]], dtype=jnp.int32)
        return stacked, ids

    def reset_exploiter_learner(exp: Learner, to_seed: bool):
        nonlocal rng
        if to_seed:
            s_i = int(np_rng.integers(0, num_seeds))
            src_ap = jax.tree.map(lambda x: x[s_i], pool_buf)
        else:
            src_ap = mains[int(np_rng.integers(0, 2))].actor_params
        rng, kc = jax.random.split(rng)
        st0 = reset_1v1(kc, 0.0)
        o0, _ = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
        exp.actor_params = jax.tree.map(lambda x: x.copy(), src_ap)
        exp.critic_params = critic.init(kc, o0, None, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
        exp.opt_a = tx_a_exp.init(exp.actor_params)
        exp.opt_c = tx_c_exp.init(exp.critic_params)
        exp.rounds_since_reset = 0
        st_w[exp.name][:] = st_d[exp.name][:] = st_l[exp.name][:] = 0.0

    # Initialize slot indices for mains and league_exp
    for m in mains:
        m.slot_pool_idx[:] = np.arange(G) % len(pool_meta)
    exp_league.slot_pool_idx[:] = np.arange(G_exp) % len(pool_meta)

    t_start = time.time()
    total_env_steps = 0
    best_internal_bt = -1e9
    exp_reset_toggle = 0

    print(f"[UNIFIED-LEAGUE] {args.run_id}: {args.total_rounds} rounds | seeds={num_seeds} | "
          f"N_main={N}(sp={args.sp_envs},opp={N-args.sp_envs-args.anchor_envs},anc={args.anchor_envs}) N_exp={N_exp} | "
          f"crit={cfg.critic_mode}-{cfg.critic_layers}L pfsp={args.pfsp_mode} draw={args.draw_reward} step={args.step_cost}", flush=True)

    for rnd in range(1, args.total_rounds + 1):
        frac = min(1.0, (rnd - 1) / max(args.total_rounds - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)

        all_idx = list(range(len(pool_meta)))
        exp_idx = [m_["slot"] for m_ in pool_meta if m_["role"].startswith("exp_")]
        step_gap = max(args.switch_every // max(G - 2, 1), 1)

        # 1. Train Main Agents (main_0, main_1)
        main_logs = {}
        for mi, m in enumerate(mains):
            other_m = mains[1 - mi]
            ent_a, ev_a, kl_a, spd_a, spt_a = [], [], [], 0.0, 0.0
            for u_i in range(args.main_updates_per_round):
                glob_u = (rnd - 1) * args.main_updates_per_round + u_i
                sw_mask = np.zeros(G, dtype=bool)
                if u_i == 0 and rnd > 1:
                    # Slot 1 alternates live exploiter (exp_persist / exp_reset) each round -> reset cleanly!
                    sw_mask[1] = True
                if glob_u > 0 and len(pool_meta) > 1:
                    for g in range(2, G):
                        if (glob_u % args.switch_every) == ((g - 2) * step_gap) % args.switch_every:
                            if g in (2, 3) and exp_idx:
                                new_idx = pick_pool_index(m.name, exp_idx, use_nash=False)
                            elif g == G - 1:
                                new_idx = len(pool_meta) - 1
                            else:
                                new_idx = pick_pool_index(m.name, all_idx, use_nash=True)
                            if new_idx != m.slot_pool_idx[g]:
                                m.slot_pool_idx[g] = new_idx
                                sw_mask[g] = True
                if sw_mask.any():
                    rng, kr = jax.random.split(rng)
                    m.states = reset_main_slots(m.states, jnp.asarray(sw_mask), kr)

                opp_p, opp_ids = build_main_slot_params(m, other_m, rnd)
                rng, ku = jax.random.split(rng)
                m.actor_params, m.critic_params, m.opt_a, m.opt_c, m.states, met = update_main_fn(
                    m.actor_params, m.critic_params, m.opt_a, m.opt_c, opp_p, opp_ids,
                    jnp.asarray(m.self_id, jnp.int32), m.states, ku, cur_ent,
                )
                total_env_steps += N * T
                m.steps += N * T
                sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
                st_w[m.name] *= 0.99; st_d[m.name] *= 0.99; st_l[m.name] *= 0.99
                for g in range(2, G):
                    si = int(m.slot_pool_idx[g])
                    st_w[m.name][si] += float(sw[g]); st_d[m.name][si] += float(sd[g]); st_l[m.name][si] += float(sl[g])
                ent_a.append(float(met["entropy"])); ev_a.append(float(met["explained_var"])); kl_a.append(float(met["approx_kl"]))
                spd_a += float(met["sp_d"]); spt_a += float(met["sp_t"])
            main_logs[m.name] = (float(np.mean(ent_a)), float(np.mean(ev_a)), float(np.mean(kl_a)), spd_a / max(spt_a, 1.0))

        # 2. Train Persistent Co-Evolving Rival Exploiter (exp_persist vs live main_0 & main_1)
        m0_4 = [mains[0].actor_params] * (G_exp // 2)
        m1_4 = [mains[1].actor_params] * (G_exp - G_exp // 2)
        live_mains_stack = jax.tree.map(lambda *xs: jnp.stack(xs, 0), *(m0_4 + m1_4))
        live_mains_ids = jnp.array([0] * (G_exp // 2) + [1] * (G_exp - G_exp // 2), jnp.int32)

        def run_exp_vs_mains(exp_l: Learner):
            nonlocal rng, total_env_steps
            ew = ed = el = 0.0
            for _ in range(args.exp_updates_per_round):
                rng, ku = jax.random.split(rng)
                exp_l.actor_params, exp_l.critic_params, exp_l.opt_a, exp_l.opt_c, exp_l.states, met = update_exp_fn(
                    exp_l.actor_params, exp_l.critic_params, exp_l.opt_a, exp_l.opt_c,
                    live_mains_stack, live_mains_ids, jnp.asarray(exp_l.self_id, jnp.int32),
                    exp_l.states, ku, jnp.asarray(args.exp_ent_coef, jnp.float32),
                )
                total_env_steps += N_exp * T
                exp_l.steps += N_exp * T
                ew += float(np.sum(met["slot_w"])); ed += float(np.sum(met["slot_d"])); el += float(np.sum(met["slot_l"]))
            exp_l.rounds_since_reset += 1
            return (ew + 0.5 * ed) / max(ew + ed + el, 1.0)

        ep_sc = run_exp_vs_mains(exp_persist)
        er_sc = run_exp_vs_mains(exp_reset)

        # 3. Train League Exploiter (exp_league vs full pool + live mains via Hard-PFSP)
        lw = ld = ll = 0.0
        for u_i in range(args.exp_updates_per_round):
            glob_u = (rnd - 1) * args.exp_updates_per_round + u_i
            sw_m = np.zeros(G_exp, dtype=bool)
            if glob_u > 0 and len(pool_meta) > 1:
                for g in range(2, G_exp):
                    if (glob_u % args.switch_every) == ((g - 2) * max(args.switch_every // max(G_exp - 2, 1), 1)) % args.switch_every:
                        new_idx = pick_pool_index(exp_league.name, all_idx, use_nash=False)
                        if new_idx != exp_league.slot_pool_idx[g]:
                            exp_league.slot_pool_idx[g] = new_idx
                            sw_m[g] = True
            if sw_m.any():
                rng, kr = jax.random.split(rng)
                exp_league.states = reset_exp_slots(exp_league.states, jnp.asarray(sw_m), kr)
            gath = gather_pool_rows(pool_buf, jnp.asarray(exp_league.slot_pool_idx[2:], jnp.int32))
            le_p = jax.tree.map(lambda a, b, c: jnp.concatenate([a[None], b[None], c], 0), mains[0].actor_params, mains[1].actor_params, gath)
            le_ids = jnp.array([0, 1] + [int(x) + 10 for x in exp_league.slot_pool_idx[2:]], jnp.int32)
            rng, ku = jax.random.split(rng)
            exp_league.actor_params, exp_league.critic_params, exp_league.opt_a, exp_league.opt_c, exp_league.states, met = update_exp_fn(
                exp_league.actor_params, exp_league.critic_params, exp_league.opt_a, exp_league.opt_c,
                le_p, le_ids, jnp.asarray(exp_league.self_id, jnp.int32),
                exp_league.states, ku, jnp.asarray(args.exp_ent_coef, jnp.float32),
            )
            total_env_steps += N_exp * T
            exp_league.steps += N_exp * T
            sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
            st_w[exp_league.name] *= 0.98; st_d[exp_league.name] *= 0.98; st_l[exp_league.name] *= 0.98
            for g in range(2, G_exp):
                si = int(exp_league.slot_pool_idx[g])
                st_w[exp_league.name][si] += float(sw[g]); st_d[exp_league.name][si] += float(sd[g]); st_l[exp_league.name][si] += float(sl[g])
            lw += float(sw.sum()); ld += float(sd.sum()); ll += float(sl.sum())
        exp_league.rounds_since_reset += 1
        el_sc = (lw + 0.5 * ld) / max(lw + ld + ll, 1.0)

        # 4. Snapshot & Exploiter Reset Schedule
        if rnd % args.snapshot_every_rounds == 0:
            add_snapshot("main0", "main", mains[0].actor_params, rnd, 0)
            add_snapshot("main1", "main", mains[1].actor_params, rnd, 1)
        if rnd % args.persist_snap_every == 0:
            add_snapshot("expp", "exp_persist", exp_persist.actor_params, rnd, 2)
        if (er_sc >= args.exp_win_thresh and exp_reset.rounds_since_reset >= 4) or (exp_reset.rounds_since_reset >= args.exp_max_rounds):
            add_snapshot("expr", "exp_reset", exp_reset.actor_params, rnd, 3)
            exp_reset_toggle += 1
            reset_exploiter_learner(exp_reset, to_seed=(exp_reset_toggle % 2 == 0))
        if (el_sc >= (args.exp_win_thresh + 0.06) and exp_league.rounds_since_reset >= 4) or (exp_league.rounds_since_reset >= args.exp_max_rounds + 4):
            add_snapshot("expl", "exp_league", exp_league.actor_params, rnd, 4)
            reset_exploiter_learner(exp_league, to_seed=True)

        # 5. Logging, Fast Batched Nash-PSRO Solve, Held-Out Monitoring
        elapsed = time.time() - t_start
        sps = total_env_steps / max(elapsed, 1e-6)
        rec = {
            "round": rnd, "env_steps": total_env_steps, "elapsed_sec": round(elapsed, 1), "env_sps": round(sps, 0),
            "m0_ent": round(main_logs["main_0"][0], 3), "m0_ev": round(main_logs["main_0"][1], 3),
            "m0_kl": round(main_logs["main_0"][2], 5), "m0_sp_dr": round(main_logs["main_0"][3], 3),
            "m1_ent": round(main_logs["main_1"][0], 3), "m1_ev": round(main_logs["main_1"][1], 3),
            "ep_sc": round(ep_sc, 4), "er_sc": round(er_sc, 4), "el_sc": round(el_sc, 4),
            "pool": len(pool_meta),
        }

        if rnd % args.eval_every_rounds == 0 or rnd == args.total_rounds:
            # A) Fast ONE-COMPILE batched multi-pair Nash-PSRO tournament over mains + live exploiters + top/recent pool!
            chosen_slots = []
            seen = set()
            def _pick_meta(items, k):
                for item in items:
                    if len(chosen_slots) >= 10: break
                    sl = item["slot"]
                    if sl not in seen:
                        seen.add(sl); chosen_slots.append(item)
                        k -= 1
                        if k <= 0: break
            _pick_meta(sorted(pool_meta, key=lambda x: nash_slot_weights[x["slot"]], reverse=True), 4)
            _pick_meta([x for x in reversed(pool_meta) if x["role"].startswith("exp_")], 3)
            _pick_meta(list(reversed(pool_meta)), 10)

            rr_names = ["main_0", "main_1", "exp_persist"] + [x["name"] for x in chosen_slots]
            rr_params = [mains[0].actor_params, mains[1].actor_params, exp_persist.actor_params] + [
                jax.tree.map(lambda a: a[x["slot"]], pool_buf) for x in chosen_slots
            ]
            s_wins, payoff = eval_round_robin_same_arch_fast(rr_params, cfg, n_games=128, random_orbit_prob=0.5, seed=rnd * 37)
            nash_v = compute_nash_meta(payoff)
            bt_m = compute_bradley_terry(rr_names, s_wins)
            nash_slot_weights[:] = 0.0
            for idx_c, item in enumerate(chosen_slots):
                nash_slot_weights[item["slot"]] = float(nash_v[3 + idx_c])
            # Worst-case H2H of main_0 and main_1 across all internal opponents
            m0_min = float(min(s_wins[0, j] / 128.0 for j in range(len(rr_names)) if j != 0))
            m1_min = float(min(s_wins[1, j] / 128.0 for j in range(len(rr_names)) if j != 1))
            rec.update({
                "bt_m0": round(bt_m["main_0"], 3), "bt_m1": round(bt_m["main_1"], 3),
                "nash_m0": round(float(nash_v[0]), 3), "nash_m1": round(float(nash_v[1]), 3),
                "m0_worst_int": round(m0_min, 3), "m1_worst_int": round(m1_min, 3),
            })

            # B) Strictly held-out progress monitoring (NEVER used for selection!)
            for m in mains:
                ev_h = evaluate_heldout(m.actor_params, cfg, benchmarks, n_games=args.eval_games, seed=rnd * 17)
                for k_e, v_e in ev_h.items():
                    rec[f"{m.name}_{k_e}"] = v_e

            # Save checkpoints using strictly INTERNAL league metrics
            save_checkpoint(run_dir / "main_0_latest.pkl", mains[0].actor_params, mains[0].critic_params, cfg, rec)
            save_checkpoint(run_dir / "main_1_latest.pkl", mains[1].actor_params, mains[1].critic_params, cfg, rec)
            save_checkpoint(run_dir / "exp_persist_latest.pkl", exp_persist.actor_params, exp_persist.critic_params, cfg, rec)
            leader = mains[0] if bt_m["main_0"] >= bt_m["main_1"] else mains[1]
            save_checkpoint(run_dir / "nash_leader.pkl", leader.actor_params, leader.critic_params, cfg, {**rec, "leader": leader.name})
            leader_bt = max(bt_m["main_0"], bt_m["main_1"])
            if leader_bt > best_internal_bt:
                best_internal_bt = leader_bt
                save_checkpoint(run_dir / "best_internal.pkl", leader.actor_params, leader.critic_params, cfg, {**rec, "leader": leader.name})
            if rnd % (args.eval_every_rounds * 2) == 0 or rnd == args.total_rounds:
                save_checkpoint(run_dir / f"main0_r{rnd:03d}.pkl", mains[0].actor_params, mains[0].critic_params, cfg, {**rec, "agent": "main_0"})
                save_checkpoint(run_dir / f"main1_r{rnd:03d}.pkl", mains[1].actor_params, mains[1].critic_params, cfg, {**rec, "agent": "main_1"})
                save_checkpoint(run_dir / f"expp_r{rnd:03d}.pkl", exp_persist.actor_params, exp_persist.critic_params, cfg, {**rec, "agent": "exp_persist"})

        metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()
        s = (f"[LG r={rnd:3d}/{args.total_rounds}] {total_env_steps/1e6:6.1f}M | {elapsed/60:5.1f}m | {sps:>7,.0f} sps | "
             f"m0(ev={rec['m0_ev']:.2f},ent={rec['m0_ent']:.2f}) ep={ep_sc:.2f} er={er_sc:.2f} el={el_sc:.2f} p={len(pool_meta)}")
        if "bt_m0" in rec:
            s += (f"\n   INT: bt=({rec['bt_m0']:.2f},{rec['bt_m1']:.2f}) worst=({rec['m0_worst_int']:.2f},{rec['m1_worst_int']:.2f}) | "
                  f"HO m0: pfsp={rec['main_0_pfsp_c']:.3f}/{rec['main_0_pfsp_r']:.3f} cl={rec.get('main_0_claude_final_c',0):.3f}/{rec.get('main_0_claude_final_r',0):.3f} "
                  f"nx={rec.get('main_0_neon_apex0_c',0):.3f}/{rec.get('main_0_neon_apex0_r',0):.3f} sn={rec['main_0_bot_sniper_c']:.3f} | "
                  f"m1: pfsp={rec['main_1_pfsp_c']:.3f}/{rec['main_1_pfsp_r']:.3f} nx={rec.get('main_1_neon_apex0_c',0):.3f}/{rec.get('main_1_neon_apex0_r',0):.3f}")
        print(s, flush=True)

    # Save final pool snapshots for evaluation
    pool_host = jax.device_get(pool_buf)
    snaps_out = [(m_["name"], m_["role"], jax.tree.map(lambda a: a[m_["slot"]], pool_host)) for m_ in pool_meta]
    with (run_dir / "league_pool.pkl").open("wb") as f:
        pickle.dump({"arch_cfg": dataclasses.asdict(cfg), "snaps": snaps_out}, f)
    metrics_f.close()
    print(f"[UNIFIED-LEAGUE] COMPLETE in {(time.time()-t_start)/60:.1f} min | {total_env_steps:,} env steps!", flush=True)


if __name__ == "__main__":
    main()
