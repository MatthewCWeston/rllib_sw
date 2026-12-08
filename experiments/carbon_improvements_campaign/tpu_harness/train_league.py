#!/usr/bin/env python3
"""
Upgraded Multi-Main + 4-Specialist-Exploiter League Engine (`ci_tpu`) for `carbon_improvements`.
Key upgrades over `carbon_sw/train_league.py`:
  1. Shared Pi-Equivariant 4-Simplex Critic (`simplex4_sym`) with fused [2*B] pass FROM ROUND 1!
  2. Exact per-episode `allow_early_ammo_trunc="random_orbit_only"` across 100% of learners & slots!
  3. Exact power-of-2 `2,048` Main streams (`384x2` SP + `9x128` Opp + `128` Anchor) so ALL 3 live
     Main exploiters (`exp_persist`, `exp_classic`, `exp_reset`) + `other_main` play EVERY round!
  4. Dynamic per-slot `ro=0.0` forcing for BOTH live `exp_classic` AND harvested `exp_classic` /
     Classic Red-Team snapshots!
  5. Fixed `bot_dodger` in Anchor envs, non-vanishing per-round pool stats decay (`0.95/round`),
     and 24-agent Dual-Mode Nash-PSRO solve with smooth Nash retention (`max_opponents=200`).
  6. Parameter-free complementary Dual-Main reward weights via `simplex4_sym` (`main_0` pure zero-sum
     minimax fortress; `main_1` configurable tie-breaking apex hunter).
"""
import argparse
import dataclasses
import json
import math
import os
import pickle
import time
from pathlib import Path
from typing import Any, Dict, List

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
    compute_bradley_terry,
    compute_nash_meta,
    eval_round_robin_same_arch_fast,
    load_all_heldout_benchmarks,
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
from ci_tpu.train_ppo import evaluate_heldout, save_checkpoint


class Learner:
    def __init__(
        self, name: str, role: str, actor_params, critic_params, opt_a, opt_c,
        states, slot_pool_idx, self_id: int, ro_prob: float,
        draw_reward: float = 0.0, step_cost: float = 0.0,
    ):
        self.name = name
        self.role = role
        self.actor_params = actor_params
        self.critic_params = critic_params
        self.opt_a = opt_a
        self.opt_c = opt_c
        self.states = states
        self.slot_pool_idx = slot_pool_idx
        self.self_id = self_id
        self.ro_prob = ro_prob
        self.draw_reward = draw_reward
        self.step_cost = step_cost
        self.rounds_since_reset = 0
        self.warmup_updates_left = 0
        self.steps = 0


def build_main_update_fn(cfg: ArchConfig, args, tx_a, tx_c):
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
        anc_kind = jnp.arange(N_anc) % 3
    else:
        main_is_p0_anc = anc_kind = None

    anc_id_val = args.max_pool_size + 12  # stays < 200 when max_pool_size <= 184

    def _make_ro_vec(ro_prob, slot_ros):
        opp_ro = jnp.repeat(slot_ros, N_g)
        parts = [jnp.full((N_sp,), ro_prob, dtype=jnp.float32), opp_ro]
        if N_anc > 0:
            parts.append(jnp.full((N_anc,), 0.50, dtype=jnp.float32))
        return jnp.concatenate(parts, axis=0)

    @jax.jit
    def reset_slots(states, slot_mask, rng, ro_prob, slot_ros):
        env_mask = jnp.concatenate([
            jnp.zeros((N_sp,), jnp.bool_),
            jnp.repeat(slot_mask, N_g),
            jnp.zeros((N_anc,), jnp.bool_),
        ], axis=0)
        ro_vec = _make_ro_vec(ro_prob, slot_ros)
        fresh = jax.vmap(lambda k, r_p: reset_1v1(k, r_p, args.asym_res_prob))(jax.random.split(rng, N), ro_vec)
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update_step(
        ap, cp, oa, oc, opp_slot_params, opp_slot_ids, slot_ros, self_id_scalar,
        states, rng, ent_coef, ro_prob, actor_scale, draw_rew, step_c,
    ):
        ro_vec = _make_ro_vec(ro_prob, slot_ros)
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        sid_l = jnp.full((learner_envs,), self_id_scalar, dtype=jnp.int32)
        sid_mb = jnp.full((mb_size,), self_id_scalar, dtype=jnp.int32)
        if N_anc > 0:
            anc_ids = (anc_id_val + anc_kind).astype(jnp.int32)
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
                l_opp_raw = jax.tree.map(lambda a, b, c, d: jnp.concatenate([a, b, c, d], 0), sp_o1, sp_o0, opp_obs, anc_b_obs)
            else:
                l_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0), sp_o0, sp_o1, main_obs)
                l_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0), sp_o1, sp_o0, opp_obs)

            l_in = extract_obs_features(l_raw, cfg)
            l_opp_in = extract_obs_features(l_opp_raw, cfg)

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
                kb1, kb2, kb3 = jax.random.split(k_b, 3)
                a_ab = jnp.where(
                    (anc_kind == 0)[:, None], scripted_sniper_bot(anc_b_obs, kb1),
                    jnp.where((anc_kind == 1)[:, None], scripted_rusher_bot(anc_b_obs, kb2), scripted_dodger_bot(anc_b_obs, kb3)),
                )
                a0_all = jnp.concatenate([a_sp0, a_op0, jnp.where(main_is_p0_anc[:, None], a_am, a_ab)], 0)
                a1_all = jnp.concatenate([a_sp1, a_op1, jnp.where(main_is_p0_anc[:, None], a_ab, a_am)], 0)
            else:
                a0_all = jnp.concatenate([a_sp0, a_op0], 0)
                a1_all = jnp.concatenate([a_sp1, a_op1], 0)

            next_st, raw_r, terms, truncs = jax.vmap(
                lambda s, a, k, r_p: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=r_p,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc="random_orbit_only",
                )
            )(st, jnp.stack([a0_all, a1_all], 1), jax.random.split(ks, N), ro_vec)
            dones = (terms | truncs).astype(jnp.float32)

            raw_m = jnp.where(main_is_p0_opp, raw_r[N_sp:N_sp + N_opp, 0], raw_r[N_sp:N_sp + N_opp, 1])
            if N_anc > 0:
                raw_am = jnp.where(main_is_p0_anc, raw_r[N_sp + N_opp:, 0], raw_r[N_sp + N_opp:, 1])
                l_raw_rew = jnp.concatenate([raw_r[:N_sp, 0], raw_r[:N_sp, 1], raw_m, raw_am], 0)
                l_done = jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:N_sp + N_opp], dones[N_sp + N_opp:]], 0)
                l_tf = jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:N_sp + N_opp], tf[N_sp + N_opp:]], 0)
            else:
                l_raw_rew = jnp.concatenate([raw_r[:N_sp, 0], raw_r[:N_sp, 1], raw_m], 0)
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
            return (next_st, key), (l_in, l_opp_in, l_tf, l_raw_act, l_lp, l_raw_rew, l_done, sw, sd, sl, sp_d, sp_t)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, opp_in_b, tf_b, act_b, lp_b, raw_rew_b, done_b, sw_b, sd_b, sl_b, spd_b, spt_b = traj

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
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o, lo_ab)
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:N_sp + N_opp], ltf[N_sp + N_opp:]], 0)
        else:
            last_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0),
                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m)
            last_opp_raw = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0),
                                        jax.tree.map(lambda x: x[:N_sp], lo1), jax.tree.map(lambda x: x[:N_sp], lo0), lo_o)
            last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:]], 0)

        last_in = extract_obs_features(last_raw, cfg)
        last_opp_in = extract_obs_features(last_opp_raw, cfg)

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp_in = jax.tree.map(flat, opp_in_b)
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(oid_l[None, :], (T, learner_envs)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp_in)
        _, c_out = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1], time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        last_out = critic.apply(cp, last_in, last_opp_in, time_frac=last_l_tf, self_id=sid_l, opp_id=oid_l)

        probs_b = c_out.reshape((T, learner_envs, 4))
        ret_p_b = simplex4_td_lambda(raw_rew_b, done_b, probs_b, last_out, args.gamma, args.gae_lambda)
        w_m = simplex4_reward_weights(draw_rew, step_c, args.gamma)
        val_b = jnp.einsum("tbk,k->tb", probs_b, w_m)
        ret_b = jnp.einsum("tbk,k->tb", ret_p_b, w_m)
        adv_b = ret_b - val_b
        f_target = flat(ret_p_b)

        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
        f_adv = flat(adv_n)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (
                jax.tree.map(shuf, f_in), jax.tree.map(shuf, f_opp_in),
                shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_target),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, moid, ma, mlp, madv, mtarg = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(actor.apply(p, mi), ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent), jnp.mean((r - 1.0) - (nlp - mlp)))
                def cl(p):
                    lg = critic.apply(p, mi, mopp, time_frac=mtf, self_id=sid_mb, opp_id=moid, return_logits=True)
                    vl = simplex4_cross_entropy_loss(lg, mtarg)
                    return vl, vl
                (_, (pgl, entm, klm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ga = jax.tree.map(lambda g: g * actor_scale, ga)
                ua, oa3 = tx_a.update(ga, oa3, ap3); uc, oc3 = tx_c.update(gc, oc3, cp3)
                ap_out = jax.tree.map(lambda p, u_: p + actor_scale * u_, ap3, ua)
                return (ap_out, optax.apply_updates(cp3, uc), oa3, oc3), (pgl, vfl, entm, klm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm, klm = [jnp.mean(x) for x in ep_st]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        return ap, cp, oa, oc, states, {
            "entropy": entm, "approx_kl": klm, "explained_var": ev, "vf_loss": vfl,
            "slot_w": jnp.sum(sw_b, 0), "slot_d": jnp.sum(sd_b, 0), "slot_l": jnp.sum(sl_b, 0),
            "sp_d": jnp.sum(spd_b), "sp_t": jnp.sum(spt_b),
        }

    return update_step, reset_slots


def build_exploiter_update_fn(cfg: ArchConfig, args, tx_a, tx_c):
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

    @jax.jit
    def reset_exp_slots(states, slot_mask, rng, ro_prob):
        env_mask = jnp.repeat(slot_mask, N_g)
        fresh = jax.vmap(lambda k: reset_1v1(k, ro_prob, args.asym_res_prob))(jax.random.split(rng, N))
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update_exp_step(ap, cp, oa, oc, opp_slot_params, opp_slot_ids, self_id_scalar, states, rng, ent_coef, ro_prob, actor_scale, draw_rew, step_c):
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
                    random_orbit_prob=ro_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc="random_orbit_only",
                )
            )(st, jnp.stack([a0, a1], 1), jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)
            r_raw = jnp.where(exp_is_p0, raw_r[:, 0], raw_r[:, 1])

            dm = dones.reshape((G, N_g)) > 0.5
            rm = r_raw.reshape((G, N_g))
            sw = jnp.sum(dm & (rm > 0.5), 1)
            sl = jnp.sum(dm & (rm < -0.5), 1)
            sd = jnp.sum(dm & (jnp.abs(rm) <= 0.5), 1)
            return (next_st, key), (e_in, o_in, tf, raw_e, lp_e, r_raw, dones, sw, sd, sl)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, opp_b, tf_b, act_b, lp_b, raw_rew_b, done_b, sw_b, sd_b, sl_b = traj

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        last_in = extract_obs_features(jax.tree.map(pick, lo0, lo1), cfg)
        last_opp = extract_obs_features(jax.tree.map(pick, lo1, lo0), cfg)

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_opp = jax.tree.map(flat, opp_b)
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(opp_env_ids[None, :], (T, N)).reshape((batch_size,))

        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        c_opp = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_opp)
        _, c_out = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], inp[1], time_frac=inp[2], self_id=sid_mb, opp_id=inp[3])),
            None, (c_in, c_opp, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        last_out = critic.apply(cp, last_in, last_opp, time_frac=ltf, self_id=sid_n, opp_id=opp_env_ids)

        probs_b = c_out.reshape((T, N, 4))
        ret_p_b = simplex4_td_lambda(raw_rew_b, done_b, probs_b, last_out, args.gamma, args.gae_lambda)
        w_e = simplex4_reward_weights(draw_rew, step_c, args.gamma)
        val_b = jnp.einsum("tbk,k->tb", probs_b, w_e)
        ret_b = jnp.einsum("tbk,k->tb", ret_p_b, w_e)
        adv_b = ret_b - val_b
        f_target = flat(ret_p_b)

        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
        f_adv = flat(adv_n)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (
                jax.tree.map(shuf, f_in), jax.tree.map(shuf, f_opp),
                shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_target),
            )
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mopp, mtf, moid, ma, mlp, madv, mtarg = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(actor.apply(p, mi), ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 1.0 - args.clip_param, 1.0 + args.clip_param)))
                    return pg - ent_coef * jnp.mean(ent), jnp.mean(ent)
                def cl(p):
                    lg = critic.apply(p, mi, mopp, time_frac=mtf, self_id=sid_mb, opp_id=moid, return_logits=True)
                    vl = simplex4_cross_entropy_loss(lg, mtarg)
                    return vl, vl
                (_, entm), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ga = jax.tree.map(lambda g: g * actor_scale, ga)
                ua, oa3 = tx_a.update(ga, oa3, ap3); uc, oc3 = tx_c.update(gc, oc3, cp3)
                ap_out = jax.tree.map(lambda p, u_: p + actor_scale * u_, ap3, ua)
                return (ap_out, optax.apply_updates(cp3, uc), oa3, oc3), entm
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
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpts", nargs="+", required=True)
    ap.add_argument("--inject-exploiters", nargs="*", default=[])
    ap.add_argument("--inject-classic-exploiters", nargs="*", default=[], help="Classic-only assassins forced ro=0.0")
    ap.add_argument("--total-rounds", type=int, default=360)
    ap.add_argument("--main-updates-per-round", type=int, default=16)
    ap.add_argument("--exp-updates-per-round", type=int, default=12)
    # Exact power-of-2 Main geometry: 384x2 SP + 9x128 Opp + 128 Anchor = 2,048 streams!
    ap.add_argument("--num-envs", type=int, default=1664)
    ap.add_argument("--sp-envs", type=int, default=384)
    ap.add_argument("--anchor-envs", type=int, default=128)
    ap.add_argument("--num-slots", type=int, default=9)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--exp-num-envs", type=int, default=2048)
    ap.add_argument("--exp-num-slots", type=int, default=8)
    ap.add_argument("--exp-minibatch-size", type=int, default=2048)
    # Optimization
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=7e-5)
    ap.add_argument("--lr-min-ratio", type=float, default=0.30)
    ap.add_argument("--exp-lr", type=float, default=1.3e-4)
    ap.add_argument("--critic-lr", type=float, default=1.0e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.80)
    ap.add_argument("--clip-param", type=float, default=0.15)
    ap.add_argument("--grad-clip", type=float, default=0.5)
    ap.add_argument("--ent-coef", type=float, default=0.0008)
    ap.add_argument("--ent-coef-end", type=float, default=0.0003)
    ap.add_argument("--exp-ent-coef", type=float, default=0.0007)
    # Complementary Dual-Main & Exploiter Reward Weights (parameter-free on simplex4_sym!)
    ap.add_argument("--main0-draw-reward", type=float, default=0.0)
    ap.add_argument("--main0-step-cost", type=float, default=0.0)
    ap.add_argument("--main1-draw-reward", type=float, default=-0.04)
    ap.add_argument("--main1-step-cost", type=float, default=3e-5)
    ap.add_argument("--exp-draw-reward", type=float, default=-0.20)
    ap.add_argument("--exp-step-cost", type=float, default=2e-4)
    # League dynamics
    ap.add_argument("--random-orbit-prob", type=float, default=0.58)
    ap.add_argument("--asym-res-prob", type=float, default=0.15)
    ap.add_argument("--max-pool-size", type=int, default=180)
    ap.add_argument("--snapshot-every-rounds", type=int, default=4)
    ap.add_argument("--persist-snap-every", type=int, default=8)
    ap.add_argument("--exp-max-rounds", type=int, default=24)
    ap.add_argument("--exp-win-thresh", type=float, default=0.55)
    ap.add_argument("--switch-every", type=int, default=16)
    ap.add_argument("--pfsp-mode", choices=["draw_aware", "win_only", "hybrid"], default="hybrid")
    ap.add_argument("--eval-every-rounds", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=256)
    ap.add_argument("--exp-classic-ckpt", type=str, default=None)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    assert args.num_slots >= 7, "Need >= 7 slots (4 live + exp_pool + full_pool + latest)"
    assert args.max_pool_size + 16 <= 200, "Keep total IDs <= 200 for exact RLlib MAX_OPPONENTS=200 parity!"

    with open(args.init_ckpts[0], "rb") as f:
        ck0_data = pickle.load(f)
    base_cfg_d = dict(ck0_data["arch_cfg"])
    base_cfg_d.update({
        "max_opponents": 200,
        "critic_mode": "simplex4_sym",
        "critic_head": "simplex4",
        "unified_agent_id": True,
        "use_opp_id": True,
        "critic_layers": 2,
        "critic_ff_dim": 384,
    })
    cfg = ArchConfig(**base_cfg_d)

    N, T, G = args.num_envs, args.rollout_steps, args.num_slots
    N_exp, G_exp = args.exp_num_envs, args.exp_num_slots
    steps_per_round = (2 * args.main_updates_per_round * N * T) + (4 * args.exp_updates_per_round * N_exp * T)

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({**vars(args), "arch_cfg": dataclasses.asdict(cfg)}, indent=2))
    metrics_path = run_dir / "metrics.jsonl"

    benchmarks = load_all_heldout_benchmarks()
    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed + 7)
    critic = SpaceWarCritic(cfg)

    learner_envs = 2 * args.sp_envs + (N - args.sp_envs - args.anchor_envs) + args.anchor_envs
    num_mbs = (T * learner_envs) // args.minibatch_size
    main_grad_steps = args.total_rounds * args.main_updates_per_round * args.ppo_epochs * num_mbs
    main_lr = optax.cosine_decay_schedule(args.lr, max(main_grad_steps, 1), alpha=args.lr_min_ratio)

    tx_a_main = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(main_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_a_exp = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.exp_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_c = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.critic_lr, eps=1e-5, weight_decay=args.weight_decay))

    update_main_fn, reset_main_slots = build_main_update_fn(cfg, args, tx_a_main, tx_c)
    update_exp_fn, reset_exp_slots = build_exploiter_update_fn(cfg, args, tx_a_exp, tx_c)

    @jax.jit
    def set_pool_row(buf, p, idx):
        return jax.tree.map(lambda b, x: b.at[idx].set(x), buf, p)

    @jax.jit
    def gather_pool_rows(buf, indices):
        return jax.tree.map(lambda b: b[indices], buf)

    max_pool = args.max_pool_size
    seed_aps, seed_cps = [], []
    for pth in args.init_ckpts:
        with open(pth, "rb") as f:
            ck = pickle.load(f)
            seed_aps.append(jax.tree.map(jnp.asarray, ck["actor_params"]))
            seed_cps.append(ck.get("critic_params"))

    pool_buf = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (max_pool,) + x.shape).copy(), seed_aps[0])
    pool_meta: List[Dict[str, Any]] = []
    for i, ap_i in enumerate(seed_aps):
        pool_buf = set_pool_row(pool_buf, ap_i, i)
        pool_meta.append({"slot": i, "snap_id": i, "name": f"seed_{i}", "role": "seed", "round": 0, "classic_only": False})

    for j, epth in enumerate(args.inject_exploiters):
        if len(pool_meta) >= max_pool - 12:
            break
        with open(epth, "rb") as f:
            eck = pickle.load(f)
        sl = len(pool_meta)
        pool_buf = set_pool_row(pool_buf, jax.tree.map(jnp.asarray, eck["actor_params"]), sl)
        pool_meta.append({"slot": sl, "snap_id": sl, "name": f"inj_rt_{j}", "role": "exp_injected", "round": 0, "classic_only": False})

    for j, epth in enumerate(args.inject_classic_exploiters):
        if len(pool_meta) >= max_pool - 8:
            break
        with open(epth, "rb") as f:
            eck = pickle.load(f)
        sl = len(pool_meta)
        pool_buf = set_pool_row(pool_buf, jax.tree.map(jnp.asarray, eck["actor_params"]), sl)
        pool_meta.append({"slot": sl, "snap_id": sl, "name": f"inj_rtc_{j}", "role": "exp_classic_inj", "round": 0, "classic_only": True})

    num_protected = len(pool_meta)
    next_snap_id = len(pool_meta)

    def _init_or_merge_critic(raw_cp, kc):
        st0 = reset_1v1(kc, 0.0)
        o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
        fresh_cp = critic.init(
            kc, o0, o1, time_frac=jnp.zeros((1,)),
            self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32),
        )
        if raw_cp is None:
            return fresh_cp
        def _merge(f_node, r_node):
            if isinstance(f_node, dict) and isinstance(r_node, dict):
                return {k: (_merge(v, r_node[k]) if k in r_node else v) for k, v in f_node.items()}
            if hasattr(f_node, "shape") and hasattr(r_node, "shape"):
                r_arr = jnp.asarray(r_node)
                if f_node.shape == r_arr.shape:
                    return r_arr
                if f_node.ndim == 2 and r_arr.ndim == 2 and f_node.shape[1] == r_arr.shape[1]:
                    nc = min(f_node.shape[0], r_arr.shape[0])
                    return f_node.at[:nc].set(r_arr[:nc])
            return f_node
        return _merge(fresh_cp, raw_cp)

    rng, kc_sh = jax.random.split(rng)
    shared_cp = _init_or_merge_critic(seed_cps[0] if seed_cps else None, kc_sh)
    for uid in range(1, 6):
        shared_cp = init_critic_id_row(shared_cp, target_id=uid, source_id=0)
    for s_idx in range(len(pool_meta)):
        shared_cp = init_critic_id_row(shared_cp, target_id=s_idx + 10, source_id=0)
    shared_opt_c = tx_c.init(shared_cp)

    def make_learner(name, role, ckpt_path, self_id, is_exp, ro_prob, draw_r=0.0, step_c=0.0, vf_warm=0):
        nonlocal rng
        with open(ckpt_path, "rb") as f:
            ck = pickle.load(f)
        ap_l = jax.tree.map(jnp.asarray, ck["actor_params"])
        rng, ke = jax.random.split(rng)
        tx_a = tx_a_exp if is_exp else tx_a_main
        n_env = N_exp if is_exp else N
        g_cnt = G_exp if is_exp else G
        sts = jax.vmap(lambda k: reset_1v1(k, ro_prob, args.asym_res_prob))(jax.random.split(ke, n_env))
        lrn = Learner(name, role, ap_l, shared_cp, tx_a.init(ap_l), shared_opt_c, sts,
                      np.zeros(g_cnt, dtype=np.int32), self_id, ro_prob, draw_r, step_c)
        lrn.warmup_updates_left = vf_warm
        return lrn

    ck0 = args.init_ckpts[0]
    ck1 = args.init_ckpts[1] if len(args.init_ckpts) > 1 else ck0
    ck2 = args.init_ckpts[2] if len(args.init_ckpts) > 2 else ck0

    ro_m0 = max(0.45, args.random_orbit_prob - 0.05)
    ro_m1 = min(0.68, args.random_orbit_prob + 0.04)
    head_upgraded = (ck0_data["arch_cfg"].get("critic_head", "scalar") != "simplex4")
    init_warm = 6 if head_upgraded else 0
    mains = [
        make_learner("main_0", "main", ck0, 0, False, ro_m0, args.main0_draw_reward, args.main0_step_cost, init_warm),
        make_learner("main_1", "main", ck1, 1, False, ro_m1, args.main1_draw_reward, args.main1_step_cost, init_warm),
    ]
    exp_persist = make_learner("exp_persist", "exp_persist", ck2, 2, True, 0.55, args.exp_draw_reward, args.exp_step_cost, 0)
    exp_classic = make_learner("exp_classic", "exp_classic", args.exp_classic_ckpt or ck0, 3, True, 0.0, -0.15, 1.5e-4, 0)
    exp_reset = make_learner("exp_reset", "exp_reset", ck1, 4, True, 0.50, 0.0, 0.0, 0)
    exp_league = make_learner("exp_league", "exp_league", ck2, 5, True, 0.50, -0.10, 1e-4, 0)
    all_learners = mains + [exp_persist, exp_classic, exp_reset, exp_league]

    st_w = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    st_d = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    st_l = {a.name: np.zeros(max_pool, dtype=np.float64) for a in all_learners}
    nash_slot_weights = np.zeros(max_pool, dtype=np.float64)

    def add_snapshot(prefix: str, role: str, ap_s, rnd: int, parent_self_id: int, classic_only: bool = False):
        nonlocal pool_buf, next_snap_id, shared_cp
        K = len(pool_meta)
        if K < max_pool:
            slot = K
            pool_meta.append({"slot": slot, "snap_id": next_snap_id, "name": f"{prefix}_r{rnd:03d}", "role": role, "round": rnd, "classic_only": classic_only})
        else:
            best_sc, slot = -1.0, num_protected
            for i in range(num_protected, max_pool):
                if (rnd - pool_meta[i]["round"] < 16) or (nash_slot_weights[i] > 0.015):
                    continue
                ws = sum(st_w[m.name][i] for m in mains)
                ds = sum(st_d[m.name][i] for m in mains)
                ls = sum(st_l[m.name][i] for m in mains)
                sc = (ws + 0.5 * ds + 0.5) / (ws + ds + ls + 1.0)
                if sc > best_sc:
                    best_sc, slot = sc, i
            pool_meta[slot] = {"slot": slot, "snap_id": next_snap_id, "name": f"{prefix}_r{rnd:03d}", "role": role, "round": rnd, "classic_only": classic_only}
        next_snap_id += 1
        pool_buf = set_pool_row(pool_buf, ap_s, slot)
        shared_cp = init_critic_id_row(shared_cp, target_id=slot + 10, source_id=parent_self_id)
        for a in all_learners:
            st_w[a.name][slot] = st_d[a.name][slot] = st_l[a.name][slot] = 0.0
            a.critic_params = shared_cp
        nash_slot_weights[slot] = 0.0
        print(f"  [LEAGUE] +snap {pool_meta[slot]['name']} ({role}, cl={classic_only}) -> slot={slot} (pool={len(pool_meta)})", flush=True)

    def pick_pool_index(learner_name: str, allowed_indices: List[int], use_nash: bool = True) -> int:
        idx = np.array(allowed_indices, dtype=np.int32)
        w = st_w[learner_name][idx]; d = st_d[learner_name][idx]; l = st_l[learner_name][idx]
        tot = w + d + l + 2.0
        sc = (w + 0.5 * d + 1.0) / tot
        lr_ = (l + 1.0) / tot
        wh = ((1.0 - sc) ** 2 + 0.02) if args.pfsp_mode == "draw_aware" else (lr_ ** 2 + 0.02)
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

    def build_main_slot_params_and_ros(m: Learner, other_m: Learner):
        """
        9 Opponent Slots for Main (128 envs each = 1,152 opp envs -> 2,048 exact power-of-2 streams!):
          slot 0: live other_main (ro=0.50)
          slot 1: live exp_persist (ro=0.50)
          slot 2: live exp_classic (EVERY round, forced ro=0.00!)
          slot 3: live exp_reset (EVERY round, ro=0.50)
          slots 4..5: Exploiter Pool via Hard-PFSP (forced ro=0.0 if classic_only snap else 0.45)
          slots 6..G-2: Full Pool via Dual-Mode Nash-PSRO + Hybrid PFSP (forced ro=0.0 if classic_only else 0.50)
          slot G-1: Latest snapshot (forced ro=0.0 if classic_only else 0.50)
        """
        pool_slots_idx = jnp.asarray(m.slot_pool_idx[4:], dtype=jnp.int32)
        gathered = gather_pool_rows(pool_buf, pool_slots_idx)  # (G-4, ...)
        s0 = jax.tree.map(lambda x: x[None, ...], other_m.actor_params)
        s1 = jax.tree.map(lambda x: x[None, ...], exp_persist.actor_params)
        s2 = jax.tree.map(lambda x: x[None, ...], exp_classic.actor_params)
        s3 = jax.tree.map(lambda x: x[None, ...], exp_reset.actor_params)
        stacked = jax.tree.map(lambda a, b, c, d, e: jnp.concatenate([a, b, c, d, e], axis=0), s0, s1, s2, s3, gathered)
        ids = jnp.array(
            [other_m.self_id, exp_persist.self_id, exp_classic.self_id, exp_reset.self_id]
            + [int(x) + 10 for x in m.slot_pool_idx[4:]],
            dtype=jnp.int32,
        )
        ros = [0.50, 0.50, 0.00, 0.50]
        for g in range(4, G):
            si = int(m.slot_pool_idx[g])
            is_cl = pool_meta[si].get("classic_only", False)
            ros.append(0.00 if is_cl else (0.45 if g in (4, 5) else 0.50))
        return stacked, ids, jnp.array(ros, dtype=jnp.float32)

    def reset_exploiter_learner(exp: Learner, to_seed: bool):
        nonlocal shared_cp
        if to_seed and len(seed_aps) > 0:
            s_i = int(np_rng.integers(0, len(seed_aps)))
            src_ap = seed_aps[s_i]
            src_id = s_i + 10
        else:
            m_src = mains[int(np_rng.integers(0, len(mains)))]
            src_ap = m_src.actor_params
            src_id = m_src.self_id
        exp.actor_params = jax.tree.map(lambda x: x.copy(), src_ap)
        exp.opt_a = tx_a_exp.init(exp.actor_params)
        exp.rounds_since_reset = 0
        shared_cp = init_critic_id_row(shared_cp, target_id=exp.self_id, source_id=src_id)
        exp.critic_params = shared_cp
        exp.opt_c = shared_opt_c
        exp.warmup_updates_left = 0
        st_w[exp.name][:] = st_d[exp.name][:] = st_l[exp.name][:] = 0.0

    for mi, m in enumerate(mains):
        m.slot_pool_idx[:] = np.arange(G) % len(pool_meta)
        _, _, init_ros = build_main_slot_params_and_ros(m, mains[1 - mi])
        rng, kr = jax.random.split(rng)
        m.states = reset_main_slots(m.states, jnp.ones((G,), jnp.bool_), kr, jnp.asarray(m.ro_prob, jnp.float32), init_ros)
    exp_league.slot_pool_idx[:] = np.arange(G_exp) % len(pool_meta)

    t_start = time.time()
    total_env_steps = 0
    best_comb_elo = -1e9
    best_fortress_min = -1e9
    exp_reset_toggle = 0

    print(f"[CI-LEAGUE] {args.run_id}: {args.total_rounds}r (~{args.total_rounds*steps_per_round/1e9:.2f}B steps) | "
          f"seeds={len(seed_aps)} inj_rt={len(args.inject_exploiters)}+{len(args.inject_classic_exploiters)}c | "
          f"N_main={N}(2048 streams, G={G}) T={T} lam={args.gae_lambda} | "
          f"m0(dr={args.main0_draw_reward},ro={ro_m0:.2f}) m1(dr={args.main1_draw_reward},ro={ro_m1:.2f})", flush=True)

    for rnd in range(1, args.total_rounds + 1):
        frac = min(1.0, (rnd - 1) / max(args.total_rounds - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)

        all_idx = list(range(len(pool_meta)))
        exp_idx = [m_["slot"] for m_ in pool_meta if m_["role"].startswith("exp_")]
        step_gap = max(args.switch_every // max(G - 4, 1), 1)

        # Gentle ONCE-PER-ROUND pool stats decay (fixes carbon_sw's 0.99^16 over-decay!)
        for a in all_learners:
            st_w[a.name] *= 0.95
            st_d[a.name] *= 0.95
            st_l[a.name] *= 0.95

        # 1. Train Main Agents
        main_logs = {}
        for mi, m in enumerate(mains):
            m.critic_params, m.opt_c = shared_cp, shared_opt_c
            other_m = mains[1 - mi]
            ro_j = jnp.asarray(m.ro_prob, jnp.float32)
            dr_m = jnp.asarray(m.draw_reward, jnp.float32)
            sc_m = jnp.asarray(m.step_cost, jnp.float32)
            ent_a, ev_a, kl_a, spd_a, spt_a = [], [], [], 0.0, 0.0
            for u_i in range(args.main_updates_per_round):
                glob_u = (rnd - 1) * args.main_updates_per_round + u_i
                sw_mask = np.zeros(G, dtype=bool)
                if glob_u > 0 and len(pool_meta) > 1:
                    for g in range(4, G):
                        if (glob_u % args.switch_every) == ((g - 4) * step_gap) % args.switch_every:
                            if g in (4, 5) and exp_idx:
                                new_idx = pick_pool_index(m.name, exp_idx, use_nash=False)
                            elif g == G - 1:
                                new_idx = len(pool_meta) - 1
                            else:
                                new_idx = pick_pool_index(m.name, all_idx, use_nash=True)
                            if new_idx != m.slot_pool_idx[g]:
                                m.slot_pool_idx[g] = new_idx
                                sw_mask[g] = True
                opp_p, opp_ids, slot_ros = build_main_slot_params_and_ros(m, other_m)
                if sw_mask.any():
                    rng, kr = jax.random.split(rng)
                    m.states = reset_main_slots(m.states, jnp.asarray(sw_mask), kr, ro_j, slot_ros)

                a_sc_m = jnp.asarray(0.0 if m.warmup_updates_left > 0 else 1.0, jnp.float32)
                if m.warmup_updates_left > 0:
                    m.warmup_updates_left -= 1
                rng, ku = jax.random.split(rng)
                m.actor_params, m.critic_params, m.opt_a, m.opt_c, m.states, met = update_main_fn(
                    m.actor_params, m.critic_params, m.opt_a, m.opt_c, opp_p, opp_ids, slot_ros,
                    jnp.asarray(m.self_id, jnp.int32), m.states, ku, cur_ent, ro_j, a_sc_m, dr_m, sc_m,
                )
                total_env_steps += N * T
                m.steps += N * T
                sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
                for g in range(4, G):
                    si = int(m.slot_pool_idx[g])
                    st_w[m.name][si] += float(sw[g]); st_d[m.name][si] += float(sd[g]); st_l[m.name][si] += float(sl[g])
                ent_a.append(float(met["entropy"])); ev_a.append(float(met["explained_var"])); kl_a.append(float(met["approx_kl"]))
                spd_a += float(met["sp_d"]); spt_a += float(met["sp_t"])
            shared_cp, shared_opt_c = m.critic_params, m.opt_c
            main_logs[m.name] = (float(np.mean(ent_a)), float(np.mean(ev_a)), float(np.mean(kl_a)), spd_a / max(spt_a, 1.0))

        # 2. Train Live Main Exploiters (`exp_persist`, `exp_classic`, `exp_reset`)
        m0_4 = [mains[0].actor_params] * (G_exp // 2)
        m1_4 = [mains[1].actor_params] * (G_exp - G_exp // 2)
        live_mains_stack = jax.tree.map(lambda *xs: jnp.stack(xs, 0), *(m0_4 + m1_4))
        live_mains_ids = jnp.array([0] * (G_exp // 2) + [1] * (G_exp - G_exp // 2), jnp.int32)

        def run_exp_vs_mains(exp_l: Learner):
            nonlocal rng, total_env_steps, shared_cp, shared_opt_c
            exp_l.critic_params, exp_l.opt_c = shared_cp, shared_opt_c
            ew = ed = el = 0.0
            ro_e = jnp.asarray(exp_l.ro_prob, jnp.float32)
            dr_j = jnp.asarray(exp_l.draw_reward, jnp.float32)
            sc_j = jnp.asarray(exp_l.step_cost, jnp.float32)
            for _ in range(args.exp_updates_per_round):
                a_sc = jnp.asarray(0.0 if exp_l.warmup_updates_left > 0 else 1.0, jnp.float32)
                if exp_l.warmup_updates_left > 0:
                    exp_l.warmup_updates_left -= 1
                rng, ku = jax.random.split(rng)
                exp_l.actor_params, exp_l.critic_params, exp_l.opt_a, exp_l.opt_c, exp_l.states, met = update_exp_fn(
                    exp_l.actor_params, exp_l.critic_params, exp_l.opt_a, exp_l.opt_c,
                    live_mains_stack, live_mains_ids, jnp.asarray(exp_l.self_id, jnp.int32),
                    exp_l.states, ku, jnp.asarray(args.exp_ent_coef, jnp.float32), ro_e, a_sc, dr_j, sc_j,
                )
                total_env_steps += N_exp * T
                exp_l.steps += N_exp * T
                ew += float(np.sum(met["slot_w"])); ed += float(np.sum(met["slot_d"])); el += float(np.sum(met["slot_l"]))
            shared_cp, shared_opt_c = exp_l.critic_params, exp_l.opt_c
            exp_l.rounds_since_reset += 1
            return (ew + 0.5 * ed) / max(ew + ed + el, 1.0)

        ep_sc = run_exp_vs_mains(exp_persist)
        ec_sc = run_exp_vs_mains(exp_classic)
        er_sc = run_exp_vs_mains(exp_reset)

        # 3. Train League Exploiter (`exp_league`)
        exp_league.critic_params, exp_league.opt_c = shared_cp, shared_opt_c
        lw = ld = ll = 0.0
        ro_le = jnp.asarray(exp_league.ro_prob, jnp.float32)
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
                exp_league.states = reset_exp_slots(exp_league.states, jnp.asarray(sw_m), kr, ro_le)
            gath = gather_pool_rows(pool_buf, jnp.asarray(exp_league.slot_pool_idx[2:], jnp.int32))
            le_p = jax.tree.map(lambda a, b, c: jnp.concatenate([a[None], b[None], c], 0), mains[0].actor_params, mains[1].actor_params, gath)
            le_ids = jnp.array([0, 1] + [int(x) + 10 for x in exp_league.slot_pool_idx[2:]], jnp.int32)
            rng, ku = jax.random.split(rng)
            exp_league.actor_params, exp_league.critic_params, exp_league.opt_a, exp_league.opt_c, exp_league.states, met = update_exp_fn(
                exp_league.actor_params, exp_league.critic_params, exp_league.opt_a, exp_league.opt_c,
                le_p, le_ids, jnp.asarray(exp_league.self_id, jnp.int32),
                exp_league.states, ku, jnp.asarray(args.exp_ent_coef, jnp.float32), ro_le, jnp.asarray(1.0, jnp.float32),
                jnp.asarray(exp_league.draw_reward, jnp.float32), jnp.asarray(exp_league.step_cost, jnp.float32),
            )
            total_env_steps += N_exp * T
            exp_league.steps += N_exp * T
            sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
            for g in range(2, G_exp):
                si = int(exp_league.slot_pool_idx[g])
                st_w[exp_league.name][si] += float(sw[g]); st_d[exp_league.name][si] += float(sd[g]); st_l[exp_league.name][si] += float(sl[g])
            lw += float(sw.sum()); ld += float(sd.sum()); ll += float(sl.sum())
        shared_cp, shared_opt_c = exp_league.critic_params, exp_league.opt_c
        for a in all_learners:
            a.critic_params = shared_cp
        exp_league.rounds_since_reset += 1
        el_sc = (lw + 0.5 * ld) / max(lw + ld + ll, 1.0)

        # 4. Snapshot & Exploiter Reset Schedule
        if rnd % args.snapshot_every_rounds == 0:
            add_snapshot("main0", "main", mains[0].actor_params, rnd, 0, classic_only=False)
            add_snapshot("main1", "main", mains[1].actor_params, rnd, 1, classic_only=False)
        if rnd % args.persist_snap_every == 0:
            add_snapshot("expp", "exp_persist", exp_persist.actor_params, rnd, 2, classic_only=False)
        if (ec_sc >= 0.545 and exp_classic.rounds_since_reset >= 4) or (exp_classic.rounds_since_reset >= args.exp_max_rounds):
            add_snapshot("expc", "exp_classic", exp_classic.actor_params, rnd, 3, classic_only=True)
            reset_exploiter_learner(exp_classic, to_seed=False)
        if (er_sc >= args.exp_win_thresh and exp_reset.rounds_since_reset >= 4) or (exp_reset.rounds_since_reset >= args.exp_max_rounds):
            add_snapshot("expr", "exp_reset", exp_reset.actor_params, rnd, 4, classic_only=False)
            exp_reset_toggle += 1
            reset_exploiter_learner(exp_reset, to_seed=(exp_reset_toggle % 3 == 0))
        if (el_sc >= (args.exp_win_thresh + 0.05) and exp_league.rounds_since_reset >= 4) or (exp_league.rounds_since_reset >= args.exp_max_rounds + 4):
            add_snapshot("expl", "exp_league", exp_league.actor_params, rnd, 5, classic_only=False)
            reset_exploiter_learner(exp_league, to_seed=True)

        elapsed = time.time() - t_start
        sps = total_env_steps / max(elapsed, 1e-6)
        rec: Dict[str, Any] = {
            "round": rnd, "env_steps": total_env_steps, "elapsed_sec": round(elapsed, 1), "env_sps": round(sps, 0),
            "m0_ent": round(main_logs["main_0"][0], 3), "m0_ev": round(main_logs["main_0"][1], 3),
            "m0_kl": round(main_logs["main_0"][2], 5), "m0_sp_dr": round(main_logs["main_0"][3], 3),
            "m1_ent": round(main_logs["main_1"][0], 3), "m1_ev": round(main_logs["main_1"][1], 3),
            "m1_kl": round(main_logs["main_1"][2], 5), "m1_sp_dr": round(main_logs["main_1"][3], 3),
            "ep_sc": round(ep_sc, 4), "ec_sc": round(ec_sc, 4), "er_sc": round(er_sc, 4), "el_sc": round(el_sc, 4),
            "pool": len(pool_meta),
        }

        if rnd % args.eval_every_rounds == 0 or rnd == args.total_rounds:
            # 24-agent Dual-Mode (Classic ro=0.0 + Random ro=1.0) Internal Nash-PSRO Solve!
            chosen_slots = []
            seen = set()
            def _pick_meta(items, k):
                for item in items:
                    if len(chosen_slots) >= 20:
                        break
                    sl = item["slot"]
                    if sl not in seen:
                        seen.add(sl); chosen_slots.append(item)
                        k -= 1
                        if k <= 0:
                            break
            _pick_meta(sorted(pool_meta, key=lambda x: nash_slot_weights[x["slot"]], reverse=True), 8)
            _pick_meta([x for x in reversed(pool_meta) if x["role"].startswith("exp_")], 6)
            _pick_meta(list(reversed(pool_meta)), 20)

            rr_names = ["main_0", "main_1", "exp_persist", "exp_classic"] + [x["name"] for x in chosen_slots]
            rr_params = [mains[0].actor_params, mains[1].actor_params, exp_persist.actor_params, exp_classic.actor_params] + [
                jax.tree.map(lambda a: a[x["slot"]], pool_buf) for x in chosen_slots
            ]
            sw_c, pay_c = eval_round_robin_same_arch_fast(rr_params, cfg, n_games=128, random_orbit_prob=0.0, seed=rnd * 37)
            sw_r, pay_r = eval_round_robin_same_arch_fast(rr_params, cfg, n_games=128, random_orbit_prob=1.0, seed=rnd * 53)
            nash_c = compute_nash_meta(pay_c)
            nash_r = compute_nash_meta(pay_r)
            nash_comb = 0.5 * nash_c + 0.5 * nash_r
            bt_c = compute_bradley_terry(rr_names, sw_c)
            bt_r = compute_bradley_terry(rr_names, sw_r)

            # Smooth Nash retention (never wipe unevaluated slots abruptly!)
            nash_slot_weights *= 0.75
            for idx_c, item in enumerate(chosen_slots):
                nash_slot_weights[item["slot"]] = float(nash_comb[4 + idx_c])

            elo_fn = lambda bt_d, k: 1200.0 + 400.0 * math.log10(max(bt_d[k], 1e-6))
            m0_elo = 0.5 * (elo_fn(bt_c, "main_0") + elo_fn(bt_r, "main_0"))
            m1_elo = 0.5 * (elo_fn(bt_c, "main_1") + elo_fn(bt_r, "main_1"))
            m0_min = float(min(
                min(sw_c[0, j] / 128.0 for j in range(len(rr_names)) if j != 0),
                min(sw_r[0, j] / 128.0 for j in range(len(rr_names)) if j != 0),
            ))
            m1_min = float(min(
                min(sw_c[1, j] / 128.0 for j in range(len(rr_names)) if j != 1),
                min(sw_r[1, j] / 128.0 for j in range(len(rr_names)) if j != 1),
            ))
            rec.update({
                "int_elo_m0": round(m0_elo, 1), "int_elo_m1": round(m1_elo, 1),
                "nash_m0": round(float(nash_comb[0]), 3), "nash_m1": round(float(nash_comb[1]), 3),
                "m0_worst_int": round(m0_min, 3), "m1_worst_int": round(m1_min, 3),
            })

            # Read-only held-out telemetry (NEVER used for selection!)
            for m in mains:
                ev_h = evaluate_heldout(
                    m.actor_params, cfg, benchmarks, n_games=args.eval_games, seed=rnd * 17,
                    subset=("pfsp", "unified_main1", "carbon_final_agent", "carbon_final_agent_apex"),
                )
                for k_e, v_e in ev_h.items():
                    rec[f"{m.name}_{k_e}"] = v_e

            save_checkpoint(run_dir / "main_0_latest.pkl", mains[0].actor_params, shared_cp, cfg, rec)
            save_checkpoint(run_dir / "main_1_latest.pkl", mains[1].actor_params, shared_cp, cfg, rec)
            save_checkpoint(run_dir / "exp_persist_latest.pkl", exp_persist.actor_params, shared_cp, cfg, rec)
            save_checkpoint(run_dir / "exp_classic_latest.pkl", exp_classic.actor_params, shared_cp, cfg, rec)

            leader = mains[0] if m0_elo >= m1_elo else mains[1]
            if max(m0_elo, m1_elo) > best_comb_elo:
                best_comb_elo = max(m0_elo, m1_elo)
                save_checkpoint(run_dir / "best_internal.pkl", leader.actor_params, shared_cp, cfg, {**rec, "leader": leader.name})

            fort = mains[0] if m0_min >= m1_min else mains[1]
            if max(m0_min, m1_min) >= best_fortress_min:
                best_fortress_min = max(m0_min, m1_min)
                save_checkpoint(run_dir / "best_fortress.pkl", fort.actor_params, shared_cp, cfg, {**rec, "fortress": fort.name})

            if rnd % args.eval_every_rounds == 0 or rnd == args.total_rounds:
                save_checkpoint(run_dir / f"main0_r{rnd:03d}.pkl", mains[0].actor_params, shared_cp, cfg, {**rec, "agent": "main_0"})
                save_checkpoint(run_dir / f"main1_r{rnd:03d}.pkl", mains[1].actor_params, shared_cp, cfg, {**rec, "agent": "main_1"})
                save_checkpoint(run_dir / f"expp_r{rnd:03d}.pkl", exp_persist.actor_params, shared_cp, cfg, {**rec, "agent": "exp_persist"})
                save_checkpoint(run_dir / f"expc_r{rnd:03d}.pkl", exp_classic.actor_params, shared_cp, cfg, {**rec, "agent": "exp_classic"})

        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        s = (f"[LG r={rnd:3d}/{args.total_rounds}] {total_env_steps/1e6:6.1f}M | {elapsed/60:5.1f}m | {sps:>7,.0f} sps | "
             f"m0(ev={rec['m0_ev']:.2f},ent={rec['m0_ent']:.2f},dr={rec['m0_sp_dr']:.2f}) "
             f"m1(ev={rec['m1_ev']:.2f},ent={rec['m1_ent']:.2f},dr={rec['m1_sp_dr']:.2f}) "
             f"ep={ep_sc:.2f} ec={ec_sc:.2f} er={er_sc:.2f} el={el_sc:.2f} p={len(pool_meta)}")
        if "int_elo_m0" in rec:
            s += (f"\n   INT: elo=({rec['int_elo_m0']:.1f},{rec['int_elo_m1']:.1f}) worst=({rec['m0_worst_int']:.2f},{rec['m1_worst_int']:.2f}) | "
                  f"HO m0: pfsp={rec['main_0_pfsp_c']:.2f}/{rec['main_0_pfsp_r']:.2f} "
                  f"um1={rec.get('main_0_unified_main1_c',0):.2f}/{rec.get('main_0_unified_main1_r',0):.2f} "
                  f"cbF={rec.get('main_0_carbon_final_agent_c',0):.2f}/{rec.get('main_0_carbon_final_agent_r',0):.2f} "
                  f"cbA={rec.get('main_0_carbon_final_agent_apex_c',0):.2f}/{rec.get('main_0_carbon_final_agent_apex_r',0):.2f} | "
                  f"m1: pfsp={rec['main_1_pfsp_c']:.2f}/{rec['main_1_pfsp_r']:.2f} "
                  f"um1={rec.get('main_1_unified_main1_c',0):.2f}/{rec.get('main_1_unified_main1_r',0):.2f} "
                  f"cbF={rec.get('main_1_carbon_final_agent_c',0):.2f}/{rec.get('main_1_carbon_final_agent_r',0):.2f} "
                  f"cbA={rec.get('main_1_carbon_final_agent_apex_c',0):.2f}/{rec.get('main_1_carbon_final_agent_apex_r',0):.2f}")
        print(s, flush=True)

    pool_host = jax.device_get(pool_buf)
    snaps_out = [(m_["name"], m_["role"], jax.tree.map(lambda a: a[m_["slot"]], pool_host)) for m_ in pool_meta]
    with (run_dir / "league_pool.pkl").open("wb") as f:
        pickle.dump({"arch_cfg": dataclasses.asdict(cfg), "snaps": snaps_out}, f)
    print(f"[CI-LEAGUE] COMPLETE {args.run_id} in {(time.time()-t_start)/60:.1f}m | {total_env_steps:,} env steps!", flush=True)


if __name__ == "__main__":
    main()
