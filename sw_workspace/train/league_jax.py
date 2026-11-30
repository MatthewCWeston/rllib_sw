#!/usr/bin/env python3
"""
Phase 2: Full AlphaStar-Style League Trainer for SpaceWar! on TPU v5e-1.
Maintains a diverse multi-agent league:
  - 2 Main Agents (main_0, main_1): train vs Self-Play + Draw-Aware Hard-PFSP + PSRO/Nash + Variance-PFSP
  - 1 Main Exploiter (main_exp): hunts vulnerabilities in current Main Agents, snapshots to league & resets
  - 1 League Exploiter (league_exp): hunts systemic blind spots across the entire historical league
Periodically solves exact round-robin Nash equilibrium & Bradley-Terry ratings on TPU,
and tracks strict held-out progress against checkpoints_release/{pfsp, 1111, 1110} + scripted bots.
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
    auto_reset_step_1v1,
    get_both_obs,
    reset_1v1,
    scripted_rusher_bot,
    scripted_sniper_bot,
)
from eval.tournament_jax import (
    PolicyAgent,
    compute_bradley_terry,
    compute_nash_meta,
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
from train.ppo_jax import (
    compute_gae,
    evaluate_against_benchmarks,
    load_checkpoint,
    make_policy_agent_from_params,
    save_checkpoint,
)


class LearnerSlot:
    """Holds one active learning agent (Main, Main Exploiter, or League Exploiter)."""
    def __init__(self, name: str, role: str, actor_params, critic_params, opt_a, opt_c, states, carries0, carries1, slot_id: int):
        self.name = name
        self.role = role  # "main", "main_exp", "league_exp"
        self.actor_params = actor_params
        self.critic_params = critic_params
        self.opt_a = opt_a
        self.opt_c = opt_c
        self.states = states
        self.carries0 = carries0
        self.carries1 = carries1
        self.slot_id = slot_id
        self.steps_trained = 0
        self.rounds_since_reset = 0


class LeagueSnapshot:
    def __init__(self, snap_id: int, name: str, role: str, actor_params, created_round: int):
        self.snap_id = snap_id
        self.name = name
        self.role = role
        self.actor_params = actor_params
        self.created_round = created_round


def build_compiled_learner_step(arch_cfg: ArchConfig, args, tx_a, tx_c):
    """
    Build ONE shared XLA-compiled PPO+PFSP update function reused across all learners
    (main_0, main_1, main_exp, league_exp) — zero duplicate XLA compilations!
    """
    actor = SpaceWarActor(arch_cfg)
    critic = SpaceWarCritic(arch_cfg)

    N = args.num_envs
    T = args.rollout_steps
    G = 8
    N_sp = args.sp_envs  # e.g., 256 or 512; for exploiters we pass target main in opp_slots too
    N_opp_total = N - N_sp
    assert N_opp_total % G == 0
    N_g = N_opp_total // G
    half_g = N_g // 2
    main_is_p0_slot = jnp.tile(
        jnp.concatenate([jnp.ones(half_g, dtype=jnp.bool_), jnp.zeros(N_g - half_g, dtype=jnp.bool_)]), G
    )

    learner_envs = 2 * N_sp + N_opp_total
    batch_size = T * learner_envs
    mb_size = args.minibatch_size
    assert batch_size % mb_size == 0
    num_mbs = batch_size // mb_size

    @jax.jit
    def update_step(
        actor_params, critic_params, opt_a, opt_c,
        opp_slot_params, opp_slot_ids,  # pytree with dim G, int32 (G,)
        sp_partner_params,              # actor_params for self-play slice (self for Mains, target Main for Main Exploiter!)
        self_id_scalar,                 # int32 ()
        sp_partner_id_scalar,           # int32 () (equals self_id for Mains; target_main.slot_id for Exploiters!)
        sp_train_both: jnp.ndarray,     # bool (): True for Mains (both sides learn), False for Exploiters (P1 masked out)
        states, carries0, carries1,
        rng,
        ent_coef: jnp.ndarray,
        ro_prob: jnp.ndarray,
    ):
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        self_id_sp = jnp.full((N_sp,), self_id_scalar, dtype=jnp.int32)
        sp_partner_id_sp = jnp.full((N_sp,), sp_partner_id_scalar, dtype=jnp.int32)
        self_id_opp = jnp.full((N_opp_total,), self_id_scalar, dtype=jnp.int32)
        # If sp_train_both is False (exploiter playing vs target main in SP slice too), mask out P1's loss!
        sp_p1_mask = jnp.where(sp_train_both, 1.0, 0.0)

        def step_fn(carry, _):
            st, hc0, hc1, key = carry
            k_sp0, k_sp1, k_op_m, k_op_o, ks, key = jax.random.split(key, 6)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            t_frac = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)

            # A) SP/Primary slice [0:N_sp]: P0 = learner, P1 = sp_partner (self for main, target main for exploiter)
            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            sp_tf = t_frac[:N_sp]
            sp_hc0, sp_hc1 = hc0[:N_sp], hc1[:N_sp]

            lg_sp0, nhc_sp0 = actor.apply(actor_params, sp_o0, carry=sp_hc0 if arch_cfg.use_gru else None)
            lg_sp1, nhc_sp1 = actor.apply(sp_partner_params, sp_o1, carry=sp_hc1 if arch_cfg.use_gru else None)
            a_sp0, raw_sp0, lp_sp0 = sample_action_and_logp(lg_sp0, k_sp0, arch_cfg.action_mode)
            a_sp1, raw_sp1, lp_sp1 = sample_action_and_logp(lg_sp1, k_sp1, arch_cfg.action_mode)

            vf_sp0 = hl_gauss_value(critic.apply(critic_params, sp_o0, sp_o1, time_frac=sp_tf, self_id=self_id_sp, opp_id=sp_partner_id_sp), arch_cfg)
            vf_sp1 = -vf_sp0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(critic_params, sp_o1, sp_o0, time_frac=sp_tf, self_id=sp_partner_id_sp, opp_id=self_id_sp), arch_cfg)

            # B) Opponent-slot slice [N_sp:N]
            op_o0 = jax.tree.map(lambda x: x[N_sp:], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:], obs1)
            op_tf = t_frac[N_sp:]
            op_hc0, op_hc1 = hc0[N_sp:], hc1[N_sp:]

            def pick(x0, x1, m):
                mm = m.reshape((N_opp_total,) + (1,) * (x0.ndim - 1))
                return jnp.where(mm, x0, x1)

            main_obs = jax.tree.map(lambda a, b: pick(a, b, main_is_p0_slot), op_o0, op_o1)
            opp_obs = jax.tree.map(lambda a, b: pick(b, a, main_is_p0_slot), op_o0, op_o1)
            main_hc = pick(op_hc0, op_hc1, main_is_p0_slot)
            opp_hc = pick(op_hc1, op_hc0, main_is_p0_slot)

            lg_m, nhc_m = actor.apply(actor_params, main_obs, carry=main_hc if arch_cfg.use_gru else None)
            a_m, raw_m, lp_m = sample_action_and_logp(lg_m, k_op_m, arch_cfg.action_mode)
            vf_m = hl_gauss_value(critic.apply(critic_params, main_obs, opp_obs, time_frac=op_tf, self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)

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

            a0_all = jnp.concatenate([a_sp0, a_op0], axis=0)
            a1_all = jnp.concatenate([a_sp1, a_op1], axis=0)
            acts_all = jnp.stack([a0_all, a1_all], axis=1)

            s_keys = jax.random.split(ks, N)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=ro_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=True,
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

            rew_sp0 = rews[:N_sp, 0]
            rew_sp1 = rews[:N_sp, 1]
            rew_m = jnp.where(main_is_p0_slot, rews[N_sp:, 0], rews[N_sp:, 1])

            l_obs = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o0, sp_o1, main_obs)
            l_opp_obs = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o1, sp_o0, opp_obs)
            l_tf = jnp.concatenate([sp_tf, sp_tf, op_tf], axis=0)
            l_oid = jnp.concatenate([sp_partner_id_sp, self_id_sp, opp_env_ids], axis=0)
            l_act = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), raw_sp0, raw_sp1, raw_m)
            l_lp = jnp.concatenate([lp_sp0, lp_sp1, lp_m], axis=0)
            l_val = jnp.concatenate([vf_sp0, vf_sp1, vf_m], axis=0)
            l_rew = jnp.concatenate([rew_sp0, rew_sp1, rew_m], axis=0)
            l_done = jnp.concatenate([dones_all[:N_sp], dones_all[:N_sp], dones_all[N_sp:]], axis=0)
            l_wmask = jnp.concatenate([
                jnp.ones((N_sp,), dtype=jnp.float32),
                jnp.full((N_sp,), sp_p1_mask, dtype=jnp.float32),
                jnp.ones((N_opp_total,), dtype=jnp.float32),
            ], axis=0)
            l_hc = jnp.concatenate([sp_hc0, sp_hc1, main_hc], axis=0)

            op_done = dones_all[N_sp:].reshape((G, N_g)) > 0.5
            op_rew_m = rew_m.reshape((G, N_g))
            slot_w = jnp.sum(op_done & (op_rew_m > 0.5), axis=1)
            slot_l = jnp.sum(op_done & (op_rew_m < -0.5), axis=1)
            slot_d = jnp.sum(op_done & (jnp.abs(op_rew_m) <= 0.5), axis=1)

            sp_done = dones_all[:N_sp] > 0.5
            sp_w = jnp.sum(sp_done & (rew_sp0 > 0.5))
            sp_l = jnp.sum(sp_done & (rew_sp0 < -0.5))
            sp_d = jnp.sum(sp_done & (jnp.abs(rew_sp0) <= 0.5))

            trans = (l_obs, l_opp_obs, l_tf, l_oid, l_act, l_lp, l_val, l_rew, l_done, l_wmask, l_hc, slot_w, slot_d, slot_l, sp_w, sp_d, sp_l)
            return (next_st, nhc0_all, nhc1_all, key), trans

        k_roll, k_ppo = jax.random.split(rng)
        (states, carries0, carries1, _), traj = jax.lax.scan(step_fn, (states, carries0, carries1, k_roll), None, length=T)
        obs_b, opp_obs_b, tf_b, oid_b, act_b, lp_b, val_b, rew_b, done_b, wmask_b, hc_b, sw_b, sd_b, sl_b, spw_b, spd_b, spl_b = traj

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
        lv_sp0 = hl_gauss_value(critic.apply(critic_params, sp_lo0, sp_lo1, time_frac=last_tf[:N_sp], self_id=self_id_sp, opp_id=sp_partner_id_sp), arch_cfg)
        lv_sp1 = -lv_sp0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(critic_params, sp_lo1, sp_lo0, time_frac=last_tf[:N_sp], self_id=sp_partner_id_sp, opp_id=self_id_sp), arch_cfg)
        lv_m = hl_gauss_value(critic.apply(critic_params, l_main_o, l_opp_o, time_frac=last_tf[N_sp:], self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)
        last_val = jnp.concatenate([lv_sp0, lv_sp1, lv_m], axis=0)

        adv_b, ret_b = compute_gae(rew_b, val_b, done_b, last_val, args.gamma, args.gae_lambda)
        # Masked advantage standardization
        w_sum = jnp.maximum(jnp.sum(wmask_b), 1.0)
        adv_mean = jnp.sum(adv_b * wmask_b) / w_sum
        adv_var = jnp.sum(((adv_b - adv_mean) ** 2) * wmask_b) / w_sum
        adv_norm = (adv_b - adv_mean) / (jnp.sqrt(adv_var) + 1e-8)

        if arch_cfg.use_gru:
            chunk_len = 16
            num_t_chunks = T // chunk_len
            num_seq = num_t_chunks * learner_envs
            mb_seqs = mb_size // chunk_len
            num_seq_mbs = num_seq // mb_seqs

            def to_chunks(x):
                x = x.reshape((num_t_chunks, chunk_len, learner_envs) + x.shape[2:])
                x = jnp.swapaxes(x, 1, 2)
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
            c_wm = to_chunks(wmask_b)
            c_hc0 = to_chunks(hc_b)[:, 0, :]

            def ppo_epoch(carry, key):
                ap, cp, oa, oc = carry
                perm = jax.random.permutation(key, num_seq)
                shuf = lambda x: x[perm].reshape((num_seq_mbs, mb_seqs) + x.shape[1:])
                mb_data = (
                    jax.tree.map(shuf, c_obs), jax.tree.map(shuf, c_opp),
                    shuf(c_tf), shuf(c_oid), shuf(c_act), shuf(c_lp),
                    shuf(c_adv), shuf(c_ret), shuf(c_done), shuf(c_wm), shuf(c_hc0),
                )

                def mb_step(c2, mb):
                    ap2, cp2, oa2, oc2 = c2
                    m_obs, m_opp, m_tf, m_oid, m_act, m_old_lp, m_adv, m_ret, m_done, m_wm, m_hc0 = mb
                    t_obs = jax.tree.map(lambda x: jnp.swapaxes(x, 0, 1), m_obs)
                    t_done = jnp.swapaxes(m_done, 0, 1)

                    def a_loss_fn(p):
                        def seq_scan(hc, inp):
                            o_t, d_prev = inp
                            hc = jnp.where(d_prev[:, None] > 0.5, jnp.zeros_like(hc), hc)
                            lg_t, nhc = actor.apply(p, o_t, carry=hc)
                            return nhc, lg_t

                        d_prev = jnp.concatenate([jnp.zeros((1, mb_seqs), dtype=jnp.float32), t_done[:-1]], axis=0)
                        _, t_logits = jax.lax.scan(seq_scan, m_hc0, (t_obs, d_prev))
                        m_logits = jnp.swapaxes(t_logits, 0, 1)
                        new_lp, ent = action_logp_and_entropy(m_logits, m_act, arch_cfg.action_mode)
                        ratio = jnp.exp(new_lp - m_old_lp)
                        pg = jnp.maximum(-m_adv * ratio, -m_adv * jnp.clip(ratio, 1.0 - args.clip_param, 1.0 + args.clip_param))
                        ms = jnp.maximum(jnp.sum(m_wm), 1.0)
                        pg_loss = jnp.sum(pg * m_wm) / ms
                        ent_m = jnp.sum(ent * m_wm) / ms
                        kl_m = jnp.sum(((ratio - 1.0) - (new_lp - m_old_lp)) * m_wm) / ms
                        return pg_loss - ent_coef * ent_m, (pg_loss, ent_m, kl_m)

                    def c_loss_fn(p):
                        fl = lambda x: x.reshape((mb_size,) + x.shape[2:])
                        vf_out = critic.apply(
                            p, jax.tree.map(fl, m_obs), jax.tree.map(fl, m_opp),
                            time_frac=fl(m_tf),
                            self_id=jnp.full((mb_size,), self_id_scalar, dtype=jnp.int32),
                            opp_id=fl(m_oid),
                        )
                        fl_wm = fl(m_wm)
                        loss = jnp.sum(hl_gauss_loss(vf_out, fl(m_ret), arch_cfg) * fl_wm) / jnp.maximum(jnp.sum(fl_wm), 1.0)
                        return loss, loss

                    (_, (pg_l, ent_m, kl_m)), ga = jax.value_and_grad(a_loss_fn, has_aux=True)(ap2)
                    (_, vf_l), gc = jax.value_and_grad(c_loss_fn, has_aux=True)(cp2)
                    ua, oa2 = tx_a.update(ga, oa2, ap2)
                    uc, oc2 = tx_c.update(gc, oc2, cp2)
                    return (optax.apply_updates(ap2, ua), optax.apply_updates(cp2, uc), oa2, oc2), (pg_l, vf_l, ent_m, kl_m)

                (ap, cp, oa, oc), stats = jax.lax.scan(mb_step, (ap, cp, oa, oc), mb_data)
                return (ap, cp, oa, oc), jax.tree.map(jnp.mean, stats)
        else:
            flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
            f_obs = jax.tree.map(flat, obs_b)
            f_opp = jax.tree.map(flat, opp_obs_b)
            f_tf, f_oid, f_act = flat(tf_b), flat(oid_b), flat(act_b)
            f_lp, f_adv, f_ret, f_wm = flat(lp_b), flat(adv_norm), flat(ret_b), flat(wmask_b)

            def ppo_epoch(carry, key):
                ap, cp, oa, oc = carry
                perm = jax.random.permutation(key, batch_size)
                shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
                mb_data = (
                    jax.tree.map(shuf, f_obs), jax.tree.map(shuf, f_opp),
                    shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret), shuf(f_wm),
                )

                def mb_step(c2, mb):
                    ap2, cp2, oa2, oc2 = c2
                    mb_obs, mb_opp, mb_tf, mb_oid, mb_act, mb_old_lp, mb_adv, mb_ret, mb_wm = mb
                    mb_sid = jnp.full((mb_size,), self_id_scalar, dtype=jnp.int32)
                    ms = jnp.maximum(jnp.sum(mb_wm), 1.0)

                    def a_loss_fn(p):
                        logits, _ = actor.apply(p, mb_obs)
                        new_lp, ent = action_logp_and_entropy(logits, mb_act, arch_cfg.action_mode)
                        ratio = jnp.exp(new_lp - mb_old_lp)
                        pg = jnp.maximum(-mb_adv * ratio, -mb_adv * jnp.clip(ratio, 1.0 - args.clip_param, 1.0 + args.clip_param))
                        pg_loss = jnp.sum(pg * mb_wm) / ms
                        ent_m = jnp.sum(ent * mb_wm) / ms
                        kl_m = jnp.sum(((ratio - 1.0) - (new_lp - mb_old_lp)) * mb_wm) / ms
                        return pg_loss - ent_coef * ent_m, (pg_loss, ent_m, kl_m)

                    def c_loss_fn(p):
                        vf_out = critic.apply(p, mb_obs, mb_opp, time_frac=mb_tf, self_id=mb_sid, opp_id=mb_oid)
                        loss = jnp.sum(hl_gauss_loss(vf_out, mb_ret, arch_cfg) * mb_wm) / ms
                        return loss, loss

                    (_, (pg_l, ent_m, kl_m)), ga = jax.value_and_grad(a_loss_fn, has_aux=True)(ap2)
                    (_, vf_l), gc = jax.value_and_grad(c_loss_fn, has_aux=True)(cp2)
                    ua, oa2 = tx_a.update(ga, oa2, ap2)
                    uc, oc2 = tx_c.update(gc, oc2, cp2)
                    return (optax.apply_updates(ap2, ua), optax.apply_updates(cp2, uc), oa2, oc2), (pg_l, vf_l, ent_m, kl_m)

                (ap, cp, oa, oc), stats = jax.lax.scan(mb_step, (ap, cp, oa, oc), mb_data)
                return (ap, cp, oa, oc), jax.tree.map(jnp.mean, stats)

        ep_keys = jax.random.split(k_ppo, args.ppo_epochs)
        (actor_params, critic_params, opt_a, opt_c), ep_stats = jax.lax.scan(
            ppo_epoch, (actor_params, critic_params, opt_a, opt_c), ep_keys
        )
        pg_l, vf_l, ent_m, kl_m = [jnp.mean(x) for x in ep_stats]
        wm_sum = jnp.maximum(jnp.sum(wmask_b), 1.0)
        ret_mean = jnp.sum(ret_b * wmask_b) / wm_sum
        err_mean = jnp.sum((ret_b - val_b) * wmask_b) / wm_sum
        ret_var = jnp.sum(((ret_b - ret_mean) ** 2) * wmask_b) / wm_sum
        err_var = jnp.sum((((ret_b - val_b) - err_mean) ** 2) * wmask_b) / wm_sum
        ev = 1.0 - err_var / jnp.maximum(ret_var, 1e-8)
        metrics = {
            "pg_loss": pg_l, "vf_loss": vf_l, "entropy": ent_m, "approx_kl": kl_m, "explained_var": ev,
            "slot_w": jnp.sum(sw_b, axis=0), "slot_d": jnp.sum(sd_b, axis=0), "slot_l": jnp.sum(sl_b, axis=0),
            "sp_w": jnp.sum(spw_b), "sp_d": jnp.sum(spd_b), "sp_l": jnp.sum(spl_b),
        }
        return actor_params, critic_params, opt_a, opt_c, states, carries0, carries1, metrics

    return update_step


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", type=str, required=True)
    parser.add_argument("--init-ckpts", nargs="+", required=True, help="1+ seed checkpoints to bootstrap main_0, main_1, exploiters")
    parser.add_argument("--total-rounds", type=int, default=400, help="League rounds")
    parser.add_argument("--main-updates-per-round", type=int, default=15)
    parser.add_argument("--exp-updates-per-round", type=int, default=12)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--sp-envs", type=int, default=384)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--exp-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-param", type=float, default=0.2)
    parser.add_argument("--grad-clip", type=float, default=0.5)
    parser.add_argument("--ent-coef", type=float, default=0.003)
    parser.add_argument("--ent-coef-end", type=float, default=0.0005)
    parser.add_argument("--exp-ent-coef", type=float, default=0.0015)
    parser.add_argument("--exp-max-rounds", type=int, default=16)
    parser.add_argument("--exp-win-thresh", type=float, default=0.58)
    parser.add_argument("--random-orbit-prob", type=float, default=0.50)
    parser.add_argument("--asym-res-prob", type=float, default=0.15)
    parser.add_argument("--max-pool-size", type=int, default=64)
    parser.add_argument("--snapshot-every-rounds", type=int, default=4)
    parser.add_argument("--eval-every-rounds", type=int, default=10)
    parser.add_argument("--eval-games", type=int, default=256)
    parser.add_argument("--critic-mode", choices=["auto", "scalar", "hl_gauss"], default="auto")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    # Load arch_cfg from first init checkpoint (with optional critic-mode override)
    base_ckpt = load_checkpoint(Path(args.init_ckpts[0]))
    arch_cfg = ArchConfig(**base_ckpt["arch_cfg"])
    if args.critic_mode != "auto":
        arch_cfg = dataclasses.replace(arch_cfg, critic_mode=args.critic_mode, antisymmetric_critic=True, use_opp_id=True)
    run_dir = Path("/content/sw_workspace/experiments") / args.run_id
    tracker = RunTracker(run_dir, args.run_id, {**vars(args), "arch_cfg": dataclasses.asdict(arch_cfg)})

    # Held-out benchmarks (NEVER added to league pool!)
    release = Path("/content/rllib_sw/checkpoints_release")
    benchmarks = {
        "pfsp": make_release_agent("pfsp", str(release / "pfsp")),
        "1111": make_release_agent("1111", str(release / "1111")),
        "bot_sniper": make_scripted_agent("bot_sniper", scripted_sniper_bot),
    }

    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed + 7)
    actor = SpaceWarActor(arch_cfg)
    critic = SpaceWarCritic(arch_cfg)

    N = args.num_envs
    T = args.rollout_steps
    G = 8
    N_sp = args.sp_envs
    learner_envs = 2 * N_sp + (N - N_sp)
    num_mbs = (T * learner_envs) // args.minibatch_size
    main_grad_steps = args.total_rounds * args.main_updates_per_round * args.ppo_epochs * num_mbs
    main_lr = optax.cosine_decay_schedule(args.lr, max(main_grad_steps, 1), alpha=0.15)

    tx_a_main = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(main_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_c_main = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(main_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_a_exp = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.exp_lr, eps=1e-5, weight_decay=args.weight_decay))
    tx_c_exp = optax.chain(optax.clip_by_global_norm(args.grad_clip), optax.adamw(args.exp_lr, eps=1e-5, weight_decay=args.weight_decay))

    update_main_fn = build_compiled_learner_step(arch_cfg, args, tx_a_main, tx_c_main)
    update_exp_fn = build_compiled_learner_step(arch_cfg, args, tx_a_exp, tx_c_exp)

    # Find a matching-structure critic checkpoint from init_ckpts as warm-start fallback
    fallback_critic = None
    for pth in args.init_ckpts:
        _ck = load_checkpoint(Path(pth))
        if _ck["arch_cfg"].get("critic_mode") == arch_cfg.critic_mode:
            fallback_critic = _ck["critic_params"]
            break

    # Helper to initialize a LearnerSlot
    def make_learner(name: str, role: str, ckpt_path: str, slot_id: int, is_exp: bool):
        nonlocal rng
        ck = load_checkpoint(Path(ckpt_path))
        ap = jax.tree.map(lambda x: jnp.asarray(x), ck["actor_params"])
        rng, kc, ke = jax.random.split(rng, 3)
        st0 = reset_1v1(ke, random_orbit_prob=0.0)
        o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
        cp = critic.init(kc, o0, o1, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
        if jax.tree.structure(ck["critic_params"]) == jax.tree.structure(cp):
            cp = jax.tree.map(lambda x: jnp.asarray(x), ck["critic_params"])
        elif fallback_critic is not None and jax.tree.structure(fallback_critic) == jax.tree.structure(cp):
            cp = jax.tree.map(lambda x: jnp.asarray(x), fallback_critic)
            print(f"  [League] Warm-started {name}'s {arch_cfg.critic_mode} critic from compatible seed checkpoint.", flush=True)
        tx_a = tx_a_exp if is_exp else tx_a_main
        tx_c = tx_c_exp if is_exp else tx_c_main
        ekeys = jax.random.split(ke, N)
        sts = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=args.random_orbit_prob, asymmetric_res_prob=args.asym_res_prob))(ekeys)
        hc0 = jnp.zeros((N, arch_cfg.head_hidden), dtype=jnp.float32)
        hc1 = jnp.zeros((N, arch_cfg.head_hidden), dtype=jnp.float32)
        return LearnerSlot(name, role, ap, cp, tx_a.init(ap), tx_c.init(cp), sts, hc0, hc1, slot_id)

    ck0 = args.init_ckpts[0]
    ck1 = args.init_ckpts[1] if len(args.init_ckpts) > 1 else ck0
    mains = [
        make_learner("main_0", "main", ck0, 0, is_exp=False),
        make_learner("main_1", "main", ck1, 1, is_exp=False),
    ]
    main_exp = make_learner("main_exp", "main_exp", ck0, 2, is_exp=True)
    league_exp = make_learner("league_exp", "league_exp", ck1, 3, is_exp=True)

    # Seed league pool with initial checkpoints
    pool: List[LeagueSnapshot] = []
    for idx, pth in enumerate(args.init_ckpts):
        ck = load_checkpoint(Path(pth))
        pool.append(LeagueSnapshot(idx, f"seed_{idx}", "seed", jax.tree.map(lambda x: np.asarray(x), ck["actor_params"]), 0))
    num_seeds = len(pool)
    next_snap_id = len(pool)

    # Win/draw/loss stats per learner name vs snap_id
    stats_w: Dict[str, Dict[int, float]] = {a.name: {} for a in mains + [main_exp, league_exp]}
    stats_d: Dict[str, Dict[int, float]] = {a.name: {} for a in mains + [main_exp, league_exp]}
    stats_l: Dict[str, Dict[int, float]] = {a.name: {} for a in mains + [main_exp, league_exp]}
    nash_weights: Dict[int, float] = {}  # snap_id -> Nash prob (updated periodically)

    def add_snapshot(name_prefix: str, role: str, actor_params, rnd: int):
        nonlocal next_snap_id
        snap_p = jax.tree.map(lambda x: np.asarray(x), actor_params)
        snap = LeagueSnapshot(next_snap_id, f"{name_prefix}_r{rnd:03d}", role, snap_p, rnd)
        next_snap_id += 1
        if len(pool) < args.max_pool_size:
            pool.append(snap)
        else:
            # Prune easiest non-seed, non-recent, non-Nash snapshot (highest average win rate of mains against it)
            best_score, prune_i = -1.0, num_seeds
            for i in range(num_seeds, len(pool)):
                sid = pool[i].snap_id
                if rnd - pool[i].created_round < 16 or nash_weights.get(sid, 0.0) > 0.02:
                    continue
                ws = sum(stats_w[m.name].get(sid, 0.0) for m in mains)
                ds = sum(stats_d[m.name].get(sid, 0.0) for m in mains)
                ls = sum(stats_l[m.name].get(sid, 0.0) for m in mains)
                sc = (ws + 0.5 * ds + 0.5) / (ws + ds + ls + 1.0)
                if sc > best_score:
                    best_score, prune_i = sc, i
            pool[prune_i] = snap
        print(f"  [League] Added snapshot {snap.name} ({role}) | pool={len(pool)}", flush=True)

    def sample_opp_slots_for_main(learner: LearnerSlot, other_main: LearnerSlot):
        K = len(pool)
        scores = np.array([
            (stats_w[learner.name].get(s.snap_id, 0.0) + 0.5 * stats_d[learner.name].get(s.snap_id, 0.0) + 1.0)
            / (stats_w[learner.name].get(s.snap_id, 0.0) + stats_d[learner.name].get(s.snap_id, 0.0) + stats_l[learner.name].get(s.snap_id, 0.0) + 2.0)
            for s in pool
        ])
        w_hard = (1.0 - scores) ** 2 + 0.015
        w_hard /= w_hard.sum()
        w_var = scores * (1.0 - scores) + 0.015
        w_var /= w_var.sum()
        w_nash = np.array([nash_weights.get(s.snap_id, 0.0) for s in pool], dtype=np.float64)
        if w_nash.sum() > 0.01:
            w_nash /= w_nash.sum()
            probs = 0.50 * w_hard + 0.25 * w_nash + 0.15 * w_var + 0.10 / K
        else:
            probs = 0.65 * w_hard + 0.25 * w_var + 0.10 / K
        probs /= probs.sum()

        # 6 slots from pool via PFSP/Nash, 1 slot = latest snapshot, 1 slot = live other_main!
        chosen_pool_i = list(np_rng.choice(K, size=G - 2, replace=True, p=probs)) + [K - 1]
        slot_param_list = [jax.tree.map(jnp.asarray, pool[i].actor_params) for i in chosen_pool_i] + [other_main.actor_params]
        slot_snap_ids = [pool[i].snap_id for i in chosen_pool_i] + [-1]  # -1 = live other_main
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *slot_param_list)
        ids = jnp.array([min((sid + 10) % (arch_cfg.max_opponents - 10) + 10, arch_cfg.max_opponents - 1) if sid >= 0 else other_main.slot_id for sid in slot_snap_ids], dtype=jnp.int32)
        return stacked, ids, slot_snap_ids

    def sample_opp_slots_for_main_exp():
        # 4 slots main_0, 4 slots main_1!
        ps = [mains[0].actor_params] * (G // 2) + [mains[1].actor_params] * (G - G // 2)
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *ps)
        ids = jnp.array([0] * (G // 2) + [1] * (G - G // 2), dtype=jnp.int32)
        return stacked, ids

    def sample_opp_slots_for_league_exp():
        K = len(pool)
        # Hard-PFSP across entire league + live mains
        all_p = [jax.tree.map(jnp.asarray, s.actor_params) for s in pool] + [mains[0].actor_params, mains[1].actor_params]
        all_ids = [s.snap_id for s in pool] + [-10, -11]
        scores = np.array([
            (stats_w["league_exp"].get(sid, 0.0) + 0.5 * stats_d["league_exp"].get(sid, 0.0) + 1.0)
            / (stats_w["league_exp"].get(sid, 0.0) + stats_d["league_exp"].get(sid, 0.0) + stats_l["league_exp"].get(sid, 0.0) + 2.0)
            for sid in all_ids
        ])
        w = (1.0 - scores) ** 2 + 0.03
        w /= w.sum()
        chosen = list(np_rng.choice(len(all_p), size=G, replace=True, p=w))
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[all_p[i] for i in chosen])
        ids = jnp.array([min((all_ids[i] + 10) % (arch_cfg.max_opponents - 10) + 10, arch_cfg.max_opponents - 1) if all_ids[i] >= 0 else (0 if all_ids[i] == -10 else 1) for i in chosen], dtype=jnp.int32)
        return stacked, ids, [all_ids[i] for i in chosen]

    def reset_exploiter(exp: LearnerSlot, to_base: bool):
        nonlocal rng
        src_ap = jax.tree.map(jnp.asarray, pool[int(np_rng.integers(0, num_seeds))].actor_params) if to_base else mains[int(np_rng.integers(0, 2))].actor_params
        rng, kc = jax.random.split(rng)
        st0 = reset_1v1(kc, random_orbit_prob=0.0)
        o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
        exp.actor_params = jax.tree.map(lambda x: x.copy(), src_ap)
        exp.critic_params = critic.init(kc, o0, o1, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
        exp.opt_a = tx_a_exp.init(exp.actor_params)
        exp.opt_c = tx_c_exp.init(exp.critic_params)
        exp.rounds_since_reset = 0
        stats_w[exp.name].clear()
        stats_d[exp.name].clear()
        stats_l[exp.name].clear()

    t_start = time.time()
    total_env_steps = 0
    best_overall_score = -1e9
    exp_reset_toggle = 0

    print(f"[LEAGUE] Starting {args.run_id}: {args.total_rounds} rounds | arch={arch_cfg}", flush=True)
    for rnd in range(1, args.total_rounds + 1):
        frac = min(1.0, (rnd - 1) / max(args.total_rounds - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)
        ro_prob = jnp.asarray(args.random_orbit_prob, dtype=jnp.float32)

        # 1. Train Main Agents (main_0, main_1)
        main_logs = {}
        for m_idx, m in enumerate(mains):
            other_m = mains[1 - m_idx]
            ent_acc, ev_acc, kl_acc = [], [], []
            for _ in range(args.main_updates_per_round):
                opp_p, opp_ids, snap_ids = sample_opp_slots_for_main(m, other_m)
                rng, ku = jax.random.split(rng)
                m.actor_params, m.critic_params, m.opt_a, m.opt_c, m.states, m.carries0, m.carries1, met = update_main_fn(
                    m.actor_params, m.critic_params, m.opt_a, m.opt_c,
                    opp_p, opp_ids, m.actor_params, jnp.asarray(m.slot_id, jnp.int32), jnp.asarray(m.slot_id, jnp.int32),
                    jnp.asarray(True), m.states, m.carries0, m.carries1, ku, cur_ent, ro_prob,
                )
                total_env_steps += N * T
                m.steps_trained += N * T
                sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
                for sid in list(stats_w[m.name].keys()):
                    stats_w[m.name][sid] *= 0.985
                    stats_d[m.name][sid] *= 0.985
                    stats_l[m.name][sid] *= 0.985
                for s_i, sid in enumerate(snap_ids):
                    if sid >= 0:
                        stats_w[m.name][sid] = stats_w[m.name].get(sid, 0.0) + float(sw[s_i])
                        stats_d[m.name][sid] = stats_d[m.name].get(sid, 0.0) + float(sd[s_i])
                        stats_l[m.name][sid] = stats_l[m.name].get(sid, 0.0) + float(sl[s_i])
                ent_acc.append(float(met["entropy"]))
                ev_acc.append(float(met["explained_var"]))
                kl_acc.append(float(met["approx_kl"]))
            main_logs[m.name] = (float(np.mean(ent_acc)), float(np.mean(ev_acc)), float(np.mean(kl_acc)))

        # 2. Train Main Exploiter vs current Main Agents
        me_w = me_d = me_l = 0.0
        opp_p_me, opp_ids_me = sample_opp_slots_for_main_exp()
        target_main = mains[rnd % 2]
        for _ in range(args.exp_updates_per_round):
            rng, ku = jax.random.split(rng)
            main_exp.actor_params, main_exp.critic_params, main_exp.opt_a, main_exp.opt_c, main_exp.states, main_exp.carries0, main_exp.carries1, met = update_exp_fn(
                main_exp.actor_params, main_exp.critic_params, main_exp.opt_a, main_exp.opt_c,
                opp_p_me, opp_ids_me, target_main.actor_params, jnp.asarray(main_exp.slot_id, jnp.int32), jnp.asarray(target_main.slot_id, jnp.int32),
                jnp.asarray(False), main_exp.states, main_exp.carries0, main_exp.carries1, ku, jnp.asarray(args.exp_ent_coef, jnp.float32), ro_prob,
            )
            total_env_steps += N * T
            main_exp.steps_trained += N * T
            me_w += float(np.sum(met["slot_w"])) + float(met["sp_w"])
            me_d += float(np.sum(met["slot_d"])) + float(met["sp_d"])
            me_l += float(np.sum(met["slot_l"])) + float(met["sp_l"])
        main_exp.rounds_since_reset += 1
        me_score = (me_w + 0.5 * me_d) / max(me_w + me_d + me_l, 1.0)

        # 3. Train League Exploiter vs entire League
        le_w = le_d = le_l = 0.0
        for _ in range(args.exp_updates_per_round):
            opp_p_le, opp_ids_le, snap_ids_le = sample_opp_slots_for_league_exp()
            rng, ku = jax.random.split(rng)
            le_sp_partner = mains[(rnd + 1) % 2]
            league_exp.actor_params, league_exp.critic_params, league_exp.opt_a, league_exp.opt_c, league_exp.states, league_exp.carries0, league_exp.carries1, met = update_exp_fn(
                league_exp.actor_params, league_exp.critic_params, league_exp.opt_a, league_exp.opt_c,
                opp_p_le, opp_ids_le, le_sp_partner.actor_params, jnp.asarray(league_exp.slot_id, jnp.int32), jnp.asarray(le_sp_partner.slot_id, jnp.int32),
                jnp.asarray(False), league_exp.states, league_exp.carries0, league_exp.carries1, ku, jnp.asarray(args.exp_ent_coef, jnp.float32), ro_prob,
            )
            total_env_steps += N * T
            league_exp.steps_trained += N * T
            sw, sd, sl = np.asarray(met["slot_w"]), np.asarray(met["slot_d"]), np.asarray(met["slot_l"])
            for s_i, sid in enumerate(snap_ids_le):
                stats_w["league_exp"][sid] = stats_w["league_exp"].get(sid, 0.0) * 0.95 + float(sw[s_i])
                stats_d["league_exp"][sid] = stats_d["league_exp"].get(sid, 0.0) * 0.95 + float(sd[s_i])
                stats_l["league_exp"][sid] = stats_l["league_exp"].get(sid, 0.0) * 0.95 + float(sl[s_i])
            le_w += float(np.sum(sw))
            le_d += float(np.sum(sd))
            le_l += float(np.sum(sl))
        league_exp.rounds_since_reset += 1
        le_score = (le_w + 0.5 * le_d) / max(le_w + le_d + le_l, 1.0)

        # 4. Snapshot & Exploiter Reset Logic
        if rnd % args.snapshot_every_rounds == 0:
            add_snapshot("main0", "main", mains[0].actor_params, rnd)
            add_snapshot("main1", "main", mains[1].actor_params, rnd)
        if (me_score >= args.exp_win_thresh and main_exp.rounds_since_reset >= 4) or (main_exp.rounds_since_reset >= args.exp_max_rounds):
            add_snapshot("mexp", "main_exp", main_exp.actor_params, rnd)
            exp_reset_toggle += 1
            reset_exploiter(main_exp, to_base=(exp_reset_toggle % 2 == 0))
        if (le_score >= (args.exp_win_thresh + 0.08) and league_exp.rounds_since_reset >= 4) or (league_exp.rounds_since_reset >= (args.exp_max_rounds + 4)):
            add_snapshot("lexp", "league_exp", league_exp.actor_params, rnd)
            reset_exploiter(league_exp, to_base=True)

        # 5. Logging, League PSRO Nash Solve & Held-Out Benchmark Eval
        sps = total_env_steps / max(time.time() - t_start, 1e-6)
        rec = {
            "iter": rnd,
            "env_steps": total_env_steps,
            "steps_per_sec": sps,
            "entropy": main_logs["main_0"][0],
            "explained_var": main_logs["main_0"][1],
            "approx_kl": main_logs["main_0"][2],
            "m1_entropy": main_logs["main_1"][0],
            "mexp_score": round(me_score, 4),
            "lexp_score": round(le_score, 4),
            "pool_size": len(pool),
        }

        if rnd % args.eval_every_rounds == 0 or rnd == args.total_rounds:
            # A) Fast PSRO Nash update spanning historical Nash leaders + latest exploiters + latest mains (up to 10 snaps)
            selected_ids = []
            seen_sids = set()
            def _pick_snaps(cands, k):
                for s in cands:
                    if len(selected_ids) >= 10:
                        break
                    if s.snap_id not in seen_sids:
                        seen_sids.add(s.snap_id)
                        selected_ids.append(s)
                        k -= 1
                        if k <= 0:
                            break
            # 1) Top-4 previous Nash weight snapshots
            _pick_snaps(sorted(pool, key=lambda s: nash_weights.get(s.snap_id, 0.0), reverse=True), 4)
            # 2) Latest 3 exploiters (main_exp / league_exp)
            _pick_snaps([s for s in reversed(pool) if s.role in ("main_exp", "league_exp")], 3)
            # 3) Most recent snapshots overall
            _pick_snaps(list(reversed(pool)), 10)
            sub_snaps = selected_ids

            eval_agents = [make_policy_agent_from_params(m.name, m.actor_params, arch_cfg) for m in mains] + [
                make_policy_agent_from_params(s.name, jax.tree.map(jnp.asarray, s.actor_params), arch_cfg) for s in sub_snaps
            ]
            k_n = len(eval_agents)
            payoff = np.zeros((k_n, k_n), dtype=np.float64)
            s_wins = np.zeros((k_n, k_n), dtype=np.float64)
            for i in range(k_n):
                for j in range(i + 1, k_n):
                    r = eval_head_to_head(eval_agents[i], eval_agents[j], n_games=128, random_orbit_prob=0.5, seed=rnd * 31 + i * 7 + j)
                    payoff[i, j] = r["win_rate"] - r["loss_rate"]
                    payoff[j, i] = -payoff[i, j]
                    s_wins[i, j] = r["wins"] + 0.5 * r["draws"]
                    s_wins[j, i] = r["losses"] + 0.5 * r["draws"]
            nash_vec = compute_nash_meta(payoff)
            bt_map = compute_bradley_terry([a.name for a in eval_agents], s_wins)
            nash_weights.clear()
            for idx_s, s in enumerate(sub_snaps):
                nash_weights[s.snap_id] = float(nash_vec[2 + idx_s])
            rec["bt_main_0"] = round(bt_map["main_0"], 3)
            rec["bt_main_1"] = round(bt_map["main_1"], 3)
            rec["nash_main_0"] = round(float(nash_vec[0]), 3)
            rec["nash_main_1"] = round(float(nash_vec[1]), 3)

            # B) Strict held-out benchmark evaluation for BOTH main_0 and main_1
            best_m = None
            best_m_comb = -1e9
            for m in mains:
                ev = evaluate_against_benchmarks(m.actor_params, arch_cfg, benchmarks, n_games=args.eval_games, seed=rnd * 17)
                comb = 0.5 * ev["score_pfsp_classic"] + 0.5 * ev["score_pfsp_rand"]
                rec[f"{m.name}_pfsp_c"] = ev["score_pfsp_classic"]
                rec[f"{m.name}_pfsp_r"] = ev["score_pfsp_rand"]
                rec[f"{m.name}_pfsp_cg"] = ev["score_pfsp_classic_greedy"]
                rec[f"{m.name}_sniper"] = ev["score_bot_sniper_classic"]
                if comb > best_m_comb:
                    best_m_comb = comb
                    best_m = (m, ev)
            rec["wr_vs_pfsp"] = best_m[1]["score_pfsp_classic"]
            rec["wr_vs_pfsp_rand"] = best_m[1]["score_pfsp_rand"]
            # Always save latest main_0, main_1, internal league Nash/BT leader, and best held-out record
            save_checkpoint(run_dir / "main_0_latest.pkl", mains[0].actor_params, mains[0].critic_params, arch_cfg, rec)
            save_checkpoint(run_dir / "main_1_latest.pkl", mains[1].actor_params, mains[1].critic_params, arch_cfg, rec)
            bt_leader = mains[0] if bt_map["main_0"] >= bt_map["main_1"] else mains[1]
            save_checkpoint(run_dir / "nash_latest.pkl", bt_leader.actor_params, bt_leader.critic_params, arch_cfg, {**rec, "bt_leader": bt_leader.name})
            if rnd % (args.eval_every_rounds * 4) == 0 or rnd == args.total_rounds:
                save_checkpoint(run_dir / f"milestone_r{rnd:03d}.pkl", bt_leader.actor_params, bt_leader.critic_params, arch_cfg, {**rec, "bt_leader": bt_leader.name})
            if best_m_comb > best_overall_score:
                best_overall_score = best_m_comb
                save_checkpoint(run_dir / "best.pkl", best_m[0].actor_params, best_m[0].critic_params, arch_cfg, {**rec, "champion": best_m[0].name})
            # Save pool periodically for Phase 3 consolidation/hardening
            if rnd % (args.eval_every_rounds * 4) == 0 or rnd == args.total_rounds:
                with (run_dir / "league_pool.pkl").open("wb") as f:
                    pickle.dump({"arch_cfg": dataclasses.asdict(arch_cfg), "snaps": [(s.name, s.role, s.actor_params) for s in pool]}, f)

        summary = (
            f"r={rnd}/{args.total_rounds} ent={rec['entropy']:.2f} ev={rec['explained_var']:.2f} "
            f"mexp={me_score:.2f} lexp={le_score:.2f} pool={len(pool)}"
        )
        if "main_0_pfsp_c" in rec:
            summary += (
                f" | m0(C={rec['main_0_pfsp_c']:.3f},R={rec['main_0_pfsp_r']:.3f},G={rec['main_0_pfsp_cg']:.3f}) "
                f"m1(C={rec['main_1_pfsp_c']:.3f},R={rec['main_1_pfsp_r']:.3f})"
            )
        tracker.log_metrics(rec, summary=summary)
        print(f"[LEAGUE r={rnd:3d}/{args.total_rounds}] steps={total_env_steps:>12,} sps={sps:>8,.0f} | {summary}", flush=True)

    tracker.finish(status="completed", env_steps=total_env_steps, summary=f"best_comb={best_overall_score:.3f}")


if __name__ == "__main__":
    main()
