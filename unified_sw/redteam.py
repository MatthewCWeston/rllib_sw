#!/usr/bin/env python3
"""
Ultra-Fast Adversarial Red-Team Exploiter & Exploitability Auditor on TPU v5e-1.
Trains a fresh (or warm-started) PPO exploiter exclusively against a frozen target
(unified_sw .pkl, neon_branch .pkl, or RLlib checkpoint dir) using M=6 physics + pre-extracted
features + single-pass critic (~2-3x faster than neon_branch's redteam_exploiter.py!).
"""
import argparse
import dataclasses
import json
import os
import pickle
import sys
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, "/content/rllib_sw")
from unified_sw.env import DEFAULT_MAX_TIME, auto_reset_step_1v1, get_both_obs, reset_1v1
from unified_sw.eval_tpu import (
    eval_head_to_head,
    make_neon_agent,
    make_rllib_agent,
    make_unified_agent,
)
from unified_sw.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    sample_action_and_logp,
)
from unified_sw.train_ppo import save_checkpoint


def load_frozen_target(path: str, kind: str):
    if kind == "rllib":
        ag = make_rllib_agent("target", path)
    elif kind == "neon":
        ag = make_neon_agent("target", path)
    else:
        with open(path, "rb") as f:
            ck = pickle.load(f)
        cfg = ArchConfig(**ck["arch_cfg"])
        ag = make_unified_agent("target", ck["actor_params"], cfg)
    return ag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", default="/content/rllib_sw/unified_sw/runs")
    ap.add_argument("--target", required=True)
    ap.add_argument("--target-kind", choices=["unified", "neon", "rllib"], default="unified")
    ap.add_argument("--init-ckpt", type=str, default=None)
    ap.add_argument("--total-env-steps", type=int, default=45_000_000)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--random-orbit-prob", type=float, default=0.5)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--critic-layers", type=int, default=1)
    ap.add_argument("--critic-ff-dim", type=int, default=256)
    ap.add_argument("--compact-missiles", type=int, default=6)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--eval-every", type=int, default=100)
    args = ap.parse_args()

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    metrics_f = (run_dir / "metrics.jsonl").open("a")

    target_agent = load_frozen_target(args.target, args.target_kind)
    target_params = target_agent.params
    target_act_fn = target_agent.act_fn

    exp_cfg = ArchConfig(
        action_mode="joint24",
        use_physics_features=True,
        extra_physics=False,
        compact_missiles=args.compact_missiles,
        d_model=128, num_layers=2, num_heads=4, ff_dim=512, head_hidden=256,
        critic_layers=args.critic_layers, critic_ff_dim=args.critic_ff_dim,
        critic_mode="single_pass",
        use_opp_id=False,
        compute_bf16=True,
        attn_impl="vpu",
    )
    actor = SpaceWarActor(exp_cfg)
    critic = SpaceWarCritic(exp_cfg)

    rng = jax.random.PRNGKey(args.seed)
    ka, kc, ke, rng = jax.random.split(rng, 4)
    st0 = reset_1v1(ke, 0.0)
    o0, _ = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    actor_params = actor.init(ka, o0)
    critic_params = critic.init(kc, o0, None, time_frac=jnp.zeros((1,)))

    if args.init_ckpt:
        with open(args.init_ckpt, "rb") as f:
            ck = pickle.load(f)
        cand_ap = jax.tree.map(jnp.asarray, ck["actor_params"])
        if jax.tree.structure(cand_ap) == jax.tree.structure(actor_params):
            actor_params = cand_ap
            print(f"[REDTEAM] Warm-started exploiter from {args.init_ckpt}", flush=True)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    mb_size = args.minibatch_size
    assert batch_size % mb_size == 0
    num_mbs = batch_size // mb_size
    num_updates = args.total_env_steps // batch_size
    total_grad = num_updates * args.ppo_epochs * num_mbs

    lr_sched = optax.cosine_decay_schedule(args.lr, max(total_grad, 1), alpha=0.1)
    tx_a = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(lr_sched, eps=1e-5, weight_decay=1e-4))
    tx_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(lr_sched, eps=1e-5, weight_decay=1e-4))
    opt_a, opt_c = tx_a.init(actor_params), tx_c.init(critic_params)

    exp_is_p0 = jnp.concatenate([jnp.ones(N // 2, jnp.bool_), jnp.zeros(N - N // 2, jnp.bool_)])
    states = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob))(jax.random.split(ke, N))

    def pick(x0, x1):
        return jnp.where(exp_is_p0.reshape((N,) + (1,) * (x0.ndim - 1)), x0, x1)

    @jax.jit
    def update_step(ap, cp, oa, oc, states, rng, ent_coef):
        def step_fn(carry, _):
            st, key = carry
            ke_, kt_, ks, key = jax.random.split(key, 4)
            o0_, o1_ = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
            e_obs = jax.tree.map(pick, o0_, o1_)
            t_obs = jax.tree.map(pick, o1_, o0_)

            e_in = extract_obs_features(e_obs, exp_cfg)
            a_e, raw_e, lp_e = sample_action_and_logp(actor.apply(ap, e_in), ke_, exp_cfg.action_mode)
            a_t = target_act_fn(target_params, t_obs, kt_)

            a0 = jnp.where(exp_is_p0[:, None], a_e, a_t)
            a1 = jnp.where(exp_is_p0[:, None], a_t, a_e)
            next_st, raw_r, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    allow_early_ammo_trunc=(args.random_orbit_prob > 0.0),
                )
            )(st, jnp.stack([a0, a1], 1), jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)
            r_raw = jnp.where(exp_is_p0, raw_r[:, 0], raw_r[:, 1])
            r_e = r_raw
            if args.step_cost != 0.0:
                r_e = r_e - args.step_cost
            if args.draw_reward != 0.0:
                r_e = r_e + jnp.where((dones > 0.5) & (jnp.abs(r_raw) < 0.5), args.draw_reward, 0.0)
            return (next_st, key), (e_in, tf, raw_e, lp_e, r_e, r_raw, dones)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        in_b, tf_b, act_b, lp_b, rew_b, raw_b, done_b = traj

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        last_in = extract_obs_features(jax.tree.map(pick, lo0, lo1), exp_cfg)

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        _, c_val = jax.lax.scan(lambda _, inp: (None, critic.apply(cp, inp[0], None, time_frac=inp[1])),
                                None, (c_in, f_tf.reshape((num_mbs, mb_size))))
        val_b = c_val.reshape((T, N))
        last_val = critic.apply(cp, last_in, None, time_frac=ltf)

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
            mbs = (jax.tree.map(shuf, f_in), shuf(f_tf), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret))
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mtf, ma, mlp, madv, mret = mb
                def al(p):
                    nlp, ent = action_logp_and_entropy(actor.apply(p, mi), ma, exp_cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 0.8, 1.2)))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent))
                def cl(p):
                    l = 0.5 * jnp.mean((critic.apply(p, mi, None, time_frac=mtf) - mret) ** 2)
                    return l, l
                (_, (pgl, entm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                ua, oa3 = tx_a.update(ga, oa3, ap3); uc, oc3 = tx_c.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), (pgl, vfl, entm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm = [jnp.mean(x) for x in ep_st]
        dm = done_b > 0.5
        w = jnp.sum(dm & (raw_b > 0.5)); l = jnp.sum(dm & (raw_b < -0.5)); d = jnp.sum(dm & (jnp.abs(raw_b) <= 0.5))
        return ap, cp, oa, oc, states, {"pg_loss": pgl, "vf_loss": vfl, "entropy": entm, "train_score": (w + 0.5 * d) / jnp.maximum(w + d + l, 1.0)}

    t0 = time.time()
    best_comb = 0.0
    print(f"[REDTEAM] {args.run_id} exploiting {args.target} ({args.target_kind}) for {num_updates*batch_size:,} steps...", flush=True)
    for u in range(1, num_updates + 1):
        rng, ku = jax.random.split(rng)
        frac = min(1.0, (u - 1) / max(num_updates - 1, 1))
        ent_c = jnp.asarray(0.005 * (1.0 - frac) + 0.001 * frac, dtype=jnp.float32)
        actor_params, critic_params, opt_a, opt_c, states, m = update_step(actor_params, critic_params, opt_a, opt_c, states, ku, ent_c)
        if u % 50 == 0 or u == num_updates:
            steps = u * batch_size
            sps = steps / max(time.time() - t0, 1e-6)
            rec = {"iter": u, "env_steps": steps, "sps": round(sps, 0), **{k: round(float(v), 4) for k, v in m.items()}}
            if u % args.eval_every == 0 or u == num_updates:
                exp_ag = make_unified_agent("exploiter", actor_params, exp_cfg)
                rc = eval_head_to_head(exp_ag, target_agent, n_games=512, random_orbit_prob=0.0, seed=u * 13)
                rr = eval_head_to_head(exp_ag, target_agent, n_games=512, random_orbit_prob=1.0, seed=u * 17)
                rec["exploit_classic"] = round(rc["score"], 4)
                rec["exploit_rand"] = round(rr["score"], 4)
                comb = 0.5 * rc["score"] + 0.5 * rr["score"]
                if comb > best_comb:
                    best_comb = comb
                    save_checkpoint(run_dir / "best_exploiter.pkl", actor_params, critic_params, exp_cfg, rec)
            metrics_f.write(json.dumps(rec) + "\n"); metrics_f.flush()
            s = f"[RT u={u:4d}/{num_updates}] {steps/1e6:5.1f}M | {sps:>7,.0f} sps | train_sc={rec['train_score']:.3f} ent={rec['entropy']:.2f}"
            if "exploit_classic" in rec:
                s += f" | EXPLOIT C={rec['exploit_classic']:.3f} R={rec['exploit_rand']:.3f}"
            print(s, flush=True)
    metrics_f.close()
    print(f"[REDTEAM] Done {args.run_id}: peak_comb={best_comb:.4f} in {(time.time()-t0)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
