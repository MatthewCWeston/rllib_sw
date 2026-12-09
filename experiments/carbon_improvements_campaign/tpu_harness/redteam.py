#!/usr/bin/env python3
"""
Adversarial Red-Team Exploiter & Exploitability Auditor (`carbon_sw`).
Key upgrades:
  - Supports `carbon_sw`, `unified_sw`, `neon_branch` (.pkl) & `master`/`claude` (RLlib) frozen targets
  - Supports Critic-Only Warmup (`--vf-warmup-updates 12`) when warm-starting from an existing actor
    (prevents initial untrained-critic policy corruption!)
  - Supports Classic-Only (`ro=0.0`), Random-Only (`ro=1.0`), or 50/50 (`ro=0.5`) specialization
  - Saves `best_exploiter.pkl` & `best_classic_exploiter.pkl` for harvesting into Apex League waves!
"""
import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
import jax
import jax.numpy as jnp
import optax

from ci_tpu import REPO_ROOT, WORK_DIR
from ci_tpu.env import DEFAULT_MAX_TIME, auto_reset_step_1v1, get_both_obs, reset_1v1
from ci_tpu.eval_tpu import eval_head_to_head, make_carbon_agent, make_pkl_agent, make_rllib_agent
from ci_tpu.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    sample_action_and_logp,
)
from ci_tpu.train_ppo import save_checkpoint


def load_frozen_target(path: str, kind: str):
    if kind == "rllib":
        return make_rllib_agent("target", path)
    return make_pkl_agent("target", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--phase", default="P3_redteam")
    ap.add_argument("--out-dir", default=str(WORK_DIR / "redteam"))
    ap.add_argument("--target", required=True)
    ap.add_argument("--target-kind", choices=["pkl", "rllib"], default="pkl")
    ap.add_argument("--init-ckpt", type=str, default=None, help="Optional warm-start .pkl (must match arch or supply arch flags)")
    ap.add_argument("--vf-warmup-updates", type=int, default=12, help="Critic-only updates when --init-ckpt is provided")
    ap.add_argument("--total-env-steps", type=int, default=55_000_000)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2.5e-4)
    ap.add_argument("--gamma", type=float, default=0.998)
    ap.add_argument("--gae-lambda", type=float, default=0.95)
    ap.add_argument("--random-orbit-prob", type=float, default=0.5)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    # Exploiter arch (auto-inherited from --init-ckpt if given, else flags below)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--num-layers", type=int, default=2)
    ap.add_argument("--num-heads", type=int, default=4)
    ap.add_argument("--ff-dim", type=int, default=512)
    ap.add_argument("--ff-type", choices=["gelu", "swiglu"], default="gelu")
    ap.add_argument("--cross-readout", action="store_true", default=False)
    ap.add_argument("--head-hidden", type=int, default=256)
    ap.add_argument("--compact-missiles", type=int, default=0)
    ap.add_argument("--hs-reentry-fix", action="store_true", default=False)
    ap.add_argument("--critic-layers", type=int, default=1)
    ap.add_argument("--critic-ff-dim", type=int, default=256)
    ap.add_argument("--seed", type=int, default=9001)
    ap.add_argument("--eval-every", type=int, default=100)
    args = ap.parse_args()

    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))
    metrics_path = run_dir / "metrics.jsonl"

    target_agent = load_frozen_target(args.target, args.target_kind)
    target_params = target_agent.params
    target_act_fn = target_agent.act_fn

    init_ck = None
    if args.init_ckpt:
        with open(args.init_ckpt, "rb") as f:
            init_ck = pickle.load(f)
        ac = init_ck["arch_cfg"]
        exp_cfg = ArchConfig(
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
            critic_layers=args.critic_layers,
            critic_ff_dim=args.critic_ff_dim,
            critic_mode="single_pass",
            use_opp_id=False,
            compute_bf16=True,
            attn_impl="auto",
        )
    else:
        exp_cfg = ArchConfig(
            action_mode="joint24",
            use_physics_features=True,
            hs_reentry_fix=args.hs_reentry_fix,
            compact_missiles=args.compact_missiles,
            d_model=args.d_model, num_layers=args.num_layers, num_heads=args.num_heads,
            ff_dim=args.ff_dim, ff_type=args.ff_type, cross_readout=args.cross_readout,
            head_hidden=args.head_hidden,
            critic_layers=args.critic_layers, critic_ff_dim=args.critic_ff_dim,
            critic_mode="single_pass", use_opp_id=False, compute_bf16=True, attn_impl="auto",
        )

    actor = SpaceWarActor(exp_cfg)
    critic = SpaceWarCritic(exp_cfg)

    rng = jax.random.PRNGKey(args.seed)
    ka, kc, ke, rng = jax.random.split(rng, 4)
    st0 = reset_1v1(ke, 0.0)
    o0, _ = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    actor_params = actor.init(ka, o0)
    critic_params = critic.init(kc, o0, None, time_frac=jnp.zeros((1,)))

    warm_started = False
    if init_ck is not None:
        cand_ap = jax.tree.map(jnp.asarray, init_ck["actor_params"])
        if jax.tree.structure(cand_ap) == jax.tree.structure(actor_params):
            actor_params = cand_ap
            warm_started = True
            print(f"[REDTEAM] Warm-started exploiter actor from {args.init_ckpt} (vf_warmup={args.vf_warmup_updates})", flush=True)

    N, T = args.num_envs, args.rollout_steps
    batch_size = N * T
    mb_size = args.minibatch_size
    assert batch_size % mb_size == 0
    num_mbs = batch_size // mb_size
    num_updates = args.total_env_steps // batch_size
    total_grad = num_updates * args.ppo_epochs * num_mbs

    lr_sched = optax.cosine_decay_schedule(args.lr, max(total_grad, 1), alpha=0.12)
    tx_a = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(lr_sched, eps=1e-5, weight_decay=1e-4))
    tx_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(args.lr * 1.5, eps=1e-5, weight_decay=1e-4))
    opt_a, opt_c = tx_a.init(actor_params), tx_c.init(critic_params)

    exp_is_p0 = jnp.concatenate([jnp.ones(N // 2, jnp.bool_), jnp.zeros(N - N // 2, jnp.bool_)])
    states = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob))(jax.random.split(ke, N))
    pick = lambda x0, x1: jnp.where(exp_is_p0.reshape((N,) + (1,) * (x0.ndim - 1)), x0, x1)

    @jax.jit
    def update_step(ap, cp, oa, oc, states, tgt_params, rng, ent_coef, actor_scale):
        def step_fn(carry, _):
            st, key = carry
            ke_, kt_, ks, key = jax.random.split(key, 4)
            o0_, o1_ = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
            e_obs = jax.tree.map(pick, o0_, o1_)
            t_obs = jax.tree.map(pick, o1_, o0_)

            e_in = extract_obs_features(e_obs, exp_cfg)
            a_e, raw_e, lp_e = sample_action_and_logp(actor.apply(ap, e_in), ke_, exp_cfg.action_mode)
            a_t = target_act_fn(tgt_params, t_obs, kt_)

            a0 = jnp.where(exp_is_p0[:, None], a_e, a_t)
            a1 = jnp.where(exp_is_p0[:, None], a_t, a_e)
            next_st, raw_r, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    allow_early_ammo_trunc="random_orbit_only",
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
        _, c_val = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], None, time_frac=inp[1])),
            None, (c_in, f_tf.reshape((num_mbs, mb_size))),
        )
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
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 0.82, 1.18)))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent))
                def cl(p):
                    l = 0.5 * jnp.mean((critic.apply(p, mi, None, time_frac=mtf) - mret) ** 2)
                    return l, l
                (_, (pgl, entm)), ga = jax.value_and_grad(al, has_aux=True)(ap3)
                (_, vfl), gc = jax.value_and_grad(cl, has_aux=True)(cp3)
                uc, oc3 = tx_c.update(gc, oc3, cp3)
                def _apply_actor(_):
                    ua, oa_next = tx_a.update(ga, oa3, ap3)
                    return optax.apply_updates(ap3, ua), oa_next
                ap_out, oa_out = jax.lax.cond(actor_scale > 0.0, _apply_actor, lambda _: (ap3, oa3), None)
                return (ap_out, optax.apply_updates(cp3, uc), oa_out, oc3), (pgl, vfl, entm)
            (ap2, cp2, oa2, oc2), st_ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), jax.tree.map(jnp.mean, st_)

        (ap, cp, oa, oc), ep_st = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, args.ppo_epochs))
        pgl, vfl, entm = [jnp.mean(x) for x in ep_st]
        ev = 1.0 - jnp.var(ret_b - val_b) / jnp.maximum(jnp.var(ret_b), 1e-8)
        dm = done_b > 0.5
        w = jnp.sum(dm & (raw_b > 0.5)); l = jnp.sum(dm & (raw_b < -0.5)); d = jnp.sum(dm & (jnp.abs(raw_b) <= 0.5))
        return ap, cp, oa, oc, states, {
            "pg_loss": pgl, "vf_loss": vfl, "entropy": entm, "explained_var": ev,
            "train_score": (w + 0.5 * d) / jnp.maximum(w + d + l, 1.0),
        }

    t0 = time.time()
    best_comb = best_c = best_r = 0.0
    vf_warm = args.vf_warmup_updates if warm_started else 0
    print(f"[REDTEAM] {args.run_id} vs {args.target} (ro={args.random_orbit_prob}, steps={num_updates*batch_size:,})...", flush=True)

    for u in range(1, num_updates + 1):
        rng, ku = jax.random.split(rng)
        frac = min(1.0, (u - 1) / max(num_updates - 1, 1))
        ent_start = 0.0012 if warm_started else 0.0045
        ent_end = 0.0004 if warm_started else 0.0008
        ent_c = jnp.asarray(ent_start * (1.0 - frac) + ent_end * frac, dtype=jnp.float32)
        a_scale = jnp.asarray(0.0 if u <= vf_warm else 1.0, dtype=jnp.float32)
        actor_params, critic_params, opt_a, opt_c, states, m = update_step(
            actor_params, critic_params, opt_a, opt_c, states, target_params, ku, ent_c, a_scale
        )
        if u % 50 == 0 or u == num_updates:
            steps = u * batch_size
            sps = steps / max(time.time() - t0, 1e-6)
            rec = {"iter": u, "env_steps": steps, "env_sps": round(sps, 0), **{k: round(float(v), 4) for k, v in m.items()}}
            if u % args.eval_every == 0 or u == num_updates:
                exp_ag = make_carbon_agent("exploiter", actor_params, exp_cfg)
                rc = eval_head_to_head(exp_ag, target_agent, n_games=512, random_orbit_prob=0.0, seed=u * 13)
                rr = eval_head_to_head(exp_ag, target_agent, n_games=512, random_orbit_prob=1.0, seed=u * 17)
                rec["exploit_classic"] = round(rc["score"], 4)
                rec["exploit_rand"] = round(rr["score"], 4)
                comb = 0.5 * rc["score"] + 0.5 * rr["score"]
                if comb > best_comb:
                    best_comb = comb
                    save_checkpoint(run_dir / "best_exploiter.pkl", actor_params, critic_params, exp_cfg, rec)
                if rc["score"] > best_c:
                    best_c = rc["score"]
                    save_checkpoint(run_dir / "best_classic_exploiter.pkl", actor_params, critic_params, exp_cfg, rec)
                if rr["score"] > best_r:
                    best_r = rr["score"]
                    save_checkpoint(run_dir / "best_rand_exploiter.pkl", actor_params, critic_params, exp_cfg, rec)
            with metrics_path.open("a") as _f:
                _f.write(json.dumps(rec) + "\n")
            s = f"[RT u={u:4d}/{num_updates}] {steps/1e6:5.1f}M | {sps:>7,.0f} sps | ev={rec['explained_var']:.2f} tr={rec['train_score']:.3f}"
            if "exploit_classic" in rec:
                s += f" | EXPLOIT C={rec['exploit_classic']:.3f} R={rec['exploit_rand']:.3f}"
            print(s, flush=True)

    final_rec = {"env_steps": num_updates * batch_size, "peak_comb": round(best_comb, 4), "peak_classic": round(best_c, 4), "peak_rand": round(best_r, 4)}
    (run_dir / "result.json").write_text(json.dumps(final_rec, indent=2))
    (run_dir / "summary.json").write_text(json.dumps(final_rec, indent=2))
    save_checkpoint(run_dir / "final_exploiter.pkl", actor_params, critic_params, exp_cfg, final_rec)
    print(f"[REDTEAM] Done {args.run_id}: peak C={best_c:.4f} R={best_r:.4f} Comb={best_comb:.4f} in {(time.time()-t0)/60:.1f}m", flush=True)


if __name__ == "__main__":
    main()
