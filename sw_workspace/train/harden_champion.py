#!/usr/bin/env python3
"""
Phase 3B: Final Hardening & Best-Response Consolidation Pass.
Fine-tunes the Phase 2 League Champion with low cosine-annealed LR and low entropy
against the ENTIRE historical League pool + ALL harvested Phase 3 Red-Team Exploiters
(via Draw-Aware Hard-PFSP + Self-Play), crushing every discovered exploit while
preserving peak general play across both Classic Start and Random Orbits.
"""
import argparse
import dataclasses
import pickle
import sys
import time
from pathlib import Path
from typing import Dict, List

import jax
import jax.numpy as jnp
import numpy as np
import optax

sys.path.insert(0, "/content/sw_workspace")
from env.spacewar_jax import (
    DEFAULT_MAX_TIME,
    auto_reset_step_1v1,
    get_both_obs,
    reset_1v1,
    scripted_sniper_bot,
)
from eval.tournament_jax import eval_head_to_head, make_release_agent, make_scripted_agent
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--init-ckpt", required=True, help="Phase 2 League Champion checkpoint (.pkl)")
    parser.add_argument("--league-pool", type=str, default=None, help="Path to league_pool.pkl")
    parser.add_argument("--extra-opps", nargs="*", default=[], help="Extra opponent checkpoints (e.g. Phase 3 Red-Team Exploiters, other Phase 1/2 elites)")
    parser.add_argument("--total-env-steps", type=int, default=80_000_000)
    parser.add_argument("--num-envs", type=int, default=1024)
    parser.add_argument("--sp-envs", type=int, default=256)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--minibatch-size", type=int, default=4096)
    parser.add_argument("--ppo-epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=8e-5)
    parser.add_argument("--ent-coef", type=float, default=0.0012)
    parser.add_argument("--ent-coef-end", type=float, default=0.0002)
    parser.add_argument("--random-orbit-prob", type=float, default=0.50)
    parser.add_argument("--asym-res-prob", type=float, default=0.10)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-games", type=int, default=256)
    parser.add_argument("--seed", type=int, default=7777)
    args = parser.parse_args()

    base_ck = load_checkpoint(Path(args.init_ckpt))
    arch_cfg = ArchConfig(**base_ck["arch_cfg"])
    run_dir = Path("/content/sw_workspace/experiments") / args.run_id
    tracker = RunTracker(run_dir, args.run_id, {**vars(args), "arch_cfg": dataclasses.asdict(arch_cfg)})

    # Strict held-out benchmarks
    release = Path("/content/rllib_sw/checkpoints_release")
    benchmarks = {
        "pfsp": make_release_agent("pfsp", str(release / "pfsp")),
        "1111": make_release_agent("1111", str(release / "1111")),
        "bot_sniper": make_scripted_agent("bot_sniper", scripted_sniper_bot),
    }

    # Load opponent pool (all must share arch_cfg for fast stacked vmap!)
    pool_names: List[str] = []
    pool_params: List[dict] = []
    is_redteam: List[bool] = []
    redteam_agents = []

    # Include starting champion itself as an anchor in the pool
    pool_names.append("init_champ")
    pool_params.append(jax.tree.map(lambda x: np.asarray(x), base_ck["actor_params"]))
    is_redteam.append(False)

    if args.league_pool and Path(args.league_pool).exists():
        with Path(args.league_pool).open("rb") as f:
            lp = pickle.load(f)
        for name, role, ap in lp["snaps"]:
            pool_names.append(f"lg_{name}")
            pool_params.append(jax.tree.map(lambda x: np.asarray(x), ap))
            is_redteam.append(role in ("main_exp", "league_exp"))

    for ep_str in args.extra_opps:
        ep = Path(ep_str)
        if not ep.exists():
            continue
        ck = load_checkpoint(ep)
        c_cfg = ArchConfig(**ck["arch_cfg"])
        ap = jax.tree.map(lambda x: np.asarray(x), ck["actor_params"])
        redteam_agents.append(make_policy_agent_from_params(ep.parent.name, jax.tree.map(jnp.asarray, ap), c_cfg))
        if jax.tree.structure(ap) == jax.tree.structure(pool_params[0]):
            pool_names.append(f"rt_{ep.parent.name}")
            pool_params.append(ap)
            is_redteam.append(True)
        else:
            print(f"[HARDEN] Warning: {ep} has different param tree than champion; tracking for eval only.", flush=True)

    print(f"[HARDEN] Loaded {len(pool_params)} opponents ({sum(is_redteam)} exploiters/red-team).", flush=True)

    actor = SpaceWarActor(arch_cfg)
    critic = SpaceWarCritic(arch_cfg)
    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed + 13)

    actor_params = jax.tree.map(jnp.asarray, base_ck["actor_params"])
    rng, kc, ke = jax.random.split(rng, 3)
    st0 = reset_1v1(ke, random_orbit_prob=0.0)
    o0, o1 = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    critic_params = critic.init(kc, o0, o1, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
    if jax.tree.structure(base_ck["critic_params"]) == jax.tree.structure(critic_params):
        critic_params = jax.tree.map(jnp.asarray, base_ck["critic_params"])

    N = args.num_envs
    T = args.rollout_steps
    G = 8
    N_sp = args.sp_envs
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
    num_updates = args.total_env_steps // (N * T)
    total_grad = num_updates * args.ppo_epochs * num_mbs

    lr_sched = optax.cosine_decay_schedule(args.lr, max(total_grad, 1), alpha=0.12)
    tx_a = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(lr_sched, eps=1e-5, weight_decay=1e-4))
    tx_c = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(lr_sched, eps=1e-5, weight_decay=1e-4))
    opt_a = tx_a.init(actor_params)
    opt_c = tx_c.init(critic_params)

    states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=args.random_orbit_prob, asymmetric_res_prob=args.asym_res_prob))(jax.random.split(ke, N))

    @jax.jit
    def update_step(ap, cp, oa, oc, opp_slot_params, opp_slot_ids, states, rng, ent_coef):
        opp_env_ids = jnp.repeat(opp_slot_ids, N_g)
        self_id_sp = jnp.zeros((N_sp,), dtype=jnp.int32)
        self_id_opp = jnp.zeros((N_opp_total,), dtype=jnp.int32)

        def step_fn(carry, _):
            st, key = carry
            k_sp0, k_sp1, k_op_m, k_op_o, ks, key = jax.random.split(key, 6)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            t_frac = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)

            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            sp_tf = t_frac[:N_sp]
            lg_sp0, _ = actor.apply(ap, sp_o0)
            lg_sp1, _ = actor.apply(ap, sp_o1)
            a_sp0, raw_sp0, lp_sp0 = sample_action_and_logp(lg_sp0, k_sp0, arch_cfg.action_mode)
            a_sp1, raw_sp1, lp_sp1 = sample_action_and_logp(lg_sp1, k_sp1, arch_cfg.action_mode)
            vf_sp0 = hl_gauss_value(critic.apply(cp, sp_o0, sp_o1, time_frac=sp_tf, self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
            vf_sp1 = -vf_sp0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(cp, sp_o1, sp_o0, time_frac=sp_tf, self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)

            op_o0 = jax.tree.map(lambda x: x[N_sp:], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:], obs1)
            op_tf = t_frac[N_sp:]
            pick = lambda x0, x1, m: jnp.where(m.reshape((N_opp_total,) + (1,) * (x0.ndim - 1)), x0, x1)
            main_obs = jax.tree.map(lambda a, b: pick(a, b, main_is_p0_slot), op_o0, op_o1)
            opp_obs = jax.tree.map(lambda a, b: pick(b, a, main_is_p0_slot), op_o0, op_o1)

            lg_m, _ = actor.apply(ap, main_obs)
            a_m, raw_m, lp_m = sample_action_and_logp(lg_m, k_op_m, arch_cfg.action_mode)
            vf_m = hl_gauss_value(critic.apply(cp, main_obs, opp_obs, time_frac=op_tf, self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)

            opp_obs_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), opp_obs)
            k_op_g = jax.random.split(k_op_o, G)

            def run_slot(p_slot, o_slot, k_slot):
                lg, _ = actor.apply(p_slot, o_slot)
                amd, _, _ = sample_action_and_logp(lg, k_slot, arch_cfg.action_mode)
                return amd

            a_opp = jax.vmap(run_slot)(opp_slot_params, opp_obs_g, k_op_g).reshape((N_opp_total, 4))
            a_op0 = jnp.where(main_is_p0_slot[:, None], a_m, a_opp)
            a_op1 = jnp.where(main_is_p0_slot[:, None], a_opp, a_m)

            acts_all = jnp.stack([jnp.concatenate([a_sp0, a_op0], axis=0), jnp.concatenate([a_sp1, a_op1], axis=0)], axis=1)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(
                    s, a, k, repeats=5, stochastic_hspace=True,
                    random_orbit_prob=args.random_orbit_prob,
                    asymmetric_res_prob=args.asym_res_prob,
                    allow_early_ammo_trunc=True,
                )
            )(st, acts_all, jax.random.split(ks, N))
            dones_all = (terms | truncs).astype(jnp.float32)

            rew_m = jnp.where(main_is_p0_slot, rews[N_sp:, 0], rews[N_sp:, 1])
            l_obs = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o0, sp_o1, main_obs)
            l_opp = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o1, sp_o0, opp_obs)
            l_tf = jnp.concatenate([sp_tf, sp_tf, op_tf], axis=0)
            l_oid = jnp.concatenate([self_id_sp, self_id_sp, opp_env_ids], axis=0)
            l_act = jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), raw_sp0, raw_sp1, raw_m)
            l_lp = jnp.concatenate([lp_sp0, lp_sp1, lp_m], axis=0)
            l_val = jnp.concatenate([vf_sp0, vf_sp1, vf_m], axis=0)
            l_rew = jnp.concatenate([rews[:N_sp, 0], rews[:N_sp, 1], rew_m], axis=0)
            l_done = jnp.concatenate([dones_all[:N_sp], dones_all[:N_sp], dones_all[N_sp:]], axis=0)

            op_done = dones_all[N_sp:].reshape((G, N_g)) > 0.5
            op_rew_m = rew_m.reshape((G, N_g))
            sw = jnp.sum(op_done & (op_rew_m > 0.5), axis=1)
            sl = jnp.sum(op_done & (op_rew_m < -0.5), axis=1)
            sd = jnp.sum(op_done & (jnp.abs(op_rew_m) <= 0.5), axis=1)
            return (next_st, key), (l_obs, l_opp, l_tf, l_oid, l_act, l_lp, l_val, l_rew, l_done, sw, sd, sl)

        k_r, k_p = jax.random.split(rng)
        (states, _), traj = jax.lax.scan(step_fn, (states, k_r), None, length=T)
        obs_b, opp_b, tf_b, oid_b, act_b, lp_b, val_b, rew_b, done_b, sw_b, sd_b, sl_b = traj

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        sp_lo0, sp_lo1 = jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1)
        op_lo0, op_lo1 = jax.tree.map(lambda x: x[N_sp:], lo0), jax.tree.map(lambda x: x[N_sp:], lo1)
        pick = lambda x0, x1, m: jnp.where(m.reshape((N_opp_total,) + (1,) * (x0.ndim - 1)), x0, x1)
        lmo = jax.tree.map(lambda a, b: pick(a, b, main_is_p0_slot), op_lo0, op_lo1)
        loo = jax.tree.map(lambda a, b: pick(b, a, main_is_p0_slot), op_lo0, op_lo1)
        lv0 = hl_gauss_value(critic.apply(cp, sp_lo0, sp_lo1, time_frac=ltf[:N_sp], self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
        lv1 = -lv0 if arch_cfg.antisymmetric_critic else hl_gauss_value(critic.apply(cp, sp_lo1, sp_lo0, time_frac=ltf[:N_sp], self_id=self_id_sp, opp_id=self_id_sp), arch_cfg)
        lvm = hl_gauss_value(critic.apply(cp, lmo, loo, time_frac=ltf[N_sp:], self_id=self_id_opp, opp_id=opp_env_ids), arch_cfg)
        last_val = jnp.concatenate([lv0, lv1, lvm], axis=0)

        adv_b, ret_b = compute_gae(rew_b, val_b, done_b, last_val, 0.998, 0.95)
        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_obs, f_opp = jax.tree.map(flat, obs_b), jax.tree.map(flat, opp_b)
        f_tf, f_oid, f_act, f_lp, f_adv, f_ret = flat(tf_b), flat(oid_b), flat(act_b), flat(lp_b), flat(adv_n), flat(ret_b)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (jax.tree.map(shuf, f_obs), jax.tree.map(shuf, f_opp), shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret))

            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mo, mopp, mtf, moid, ma, mlp, madv, mret = mb
                msid = jnp.zeros((mb_size,), dtype=jnp.int32)

                def al(p):
                    lg, _ = actor.apply(p, mo)
                    nlp, ent = action_logp_and_entropy(lg, ma, arch_cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    pg = jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 0.8, 1.2)))
                    kl = jnp.mean((r - 1.0) - (nlp - mlp))
                    return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent), kl)

                def cl(p):
                    l = jnp.mean(hl_gauss_loss(critic.apply(p, mo, mopp, time_frac=mtf, self_id=msid, opp_id=moid), mret, arch_cfg))
                    return l, l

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
            "slot_w": jnp.sum(sw_b, axis=0), "slot_d": jnp.sum(sd_b, axis=0), "slot_l": jnp.sum(sl_b, axis=0),
        }

    K = len(pool_params)
    # Give red-team exploiters low initial score prior so they are sampled aggressively from iter 1!
    p_w = np.array([0.2 if rt else 1.0 for rt in is_redteam], dtype=np.float64)
    p_d = np.zeros(K, dtype=np.float64)
    p_l = np.array([1.8 if rt else 1.0 for rt in is_redteam], dtype=np.float64)

    t0 = time.time()
    best_score = -1e9
    for u in range(1, num_updates + 1):
        scores = (p_w + 0.5 * p_d) / np.maximum(p_w + p_d + p_l, 1e-6)
        w_hard = (1.0 - scores) ** 2 + 0.02
        # Give explicit extra sampling boost to explicit red-team exploiters
        w_hard = w_hard * np.array([2.5 if rt else 1.0 for rt in is_redteam])
        probs = 0.80 * (w_hard / w_hard.sum()) + 0.20 / K
        chosen = np_rng.choice(K, size=G, replace=True, p=probs)
        stacked = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *[jax.tree.map(jnp.asarray, pool_params[i]) for i in chosen])
        opp_ids = jnp.array([(int(i) + 1) % arch_cfg.max_opponents for i in chosen], dtype=jnp.int32)

        frac = min(1.0, (u - 1) / max(num_updates - 1, 1))
        cur_ent = jnp.asarray(args.ent_coef * (1.0 - frac) + args.ent_coef_end * frac, dtype=jnp.float32)
        rng, ku = jax.random.split(rng)
        actor_params, critic_params, opt_a, opt_c, states, m = update_step(
            actor_params, critic_params, opt_a, opt_c, stacked, opp_ids, states, ku, cur_ent
        )
        sw, sd, sl = np.asarray(m["slot_w"]), np.asarray(m["slot_d"]), np.asarray(m["slot_l"])
        p_w *= 0.985; p_d *= 0.985; p_l *= 0.985
        for s_i, idx in enumerate(chosen):
            p_w[idx] += float(sw[s_i]); p_d[idx] += float(sd[s_i]); p_l[idx] += float(sl[s_i])

        if u % 25 == 0 or u == num_updates:
            steps = u * N * T
            sps = steps / max(time.time() - t0, 1e-6)
            mean_pool_sc = float(np.mean((p_w + 0.5 * p_d) / np.maximum(p_w + p_d + p_l, 1e-6)))
            min_pool_sc = float(np.min((p_w + 0.5 * p_d) / np.maximum(p_w + p_d + p_l, 1e-6)))
            rec = {
                "iter": u, "env_steps": steps, "steps_per_sec": sps,
                "entropy": float(m["entropy"]), "explained_var": float(m["explained_var"]),
                "approx_kl": float(m["approx_kl"]),
                "pool_mean_score": round(mean_pool_sc, 4),
                "pool_min_score": round(min_pool_sc, 4),
            }
            if u % args.eval_every == 0 or u == num_updates:
                ev = evaluate_against_benchmarks(actor_params, arch_cfg, benchmarks, n_games=args.eval_games, seed=u * 19)
                rec.update(ev)
                rec["wr_vs_pfsp"] = ev["score_pfsp_classic"]
                # Also measure score against every harvested Red-Team Exploiter!
                cand_ag = make_policy_agent_from_params("hardened", actor_params, arch_cfg)
                rt_scores = []
                for rta in redteam_agents:
                    rc = eval_head_to_head(cand_ag, rta, n_games=256, random_orbit_prob=0.5, seed=u * 23)
                    rec[f"vs_{rta.name}"] = round(rc["score"], 4)
                    rt_scores.append(rc["score"])
                rt_min = float(min(rt_scores)) if rt_scores else 0.5
                rec["min_vs_redteam"] = round(rt_min, 4)
                # Composite promotion metric: robustness vs pool/redteam + general strength
                promo = 0.5 * (0.5 * ev["score_pfsp_classic"] + 0.5 * ev["score_pfsp_rand"]) + 0.5 * rt_min
                if promo > best_score:
                    best_score = promo
                    save_checkpoint(run_dir / "best.pkl", actor_params, critic_params, arch_cfg, rec)
                save_checkpoint(run_dir / "latest.pkl", actor_params, critic_params, arch_cfg, rec)
            summary = f"ent={rec['entropy']:.2f} ev={rec['explained_var']:.2f} pool_min={rec['pool_min_score']:.2f}"
            if "score_pfsp_classic" in rec:
                summary += f" | vs_pfsp(C={rec['score_pfsp_classic']:.3f},R={rec['score_pfsp_rand']:.3f},G={rec['score_pfsp_classic_greedy']:.3f}) min_rt={rec['min_vs_redteam']:.3f}"
            tracker.log_metrics(rec, summary=summary)
            print(f"[HARDEN u={u:4d}/{num_updates}] steps={steps:>10,} sps={sps:>8,.0f} | {summary}", flush=True)

    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, arch_cfg, {"env_steps": num_updates * N * T})
    tracker.finish(status="completed", env_steps=num_updates * N * T, summary=f"best_promo={best_score:.3f}")


if __name__ == "__main__":
    main()
