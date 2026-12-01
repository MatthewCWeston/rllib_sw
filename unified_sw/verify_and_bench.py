#!/usr/bin/env python3
"""
Fast TPU v5e-1 profiling & throughput benchmark:
  - Separates rollout vs post-rollout critic vs PPO update timing!
  - Tests 2L vs 1L critic, N=1024/2048/4096, T=32/64, mb=4096/8192/16384, epochs=2/3!
  - Also benchmarks pure Exploiter (zero wasted wmask=0 compute) throughput!
"""
import sys
import time
import jax
import jax.numpy as jnp
import optax

sys.path.insert(0, "/content/rllib_sw")
from unified_sw.env import DEFAULT_MAX_TIME, auto_reset_step_1v1, get_both_obs, reset_1v1
from unified_sw.model import (
    ArchConfig,
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    sample_action_and_logp,
)


def bench_ppo(label, cfg: ArchConfig, N: int, N_sp: int, T: int, G: int, mb_size: int, ppo_epochs: int = 3, n_iters: int = 8):
    N_opp = N - N_sp
    N_g = N_opp // G
    learner_envs = 2 * N_sp + N_opp
    batch_size = T * learner_envs
    num_mbs = batch_size // mb_size

    actor = SpaceWarActor(cfg)
    critic = SpaceWarCritic(cfg)
    rng = jax.random.PRNGKey(0)
    ka, kc, ke, rng = jax.random.split(rng, 4)
    st0 = reset_1v1(ke, 0.5)
    o0, _ = jax.tree.map(lambda x: x[None, ...], get_both_obs(st0))
    ap = actor.init(ka, o0)
    cp = critic.init(kc, o0, None, time_frac=jnp.zeros((1,)), self_id=jnp.zeros((1,), jnp.int32), opp_id=jnp.zeros((1,), jnp.int32))
    tx = optax.chain(optax.clip_by_global_norm(0.5), optax.adamw(3e-4, eps=1e-5, weight_decay=1e-4))
    oa, oc = tx.init(ap), tx.init(cp)
    opp_params = jax.tree.map(lambda x: jnp.broadcast_to(x[None, ...], (G,) + x.shape).copy(), ap)
    opp_ids = jnp.arange(1, G + 1, dtype=jnp.int32)
    states = jax.vmap(lambda k: reset_1v1(k, 0.5))(jax.random.split(ke, N))
    half_g = N_g // 2
    main_is_p0 = jnp.tile(jnp.concatenate([jnp.ones(half_g, jnp.bool_), jnp.zeros(N_g - half_g, jnp.bool_)]), G)
    sid_mb = jnp.zeros((mb_size,), jnp.int32)
    sid_l = jnp.zeros((learner_envs,), jnp.int32)

    @jax.jit
    def rollout_only(ap, opp_params, states, rng):
        def step_fn(carry, _):
            st, key = carry
            k_a, k_o, ks, key = jax.random.split(key, 4)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            tf = st.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
            sp_o0 = jax.tree.map(lambda x: x[:N_sp], obs0)
            sp_o1 = jax.tree.map(lambda x: x[:N_sp], obs1)
            op_o0 = jax.tree.map(lambda x: x[N_sp:], obs0)
            op_o1 = jax.tree.map(lambda x: x[N_sp:], obs1)
            pick = lambda a, b: jnp.where(main_is_p0.reshape((N_opp,) + (1,) * (a.ndim - 1)), a, b)
            main_obs = jax.tree.map(pick, op_o0, op_o1)
            opp_obs = jax.tree.map(pick, op_o1, op_o0)
            l_in = extract_obs_features(jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], axis=0), sp_o0, sp_o1, main_obs), cfg)
            l_amd, l_raw, l_lp = sample_action_and_logp(actor.apply(ap, l_in), k_a, cfg.action_mode)
            a_sp0, a_sp1, a_m = l_amd[:N_sp], l_amd[N_sp:2 * N_sp], l_amd[2 * N_sp:]
            opp_in_g = jax.tree.map(lambda x: x.reshape((G, N_g) + x.shape[1:]), extract_obs_features(opp_obs, cfg))
            a_opp = jax.vmap(lambda ps, os_, ks_: sample_action_and_logp(actor.apply(ps, os_), ks_, cfg.action_mode)[0])(
                opp_params, opp_in_g, jax.random.split(k_o, G)
            ).reshape((N_opp, 4))
            a_op0 = jnp.where(main_is_p0[:, None], a_m, a_opp)
            a_op1 = jnp.where(main_is_p0[:, None], a_opp, a_m)
            acts = jnp.stack([jnp.concatenate([a_sp0, a_op0], axis=0), jnp.concatenate([a_sp1, a_op1], axis=0)], axis=1)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(s, a, k, repeats=5, stochastic_hspace=True, random_orbit_prob=0.5, allow_early_ammo_trunc=True)
            )(st, acts, jax.random.split(ks, N))
            dones = (terms | truncs).astype(jnp.float32)
            rew_m = jnp.where(main_is_p0, rews[N_sp:, 0], rews[N_sp:, 1])
            return (next_st, key), (l_in, jnp.concatenate([tf[:N_sp], tf[:N_sp], tf[N_sp:]], 0), l_raw, l_lp,
                                    jnp.concatenate([rews[:N_sp, 0], rews[:N_sp, 1], rew_m], 0),
                                    jnp.concatenate([dones[:N_sp], dones[:N_sp], dones[N_sp:]], 0))
        (states, _), traj = jax.lax.scan(step_fn, (states, rng), None, length=T)
        return states, traj

    @jax.jit
    def update_step(ap, cp, oa, oc, opp_params, opp_ids, states, rng):
        opp_env_ids = jnp.repeat(opp_ids, N_g)
        oid_l = jnp.concatenate([jnp.zeros((2 * N_sp,), jnp.int32), opp_env_ids], axis=0)
        k_r, k_p = jax.random.split(rng)
        states, (in_b, tf_b, act_b, lp_b, rew_b, done_b) = rollout_only(ap, opp_params, states, k_r)

        lo0, lo1 = jax.vmap(get_both_obs)(states)
        ltf = states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME)
        pick = lambda a, b: jnp.where(main_is_p0.reshape((N_opp,) + (1,) * (a.ndim - 1)), a, b)
        lo_m = jax.tree.map(pick, jax.tree.map(lambda x: x[N_sp:], lo0), jax.tree.map(lambda x: x[N_sp:], lo1))
        last_in = extract_obs_features(jax.tree.map(lambda a, b, c: jnp.concatenate([a, b, c], 0),
                                                    jax.tree.map(lambda x: x[:N_sp], lo0), jax.tree.map(lambda x: x[:N_sp], lo1), lo_m), cfg)
        last_l_tf = jnp.concatenate([ltf[:N_sp], ltf[:N_sp], ltf[N_sp:]], 0)

        flat = lambda x: x.reshape((batch_size,) + x.shape[2:])
        f_in = jax.tree.map(flat, in_b)
        f_tf, f_act, f_lp = flat(tf_b), flat(act_b), flat(lp_b)
        f_oid = jnp.broadcast_to(oid_l[None, :], (T, learner_envs)).reshape((batch_size,))
        c_in = jax.tree.map(lambda x: x.reshape((num_mbs, mb_size) + x.shape[1:]), f_in)
        _, c_val = jax.lax.scan(
            lambda _, inp: (None, critic.apply(cp, inp[0], None, time_frac=inp[1], self_id=sid_mb, opp_id=inp[2])),
            None, (c_in, f_tf.reshape((num_mbs, mb_size)), f_oid.reshape((num_mbs, mb_size))),
        )
        val_b = c_val.reshape((T, learner_envs))
        last_val = critic.apply(cp, last_in, None, time_frac=last_l_tf, self_id=sid_l, opp_id=oid_l)

        def gae_fn(carry, inp):
            gae, nv = carry; r, v, d = inp; nd = 1.0 - d
            gae = (r + 0.998 * nv * nd - v) + 0.998 * 0.95 * nd * gae
            return (gae, v), gae
        _, adv_b = jax.lax.scan(gae_fn, (jnp.zeros_like(last_val), last_val), (rew_b, val_b, done_b), reverse=True)
        ret_b = adv_b + val_b
        adv_n = (adv_b - jnp.mean(adv_b)) / (jnp.std(adv_b) + 1e-8)
        f_adv, f_ret = flat(adv_n), flat(ret_b)

        def ppo_epoch(carry, key):
            ap2, cp2, oa2, oc2 = carry
            perm = jax.random.permutation(key, batch_size)
            shuf = lambda x: x[perm].reshape((num_mbs, mb_size) + x.shape[1:])
            mbs = (jax.tree.map(shuf, f_in), shuf(f_tf), shuf(f_oid), shuf(f_act), shuf(f_lp), shuf(f_adv), shuf(f_ret))
            def mb_step(c2, mb):
                ap3, cp3, oa3, oc3 = c2
                mi, mtf, moid, ma, mlp, madv, mret = mb
                def al(p):
                    lg = actor.apply(p, mi)
                    nlp, ent = action_logp_and_entropy(lg, ma, cfg.action_mode)
                    r = jnp.exp(nlp - mlp)
                    return jnp.mean(jnp.maximum(-madv * r, -madv * jnp.clip(r, 0.8, 1.2))) - 0.001 * jnp.mean(ent)
                def cl(p):
                    return 0.5 * jnp.mean((critic.apply(p, mi, None, time_frac=mtf, self_id=sid_mb, opp_id=moid) - mret) ** 2)
                ga = jax.grad(al)(ap3); gc = jax.grad(cl)(cp3)
                ua, oa3 = tx.update(ga, oa3, ap3); uc, oc3 = tx.update(gc, oc3, cp3)
                return (optax.apply_updates(ap3, ua), optax.apply_updates(cp3, uc), oa3, oc3), None
            (ap2, cp2, oa2, oc2), _ = jax.lax.scan(mb_step, (ap2, cp2, oa2, oc2), mbs)
            return (ap2, cp2, oa2, oc2), None
        (ap, cp, oa, oc), _ = jax.lax.scan(ppo_epoch, (ap, cp, oa, oc), jax.random.split(k_p, ppo_epochs))
        return ap, cp, oa, oc, states

    # Warmup rollout + full
    states_r, _ = rollout_only(ap, opp_params, states, jax.random.PRNGKey(9))
    jax.block_until_ready(states_r.time)
    tr0 = time.time()
    for i in range(n_iters):
        states_r, _ = rollout_only(ap, opp_params, states_r, jax.random.PRNGKey(10 + i))
    jax.block_until_ready(states_r.time)
    roll_ms = (time.time() - tr0) / n_iters * 1000.0

    t0 = time.time()
    ap, cp, oa, oc, states = update_step(ap, cp, oa, oc, opp_params, opp_ids, states, jax.random.PRNGKey(1))
    jax.block_until_ready(states.time)
    t_comp = time.time() - t0

    t1 = time.time()
    for i in range(n_iters):
        ap, cp, oa, oc, states = update_step(ap, cp, oa, oc, opp_params, opp_ids, states, jax.random.PRNGKey(i + 2))
    jax.block_until_ready(states.time)
    dt = time.time() - t1
    upd_ms = dt / n_iters * 1000.0
    print(f"  {label:46s} | comp={t_comp:4.1f}s | env_sps={n_iters*N*T/dt:>8,.0f} | lrn_sps={n_iters*batch_size/dt:>8,.0f} | "
          f"roll={roll_ms:5.0f}ms tot={upd_ms:5.0f}ms (roll {roll_ms/upd_ms*100:2.0f}%)", flush=True)


def main():
    print("=== TPU v5e-1 PPO PROFILING & SPEEDUP MATRIX (neon_branch baseline = 21,800 env_sps) ===", flush=True)
    tests = [
        ("2L-crit | N=1024 T=32 mb=2048 G=8 ep=3", ArchConfig(critic_layers=2, attn_impl="vpu"), 1024, 512, 32, 8, 2048, 3),
        ("1L-crit | N=1024 T=32 mb=2048 G=8 ep=3", ArchConfig(critic_layers=1, attn_impl="vpu"), 1024, 512, 32, 8, 2048, 3),
        ("2L-crit | N=1024 T=32 mb=2048 G=8 ep=2", ArchConfig(critic_layers=2, attn_impl="vpu"), 1024, 512, 32, 8, 2048, 2),
        ("1L-crit | N=1024 T=32 mb=2048 G=8 ep=2", ArchConfig(critic_layers=1, attn_impl="vpu"), 1024, 512, 32, 8, 2048, 2),
        ("1L-crit | N=2048 T=32 mb=2048 G=8 ep=3", ArchConfig(critic_layers=1, attn_impl="vpu"), 2048, 1024, 32, 8, 2048, 3),
        ("1L-crit | N=2048 T=32 mb=2048 G=8 ep=2", ArchConfig(critic_layers=1, attn_impl="vpu"), 2048, 1024, 32, 8, 2048, 2),
        ("1L-crit | N=2048 T=32 mb=4096 G=8 ep=3", ArchConfig(critic_layers=1, attn_impl="vpu"), 2048, 1024, 32, 8, 4096, 3),
        ("1L-crit | EXPLOITER N=2048 T=32 mb=2048 ep=3", ArchConfig(critic_layers=1, attn_impl="vpu"), 2048, 0, 32, 8, 2048, 3),
        ("1L-crit | EXPLOITER N=2048 T=32 mb=2048 ep=2", ArchConfig(critic_layers=1, attn_impl="vpu"), 2048, 0, 32, 8, 2048, 2),
    ]
    for t in tests:
        try:
            bench_ppo(*t)
        except Exception as e:
            print(f"  {t[0]:46s} | FAILED: {e}", flush=True)


if __name__ == "__main__":
    main()
