#!/usr/bin/env python3
"""
Mathematical & End-to-End Verification Suite for Shared Pi-Equivariant 4-Simplex Critic
+ Unified Bounded `emb_agent_id` (`carbon_sw`).

Runs safely on CPU (`JAX_PLATFORMS=cpu`) without touching TPU `/dev/vfio/0`.
Verifies:
  1. Exact Pi-equivariance: p(1,0,id1,id0) == Pi p(0,1,id0,id1) (< 1e-6),
     exact zero-sum antisymmetry on (p_W - p_L), and exact symmetry on (p_D, p_disc).
  2. Exact Delta^3 simplex closure (ret_probs >= 0, sum == 1.0) AND exact equivalence
     between `w . (ret_probs - probs)` and scalar GAE(gamma, lambda) for both zero-sum
     Mains and negative-sum shaped Exploiters.
  3. Recursive critic parameter migration from scalar checkpoints (`w2_main0_latest_milestone.pkl`)
     plus a live compiled cross-entropy gradient step across Main and Exploiter reward vectors.
"""
import os
import pickle
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
sys.path.insert(0, "/content/rllib_sw")

import jax
import jax.numpy as jnp
import optax

from carbon_sw.env import get_both_obs, reset_1v1
from carbon_sw.model import (
    ArchConfig,
    SpaceWarCritic,
    init_critic_id_row,
    permute_simplex4,
    simplex4_cross_entropy_loss,
    simplex4_reward_weights,
    simplex4_td_lambda,
)


def verify_all():
    cfg = ArchConfig(
        action_mode="joint24",
        use_physics_features=True,
        hs_reentry_fix=True,
        compact_missiles=0,
        d_model=128,
        num_layers=2,
        num_heads=4,
        ff_dim=512,
        ff_type="swiglu",
        cross_readout=True,
        head_hidden=256,
        critic_layers=2,
        critic_ff_dim=384,
        critic_mode="simplex4_sym",
        critic_head="simplex4",
        unified_agent_id=True,
        max_opponents=64,
        use_opp_id=True,
        compute_bf16=False,
    )
    critic = SpaceWarCritic(cfg)
    rng = jax.random.PRNGKey(1234)
    k1, k2, k3 = jax.random.split(rng, 3)

    B = 8
    sts = jax.vmap(lambda k: reset_1v1(k, 0.5))(jax.random.split(k1, B))
    obs0, obs1 = jax.vmap(get_both_obs)(sts)
    tf = jnp.linspace(0.0, 0.9, B)
    id0 = jnp.array([0, 1, 2, 3, 4, 5, 10, 12], dtype=jnp.int32)
    id1 = jnp.array([1, 0, 11, 0, 1, 15, 2, 3], dtype=jnp.int32)

    cp = critic.init(k2, obs0, obs1, time_frac=tf, self_id=id0, opp_id=id1)

    # 1. Verify exact Pi-equivariance & conservation laws
    p_01 = critic.apply(cp, obs0, obs1, time_frac=tf, self_id=id0, opp_id=id1)
    p_10 = critic.apply(cp, obs1, obs0, time_frac=tf, self_id=id1, opp_id=id0)
    pi_err = float(jnp.max(jnp.abs(p_10 - permute_simplex4(p_01))))
    sum_err = float(jnp.max(jnp.abs(jnp.sum(p_01, axis=-1) - 1.0)))
    zs_err = float(jnp.max(jnp.abs((p_01[:, 0] - p_01[:, 2]) + (p_10[:, 0] - p_10[:, 2]))))
    draw_sym_err = float(jnp.max(jnp.abs(p_01[:, 1] - p_10[:, 1])))
    disc_sym_err = float(jnp.max(jnp.abs(p_01[:, 3] - p_10[:, 3])))
    print(f"[TEST 1] Pi-equivariance err={pi_err:.2e} | simplex sum err={sum_err:.2e} | "
          f"zero-sum err={zs_err:.2e} | draw_sym={draw_sym_err:.2e} | disc_sym={disc_sym_err:.2e}")
    assert pi_err < 1e-6 and sum_err < 1e-6 and zs_err < 1e-6 and draw_sym_err < 1e-6 and disc_sym_err < 1e-6

    # 2. Verify Delta^3 TD(lambda) closure & exact scalar GAE equivalence across reward vectors
    T = 16
    ka, kb, kc, kd = jax.random.split(k3, 4)
    probs_b = jax.nn.softmax(jax.random.normal(ka, (T, B, 4)), axis=-1)
    last_probs = jax.nn.softmax(jax.random.normal(kb, (B, 4)), axis=-1)
    raw_rew_b = jax.random.choice(kc, jnp.array([-1.0, 0.0, 1.0]), shape=(T, B))
    done_b = (jax.random.uniform(kd, (T, B)) < 0.25).astype(jnp.float32)
    raw_rew_b = raw_rew_b * done_b
    gamma, lam = 0.998, 0.95

    ret_p = simplex4_td_lambda(raw_rew_b, done_b, probs_b, last_probs, gamma, lam)
    min_p = float(jnp.min(ret_p))
    ret_sum_err = float(jnp.max(jnp.abs(jnp.sum(ret_p, axis=-1) - 1.0)))
    assert min_p >= -1e-7 and ret_sum_err < 1e-5, f"Simplex violated: min={min_p}, sum_err={ret_sum_err}"

    for label, r_draw, c_step in [("Main(zero-sum)", 0.0, 0.0), ("ExpClassic(shaped)", -0.15, 1.5e-4), ("ExpBrawler(shaped)", -0.20, 2.0e-4)]:
        w = simplex4_reward_weights(r_draw, c_step, gamma)
        adv_simplex = jnp.einsum("tbk,k->tb", ret_p - probs_b, w)

        # Scalar GAE reference on exact per-step reward r_t = done*(r_term) - (1-done)*c_step
        is_draw = (done_b > 0.5) & (jnp.abs(raw_rew_b) < 0.5)
        r_term = raw_rew_b + jnp.where(is_draw, r_draw, 0.0)
        r_scalar = done_b * r_term - (1.0 - done_b) * c_step
        v_b = jnp.einsum("tbk,k->tb", probs_b, w)
        last_v = jnp.einsum("bk,k->b", last_probs, w)

        def scalar_gae(carry, inp):
            g, nv = carry; r, v, d = inp; nd = 1.0 - d
            g = (r + gamma * nv * nd - v) + gamma * lam * nd * g
            return (g, v), g

        _, adv_ref = jax.lax.scan(scalar_gae, (jnp.zeros_like(last_v), last_v), (r_scalar, v_b, done_b), reverse=True)
        gae_err = float(jnp.max(jnp.abs(adv_simplex - adv_ref)))
        print(f"[TEST 2] {label:20s}: max |w.(R_lam - p) - GAE_scalar| = {gae_err:.2e}")
        assert gae_err < 1e-5

    # 3. Verify recursive migration from Wave-2 scalar critic checkpoint + cross-entropy update
    ckpt_p = Path("/content/rllib_sw/carbon_sw/resume_checkpoints/w2_main0_latest_milestone.pkl")
    if ckpt_p.exists():
        with ckpt_p.open("rb") as f:
            ck = pickle.load(f)
        raw_cp = ck["critic_params"]
        copied = [0]

        def _merge_dict(f_node, r_node):
            if isinstance(f_node, dict) and isinstance(r_node, dict):
                return {k: (_merge_dict(v, r_node[k]) if k in r_node else v) for k, v in f_node.items()}
            if hasattr(f_node, "shape") and hasattr(r_node, "shape"):
                r_arr = jnp.asarray(r_node)
                if f_node.shape == r_arr.shape:
                    copied[0] += int(r_arr.size)
                    return r_arr
            return f_node

        migrated_cp = _merge_dict(cp, raw_cp)
        migrated_cp = init_critic_id_row(migrated_cp, target_id=12, source_id=0)
        tx = optax.adamw(1e-4)
        opt_st = tx.init(migrated_cp)
        loss_fn = lambda p: simplex4_cross_entropy_loss(
            critic.apply(p, obs0, obs1, time_frac=tf, self_id=id0, opp_id=id1, return_logits=True),
            ret_p[0],
        )
        l0, grads = jax.value_and_grad(loss_fn)(migrated_cp)
        upd, _ = tx.update(grads, opt_st, migrated_cp)
        migrated_cp2 = optax.apply_updates(migrated_cp, upd)
        l1 = loss_fn(migrated_cp2)
        print(f"[TEST 3] Migrated {copied[0]:,} critic trunk params cleanly | CE loss {float(l0):.4f} -> {float(l1):.4f}")
        assert float(l1) < float(l0)

    print("ALL SHARED 4-SIMPLEX PI-EQUIVARIANT CRITIC TESTS PASSED!")


if __name__ == "__main__":
    verify_all()
