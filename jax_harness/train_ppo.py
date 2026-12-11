"""
Phase 1: an agent trained from scratch by PPO, in self-play and against a pool of its own snapshots (see ppo.py). For the
first --bot-curriculum-steps, scripted bots stand in for the pool.

  python -m jax_harness.train_ppo --run-id S1_BOT_BALANCED --out-dir runs/phase1 --seed 101 --random-orbit-prob 0.55
"""
import argparse
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_harness.env import get_both_obs, reset_1v1
from jax_harness.model import ArchConfig, SpaceWarActor, SpaceWarCritic, init_critic_id_row
from jax_harness.ppo import adamw, grad_steps, make_update, pfsp_probs, save_checkpoint

LR, LR_MIN_RATIO, CRITIC_LR_MULT = 3e-4, 0.15, 1.25 # Cosine decay over the run
ENT_COEF = (0.004, 0.0008) # Linear decay over the run
CLIP, ASYM_RES_PROB = 0.2, 0.15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--random-orbit-prob", type=float, required=True)
    ap.add_argument("--total-env-steps", type=int, default=100_000_000)
    ap.add_argument("--bot-curriculum-steps", type=int, default=0)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--num-envs", type=int, default=1536)
    ap.add_argument("--sp-envs", type=int, default=384)
    ap.add_argument("--anchor-envs", type=int, default=128)
    ap.add_argument("--num-slots", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--switch-every", type=int, default=32, help="Updates between changes of a slot's opponent")
    ap.add_argument("--snapshot-every", type=int, default=20, help="Updates between snapshots")
    ap.add_argument("--max-pool-size", type=int, default=64)
    ap.add_argument("--log-every", type=int, default=100)
    args = ap.parse_args()
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    N, T, G, max_pool = args.num_envs, args.rollout_steps, args.num_slots, args.max_pool_size
    cfg = ArchConfig()
    actor, critic = SpaceWarActor(cfg), SpaceWarCritic(cfg)
    k_a, k_c, k_e, rng = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    obs0, obs1 = jax.tree.map(lambda x: x[None], get_both_obs(reset_1v1(k_e)))
    ids = jnp.zeros(1, jnp.int32)
    actor_params, critic_params = actor.init(k_a, obs0), critic.init(k_c, obs0, obs1, jnp.zeros(1), ids, ids)

    num_updates, bot_updates = args.total_env_steps // (N * T), args.bot_curriculum_steps // (N * T)
    total_grad_steps = num_updates * grad_steps(N, args.sp_envs, T, args.minibatch_size)
    tx_a = adamw(optax.cosine_decay_schedule(LR, total_grad_steps, alpha=LR_MIN_RATIO))
    tx_c = adamw(optax.cosine_decay_schedule(LR * CRITIC_LR_MULT, total_grad_steps, alpha=LR_MIN_RATIO))
    opt_a, opt_c = tx_a.init(actor_params), tx_c.init(critic_params)
    bot_id = max_pool + 10 # Critic IDs: 0 for the learner, 1 + i for pool entry i, bot_id + kind for the bots
    update, reset_slots = make_update(cfg, tx_a, tx_c, N, G, args.sp_envs, args.anchor_envs, bot_id, T,
                                      args.minibatch_size, clip=CLIP, asym_res_prob=ASYM_RES_PROB)

    # Pool of snapshots, with the learner's decayed wins, draws and losses against each
    pool = jax.tree.map(lambda x: jnp.repeat(x[None], max_pool, axis=0), actor_params)
    pool_size, wdl = 1, np.zeros((3, max_pool))
    slot_idx = np.zeros(G, np.int32)
    switch_gap = max(args.switch_every // G, 1)
    env_ro = jnp.full(N, args.random_orbit_prob)
    states = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob, ASYM_RES_PROB))(jax.random.split(k_e, N))
    np_rng = np.random.default_rng(args.seed + 101)
    t0 = time.time()
    for u in range(1, num_updates + 1):
        use_bots = u <= bot_updates
        if not use_bots and pool_size > 1: # Slots change opponent in turn; the last always plays the newest snapshot
            switch = np.zeros(G, bool)
            for g in range(G):
                if u % args.switch_every == g * switch_gap % args.switch_every:
                    new = pool_size - 1 if g == G - 1 else np_rng.choice(pool_size, p=pfsp_probs(*wdl[:, :pool_size]))
                    switch[g] = new != slot_idx[g]
                    slot_idx[g] = new
            if switch.any():
                rng, k = jax.random.split(rng)
                states = reset_slots(states, switch, k, env_ro)

        frac = (u - 1) / max(num_updates - 1, 1)
        slot_ids = np.full(G, bot_id) if use_bots else slot_idx + 1
        rng, k = jax.random.split(rng)
        actor_params, critic_params, opt_a, opt_c, states, m = update(
            actor_params, critic_params, opt_a, opt_c, jax.tree.map(lambda p: p[slot_idx], pool), jnp.asarray(slot_ids, jnp.int32),
            env_ro, states, k, ENT_COEF[0] * (1 - frac) + ENT_COEF[1] * frac, args.draw_reward, args.step_cost, 0, use_bots)

        if not use_bots:
            slot_wdl = np.asarray(m["slot_wdl"])
            for g in range(G):
                wdl[:, slot_idx[g]] = 0.99 * wdl[:, slot_idx[g]] + slot_wdl[:, g]
            if u % args.snapshot_every == 0: # Add a snapshot, replacing the one the learner beats most once the pool is full
                if pool_size < max_pool:
                    i, pool_size = pool_size, pool_size + 1
                else:
                    i = int(np.argmax((wdl[0] + 0.5 * wdl[1] + 0.5) / (wdl.sum(0) + 1.0)))
                pool = jax.tree.map(lambda b, x: b.at[i].set(x), pool, actor_params)
                critic_params = init_critic_id_row(critic_params, i + 1, 0)
                wdl[:, i] = 0.0

        if u % args.log_every == 0 or u == num_updates:
            sp_draws, sp_games = np.asarray(m["sp_draws"])
            rec = {"update": u, "env_steps": u * N * T, "minutes": round((time.time() - t0) / 60, 1), "pool": pool_size,
                   **{k: round(float(m[k]), 4) for k in ["entropy", "approx_kl", "explained_var", "vf_loss"]},
                   "sp_draw_rate": round(sp_draws / max(sp_games, 1), 3)}
            print(json.dumps(rec), flush=True)
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
    save_checkpoint(run_dir / "final.pkl", actor_params, critic_params, {"env_steps": num_updates * N * T})


if __name__ == "__main__":
    main()
