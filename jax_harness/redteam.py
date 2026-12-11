"""
A red-team exploiter: PPO against one frozen target (playing half its games as each player), with a scalar critic and
rewards shaped by --draw-reward and --step-cost. It starts from scratch, or from --init-ckpt's actor after VF_WARMUP
critic-only updates. Every --eval-every updates it plays the target from classic and from random-orbit starts, keeping
the best actor by mean score as best_exploiter.pkl and by classic score as best_classic_exploiter.pkl; summary.json
records their peak scores.

  python -m jax_harness.redteam --run-id rt_01 --out-dir runs/assassins --target champ0.pkl --seed 9101 --random-orbit-prob 0.5
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import optax

from jax_harness.env import get_both_obs, reset_1v1
from jax_harness.evaluate import round_robin
from jax_harness.model import ArchConfig, SpaceWarActor, SpaceWarCritic
from jax_harness.ppo import adamw, grad_steps, load_checkpoint, make_update, save_checkpoint

LR, LR_MIN_RATIO, CRITIC_LR_MULT = 2.5e-4, 0.12, 1.5 # The critic's learning rate is constant
CLIP = 0.18
ENT_COEF = {False: (0.0045, 0.0008), True: (0.0012, 0.0004)} # From scratch / warm-started: linear decay over the run
VF_WARMUP = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--init-ckpt")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--random-orbit-prob", type=float, required=True)
    ap.add_argument("--draw-reward", type=float, default=0.0)
    ap.add_argument("--step-cost", type=float, default=0.0)
    ap.add_argument("--total-env-steps", type=int, default=70_000_000)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-games", type=int, default=512)
    args = ap.parse_args()
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    N, T = args.num_envs, args.rollout_steps
    cfg = ArchConfig(critic_head="scalar", critic_layers=1, critic_ff_dim=256)
    k_a, k_c, k_e, rng = jax.random.split(jax.random.PRNGKey(args.seed), 4)
    obs0 = jax.tree.map(lambda x: x[None], get_both_obs(reset_1v1(k_e))[0])
    actor_params = load_checkpoint(args.init_ckpt)[0] if args.init_ckpt else SpaceWarActor(cfg).init(k_a, obs0)
    critic_params = SpaceWarCritic(cfg).init(k_c, obs0, time_frac=jnp.zeros(1))
    target = load_checkpoint(args.target)[0]

    num_updates = args.total_env_steps // (N * T)
    tx_a = adamw(optax.cosine_decay_schedule(LR, num_updates * grad_steps(N, 0, T, args.minibatch_size), alpha=LR_MIN_RATIO))
    tx_c = adamw(LR * CRITIC_LR_MULT)
    opt_a, opt_c = tx_a.init(actor_params), tx_c.init(critic_params)
    update, _ = make_update(cfg, tx_a, tx_c, N, 1, rollout_steps=T, minibatch_size=args.minibatch_size, clip=CLIP)
    target_slot, env_ro = jax.tree.map(lambda x: x[None], target), jnp.full(N, args.random_orbit_prob)
    states = jax.vmap(lambda k: reset_1v1(k, args.random_orbit_prob))(jax.random.split(k_e, N))

    ent_coef = ENT_COEF[args.init_ckpt is not None]
    best = {"peak_comb": 0.0, "peak_classic": 0.0}
    for u in range(1, num_updates + 1):
        rng, k = jax.random.split(rng)
        frac = (u - 1) / max(num_updates - 1, 1)
        actor_params, critic_params, opt_a, opt_c, states, m = update(
            actor_params, critic_params, opt_a, opt_c, target_slot, jnp.zeros(1, jnp.int32), env_ro, states, k,
            ent_coef[0] * (1 - frac) + ent_coef[1] * frac, args.draw_reward, args.step_cost, 0,
            train_actor=args.init_ckpt is None or u > VF_WARMUP)
        if u % args.eval_every == 0 or u == num_updates:
            classic, rand = (round_robin([actor_params, target], args.eval_games, ro, u * seed)[0, 1] / args.eval_games
                             for ro, seed in [(0.0, 13), (1.0, 17)])
            w, d, l = m["slot_wdl"][:, 0].tolist()
            rec = {"update": u, "env_steps": u * N * T, "train_score": round((w + 0.5 * d) / max(w + d + l, 1), 4),
                   "explained_var": round(float(m["explained_var"]), 3), "classic": classic, "random": rand}
            print(json.dumps(rec), flush=True)
            with (run_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            for name, key, score in [("best_exploiter", "peak_comb", 0.5 * (classic + rand)), ("best_classic_exploiter", "peak_classic", classic)]:
                if score > best[key]:
                    best[key] = score
                    save_checkpoint(run_dir / f"{name}.pkl", actor_params, critic_params, rec)
    (run_dir / "summary.json").write_text(json.dumps(best, indent=2))


if __name__ == "__main__":
    main()
