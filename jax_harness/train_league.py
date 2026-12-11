"""
A league wave (W1 and W2 of the campaign): two main agents and four exploiters, sharing one critic (each with its own
critic ID), train for --total-rounds rounds against each other and a pool of past snapshots. Each round:
  1. each main trains MAIN_UPDATES updates in self-play, against scripted bots (anchors) and against 9 opponent slots:
     the other main, exp_persist, exp_classic, exp_reset, two slots of exploiter snapshots (PFSP), the rest of the pool
     (PFSP with Nash weights) and the newest snapshot;
  2. exp_persist, exp_classic and exp_reset train EXP_UPDATES updates each against the two mains;
  3. exp_league trains EXP_UPDATES updates against the two mains and the pool (PFSP);
  4. snapshots join the pool: the mains' every 4 rounds and exp_persist's every 8; exp_classic, exp_reset and
     exp_league are snapshotted when they beat their opponents (or run out of rounds), and then restart from a main
     or a seed.
Every --eval-every-rounds, a round robin between the learners and 20 pool entries updates the pool's Nash weights,
and the learners are saved as main0_rNNN.pkl, main1_rNNN.pkl, expp_rNNN.pkl and expc_rNNN.pkl.

  python -m jax_harness.train_league --run-id W1 --out-dir runs --init-ckpts A.pkl B.pkl C.pkl --exp-classic-ckpt D.pkl
      --seed 2026 --lr 8e-5 --lr-min-ratio 0.3 --exp-lr 1.4e-4 --critic-lr 1.1e-4 --ent-coef 1e-3 3e-4 --exp-ent-coef 7e-4
"""
import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

from jax_harness.env import reset_1v1
from jax_harness.evaluate import rate
from jax_harness.model import ArchConfig, init_critic_id_row
from jax_harness.ppo import adamw, grad_steps, load_checkpoint, make_update, pfsp_probs, save_checkpoint

MAIN_UPDATES, EXP_UPDATES = 16, 12 # Per round
CLIP, ASYM_RES_PROB = 0.15, 0.15
SWITCH_EVERY = 16 # Updates between changes of a slot's opponent
EXP_WIN_THRESH, EXP_MAX_ROUNDS = 0.55, 24 # Exploiters are snapshotted and reset on reaching a score or a number of rounds
LIVE_SLOTS = 4 # A main's slots for the other main, exp_persist, exp_classic and exp_reset
ID_OFFSET = 10 # Critic ID of pool entry i


@dataclass
class Learner:
    name: str
    self_id: int # Critic ID
    ro: float # Random-orbit probability of its games
    draw_reward: float
    step_cost: float
    actor: Any = None
    opt_a: Any = None
    states: Any = None
    slot_idx: Any = None # Pool entry in each opponent slot
    rounds: int = 0 # Since its last reset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-ckpts", nargs="+", required=True, help="Seeds of main_0, main_1 and exp_persist, then more seeds for the pool")
    ap.add_argument("--exp-classic-ckpt", required=True)
    ap.add_argument("--inject-exploiters", nargs="*", default=[], help="Exploiters to add to the pool")
    ap.add_argument("--inject-classic-exploiters", nargs="*", default=[], help="Exploiters to add to the pool, played from classic starts")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lr", type=float, required=True, help="Mains' learning rate, cosine-decayed over the wave")
    ap.add_argument("--lr-min-ratio", type=float, required=True)
    ap.add_argument("--exp-lr", type=float, required=True)
    ap.add_argument("--critic-lr", type=float, required=True)
    ap.add_argument("--ent-coef", type=float, nargs=2, required=True, help="Mains' entropy coefficient, linear from first to second")
    ap.add_argument("--exp-ent-coef", type=float, required=True)
    ap.add_argument("--total-rounds", type=int, default=320)
    ap.add_argument("--num-envs", type=int, default=1664)
    ap.add_argument("--sp-envs", type=int, default=384)
    ap.add_argument("--anchor-envs", type=int, default=128)
    ap.add_argument("--num-slots", type=int, default=9)
    ap.add_argument("--exp-num-envs", type=int, default=2048)
    ap.add_argument("--exp-num-slots", type=int, default=8)
    ap.add_argument("--rollout-steps", type=int, default=32)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--max-pool-size", type=int, default=180)
    ap.add_argument("--eval-every-rounds", type=int, default=20)
    ap.add_argument("--eval-games", type=int, default=128)
    args = ap.parse_args()
    run_dir = Path(args.out_dir) / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(vars(args), indent=2))

    N, N_exp, G, G_exp, T = args.num_envs, args.exp_num_envs, args.num_slots, args.exp_num_slots, args.rollout_steps
    max_pool = args.max_pool_size
    assert G >= LIVE_SLOTS + 3 and max_pool + 16 <= ArchConfig().max_opponents # Critic IDs: pool, then anchor bots
    cfg = ArchConfig()
    total_grad_steps = args.total_rounds * MAIN_UPDATES * grad_steps(N, args.sp_envs, T, args.minibatch_size)
    tx_main = adamw(optax.cosine_decay_schedule(args.lr, total_grad_steps, alpha=args.lr_min_ratio))
    tx_exp, tx_c = adamw(args.exp_lr), adamw(args.critic_lr)
    kw = dict(rollout_steps=T, minibatch_size=args.minibatch_size, clip=CLIP, asym_res_prob=ASYM_RES_PROB)
    update_main, reset_main = make_update(cfg, tx_main, tx_c, N, G, args.sp_envs, args.anchor_envs, max_pool + 12, **kw)
    update_vs_mains, _ = make_update(cfg, tx_exp, tx_c, N_exp, 2, **kw)
    update_vs_pool, reset_vs_pool = make_update(cfg, tx_exp, tx_c, N_exp, G_exp, **kw)

    # The pool: seeds and injected exploiters (protected from eviction), then snapshots
    seeds = [load_checkpoint(p)[0] for p in args.init_ckpts]
    pool = jax.tree.map(lambda x: jnp.repeat(x[None], max_pool, axis=0), seeds[0])
    pool_meta = [] # Entry i: name, role, round added, classic (played from classic starts only), snap_id (order added)
    nash_w = np.zeros(max_pool) # Nash weights from the last evaluations
    next_snap_id = latest = 0
    def set_entry(i, actor, name, role, rnd=0, classic=False):
        nonlocal pool, next_snap_id, latest
        pool = jax.tree.map(lambda b, x: b.at[i].set(x), pool, actor)
        entry = {"slot": i, "snap_id": next_snap_id, "name": name, "role": role, "round": rnd, "classic": classic}
        pool_meta[i:i + 1] = [entry]
        next_snap_id, latest = next_snap_id + 1, i
    for i, actor in enumerate(seeds):
        set_entry(i, actor, f"seed_{i}", "seed")
    for i, path in enumerate(args.inject_exploiters):
        if len(pool_meta) < max_pool - 12:
            set_entry(len(pool_meta), load_checkpoint(path)[0], f"inj_rt_{i}", "exp_injected")
    for i, path in enumerate(args.inject_classic_exploiters):
        if len(pool_meta) < max_pool - 8:
            set_entry(len(pool_meta), load_checkpoint(path)[0], f"inj_rtc_{i}", "exp_classic_inj", classic=True)
    num_protected = len(pool_meta)

    # The shared critic starts as main_0's seed's; learners and pool entries start with the ID row of the critic's own learner
    critic = load_checkpoint(args.init_ckpts[0])[1]
    for i in [*range(1, 6), *range(ID_OFFSET, ID_OFFSET + len(pool_meta))]:
        critic = init_critic_id_row(critic, i, 0)
    opt_c = tx_c.init(critic)

    rng = jax.random.PRNGKey(args.seed)
    np_rng = np.random.default_rng(args.seed + 7)
    ck0, ck1, ck2 = args.init_ckpts[:3]
    learners = []
    for (name, self_id, ro, draw_reward, step_cost), ckpt in zip([
            ("main_0", 0, 0.57, 0.0, 0.0), ("main_1", 1, 0.66, -0.04, 3e-5), ("exp_persist", 2, 0.55, -0.2, 2e-4),
            ("exp_classic", 3, 0.0, -0.15, 1.5e-4), ("exp_reset", 4, 0.5, 0.0, 0.0), ("exp_league", 5, 0.5, -0.1, 1e-4)],
            [ck0, ck1, ck2, args.exp_classic_ckpt, ck1, ck2]):
        lrn = Learner(name, self_id, ro, draw_reward, step_cost, actor=load_checkpoint(ckpt)[0])
        lrn.opt_a = (tx_main if name.startswith("main") else tx_exp).init(lrn.actor)
        rng, k = jax.random.split(rng)
        lrn.states = jax.vmap(lambda k: reset_1v1(k, ro, ASYM_RES_PROB))(jax.random.split(k, N if name.startswith("main") else N_exp))
        learners.append(lrn)
    mains, (exp_persist, exp_classic, exp_reset, exp_league) = learners[:2], learners[2:]
    wdl = {l.name: np.zeros((3, max_pool)) for l in learners} # Each learner's decayed wins, draws and losses against each entry

    def opponents(live, pool_idx):
        """Slots of live learners, then of pool entries: their actors (stacked) and critic IDs."""
        actors = jax.tree.map(lambda p, *xs: jnp.concatenate([jnp.stack(xs), p[np.asarray(pool_idx, np.int32)]]), pool, *[l.actor for l in live])
        return actors, jnp.asarray([l.self_id for l in live] + [i + ID_OFFSET for i in pool_idx], jnp.int32)

    def main_opponents(m):
        return opponents([mains[1 - m.self_id], exp_persist, exp_classic, exp_reset], m.slot_idx[LIVE_SLOTS:])

    def main_env_ro(m):
        """Random-orbit probability of each of a main's envs: self-play, slots (classic-only pool entries 0), anchors."""
        slot_ro = [0.5, 0.5, 0.0, 0.5] + [0.0 if pool_meta[i]["classic"] else 0.45 if g < LIVE_SLOTS + 2 else 0.5
                                          for g, i in enumerate(m.slot_idx) if g >= LIVE_SLOTS]
        N_g = (N - args.sp_envs - args.anchor_envs) // G
        return jnp.asarray(np.concatenate([np.full(args.sp_envs, m.ro), np.repeat(slot_ro, N_g), np.full(args.anchor_envs, 0.5)]), jnp.float32)

    def pick(lrn, allowed, use_nash):
        idx = np.array(allowed)
        return int(idx[np_rng.choice(len(idx), p=pfsp_probs(*wdl[lrn.name][:, idx], nash_w[idx] if use_nash else None))])

    def add_snapshot(name, role, actor, parent_id, classic=False):
        """Adds a snapshot to the pool. Once it is full, the snapshot replaces the entry (at least 16 rounds old, and of
        little Nash weight) that the mains beat most, or else the oldest; slots playing that entry restart their games."""
        nonlocal critic, rng
        evicted = len(pool_meta) == max_pool
        if not evicted:
            i = len(pool_meta)
        else:
            w, d, l = wdl["main_0"] + wdl["main_1"]
            score = (w + 0.5 * d + 0.5) / (w + d + l + 1.0)
            candidates = [j for j in range(num_protected, max_pool) if rnd - pool_meta[j]["round"] >= 16 and nash_w[j] <= 0.015]
            i = max(candidates, key=lambda j: score[j]) if candidates else min(range(num_protected, max_pool), key=lambda j: pool_meta[j]["snap_id"])
        set_entry(i, actor, f"{name}_r{rnd:03d}", role, rnd, classic)
        critic = init_critic_id_row(critic, i + ID_OFFSET, parent_id)
        for l in learners:
            wdl[l.name][:, i] = 0.0
        nash_w[i] = 0.0
        if evicted:
            for m in mains:
                restart = (np.arange(G) >= LIVE_SLOTS) & (m.slot_idx == i)
                if restart.any():
                    rng, k = jax.random.split(rng)
                    m.states = reset_main(m.states, restart, k, main_env_ro(m))
            restart = (np.arange(G_exp) >= 2) & (exp_league.slot_idx == i)
            if restart.any():
                rng, k = jax.random.split(rng)
                exp_league.states = reset_vs_pool(exp_league.states, restart, k, jnp.full(N_exp, exp_league.ro))

    def reset_exploiter(e, to_seed):
        """Restarts an exploiter from a random seed or main, with that agent's critic ID row."""
        nonlocal critic
        if to_seed:
            i = int(np_rng.integers(0, len(seeds)))
            e.actor, source_id = seeds[i], i + ID_OFFSET
        else:
            m = mains[int(np_rng.integers(0, len(mains)))]
            e.actor, source_id = m.actor, m.self_id
        e.opt_a, e.rounds = tx_exp.init(e.actor), 0
        critic = init_critic_id_row(critic, e.self_id, source_id)
        wdl[e.name][:] = 0.0

    for m in mains:
        m.slot_idx = np.arange(G) % len(pool_meta)
        rng, k = jax.random.split(rng)
        m.states = reset_main(m.states, np.ones(G, bool), k, main_env_ro(m))
    exp_league.slot_idx = np.arange(G_exp) % len(pool_meta)

    def train_vs_mains(e):
        """EXP_UPDATES updates of an exploiter against the mains (one slot each); returns its score."""
        nonlocal critic, opt_c, rng
        actors, ids = opponents(mains, [])
        total = np.zeros(3)
        for _ in range(EXP_UPDATES):
            rng, k = jax.random.split(rng)
            e.actor, critic, e.opt_a, opt_c, e.states, met = update_vs_mains(
                e.actor, critic, e.opt_a, opt_c, actors, ids, jnp.full(N_exp, e.ro), e.states, k,
                args.exp_ent_coef, e.draw_reward, e.step_cost, e.self_id)
            total += np.asarray(met["slot_wdl"]).sum(1)
        e.rounds += 1
        return (total[0] + 0.5 * total[1]) / max(total.sum(), 1.0)

    t0, env_steps, exp_reset_count = time.time(), 0, 0
    for rnd in range(1, args.total_rounds + 1):
        frac = (rnd - 1) / max(args.total_rounds - 1, 1)
        ent_coef = args.ent_coef[0] * (1 - frac) + args.ent_coef[1] * frac
        all_idx = list(range(len(pool_meta)))
        exp_idx = [i for i, e in enumerate(pool_meta) if e["role"].startswith("exp_")]
        for l in learners:
            wdl[l.name] *= 0.95
        rec = {"round": rnd}

        # 1. Mains
        gap = max(SWITCH_EVERY // (G - LIVE_SLOTS), 1)
        for m in mains:
            actors, ids = main_opponents(m)
            env_ro = main_env_ro(m)
            stats = []
            for u in range((rnd - 1) * MAIN_UPDATES, rnd * MAIN_UPDATES):
                switch = np.zeros(G, bool)
                for g in range(LIVE_SLOTS, G): # Slots change opponent in turn; the last always plays the newest snapshot
                    if u > 0 and len(pool_meta) > 1 and u % SWITCH_EVERY == (g - LIVE_SLOTS) * gap % SWITCH_EVERY:
                        if g < LIVE_SLOTS + 2 and exp_idx:
                            new = pick(m, exp_idx, use_nash=False)
                        else:
                            new = latest if g == G - 1 else pick(m, all_idx, use_nash=True)
                        switch[g] = new != m.slot_idx[g]
                        m.slot_idx[g] = new
                if switch.any():
                    (actors, ids), env_ro = main_opponents(m), main_env_ro(m)
                    rng, k = jax.random.split(rng)
                    m.states = reset_main(m.states, switch, k, env_ro)
                rng, k = jax.random.split(rng)
                m.actor, critic, m.opt_a, opt_c, m.states, met = update_main(
                    m.actor, critic, m.opt_a, opt_c, actors, ids, env_ro, m.states, k, ent_coef, m.draw_reward, m.step_cost, m.self_id)
                slot_wdl = np.asarray(met["slot_wdl"])
                for g in range(LIVE_SLOTS, G):
                    wdl[m.name][:, m.slot_idx[g]] += slot_wdl[:, g]
                stats.append([float(met[k]) for k in ["entropy", "explained_var", "approx_kl"]])
            rec.update({f"{m.name}_{k}": round(v, 4) for k, v in zip(["entropy", "ev", "kl"], np.mean(stats, axis=0))})
            env_steps += MAIN_UPDATES * N * T

        # 2. Exploiters of the mains
        scores = {e.name: train_vs_mains(e) for e in [exp_persist, exp_classic, exp_reset]}

        # 3. League exploiter
        gap = max(SWITCH_EVERY // (G_exp - 2), 1)
        (actors, ids), total = opponents(mains, exp_league.slot_idx[2:]), np.zeros(3)
        env_ro = jnp.full(N_exp, exp_league.ro)
        for u in range((rnd - 1) * EXP_UPDATES, rnd * EXP_UPDATES):
            switch = np.zeros(G_exp, bool)
            for g in range(2, G_exp):
                if u > 0 and len(pool_meta) > 1 and u % SWITCH_EVERY == (g - 2) * gap % SWITCH_EVERY:
                    new = pick(exp_league, all_idx, use_nash=False)
                    switch[g] = new != exp_league.slot_idx[g]
                    exp_league.slot_idx[g] = new
            if switch.any():
                rng, k = jax.random.split(rng)
                exp_league.states = reset_vs_pool(exp_league.states, switch, k, env_ro)
                actors, ids = opponents(mains, exp_league.slot_idx[2:])
            rng, k = jax.random.split(rng)
            exp_league.actor, critic, exp_league.opt_a, opt_c, exp_league.states, met = update_vs_pool(
                exp_league.actor, critic, exp_league.opt_a, opt_c, actors, ids, env_ro, exp_league.states, k,
                args.exp_ent_coef, exp_league.draw_reward, exp_league.step_cost, exp_league.self_id)
            slot_wdl = np.asarray(met["slot_wdl"])
            for g in range(2, G_exp):
                wdl[exp_league.name][:, exp_league.slot_idx[g]] += slot_wdl[:, g]
            total += slot_wdl.sum(1)
        exp_league.rounds += 1
        scores["exp_league"] = (total[0] + 0.5 * total[1]) / max(total.sum(), 1.0)
        env_steps += 4 * EXP_UPDATES * N_exp * T
        rec.update({f"{k}_score": round(v, 4) for k, v in scores.items()})

        # 4. Snapshots, and resets of the exploiters
        if rnd % 4 == 0:
            add_snapshot("main0", "main", mains[0].actor, 0)
            add_snapshot("main1", "main", mains[1].actor, 1)
        if rnd % 8 == 0:
            add_snapshot("expp", "exp_persist", exp_persist.actor, 2)
        if (scores["exp_classic"] >= 0.545 and exp_classic.rounds >= 4) or exp_classic.rounds >= EXP_MAX_ROUNDS:
            add_snapshot("expc", "exp_classic", exp_classic.actor, 3, classic=True)
            reset_exploiter(exp_classic, to_seed=False)
        if (scores["exp_reset"] >= EXP_WIN_THRESH and exp_reset.rounds >= 4) or exp_reset.rounds >= EXP_MAX_ROUNDS:
            add_snapshot("expr", "exp_reset", exp_reset.actor, 4)
            exp_reset_count += 1
            reset_exploiter(exp_reset, to_seed=exp_reset_count % 3 == 0)
        if (scores["exp_league"] >= EXP_WIN_THRESH + 0.05 and exp_league.rounds >= 4) or exp_league.rounds >= EXP_MAX_ROUNDS + 4:
            add_snapshot("expl", "exp_league", exp_league.actor, 5)
            reset_exploiter(exp_league, to_seed=True)

        # 5. Evaluation: round robin of the learners and 20 pool entries (by Nash weight, newest exploiters, newest)
        if rnd % args.eval_every_rounds == 0 or rnd == args.total_rounds:
            chosen = []
            def choose(entries, k):
                for e in entries:
                    if len(chosen) >= 20 or k == 0:
                        break
                    if e["slot"] not in chosen:
                        chosen.append(e["slot"])
                        k -= 1
            newest = sorted(pool_meta, key=lambda e: e["snap_id"], reverse=True)
            choose(sorted(pool_meta, key=lambda e: nash_w[e["slot"]], reverse=True), 8)
            choose([e for e in newest if e["role"].startswith("exp_")], 6)
            choose(newest, 20)
            agents = [mains[0], mains[1], exp_persist, exp_classic]
            r = rate([l.actor for l in agents] + [jax.tree.map(lambda p: p[i], pool) for i in chosen], args.eval_games, (rnd * 37, rnd * 53))
            nash_w *= 0.75
            nash_w[chosen] = r["nash"][len(agents):]
            for i, l in enumerate(agents):
                rec.update({f"{l.name}_elo": round(float(r["elo"][i]), 1), f"{l.name}_worst": round(float(r["worst"][i]), 3)})
                save_checkpoint(run_dir / f"{['main0', 'main1', 'expp', 'expc'][i]}_r{rnd:03d}.pkl", l.actor, critic,
                                {"round": rnd, "agent": l.name, "elo": float(r["elo"][i]), "worst": float(r["worst"][i])})

        rec.update({"env_steps": env_steps, "minutes": round((time.time() - t0) / 60, 1), "pool": len(pool_meta)})
        print(json.dumps(rec), flush=True)
        with (run_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
