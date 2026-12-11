"""
PPO for every learner in the campaign (train_ppo.py, train_league.py, redteam.py).

A learner plays num_envs games at once, laid out as [self-play | num_slots opponent slots | anchors]:
  - in self-play envs, it controls both ships (two learner rows per env);
  - each opponent slot is one frozen actor (a snapshot or another learner) playing (num_envs - sp - anchors) / num_slots envs;
  - anchor envs play the scripted bots (sniper, rusher, dodger in turn), as do the slot envs during Phase 1's curriculum.
In slot and anchor envs, the learner is player 0 in the first half of each group of envs and player 1 in the second.

With the league's simplex4 critic, advantages come from TD(lambda) targets on the outcome simplex, weighted by the
learner's draw reward and step cost; with the red team's scalar critic, from GAE on rewards shaped by them.
"""
import os
import pickle
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax

from environments.SpaceWar_constants import DEFAULT_MAX_TIME
from jax_harness.env import auto_reset_step_1v1, get_both_obs, reset_1v1, scripted_bot_actions
from jax_harness.model import (
    SpaceWarActor,
    SpaceWarCritic,
    action_logp_and_entropy,
    extract_obs_features,
    sample_action_and_logp,
    simplex4_cross_entropy_loss,
    simplex4_reward_weights,
    simplex4_td_lambda,
)


PPO_EPOCHS = 2


def grad_steps(num_envs, sp_envs=0, rollout_steps=32, minibatch_size=2048):
    """Gradient steps per update: an epoch over the samples of every learner row (one per env, two in self-play)."""
    return PPO_EPOCHS * rollout_steps * (num_envs + sp_envs) // minibatch_size


def adamw(lr, grad_clip=0.5, weight_decay=1e-4):
    return optax.chain(optax.clip_by_global_norm(grad_clip), optax.adamw(lr, eps=1e-5, weight_decay=weight_decay))


def save_checkpoint(path, actor_params, critic_params, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.tmp", "wb") as f:
        pickle.dump({"actor_params": jax.device_get(actor_params), "critic_params": jax.device_get(critic_params), "meta": meta}, f)
    os.replace(f"{path}.tmp", path)


def load_checkpoint(path):
    with open(path, "rb") as f:
        ck = pickle.load(f)
    return jax.tree.map(jnp.asarray, ck["actor_params"]), jax.tree.map(jnp.asarray, ck["critic_params"]), ck["meta"]


def pfsp_probs(w, d, l, nash=None):
    """Probabilities of picking each opponent, from the learner's (decayed) wins, draws and losses against it:
    mostly opponents that beat the learner, some evenly matched, some uniform, and some by Nash weight if given."""
    total = w + d + l + 2.0
    score = (w + 0.5 * d + 1.0) / total
    hard = ((l + 1.0) / total) ** 2 + 0.02
    hard /= hard.sum()
    even = score * (1.0 - score) + 0.02
    even /= even.sum()
    if nash is not None and nash.sum() > 0.01:
        p = 0.45 * hard + 0.25 * (nash / nash.sum()) + 0.15 * even + 0.15 / len(w)
    else:
        p = 0.60 * hard + 0.20 * even + 0.20 / len(w)
    return p / p.sum()


def make_update(cfg, tx_a, tx_c, num_envs, num_slots, sp_envs=0, anchor_envs=0, anchor_id=0, rollout_steps=32,
                minibatch_size=2048, gamma=0.998, gae_lambda=0.8, clip=0.2, asym_res_prob=0.0):
    """Returns jitted `update` (a rollout of rollout_steps, then PPO) and `reset_slots` (fresh games in some slots)."""
    actor, critic = SpaceWarActor(cfg), SpaceWarCritic(cfg)
    N, N_sp, N_anc, G, T = num_envs, sp_envs, anchor_envs, num_slots, rollout_steps
    N_g = (N - N_sp - N_anc) // G
    assert N_g * G == N - N_sp - N_anc
    # Learner rows: the env each plays in, and the side it plays
    env = np.concatenate([np.arange(N_sp), np.arange(N)])
    side = np.concatenate([np.zeros(N_sp), np.ones(N_sp), np.tile(np.arange(N_g) >= N_g // 2, G), np.arange(N_anc) >= N_anc // 2]).astype(np.int32)
    L = len(env)
    slot_rows = slice(2 * N_sp, 2 * N_sp + G * N_g)
    bot_kind = np.concatenate([np.arange(G * N_g), np.arange(N_anc)]) % 3 # Bots for slot envs (curriculum), then anchors
    anchor_ids = jnp.asarray(anchor_id + bot_kind[G * N_g:], jnp.int32)
    num_mbs = T * L // minibatch_size
    assert num_mbs * minibatch_size == T * L

    def observe(states):
        obs = jax.tree.map(lambda a, b: jnp.stack([a, b]), *jax.vmap(get_both_obs)(states))
        own = jax.tree.map(lambda x: x[side, env], obs)
        other = jax.tree.map(lambda x: x[1 - side, env], obs) # The opponent's view of each learner row's game
        return own, other, (states.time.astype(jnp.float32) / float(DEFAULT_MAX_TIME))[env]

    def critic_out(cp, own, other, tf, opp_id, self_id, logits=False):
        self_ids = jnp.full(tf.shape, self_id, jnp.int32)
        return critic.apply(cp, own, other, time_frac=tf, self_id=self_ids, opp_id=opp_id, return_logits=logits)

    @jax.jit
    def reset_slots(states, slot_mask, key, env_ro):
        fresh = jax.vmap(lambda k, ro: reset_1v1(k, ro, asym_res_prob))(jax.random.split(key, N), env_ro)
        env_mask = jnp.concatenate([jnp.zeros(N_sp, bool), jnp.repeat(slot_mask, N_g), jnp.zeros(N_anc, bool)])
        return jax.tree.map(lambda a, b: jnp.where(env_mask.reshape((N,) + (1,) * (a.ndim - 1)), a, b), fresh, states)

    @jax.jit
    def update(ap, cp, oa, oc, slot_params, slot_ids, env_ro, states, key, ent_coef, draw_reward, step_cost, self_id,
               use_bots=False, train_actor=True):
        """slot_params: the slots' actors, stacked; slot_ids: their critic IDs; env_ro: each env's random-orbit
        probability; use_bots: bots replace the slot actors; train_actor: False to train only the critic."""
        opp_id = jnp.concatenate([jnp.full(2 * N_sp, self_id, jnp.int32), jnp.repeat(slot_ids, N_g), anchor_ids])

        def step(carry, _):
            states, key = carry
            k_a, k_o, k_s, key = jax.random.split(key, 4)
            own, other, tf = observe(states)
            own_in, other_in = extract_obs_features(own), extract_obs_features(other)
            a, a_idx, logp = sample_action_and_logp(actor.apply(ap, own_in), k_a)
            slot_in = jax.tree.map(lambda x: x[slot_rows].reshape((G, N_g) + x.shape[1:]), other_in)
            a_slots = jax.vmap(lambda p, o, k: sample_action_and_logp(actor.apply(p, o), k)[0])(
                slot_params, slot_in, jax.random.split(k_o, G)).reshape(G * N_g, 4)
            a_bots = scripted_bot_actions(jax.tree.map(lambda x: x[2 * N_sp:], other), bot_kind)
            a_opp = jnp.concatenate([jnp.where(use_bots, a_bots[:G * N_g], a_slots), a_bots[G * N_g:]])
            actions = jnp.zeros((2, N, 4), jnp.int32).at[side, env].set(a).at[1 - side[2 * N_sp:], env[2 * N_sp:]].set(a_opp)
            states, rewards, terminated, truncated = jax.vmap(lambda s, a, k, ro: auto_reset_step_1v1(s, a, k, ro, asym_res_prob))(
                states, actions.transpose(1, 0, 2), jax.random.split(k_s, N), env_ro)
            done = (terminated | truncated).astype(jnp.float32)
            r, d = rewards[env, side], done[env]
            # Results against each slot, and self-play draws
            slot_r, slot_done = r[slot_rows].reshape(G, N_g), d[slot_rows].reshape(G, N_g) > 0.5
            wdl = jnp.stack([jnp.sum(slot_done & (slot_r > 0.5), 1), jnp.sum(slot_done & (jnp.abs(slot_r) <= 0.5), 1), jnp.sum(slot_done & (slot_r < -0.5), 1)])
            sp_done = done[:N_sp] > 0.5
            sp_games = jnp.stack([jnp.sum(sp_done & (jnp.abs(rewards[:N_sp, 0]) <= 0.5)), jnp.sum(sp_done)])
            return (states, key), (own_in, other_in, tf, a_idx, logp, r, d, wdl, sp_games)

        k_r, k_p = jax.random.split(key)
        (states, _), (own_b, other_b, tf_b, a_b, logp_b, r_b, d_b, wdl, sp_games) = jax.lax.scan(step, (states, k_r), None, length=T)

        # Values for the rollout (in minibatches) and the state after it
        flat = lambda x: x.reshape((T * L,) + x.shape[2:])
        batch = jax.tree.map(flat, (own_b, other_b, tf_b, jnp.broadcast_to(opp_id, (T, L))))
        values = jax.lax.map(lambda mb: critic_out(cp, *mb, self_id), jax.tree.map(lambda x: x.reshape((num_mbs, minibatch_size) + x.shape[1:]), batch))
        values = values.reshape((T, L) + values.shape[2:])
        last_own, last_other, last_tf = observe(states)
        last_values = critic_out(cp, extract_obs_features(last_own), extract_obs_features(last_other), last_tf, opp_id, self_id)
        if cfg.critic_head == "simplex4":
            targets = simplex4_td_lambda(r_b, d_b, values, last_values, gamma, gae_lambda)
            w = simplex4_reward_weights(draw_reward, step_cost, gamma)
            v, ret = jnp.einsum("tbk,k->tb", values, w), jnp.einsum("tbk,k->tb", targets, w)
            adv = ret - v
        else:
            rew = r_b - step_cost + jnp.where((d_b > 0.5) & (jnp.abs(r_b) < 0.5), draw_reward, 0.0)
            def gae(carry, inp):
                adv, next_v = carry
                r, v, d = inp
                adv = (r + gamma * next_v * (1.0 - d) - v) + gamma * gae_lambda * (1.0 - d) * adv
                return (adv, v), adv
            _, adv = jax.lax.scan(gae, (jnp.zeros_like(last_values), last_values), (rew, values, d_b), reverse=True)
            v = values
            targets = ret = adv + v
        adv = (adv - jnp.mean(adv)) / (jnp.std(adv) + 1e-8)
        batch = (*batch, flat(a_b), flat(logp_b), flat(adv), flat(targets))

        def minibatch(carry, mb):
            ap, cp, oa, oc = carry
            own, other, tf, opp_id, a_idx, logp_old, adv, target = mb
            def actor_loss(p):
                logp, ent = action_logp_and_entropy(actor.apply(p, own), a_idx)
                ratio = jnp.exp(logp - logp_old)
                pg = jnp.mean(jnp.maximum(-adv * ratio, -adv * jnp.clip(ratio, 1.0 - clip, 1.0 + clip)))
                return pg - ent_coef * jnp.mean(ent), (pg, jnp.mean(ent), jnp.mean((ratio - 1.0) - (logp - logp_old)))
            def critic_loss(p):
                out = critic_out(p, own, other, tf, opp_id, self_id, logits=True)
                if cfg.critic_head == "simplex4":
                    return simplex4_cross_entropy_loss(out, target)
                return 0.5 * jnp.mean((out - target) ** 2)
            (_, (pg, ent, kl)), g_a = jax.value_and_grad(actor_loss, has_aux=True)(ap)
            vf, g_c = jax.value_and_grad(critic_loss)(cp)
            def actor_step(_):
                u_a, oa_ = tx_a.update(g_a, oa, ap)
                return optax.apply_updates(ap, u_a), oa_
            ap, oa = jax.lax.cond(train_actor, actor_step, lambda _: (ap, oa), None)
            u_c, oc = tx_c.update(g_c, oc, cp)
            return (ap, optax.apply_updates(cp, u_c), oa, oc), (pg, vf, ent, kl)

        def epoch(carry, key):
            perm = jax.random.permutation(key, T * L)
            carry, stats = jax.lax.scan(minibatch, carry, jax.tree.map(lambda x: x[perm].reshape((num_mbs, minibatch_size) + x.shape[1:]), batch))
            return carry, jax.tree.map(jnp.mean, stats)

        (ap, cp, oa, oc), stats = jax.lax.scan(epoch, (ap, cp, oa, oc), jax.random.split(k_p, PPO_EPOCHS))
        pg, vf, ent, kl = [jnp.mean(x) for x in stats]
        metrics = {"pg_loss": pg, "vf_loss": vf, "entropy": ent, "approx_kl": kl,
                   "explained_var": 1.0 - jnp.var(ret - v) / jnp.maximum(jnp.var(ret), 1e-8),
                   "slot_wdl": jnp.sum(wdl, 0), "sp_draws": jnp.sum(sp_games, 0)}
        return ap, cp, oa, oc, states, metrics

    return update, reset_slots
