"""
Round robins between actors, entirely in JAX, and the ratings computed from them: Bradley-Terry Elo, each agent's worst
score against any opponent, and the Nash mixture of the payoff matrix. Rates checkpoints when run as a script:

  python -m jax_harness.evaluate --out ratings.json A.pkl B.pkl C.pkl
"""
import argparse
import json
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from jax_harness.env import get_both_obs, reset_1v1, step_1v1
from jax_harness.model import ArchConfig, SpaceWarActor, sample_action_and_logp
from jax_harness.ppo import load_checkpoint

MAX_STEPS = 825 # More than DEFAULT_MAX_TIME / SPEED, so every game ends
_actor = SpaceWarActor(ArchConfig())
_compiled = {}


def _play(half):
    """Jitted, for a batch of directed pairs: `half` games of actor p0 (player 0) against actor p1; W/D/L for p0."""
    if half not in _compiled:
        def play(p0, p1, key, random_orbit_prob):
            k_reset, key = jax.random.split(key)
            states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob))(jax.random.split(k_reset, half))
            def step(carry, _):
                states, active, result, key = carry
                k0, k1, k_s, key = jax.random.split(key, 4)
                obs0, obs1 = jax.vmap(get_both_obs)(states)
                a0 = sample_action_and_logp(_actor.apply(p0, obs0), k0)[0]
                a1 = sample_action_and_logp(_actor.apply(p1, obs1), k1)[0]
                states, rewards, terminated, truncated = jax.vmap(step_1v1)(states, jnp.stack([a0, a1], 1), jax.random.split(k_s, half))
                done = terminated | truncated
                return (states, active & ~done, jnp.where(active & done, rewards[:, 0], result), key), None
            (_, _, result, _), _ = jax.lax.scan(step, (states, jnp.ones(half, bool), jnp.zeros(half), key), None, length=MAX_STEPS)
            return jnp.stack([jnp.sum(result > 0.5), jnp.sum(jnp.abs(result) <= 0.5), jnp.sum(result < -0.5)])
        _compiled[half] = jax.jit(jax.vmap(play, in_axes=(0, 0, 0, None)))
    return _compiled[half]


def round_robin(actors, n_games, random_orbit_prob, seed):
    """Every pair of actors plays n_games, half with each as player 0. Returns points scored (wins + draws / 2): [i, j] by i against j."""
    pairs = [(i, j) for i in range(len(actors)) for j in range(i + 1, len(actors))]
    directed = pairs + [(j, i) for i, j in pairs]
    keys = jax.random.split(jax.random.PRNGKey(seed), len(directed))
    half = n_games // 2
    chunk = max(1, min(24, 6144 // half, len(directed))) # Pairs per call
    wdl = []
    for start in range(0, len(directed), chunk):
        idx = list(range(start, min(start + chunk, len(directed))))
        n = len(idx)
        idx += [idx[-1]] * (chunk - n) # Pad to the compiled batch size
        stack = lambda side: jax.tree.map(lambda *xs: jnp.stack(xs), *[actors[directed[k][side]] for k in idx])
        wdl.append(np.asarray(_play(half)(stack(0), stack(1), keys[np.array(idx)], random_orbit_prob))[:n])
    scores = np.zeros((len(actors), len(actors)))
    for (i, j), (w, d, l) in zip(directed, np.concatenate(wdl)):
        scores[i, j] += w + 0.5 * d
        scores[j, i] += l + 0.5 * d
    return scores


def bradley_terry(scores, iters=2000, tol=1e-10):
    """Bradley-Terry strengths (geometric mean 1) from a matrix of points scored, with a prior of a quarter point each way."""
    n = len(scores)
    w = scores + 0.25 * (1.0 - np.eye(n))
    s = np.ones(n)
    for _ in range(iters):
        prev = s.copy()
        for i in range(n): # Zermelo's iteration, one strength at a time
            j = np.arange(n) != i
            s[i] = w[i, j].sum() / (1e-12 + np.sum((w[i, j] + w[j, i]) / (s[i] + s[j])))
        s /= np.exp(np.mean(np.log(np.maximum(s, 1e-12))))
        if np.abs(s - prev).sum() < tol:
            break
    return s


def nash(payoff, iters=5000, lr=0.05):
    """Approximate Nash mixture of a symmetric zero-sum game: the average strategy of multiplicative weights in self-play."""
    p = np.ones(len(payoff)) / len(payoff)
    total = np.zeros_like(p)
    for _ in range(iters):
        p = p * np.exp(lr * (payoff @ p))
        p /= p.sum()
        total += p
    return total / iters


def rate(actors, n_games, seeds):
    """Round robins from classic (seeds[0]) and random-orbit (seeds[1]) starts. Returns, per actor: Elo in each mode
    and their mean ('elo'), worst score against any opponent in either mode, and Nash weight averaged over the modes."""
    out = {"worst": np.ones(len(actors)), "nash": np.zeros(len(actors))}
    off_diagonal = ~np.eye(len(actors), dtype=bool)
    for mode, ro, seed in [("classic", 0.0, seeds[0]), ("random", 1.0, seeds[1])]:
        scores = round_robin(actors, n_games, ro, seed)
        out[f"{mode}_elo"] = 1200.0 + 400.0 * np.log10(np.maximum(bradley_terry(scores), 1e-6))
        out["worst"] = np.minimum(out["worst"], np.where(off_diagonal, scores / n_games, 1.0).min(axis=1))
        out["nash"] += 0.5 * nash(np.where(off_diagonal, (2.0 * scores - n_games) / n_games, 0.0))
    out["elo"] = 0.5 * (out["classic_elo"] + out["random_elo"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpts", nargs="+")
    ap.add_argument("--out", required=True, help="JSON file for the ratings")
    ap.add_argument("--games", type=int, default=512, help="Per pair and mode")
    ap.add_argument("--seeds", type=int, nargs=2, default=[7201, 7202], help="Of the classic and random-orbit round robins")
    args = ap.parse_args()
    r = rate([load_checkpoint(p)[0] for p in args.ckpts], args.games, args.seeds)
    rows = [{"ckpt": p, **{k: float(v[i]) for k, v in r.items()}} for i, p in enumerate(args.ckpts)]
    Path(args.out).write_text(json.dumps(rows, indent=2))
    for row in sorted(rows, key=lambda row: row["elo"], reverse=True):
        print(f"{row['ckpt']}: Elo {row['elo']:.1f} (classic {row['classic_elo']:.1f}, random {row['random_elo']:.1f}), "
              f"worst {row['worst']:.3f}", flush=True)


if __name__ == "__main__":
    main()
