"""
Exact JAX port of rllib_sw's AttentionEncoder + DeterministicTorchModule (inference-exact).
Loads /content/rllib_sw/checkpoints_release/{1110,1111,pfsp}/module_state.pkl directly!
"""
import math
import pickle
from typing import Any, Dict, Tuple
import jax
import jax.numpy as jnp
import numpy as np

from env.spacewar_jax import EnvObs

ACTION_NVEC = (2, 3, 2, 2)


def load_release_actor_params(ckpt_dir: str) -> Dict[str, Any]:
    """Load exact float32 weights from an rllib_sw module_state.pkl into a JAX pytree."""
    with open(f"{ckpt_dir}/module_state.pkl", "rb") as f:
        sd = pickle.load(f)

    def arr(k):
        return jnp.asarray(np.asarray(sd[k], dtype=np.float32))

    # Extract actor encoder, obs_norm, and pi head weights
    params = {
        "obs_norm": {
            k: {
                "mean": arr(f"encoder.actor_encoder.obs_norm.{k}_mean"),
                "var": arr(f"encoder.actor_encoder.obs_norm.{k}_var"),
            }
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        },
        "embs": {
            k: {
                "w": arr(f"encoder.actor_encoder.embs.{k}.weight"),
                "b": arr(f"encoder.actor_encoder.embs.{k}.bias"),
            }
            for k in ("self", "opponent", "missiles_friendly", "missiles_hostile")
        },
        "mha": {
            "in_proj_w": arr("encoder.actor_encoder.mha.0.mha.in_proj_weight"),
            "in_proj_b": arr("encoder.actor_encoder.mha.0.mha.in_proj_bias"),
            "out_proj_w": arr("encoder.actor_encoder.mha.0.mha.out_proj.weight"),
            "out_proj_b": arr("encoder.actor_encoder.mha.0.mha.out_proj.bias"),
            "norm_attn_w": arr("encoder.actor_encoder.mha.0.norm_attn.weight"),
            "norm_attn_b": arr("encoder.actor_encoder.mha.0.norm_attn.bias"),
            "norm_ff_w": arr("encoder.actor_encoder.mha.0.norm_ff.weight"),
            "norm_ff_b": arr("encoder.actor_encoder.mha.0.norm_ff.bias"),
            "l1_w": arr("encoder.actor_encoder.mha.0.l1.weight"),
            "l1_b": arr("encoder.actor_encoder.mha.0.l1.bias"),
            "l2_w": arr("encoder.actor_encoder.mha.0.l2.weight"),
            "l2_b": arr("encoder.actor_encoder.mha.0.l2.bias"),
        },
        "pi": {
            "w0": arr("pi.net.mlp.0.weight"),
            "b0": arr("pi.net.mlp.0.bias"),
            "ln1_w": arr("pi.net.mlp.1.weight"),
            "ln1_b": arr("pi.net.mlp.1.bias"),
            "w3": arr("pi.net.mlp.3.weight"),
            "b3": arr("pi.net.mlp.3.bias"),
            "ln4_w": arr("pi.net.mlp.4.weight"),
            "ln4_b": arr("pi.net.mlp.4.bias"),
            "w6": arr("pi.net.mlp.6.weight"),
            "b6": arr("pi.net.mlp.6.bias"),
        },
    }
    return params


def _layernorm(x: jnp.ndarray, w: jnp.ndarray, b: jnp.ndarray, eps: float = 1e-5) -> jnp.ndarray:
    mean = jnp.mean(x, axis=-1, keepdims=True)
    var = jnp.mean((x - mean) ** 2, axis=-1, keepdims=True)
    return (x - mean) / jnp.sqrt(var + eps) * w + b


def _obs_norm(v: jnp.ndarray, mean: jnp.ndarray, var: jnp.ndarray, clip: float = 10.0, eps: float = 1e-8):
    return jnp.clip((v - mean) / jnp.sqrt(var + eps), -clip, clip)


def _mm(a: jnp.ndarray, b: jnp.ndarray) -> jnp.ndarray:
    return jnp.matmul(a, b, precision=jax.lax.Precision.HIGHEST)


def original_actor_logits(params: Dict[str, Any], obs: EnvObs) -> jnp.ndarray:
    """
    Exact inference forward pass of DeterministicTorchModule (AttentionEncoder + pi MLP head).
    Uses explicit Precision.HIGHEST so evaluation of FP32 release checkpoints is exact even when
    training runs with fast TPU BF16 matmul precision.
    obs: batched EnvObs with leading batch dim B (or unbatched).
    Returns logits of shape (..., 9) corresponding to MultiDiscrete([2, 3, 2, 2]).
    """
    unbatched = obs.self_obs.ndim == 1
    if unbatched:
        obs = jax.tree.map(lambda x: x[None, ...], obs)

    B = obs.self_obs.shape[0]
    on = params["obs_norm"]
    embs = params["embs"]

    # Normalize & embed each entity type
    s_norm = _obs_norm(obs.self_obs[:, None, :], on["self"]["mean"], on["self"]["var"])
    o_norm = _obs_norm(obs.opp_obs[:, None, :], on["opponent"]["mean"], on["opponent"]["var"])
    mf_norm = _obs_norm(obs.mf_obs, on["missiles_friendly"]["mean"], on["missiles_friendly"]["var"])
    mh_norm = _obs_norm(obs.mh_obs, on["missiles_hostile"]["mean"], on["missiles_hostile"]["var"])

    e_s = _mm(s_norm, embs["self"]["w"].T) + embs["self"]["b"]
    e_o = _mm(o_norm, embs["opponent"]["w"].T) + embs["opponent"]["b"]
    e_mf = _mm(mf_norm, embs["missiles_friendly"]["w"].T) + embs["missiles_friendly"]["b"]
    e_mh = _mm(mh_norm, embs["missiles_hostile"]["w"].T) + embs["missiles_hostile"]["b"]

    x = jnp.concatenate([e_s, e_o, e_mf, e_mh], axis=1)  # (B, L, D)
    mask = jnp.concatenate([
        jnp.ones((B, 1), dtype=jnp.float32),
        jnp.ones((B, 1), dtype=jnp.float32),
        obs.mf_mask,
        obs.mh_mask,
    ], axis=1)  # (B, L)

    # SimpleTransformerLayer (exact PyTorch match, 4 heads, GELU exact, Post-LN)
    m = params["mha"]
    L, D = x.shape[1], x.shape[2]
    H = 4
    hd = D // H

    qkv = _mm(x, m["in_proj_w"].T) + m["in_proj_b"]  # (B, L, 3*D)
    qkv = qkv.reshape(B, L, 3, H, hd).transpose(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]  # (B, H, L, hd)

    scores = jnp.sum(q[:, :, :, None, :] * k[:, :, None, :, :], axis=-1) / math.sqrt(hd)
    pad_mask = (mask < 0.5)[:, None, None, :]  # True where padded
    scores = jnp.where(pad_mask, -1e30, scores)
    attn = jax.nn.softmax(scores, axis=-1)
    out = jnp.sum(attn[:, :, :, :, None] * v[:, :, None, :, :], axis=3).transpose(0, 2, 1, 3).reshape(B, L, D)
    out = _mm(out, m["out_proj_w"].T) + m["out_proj_b"]
    x = _layernorm(out + x, m["norm_attn_w"], m["norm_attn_b"])

    # PyTorch F.gelu uses exact erf GELU (approximate=False)
    x_ff = jax.nn.gelu(_mm(x, m["l1_w"].T) + m["l1_b"], approximate=False)
    x_ff = _mm(x_ff, m["l2_w"].T) + m["l2_b"]
    x = _layernorm(x_ff + x, m["norm_ff_w"], m["norm_ff_b"])

    # Masked mean pool
    m3 = mask[:, :, None]
    x_masked = x * m3
    pooled = jnp.sum(x_masked, axis=1) / jnp.maximum(jnp.sum(m3, axis=1), 1.0)

    # Pi MLP head: Linear -> LayerNorm -> LeakyReLU(0.01) -> Linear -> LayerNorm -> LeakyReLU(0.01) -> Linear
    p = params["pi"]
    h = _mm(pooled, p["w0"].T) + p["b0"]
    h = _layernorm(h, p["ln1_w"], p["ln1_b"])
    h = jax.nn.leaky_relu(h, negative_slope=0.01)
    h = _mm(h, p["w3"].T) + p["b3"]
    h = _layernorm(h, p["ln4_w"], p["ln4_b"])
    h = jax.nn.leaky_relu(h, negative_slope=0.01)
    logits = _mm(h, p["w6"].T) + p["b6"]

    return logits[0] if unbatched else logits


def sample_multidiscrete(logits: jnp.ndarray, rng: jnp.ndarray, greedy: bool = False) -> jnp.ndarray:
    """Sample from MultiDiscrete([2, 3, 2, 2]) logits of shape (..., 9)."""
    k0, k1, k2, k3 = jax.random.split(rng, 4)
    l0 = logits[..., 0:2]
    l1 = logits[..., 2:5]
    l2 = logits[..., 5:7]
    l3 = logits[..., 7:9]
    if greedy:
        a0 = jnp.argmax(l0, axis=-1)
        a1 = jnp.argmax(l1, axis=-1)
        a2 = jnp.argmax(l2, axis=-1)
        a3 = jnp.argmax(l3, axis=-1)
    else:
        a0 = jax.random.categorical(k0, l0, axis=-1)
        a1 = jax.random.categorical(k1, l1, axis=-1)
        a2 = jax.random.categorical(k2, l2, axis=-1)
        a3 = jax.random.categorical(k3, l3, axis=-1)
    return jnp.stack([a0, a1, a2, a3], axis=-1).astype(jnp.int32)
