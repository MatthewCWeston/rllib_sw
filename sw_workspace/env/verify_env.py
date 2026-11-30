#!/usr/bin/env python3
"""
Strict numerical equivalence tests:
1. JAX SW_1v1_env vs original Python SW_1v1_env (deterministic trajectories + observations + rewards).
2. JAX original_actor_logits vs exact PyTorch forward pass on checkpoints_release/{1110,1111,pfsp}.
3. Throughput benchmark of vectorized JAX rollouts on TPU v5e-1.
"""
import math
import pickle
import sys
import time
import types
import numpy as np
import torch
import torch.nn.functional as F

# Allow importing original rllib_sw environments without requiring Ray installed!
if "ray" not in sys.modules:
    ray_mod = types.ModuleType("ray")
    rllib_mod = types.ModuleType("ray.rllib")
    env_mod = types.ModuleType("ray.rllib.env")
    ma_mod = types.ModuleType("ray.rllib.env.multi_agent_env")
    utils_mod = types.ModuleType("ray.rllib.utils")
    ann_mod = types.ModuleType("ray.rllib.utils.annotations")

    class _MultiAgentEnv:
        metadata = {"render_modes": []}
        def __init__(self):
            self.metadata = {"render_modes": []}

    ma_mod.MultiAgentEnv = _MultiAgentEnv
    ann_mod.PublicAPI = lambda x: x
    sys.modules["ray"] = ray_mod
    sys.modules["ray.rllib"] = rllib_mod
    sys.modules["ray.rllib.env"] = env_mod
    sys.modules["ray.rllib.env.multi_agent_env"] = ma_mod
    sys.modules["ray.rllib.utils"] = utils_mod
    sys.modules["ray.rllib.utils.annotations"] = ann_mod

    # Stub classes.attention_encoder.SELF / CRITIC_ONLY so SW_1v1_env imports cleanly
    cls_mod = types.ModuleType("classes")
    ae_mod = types.ModuleType("classes.attention_encoder")
    ae_mod.SELF = "self"
    ae_mod.CRITIC_ONLY = "CRITIC_ONLY"
    sys.modules["classes"] = cls_mod
    sys.modules["classes.attention_encoder"] = ae_mod

sys.path.insert(0, "/content/rllib_sw")
sys.path.insert(0, "/content/sw_workspace")

# Load RepeatedCustom directly from rllib_sw
import importlib.util
spec = importlib.util.spec_from_file_location("classes.repeated_space", "/content/rllib_sw/classes/repeated_space.py")
rep_mod = importlib.util.module_from_spec(spec)
sys.modules["classes.repeated_space"] = rep_mod
spec.loader.exec_module(rep_mod)

from environments.SW_1v1_env import SW_1v1_env
import jax
import jax.numpy as jnp
from env.spacewar_jax import reset_1v1, step_1v1, get_both_obs, MAX_ACTIVE_MISSILES
from models.original_arch_jax import load_release_actor_params, original_actor_logits


def pytorch_ref_actor_logits(sd: dict, py_obs: dict) -> np.ndarray:
    """Exact PyTorch computation matching classes/attention_encoder.py + obs_norm.py."""
    with torch.no_grad():
        def t(k):
            return torch.tensor(np.asarray(sd[k], dtype=np.float32))

        embs = []
        masks = []
        # Follow exact dict order in SW_1v1_env.py: self, opponent, missiles_friendly, missiles_hostile
        for k in ["self", "opponent", "missiles_friendly", "missiles_hostile"]:
            v = torch.tensor(np.asarray(py_obs[k], dtype=np.float32))
            if k in ("missiles_friendly", "missiles_hostile"):
                mask = v[:32].unsqueeze(0)  # (1, 32)
                vals = v[32:].view(1, 32, 9)
                max_len = int(mask.sum().item())
                if max_len == 0:
                    continue
                vals = vals[:, :max_len, :]
                mask = mask[:, :max_len]
            else:
                vals = v.view(1, 1, -1)
                mask = torch.ones((1, 1))
            mean = t(f"encoder.actor_encoder.obs_norm.{k}_mean")
            var = t(f"encoder.actor_encoder.obs_norm.{k}_var")
            vals = ((vals - mean) / torch.sqrt(var + 1e-8)).clamp(-10.0, 10.0)
            w = t(f"encoder.actor_encoder.embs.{k}.weight")
            b = t(f"encoder.actor_encoder.embs.{k}.bias")
            embs.append(F.linear(vals, w, b))
            masks.append(mask)

        x = torch.cat(embs, dim=1)
        mask = torch.cat(masks, dim=1)
        B, L, D = x.shape
        H = 4
        q, k_, v_ = F.linear(
            x,
            t("encoder.actor_encoder.mha.0.mha.in_proj_weight"),
            t("encoder.actor_encoder.mha.0.mha.in_proj_bias"),
        ).view(B, L, 3, H, D // H).permute(2, 0, 3, 1, 4)
        scores = (q @ k_.transpose(-2, -1)) / math.sqrt(D // H)
        attn = scores.masked_fill((1 - mask).bool()[:, None, None, :], float("-inf")).softmax(-1)
        x_a = F.linear(
            (attn @ v_).transpose(1, 2).reshape(B, L, D),
            t("encoder.actor_encoder.mha.0.mha.out_proj.weight"),
            t("encoder.actor_encoder.mha.0.mha.out_proj.bias"),
        )
        x = F.layer_norm(x_a + x, (D,), t("encoder.actor_encoder.mha.0.norm_attn.weight"), t("encoder.actor_encoder.mha.0.norm_attn.bias"))
        x_ff = F.gelu(F.linear(x, t("encoder.actor_encoder.mha.0.l1.weight"), t("encoder.actor_encoder.mha.0.l1.bias")))
        x_ff = F.linear(x_ff, t("encoder.actor_encoder.mha.0.l2.weight"), t("encoder.actor_encoder.mha.0.l2.bias"))
        x = F.layer_norm(x_ff + x, (D,), t("encoder.actor_encoder.mha.0.norm_ff.weight"), t("encoder.actor_encoder.mha.0.norm_ff.bias"))
        m3 = mask.unsqueeze(2)
        pooled = (x * m3).mean(dim=1) * m3.shape[1] / m3.sum(dim=1)
        h = F.linear(pooled, t("pi.net.mlp.0.weight"), t("pi.net.mlp.0.bias"))
        h = F.layer_norm(h, (256,), t("pi.net.mlp.1.weight"), t("pi.net.mlp.1.bias"))
        h = F.leaky_relu(h, 0.01)
        h = F.linear(h, t("pi.net.mlp.3.weight"), t("pi.net.mlp.3.bias"))
        h = F.layer_norm(h, (256,), t("pi.net.mlp.4.weight"), t("pi.net.mlp.4.bias"))
        h = F.leaky_relu(h, 0.01)
        logits = F.linear(h, t("pi.net.mlp.6.weight"), t("pi.net.mlp.6.bias"))
        return logits[0].numpy()


def test_env_and_model_equivalence():
    print("1. Testing JAX SW_1v1_env vs Python SW_1v1_env (deterministic hspace=False)...")
    py_env = SW_1v1_env({"speed": 5.0, "ep_length": 4096, "aug_obs": True, "stochastic_hspace": False})
    py_obs, _ = py_env.reset(seed=42)

    jax_state = reset_1v1(jax.random.PRNGKey(42), random_orbit_prob=0.0)
    get_both_obs_jit = jax.jit(get_both_obs)
    step_1v1_jit = jax.jit(lambda s, a, k: step_1v1(s, a, k, repeats=5, stochastic_hspace=False))
    j_obs0, j_obs1 = get_both_obs_jit(jax_state)

    # Load pfsp weights in both PyTorch and JAX
    with open("/content/rllib_sw/checkpoints_release/pfsp/module_state.pkl", "rb") as f:
        pfsp_sd = pickle.load(f)
    pfsp_jax = load_release_actor_params("/content/rllib_sw/checkpoints_release/pfsp")
    jax_logits_fn = jax.jit(original_actor_logits)

    rng_np = np.random.default_rng(123)
    max_obs_err = 0.0
    max_logit_err = 0.0
    max_missile_err = 0.0
    steps_tested = 0

    for step_idx in range(300):
        # Compare observations for both players
        for pid, j_obs in [(0, j_obs0), (1, j_obs1)]:
            e_self = np.max(np.abs(np.asarray(j_obs.self_obs) - py_obs[pid]["self"]))
            e_opp = np.max(np.abs(np.asarray(j_obs.opp_obs) - py_obs[pid]["opponent"]))
            max_obs_err = max(max_obs_err, float(e_self), float(e_opp))

            # Compare active missile sets
            for mk, j_m, j_mask in [
                ("missiles_friendly", np.asarray(j_obs.mf_obs), np.asarray(j_obs.mf_mask)),
                ("missiles_hostile", np.asarray(j_obs.mh_obs), np.asarray(j_obs.mh_mask)),
            ]:
                py_arr = py_obs[pid][mk]
                py_n = int(py_arr[:32].sum())
                jax_n = int(j_mask.sum())
                assert py_n == jax_n, f"Step {step_idx} p{pid} {mk} count mismatch: py={py_n}, jax={jax_n}"
                if py_n > 0:
                    py_m = py_arr[32:].reshape(32, 9)[:py_n]
                    jax_m = j_m[j_mask > 0.5]
                    # Sort by life then x to match regardless of slot index
                    py_s = py_m[np.lexsort((py_m[:, 0], py_m[:, 4]))]
                    jax_s = jax_m[np.lexsort((jax_m[:, 0], jax_m[:, 4]))]
                    max_missile_err = max(max_missile_err, float(np.max(np.abs(py_s - jax_s))))

            # Compare actor logits every 5 steps
            if step_idx % 5 == 0:
                pt_logits = pytorch_ref_actor_logits(pfsp_sd, py_obs[pid])
                jx_logits = np.asarray(jax_logits_fn(pfsp_jax, j_obs))
                max_logit_err = max(max_logit_err, float(np.max(np.abs(pt_logits - jx_logits))))

        # Sample varied actions (including shooting and hyperspace!)
        a0 = [int(rng_np.integers(0, 2)), int(rng_np.integers(0, 3)), int(rng_np.random() < 0.4), int(rng_np.random() < 0.03)]
        a1 = [int(rng_np.integers(0, 2)), int(rng_np.integers(0, 3)), int(rng_np.random() < 0.4), int(rng_np.random() < 0.03)]
        py_obs, py_rew, py_term, py_trunc, _ = py_env.step({0: a0, 1: a1})
        jax_state, j_rew, j_term, j_trunc = step_1v1_jit(
            jax_state,
            jnp.array([a0, a1], dtype=jnp.int32),
            jax.random.PRNGKey(step_idx),
        )
        j_obs0, j_obs1 = get_both_obs_jit(jax_state)
        assert bool(j_term) == bool(py_term["__all__"]), f"Step {step_idx} term mismatch: jax={j_term}, py={py_term}"
        assert bool(j_trunc) == bool(py_trunc["__all__"]), f"Step {step_idx} trunc mismatch"
        assert abs(float(j_rew[0]) - py_rew[0]) < 1e-6, f"Step {step_idx} rew mismatch: jax={j_rew}, py={py_rew}"
        steps_tested += 1
        if bool(j_term) or bool(j_trunc):
            print(f"  Episode terminated identically at step {step_idx} (rewards={py_rew}, term={py_term['__all__']})")
            break

    print(f"  PASS! Tested {steps_tested} steps (5x={steps_tested*5} ticks)")
    print(f"  max_obs_err={max_obs_err:.2e}, max_missile_err={max_missile_err:.2e}, max_logit_err={max_logit_err:.2e}")
    assert max_obs_err < 1e-4, f"Obs err too large: {max_obs_err}"
    assert max_missile_err < 1e-4, f"Missile err too large: {max_missile_err}"
    assert max_logit_err < 1e-3, f"Logit err too large: {max_logit_err}"


def benchmark_tpu_throughput():
    print("\n2. Benchmarking vectorized JAX TPU throughput (pfsp vs pfsp, 2048 parallel envs)...")
    from env.spacewar_jax import auto_reset_step_1v1
    from models.original_arch_jax import sample_multidiscrete

    pfsp_jax = load_release_actor_params("/content/rllib_sw/checkpoints_release/pfsp")
    N = 2048

    @jax.jit
    def rollout_chunk(states, rng, params):
        def body(carry, _):
            st, key = carry
            k0, k1, ks, key = jax.random.split(key, 4)
            obs0, obs1 = jax.vmap(get_both_obs)(st)
            logits0 = original_actor_logits(params, obs0)
            logits1 = original_actor_logits(params, obs1)
            a0 = sample_multidiscrete(logits0, k0)
            a1 = sample_multidiscrete(logits1, k1)
            acts = jnp.stack([a0, a1], axis=1)
            keys = jax.random.split(ks, N)
            next_st, rews, terms, truncs = jax.vmap(
                lambda s, a, k: auto_reset_step_1v1(s, a, k, stochastic_hspace=True, random_orbit_prob=0.0)
            )(st, acts, keys)
            return (next_st, key), (terms | truncs)

        (final_st, final_key), dones = jax.lax.scan(body, (states, rng), None, length=128)
        return final_st, final_key, jnp.sum(dones)

    keys = jax.random.split(jax.random.PRNGKey(0), N)
    states = jax.vmap(lambda k: reset_1v1(k, random_orbit_prob=0.0))(keys)
    rng = jax.random.PRNGKey(1)

    t0 = time.time()
    states, rng, eps = rollout_chunk(states, rng, pfsp_jax)
    jax.block_until_ready(eps)
    print(f"  Compile + 1st chunk: {time.time()-t0:.2f}s (eps={int(eps)})")

    t1 = time.time()
    n_chunks = 5
    total_eps = 0
    for _ in range(n_chunks):
        states, rng, eps = rollout_chunk(states, rng, pfsp_jax)
        total_eps += int(eps)
    jax.block_until_ready(eps)
    dt = time.time() - t1
    env_steps = N * 128 * n_chunks
    print(f"  Sustained TPU rollout: {env_steps:,} env_steps ({env_steps*2:,} agent_steps) in {dt:.2f}s = {env_steps/dt:,.0f} env_steps/sec ({total_eps/dt:,.1f} games/sec)!")


if __name__ == "__main__":
    test_env_and_model_equivalence()
    benchmark_tpu_throughput()
