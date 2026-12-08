"""
Centralized / Shared Critic RLModule supporting both legacy scalar (optional antisymmetric)
critics and `carbon_sw`'s Shared Pi-Equivariant 4-Simplex Distributional Critic (`simplex4_sym`).

Under `critic_head="simplex4"`, the critic predicts discounted outcome probabilities
`p(s) = [p_W, p_D, p_L, p_disc]` on the 3-simplex `Delta^3`. For any learner's reward
configuration `(draw_reward, step_cost)`, its exact discounted value is the parameter-free
dot product `V_w(s) = w . p(s)` with `w = [+1, draw_reward, -1, -step_cost/(1-gamma)]`.
Symmetrizing raw logits via `0.5 * (f(0, 1) + Pi f(1, 0))` (where `Pi` swaps Win <-> Loss
and preserves Draw & Discount) guarantees exact zero-sum antisymmetry and swap-invariance
while allowing zero-sum Mains and shaped Exploiters to share one critic without bias.
"""
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from ray.rllib.core.columns import Columns
from ray.rllib.core.models.base import ENCODER_OUT
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.torch import TorchRLModule

SHARED_CRITIC_ID = "shared_critic"
OPPONENT_OBS = "opponent_obs"
SIMPLEX_TARGETS = "simplex4_targets"

_PI_SWAP_IDX = (2, 1, 0, 3)


def permute_simplex4(x: torch.Tensor) -> torch.Tensor:
    """Player-swap permutation Pi on Delta^3: swaps Win(0) <-> Loss(2), keeps Draw(1) & Disc(3)."""
    return x[..., _PI_SWAP_IDX]


def simplex4_reward_weights(
    draw_reward: float = 0.0,
    step_cost: float = 0.0,
    gamma: float = 0.998,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Constant weight vector w = [+1, r_draw, -1, -step_cost/(1-gamma)] s.t. V_w(s) = w . p(s)."""
    inv_one_minus_gamma = 1.0 / max(1.0 - float(gamma), 1e-8)
    return torch.tensor(
        [1.0, float(draw_reward), -1.0, -float(step_cost) * inv_one_minus_gamma],
        dtype=torch.float32,
        device=device,
    )


def simplex4_td_lambda(
    raw_rewards: np.ndarray,
    terminateds: np.ndarray,
    truncateds: np.ndarray,
    probs: np.ndarray,
    gamma: float,
    lambda_: float,
) -> np.ndarray:
    """
    Exact Distributional TD(lambda) targets on Delta^3 aligned with RLlib's
    `AddOneTsToEpisodesAndTruncate` + `compute_value_targets` conventions:
      - `terminateds[t] == 1`: episode ended at step t -> target is one-hot outcome `[W, D, L, 0]`
      - `terminateds[t] == 0, truncateds[t] == 1`: rollout chunk boundary -> bootstrap `probs[t+1]`
      - `terminateds[t] == 0, truncateds[t] == 0`: normal interior step -> TD(lambda) recursion

    For any `w = [+1, r_draw, -1, -c_step/(1-gamma)]`, `(targets - probs) @ w` recovers
    exact scalar GAE(gamma, lambda) with per-step reward `r_term` on terminal steps and
    `-c_step` on non-terminal steps.
    """
    T = len(raw_rewards)
    probs = np.asarray(probs, dtype=np.float32)
    raw_rewards = np.asarray(raw_rewards, dtype=np.float32)
    terminateds = np.asarray(terminateds, dtype=np.float32)
    truncateds = np.asarray(truncateds, dtype=np.float32)

    disc_vec = np.array([0.0, 0.0, 0.0, 1.0 - gamma], dtype=np.float32)
    targets = np.zeros((T, 4), dtype=np.float32)
    next_p = probs[-1].copy() if T > 0 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    next_ret = next_p.copy()

    for t in reversed(range(T)):
        if terminateds[t] > 0.5:
            r = raw_rewards[t]
            if r > 0.5:
                ret = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            elif r < -0.5:
                ret = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
            else:
                ret = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        else:
            prop_lam = 0.0 if truncateds[t] > 0.5 else lambda_
            mix_next = (1.0 - prop_lam) * next_p + prop_lam * next_ret
            ret = gamma * mix_next + disc_vec
        targets[t] = ret
        next_p = probs[t]
        next_ret = ret
    return targets


def simplex4_cross_entropy_loss(
    logits: torch.Tensor,
    target_probs: torch.Tensor,
) -> torch.Tensor:
    """Per-sample cross-entropy loss `-sum_k target_k * log_softmax(logits)_k`."""
    log_p = F.log_softmax(logits, dim=-1)
    return -torch.sum(target_probs.detach() * log_p, dim=-1)


def init_critic_id_row(module: nn.Module, target_id: int, source_id: int) -> bool:
    """Copy critic agent-ID embedding row(s) from `source_id` into `target_id` on clone/reset."""
    critic_enc = getattr(getattr(module, "encoder", None), "critic_encoder", None)
    if critic_enc is None:
        return False
    updated = False
    with torch.no_grad():
        # Unified bounded agent_id table (carbon_sw Wave 3)
        emb_unified = getattr(critic_enc, "emb_agent_id", None)
        if emb_unified is not None:
            if 0 <= target_id < emb_unified.num_embeddings and 0 <= source_id < emb_unified.num_embeddings:
                emb_unified.weight[target_id].copy_(emb_unified.weight[source_id])
                updated = True
        # Legacy separate Discrete embedding tables (master)
        embs = getattr(critic_enc, "embs", None)
        if embs is not None:
            for key in ("CRITIC_ONLY_opponent_id", "CRITIC_ONLY_player_id"):
                if key in embs and isinstance(embs[key], nn.Embedding):
                    tbl = embs[key]
                    if 0 <= target_id < tbl.num_embeddings and 0 <= source_id < tbl.num_embeddings:
                        tbl.weight[target_id].copy_(tbl.weight[source_id])
                        updated = True
    return updated


class SharedCriticModule(TorchRLModule, ValueFunctionAPI):
    def setup(self):
        self.encoder = nn.Module()
        self.encoder.critic_encoder = self.catalog._encoder_config.build(
            framework=self.framework, is_critic=True
        )
        self.vf = self.catalog.build_vf_head(framework=self.framework)
        self.critic_head = self.model_config.get("critic_head", "scalar")

    def _raw_forward(self, obs_dict):
        return self.vf(self.encoder.critic_encoder({Columns.OBS: obs_dict})[ENCODER_OUT])

    def compute_simplex_logits(self, batch) -> torch.Tensor:
        """Compute (optionally Pi-symmetrized) 4-simplex raw logits `[B, 4]`."""
        obs = batch[Columns.OBS]
        if self.model_config.get("vf_symmetry") and OPPONENT_OBS in obs:
            obs_0 = obs  # includes OPPONENT_OBS for privileged opp_ego_s_feat if enabled
            obs_1 = {**obs[OPPONENT_OBS], OPPONENT_OBS: {k: v for k, v in obs.items() if k != OPPONENT_OBS}}
            z_01 = self._raw_forward(obs_0)
            z_10 = self._raw_forward(obs_1)
            return 0.5 * (z_01 + permute_simplex4(z_10))
        return self._raw_forward(obs)

    def compute_simplex_probs(self, batch) -> torch.Tensor:
        """Compute 4-simplex outcome probabilities `[B, 4]` on Delta^3."""
        return F.softmax(self.compute_simplex_logits(batch), dim=-1)

    def compute_values(self, batch, embeddings=None, reward_weights: Optional[torch.Tensor] = None):
        if self.critic_head == "simplex4":
            probs = self.compute_simplex_probs(batch)
            if reward_weights is None:
                reward_weights = simplex4_reward_weights(0.0, 0.0, 0.998, device=probs.device)
            else:
                reward_weights = reward_weights.to(device=probs.device, dtype=probs.dtype)
            return torch.sum(probs * reward_weights, dim=-1)

        if self.model_config.get("vf_symmetry") and OPPONENT_OBS in batch[Columns.OBS]:
            obs = batch[Columns.OBS]
            f = lambda o: self._raw_forward(o).squeeze(-1)
            if self.model_config.get("use_opp_ego"):
                obs_0 = obs
                obs_1 = {**obs[OPPONENT_OBS], OPPONENT_OBS: {k: v for k, v in obs.items() if k != OPPONENT_OBS}}
                return 0.5 * (f(obs_0) - f(obs_1))
            obs_self = {k: v for k, v in obs.items() if k != OPPONENT_OBS}
            return 0.5 * (f(obs_self) - f(obs[OPPONENT_OBS]))  # Antisymmetric part of f
        if embeddings is None:
            embeddings = self.encoder.critic_encoder(batch)[ENCODER_OUT]
        return self.vf(embeddings).squeeze(-1)
