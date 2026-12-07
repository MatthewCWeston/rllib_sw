"""
Joint Categorical Action Distribution over `MultiDiscrete([2, 3, 2, 2])` (24 atomic actions).

Models the exact joint distribution over all 24 `(thrust, turn, shoot, hyperspace)`
combinations without modifying `SW_1v1_env`'s canonical `MultiDiscrete([2, 3, 2, 2])`
action space, enabling correlated bimodal policies (e.g., "turn-left + shoot OR
turn-right + thrust", "thrust-dodge OR hyperspace, never both").
"""
import gymnasium as gym
import numpy as np
import torch

from ray.rllib.core.distribution.torch.torch_distribution import (
    TorchDeterministic,
    TorchDistribution,
)
from ray.rllib.utils.annotations import override


def _strides_from_nvec(nvec):
    strides = []
    acc = 1
    for n in reversed(nvec):
        strides.append(acc)
        acc *= int(n)
    return list(reversed(strides))


def decode_joint_action(idx: torch.Tensor, nvec) -> torch.Tensor:
    """Decode flat categorical index `[...]` -> MultiDiscrete tensor `[..., len(nvec)]`."""
    strides = _strides_from_nvec(nvec)
    parts = [torch.remainder(torch.div(idx, s, rounding_mode="floor"), int(n)) for s, n in zip(strides, nvec)]
    return torch.stack(parts, dim=-1)


def encode_joint_action(actions: torch.Tensor, nvec) -> torch.Tensor:
    """Encode MultiDiscrete action tensor `[..., len(nvec)]` -> flat categorical index `[...]`."""
    strides = _strides_from_nvec(nvec)
    idx = torch.zeros(actions.shape[:-1], dtype=torch.long, device=actions.device)
    for i, s in enumerate(strides):
        idx = idx + actions[..., i].long() * s
    return idx


class TorchJointMultiDiscrete(TorchDistribution):
    """Exact joint Categorical distribution over a small `MultiDiscrete` action space."""

    def __init__(self, logits: torch.Tensor, nvec=(2, 3, 2, 2)):
        self.nvec = tuple(int(x) for x in nvec)
        self.logits = logits
        super().__init__(logits=logits)

    @override(TorchDistribution)
    def _get_torch_distribution(self, logits: torch.Tensor = None):
        return torch.distributions.Categorical(logits=logits, validate_args=False)

    @staticmethod
    def required_input_dim(space: gym.Space, **kwargs) -> int:
        assert isinstance(space, gym.spaces.MultiDiscrete)
        return int(np.prod(space.nvec))

    @classmethod
    def from_logits(cls, logits: torch.Tensor, **kwargs):
        return cls(logits=logits, **kwargs)

    @override(TorchDistribution)
    def sample(self, *, sample_shape=None):
        idx = self._dist.sample(sample_shape if sample_shape is not None else torch.Size())
        return decode_joint_action(idx, self.nvec)

    @override(TorchDistribution)
    def rsample(self, *, sample_shape=None):
        return self.sample(sample_shape=sample_shape)

    @override(TorchDistribution)
    def logp(self, value: torch.Tensor) -> torch.Tensor:
        idx = encode_joint_action(value, self.nvec)
        return self._dist.log_prob(idx)

    @override(TorchDistribution)
    def entropy(self) -> torch.Tensor:
        return self._dist.entropy()

    @override(TorchDistribution)
    def kl(self, other: "TorchJointMultiDiscrete") -> torch.Tensor:
        return torch.distributions.kl.kl_divergence(self._dist, other._dist)

    @override(TorchDistribution)
    def to_deterministic(self) -> TorchDeterministic:
        idx = torch.argmax(self.logits, dim=-1)
        return TorchDeterministic(loc=decode_joint_action(idx, self.nvec))


def make_joint_multidiscrete_dist_cls(action_space: gym.spaces.MultiDiscrete):
    """Bind `nvec` for an RLlib Catalog `get_action_dist_cls` return value."""
    nvec = tuple(int(x) for x in action_space.nvec)

    class _BoundJointMultiDiscrete(TorchJointMultiDiscrete):
        def __init__(self, logits: torch.Tensor):
            super().__init__(logits=logits, nvec=nvec)

        @staticmethod
        def required_input_dim(space: gym.Space, **kwargs) -> int:
            return int(np.prod(nvec))

        @classmethod
        def from_logits(cls, logits: torch.Tensor, **kwargs):
            return cls(logits=logits)

    _BoundJointMultiDiscrete.__name__ = f"TorchJointMultiDiscrete_{'_'.join(map(str, nvec))}"
    return _BoundJointMultiDiscrete
