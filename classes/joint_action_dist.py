"""
A Categorical distribution over every combination of a MultiDiscrete action space's sub-actions, which lets a policy
correlate them (e.g. thrust or hyperspace, but not both). Joint actions are numbered in mixed radix: for
MultiDiscrete([2, 3, 2, 2]), a = 12 * thrust + 4 * turn + 2 * shoot + hyperspace.
"""
import numpy as np
import torch
from ray.rllib.core.distribution.torch.torch_distribution import TorchCategorical, TorchDeterministic


class TorchJointCategorical(TorchCategorical):
    def __init__(self, logits, space):
        super().__init__(logits=logits)
        self.nvec = [int(n) for n in space.nvec]

    @staticmethod
    def required_input_dim(space, **kwargs):
        return int(np.prod(space.nvec))

    def _to_actions(self, a): # Joint action -> sub-actions
        actions = []
        for n in reversed(self.nvec):
            actions.insert(0, a % n)
            a = a // n
        return torch.stack(actions, dim=-1)

    def sample(self, **kwargs):
        return self._to_actions(super().sample(**kwargs))

    def logp(self, value):
        a = 0
        for v, n in zip(value.long().unbind(-1), self.nvec):
            a = a * n + v
        return super().logp(a)

    def to_deterministic(self):
        return TorchDeterministic(loc=self._to_actions(self.logits.argmax(dim=-1)))
