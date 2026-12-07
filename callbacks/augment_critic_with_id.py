import math
from typing import Any, Optional
from collections.abc import Callable

import gymnasium as gym
import numpy as np

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.connectors.env_to_module.observation_preprocessor import (
    MultiAgentObservationPreprocessor,
)
from ray.rllib.utils.annotations import override

import inspect

from classes.attention_encoder import CRITIC_ONLY, TIME_FRAC
from classes.shared_critic import OPPONENT_OBS

OPPONENT_ID = f'{CRITIC_ONLY}_opponent_id'
OBSERVER_ID = f'{CRITIC_ONLY}_player_id'

class AugmentCriticWithOpponentID(MultiAgentObservationPreprocessor):

    @override(ConnectorV2)
    def __init__(
        self,
        module_name_to_id: Callable,
        max_opponents: int,
        input_observation_space: Optional[gym.Space] = None,
        input_action_space: Optional[gym.Space] = None,
        shared_critic: bool = False, # Shared critics also see observer ID (since it's no longer fixed)
        vf_symmetry: bool = False,
        pair_opp_obs: bool = False,  # Pair opponent obs for privileged / simplex4 critics
        add_time_frac: bool = False, # Inject [tf, 1-tf, sin(pi*tf)] episode time context for critic
        env_speed: float = 5.0,
        ep_length: float = 4096.0,
        **kwargs,
    ):
        super().__init__(input_observation_space, input_action_space, **kwargs,)
        self.max_opponents = max_opponents
        self.module_name_to_id = module_name_to_id
        self.shared_critic = shared_critic
        self.vf_symmetry = vf_symmetry
        self.pair_opp_obs = pair_opp_obs or vf_symmetry
        self.add_time_frac = add_time_frac
        self.env_speed = float(env_speed)
        self.ep_length = float(ep_length)

    @override(MultiAgentObservationPreprocessor)
    def recompute_output_observation_space(
        self,
        input_observation_space,
        input_action_space,
    ) -> gym.Space:
        spaces = {}
        for k, v in input_observation_space.items():
            new_agent_obs = {k2: v2 for k2, v2 in v.items()}
            new_agent_obs[OPPONENT_ID] = gym.spaces.Discrete(self.max_opponents)
            if self.shared_critic:
                new_agent_obs[OBSERVER_ID] = gym.spaces.Discrete(self.max_opponents)
            if self.add_time_frac:
                new_agent_obs[TIME_FRAC] = gym.spaces.Box(0.0, 1.0, shape=(3,), dtype=np.float32)
            spaces[k] = gym.spaces.Dict(new_agent_obs)
            if self.pair_opp_obs:
                spaces[k][OPPONENT_OBS] = gym.spaces.Dict(new_agent_obs)
        return gym.spaces.Dict(spaces)

    @override(MultiAgentObservationPreprocessor)
    def preprocess(self, observations, episode) -> Any:
        if (observations == {}):
          return observations # Empty observations (e.g. on episode complete)
        assert len(observations) == 2 # This is for 2 agent MARL environments.
        agents = list(observations.keys())
        opponents = {a1: a2 for a1, a2 in zip(agents, agents[::-1])}
        if self.add_time_frac:
            # Use cumulative episode.env_t (not episode.env_steps(), which resets per rollout fragment)
            env_t = getattr(episode, "env_t", episode.env_steps())
            tf = min(1.0, (env_t * self.env_speed) / max(self.ep_length, 1.0))
            tf_vec = np.array([tf, 1.0 - tf, math.sin(tf * math.pi)], dtype=np.float32)
        new_obs = {}
        for k, v in observations.items():
          new_obs[k] = {k2: v2 for k2, v2 in v.items()}
          new_obs[k][OPPONENT_ID] = self.module_name_to_id(episode.module_for(opponents[k]))
          if self.shared_critic:
              new_obs[k][OBSERVER_ID] = self.module_name_to_id(episode.module_for(k))
          if self.add_time_frac:
              new_obs[k][TIME_FRAC] = tf_vec
        if self.pair_opp_obs: # Each observation is paired with the opponent's observation.
            new_obs = {k: {**v, OPPONENT_OBS: new_obs[opponents[k]]} for k, v in new_obs.items()}
        return new_obs