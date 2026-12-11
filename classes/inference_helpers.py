import os
import torch

from ray.rllib.core.rl_module.rl_module import RLModule
from ray.rllib.core.columns import Columns

def load_checkpoint(ckpt, module_id):
    if (not os.path.isfile(os.path.join(ckpt, "module_state.pkl"))): # We accept paths to the checkpoint and to the module.
        ckpt = os.path.join(
            ckpt,
            "learner_group",
            "learner",
            "rl_module",
            module_id,
        )
    return RLModule.from_checkpoint(ckpt)
    
def obs_to_tensor(obs):
    if (type(obs) is dict):
        r = {}
        for k, v in obs.items():
            r[k] = obs_to_tensor(v)
        return r
    else:
        obs = torch.tensor(obs)
        if (obs.dtype is torch.float64):
          obs = obs.float().unsqueeze(0) # for non-Discrete observations
        return obs

def query_model(agent, obs):
    input_dict = {Columns.OBS: obs_to_tensor(obs)}
    module_out = agent.forward_inference(input_dict)
    action_dist = agent.get_inference_action_dist_cls().from_logits(module_out[Columns.ACTION_DIST_INPUTS])
    return action_dist.sample()[0].tolist()
    
def query_value(agent, obs, env):
    if (agent.vf is None): # Agents trained with a shared critic have no value function of their own
        return float('nan')
    input_dict = {Columns.OBS: obs_to_tensor(obs)}
    #
    module_out = agent.compute_values(input_dict)
    return module_out.item()