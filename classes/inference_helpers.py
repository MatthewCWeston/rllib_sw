import os
import torch
from torch.distributions import Categorical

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
        if obs.is_floating_point():
            obs = obs.float().unsqueeze(0) # for non-Discrete observations
        return obs

def query_model(agent, obs, action_space):
    # Model expects a vector instead of a dictionary
    obs = obs_to_tensor(obs)
    input_dict = {Columns.OBS: obs}
    action_shape = tuple(int(x) for x in action_space.nvec)
    module_out = agent.forward_inference(input_dict)
    a = module_out['action_dist_inputs'][0]
    joint_dim = 1
    for ax in action_shape:
        joint_dim *= ax
    if a.shape[0] == joint_dim:
        # Joint-24 Categorical head over MultiDiscrete([2, 3, 2, 2])
        idx = Categorical(logits=a).sample().item()
        actions = []
        for ax in reversed(action_shape):
            actions.append(idx % ax)
            idx //= ax
        return list(reversed(actions))
    p = 0
    actions = []
    for ax in action_shape:
        a_logits = a[p:p+ax]
        probs = torch.nn.Softmax(dim=0)(a_logits)
        action = Categorical(probs).sample()
        actions.append(action.item())
        p += ax
    return actions
    
def query_value(agent, obs, env):
    if getattr(agent, "vf", None) is None:
        return 0.0  # Shared-critic actor modules omit a local value head
    input_dict = {Columns.OBS: obs_to_tensor(obs)}
    module_out = agent.compute_values(input_dict)
    return module_out.item()