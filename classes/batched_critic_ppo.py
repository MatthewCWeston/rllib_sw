import abc
import math
from typing import Any, List, Dict
import torch
import torch.nn.functional as F

from ray.rllib.algorithms.ppo.ppo import (
    LEARNER_RESULTS_CURR_ENTROPY_COEFF_KEY,
    LEARNER_RESULTS_KL_KEY,
    LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY,
    LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY,
    PPOConfig,
)
from ray.rllib.connectors.learner import (
    AddOneTsToEpisodesAndTruncate,
)
from ray.rllib.core.learner.learner import Learner
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.utils.annotations import (
    override,
    OverrideToImplementCustomLogic_CallToSuperRecommended,
)
from ray.rllib.utils.lambda_defaultdict import LambdaDefaultDict
from ray.rllib.utils.metrics import (
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
    NUM_MODULE_STEPS_TRAINED,
)
from ray.rllib.utils.numpy import convert_to_numpy
from ray.rllib.utils.schedules.scheduler import Scheduler
from ray.rllib.utils.typing import ModuleID, TensorType
from ray.rllib.utils.torch_utils import explained_variance

from ray.rllib.algorithms.ppo.torch.ppo_torch_learner import PPOTorchLearner
from ray.rllib.core.learner.torch.torch_learner import TorchLearner
from ray.rllib.algorithms.ppo.ppo_learner import PPOLearner

import numpy as np
from ray.rllib.connectors.learner import (
    GeneralAdvantageEstimation,
)

from ray.rllib.connectors.connector_v2 import ConnectorV2
from ray.rllib.connectors.common.numpy_to_tensor import NumpyToTensor
from ray.rllib.core.columns import Columns
from ray.rllib.core.learner.learner import ENTROPY_KEY, POLICY_LOSS_KEY, VF_LOSS_KEY
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModule
from ray.rllib.evaluation.postprocessing import Postprocessing
from ray.rllib.utils.postprocessing.value_predictions import compute_value_targets
from ray.rllib.utils.postprocessing.zero_padding import (
    split_and_zero_pad_n_episodes,
    unpad_data_if_necessary,
)
from ray.rllib.utils.typing import EpisodeType

from classes.obs_norm import ObsNorm
from classes.shared_critic import (
    SHARED_CRITIC_ID,
    SIMPLEX_TARGETS,
    simplex4_cross_entropy_loss,
    simplex4_reward_weights,
    simplex4_td_lambda,
)


def _make_cosine_lr_schedule(lr_start: float, total_steps: int, lr_min_ratio: float = 0.35, num_knots: int = 32):
    """Build an RLlib piecewise-linear approximation to cosine decay with a non-freezing floor."""
    total_steps = max(int(total_steps), 1)
    lr_end = lr_start * lr_min_ratio
    schedule = []
    for i in range(num_knots + 1):
        frac = i / num_knots
        cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
        lr_val = lr_end + (lr_start - lr_end) * cos_w
        schedule.append([int(round(frac * total_steps)), float(lr_val)])
    return schedule


class BatchedCriticPPOLearner(PPOTorchLearner):
    @override(Learner)
    def build(self) -> None:
        lcd = self.config.learner_config_dict
        self.use_adamw = bool(lcd.get("use_adamw", False))
        self.weight_decay = float(lcd.get("weight_decay", 1e-4))
        self.adam_eps = float(lcd.get("adam_eps", 1e-5))
        self.module_lrs: Dict[str, Any] = dict(lcd.get("module_lrs", {}))
        self.module_ent_coeffs: Dict[str, Any] = dict(lcd.get("module_ent_coeffs", {}))
        self.module_reward_shaping: Dict[str, tuple] = dict(lcd.get("module_reward_shaping", {}))
        self.lr_min_ratio = lcd.get("lr_min_ratio", None)
        self.lr_decay_steps = int(lcd.get("lr_decay_steps", 0))

        TorchLearner.build(self) # We don't want to use super() because we're creating an alternative version of PPOLearner's build method, and we don't want to do certain things twice.

        # Dict mapping module IDs to the respective entropy Scheduler instance.
        self.entropy_coeff_schedulers_per_module: Dict[
          ModuleID, Scheduler
        ] = LambdaDefaultDict(
          lambda module_id: Scheduler(
              fixed_value_or_schedule=(
                  self.module_ent_coeffs.get(
                      module_id,
                      self.config.get_config_for_module(module_id).entropy_coeff,
                  )
              ),
              framework=self.framework,
              device=self._device,
          )
        )

        # Set up KL coefficient variables (per module).
        # Note that the KL coeff is not controlled by a Scheduler, but seeks
        # to stay close to a given kl_target value.
        self.curr_kl_coeffs_per_module: Dict[ModuleID, TensorType] = LambdaDefaultDict(
          lambda module_id: self._get_tensor_variable(
              self.config.get_config_for_module(module_id).kl_coeff
          )
        )

        # Extend all episodes by one artificial timestep to allow the value function net
        # to compute the bootstrap values (and add a mask to the batch to know, which
        # slots to mask out).
        if (
          self._learner_connector is not None
          and self.config.add_default_connectors_to_learner_pipeline
        ):
          # Before anything, add one ts to each episode (and record this in the loss
          # mask, so that the computations at this extra ts are not used to compute
          # the loss).
          self._learner_connector.prepend(AddOneTsToEpisodesAndTruncate())
          # At the end of the pipeline (when the batch is already completed), add the
          # GAE connector, which performs a vf forward pass, then computes the GAE
          # computations, and puts the results of this (advantages, value targets)
          # directly back in the batch. This is then the batch used for
          # `forward_train` and `compute_losses`.
          self._learner_connector.append(
              BatchedGeneralAdvantageEstimation(
                  gamma=self.config.gamma, lambda_=self.config.lambda_, 
                  batch_size=self.config.learner_config_dict["critic_batch_size"],
                  module_reward_shaping=self.module_reward_shaping,
                  should_module_be_updated=self.should_module_be_updated,
              )
          )
        # Cold start the value function?
        self.vf_cold_start=int(self.config.learner_config_dict.get("vf_cold_start", 0))
        self.cold_start_counter=0
        self.module_vf_warmup: Dict[str, int] = dict(lcd.get("module_vf_warmup", {}))

    @override(TorchLearner)
    def configure_optimizers_for_module(self, module_id: ModuleID, config=None) -> None:
        if not self.should_module_be_updated(module_id):
            return
        module = self._module[module_id]
        params = self.get_parameters(module)
        if not params:
            return
        if self.use_adamw:
            optimizer = torch.optim.AdamW(params, eps=self.adam_eps, weight_decay=self.weight_decay)
        else:
            optimizer = torch.optim.Adam(params)

        lr_spec = self.module_lrs.get(module_id, config.lr)
        if isinstance(lr_spec, (int, float)) and self.lr_min_ratio is not None and self.lr_decay_steps > 0:
            # Apply cosine decay with non-freezing floor to main policies; keep shared critic & exploiters responsive
            if module_id != SHARED_CRITIC_ID and not module_id.startswith("exp_") and module_id != "main_exploiter":
                lr_spec = _make_cosine_lr_schedule(float(lr_spec), self.lr_decay_steps, float(self.lr_min_ratio))

        self.register_optimizer(
            module_id=module_id,
            optimizer=optimizer,
            params=params,
            lr_or_lr_schedule=lr_spec,
        )
    
    @override(TorchLearner)
    def compute_loss_for_module(
        self,
        *,
        module_id: ModuleID,
        config: PPOConfig,
        batch: Dict[str, Any],
        fwd_out: Dict[str, TensorType],
    ) -> TensorType:
        module = self.module[module_id].unwrapped()
        '''
           Modified to ignore the actor for the first `vf_cold_start` epochs 
        '''
        if Columns.LOSS_MASK in batch:
            mask = batch[Columns.LOSS_MASK]
            num_valid = torch.sum(mask).clamp(min=1)

            def possibly_masked_mean(data_):
                return torch.sum(data_[mask]) / num_valid

        else:
            possibly_masked_mean = torch.mean

        action_dist_class_train = module.get_train_action_dist_cls()
        action_dist_class_exploration = module.get_exploration_action_dist_cls()

        curr_action_dist = action_dist_class_train.from_logits(
            fwd_out[Columns.ACTION_DIST_INPUTS]
        )
        prev_action_dist = action_dist_class_exploration.from_logits(
            batch[Columns.ACTION_DIST_INPUTS]
        )

        logp_ratio = torch.exp(
            curr_action_dist.logp(batch[Columns.ACTIONS]) - batch[Columns.ACTION_LOGP]
        )

        # Only calculate kl loss if necessary (kl-coeff > 0.0).
        if config.use_kl_loss:
            action_kl = prev_action_dist.kl(curr_action_dist)
            mean_kl_loss = possibly_masked_mean(action_kl)
        else:
            mean_kl_loss = torch.tensor(0.0, device=logp_ratio.device)

        curr_entropy = curr_action_dist.entropy()
        mean_entropy = possibly_masked_mean(curr_entropy)

        surrogate_loss = torch.min(
            batch[Postprocessing.ADVANTAGES] * logp_ratio,
            batch[Postprocessing.ADVANTAGES]
            * torch.clamp(logp_ratio, 1 - config.clip_param, 1 + config.clip_param),
        )

        # Compute a value function loss (supports both legacy scalar MSE and 4-simplex cross-entropy).
        if config.use_critic:
            critic_mod = (
                self.module[SHARED_CRITIC_ID].unwrapped()
                if SHARED_CRITIC_ID in self.module
                else module
            )
            use_simplex = (
                getattr(critic_mod, "critic_head", "scalar") == "simplex4"
                and SIMPLEX_TARGETS in batch
            )
            if use_simplex:
                if SHARED_CRITIC_ID in self.module:
                    vf_logits = critic_mod.compute_simplex_logits(batch)
                else:
                    vf_logits = critic_mod.compute_simplex_logits(
                        batch, embeddings=fwd_out.get(Columns.EMBEDDINGS)
                    )
                vf_loss = simplex4_cross_entropy_loss(vf_logits, batch[SIMPLEX_TARGETS])
                vf_loss_clipped = vf_loss
                mean_vf_loss = possibly_masked_mean(vf_loss)
                mean_vf_unclipped_loss = mean_vf_loss
                r_draw, c_step = self.module_reward_shaping.get(module_id, (0.0, 0.0))
                w_mod = simplex4_reward_weights(r_draw, c_step, config.gamma, device=vf_logits.device)
                value_fn_out = torch.sum(F.softmax(vf_logits, dim=-1) * w_mod, dim=-1)
            else:
                if SHARED_CRITIC_ID in self.module:
                    value_fn_out = critic_mod.compute_values(batch)
                else:
                    value_fn_out = module.compute_values(
                        batch, embeddings=fwd_out.get(Columns.EMBEDDINGS)
                    )
                vf_loss = torch.pow(value_fn_out - batch[Postprocessing.VALUE_TARGETS], 2.0)
                vf_loss_clipped = torch.clamp(vf_loss, 0, config.vf_clip_param)
                mean_vf_loss = possibly_masked_mean(vf_loss_clipped)
                mean_vf_unclipped_loss = possibly_masked_mean(vf_loss)
        # Ignore the value function -> Set all to 0.0.
        else:
            z = torch.tensor(0.0, device=surrogate_loss.device)
            value_fn_out = mean_vf_unclipped_loss = vf_loss_clipped = mean_vf_loss = z

        mod_warm = self.module_vf_warmup.get(module_id, 0)
        if (self.vf_cold_start > self.cold_start_counter):
            # Compute loss for the critic only
            total_loss = possibly_masked_mean(
                config.vf_loss_coeff * vf_loss_clipped
            )
            self.cold_start_counter += 1
        elif mod_warm > 0:
            total_loss = possibly_masked_mean(
                config.vf_loss_coeff * vf_loss_clipped
            )
            self.module_vf_warmup[module_id] = mod_warm - 1
        else: # Compute loss normally
            total_loss = possibly_masked_mean(
                -surrogate_loss
                + config.vf_loss_coeff * vf_loss_clipped
                - (
                    self.entropy_coeff_schedulers_per_module[module_id].get_current_value()
                    * curr_entropy
                )
            )
            # Add mean_kl_loss (already processed through `possibly_masked_mean`),
            # if necessary.
            if config.use_kl_loss:
                total_loss += self.curr_kl_coeffs_per_module[module_id] * mean_kl_loss

        # Log important loss stats.
        self.metrics.log_dict(
            {
                POLICY_LOSS_KEY: -possibly_masked_mean(surrogate_loss),
                VF_LOSS_KEY: mean_vf_loss,
                LEARNER_RESULTS_VF_LOSS_UNCLIPPED_KEY: mean_vf_unclipped_loss,
                LEARNER_RESULTS_VF_EXPLAINED_VAR_KEY: explained_variance(
                    batch[Postprocessing.VALUE_TARGETS][mask] if Columns.LOSS_MASK in batch else batch[Postprocessing.VALUE_TARGETS],
                    value_fn_out[mask] if Columns.LOSS_MASK in batch else value_fn_out,
                ),
                ENTROPY_KEY: mean_entropy,
                LEARNER_RESULTS_KL_KEY: mean_kl_loss,
            },
            key=module_id,
            window=1,  # <- single items (should not be mean/ema-reduced over time).
        )
        # Return the total loss.
        return total_loss
        
    @override(Learner)
    def after_gradient_based_update(self, *, timesteps): # Handle observation normalization & active-module PPO schedules
        TorchLearner.after_gradient_based_update(self, timesteps=timesteps)
        for module_id in self.module._rl_modules.keys():
            if not self.should_module_be_updated(module_id) or module_id == SHARED_CRITIC_ID:
                continue
            config = self.config.get_config_for_module(module_id)
            new_entropy_coeff = self.entropy_coeff_schedulers_per_module[
                module_id
            ].update(timestep=timesteps.get(NUM_ENV_STEPS_SAMPLED_LIFETIME, 0))
            self.metrics.log_value(
                (module_id, LEARNER_RESULTS_CURR_ENTROPY_COEFF_KEY),
                new_entropy_coeff,
                window=1,
            )
            if (
                config.use_kl_loss
                and (module_id, LEARNER_RESULTS_KL_KEY) in self.metrics
            ):
                kl_loss = convert_to_numpy(
                    self.metrics.peek((module_id, LEARNER_RESULTS_KL_KEY))
                )
                self._update_module_kl_coeff(
                    module_id=module_id,
                    config=config,
                    kl_loss=kl_loss,
                )
        for mid in self.module.keys():
            for m in self.module[mid].modules():
                if isinstance(m, ObsNorm):
                    m.commit() if self.should_module_be_updated(mid) else m.pending.clear()
          
def batch_dict(m_in, s, mb_size):
    ''' Take a dictionary, start position, and batch size, and return a batch. '''
    to_return = {}
    # debug
    for k,v in m_in.items():
      if (type(v) is dict):
        to_return[k] = batch_dict(v, s, mb_size)
      else:
        to_return[k] = m_in[k][s:s+mb_size]
    return to_return

class BatchedGeneralAdvantageEstimation(GeneralAdvantageEstimation):
    """Learner ConnectorV2 piece computing GAE advantages and value targets on episodes.

    This subclass uses the minibatch size specified in the learner config to batch the value computations, preventing OOM errors when working with complex modules and large batch sizes.
    """
    def __init__(self,input_observation_space=None,input_action_space=None,*,gamma,lambda_, batch_size, batch_hooks=None, module_reward_shaping=None, should_module_be_updated=None):
        super().__init__(input_observation_space, input_action_space, gamma=gamma, lambda_=lambda_)
        self.batch_size = batch_size
        self.module_reward_shaping = dict(module_reward_shaping or {})
        self.should_module_be_updated = should_module_be_updated

    @override(ConnectorV2)
    def __call__(
        self,
        *,
        rl_module: MultiRLModule,
        episodes: List[EpisodeType],
        batch: Dict[str, Any],
        **kwargs,
    ):
        with torch.no_grad(): # We're computing advantages (for actor optimization) and targets (goals for vf optimization). I don't think either one needs gradients.
            # Device to place all GAE result tensors (advantages and value targets) on.
            device = None

            # Extract all single-agent episodes.
            sa_episodes_list = list(
                self.single_agent_episode_iterator(episodes, agents_that_stepped_only=False)
            )
            # Perform the value nets' forward passes.
            # TODO (sven): We need to check here in the pipeline already, whether a module
            #  should even be updated or not (which we usually do after(!) the Learner
            #  pipeline). This is an open TODO to move this filter into a connector as well.
            #  For now, we'll just check, whether `mid` is in batch and skip if it isn't.
            def computeValuesForModule(mid, module):
              # For now, we implement our own minibatching; I'm not sure there's a clean 1:1 match with anything already there.
              if mid not in batch:
                  return None
              if self.should_module_be_updated is not None and not self.should_module_be_updated(mid):
                  return None
              critic_mod = rl_module[SHARED_CRITIC_ID] if (SHARED_CRITIC_ID in rl_module) else module
              if not isinstance(critic_mod, ValueFunctionAPI):
                  return None
              use_simplex = getattr(critic_mod, "critic_head", "scalar") == "simplex4"
              values = []
              was_training = critic_mod.training
              critic_mod.eval() # Run the critic deterministically mode when computing values.
              m_in = batch[mid]
              for s in range(0, len(m_in[Columns.REWARDS]), self.batch_size):
                  v_mb = batch_dict(m_in, s, self.batch_size)
                  if use_simplex:
                      values.append(critic_mod.compute_simplex_probs(v_mb))
                  else:
                      values.append(critic_mod.compute_values(v_mb))
              critic_mod.train(was_training)
              if use_simplex:
                  return ("simplex4", torch.cat(values, dim=0))
              return ("scalar", torch.hstack(values))

            vf_preds = rl_module.foreach_module(
                func=lambda mid, module: computeValuesForModule(mid, module),
                return_dict=True,
            )
            to_convert = {}
            # Loop through all modules and perform each one's GAE computation.
            for module_id, pred_entry in vf_preds.items():
                # Skip those outputs of RLModules that are not implementers of
                # `ValueFunctionAPI`.
                if pred_entry is None:
                    continue
                pred_kind, pred_tensor = pred_entry

                module = rl_module[module_id]
                device = pred_tensor.device
                # Convert to numpy for the upcoming GAE computations.
                pred_np = convert_to_numpy(pred_tensor)

                # Collect (single-agent) episode lengths for this particular module.
                episode_lens = [
                    len(e) for e in sa_episodes_list if e.module_id in [None, module_id]
                ]

                raw_rewards = unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.REWARDS]),
                )
                terminateds = unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.TERMINATEDS]),
                )
                truncateds = unpad_data_if_necessary(
                    episode_lens,
                    convert_to_numpy(batch[module_id][Columns.TRUNCATEDS]),
                )
                r_draw, c_step = self.module_reward_shaping.get(module_id, (0.0, 0.0))

                if pred_kind == "simplex4":
                    probs_np = unpad_data_if_necessary(episode_lens, pred_np) if pred_np.ndim == 3 else pred_np
                    ret_probs_np = simplex4_td_lambda(
                        raw_rewards=raw_rewards,
                        terminateds=terminateds,
                        truncateds=truncateds,
                        probs=probs_np,
                        gamma=self.gamma,
                        lambda_=self.lambda_,
                    )
                    w_np = simplex4_reward_weights(r_draw, c_step, self.gamma).numpy()
                    module_vf_preds = probs_np @ w_np
                    module_value_targets = (ret_probs_np @ w_np).astype(np.float32)
                else:
                    # Remove all zero-padding again, if applicable, for the upcoming
                    # GAE computations.
                    module_vf_preds = unpad_data_if_necessary(episode_lens, pred_np)
                    shaped_rewards = raw_rewards
                    if c_step != 0.0 or r_draw != 0.0:
                        shaped_rewards = raw_rewards.astype(np.float32).copy()
                        if c_step != 0.0:
                            shaped_rewards = shaped_rewards - (1.0 - terminateds) * c_step
                        if r_draw != 0.0:
                            is_draw = (terminateds > 0.5) & (np.abs(raw_rewards) < 0.5)
                            shaped_rewards = shaped_rewards + is_draw.astype(np.float32) * r_draw
                    # Compute value targets.
                    module_value_targets = compute_value_targets(
                        values=module_vf_preds,
                        rewards=shaped_rewards,
                        terminateds=terminateds,
                        truncateds=truncateds,
                        gamma=self.gamma,
                        lambda_=self.lambda_,
                    )
                    ret_probs_np = None
                assert module_value_targets.shape[0] == sum(episode_lens)

                module_advantages = module_value_targets - module_vf_preds
                # Standardize advantages over valid (non-phantom) timesteps only so
                # AddOneTsToEpisodesAndTruncate bootstrap slots don't inflate std or bias mean.
                if Columns.LOSS_MASK in batch[module_id]:
                    adv_mask = unpad_data_if_necessary(
                        episode_lens,
                        convert_to_numpy(batch[module_id][Columns.LOSS_MASK]),
                    ).astype(bool)
                else:
                    adv_mask = None
                if adv_mask is not None and adv_mask.any():
                    adv_mean = float(module_advantages[adv_mask].mean())
                    adv_std = max(1e-4, float(module_advantages[adv_mask].std()))
                else:
                    adv_mean = float(module_advantages.mean())
                    adv_std = max(1e-4, float(module_advantages.std()))
                module_advantages = (module_advantages - adv_mean) / adv_std

                # Zero-pad the new computations, if necessary.
                if module.is_stateful():
                    module_advantages = np.stack(
                        split_and_zero_pad_n_episodes(
                            module_advantages,
                            episode_lens=episode_lens,
                            max_seq_len=module.model_config["max_seq_len"],
                        ),
                        axis=0,
                    )
                    module_value_targets = np.stack(
                        split_and_zero_pad_n_episodes(
                            module_value_targets,
                            episode_lens=episode_lens,
                            max_seq_len=module.model_config["max_seq_len"],
                        ),
                        axis=0,
                    )
                    if ret_probs_np is not None:
                        ret_probs_np = np.stack(
                            split_and_zero_pad_n_episodes(
                                ret_probs_np,
                                episode_lens=episode_lens,
                                max_seq_len=module.model_config["max_seq_len"],
                            ),
                            axis=0,
                        )
                batch[module_id][Postprocessing.ADVANTAGES] = module_advantages
                batch[module_id][Postprocessing.VALUE_TARGETS] = module_value_targets
                to_convert[module_id] = {
                    Postprocessing.ADVANTAGES: module_advantages,
                    Postprocessing.VALUE_TARGETS: module_value_targets,
                }
                if ret_probs_np is not None:
                    batch[module_id][SIMPLEX_TARGETS] = ret_probs_np
                    to_convert[module_id][SIMPLEX_TARGETS] = ret_probs_np

            # Convert all GAE results to tensors.
            if to_convert:
                if self._numpy_to_tensor_connector is None:
                    self._numpy_to_tensor_connector = NumpyToTensor(
                        as_learner_connector=True, device=device
                    )
                tensor_results = self._numpy_to_tensor_connector(
                    rl_module=rl_module,
                    batch=to_convert,
                    episodes=episodes,
                )
                # Move converted tensors back to `batch`.
                for mid, module_batch in tensor_results.items():
                    batch[mid].update(module_batch)

            return batch