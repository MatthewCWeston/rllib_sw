import os
import sys
import importlib.util
import json
import torch
import functools
from functools import partial
import numpy as np
from datetime import datetime
from collections import defaultdict

import ray
from ray.rllib.models import ModelCatalog

from ray.rllib.algorithms.ppo.ppo import PPOConfig
from ray.rllib.connectors.env_to_module.flatten_observations import FlattenObservations
from ray.rllib.core import DEFAULT_MODULE_ID
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.tune.registry import register_env

from ray.rllib.utils.test_utils import (
    add_rllib_example_script_args,
    run_rllib_example_script_experiment,
)
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_RETURN_MEAN,
    EPISODE_RETURN_MIN,
    TRAINING_ITERATION_TIMER,
    NUM_ENV_STEPS_SAMPLED_LIFETIME,
)

from classes.attention_encoder import (
    AttentionPPOCatalog,
    DeterministicTorchModule,
    MEAN_POOL,
    MAX_POOL,
    CLS_TOKEN,
    ENTITY_POOL,
)
from classes.shared_critic import SharedCriticModule, SHARED_CRITIC_ID
from classes.scripted_bots import ScriptedBotRLModule, SCRIPTED_BOT_NAMES
from classes.run_tune_training import run_tune_training
from classes.batched_critic_ppo import BatchedCriticPPOLearner
from classes.hash_episode import hash_episode
from callbacks.checkpoint_restore_callback import LoadOnAlgoInitCallback
from callbacks.pfsp_callback import (
    MAIN_MODULE,
    MAIN_MODULE_2,
    MAIN_EXPLOITER,
    EXP_PERSIST,
    EXP_CLASSIC,
    EXP_RESET,
    EXP_LEAGUE,
    APFSP_MODULES,
    LEAGUE_MODULES,
    MAX_OPPONENTS,
    PFSPCallback,
    create_atm_fn,
    get_learning_agent,
)

from environments.SW_1v1_env import SW_1v1_env

# Handle arguments
parser = add_rllib_example_script_args(default_reward=40, default_iters=50)
parser.set_defaults(
    enable_new_api_stack=True,
    num_env_runners=0,
    evaluation_num_env_runners=1,
)
# One-flag preset activating all validated `carbon_sw` improvements
parser.add_argument("--carbon-recipe", action="store_true",
                    help="Enable all validated carbon_sw architectural, PPO, critic, and league improvements")
# Env
parser.add_argument("--env-config", type=json.loads, default={})
# Architecture
parser.add_argument("--attn-dim", type=int, default=128) # Encoder dimensionality
parser.add_argument("--attn-ff-dim", type=int, default=2048) # Feedforward component of attention layers
parser.add_argument("--attn-layers", type=int, default=1) # Number of actor Transformer layers
parser.add_argument("--critic-layers", type=int, default=None) # Optional separate critic depth
parser.add_argument("--critic-ff-dim", type=int, default=None) # Optional separate critic FFN width
parser.add_argument("--pre-ln", action="store_true") # Use Pre-LN Transformer blocks + final LayerNorm
parser.add_argument("--ff-type", type=str, choices=["gelu", "swiglu"], default="gelu")
parser.add_argument("--use-embed-mlp", action="store_true") # 2-layer LN+GELU entity embedders
parser.add_argument("--pool-operation", type=str, choices=[MEAN_POOL, MAX_POOL, CLS_TOKEN, ENTITY_POOL], default=MEAN_POOL)
parser.add_argument("--cross-readout", action="store_true") # Append [h_self*h_opp, h_self-h_opp] to entity readout
parser.add_argument("--residual-head", action="store_true") # Residual LN+LeakyReLU MLP head
parser.add_argument("--ortho-init", action="store_true") # PPO-standard orthogonal initialization
parser.add_argument("--joint-actions", action="store_true") # Joint-24 Categorical action head over MultiDiscrete([2,3,2,2])
parser.add_argument("--dropout", type=float, default=0.1) # Set 0.0 when num-epochs <= 4
parser.add_argument("--activation-fn", type=str, default='relu')
parser.add_argument('--use-layernorm', action='store_true')
parser.add_argument('--fcnet', nargs='+', type=int, default=[256, 256])
parser.add_argument('--obs-norm', action='store_true')
# Hyperparameters
parser.add_argument("--batch-size", type=int, default=32768)
parser.add_argument("--minibatch-size", type=int, default=4096)
parser.add_argument("--critic-batch-size", type=int, default=32768)
parser.add_argument("--num-epochs", type=int, default=None, help="PPO epochs per batch (RLlib defaults to 30 if unset; 2 is optimal)")
parser.add_argument("--lr", type=float, default=None)
parser.add_argument("--exp-lr", type=float, default=None, help="Optional separate LR for exploiters")
parser.add_argument("--lr-min-ratio", type=float, default=None, help="Cosine LR decay floor ratio (e.g. 0.35)")
parser.add_argument("--lr-half-life", type=float) # Legacy exponential decay
parser.add_argument("--adamw", action="store_true") # Use AdamW (eps=1e-5, weight_decay=1e-4)
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--clip-param", type=float, default=None)
parser.add_argument("--vf-clip", type=str, default='40.0')
parser.add_argument("--grad-clip", type=float, default=None)
parser.add_argument("--gamma", type=float, default=None)
parser.add_argument("--lambda_", type=float, default=None)
parser.add_argument("--ent-coef", type=float, default=None)
parser.add_argument("--ent-coef-end", type=float, default=None)
parser.add_argument("--exp-ent-coef", type=float, default=None)
# Checkpoint & warmup
parser.add_argument("--restore-checkpoint", type=os.path.abspath)
parser.add_argument("--vf-cold-start", type=int, default=0)
parser.add_argument("--no-vf-reset", action="store_true")
parser.add_argument("--iters-to-warmup-new", type=int, default=-1)
parser.add_argument("--vf-warmup-on-reset", type=int, default=0, help="Critic-only minibatches on exploiter reset (0 for shared simplex critic)")
# Multi-agent & league
parser.add_argument("--add-v0", action="store_true")
parser.add_argument("--no-load-main", action="store_true")
parser.add_argument("--pfsp", action="store_true")
parser.add_argument("--apfsp", action="store_true")
parser.add_argument("--league", action="store_true", help="Full Multi-Main + 4-Specialist-Exploiter AlphaStar/PSRO league")
parser.add_argument("--anchor-bots", action="store_true", help="Include 3 scripted anchor bots (sniper/rusher/dodger) as forgetting guards")
parser.add_argument("--pfsp-mode", choices=["hybrid", "draw_aware", "legacy_win_only"], default=None)
parser.add_argument("--steps-to-clone", type=int, default=50)
parser.add_argument("--identity-aug", action="store_true")
parser.add_argument("--shared-critic", action="store_true")
parser.add_argument("--vf-symmetry", action="store_true")
parser.add_argument("--simplex-critic", action="store_true", help="Use Shared Pi-Equivariant 4-Simplex Distributional Critic + unified bounded agent ID")
parser.add_argument("--exp-draw-reward", type=float, default=-0.20)
parser.add_argument("--exp-step-cost", type=float, default=2e-4)
parser.add_argument("--opponents-path", type=os.path.abspath)
# Miscellaneous/logging
parser.add_argument("--render-every", type=int, default=0)
parser.add_argument("--elo-eval", action="store_true")
parser.add_argument("--experiment-name", type=str, default="SPACEWAR_multiplayer")
parser.add_argument("--trial-name", type=str, default=datetime.now().strftime("%m_%d_%Y_%H_%M_%S"))
parser.add_argument("--results-path", type=os.path.abspath, default="./results_tmp/")
# Resources
parser.add_argument("--gpus-per-learner", type=float, default=1.0)
parser.add_argument("--cpus-per-env-runner", type=float, default=1.0)
parser.add_argument("--envs-per-env-runner", type=int, default=4)
parser.add_argument("--remote-worker-envs", action='store_true')

args = parser.parse_args()

# Apply validated `carbon_sw` recipe defaults when `--carbon-recipe` is requested
if args.carbon_recipe:
    args.pre_ln = True
    args.ff_type = "swiglu"
    args.use_embed_mlp = True
    args.pool_operation = ENTITY_POOL
    args.cross_readout = True
    args.residual_head = True
    args.ortho_init = True
    args.joint_actions = True
    args.obs_norm = False
    args.dropout = 0.0
    args.use_layernorm = True
    args.activation_fn = "leakyrelu"
    args.attn_dim = 128
    args.attn_layers = 2
    args.attn_ff_dim = 512
    args.critic_layers = args.critic_layers or 2
    args.critic_ff_dim = args.critic_ff_dim or 384
    args.adamw = True
    args.num_epochs = args.num_epochs if args.num_epochs is not None else 2
    args.gamma = args.gamma if args.gamma is not None else 0.998
    # Retain master's lambda=0.80: controlled TPU ablations showed lambda=0.80 ties 0.95 on scalar
    # dual_concat critics and gains +82 Elo (raising EV 0.58->0.85) on simplex4_sym cross-entropy TD(lambda).
    args.lambda_ = args.lambda_ if args.lambda_ is not None else 0.80
    args.grad_clip = args.grad_clip if args.grad_clip is not None else 0.5
    args.identity_aug = True
    args.shared_critic = True
    args.vf_symmetry = True
    args.simplex_critic = True
    args.pfsp_mode = args.pfsp_mode or "hybrid"
    if args.league:
        args.lr = args.lr if args.lr is not None else 6e-5
        args.exp_lr = args.exp_lr if args.exp_lr is not None else 1.2e-4
        args.lr_min_ratio = args.lr_min_ratio if args.lr_min_ratio is not None else 0.35
        args.clip_param = args.clip_param if args.clip_param is not None else 0.15
        args.ent_coef = args.ent_coef if args.ent_coef is not None else 0.0008
        args.ent_coef_end = args.ent_coef_end if args.ent_coef_end is not None else 0.00035
        args.exp_ent_coef = args.exp_ent_coef if args.exp_ent_coef is not None else 0.0007
    else:
        args.pfsp = True
        args.lr = args.lr if args.lr is not None else 3e-4
        args.lr_min_ratio = args.lr_min_ratio if args.lr_min_ratio is not None else 0.15
        args.clip_param = args.clip_param if args.clip_param is not None else 0.2
        args.ent_coef = args.ent_coef if args.ent_coef is not None else 0.004
        args.ent_coef_end = args.ent_coef_end if args.ent_coef_end is not None else 0.0008
    # Recommended env_config fixes for Classic post-ammo survival, asymmetric resources, & terminal draws
    args.env_config.setdefault("speed", 5.0)
    args.env_config.setdefault("ep_length", 4096)
    args.env_config.setdefault("aug_obs", True)
    args.env_config.setdefault("physics_obs", True)
    args.env_config.setdefault("stochastic_hspace", True)
    args.env_config.setdefault("random_orbit_prob", 0.60)
    args.env_config.setdefault("asymmetric_res_prob", 0.15)
    args.env_config.setdefault("allow_early_ammo_trunc", "random_orbit_only")
    args.env_config.setdefault("terminate_on_draw", True)
else:
    # Preserve exact legacy defaults when --carbon-recipe is not set
    args.lr = args.lr if args.lr is not None else 1e-6
    args.gamma = args.gamma if args.gamma is not None else 0.999
    args.lambda_ = args.lambda_ if args.lambda_ is not None else 0.8
    args.grad_clip = args.grad_clip if args.grad_clip is not None else 100.0
    args.clip_param = args.clip_param if args.clip_param is not None else 0.3
    args.ent_coef = args.ent_coef if args.ent_coef is not None else 0.0
    args.pfsp_mode = args.pfsp_mode or "legacy_win_only"

target_env = SW_1v1_env
register_env("env", lambda cfg: target_env(cfg))

callbacks = []
total_train_steps = int(args.stop_iters) * int(args.batch_size)

# Per-module entropy schedules, LRs, and reward shaping (pure zero-sum Mains; shaped Exploiters only)
module_ent_coeffs = {}
module_lrs = {}
module_reward_shaping = {}

if args.ent_coef_end is not None and args.ent_coef_end != args.ent_coef:
    main_ent_sched = [[0, float(args.ent_coef)], [max(total_train_steps, 1), float(args.ent_coef_end)]]
else:
    main_ent_sched = float(args.ent_coef)

if args.league:
    learning_modules = list(LEAGUE_MODULES)
    for m in (MAIN_MODULE, MAIN_MODULE_2):
        module_ent_coeffs[m] = main_ent_sched
        module_reward_shaping[m] = (0.0, 0.0)
    module_reward_shaping[EXP_PERSIST] = (args.exp_draw_reward, args.exp_step_cost)
    module_reward_shaping[EXP_CLASSIC] = (-0.15, 1.5e-4)
    module_reward_shaping[EXP_RESET] = (0.0, 0.0)
    module_reward_shaping[EXP_LEAGUE] = (-0.10, 1e-4)
    for em in (EXP_PERSIST, EXP_CLASSIC, EXP_RESET, EXP_LEAGUE):
        if args.exp_lr is not None:
            module_lrs[em] = float(args.exp_lr)
        if args.exp_ent_coef is not None:
            module_ent_coeffs[em] = float(args.exp_ent_coef)
elif args.apfsp:
    learning_modules = list(APFSP_MODULES)
    module_ent_coeffs[MAIN_MODULE] = main_ent_sched
    module_reward_shaping[MAIN_MODULE] = (0.0, 0.0)
    module_reward_shaping[MAIN_EXPLOITER] = (args.exp_draw_reward if args.simplex_critic else 0.0,
                                             args.exp_step_cost if args.simplex_critic else 0.0)
    if args.exp_lr is not None:
        module_lrs[MAIN_EXPLOITER] = float(args.exp_lr)
    if args.exp_ent_coef is not None:
        module_ent_coeffs[MAIN_EXPLOITER] = float(args.exp_ent_coef)
else:
    learning_modules = [MAIN_MODULE]
    module_ent_coeffs[MAIN_MODULE] = main_ent_sched
    module_reward_shaping[MAIN_MODULE] = (0.0, 0.0)

if args.shared_critic and args.simplex_critic:
    module_lrs[SHARED_CRITIC_ID] = max(float(args.lr) * 1.5, 6e-5)

train_kwargs = dict(
    train_batch_size=args.batch_size,
    minibatch_size=args.minibatch_size,
    gamma=args.gamma,
    lr=args.lr,
    clip_param=args.clip_param,
    vf_clip_param=float(args.vf_clip),
    entropy_coeff=main_ent_sched,
    use_kl_loss=False,
    lambda_=args.lambda_,
    learner_class=BatchedCriticPPOLearner,
    learner_config_dict={
        'critic_batch_size': args.critic_batch_size,
        'vf_cold_start': args.vf_cold_start,
        'use_adamw': args.adamw,
        'weight_decay': args.weight_decay,
        'adam_eps': 1e-5,
        'lr_min_ratio': args.lr_min_ratio,
        'lr_decay_steps': total_train_steps,
        'module_lrs': module_lrs,
        'module_ent_coeffs': module_ent_coeffs,
        'module_reward_shaping': module_reward_shaping,
    },
    grad_clip=args.grad_clip,
    grad_clip_by="global_norm",
)
if args.num_epochs is not None:
    train_kwargs["num_epochs"] = args.num_epochs

config = (
    PPOConfig()
    .environment(
        env="env",
        env_config=args.env_config,
    )
    .training(**train_kwargs)
    .learners(
        num_gpus_per_learner=args.gpus_per_learner,
    )
    .env_runners(
        num_cpus_per_env_runner=args.cpus_per_env_runner,
        num_gpus_per_env_runner=0 if args.num_env_runners == 0 else max(0.0, (torch.cuda.device_count() - args.gpus_per_learner) / args.num_env_runners),
        num_envs_per_env_runner=args.envs_per_env_runner,
        num_env_runners=args.num_env_runners,
        remote_worker_envs=args.remote_worker_envs,
    )
)

env = target_env(args.env_config)
agent_id = env.agents[0]
obs_space = env.observation_spaces[agent_id]
act_space = env.action_spaces[agent_id]

specs = {}
modules = list(learning_modules)

opponents = []
if args.opponents_path is not None:
    opponents = [f for f in os.listdir(args.opponents_path) if os.path.isdir(os.path.join(args.opponents_path, f))]
    print(f"Loading opponents: {args.opponents_path}; {opponents}")
    for o in opponents:
        callbacks.append(partial(
            LoadOnAlgoInitCallback,
            ckpt_path=os.path.join(args.opponents_path, o),
            module_name=MAIN_MODULE,
            dest_module_names=[o],
        ))

anchor_bots = list(SCRIPTED_BOT_NAMES) if args.anchor_bots else []

if args.add_v0:
    v0_name = f'{MAIN_MODULE}_v001'
    modules.append(v0_name)
    def atm_fn(agent_id, episode, **kwargs):
        if agent_id == 0:
            return MAIN_MODULE
        eid = hash_episode(episode)
        o_list = opponents + [v0_name]
        return o_list[eid % len(o_list)]
else:
    def atm_fn(agent_id, episode, **kwargs):
        return MAIN_MODULE

lrelu_override = args.activation_fn == "leakyrelu"
base_model_config = {
    "attention_emb_dim": args.attn_dim,
    "attn_ff_dim": args.attn_ff_dim,
    "attn_layers": args.attn_layers,
    "critic_layers": args.critic_layers,
    "critic_ff_dim": args.critic_ff_dim,
    "pre_ln": args.pre_ln,
    "ff_type": args.ff_type,
    "use_embed_mlp": args.use_embed_mlp,
    "pool_operation": args.pool_operation,
    "cross_readout": args.cross_readout,
    "residual_head": args.residual_head,
    "ortho_init": args.ortho_init,
    "joint_actions": args.joint_actions,
    "head_fcnet_hiddens": tuple(args.fcnet),
    "head_fcnet_activation": "relu" if lrelu_override else args.activation_fn,
    "override_activation_fn": lrelu_override,
    "vf_share_layers": False,
    "head_fcnet_use_layernorm": args.use_layernorm,
    "full_transformer": False,
    "recursive": False,
    "dropout": args.dropout,
    "normalize_observations": args.obs_norm,
    "shared_critic": args.shared_critic,
    "critic_head": "simplex4" if args.simplex_critic else "scalar",
    "unified_agent_id": args.simplex_critic,
    "use_opp_ego": args.simplex_critic or args.vf_symmetry,
}

for a in modules + opponents:
    specs[a] = RLModuleSpec(
        catalog_class=AttentionPPOCatalog,
        module_class=DeterministicTorchModule,
        action_space=act_space,
        model_config=dict(base_model_config),
    )

for bot_name in anchor_bots:
    specs[bot_name] = RLModuleSpec(
        module_class=ScriptedBotRLModule,
        observation_space=obs_space,
        action_space=act_space,
        model_config={
            "bot_kind": bot_name.replace("bot_", ""),
            "joint_actions": args.joint_actions,
        },
    )

if args.restore_checkpoint:
    print(f"Restoring checkpoint: {args.restore_checkpoint}")
    dest_modules = modules.copy()
    if args.no_load_main and MAIN_MODULE in dest_modules:
        dest_modules.remove(MAIN_MODULE)
    if args.shared_critic:
        dest_modules.append(SHARED_CRITIC_ID)
    callbacks.append(partial(
        LoadOnAlgoInitCallback,
        ckpt_path=args.restore_checkpoint,
        module_name=MAIN_MODULE,
        dest_module_names=dest_modules,
        vf_cold_start=args.vf_cold_start and not args.no_vf_reset,
        iters_to_warmup_new=args.iters_to_warmup_new,
    ))

module_name_to_id = None
if args.identity_aug or args.shared_critic or args.simplex_critic:
    from callbacks.augment_critic_with_id import AugmentCriticWithOpponentID
    _fixed_ids = {
        MAIN_MODULE: 0, MAIN_MODULE_2: 1,
        EXP_PERSIST: 2, EXP_CLASSIC: 3, EXP_RESET: 4, EXP_LEAGUE: 5, MAIN_EXPLOITER: 6,
        "bot_sniper": 7, "bot_rusher": 8, "bot_dodger": 9,
    }
    _snap_base_offsets = {
        MAIN_MODULE: 0, MAIN_MODULE_2: 40,
        EXP_PERSIST: 80, EXP_CLASSIC: 105, EXP_RESET: 130, EXP_LEAGUE: 155, MAIN_EXPLOITER: 170,
    }

    def module_name_to_id(mname):
        if mname in _fixed_ids:
            return _fixed_ids[mname]
        if mname in opponents:
            return 10 + opponents.index(mname)
        if "_v" in mname:
            base, ver_str = mname.rsplit("_v", 1)
            ver = int(ver_str)
            off = _snap_base_offsets.get(base, 175)
            return min(MAX_OPPONENTS - 1, 10 + len(opponents) + off + (ver - 1))
        return abs(hash(mname)) % MAX_OPPONENTS

    print("Adding privileged critic augmentation (agent IDs + episode time + opponent obs)")
    aug = AugmentCriticWithOpponentID(
        max_opponents=MAX_OPPONENTS,
        module_name_to_id=module_name_to_id,
        shared_critic=args.shared_critic,
        vf_symmetry=args.vf_symmetry,
        pair_opp_obs=(args.vf_symmetry or args.simplex_critic),
        add_time_frac=True,
        env_speed=float(args.env_config.get("speed", 5.0)),
        ep_length=float(args.env_config.get("ep_length", 4096.0)),
    )
    config.env_runners(env_to_module_connector=lambda env, spaces, device: [aug])
    if args.shared_critic:
        specs[SHARED_CRITIC_ID] = RLModuleSpec(
            catalog_class=AttentionPPOCatalog,
            module_class=SharedCriticModule,
            observation_space=aug.recompute_output_observation_space(env.observation_spaces, None)[agent_id],
            action_space=act_space,
            model_config={**base_model_config, "vf_symmetry": args.vf_symmetry},
            learner_only=True,
        )

use_league_callback = args.pfsp or args.apfsp or args.league
if args.elo_eval:
    from callbacks.elo_eval import elo_eval_fn
    assert not use_league_callback
    checkpoint_path = os.path.join(args.results_path, args.experiment_name, args.trial_name)
    config.evaluation(
        evaluation_parallel_to_training=True,
        evaluation_num_env_runners=args.evaluation_num_env_runners,
        custom_evaluation_function=partial(elo_eval_fn, checkpoint_dir=checkpoint_path, main_agent_name=MAIN_MODULE),
        evaluation_interval=1,
        evaluation_duration=args.evaluation_duration,
    )
elif use_league_callback:
    initial_league = modules + opponents + anchor_bots
    callbacks.append(partial(
        PFSPCallback,
        league_initial=initial_league,
        module_name_to_id=module_name_to_id,
        clone_every=args.steps_to_clone,
        id_aug=(args.identity_aug or args.shared_critic or args.simplex_critic),
        warmup=max(0, args.iters_to_warmup_new),
        learning_modules=learning_modules,
        pfsp_mode=args.pfsp_mode,
        vf_warmup_on_reset=0 if (args.shared_critic and args.simplex_critic) else args.vf_warmup_on_reset,
    ))
    atm_fn = create_atm_fn(
        initial_league, None, [],
        learning_modules=learning_modules,
        pfsp_mode=args.pfsp_mode,
    )
    if args.apfsp or args.league:
        from callbacks.strip_teacher_episodes import FilterTeacherCallback
        callbacks.append(partial(
            FilterTeacherCallback,
            policies_to_train=learning_modules,
            get_learning_agent=get_learning_agent,
        ))

config.multi_agent(
    policies=modules + opponents + anchor_bots + ([SHARED_CRITIC_ID] if args.shared_critic else []),
    policy_mapping_fn=atm_fn,
    policies_to_train=learning_modules + ([SHARED_CRITIC_ID] if args.shared_critic else []),
)

if args.lr_half_life:
    lr_factor = np.e ** (np.log(0.5) / args.lr_half_life)
    print(f"lr factor (exponential) = {lr_factor}")
    config.experimental(
        _torch_lr_scheduler_classes=[
            functools.partial(torch.optim.lr_scheduler.ExponentialLR, gamma=lr_factor)
        ]
    )

if args.render_every > 0:
    from callbacks.render_callback import RenderCallback
    callbacks.append(partial(RenderCallback, render_every=args.render_every))

config.rl_module(rl_module_spec=MultiRLModuleSpec(rl_module_specs=specs))
config.callbacks(callbacks)

run_tune_training(config, args, stop={TRAINING_ITERATION_TIMER: args.stop_iters})
