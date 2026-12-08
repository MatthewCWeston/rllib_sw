import os
import sys
import zlib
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
# Env 
parser.add_argument("--env-config", type=json.loads, default={})
# Architecture should match that of the base agent
parser.add_argument("--attn-dim", type=int, default=128) # Encoder dimensionality
parser.add_argument("--attn-ff-dim", type=int, default=2048) # Feedforward component of attention layers
parser.add_argument("--dropout", type=float, default=0.1) # In theory, this shouldn't help. In practice, it helps.
parser.add_argument("--activation-fn", type=str, default='relu') # Activation function for the network head.
parser.add_argument('--use-layernorm', action='store_true') # Use the norm
parser.add_argument('--fcnet', nargs='+', type=int, default=[256,256]) # Head architecture
parser.add_argument('--obs-norm', action='store_true')
# Hyperparameters
parser.add_argument("--batch-size", type=int, default=32768)
parser.add_argument("--minibatch-size", type=int, default=4096)
parser.add_argument("--critic-batch-size", type=int, default=32768)
parser.add_argument("--lr", type=float, default=1e-6) 
parser.add_argument("--lr-half-life", type=float) # Train iterations for LR to halve, for exponential decay
parser.add_argument("--vf-clip", type=str, default='40.0')
parser.add_argument("--grad-clip", type=float, default=100.0)
parser.add_argument("--gamma", type=float, default=.999) # Reward discount over time
parser.add_argument("--lambda_", type=float, default=0.8) # Bootstrapping ratio (lower=more bootstrapped)
# We'll need to load in a checkpoint, and it might be beneficial to cold-start the value function
parser.add_argument("--restore-checkpoint", type=os.path.abspath)
parser.add_argument("--vf-cold-start", type=int, default=0) # Don't restore value function weights
parser.add_argument("--no-vf-reset", action="store_true")   # Freeze the actor, but don't discard critic
parser.add_argument("--iters-to-warmup-new", type=int, default=-1)
# Multiple agents?
parser.add_argument("--add-v0", action="store_true") # Add a v_zero agent, to train against a static opponent
parser.add_argument("--no-load-main", action="store_true") # When loading, don't restore the learning module.
parser.add_argument("--pfsp", action="store_true") # If set, use PFSP instead of SP
parser.add_argument("--apfsp", action="store_true") # If set, use PFSP with a main exploiter
parser.add_argument("--steps-to-clone", type=int, default=50) # Clone PFSP agent every K iterations
parser.add_argument("--identity-aug", action="store_true") # Augment the critic with the opposing agent's identity
parser.add_argument("--shared-critic", action="store_true") # All learning agents use same critic
parser.add_argument("--vf-symmetry", action="store_true") # Adds a prior: V(o) and V(o_opp) sum to zero.
parser.add_argument("--opponents-path", type=os.path.abspath) # Folder containing a directory of checkpoints
# Miscellaneous/logging
parser.add_argument("--render-every", type=int, default=0) # Every X iterations, record a video
parser.add_argument("--elo-eval", action="store_true")
parser.add_argument("--experiment-name", type=str, default="SPACEWAR_multiplayer")
parser.add_argument("--trial-name", type=str, default=datetime.now().strftime("%m_%d_%Y_%H_%M_%S"))
parser.add_argument("--results-path", type=os.path.abspath, default="./results_tmp/")
# Resources
parser.add_argument("--gpus-per-learner", type=float, default=1.0) # Remainder will be given to env runners
parser.add_argument("--cpus-per-env-runner", type=float, default=1.0)
parser.add_argument("--envs-per-env-runner", type=int, default=4)
parser.add_argument("--remote-worker-envs", action='store_true')
# Optional carbon_sw improvements (opt-in individually or together via --carbon-recipe)
parser.add_argument("--carbon-recipe", action="store_true", help="Enable all validated carbon_sw improvements")
parser.add_argument("--attn-layers", type=int, default=1)
parser.add_argument("--critic-layers", type=int, default=None)
parser.add_argument("--critic-ff-dim", type=int, default=None)
parser.add_argument("--pre-ln", action="store_true")
parser.add_argument("--ff-type", type=str, choices=["gelu", "swiglu"], default="gelu")
parser.add_argument("--use-embed-mlp", action="store_true")
parser.add_argument("--pool-operation", type=str, choices=[MEAN_POOL, MAX_POOL, CLS_TOKEN, ENTITY_POOL], default=MEAN_POOL)
parser.add_argument("--cross-readout", action="store_true")
parser.add_argument("--residual-head", action="store_true")
parser.add_argument("--ortho-init", action="store_true")
parser.add_argument("--joint-actions", action="store_true")
parser.add_argument("--num-epochs", type=int, default=None, help="PPO epochs per batch (RLlib defaults to 30; 2 in --carbon-recipe)")
parser.add_argument("--exp-lr", type=float, default=None, help="Optional separate LR for exploiters")
parser.add_argument("--lr-min-ratio", type=float, default=None, help="Cosine LR decay floor ratio (e.g. 0.35)")
parser.add_argument("--adamw", action="store_true")
parser.add_argument("--weight-decay", type=float, default=1e-4)
parser.add_argument("--clip-param", type=float, default=0.3)
parser.add_argument("--ent-coef", type=float, default=0.0)
parser.add_argument("--ent-coef-end", type=float, default=None)
parser.add_argument("--exp-ent-coef", type=float, default=None)
parser.add_argument("--vf-warmup-on-reset", type=int, default=0)
parser.add_argument("--league", action="store_true", help="Full Multi-Main + 4-Specialist-Exploiter league")
parser.add_argument("--anchor-bots", action="store_true", help="Include scripted anchor bots (sniper/rusher/dodger)")
parser.add_argument("--pfsp-mode", choices=["hybrid", "draw_aware", "legacy_win_only"], default="legacy_win_only")
parser.add_argument("--critic-time-frac", action="store_true", help="Augment critic with episode time-fraction features")
parser.add_argument("--simplex-critic", action="store_true", help="Shared Pi-equivariant 4-simplex critic + unified agent ID")
parser.add_argument("--exp-draw-reward", type=float, default=-0.20)
parser.add_argument("--exp-step-cost", type=float, default=2e-4)

args = parser.parse_args()

# Apply validated carbon_sw defaults under --carbon-recipe while respecting explicit CLI overrides
if args.carbon_recipe:
    _cli = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
    def _set_default(attr, flag, val):
        if flag not in _cli:
            setattr(args, attr, val)

    args.pre_ln = True
    _set_default("ff_type", "--ff-type", "swiglu")
    args.use_embed_mlp = True
    _set_default("pool_operation", "--pool-operation", ENTITY_POOL)
    args.cross_readout = True
    args.residual_head = True
    args.ortho_init = True
    args.joint_actions = True
    _set_default("dropout", "--dropout", 0.0)
    args.use_layernorm = True
    _set_default("activation_fn", "--activation-fn", "leakyrelu")
    _set_default("attn_dim", "--attn-dim", 128)
    _set_default("attn_layers", "--attn-layers", 2)
    _set_default("attn_ff_dim", "--attn-ff-dim", 512)
    _set_default("critic_layers", "--critic-layers", 2)
    _set_default("critic_ff_dim", "--critic-ff-dim", 384)
    args.adamw = True
    _set_default("num_epochs", "--num-epochs", 2)
    _set_default("gamma", "--gamma", 0.998)
    _set_default("lambda_", "--lambda_", 0.80)
    _set_default("grad_clip", "--grad-clip", 0.5)
    args.identity_aug = True
    args.critic_time_frac = True
    args.shared_critic = True
    args.vf_symmetry = True
    args.simplex_critic = True
    _set_default("pfsp_mode", "--pfsp-mode", "hybrid")
    if args.league:
        _set_default("lr", "--lr", 6e-5)
        _set_default("exp_lr", "--exp-lr", 1.2e-4)
        _set_default("lr_min_ratio", "--lr-min-ratio", 0.35)
        _set_default("clip_param", "--clip-param", 0.15)
        _set_default("ent_coef", "--ent-coef", 0.0008)
        _set_default("ent_coef_end", "--ent-coef-end", 0.00035)
        _set_default("exp_ent_coef", "--exp-ent-coef", 0.0007)
    else:
        args.pfsp = True
        _set_default("lr", "--lr", 3e-4)
        _set_default("lr_min_ratio", "--lr-min-ratio", 0.15)
        _set_default("clip_param", "--clip-param", 0.2)
        _set_default("ent_coef", "--ent-coef", 0.004)
        _set_default("ent_coef_end", "--ent-coef-end", 0.0008)
    args.env_config.setdefault("speed", 5.0)
    args.env_config.setdefault("ep_length", 4096)
    args.env_config.setdefault("aug_obs", True)
    args.env_config.setdefault("physics_obs", True)
    args.env_config.setdefault("compact_missile_buffer", True)
    args.env_config.setdefault("stochastic_hspace", True)
    args.env_config.setdefault("random_orbit_prob", 0.60)
    args.env_config.setdefault("asymmetric_res_prob", 0.15)
    args.env_config.setdefault("allow_early_ammo_trunc", "random_orbit_only")
    args.env_config.setdefault("terminate_on_draw", True)
elif args.simplex_critic:
    args.critic_time_frac = True

target_env = SW_1v1_env
register_env("env", lambda cfg: target_env(cfg))
# Configure run
callbacks = []
total_train_steps = int(args.stop_iters) * int(args.batch_size)

module_ent_coeffs, module_lrs, module_reward_shaping = {}, {}, {}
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
    if args.simplex_critic:
        module_reward_shaping[MAIN_EXPLOITER] = (args.exp_draw_reward, args.exp_step_cost)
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
    use_kl_loss=False,  # From hyperparameter search
    lambda_=args.lambda_,
    learner_class=BatchedCriticPPOLearner,
    learner_config_dict={
        'critic_batch_size': args.critic_batch_size, # Just to avoid OOM; not a hyperparameter
        'vf_cold_start': args.vf_cold_start, # Pre-train the value function for K minibatches
        'use_adamw': args.adamw,
        'weight_decay': args.weight_decay,
        'adam_eps': 1e-5,
        'lr_min_ratio': args.lr_min_ratio,
        'lr_decay_steps': total_train_steps,
        'module_lrs': module_lrs,
        'module_ent_coeffs': module_ent_coeffs,
        'module_reward_shaping': module_reward_shaping,
    },
    grad_clip=args.grad_clip if hasattr(args, 'grad_clip') else None,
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
        num_gpus_per_env_runner=0 if args.num_env_runners==0 else max(0.0, (torch.cuda.device_count() - args.gpus_per_learner) / args.num_env_runners),
        num_envs_per_env_runner=args.envs_per_env_runner,
        num_env_runners=args.num_env_runners,
        remote_worker_envs=args.remote_worker_envs,
    )
)
# Handle envs in MA format
env = target_env(args.env_config) # sample
agent_id = env.agents[0]
obs_space = env.observation_spaces[agent_id]
act_space = env.action_spaces[agent_id]

# Architecture
specs = {}
modules = list(learning_modules)

# Load initial opponents from a folder
opponents = []
if (args.opponents_path is not None):
    from classes.scripted_bots import SCRIPTED_BOT_PREFIX
    opponents = sorted(
        f for f in os.listdir(args.opponents_path)
        if os.path.isdir(os.path.join(args.opponents_path, f))
        and f not in ("wandb", SHARED_CRITIC_ID)
        and not f.startswith(SCRIPTED_BOT_PREFIX)
    )
    print(f"Loading opponents: {args.opponents_path}; {opponents}")
    for o in opponents:
        callbacks.append(partial(
            LoadOnAlgoInitCallback,
            ckpt_path=os.path.join(args.opponents_path, o),
            module_name=MAIN_MODULE,
            dest_module_names=[o],
        ))

anchor_bots = list(SCRIPTED_BOT_NAMES) if args.anchor_bots else []

if (args.add_v0):
    v0_name = f'{MAIN_MODULE}_v001'
    modules.append(v0_name)
    def atm_fn(agent_id, episode, **kwargs):
        if (agent_id==0):
            return MAIN_MODULE
        else:
            eid = hash_episode(episode)
            o_list = opponents + [v0_name]
            return o_list[eid%len(o_list)]
else:
    def atm_fn(agent_id, episode, **kwargs):
        return MAIN_MODULE

lrelu_override = args.activation_fn=="leakyrelu"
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
    "use_opp_ego": args.simplex_critic,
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
        action_space=act_space,
        model_config={"bot_kind": bot_name.replace("bot_", "")},
    )

# Load policy if applicable.
if (args.restore_checkpoint):
    print(f"Restoring checkpoint: {args.restore_checkpoint}")
    dest_modules = modules.copy()
    if args.no_load_main and MAIN_MODULE in dest_modules:
        dest_modules.remove(MAIN_MODULE)
    shared_ckpt_dir = os.path.join(
        args.restore_checkpoint, "learner_group", "learner", "rl_module", SHARED_CRITIC_ID
    )
    if args.shared_critic and os.path.isdir(shared_ckpt_dir):
        callbacks.append(partial(
            LoadOnAlgoInitCallback,
            ckpt_path=args.restore_checkpoint,
            module_name=SHARED_CRITIC_ID,
            dest_module_names=[SHARED_CRITIC_ID],
            vf_cold_start=args.vf_cold_start and not args.no_vf_reset,
            iters_to_warmup_new=args.iters_to_warmup_new,
        ))
    elif args.shared_critic and not args.simplex_critic:
        dest_modules.append(SHARED_CRITIC_ID) # Legacy master: load base agent's critic into shared_critic
    elif args.shared_critic:
        print(f"No {SHARED_CRITIC_ID} folder in checkpoint; initializing shared simplex4 critic from scratch.")
    if dest_modules:
        callbacks.append(partial(
            LoadOnAlgoInitCallback,
            ckpt_path=args.restore_checkpoint,
            module_name=MAIN_MODULE,
            dest_module_names=dest_modules, # Restore weights into all learning agents
            vf_cold_start=args.vf_cold_start and not args.no_vf_reset,
            iters_to_warmup_new=args.iters_to_warmup_new,
        ))

initial_league = modules + opponents + anchor_bots
module_name_to_id = None
if (args.identity_aug or args.shared_critic or args.simplex_critic): # Add a unique identity value to the critic's observations.
    from callbacks.augment_critic_with_id import AugmentCriticWithOpponentID
    _initial_ids = {m: i for i, m in enumerate(initial_league)}
    def module_name_to_id(mname):
        if mname in _initial_ids:
            return _initial_ids[mname]
        if "_s" in mname:
            suffix = mname.rsplit("_s", 1)[1]
            if suffix.isdigit():
                return int(suffix) % MAX_OPPONENTS
        return zlib.crc32(mname.encode("utf-8")) % MAX_OPPONENTS
    print("Adding identity augmentation")
    aug = AugmentCriticWithOpponentID(
        max_opponents=MAX_OPPONENTS,
        module_name_to_id=module_name_to_id,
        shared_critic=args.shared_critic,
        vf_symmetry=args.vf_symmetry,
        pair_opp_obs=(args.vf_symmetry or args.simplex_critic),
        add_time_frac=args.critic_time_frac,
        env_speed=float(env.repeats * env.speed),
        ep_length=float(env.maxTime),
    )
    config.env_runners(env_to_module_connector=lambda env, spaces, device: [aug],)
    if (args.shared_critic): # RLlib wants us to explicitly specify learner-only modules' obs spaces
        specs[SHARED_CRITIC_ID] = RLModuleSpec(
            catalog_class=AttentionPPOCatalog,
            module_class=SharedCriticModule,
            observation_space=aug.recompute_output_observation_space(env.observation_spaces, None)[agent_id],
            action_space=act_space,
            model_config={**base_model_config, "vf_symmetry": args.vf_symmetry},
            learner_only=True,
        )

# Evaluate under a fixed config demonstrating the hardest conditions
use_league_callback = args.pfsp or args.apfsp or args.league
if (args.elo_eval): 
    from callbacks.elo_eval import elo_eval_fn
    assert not use_league_callback # PFSP uses BT instead
    checkpoint_path = os.path.join(args.results_path, args.experiment_name, args.trial_name)
    print(f"Using ELO evaluation: {checkpoint_path}")
    config.evaluation(
        evaluation_parallel_to_training=True,
        evaluation_num_env_runners=args.evaluation_num_env_runners,
        custom_evaluation_function=partial(elo_eval_fn, checkpoint_dir=checkpoint_path, main_agent_name=MAIN_MODULE),
        evaluation_interval=1,  # How often to evaluate while training
        evaluation_duration=args.evaluation_duration, # Episodes to evaluate (can be 'auto' when parallel)
    )
elif use_league_callback:
    callbacks.append(partial(PFSPCallback,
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
    if use_league_callback:
        from callbacks.strip_teacher_episodes import FilterTeacherCallback
        callbacks.append(partial(FilterTeacherCallback,
            policies_to_train=learning_modules,
            get_learning_agent=get_learning_agent,
        ))

config.multi_agent(
    policies=initial_league + ([SHARED_CRITIC_ID] if args.shared_critic else []),
    policy_mapping_fn=atm_fn,
    # Only the learned policy should be trained.
    policies_to_train=learning_modules + ([SHARED_CRITIC_ID] if args.shared_critic else []),
)

# Learning rate decay
if (args.lr_half_life): # Default to exponential lr decay
    lr_factor = np.e ** (np.log(0.5)/args.lr_half_life)
    print(f"lr factor (exponential) = {lr_factor}")
    config.experimental(
        # Takes a list of learning rate schedulers to be applied in sequence.
        _torch_lr_scheduler_classes=[
            functools.partial(
                torch.optim.lr_scheduler.ExponentialLR, gamma=lr_factor
            )
        ]
    )

# Record matches every K epochs
if (args.render_every > 0):
    from callbacks.render_callback import RenderCallback
    callbacks.append(partial(
            RenderCallback,
            render_every=args.render_every
        ))

# Add spec
config.rl_module(
    rl_module_spec=MultiRLModuleSpec(
        rl_module_specs=specs
    ),
)
# Add callbacks
config.callbacks(callbacks)
    
''' Test it out with this train loop
algo = config.build_algo()
num_iters = args.stop_iters

for i in range(num_iters):
  results = algo.train()
  if ENV_RUNNER_RESULTS in results:
      mean_return = results[ENV_RUNNER_RESULTS]['agent_episode_returns_mean']
      vf_loss = results['learners'][MAIN_MODULE]['vf_loss']
      mean_return = [(k, f'{v:.2f}') for k, v in mean_return.items()]
      print(f"iter={i+1} VF loss={vf_loss:.2f} R={mean_return}")
'''

# Run the experiment.
run_tune_training(config,args,stop={TRAINING_ITERATION_TIMER: args.stop_iters,}) #'''