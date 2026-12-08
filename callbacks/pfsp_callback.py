from collections import defaultdict
from typing import Any, List, Dict, Optional
import copy
import numpy as np
import torch

from ray.rllib.callbacks.callbacks import RLlibCallback
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.rl_module.multi_rl_module import MultiRLModuleSpec
from ray.rllib.utils.metrics import ENV_RUNNER_RESULTS
from ray.rllib.core import (
    COMPONENT_RL_MODULE,
    COMPONENT_LEARNER,
)

from agent_comparison.BradleyTerry_rllib import compute_nash_meta, get_BT_skill
from agent_comparison.print_score_table import print_score_table
from classes.shared_critic import SHARED_CRITIC_ID, init_critic_id_row
from classes.scripted_bots import SCRIPTED_BOT_PREFIX
from classes.hash_episode import hash_episode

MAIN_MODULE = 'my_policy'
MAIN_MODULE_2 = 'my_policy_2'
MAIN_EXPLOITER = 'main_exploiter'
EXP_PERSIST = 'exp_persist'
EXP_CLASSIC = 'exp_classic'
EXP_RESET = 'exp_reset'
EXP_LEAGUE = 'exp_league'

APFSP_MODULES = [MAIN_MODULE, MAIN_EXPLOITER]
LEAGUE_MAIN_MODULES = [MAIN_MODULE, MAIN_MODULE_2]
LEAGUE_EXPLOITER_MODULES = [EXP_PERSIST, EXP_CLASSIC, EXP_RESET, EXP_LEAGUE]
LEAGUE_MODULES = LEAGUE_MAIN_MODULES + LEAGUE_EXPLOITER_MODULES
MAX_OPPONENTS = 200


def is_exploiter_name(name: str) -> bool:
    return name.startswith("exp_") or name.startswith(MAIN_EXPLOITER)


def is_learning_module_name(name: str, learning_modules: List[str]) -> bool:
    return name in learning_modules


# Get the agent that will be learning this episode, from the set of learning agents
def get_learning_agent(episode, policies_to_train):
    # Returns the agent (0 or 1) and the ID of the 'student' policy
    len_policies = len(policies_to_train)
    eid = hash_episode(episode) % (2 * len_policies)
    agent_id = 1 if eid < len_policies else 0
    policy_id = policies_to_train[eid % len_policies]
    return agent_id, policy_id


def build_score_matrix(module_list, win_counts, draw_counts):
    """Build draw-aware score-wins matrix `S[i, j] = wins(i, j) + 0.5 * draws(i, j)`."""
    n = len(module_list)
    wcs = np.zeros((n, n), dtype=np.float64)
    for i, a1 in enumerate(module_list):
        for j, a2 in enumerate(module_list):
            if a1 == a2:
                continue
            wcs[i, j] = win_counts[a1][a2] + 0.5 * draw_counts[a1][a2]
    return wcs


def pfsp_hybrid(
    agent: str,
    opponents: List[str],
    stats: Optional[Dict],
    rng: np.random.Generator,
    nash_weights: Optional[Dict[str, float]] = None,
    use_nash: bool = True,
    mode: str = "hybrid",
):
    """
    Draw-aware Hybrid PFSP + Nash-PSRO opponent selector (`carbon_sw` recipe):
      - `score = (w + 0.5*d + 1) / (w + d + l + 2)` (Laplace-smoothed, draw-aware!)
      - `loss_r = (l + 1) / (w + d + l + 2)`
      - Combines Hard-PFSP (`loss_r^2 + 0.02` or `(1-score)^2 + 0.02`), Nash-PSRO support,
        Variance-PFSP (`score*(1-score) + 0.02`), and a uniform exploration floor (`0.15-0.20`).
    """
    if not opponents:
        return agent
    if stats is None or len(opponents) == 1:
        return rng.choice(opponents)

    w = np.array([stats["w"].get(agent, {}).get(o, 0.0) for o in opponents], dtype=np.float64)
    d = np.array([stats["d"].get(agent, {}).get(o, 0.0) for o in opponents], dtype=np.float64)
    l = np.array([stats["l"].get(agent, {}).get(o, 0.0) for o in opponents], dtype=np.float64)
    tot = w + d + l + 2.0
    sc = (w + 0.5 * d + 1.0) / tot
    lr_ = (l + 1.0) / tot

    if mode == "legacy_win_only":
        raw_tot = np.maximum(w + d + l, 1.0)
        opp_wr = np.where((w + d + l) > 0, l / raw_tot, 1.0 / 3.0)
        wt = opp_wr ** 2
        return rng.choice(opponents, p=wt / wt.sum()) if wt.sum() > 0 else rng.choice(opponents)

    wh = ((1.0 - sc) ** 2 + 0.02) if mode == "draw_aware" else (lr_ ** 2 + 0.02)
    wh /= wh.sum()
    wv = sc * (1.0 - sc) + 0.02
    wv /= wv.sum()

    if use_nash and nash_weights is not None:
        wn = np.array([nash_weights.get(o, 0.0) for o in opponents], dtype=np.float64)
        if wn.sum() > 0.01:
            wn /= wn.sum()
            p = 0.45 * wh + 0.25 * wn + 0.15 * wv + 0.15 / len(opponents)
        else:
            p = 0.60 * wh + 0.20 * wv + 0.20 / len(opponents)
    else:
        p = 0.60 * wh + 0.20 * wv + 0.20 / len(opponents)
    p /= p.sum()
    return str(rng.choice(opponents, p=p))


def create_atm_fn(
    agent_names,
    stats,
    just_added,
    learning_modules: Optional[List[str]] = None,
    nash_weights: Optional[Dict[str, float]] = None,
    pfsp_mode: str = "hybrid",
    slot_roles: Optional[Dict[str, str]] = None,
):
    """Build deterministic episode-consistent `agent_to_module_mapping_fn` supporting PFSP, APFSP, and Full League."""
    agent_names = list(agent_names)
    just_added = set(just_added)
    if learning_modules is None:
        if MAIN_MODULE_2 in agent_names:
            learning_modules = [m for m in LEAGUE_MODULES if m in agent_names]
        elif MAIN_EXPLOITER in agent_names:
            learning_modules = list(APFSP_MODULES)
        else:
            learning_modules = [MAIN_MODULE]
    else:
        learning_modules = list(learning_modules)

    live_mains = [m for m in (MAIN_MODULE, MAIN_MODULE_2) if m in learning_modules]
    live_set = set(learning_modules)
    anchor_bots = [s for s in agent_names if s.startswith(SCRIPTED_BOT_PREFIX)]
    historical_all = [s for s in agent_names if (s not in live_set) and (s not in just_added) and (s not in anchor_bots)]
    roles_copy = dict(slot_roles) if slot_roles else {}
    historical_exps = [
        s for s in historical_all
        if (roles_copy.get(s, "").startswith("exp") if s in roles_copy else is_exploiter_name(s))
    ]
    classic_modules = frozenset(
        {EXP_CLASSIC} | {s for s, r in roles_copy.items() if r == EXP_CLASSIC}
    )
    latest_snap = historical_all[-1] if historical_all else None
    nash_copy = dict(nash_weights) if nash_weights else None
    use_legacy_mix = (
        pfsp_mode == "legacy_win_only"
        and not anchor_bots
        and set(learning_modules).issubset(set(APFSP_MODULES))
    )

    def atm_fn(agent_id, episode, **kwargs):
        student_agent, student_policy = get_learning_agent(episode, learning_modules)
        eid = hash_episode(episode)
        rng = np.random.default_rng(seed=eid)
        if agent_id == student_agent:
            return student_policy

        # 1. Main Agent opponent routing
        if student_policy in live_mains:
            if use_legacy_mix:
                # Preserve exact master PFSP/APFSP routing (50% PFSP, 15% >70%-WR verification, 35% self-play)
                selector = rng.random()
                if selector < 0.5:
                    valid_options = historical_all
                elif selector < 0.65:
                    if stats is None:
                        return student_policy
                    valid_options = [
                        s for s in historical_all
                        if stats["l"].get(student_policy, {}).get(s, 0.0) * (3.0 / 7.0)
                        > stats["w"].get(student_policy, {}).get(s, 0.0)
                    ]
                else:
                    return student_policy
                if not valid_options:
                    return student_policy
                return pfsp_hybrid(student_policy, valid_options, stats, rng, use_nash=False, mode="legacy_win_only")

            # Build normalized active-bucket mix (unused pools redistribute into historical PFSP rather than latest_snap)
            other_mains = [m for m in live_mains if m != student_policy]
            live_exps = [m for m in (EXP_PERSIST, EXP_CLASSIC, EXP_RESET, MAIN_EXPLOITER) if m in learning_modules]
            buckets = []
            if anchor_bots:
                buckets.append((0.08, "bot"))
            buckets.append((0.25, "self"))
            if other_mains:
                buckets.append((0.09, "other_main"))
            if live_exps:
                buckets.append((0.14, "live_exp"))
            if historical_exps:
                buckets.append((0.16, "hist_exp"))
            if latest_snap is not None:
                buckets.append((0.06, "latest"))
            if historical_all:
                used = sum(w for w, _ in buckets)
                buckets.append((max(0.22, 1.0 - used), "hist_all"))

            total_w = sum(w for w, _ in buckets)
            r = rng.random() * total_w
            acc = 0.0
            choice = "self"
            for w, tag in buckets:
                acc += w
                if r < acc:
                    choice = tag
                    break

            if choice == "bot":
                return str(rng.choice(anchor_bots))
            if choice == "self":
                return student_policy
            if choice == "other_main":
                return other_mains[0]
            if choice == "live_exp":
                return str(rng.choice(live_exps))
            if choice == "hist_exp":
                return pfsp_hybrid(student_policy, historical_exps, stats, rng, nash_copy, use_nash=False, mode=pfsp_mode)
            if choice == "latest":
                return latest_snap
            if choice == "hist_all":
                return pfsp_hybrid(student_policy, historical_all, stats, rng, nash_copy, use_nash=True, mode=pfsp_mode)
            return student_policy

        # 2. Main Exploiters (`main_exploiter`, `exp_persist`, `exp_classic`, `exp_reset`) -> target live Mains
        if student_policy in (MAIN_EXPLOITER, EXP_PERSIST, EXP_CLASSIC, EXP_RESET):
            return str(rng.choice(live_mains))

        # 3. League Exploiter (`exp_league`) -> 25% live Mains + 75% Hard-PFSP over full pool
        if student_policy == EXP_LEAGUE:
            if rng.random() < 0.25 or not historical_all:
                return str(rng.choice(live_mains))
            return pfsp_hybrid(student_policy, historical_all, stats, rng, nash_copy, use_nash=False, mode=pfsp_mode)

        raise Exception(f"Unexpected student policy: `{student_policy}`")

    atm_fn.classic_modules = classic_modules
    return atm_fn


def get_mc_string(agent1, agent2):
    return '-'.join(sorted([agent1, agent2]))


class PFSPCallback(RLlibCallback):
    def __init__(
        self,
        league_initial,
        module_name_to_id=None,
        clone_every=10,
        id_aug=False,
        warmup=0,
        win_count_decay=0.99,
        learning_modules: Optional[List[str]] = None,
        pfsp_mode: str = "hybrid",
        exp_win_thresh: float = 0.55,
        exp_max_iters: int = 80,
        vf_warmup_on_reset: int = 0,
        seed_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        self.clone_every = clone_every
        self.warmup = warmup
        self.id_aug = id_aug
        self.module_name_to_id = module_name_to_id
        self.league = list(league_initial)
        self.learning_modules = list(learning_modules) if learning_modules is not None else (
            [m for m in LEAGUE_MODULES if m in self.league]
            if MAIN_MODULE_2 in self.league
            else (list(APFSP_MODULES) if MAIN_EXPLOITER in self.league else [MAIN_MODULE])
        )
        self.live_mains = [m for m in (MAIN_MODULE, MAIN_MODULE_2) if m in self.learning_modules]
        self.pfsp_mode = pfsp_mode
        self.exp_win_thresh = float(exp_win_thresh)
        self.exp_max_iters = int(exp_max_iters)
        self.vf_warmup_on_reset = int(vf_warmup_on_reset)
        self.seed_modules = list(seed_modules or [s for s in self.league if s not in self.learning_modules and not s.startswith(SCRIPTED_BOT_PREFIX)])

        self.win_counts = defaultdict(lambda: defaultdict(float))
        self.draw_counts = defaultdict(lambda: defaultdict(float))
        self.match_counts = defaultdict(float)
        self.win_count_decay = win_count_decay
        self.win_counts_t = defaultdict(lambda: defaultdict(float))
        self.draw_counts_t = defaultdict(lambda: defaultdict(float))
        self.match_counts_t = defaultdict(float)

        self.prev_best: Dict[str, float] = defaultdict(float)
        self.just_added = []
        self.nash_weights: Dict[str, float] = {}
        self.snap_added_iter: Dict[str, int] = {m: 0 for m in self.league}
        self.slot_roles: Dict[str, str] = {
            m: (EXP_CLASSIC if m == EXP_CLASSIC else ("exp" if is_exploiter_name(m) else "main"))
            for m in self.league
        }
        self.protected_modules = set(self.league)
        self.exp_iters_since_reset: Dict[str, int] = defaultdict(int)
        self._exp_reset_toggle = 0

    def on_episode_created(self, *, episode, env=None, env_index=None, **kwargs) -> None:
        # Force pure Classic starts (ro=0.0, allow_early_ammo_trunc=False) on episodes involving
        # live EXP_CLASSIC or harvested EXP_CLASSIC snapshots (propagated via atm_fn.classic_modules).
        if EXP_CLASSIC in self.learning_modules and env is not None and env_index is not None:
            sub_envs = getattr(env, "envs", None)
            if sub_envs is not None and 0 <= env_index < len(sub_envs):
                m0 = episode.module_for(0)
                m1 = episode.module_for(1)
                classic_mods = getattr(episode.agent_to_module_mapping_fn, "classic_modules", (EXP_CLASSIC,))
                if m0 in classic_mods or m1 in classic_mods:
                    sub_envs[env_index].unwrapped.next_random_orbit_prob = 0.0

    def on_sample_end(self, *, env_runner, metrics_logger, samples, **kwargs) -> None:
        for episode in samples:
            if episode.is_done:
                try:
                    rewards = episode.get_rewards()
                except Exception as e:
                    print("Exception while fetching rewards:", e)
                    continue
                assert len(rewards) == 2
                w_agent, l_agent = list(rewards.keys())
                outcome = np.sum(rewards[w_agent]) - np.sum(rewards[l_agent])
                if outcome < 0:
                    w_agent, l_agent = l_agent, w_agent
                w_module = episode.module_for(w_agent)
                l_module = episode.module_for(l_agent)
                mc_key = get_mc_string(w_module, l_module)
                metrics_logger.log_value(f"match_count_{mc_key}", 1.0, reduce='lifetime_sum')
                if outcome != 0:
                    metrics_logger.log_value(
                        f"win_count_{w_module}__VS__{l_module}",
                        0.5 if (w_module == l_module) else 1.0,
                        reduce='lifetime_sum',
                    )
                else:
                    metrics_logger.log_value(
                        f"draw_count_{mc_key}",
                        1.0,
                        reduce='lifetime_sum',
                    )

    def get_max_version(self, module_name):
        return max(
            (int(s.split('_v')[-1].split('_s')[0]) for s in self.league if s.startswith(f"{module_name}_v")),
            default=0,
        )

    def _alloc_slot_id(self) -> int:
        used = {self.module_name_to_id(m) for m in self.league} if self.module_name_to_id is not None else set()
        for idx in range(MAX_OPPONENTS):
            if idx not in used:
                return idx
        return len(self.league) % MAX_OPPONENTS

    def _pick_eviction_slot(self, current_iter: int) -> Optional[str]:
        """Nash-protected pool eviction: evict the easiest beaten non-protected, non-recent, non-Nash snapshot."""
        best_sc, victim = -1.0, None
        for m in self.league:
            if m in self.protected_modules or m in self.learning_modules or m.startswith(SCRIPTED_BOT_PREFIX):
                continue
            if (current_iter - self.snap_added_iter.get(m, 0)) < max(4 * self.clone_every, 16):
                continue
            if self.nash_weights.get(m, 0.0) > 0.015:
                continue
            ws = sum(self.win_counts[main][m] for main in self.live_mains)
            ds = sum(self.draw_counts[main][m] for main in self.live_mains)
            ls = sum(self.win_counts[m][main] for main in self.live_mains)
            sc = (ws + 0.5 * ds + 0.5) / (ws + ds + ls + 1.0)
            if sc > best_sc:
                best_sc, victim = sc, m
        return victim

    @staticmethod
    def _sync_module_to_env_runners(algorithm, module_id: str) -> None:
        """Force-sync one inference-only module to all EnvRunners (omits WEIGHTS_SEQ_NO)."""
        actor = algorithm.learner_group.get_state(
            components=f"{COMPONENT_LEARNER}/{COMPONENT_RL_MODULE}/{module_id}",
            inference_only=True,
        )[COMPONENT_LEARNER][COMPONENT_RL_MODULE]
        payload = {COMPONENT_RL_MODULE: actor}
        algorithm.env_runner_group.foreach_env_runner(lambda er: er.set_state(payload))
        if algorithm.eval_env_runner_group is not None:
            algorithm.eval_env_runner_group.foreach_env_runner(lambda er: er.set_state(payload))

    def clone_agent(self, algorithm, to_clone: str, current_iter: int = 0):
        # Pull directly from the LEARNER (fixes master's stale EnvRunner copy bug!)
        learner = algorithm.learner_group._learner
        src_mod = learner._module[to_clone]
        src_state = src_mod.get_state()

        if len(self.league) < MAX_OPPONENTS:
            current_version = self.get_max_version(to_clone)
            if self.module_name_to_id is not None:
                slot_id = self._alloc_slot_id()
                new_module_name = f"{to_clone}_v{current_version + 1:03d}_s{slot_id:03d}"
            else:
                new_module_name = f"{to_clone}_v{current_version + 1:03d}"
            self.league.append(new_module_name)
            print(f"adding new opponent to the mix ({new_module_name}).")
            algorithm.add_module(
                module_id=new_module_name,
                module_spec=RLModuleSpec.from_module(src_mod),
            )
            module_updates = {new_module_name: src_state}
        else:
            victim = self._pick_eviction_slot(current_iter)
            if victim is None:
                return
            new_module_name = victim
            print(f"recycling weakest pool slot ({victim}) with snapshot of {to_clone}.")
            # Keep self.league ordered by recency so historical_all[-1] tracks latest_snap
            self.league.remove(victim)
            self.league.append(victim)
            module_updates = {new_module_name: src_state}
            # Reset statistics for recycled slot
            for m in self.league:
                k = get_mc_string(m, new_module_name)
                self.match_counts[k] = 0.0
                self.win_counts[m][new_module_name] = 0.0
                self.win_counts[new_module_name][m] = 0.0
                self.draw_counts[m][new_module_name] = 0.0
                self.draw_counts[new_module_name][m] = 0.0
            self.nash_weights[new_module_name] = 0.0

        self.slot_roles[new_module_name] = (
            EXP_CLASSIC if to_clone == EXP_CLASSIC else ("exp" if is_exploiter_name(to_clone) else "main")
        )
        self.snap_added_iter[new_module_name] = current_iter

        if self.id_aug and self.module_name_to_id is not None:
            src_id = self.module_name_to_id(to_clone)
            dst_id = self.module_name_to_id(new_module_name)
            for mod_name in set(self.learning_modules + [SHARED_CRITIC_ID]):
                mm = learner._module.get(mod_name)
                if mm is None:
                    continue
                if init_critic_id_row(mm.unwrapped(), target_id=dst_id, source_id=src_id):
                    module_updates[mod_name] = mm.get_state()

        # Update learner directly and force-sync only the cloned snapshot to all EnvRunners.
        # Calling algorithm.set_state(...) here is skipped by EnvRunners whenever
        # env_runner._weights_seq_no == learner._weights_seq_no (and broadcasts all modules).
        algorithm.learner_group.set_state({
            COMPONENT_LEARNER: {
                COMPONENT_RL_MODULE: module_updates,
            },
        })
        self._sync_module_to_env_runners(algorithm, new_module_name)

    def reset_agent(self, algorithm, src: str, dst: str):
        """Reset an exploiter's actor weights & optimizer cleanly; zero warmup if shared simplex4 critic."""
        def overwrite_dst(learner):
            src_m, dst_m = (learner.module[m].unwrapped() for m in (src, dst))
            dst_m.set_state(src_m.get_state())
            # Fresh optimizer state for reset exploiter (avoids stale momentum from previous exploit)
            for _, o_dst in learner.get_optimizers_for_module(dst):
                o_dst.state.clear()
            if self.id_aug and self.module_name_to_id is not None:
                src_id = self.module_name_to_id(src)
                dst_id = self.module_name_to_id(dst)
                for mod_name in set(self.learning_modules + [SHARED_CRITIC_ID]):
                    mm = learner.module.get(mod_name)
                    if mm is not None:
                        init_critic_id_row(mm.unwrapped(), target_id=dst_id, source_id=src_id)
            if SHARED_CRITIC_ID not in learner.module and self.vf_warmup_on_reset > 0 and hasattr(learner, "module_vf_warmup"):
                learner.module_vf_warmup[dst] = self.vf_warmup_on_reset

        algorithm.learner_group.foreach_learner(overwrite_dst)
        self._sync_module_to_env_runners(algorithm, dst)
        for m in self.league:
            k = get_mc_string(m, dst)
            self.match_counts[k] = 0.0
            self.win_counts[dst][m] = self.win_counts[m][dst] = 0.0
            self.draw_counts[dst][m] = self.draw_counts[m][dst] = 0.0
        self.exp_iters_since_reset[dst] = 0

    def _pack_stats(self):
        return {
            "w": {a: dict(self.win_counts[a]) for a in self.league},
            "d": {a: dict(self.draw_counts[a]) for a in self.league},
            "l": {a: {b: self.win_counts[b][a] for b in self.league} for a in self.league},
        }

    def build_stats_from_results(self, result):
        league_size = len(self.league)
        new_matches = {}
        for i in range(league_size):
            a = self.league[i]
            for j in range(i, league_size):
                b = self.league[j]
                if (a in self.learning_modules) or (b in self.learning_modules):
                    k = get_mc_string(a, b)
                    mc_total = result.get(f"match_count_{k}", 0.0)
                    wcab_total = result.get(f"win_count_{a}__VS__{b}", 0.0)
                    wcba_total = result.get(f"win_count_{b}__VS__{a}", 0.0)
                    dc_total = result.get(f"draw_count_{k}", 0.0)

                    dm = max(0.0, mc_total - self.match_counts_t[k])
                    new_matches[k] = dm
                    d = self.win_count_decay ** dm
                    self.match_counts[k] = self.match_counts[k] * d + dm
                    self.match_counts_t[k] = mc_total

                    dw_ab = max(0.0, wcab_total - self.win_counts_t[a][b])
                    self.win_counts[a][b] = self.win_counts[a][b] * d + dw_ab
                    self.win_counts_t[a][b] = wcab_total

                    dd = max(0.0, dc_total - self.draw_counts_t[a][b])
                    self.draw_counts[a][b] = self.draw_counts[a][b] * d + dd
                    self.draw_counts_t[a][b] = dc_total
                    if a != b:
                        dw_ba = max(0.0, wcba_total - self.win_counts_t[b][a])
                        self.win_counts[b][a] = self.win_counts[b][a] * d + dw_ba
                        self.win_counts_t[b][a] = wcba_total
                        self.draw_counts[b][a] = self.draw_counts[a][b]
                        self.draw_counts_t[b][a] = dc_total

        return self._pack_stats(), new_matches

    def _learner_in_cold_start(self, algorithm) -> bool:
        try:
            lrn = algorithm.learner_group._learner
            return getattr(lrn, "vf_cold_start", 0) > getattr(lrn, "cold_start_counter", 0)
        except Exception:
            return False

    def _score_vs(self, agent: str, opponents: List[str]) -> float:
        w = sum(self.win_counts[agent][o] for o in opponents)
        d = sum(self.draw_counts[agent][o] for o in opponents)
        l = sum(self.win_counts[o][agent] for o in opponents)
        tot = w + d + l
        return (w + 0.5 * d) / tot if tot > 0 else 0.5

    def update_atm_fn(self, algorithm, stats_pack):
        agent_to_module_mapping_fn = create_atm_fn(
            self.league,
            stats_pack,
            self.just_added,
            learning_modules=self.learning_modules,
            nash_weights=self.nash_weights,
            pfsp_mode=self.pfsp_mode,
            slot_roles=self.slot_roles,
        )
        algorithm.config._is_frozen = False
        algorithm.config.multi_agent(policy_mapping_fn=agent_to_module_mapping_fn)
        algorithm.config.freeze()

        def _add(_env_runner, _module_spec=None):
            _env_runner.config.multi_agent(policy_mapping_fn=agent_to_module_mapping_fn)
            return MultiRLModuleSpec.from_module(_env_runner.module)

        algorithm.env_runner_group.foreach_env_runner(_add)

    def on_train_result(self, *, algorithm, metrics_logger=None, result, **kwargs):
        stats_pack, nm = self.build_stats_from_results(result[ENV_RUNNER_RESULTS])
        self.just_added = []
        it = algorithm.iteration

        # Update draw-aware Bradley-Terry ratings AND Nash-PSRO meta-strategy weights.
        # Smooth observed pairs with a Laplace prior and impute unplayed historical-vs-historical
        # matchups from BT skills so Nash reflects transitive strength rather than 0.0 unplayed ties.
        score_mat = build_score_matrix(self.league, self.win_counts, self.draw_counts)
        bt_dict = get_BT_skill(self.league, score_mat)
        totals = score_mat + score_mat.T
        skills = np.array([bt_dict[m] for m in self.league], dtype=np.float64)
        bt_payoff = (skills[:, None] - skills[None, :]) / np.maximum(skills[:, None] + skills[None, :], 1e-12)
        obs_payoff = (score_mat - score_mat.T) / (totals + 2.0)
        payoff = np.where(totals > 0.0, obs_payoff, bt_payoff)
        np.fill_diagonal(payoff, 0.0)
        hist_idx = [
            i for i, m in enumerate(self.league)
            if m not in self.learning_modules and not m.startswith(SCRIPTED_BOT_PREFIX)
        ]
        self.nash_weights = {}
        if len(hist_idx) >= 2:
            sub_payoff = payoff[np.ix_(hist_idx, hist_idx)]
            hist_nash = compute_nash_meta(sub_payoff)
            for idx_h, w in zip(hist_idx, hist_nash):
                self.nash_weights[self.league[idx_h]] = float(w)
        elif len(hist_idx) == 1:
            self.nash_weights[self.league[hist_idx[0]]] = 1.0

        for k, v in bt_dict.items():
            algorithm.metrics.log_value(("BradleyTerry", k), v, ema_coeff=1.0)
        print(f"Iter={it}:")
        print_score_table(bt_dict)

        for exp_m in [m for m in self.learning_modules if is_exploiter_name(m)]:
            self.exp_iters_since_reset[exp_m] += 1

        # Never clone a frozen actor during vf_cold_start!
        if not self._learner_in_cold_start(algorithm):
            to_clone = []
            to_reset = []

            if it % (self.clone_every + self.warmup) == 0:
                max_bt = max(bt_dict.values()) if bt_dict else 0.0
                for main_m in self.live_mains:
                    threshold = min(self.prev_best[main_m], max_bt)
                    if bt_dict.get(main_m, 0.0) >= threshold:
                        to_clone.append(main_m)
                        self.prev_best[main_m] = max(self.prev_best[main_m], bt_dict.get(main_m, 0.0))
                        self.warmup = 0

            # Persistent exploiter: periodically snapshot, NEVER resets
            if EXP_PERSIST in self.learning_modules and (it % (2 * self.clone_every) == 0):
                to_clone.append(EXP_PERSIST)

            # Classic & resettable main exploiters: snapshot & reset on merit or timeout
            for exp_m, thresh in [(MAIN_EXPLOITER, 0.70), (EXP_CLASSIC, 0.545), (EXP_RESET, self.exp_win_thresh)]:
                if exp_m not in self.learning_modules:
                    continue
                sc = self._score_vs(exp_m, self.live_mains)
                if (sc >= thresh and self.exp_iters_since_reset[exp_m] >= max(self.clone_every // 2, 4)) or (
                    self.exp_iters_since_reset[exp_m] >= self.exp_max_iters
                ):
                    to_clone.append(exp_m)
                    if exp_m == EXP_RESET:
                        if self.seed_modules and (self._exp_reset_toggle % 3 == 0):
                            src = self.seed_modules[self._exp_reset_toggle % len(self.seed_modules)]
                        else:
                            src = self.live_mains[it % len(self.live_mains)]
                        self._exp_reset_toggle += 1
                    else:
                        src = self.live_mains[it % len(self.live_mains)]
                    to_reset.append((src, exp_m))

            # League exploiter: targets whole pool + mains, resets to seeds
            if EXP_LEAGUE in self.learning_modules:
                all_opps = [m for m in self.league if m != EXP_LEAGUE and not m.startswith(SCRIPTED_BOT_PREFIX)]
                sc = self._score_vs(EXP_LEAGUE, all_opps)
                if (sc >= (self.exp_win_thresh + 0.05) and self.exp_iters_since_reset[EXP_LEAGUE] >= max(self.clone_every // 2, 4)) or (
                    self.exp_iters_since_reset[EXP_LEAGUE] >= self.exp_max_iters + self.clone_every
                ):
                    to_clone.append(EXP_LEAGUE)
                    src = self.seed_modules[it % len(self.seed_modules)] if self.seed_modules else self.live_mains[it % len(self.live_mains)]
                    to_reset.append((src, EXP_LEAGUE))

            for m in to_clone:
                self.clone_agent(algorithm, m, current_iter=it)
            for src, dst in to_reset:
                self.reset_agent(algorithm, src, dst)
            if to_clone or to_reset:
                stats_pack = self._pack_stats()

        self.update_atm_fn(algorithm, stats_pack)
