"""
Pure-observation scripted benchmark and forgetting-guard anchor bots (`sniper`, `rusher`, `dodger`)
wrapped as lightweight RLlib `TorchRLModule`s for zero-overhead integration into `run_training_MA.py`.
"""
from typing import Any, Dict

import torch
import torch.nn.functional as F

from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.torch.torch_rl_module import TorchRLModule

from classes.joint_action_dist import make_joint_multidiscrete_dist_cls
from environments.SpaceWar_constants import (
    HYPERSPACE_CHARGES,
    MISSILE_LIFE,
    MISSILE_VEL,
    PLAYER_SIZE,
)
from environments.physics_features import (
    MISSILE_SCALE_VALUES,
    OPP_SCALE_VALUES,
    SELF_SCALE_VALUES,
)

SCRIPTED_BOT_PREFIX = "bot_"
SCRIPTED_BOT_NAMES = ("bot_sniper", "bot_rusher", "bot_dodger")


def _lead_aim_vector(self_obs: torch.Tensor, opp_obs: torch.Tensor):
    p_opp = opp_obs[..., 0:2]
    v_opp = opp_obs[..., 2:4]
    v_self = self_obs[..., 2:4]
    v_rel = v_opp - v_self
    dist = torch.linalg.norm(p_opp, dim=-1, keepdim=True)
    t = torch.clamp(dist / MISSILE_VEL, 0.0, MISSILE_LIFE)
    for _ in range(2):
        p_lead = p_opp + v_rel * t
        t = torch.clamp(torch.linalg.norm(p_lead, dim=-1, keepdim=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
    p_lead = p_opp + v_rel * t
    return p_lead, t[..., 0], dist[..., 0]


def _turn_toward(vec: torch.Tensor, deadband: float = 0.06) -> torch.Tensor:
    ang_err = torch.atan2(-vec[..., 1], vec[..., 0])
    return torch.where(ang_err > deadband, 1, torch.where(ang_err < -deadband, 2, 0)).long()


def _decode_hostile_missiles(mh_raw: torch.Tensor, max_m: int):
    if mh_raw.ndim == 1:
        mh_raw = mh_raw.unsqueeze(0)
    B = mh_raw.shape[0]
    mh_mask = mh_raw[:, :max_m].float()
    mh_obs = mh_raw[:, max_m:].reshape(B, max_m, -1).float()
    return mh_obs, mh_mask


def scripted_bot_action(bot_kind: str, obs: Dict[str, torch.Tensor], max_m: int = None) -> torch.Tensor:
    """Compute MultiDiscrete([2, 3, 2, 2]) action tensor `[B, 4]` for `sniper`, `rusher`, or `dodger`.

    Supports both raw `aug_obs=True` observations (`16/22/9`) and `physics_obs=True` observations
    (`31/42/19`) by automatically unscaling the base coordinates when `physics_obs` is active.
    """
    self_obs = obs["self"].float()
    opp_obs = obs["opponent"].float()
    if self_obs.ndim == 1:
        self_obs = self_obs.unsqueeze(0)
        opp_obs = opp_obs.unsqueeze(0)
    if max_m is None:
        m_feat_dim = 19 if self_obs.shape[-1] > 16 else 9
        max_m = obs["missiles_hostile"].shape[-1] // (1 + m_feat_dim)
    mh_obs, mh_mask = _decode_hostile_missiles(obs["missiles_hostile"], max_m=max_m)

    if self_obs.shape[-1] > 16:
        dev = self_obs.device
        s_scale = torch.as_tensor(SELF_SCALE_VALUES, dtype=torch.float32, device=dev)
        o_scale = torch.as_tensor(OPP_SCALE_VALUES, dtype=torch.float32, device=dev)
        m_scale = torch.as_tensor(MISSILE_SCALE_VALUES, dtype=torch.float32, device=dev)
        self_obs = self_obs[..., :16] / s_scale
        opp_obs = opp_obs[..., :22] / o_scale
        mh_obs = mh_obs[..., :9] / m_scale

    p_star = self_obs[..., 0:2]
    v_self = self_obs[..., 2:4]
    star_dist = self_obs[..., 14]
    rad_vel = self_obs[..., 11]

    mp = mh_obs[..., 0:2]
    mv = mh_obs[..., 2:4] - v_self.unsqueeze(-2)
    mlife = mh_obs[..., 4] * MISSILE_LIFE
    mv_sq = torch.sum(mv ** 2, dim=-1) + 1e-12
    t_cpa = torch.clamp(-torch.sum(mp * mv, dim=-1) / mv_sq, torch.zeros_like(mlife), mlife)
    p_cpa = mp + mv * t_cpa.unsqueeze(-1)
    cpa_dist = torch.linalg.norm(p_cpa, dim=-1)

    p_lead, t_hit, dist = _lead_aim_vector(self_obs, opp_obs)

    if bot_kind == "rusher":
        star_danger = (star_dist < 0.18) & (rad_vel > 0.0)
        aim_vec = torch.where(star_danger.unsqueeze(-1), -p_star, p_lead)
        turn = _turn_toward(aim_vec, deadband=0.08)
        ang_err = torch.abs(torch.atan2(-aim_vec[..., 1], aim_vec[..., 0]))
        thrust = torch.where(star_danger, (ang_err < 1.0).long(), ((ang_err < 0.7) & (dist > 0.12)).long())
        shoot = ((~star_danger) & (ang_err < 0.22) & (t_hit < MISSILE_LIFE * 0.95)).long()
        hspace = torch.zeros_like(shoot)
    elif bot_kind == "dodger":
        threat_score = torch.where(mh_mask > 0.5, torch.exp(-cpa_dist / 0.04) / (t_cpa + 5.0), torch.full_like(cpa_dist, -1.0))
        worst_val, worst_idx = torch.max(threat_score, dim=-1)
        idx_1 = worst_idx.unsqueeze(-1)
        worst_cpa = torch.gather(cpa_dist, 1, idx_1).squeeze(-1)
        worst_t = torch.gather(t_cpa, 1, idx_1).squeeze(-1)
        idx_2 = idx_1.unsqueeze(-1).expand(-1, -1, 2)
        worst_mv = torch.gather(mv, 1, idx_2).squeeze(1)
        worst_mp = torch.gather(mp, 1, idx_2).squeeze(1)
        has_threat = (worst_val > 0.0) & (worst_cpa < PLAYER_SIZE * 3.0) & (worst_t < 45.0)

        perp = torch.stack([-worst_mv[..., 1], worst_mv[..., 0]], dim=-1)
        side = torch.where(torch.sum(worst_mp * perp, dim=-1, keepdim=True) > 0.0, -perp, perp)

        star_danger = (star_dist < 0.20) & (rad_vel > -0.0004)
        aim_vec = torch.where(star_danger.unsqueeze(-1), -p_star, torch.where(has_threat.unsqueeze(-1), side, p_lead))
        turn = _turn_toward(aim_vec, deadband=0.05)
        ang_err = torch.abs(torch.atan2(-aim_vec[..., 1], aim_vec[..., 0]))
        thrust = torch.where(star_danger | has_threat, (ang_err < 1.1).long(), torch.zeros_like(turn))
        lead_err = torch.abs(torch.atan2(-p_lead[..., 1], p_lead[..., 0]))
        shoot = ((~star_danger) & (lead_err < 0.16) & (t_hit < MISSILE_LIFE * 0.9) & (dist < 0.52)).long()
        hspace = ((worst_cpa < PLAYER_SIZE * 1.1) & (worst_t < 6.0) & (self_obs[..., 9] >= 3.0 / HYPERSPACE_CHARGES)).long()
    else:  # "sniper"
        imminent_hit = torch.any((mh_mask > 0.5) & (cpa_dist < PLAYER_SIZE * 1.4) & (t_cpa < 9.0), dim=-1)
        star_danger = (star_dist < 0.22) & (rad_vel > -0.0005)
        star_critical = (star_dist < 0.10) & (rad_vel > 0.0)
        escape_vec = -p_star + torch.stack([-p_star[..., 1], p_star[..., 0]], dim=-1) * 0.6

        aim_vec = torch.where(star_danger.unsqueeze(-1), escape_vec, p_lead)
        turn = _turn_toward(aim_vec, deadband=0.05)
        escape_aligned = torch.atan2(-escape_vec[..., 1], escape_vec[..., 0])
        want_orbit = (star_dist < 0.30) & (torch.abs(self_obs[..., 12]) < 0.0012)
        thrust = torch.where(
            star_danger,
            (torch.abs(escape_aligned) < 0.85).long(),
            (want_orbit & (p_star[..., 0] < 0.2)).long(),
        )
        lead_err = torch.abs(torch.atan2(-p_lead[..., 1], p_lead[..., 0]))
        opp_in_hs = opp_obs[..., 15] > 0.5
        shoot = ((~star_danger) & (~opp_in_hs) & (lead_err < 0.14) & (t_hit < MISSILE_LIFE * 0.92) & (dist < 0.55)).long()
        hs_safe = self_obs[..., 9] >= (2.0 / HYPERSPACE_CHARGES)
        hspace = ((imminent_hit | star_critical) & hs_safe).long()

    return torch.stack([thrust, turn, shoot, hspace], dim=-1)


class ScriptedBotRLModule(TorchRLModule):
    """Frozen RLlib TorchRLModule executing a deterministic scripted bot policy."""

    def setup(self):
        self.bot_kind = self.model_config.get("bot_kind", "sniper")
        self.joint_actions = bool(self.model_config.get("joint_actions", False))
        # Dummy parameter so RLlib device inspection finds a parameter if needed
        self._dummy = torch.nn.Parameter(torch.zeros(1), requires_grad=False)
        self._joint_dist_cls = (
            make_joint_multidiscrete_dist_cls(self.action_space) if self.joint_actions else None
        )

    def get_inference_action_dist_cls(self):
        return self._joint_dist_cls if self.joint_actions else super().get_inference_action_dist_cls()

    def get_exploration_action_dist_cls(self):
        return self._joint_dist_cls if self.joint_actions else super().get_exploration_action_dist_cls()

    def get_train_action_dist_cls(self):
        return self._joint_dist_cls if self.joint_actions else super().get_train_action_dist_cls()

    def _actions_to_logits(self, acts: torch.Tensor) -> torch.Tensor:
        if self.joint_actions:
            idx = acts[:, 0] * 12 + acts[:, 1] * 4 + acts[:, 2] * 2 + acts[:, 3]
            return F.one_hot(idx, 24).float() * 100.0 - 50.0
        oh = torch.cat(
            [
                F.one_hot(acts[:, 0], 2),
                F.one_hot(acts[:, 1], 3),
                F.one_hot(acts[:, 2], 2),
                F.one_hot(acts[:, 3], 2),
            ],
            dim=-1,
        ).float()
        return oh * 100.0 - 50.0

    def _forward(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        with torch.no_grad():
            mh_sp = self.observation_space["missiles_hostile"]
            max_m = getattr(mh_sp, "max_len", None)
            acts = scripted_bot_action(self.bot_kind, batch[Columns.OBS], max_m=max_m)
            return {Columns.ACTION_DIST_INPUTS: self._actions_to_logits(acts)}

    def _forward_inference(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._forward(batch, **kwargs)

    def _forward_exploration(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._forward(batch, **kwargs)

    def _forward_train(self, batch: Dict[str, Any], **kwargs) -> Dict[str, Any]:
        return self._forward(batch, **kwargs)
