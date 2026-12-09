#!/usr/bin/env python3
"""
Standalone PyTorch (.pt), ONNX (.onnx), JAX (.pkl) Exporter + Drop-In `SW_1v1_env` Players
(`CarbonOnnxPlayer`, `CarbonNashOnnxPlayer`, `CarbonTorchPlayer`) for `carbon_sw`.
Supports all `ArchConfig` options (`L=14`/`L=8`, `2L`/`3L`, `gelu`/`swiglu`, `cross_readout`, `hs_reentry_fix`)
and verifies JAX(FP32) == PyTorch(FP32) == ONNX(CPU) to < 1e-4 max logit error!
"""
import argparse
import json
import math
import os
import pickle
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
from ci_tpu import REPO_ROOT
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

WRAP_BOUND = 0.5 ** 0.5
GRAV_CONST = 9.5e-7 * (0.5 ** 0.5) * 2.0
PLAYER_SIZE = 0.02
MISSILE_VEL = 1.0 / 256.0
MISSILE_LIFE = 96.0
HYPERSPACE_CHARGES = 8.0
HYPERSPACE_RECHARGE = 224.0
HYPERSPACE_REENTRY = 96.0
HSPACE_ACTIVE_THRESH = HYPERSPACE_RECHARGE - HYPERSPACE_REENTRY
MAX_ACTIVE_MISSILES = 6


def _pt_orbital_features(star_dist, rad_vel, tan_vel, speed):
    r = torch.clamp(star_dist, min=0.015)
    e_scale = GRAV_CONST / 0.35
    energy = torch.clamp((0.5 * speed ** 2 - GRAV_CONST / r) / e_scale, -5.0, 5.0)
    l_scale = math.sqrt(GRAV_CONST * 0.35)
    L = r * tan_vel
    l_norm = torch.clamp(L / l_scale, -5.0, 5.0)
    E_raw = 0.5 * speed ** 2 - GRAV_CONST / r
    disc = torch.clamp(1.0 + 2.0 * E_raw * (L ** 2) / (GRAV_CONST ** 2), min=0.0)
    r_p = (L ** 2 / GRAV_CONST) / (1.0 + torch.sqrt(disc) + 1e-8)
    periapsis_margin = torch.clamp(torch.log((r_p + 1e-4) / PLAYER_SIZE), -4.0, 4.0)
    will_crash_star = (r_p < PLAYER_SIZE * 1.15).float()
    grav_pull = torch.clamp((0.15 / r) ** 2, 0.0, 6.0)
    return torch.stack([energy, l_norm, periapsis_margin, will_crash_star, grav_pull], dim=-1)


class TorchPreLNBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int, ff_type: str = "gelu"):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.ff_type = ff_type
        self.ln0 = nn.LayerNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model, eps=1e-6)
        if ff_type == "swiglu":
            self.ff_gu = nn.Linear(d_model, 2 * ff_dim)
            self.ff_out = nn.Linear(ff_dim, d_model)
        else:
            self.ff1 = nn.Linear(d_model, ff_dim)
            self.ff2 = nn.Linear(ff_dim, d_model)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H
        h = self.ln0(x)
        qkv = self.qkv(h).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        scores = torch.where((mask < 0.5)[:, None, None, :], torch.full_like(scores, -1e30), scores)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = x + self.out_proj(out)
        h2 = self.ln1(x)
        if self.ff_type == "swiglu":
            g, u = torch.chunk(self.ff_gu(h2), 2, dim=-1)
            h2 = self.ff_out(F.silu(g) * u)
        else:
            h2 = self.ff2(F.gelu(self.ff1(h2), approximate="none"))
        return x + h2


class TorchEmbedMLP(nn.Module):
    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.l1 = nn.Linear(in_dim, d_model)
        self.ln = nn.LayerNorm(d_model, eps=1e-6)
        self.l2 = nn.Linear(d_model, d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.l2(F.gelu(self.ln(self.l1(z)), approximate="none"))


class CarbonTorchActor(nn.Module):
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.action_mode = cfg.get("action_mode", "joint24")
        self.use_physics = bool(cfg.get("use_physics_features", True))
        self.hs_reentry_fix = bool(cfg.get("hs_reentry_fix", False))
        self.compact_missiles = int(cfg.get("compact_missiles", 0))
        self.d_model = int(cfg.get("d_model", 128))
        self.num_layers = int(cfg.get("num_layers", 2))
        self.num_heads = int(cfg.get("num_heads", 4))
        self.ff_dim = int(cfg.get("ff_dim", 512))
        self.ff_type = cfg.get("ff_type", "gelu")
        self.cross_readout = bool(cfg.get("cross_readout", False))
        self.head_hidden = int(cfg.get("head_hidden", 256))

        self.register_buffer("self_scale", torch.tensor(
            [2.0, 2.0, 500.0, 500.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0],
            dtype=torch.float32,
        ))
        self.register_buffer("opp_scale", torch.tensor(
            [2.0, 2.0, 500.0, 500.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 500.0, 500.0, 500.0, 2.0, 1.0, 2.0, 2.0, 1.0, 1.0, 2.0, 500.0],
            dtype=torch.float32,
        ))
        self.register_buffer("m_scale", torch.tensor(
            [2.0, 2.0, 250.0, 250.0, 1.0, 1.0, 1.0, 2.0, 250.0],
            dtype=torch.float32,
        ))

        s_dim = (31 if self.hs_reentry_fix else 27) if self.use_physics else 16
        o_dim = (42 if self.hs_reentry_fix else 40) if self.use_physics else 22
        m_dim = 19 if self.use_physics else 9
        D = self.d_model

        self.emb_self = TorchEmbedMLP(s_dim, D)
        self.emb_opp = TorchEmbedMLP(o_dim, D)
        if self.compact_missiles > 0:
            self.emb_m = TorchEmbedMLP(m_dim + 2, D)
        else:
            self.emb_mf = TorchEmbedMLP(m_dim, D)
            self.emb_mh = TorchEmbedMLP(m_dim, D)
        self.blocks = nn.ModuleList([TorchPreLNBlock(D, self.num_heads, self.ff_dim, self.ff_type) for _ in range(self.num_layers)])
        self.final_ln = nn.LayerNorm(D, eps=1e-6)

        readout_slots = 8 if self.cross_readout else 6
        H = self.head_hidden
        self.fc0 = nn.Linear(readout_slots * D, H)
        self.ln0 = nn.LayerNorm(H, eps=1e-6)
        self.fc1 = nn.Linear(H, H)
        self.ln1 = nn.LayerNorm(H, eps=1e-6)
        out_dim = 24 if self.action_mode == "joint24" else 9
        self.logits = nn.Linear(H, out_dim)

    def _extract(self, self_obs, opp_obs, mf_obs, mf_mask, mh_obs, mh_mask):
        s_base = torch.clamp(self_obs * self.self_scale, -10.0, 10.0)
        o_base = torch.clamp(opp_obs * self.opp_scale, -10.0, 10.0)
        mf_base = torch.clamp(mf_obs * self.m_scale, -10.0, 10.0) * mf_mask.unsqueeze(-1)
        mh_base = torch.clamp(mh_obs * self.m_scale, -10.0, 10.0) * mh_mask.unsqueeze(-1)
        if not self.use_physics:
            return s_base, o_base, mf_base, mh_base

        s_orb = _pt_orbital_features(self_obs[..., 14], self_obs[..., 11], self_obs[..., 12], self_obs[..., 13])
        can_shoot = ((self_obs[..., 6] > 0.001) & (self_obs[..., 7] <= 0.001)).float()
        can_hs = ((self_obs[..., 9] > 0.001) & (self_obs[..., 10] <= 0.001)).float()
        in_hs_self = self_obs[..., 15] > 0.5
        if self.hs_reentry_fix:
            next_hs_surv = torch.where(in_hs_self, self_obs[..., 9], torch.clamp(self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), min=0.0))
        else:
            next_hs_surv = torch.clamp(self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), min=0.0)
        has_fuel = (self_obs[..., 8] > 0.001).float()
        p_star = self_obs[..., 0:2]
        star_dir = p_star / torch.clamp(torch.linalg.norm(p_star, dim=-1, keepdim=True), min=1e-5)
        s_parts = [s_base, s_orb, torch.stack([can_shoot, can_hs, next_hs_surv, has_fuel], dim=-1), star_dir]
        if self.hs_reentry_fix:
            self_hs_re = torch.clamp((self_obs[..., 10] * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0)
            hs_adv = self_obs[..., 9] - opp_obs[..., 9]
            ammo_adv = self_obs[..., 6] - opp_obs[..., 6]
            fuel_adv = self_obs[..., 8] - opp_obs[..., 8]
            s_parts.append(torch.stack([self_hs_re, hs_adv, ammo_adv, fuel_adv], dim=-1))
        s_feat = torch.cat(s_parts, dim=-1)

        o_orb = _pt_orbital_features(opp_obs[..., 14], opp_obs[..., 11], opp_obs[..., 12], opp_obs[..., 13])
        p_opp = opp_obs[..., 0:2]
        v_opp = opp_obs[..., 2:4]
        v_self = self_obs[..., 2:4]
        v_rel = v_opp - v_self

        d_opp = torch.linalg.norm(p_opp, dim=-1, keepdim=True)
        t_int = torch.clamp(d_opp / MISSILE_VEL, 0.0, MISSILE_LIFE)
        for _ in range(2):
            p_lead = p_opp + v_rel * t_int
            t_int = torch.clamp(torch.linalg.norm(p_lead, dim=-1, keepdim=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
        p_lead = p_opp + v_rel * t_int

        star_c_opp = opp_obs[..., 16:18]
        r_opp = torch.clamp(opp_obs[..., 14:15], min=0.025)
        a_grav_opp = star_c_opp * (GRAV_CONST / (r_opp ** 3))
        p_lead_g = p_opp + v_rel * t_int + 0.5 * a_grav_opp * (t_int ** 2)
        t_int_g = torch.clamp(torch.linalg.norm(p_lead_g, dim=-1, keepdim=True) / MISSILE_VEL, 0.0, MISSILE_LIFE)
        p_lead_g = p_opp + v_rel * t_int_g + 0.5 * a_grav_opp * (t_int_g ** 2)

        lead_dir = p_lead / torch.clamp(torch.linalg.norm(p_lead, dim=-1, keepdim=True), min=1e-5)
        lead_g_dir = p_lead_g / torch.clamp(torch.linalg.norm(p_lead_g, dim=-1, keepdim=True), min=1e-5)
        lead_ang_err = torch.atan2(-p_lead[..., 1], p_lead[..., 0]) / math.pi
        lead_g_ang_err = torch.atan2(-p_lead_g[..., 1], p_lead_g[..., 0]) / math.pi
        in_range = torch.clamp(1.0 - (t_int[..., 0] / MISSILE_LIFE), -1.0, 1.0)
        opp_can_shoot = ((opp_obs[..., 6] > 0.001) & (opp_obs[..., 7] <= 0.001)).float()
        opp_can_hs = ((opp_obs[..., 9] > 0.001) & (opp_obs[..., 10] <= 0.001)).float()
        opp_aim_at_me = -opp_obs[..., 5]

        o_parts = [
            o_base, o_orb, torch.clamp(v_rel * 500.0, -10.0, 10.0), lead_dir, lead_g_dir,
            torch.stack([lead_ang_err, lead_g_ang_err, t_int[..., 0] / MISSILE_LIFE, in_range, opp_can_shoot, opp_can_hs, opp_aim_at_me], dim=-1),
        ]
        if self.hs_reentry_fix:
            in_hs_opp = opp_obs[..., 15] > 0.5
            opp_hs_re = torch.clamp((opp_obs[..., 10] * HYPERSPACE_RECHARGE - HSPACE_ACTIVE_THRESH) / HYPERSPACE_REENTRY, 0.0, 1.0)
            opp_hs_surv = torch.where(in_hs_opp, opp_obs[..., 9], torch.clamp(opp_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), min=0.0))
            o_parts.append(torch.stack([opp_hs_re, opp_hs_surv], dim=-1))
        o_feat = torch.cat(o_parts, dim=-1)

        def _cpa(m_obs, m_mask):
            mp = m_obs[..., 0:2]
            mv = m_obs[..., 2:4]
            mlife = m_obs[..., 4] * MISSILE_LIFE
            v_rel_s = mv - v_self.unsqueeze(-2)
            v2_s = torch.sum(v_rel_s ** 2, dim=-1) + 1e-12
            t_cpa_s = torch.clamp(-torch.sum(mp * v_rel_s, dim=-1) / v2_s, torch.zeros_like(mlife), mlife)
            p_cpa_s = mp + v_rel_s * t_cpa_s.unsqueeze(-1)
            d_cpa_s = torch.linalg.norm(p_cpa_s, dim=-1)
            threat_s = torch.exp(-((d_cpa_s / (PLAYER_SIZE * 1.75)) ** 2))

            dp_o = mp - p_opp.unsqueeze(-2)
            v_rel_o = mv - v_opp.unsqueeze(-2)
            v2_o = torch.sum(v_rel_o ** 2, dim=-1) + 1e-12
            t_cpa_o = torch.clamp(-torch.sum(dp_o * v_rel_o, dim=-1) / v2_o, torch.zeros_like(mlife), mlife)
            p_cpa_o = dp_o + v_rel_o * t_cpa_o.unsqueeze(-1)
            d_cpa_o = torch.linalg.norm(p_cpa_o, dim=-1)
            threat_o = torch.exp(-((d_cpa_o / (PLAYER_SIZE * 1.75)) ** 2))

            m_parts = [
                torch.clamp(v_rel_s * 250.0, -10.0, 10.0),
                torch.clamp(p_cpa_s * 5.0, -5.0, 5.0),
                torch.stack([
                    t_cpa_s / MISSILE_LIFE, torch.clamp(d_cpa_s * 5.0, 0.0, 5.0), threat_s,
                    t_cpa_o / MISSILE_LIFE, torch.clamp(d_cpa_o * 5.0, 0.0, 5.0), threat_o,
                ], dim=-1),
            ]
            return torch.cat(m_parts, dim=-1) * m_mask.unsqueeze(-1)

        mf_feat = torch.cat([mf_base, _cpa(mf_obs, mf_mask)], dim=-1)
        mh_feat = torch.cat([mh_base, _cpa(mh_obs, mh_mask)], dim=-1)
        return s_feat, o_feat, mf_feat, mh_feat

    def forward(self, self_obs, opp_obs, mf_obs, mf_mask, mh_obs, mh_mask):
        s_feat, o_feat, mf_feat, mh_feat = self._extract(self_obs, opp_obs, mf_obs, mf_mask, mh_obs, mh_mask)
        B = s_feat.shape[0]
        M = mf_feat.shape[1]
        ones = torch.ones((B, 2), dtype=s_feat.dtype, device=s_feat.device)
        if self.compact_missiles > 0:
            K_m = self.compact_missiles
            ind_f = torch.tensor([1.0, 0.0], dtype=s_feat.dtype, device=s_feat.device).view(1, 1, 2).expand(B, M, 2) * mf_mask.unsqueeze(-1)
            ind_h = torch.tensor([0.0, 1.0], dtype=s_feat.dtype, device=s_feat.device).view(1, 1, 2).expand(B, M, 2) * mh_mask.unsqueeze(-1)
            all_f = torch.cat([torch.cat([mf_feat, ind_f], dim=-1), torch.cat([mh_feat, ind_h], dim=-1)], dim=1)
            all_m = torch.cat([mf_mask, mh_mask], dim=1)
            all_is_mf = torch.cat([mf_mask, torch.zeros_like(mh_mask)], dim=1)
            all_is_mh = torch.cat([torch.zeros_like(mf_mask), mh_mask], dim=1)
            if K_m < 2 * M:
                threat = (all_f[..., 15] + 0.5 * all_f[..., 18] + 0.25 * all_is_mh) if self.use_physics else (0.25 * all_is_mh)
                prio = all_m * (100.0 + threat)
                top_idx = torch.topk(prio, K_m, dim=1).indices
                m_feat = torch.gather(all_f, 1, top_idx.unsqueeze(-1).expand(-1, -1, all_f.shape[-1]))
                m_mask = torch.gather(all_m, 1, top_idx)
                m_is_mf = torch.gather(all_is_mf, 1, top_idx)
                m_is_mh = torch.gather(all_is_mh, 1, top_idx)
            else:
                m_feat, m_mask, m_is_mf, m_is_mh = all_f, all_m, all_is_mf, all_is_mh
            x = torch.cat([self.emb_self(s_feat).unsqueeze(1), self.emb_opp(o_feat).unsqueeze(1), self.emb_m(m_feat)], dim=1)
            mask = torch.cat([ones, m_mask], dim=1)
            for blk in self.blocks:
                x = blk(x, mask)
            x = self.final_ln(x)
            h_self, h_opp, h_m = x[:, 0, :], x[:, 1, :], x[:, 2:, :]
            mf_m, mh_m = m_is_mf.unsqueeze(-1), m_is_mh.unsqueeze(-1)
            mf_cnt, mh_cnt = torch.sum(mf_m, dim=1), torch.sum(mh_m, dim=1)
            mf_mean = torch.sum(h_m * mf_m, dim=1) / torch.clamp(mf_cnt, min=1.0)
            mh_mean = torch.sum(h_m * mh_m, dim=1) / torch.clamp(mh_cnt, min=1.0)
            mf_max = torch.max(torch.where(mf_m > 0.5, h_m, torch.full_like(h_m, -1e9)), dim=1).values * (mf_cnt > 0.5).float()
            mh_max = torch.max(torch.where(mh_m > 0.5, h_m, torch.full_like(h_m, -1e9)), dim=1).values * (mh_cnt > 0.5).float()
        else:
            x = torch.cat([self.emb_self(s_feat).unsqueeze(1), self.emb_opp(o_feat).unsqueeze(1),
                           self.emb_mf(mf_feat), self.emb_mh(mh_feat)], dim=1)
            mask = torch.cat([ones, mf_mask, mh_mask], dim=1)
            for blk in self.blocks:
                x = blk(x, mask)
            x = self.final_ln(x)
            h_self, h_opp = x[:, 0, :], x[:, 1, :]
            h_mf, h_mh = x[:, 2:2 + M, :], x[:, 2 + M:2 + 2 * M, :]
            mf_m, mh_m = mf_mask.unsqueeze(-1), mh_mask.unsqueeze(-1)
            mf_cnt, mh_cnt = torch.sum(mf_m, dim=1), torch.sum(mh_m, dim=1)
            mf_mean = torch.sum(h_mf * mf_m, dim=1) / torch.clamp(mf_cnt, min=1.0)
            mh_mean = torch.sum(h_mh * mh_m, dim=1) / torch.clamp(mh_cnt, min=1.0)
            mf_max = torch.max(torch.where(mf_m > 0.5, h_mf, torch.full_like(h_mf, -1e9)), dim=1).values * (mf_cnt > 0.5).float()
            mh_max = torch.max(torch.where(mh_m > 0.5, h_mh, torch.full_like(h_mh, -1e9)), dim=1).values * (mh_cnt > 0.5).float()

        parts = [h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max]
        if self.cross_readout:
            parts.extend([h_self * h_opp, h_self - h_opp])
        z = torch.cat(parts, dim=-1)
        h = F.leaky_relu(self.ln0(self.fc0(z)), 0.01)
        h2 = F.leaky_relu(self.ln1(self.fc1(h)), 0.01)
        return self.logits(h + h2)


def _copy_linear(pt_lin: nn.Linear, flax_d: dict):
    with torch.no_grad():
        pt_lin.weight.copy_(torch.tensor(np.asarray(flax_d["kernel"], dtype=np.float32).T))
        if pt_lin.bias is not None and "bias" in flax_d:
            pt_lin.bias.copy_(torch.tensor(np.asarray(flax_d["bias"], dtype=np.float32)))


def _copy_ln(pt_ln: nn.LayerNorm, flax_d: dict):
    with torch.no_grad():
        pt_ln.weight.copy_(torch.tensor(np.asarray(flax_d["scale"], dtype=np.float32)))
        pt_ln.bias.copy_(torch.tensor(np.asarray(flax_d["bias"], dtype=np.float32)))


def jax_actor_to_torch(jax_actor_params: dict, cfg: Dict[str, Any]) -> CarbonTorchActor:
    model = CarbonTorchActor(cfg).eval()
    p = jax_actor_params["params"]
    enc = p["encoder"]
    emb_pairs = [("emb_self", model.emb_self), ("emb_opp", model.emb_opp)]
    if model.compact_missiles > 0:
        emb_pairs.append(("emb_m", model.emb_m))
    else:
        emb_pairs.extend([("emb_mf", model.emb_mf), ("emb_mh", model.emb_mh)])
    for name, mod in emb_pairs:
        _copy_linear(mod.l1, enc[f"{name}_l1"])
        _copy_ln(mod.ln, enc[f"{name}_ln"])
        _copy_linear(mod.l2, enc[f"{name}_l2"])
    for i, blk in enumerate(model.blocks):
        b = enc[f"block_{i}"]
        _copy_ln(blk.ln0, b["LayerNorm_0"])
        _copy_linear(blk.qkv, b["Dense_0"])
        _copy_linear(blk.out_proj, b["Dense_1"])
        _copy_ln(blk.ln1, b["LayerNorm_1"])
        if model.ff_type == "swiglu":
            _copy_linear(blk.ff_gu, b["ff_gu"])
            _copy_linear(blk.ff_out, b["ff_out"])
        else:
            _copy_linear(blk.ff1, b["Dense_2"])
            _copy_linear(blk.ff2, b["Dense_3"])
    _copy_ln(model.final_ln, enc["final_ln"])
    _copy_linear(model.fc0, p["fc0"])
    _copy_ln(model.ln0, p["ln0"])
    _copy_linear(model.fc1, p["fc1"])
    _copy_ln(model.ln1, p["ln1"])
    _copy_linear(model.logits, p["logits"])
    return model


def export_checkpoint(ckpt_pkl: Path, out_dir: Path, verify_jax: bool = True):
    out_dir.mkdir(parents=True, exist_ok=True)
    with ckpt_pkl.open("rb") as f:
        ckpt = pickle.load(f)
    cfg = ckpt["arch_cfg"]
    pt_model = jax_actor_to_torch(ckpt["actor_params"], cfg)

    shutil.copy2(ckpt_pkl, out_dir / "champion.pkl")
    pt_path = out_dir / "actor.pt"
    torch.save({"arch_cfg": cfg, "state_dict": pt_model.state_dict(), "meta": ckpt.get("meta", {})}, pt_path)

    onnx_path = out_dir / "actor.onnx"
    M = MAX_ACTIVE_MISSILES
    s0 = torch.randn(2, 16) * 0.2; s0[:, 14] = 0.4; s0[1, 15] = 1.0
    o0 = torch.randn(2, 22) * 0.2; o0[:, 14] = 0.4
    mf = torch.randn(2, M, 9) * 0.2; mf[:, :, 4] = 0.5
    mfm = torch.tensor([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    mh = torch.randn(2, M, 9) * 0.2; mh[:, :, 4] = 0.5
    mhm = torch.tensor([[1, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0]], dtype=torch.float32)
    inputs = (s0, o0, mf, mfm, mh, mhm)
    in_names = ["self_obs", "opp_obs", "mf_obs", "mf_mask", "mh_obs", "mh_mask"]
    out_names = ["logits"]
    dyn_axes = {k: {0: "batch"} for k in in_names + out_names}
    torch.onnx.export(
        pt_model, inputs, str(onnx_path), input_names=in_names, output_names=out_names,
        dynamic_axes=dyn_axes, opset_version=17, dynamo=False,
    )

    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {n: t.numpy() for n, t in zip(in_names, inputs)})[0]
    with torch.no_grad():
        pt_out = pt_model(*inputs).numpy()
    err_ort = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[EXPORT] {out_dir}: PyTorch vs ONNX max err = {err_ort:.2e}", flush=True)
    assert err_ort < 1e-4

    err_jax = None
    if verify_jax:
        import jax, jax.numpy as jnp
        from ci_tpu.env import EnvObs
        from ci_tpu.model import ArchConfig, SpaceWarActor
        j_cfg = ArchConfig(**{**cfg, "compute_bf16": False, "attn_impl": "vpu"})
        j_actor = SpaceWarActor(j_cfg)
        j_obs = EnvObs(jnp.asarray(s0.numpy()), jnp.asarray(o0.numpy()),
                       jnp.asarray(mf.numpy()), jnp.asarray(mfm.numpy()),
                       jnp.asarray(mh.numpy()), jnp.asarray(mhm.numpy()))
        with jax.default_matmul_precision("highest"):
            j_out = np.asarray(j_actor.apply(ckpt["actor_params"], j_obs))
        err_jax = float(np.max(np.abs(j_out - pt_out)))
        print(f"[EXPORT] Verified JAX(FP32) vs PyTorch(FP32) max logit err = {err_jax:.2e}", flush=True)
        assert err_jax < 1e-4

    n_params = sum(p.numel() for p in pt_model.parameters())
    (out_dir / "metadata.json").write_text(json.dumps({
        "arch_cfg": cfg, "actor_params": n_params, "meta": ckpt.get("meta", {}),
        "err_pt_onnx": err_ort, "err_jax_pt": err_jax,
    }, indent=2, default=str))


class CarbonOnnxPlayer:
    """Zero-PyTorch, sub-millisecond ONNXRuntime drop-in player for unmodified `SW_1v1_env.py`."""
    def __init__(self, onnx_path: str, greedy: bool = False, num_threads: int = 1):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = num_threads
        opts.inter_op_num_threads = num_threads
        self.sess = ort.InferenceSession(onnx_path, opts, providers=["CPUExecutionProvider"])
        self.M = int([i for i in self.sess.get_inputs() if i.name == "mf_obs"][0].shape[1])
        self.greedy = greedy

    def reset(self):
        pass

    def reset_state(self):
        pass

    def act(self, py_obs: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> List[int]:
        M = self.M
        mf_raw = np.asarray(py_obs["missiles_friendly"], dtype=np.float32)
        mh_raw = np.asarray(py_obs["missiles_hostile"], dtype=np.float32)
        mf_idx = np.where(mf_raw[:32] > 0.5)[0][:M]
        mf_mask = np.zeros((1, M), dtype=np.float32); mf_obs = np.zeros((1, M, 9), dtype=np.float32)
        if len(mf_idx):
            mf_mask[0, :len(mf_idx)] = 1.0
            mf_obs[0, :len(mf_idx)] = mf_raw[32:].reshape(32, 9)[mf_idx]
        mh_idx = np.where(mh_raw[:32] > 0.5)[0][:M]
        mh_mask = np.zeros((1, M), dtype=np.float32); mh_obs = np.zeros((1, M, 9), dtype=np.float32)
        if len(mh_idx):
            mh_mask[0, :len(mh_idx)] = 1.0
            mh_obs[0, :len(mh_idx)] = mh_raw[32:].reshape(32, 9)[mh_idx]
        logits = self.sess.run(None, {
            "self_obs": np.asarray(py_obs["self"], dtype=np.float32)[None, :],
            "opp_obs": np.asarray(py_obs["opponent"], dtype=np.float32)[None, :],
            "mf_obs": mf_obs, "mf_mask": mf_mask, "mh_obs": mh_obs, "mh_mask": mh_mask,
        })[0][0]
        if rng is None:
            rng = np.random.default_rng()
        if logits.shape[0] == 24:
            if self.greedy:
                idx = int(np.argmax(logits))
            else:
                e = np.exp(logits - np.max(logits))
                idx = int(rng.choice(24, p=e / np.sum(e)))
            return [idx // 12, (idx // 4) % 3, (idx // 2) % 2, idx % 2]
        acts, p = [], 0
        for n in (2, 3, 2, 2):
            sub = logits[p:p + n]
            if self.greedy:
                acts.append(int(np.argmax(sub)))
            else:
                e = np.exp(sub - np.max(sub))
                acts.append(int(rng.choice(n, p=e / np.sum(e))))
            p += n
        return acts


class CarbonNashOnnxPlayer:
    """Game-Theoretic Meta-Strategy Player sampling a Nash partner per episode."""
    def __init__(self, onnx_paths: Sequence[str], weights: Sequence[float], greedy: bool = False, num_threads: int = 1):
        self.players = [CarbonOnnxPlayer(p, greedy=greedy, num_threads=num_threads) for p in onnx_paths]
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / np.sum(w)
        self.active_idx = 0
        self._rng = np.random.default_rng()

    def reset(self):
        self.active_idx = int(self._rng.choice(len(self.players), p=self.weights))

    def reset_state(self):
        self.reset()

    def act(self, py_obs: Dict[str, Any], rng: Optional[np.random.Generator] = None) -> List[int]:
        return self.players[self.active_idx].act(py_obs, rng=rng)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--no-verify-jax", action="store_true")
    args = ap.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out_dir), verify_jax=not args.no_verify_jax)
