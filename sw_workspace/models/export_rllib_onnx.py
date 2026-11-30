#!/usr/bin/env python3
"""
Exports any trained JAX SpaceWarActor checkpoint (.pkl) to:
  1. Standalone PyTorch nn.Module (.pt)
  2. Verified ONNX model (.onnx)
  3. Exact numerical verification (JAX vs PyTorch vs ONNX < 1e-4 max logit error)
"""
import argparse
import dataclasses
import json
import math
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content/sw_workspace")
from env.spacewar_jax import (
    GRAV_CONST,
    HYPERSPACE_CHARGES,
    MISSILE_LIFE,
    MISSILE_VEL,
    PLAYER_SIZE,
)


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
    def __init__(self, d_model: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.ln0 = nn.LayerNorm(d_model, eps=1e-6)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln1 = nn.LayerNorm(d_model, eps=1e-6)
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
        h2 = self.ff2(F.gelu(self.ff1(h2), approximate="none"))
        return x + h2


class TorchPostLNBlock(nn.Module):
    def __init__(self, d_model: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.d_model = d_model
        self.num_heads = num_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.ln0 = nn.LayerNorm(d_model, eps=1e-6)
        self.ff1 = nn.Linear(d_model, ff_dim)
        self.ff2 = nn.Linear(ff_dim, d_model)
        self.ln1 = nn.LayerNorm(d_model, eps=1e-6)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        H = self.num_heads
        hd = D // H
        qkv = self.qkv(x).view(B, L, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(hd)
        scores = torch.where((mask < 0.5)[:, None, None, :], torch.full_like(scores, -1e30), scores)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(B, L, D)
        x = self.ln0(x + self.out_proj(out))
        h2 = self.ff2(F.gelu(self.ff1(x), approximate="none"))
        return self.ln1(x + h2)


class TorchEmbedMLP(nn.Module):
    def __init__(self, in_dim: int, d_model: int):
        super().__init__()
        self.l1 = nn.Linear(in_dim, d_model)
        self.ln = nn.LayerNorm(d_model, eps=1e-6)
        self.l2 = nn.Linear(d_model, d_model)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.l2(F.gelu(self.ln(self.l1(z)), approximate="none"))


class SpaceWarTorchActor(nn.Module):
    """Exact PyTorch/ONNX mirror of models.improved_arch_jax.SpaceWarActor."""
    def __init__(self, cfg: Dict[str, Any]):
        super().__init__()
        self.cfg = cfg
        self.arch_type = cfg["arch_type"]
        self.action_mode = cfg["action_mode"]
        self.use_physics = cfg["use_physics_features"]
        self.d_model = cfg["d_model"]
        self.num_layers = cfg["num_layers"]
        self.num_heads = cfg["num_heads"]
        self.ff_dim = cfg["ff_dim"]
        self.head_hidden = cfg["head_hidden"]
        self.use_gru = cfg["use_gru"]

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

        s_dim = 27 if self.use_physics else 16
        o_dim = 40 if self.use_physics else 22
        m_dim = 19 if self.use_physics else 9
        D = self.d_model

        if self.arch_type == "orig":
            self.emb_self = nn.Linear(s_dim, D)
            self.emb_opp = nn.Linear(o_dim, D)
            self.emb_mf = nn.Linear(m_dim, D)
            self.emb_mh = nn.Linear(m_dim, D)
            self.blocks = nn.ModuleList([TorchPostLNBlock(D, self.num_heads, self.ff_dim) for _ in range(self.num_layers)])
            enc_out_dim = D
        else:
            self.emb_self = TorchEmbedMLP(s_dim, D)
            self.emb_opp = TorchEmbedMLP(o_dim, D)
            self.emb_mf = TorchEmbedMLP(m_dim, D)
            self.emb_mh = TorchEmbedMLP(m_dim, D)
            self.blocks = nn.ModuleList([TorchPreLNBlock(D, self.num_heads, self.ff_dim) for _ in range(self.num_layers)])
            self.final_ln = nn.LayerNorm(D, eps=1e-6)
            enc_out_dim = 6 * D

        H = self.head_hidden
        if self.use_gru:
            self.pre_gru = nn.Linear(enc_out_dim, H)
            self.pre_gru_ln = nn.LayerNorm(H, eps=1e-6)
            # Flax GRUCell equations: r = sig(Wir x + Whr h), z = sig(Wiz x + Whz h), n = tanh(Win x + r * (Whn h))
            self.gru_ir = nn.Linear(H, H)
            self.gru_iz = nn.Linear(H, H)
            self.gru_in = nn.Linear(H, H)
            self.gru_hr = nn.Linear(H, H, bias=False)
            self.gru_hz = nn.Linear(H, H, bias=False)
            self.gru_hn = nn.Linear(H, H)
            fc0_in = H
        else:
            fc0_in = enc_out_dim

        self.fc0 = nn.Linear(fc0_in, H)
        self.ln0 = nn.LayerNorm(H, eps=1e-6)
        self.fc1 = nn.Linear(H, H)
        self.ln1 = nn.LayerNorm(H, eps=1e-6)
        out_dim = 9 if self.action_mode == "multidiscrete" else 24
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
        next_hs_surv = torch.clamp(self_obs[..., 9] - (1.0 / HYPERSPACE_CHARGES), min=0.0)
        has_fuel = (self_obs[..., 8] > 0.001).float()
        p_star = self_obs[..., 0:2]
        star_dir = p_star / torch.clamp(torch.linalg.norm(p_star, dim=-1, keepdim=True), min=1e-5)
        s_feat = torch.cat([s_base, s_orb, torch.stack([can_shoot, can_hs, next_hs_surv, has_fuel], dim=-1), star_dir], dim=-1)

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

        o_feat = torch.cat([
            o_base, o_orb, torch.clamp(v_rel * 500.0, -10.0, 10.0), lead_dir, lead_g_dir,
            torch.stack([lead_ang_err, lead_g_ang_err, t_int[..., 0] / MISSILE_LIFE, in_range, opp_can_shoot, opp_can_hs, opp_aim_at_me], dim=-1),
        ], dim=-1)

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

            extra = torch.cat([
                torch.clamp(v_rel_s * 250.0, -10.0, 10.0),
                torch.clamp(p_cpa_s * 5.0, -5.0, 5.0),
                torch.stack([
                    t_cpa_s / MISSILE_LIFE, torch.clamp(d_cpa_s * 5.0, 0.0, 5.0), threat_s,
                    t_cpa_o / MISSILE_LIFE, torch.clamp(d_cpa_o * 5.0, 0.0, 5.0), threat_o,
                ], dim=-1),
            ], dim=-1)
            return extra * m_mask.unsqueeze(-1)

        mf_feat = torch.cat([mf_base, _cpa(mf_obs, mf_mask)], dim=-1)
        mh_feat = torch.cat([mh_base, _cpa(mh_obs, mh_mask)], dim=-1)
        return s_feat, o_feat, mf_feat, mh_feat

    def forward(self, self_obs, opp_obs, mf_obs, mf_mask, mh_obs, mh_mask, carry: Optional[torch.Tensor] = None):
        s_feat, o_feat, mf_feat, mh_feat = self._extract(self_obs, opp_obs, mf_obs, mf_mask, mh_obs, mh_mask)
        B = s_feat.shape[0]
        M = mf_feat.shape[1]

        e_s = self.emb_self(s_feat).unsqueeze(1)
        e_o = self.emb_opp(o_feat).unsqueeze(1)
        e_mf = self.emb_mf(mf_feat)
        e_mh = self.emb_mh(mh_feat)

        x = torch.cat([e_s, e_o, e_mf, e_mh], dim=1)
        ones = torch.ones((B, 1), dtype=s_feat.dtype, device=s_feat.device)
        mask = torch.cat([ones, ones, mf_mask, mh_mask], dim=1)

        for blk in self.blocks:
            x = blk(x, mask)

        if self.arch_type == "orig":
            m3 = mask.unsqueeze(-1)
            z = torch.sum(x * m3, dim=1) / torch.clamp(torch.sum(m3, dim=1), min=1.0)
        else:
            x = self.final_ln(x)
            h_self = x[:, 0, :]
            h_opp = x[:, 1, :]
            h_mf = x[:, 2:2 + M, :]
            h_mh = x[:, 2 + M:2 + 2 * M, :]
            mf_m = mf_mask.unsqueeze(-1)
            mh_m = mh_mask.unsqueeze(-1)
            mf_cnt = torch.sum(mf_m, dim=1)
            mh_cnt = torch.sum(mh_m, dim=1)
            mf_any = (mf_cnt > 0.5).float()
            mh_any = (mh_cnt > 0.5).float()
            mf_mean = torch.sum(h_mf * mf_m, dim=1) / torch.clamp(mf_cnt, min=1.0)
            mh_mean = torch.sum(h_mh * mh_m, dim=1) / torch.clamp(mh_cnt, min=1.0)
            mf_max = torch.max(torch.where(mf_m > 0.5, h_mf, torch.full_like(h_mf, -1e9)), dim=1).values * mf_any
            mh_max = torch.max(torch.where(mh_m > 0.5, h_mh, torch.full_like(h_mh, -1e9)), dim=1).values * mh_any
            z = torch.cat([h_self, h_opp, mf_mean, mf_max, mh_mean, mh_max], dim=-1)

        new_carry = carry
        if self.use_gru:
            z = F.leaky_relu(self.pre_gru_ln(self.pre_gru(z)), 0.01)
            if carry is None:
                carry = torch.zeros((B, self.head_hidden), dtype=z.dtype, device=z.device)
            r = torch.sigmoid(self.gru_ir(z) + self.gru_hr(carry))
            u = torch.sigmoid(self.gru_iz(z) + self.gru_hz(carry))
            n = torch.tanh(self.gru_in(z) + r * self.gru_hn(carry))
            new_carry = (1.0 - u) * n + u * carry
            z = new_carry

        h = F.leaky_relu(self.ln0(self.fc0(z)), 0.01)
        h2 = F.leaky_relu(self.ln1(self.fc1(h)), 0.01)
        h = (h + h2) if self.arch_type != "orig" else h2
        out_logits = self.logits(h)
        if self.use_gru:
            return out_logits, new_carry
        return out_logits


def _copy_linear(pt_lin: nn.Linear, flax_d: dict):
    with torch.no_grad():
        pt_lin.weight.copy_(torch.tensor(np.asarray(flax_d["kernel"], dtype=np.float32).T))
        if pt_lin.bias is not None and "bias" in flax_d:
            pt_lin.bias.copy_(torch.tensor(np.asarray(flax_d["bias"], dtype=np.float32)))


def _copy_ln(pt_ln: nn.LayerNorm, flax_d: dict):
    with torch.no_grad():
        pt_ln.weight.copy_(torch.tensor(np.asarray(flax_d["scale"], dtype=np.float32)))
        pt_ln.bias.copy_(torch.tensor(np.asarray(flax_d["bias"], dtype=np.float32)))


def jax_actor_to_torch(jax_actor_params: dict, cfg: Dict[str, Any]) -> SpaceWarTorchActor:
    model = SpaceWarTorchActor(cfg).eval()
    p = jax_actor_params["params"]
    enc = p["encoder"]

    if cfg["arch_type"] == "orig":
        _copy_linear(model.emb_self, enc["Dense_0"])
        _copy_linear(model.emb_opp, enc["Dense_1"])
        _copy_linear(model.emb_mf, enc["Dense_2"])
        _copy_linear(model.emb_mh, enc["Dense_3"])
        for i, blk in enumerate(model.blocks):
            b = enc[f"block_{i}"]
            _copy_linear(blk.qkv, b["Dense_0"])
            _copy_linear(blk.out_proj, b["Dense_1"])
            _copy_ln(blk.ln0, b["LayerNorm_0"])
            _copy_linear(blk.ff1, b["Dense_2"])
            _copy_linear(blk.ff2, b["Dense_3"])
            _copy_ln(blk.ln1, b["LayerNorm_1"])
    else:
        for name, mod in [
            ("emb_self", model.emb_self),
            ("emb_opp", model.emb_opp),
            ("emb_mf", model.emb_mf),
            ("emb_mh", model.emb_mh),
        ]:
            _copy_linear(mod.l1, enc[f"{name}_l1"])
            _copy_ln(mod.ln, enc[f"{name}_ln"])
            _copy_linear(mod.l2, enc[f"{name}_l2"])
        for i, blk in enumerate(model.blocks):
            b = enc[f"block_{i}"]
            _copy_ln(blk.ln0, b["LayerNorm_0"])
            _copy_linear(blk.qkv, b["Dense_0"])
            _copy_linear(blk.out_proj, b["Dense_1"])
            _copy_ln(blk.ln1, b["LayerNorm_1"])
            _copy_linear(blk.ff1, b["Dense_2"])
            _copy_linear(blk.ff2, b["Dense_3"])
        _copy_ln(model.final_ln, enc["final_ln"])

    if cfg["use_gru"]:
        _copy_linear(model.pre_gru, p["pre_gru"])
        _copy_ln(model.pre_gru_ln, p["pre_gru_ln"])
        g = p["gru"]
        _copy_linear(model.gru_ir, g["ir"])
        _copy_linear(model.gru_iz, g["iz"])
        _copy_linear(model.gru_in, g["in"])
        _copy_linear(model.gru_hr, g["hr"])
        _copy_linear(model.gru_hz, g["hz"])
        _copy_linear(model.gru_hn, g["hn"])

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

    # Save PyTorch checkpoint
    pt_path = out_dir / "actor.pt"
    torch.save({"arch_cfg": cfg, "state_dict": pt_model.state_dict(), "meta": ckpt.get("meta", {})}, pt_path)

    # Export ONNX
    onnx_path = out_dir / "actor.onnx"
    s0 = torch.randn(2, 16) * 0.2
    o0 = torch.randn(2, 22) * 0.2
    mf = torch.randn(2, 8, 9) * 0.2
    mfm = torch.tensor([[1, 1, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0]], dtype=torch.float32)
    mh = torch.randn(2, 8, 9) * 0.2
    mhm = torch.tensor([[1, 0, 0, 0, 0, 0, 0, 0], [1, 1, 1, 0, 0, 0, 0, 0]], dtype=torch.float32)
    # Set positive star_dist & life so physics features are realistic
    s0[:, 14] = 0.4
    o0[:, 14] = 0.4
    mf[:, :, 4] = 0.5
    mh[:, :, 4] = 0.5

    if cfg["use_gru"]:
        c0 = torch.zeros(2, cfg["head_hidden"])
        inputs = (s0, o0, mf, mfm, mh, mhm, c0)
        in_names = ["self_obs", "opp_obs", "mf_obs", "mf_mask", "mh_obs", "mh_mask", "carry"]
        out_names = ["logits", "new_carry"]
    else:
        inputs = (s0, o0, mf, mfm, mh, mhm)
        in_names = ["self_obs", "opp_obs", "mf_obs", "mf_mask", "mh_obs", "mh_mask"]
        out_names = ["logits"]

    dyn_axes = {k: {0: "batch"} for k in in_names + out_names}
    torch.onnx.export(
        pt_model, inputs, str(onnx_path),
        input_names=in_names, output_names=out_names,
        dynamic_axes=dyn_axes, opset_version=17,
        dynamo=False,
    )

    # Verify ONNX vs PyTorch
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {name: t.numpy() for name, t in zip(in_names, inputs)}
    ort_out = sess.run(None, feed)
    with torch.no_grad():
        pt_out = pt_model(*inputs)
    pt_logits = pt_out[0].numpy() if cfg["use_gru"] else pt_out.numpy()
    err_ort = float(np.max(np.abs(pt_logits - ort_out[0])))
    print(f"Exported {pt_path} & {onnx_path} | PyTorch vs ONNX max err = {err_ort:.2e}")
    assert err_ort < 1e-4, f"ONNX mismatch: {err_ort}"

    if verify_jax:
        import jax
        import jax.numpy as jnp
        from env.spacewar_jax import EnvObs
        from models.improved_arch_jax import ArchConfig, SpaceWarActor
        jax.config.update("jax_default_matmul_precision", "highest")
        j_cfg_fp32 = ArchConfig(**{**cfg, "compute_bf16": False})
        j_actor_fp32 = SpaceWarActor(j_cfg_fp32)
        j_obs = EnvObs(
            self_obs=jnp.asarray(s0.numpy()), opp_obs=jnp.asarray(o0.numpy()),
            mf_obs=jnp.asarray(mf.numpy()), mf_mask=jnp.asarray(mfm.numpy()),
            mh_obs=jnp.asarray(mh.numpy()), mh_mask=jnp.asarray(mhm.numpy()),
        )
        j_c = jnp.asarray(c0.numpy()) if cfg["use_gru"] else None
        j_logits_fp32, _ = j_actor_fp32.apply(ckpt["actor_params"], j_obs, carry=j_c)
        err_jax = float(np.max(np.abs(np.asarray(j_logits_fp32) - pt_logits)))
        print(f"Verified JAX(FP32) vs PyTorch(FP32) max logit err = {err_jax:.2e}")
        assert err_jax < 1e-4, f"JAX(FP32) vs PyTorch mismatch: {err_jax}"
        if cfg.get("compute_bf16", False):
            j_actor_bf16 = SpaceWarActor(ArchConfig(**cfg))
            j_logits_bf16, _ = j_actor_bf16.apply(ckpt["actor_params"], j_obs, carry=j_c)
            err_bf16 = float(np.max(np.abs(np.asarray(j_logits_bf16) - pt_logits)))
            print(f"Info: JAX(BF16) vs PyTorch(FP32) max logit diff = {err_bf16:.2e}")

    (out_dir / "metadata.json").write_text(json.dumps({"arch_cfg": cfg, "meta": ckpt.get("meta", {})}, indent=2, default=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--no-verify-jax", action="store_true")
    args = parser.parse_args()
    export_checkpoint(Path(args.ckpt), Path(args.out_dir), verify_jax=not args.no_verify_jax)
