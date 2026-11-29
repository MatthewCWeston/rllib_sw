"""
Pure-PyTorch port of the RLlib module used by this repo (classes/attention_encoder.py:
AttentionPPOCatalog + DeterministicTorchModule): attention encoder over {missiles_friendly, missiles_hostile,
opponent, self} tokens with ObsNorm, one SimpleTransformerLayer with *seeded* dropout, masked mean pooling,
and LayerNorm + LeakyReLU MLP heads. Parameter names match the RLlib state dict, so release checkpoints load
as-is and trained nets export back to the RLlib checkpoint format (module_state.pkl).

The forward pass is functional over *stacked* parameters (leading network dim G) so that G different league
members can be evaluated in one batched call. A single network is G=1.
"""
import math
import os
import pickle
import json
import shutil
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

KEYS = ("missiles_friendly", "missiles_hostile", "opponent", "self")
IN_DIMS = {"missiles_friendly": 9, "missiles_hostile": 9, "opponent": 22, "self": 16}
TOKEN_OFFSET = {"missiles_friendly": 0, "missiles_hostile": 32, "opponent": 64, "self": 65}  # as in RLlib (sorted keys)
ACTION_NVEC = (2, 3, 2, 2)
N_LOGITS = sum(ACTION_NVEC)
OPP_ID_KEY = "CRITIC_ONLY_opponent_id"


# ----------------------------------------------------------------------------------------- seeded dropout
def _mask_gen(h, ids, p: float):
    for i in ids:
        h = (h * 1000003 + i) & 0x7FFFFFFF
        h = ((h ^ (h >> 13)) * 0x5BD1E995) & 0x7FFFFFFF
        h = h ^ (h >> 15)
    h = (h * 1000003 + 0x9E3779B) & 0x7FFFFFFF
    h = ((h ^ (h >> 13)) * 0x5BD1E995) & 0x7FFFFFFF
    h = h ^ (h >> 15)
    return (h & 0xFFFFFF) >= p * 2 ** 24


_mask_gen_c = torch.compile(_mask_gen, dynamic=True)


def _dropout_apply(x, h, ids, p: float):
    """x * mask / (1 - p) as one fused kernel (same values as the original: mask*x is exact, then / (1 - p))."""
    return torch.where(_mask_gen(h, ids, p), x / (1 - p), torch.zeros((), dtype=x.dtype, device=x.device))


_dropout_apply_c = torch.compile(_dropout_apply, dynamic=True)
torch._dynamo.config.recompile_limit = max(getattr(torch._dynamo.config, "recompile_limit", 8), 64)


class _SeededDropoutFn(torch.autograd.Function):
    """Fused seeded dropout; the backward recomputes the (cheap) hash mask instead of storing it."""

    @staticmethod
    def forward(ctx, x, p, h, *ids):
        ctx.p = p
        ctx.save_for_backward(h, *ids)
        return _dropout_apply_c(x.detach(), h, list(ids), p)

    @staticmethod
    def backward(ctx, g):
        h, *ids = ctx.saved_tensors
        return (_dropout_apply_c(g.detach().contiguous(), h, list(ids), ctx.p), None, None) + (None,) * len(ids)


FUSED_DROPOUT = True


def seeded_dropout(x, ids, p, seeds, compiled=True):
    """Identical to classes.attention_encoder.seeded_dropout: masks are a hash of (seed, ids)."""
    if seeds is None or p == 0:
        return x
    h = seeds.view(-1, *[1] * (x.dim() - 1)).to(torch.int64)
    ids = [i.to(torch.int64) if torch.is_tensor(i) else torch.tensor(i, dtype=torch.int64, device=x.device) for i in ids]
    if FUSED_DROPOUT and compiled:
        return _SeededDropoutFn.apply(x, p, h, *ids)
    fn = _mask_gen_c if compiled else _mask_gen
    return x * fn(h, ids, p) / (1 - p)


# ----------------------------------------------------------------------------------------- module (params)
class ObsNormBuffers(nn.Module):
    def __init__(self):
        super().__init__()
        for k, d in IN_DIMS.items():
            self.register_buffer(f"{k}_count", torch.zeros(d))
            self.register_buffer(f"{k}_mean", torch.zeros(d))
            self.register_buffer(f"{k}_var", torch.ones(d))


class Layer(nn.Module):
    def __init__(self, D, H, ff):
        super().__init__()
        self.mha = nn.MultiheadAttention(D, H, batch_first=True)
        self.norm_attn, self.norm_ff = nn.LayerNorm(D), nn.LayerNorm(D)
        self.l1, self.l2 = nn.Linear(D, ff), nn.Linear(ff, D)


class Encoder(nn.Module):
    def __init__(self, D, H, ff, n_ids=0):
        super().__init__()
        self.mha = nn.ModuleList([Layer(D, H, ff)])
        embs = {k: nn.Linear(d, D) for k, d in IN_DIMS.items()}
        if n_ids:
            embs[OPP_ID_KEY] = nn.Embedding(n_ids, D)
            nn.init.uniform_(embs[OPP_ID_KEY].weight, a=-.01, b=.01)
        self.embs = nn.ModuleDict(embs)
        self.obs_norm = ObsNormBuffers()


class Head(nn.Module):
    def __init__(self, D, hid, out):
        super().__init__()
        self.net = nn.Module()
        layers, d = [], D
        for h in hid:
            layers += [nn.Linear(d, h), nn.LayerNorm(h, eps=1e-3), nn.LeakyReLU()]  # RLlib MLP uses eps=1e-3
            d = h
        layers.append(nn.Linear(d, out))
        self.net.mlp = nn.Sequential(*layers)
        self.register_buffer("log_std_clip_param_const", torch.tensor([20.0]))


class SWNet(nn.Module):
    """Actor-critic with RLlib-compatible parameter names."""

    def __init__(self, D=128, H=4, ff=1024, hid=(256, 256), dropout=0.1, n_ids=0):
        super().__init__()
        self.cfg = dict(D=D, H=H, ff=ff, hid=tuple(hid), dropout=dropout, n_ids=n_ids)
        self.encoder = nn.Module()
        self.encoder.actor_encoder = Encoder(D, H, ff)
        self.encoder.critic_encoder = Encoder(D, H, ff, n_ids=n_ids)
        self.pi = Head(D, hid, N_LOGITS)
        self.vf = Head(D, hid, 1)

    # -------------------------------------------------------------- params as dicts
    def actor_params(self):
        sd = dict(self.named_parameters())
        sd.update(dict(self.named_buffers()))
        return {k: v for k, v in sd.items() if k.startswith("encoder.actor_encoder.") or k.startswith("pi.net.")}

    def critic_params(self):
        sd = dict(self.named_parameters())
        sd.update(dict(self.named_buffers()))
        return {k: v for k, v in sd.items() if k.startswith("encoder.critic_encoder.") or k.startswith("vf.net.")}

    # -------------------------------------------------------------- RLlib checkpoint I/O
    @staticmethod
    def from_rllib(path, device="cpu", n_ids=None):
        path = _module_dir(path)
        ctor = pickle.load(open(os.path.join(path, "class_and_ctor_args.pkl"), "rb"))
        mc = ctor["ctor_args_and_kwargs"][1]["model_config"]
        state = pickle.load(open(os.path.join(path, "module_state.pkl"), "rb"))
        ids = state.get(f"encoder.critic_encoder.embs.{OPP_ID_KEY}.weight")
        if n_ids is None:
            n_ids = 0 if ids is None else ids.shape[0]
        net = SWNet(D=mc["attention_emb_dim"], ff=mc["attn_ff_dim"], hid=tuple(mc["head_fcnet_hiddens"]),
                    dropout=mc.get("dropout", 0.1), n_ids=n_ids)
        sd = {k: torch.as_tensor(np.asarray(v)) for k, v in state.items()}
        if ids is not None and n_ids != ids.shape[0]:
            sd.pop(f"encoder.critic_encoder.embs.{OPP_ID_KEY}.weight")
        missing, unexpected = net.load_state_dict(sd, strict=False)
        missing = [m for m in missing if OPP_ID_KEY not in m]
        assert not missing and not unexpected, (missing, unexpected)
        return net.to(device)

    def export_rllib(self, out_dir, template_dir):
        """Write an RLlib RLModule checkpoint (loadable with RLModule.from_checkpoint and the repo's scripts).
        template_dir: a release checkpoint dir to take class_and_ctor_args.pkl/metadata.json from."""
        template_dir = _module_dir(template_dir)
        os.makedirs(out_dir, exist_ok=True)
        ctor = pickle.load(open(os.path.join(template_dir, "class_and_ctor_args.pkl"), "rb"))
        kw = ctor["ctor_args_and_kwargs"][1]
        mc = dict(kw["model_config"])
        mc.update({"attention_emb_dim": self.cfg["D"], "attn_ff_dim": self.cfg["ff"],
                   "head_fcnet_hiddens": tuple(self.cfg["hid"]), "dropout": self.cfg["dropout"],
                   "normalize_observations": True})
        kw["model_config"] = mc
        if True:  # export with the plain observation space (the critic's opponent-id embedding is training-only)
            import gymnasium as gym
            obs = kw["observation_space"]
            if OPP_ID_KEY in obs.spaces:
                kw["observation_space"] = gym.spaces.Dict({k: v for k, v in obs.spaces.items() if k != OPP_ID_KEY})
        pickle.dump(ctor, open(os.path.join(out_dir, "class_and_ctor_args.pkl"), "wb"))
        shutil.copy(os.path.join(template_dir, "metadata.json"), os.path.join(out_dir, "metadata.json"))
        state = {k: v.detach().cpu().numpy() for k, v in self.state_dict().items() if OPP_ID_KEY not in k}
        pickle.dump(state, open(os.path.join(out_dir, "module_state.pkl"), "wb"))


def _module_dir(path):
    if os.path.isfile(os.path.join(path, "module_state.pkl")):
        return path
    p = os.path.join(path, "learner_group", "learner", "rl_module", "my_policy")
    assert os.path.isfile(os.path.join(p, "module_state.pkl")), f"no RLModule checkpoint under {path}"
    return p


def stack_params(param_dicts):
    """List of G param dicts -> dict of (G, ...) tensors."""
    return {k: torch.stack([p[k] for p in param_dicts]) for k in param_dicts[0]}


def unsqueeze_params(p):
    return {k: v.unsqueeze(0) for k, v in p.items()}


# ----------------------------------------------------------------------------------------- functional forward
def _lin(x, W, b):
    """x (G, ..., in), W (G, out, in), b (G, out)."""
    G = W.shape[0]
    xs = x.reshape(G, -1, x.shape[-1])
    y = torch.baddbmm(b[:, None, :], xs, W.transpose(1, 2))
    return y.reshape(*x.shape[:-1], W.shape[1])


def _ln(x, w, b, eps=1e-5):
    if FUSED_DROPOUT and w.shape[0] == 1:  # single network: affine fused into the LayerNorm kernel
        return F.layer_norm(x, x.shape[-1:], w[0], b[0], eps=eps)
    y = F.layer_norm(x, x.shape[-1:], eps=eps)
    shape = (w.shape[0],) + (1,) * (x.dim() - 2) + (w.shape[-1],)
    return y * w.view(shape) + b.view(shape)


def _norm(x, mean, var, eps=1e-8):
    shape = (mean.shape[0],) + (1,) * (x.dim() - 2) + (mean.shape[-1],)
    return ((x - mean.view(shape)) / torch.sqrt(var.view(shape) + eps)).clamp(-10.0, 10.0)


def encode_padded(P, pre, obs, seeds=None, p_drop=0.0, H=4, opp_id=None, drop_random=False, id_shift=0):
    """Attention encoder. P: stacked params; pre: 'encoder.actor_encoder.' or 'encoder.critic_encoder.'.
    obs tensors have shape (G, B, ...). seeds: (G, B) int64 or None. Returns (G, B, D).
    drop_random: use fresh random seeds (critic during training, like RLlib's critic encoder)."""
    g = lambda n: P[pre + n]
    toks, masks, ids = [], [], []
    G, B = obs["self"].shape[:2]
    dev = obs["self"].device
    K = obs["mf"].shape[2]
    for key, ok, mk in (("missiles_friendly", "mf", "mf_mask"), ("missiles_hostile", "mh", "mh_mask"),
                        ("opponent", "opp", None), ("self", "self", None)):
        v = obs[ok]
        if mk is None:
            v = v.unsqueeze(2)
            m = torch.ones(G, B, 1, dtype=torch.bool, device=dev)
        else:
            m = obs[mk]
        v = _norm(v, g(f"obs_norm.{key}_mean"), g(f"obs_norm.{key}_var"))
        toks.append(_lin(v, g(f"embs.{key}.weight"), g(f"embs.{key}.bias")))
        masks.append(m)
        ids.append(TOKEN_OFFSET[key] + id_shift + torch.arange(v.shape[2], device=dev))
    if opp_id is not None and (pre + f"embs.{OPP_ID_KEY}.weight") in P:
        Wid = g(f"embs.{OPP_ID_KEY}.weight")  # (G, n_ids, D)
        toks.append(torch.gather(Wid, 1, opp_id.unsqueeze(-1).expand(-1, -1, Wid.shape[-1]).long()).unsqueeze(2))
        masks.append(torch.ones(G, B, 1, dtype=torch.bool, device=dev))
        ids.append(torch.tensor([66], device=dev))
    x = torch.cat(toks, 2)  # (G, B, L, D)
    mask = torch.cat(masks, 2)  # (G, B, L)
    t = torch.cat(ids)
    L, D = x.shape[2], x.shape[3]
    dh = D // H
    x = x.reshape(G * B, L, D)
    pad = ~mask.reshape(G * B, L)
    if drop_random and p_drop > 0:
        sd = torch.randint(0, 0x7FFFFFFF, (G * B,), device=dev)
    else:
        sd = None if seeds is None else seeds.reshape(G * B)
    lp = "mha.0."
    Win, bin_ = g(lp + "mha.in_proj_weight"), g(lp + "mha.in_proj_bias")
    qkv = _lin(x.view(G, B * L, D), Win, bin_).view(G * B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.unbind(0)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    attn = scores.masked_fill(pad[:, None, None, :], float("-inf")).softmax(-1)
    attn = seeded_dropout(attn, [0, 0, torch.arange(H, device=dev).view(H, 1, 1), t.view(L, 1), t], p_drop, sd)
    a = (attn @ v).transpose(1, 2).reshape(G, B * L, D)
    a = _lin(a, g(lp + "mha.out_proj.weight"), g(lp + "mha.out_proj.bias")).view(G * B, L, D)
    x = _ln((a + x).view(G, B * L, D), g(lp + "norm_attn.weight"), g(lp + "norm_attn.bias"))
    h = F.gelu(_lin(x, g(lp + "l1.weight"), g(lp + "l1.bias"))).view(G * B, L, -1)
    h = seeded_dropout(h, [0, 1, t.view(L, 1), torch.arange(h.shape[-1], device=dev)], p_drop, sd)
    h = _lin(h.view(G, B * L, -1), g(lp + "l2.weight"), g(lp + "l2.bias")).view(G * B, L, D)
    h = seeded_dropout(h, [0, 2, t.view(L, 1), torch.arange(D, device=dev)], p_drop, sd)
    x = _ln((h + x.view(G * B, L, D)).view(G, B * L, D), g(lp + "norm_ff.weight"), g(lp + "norm_ff.bias"))
    x = x.view(G, B, L, D)
    mf = mask.unsqueeze(-1).to(x.dtype)
    return (x * mf).sum(2) / mf.sum(2)


PACKED_ATTN = True
import warnings
warnings.filterwarnings("ignore", message="index_reduce\\(\\) is in beta")


def _pair_attention(qkv_v, b_of, tid, n_s, sd, p_drop, G, B, M, Mv, NP, H, dh):
    """Attention computed only over (query, key) pairs of valid tokens of the same sample.
    qkv_v: (G, M, 3D) compacted (valid tokens of each network first, ordered by sample then token slot).
    Returns (G, M, D) attention outputs for the compacted queries (zero rows for unused slots).
    Seeded dropout on the attention weights uses the same hash ids as the padded version, so the masks match."""
    dev = qkv_v.device
    D = H * dh
    cnt = n_s.sum(1)  # (G,)
    goff = torch.repeat_interleave(torch.arange(G, device=dev) * M, cnt, output_size=Mv)
    cstart = torch.repeat_interleave(torch.cumsum(cnt, 0) - cnt, cnt, output_size=Mv)
    u = goff + torch.arange(Mv, device=dev) - cstart  # (Mv,) flat index of each valid compacted token
    s_u = (goff // M) * B + b_of.reshape(-1)[u]  # global sample id of each valid token
    s_start = (torch.cumsum(n_s, 1) - n_s).reshape(-1)  # (G*B,) first compacted slot of each sample
    nq = n_s.reshape(-1)[s_u]  # keys per query
    qi = torch.repeat_interleave(u, nq, output_size=NP)
    first = torch.repeat_interleave(goff + s_start[s_u], nq, output_size=NP)
    grp = torch.repeat_interleave(torch.cumsum(nq, 0) - nq, nq, output_size=NP)
    kj = first + torch.arange(NP, device=dev) - grp
    q, k, v = qkv_v.reshape(G * M, 3, H, dh).unbind(1)
    scores = (q[qi] * k[kj]).sum(-1) / math.sqrt(dh)  # (NP, H)
    with torch.no_grad():
        smax = torch.full((G * M, H), float("-inf"), device=dev, dtype=scores.dtype).index_reduce_(
            0, qi, scores, "amax", include_self=True)
    e = torch.exp(scores - smax[qi])
    den = torch.zeros(G * M, H, device=dev, dtype=e.dtype).index_add(0, qi, e)
    attn = e / den[qi]
    if sd is not None and p_drop > 0:
        sp = torch.repeat_interleave(sd.reshape(-1)[s_u], nq, output_size=NP).to(torch.int64).view(NP, 1)
        tf = tid.reshape(-1)
        zero = torch.zeros((), dtype=torch.int64, device=dev)
        ids = [zero, zero, torch.arange(H, device=dev).view(1, H), tf[qi].view(NP, 1).to(torch.int64),
               tf[kj].view(NP, 1).to(torch.int64)]
        if FUSED_DROPOUT:
            attn = _SeededDropoutFn.apply(attn, p_drop, sp, *ids)
        else:
            attn = attn * _mask_gen_c(sp, ids, p_drop) / (1 - p_drop)
    out = torch.zeros(G * M, H, dh, device=dev, dtype=v.dtype).index_add(0, qi, attn.unsqueeze(-1) * v[kj])
    return out.reshape(G, M, D)


def _tok_dropout(x, seed_tok, ids, p):
    """Seeded dropout for packed tokens: seed_tok (G, M), ids broadcastable to x (G, M, F)."""
    if seed_tok is None or p == 0:
        return x
    ids = [i if torch.is_tensor(i) else torch.tensor(i, dtype=torch.int64, device=x.device) for i in ids]
    if FUSED_DROPOUT:
        return _SeededDropoutFn.apply(x, p, seed_tok.unsqueeze(-1), *ids)
    return x * _mask_gen_c(seed_tok.unsqueeze(-1), ids, p) / (1 - p)


def encode(P, pre, obs, seeds=None, p_drop=0.0, H=4, opp_id=None, drop_random=False, id_shift=0):
    """Same function as encode_padded, but every per-token op (QKV, out-proj, LayerNorms, FF) runs only on
    valid tokens, compacted per network (most missile slots are empty). Dropout masks are identical."""
    g = lambda n: P[pre + n]
    toks, masks, ids = [], [], []
    G, B = obs["self"].shape[:2]
    dev = obs["self"].device
    for key, ok, mk in (("missiles_friendly", "mf", "mf_mask"), ("missiles_hostile", "mh", "mh_mask"),
                        ("opponent", "opp", None), ("self", "self", None)):
        v = obs[ok]
        if mk is None:
            v = v.unsqueeze(2)
            m = torch.ones(G, B, 1, dtype=torch.bool, device=dev)
        else:
            m = obs[mk]
        v = _norm(v, g(f"obs_norm.{key}_mean"), g(f"obs_norm.{key}_var"))
        toks.append(_lin(v, g(f"embs.{key}.weight"), g(f"embs.{key}.bias")))
        masks.append(m)
        ids.append(TOKEN_OFFSET[key] + id_shift + torch.arange(v.shape[2], device=dev))
    if opp_id is not None and (pre + f"embs.{OPP_ID_KEY}.weight") in P:
        Wid = g(f"embs.{OPP_ID_KEY}.weight")
        toks.append(torch.gather(Wid, 1, opp_id.unsqueeze(-1).expand(-1, -1, Wid.shape[-1]).long()).unsqueeze(2))
        masks.append(torch.ones(G, B, 1, dtype=torch.bool, device=dev))
        ids.append(torch.tensor([66], device=dev))
    x = torch.cat(toks, 2)  # (G, B, L, D)
    mask = torch.cat(masks, 2)  # (G, B, L)
    t = torch.cat(ids)
    L, D = x.shape[2], x.shape[3]
    dh = D // H
    if drop_random and p_drop > 0:
        sd = torch.randint(0, 0x7FFFFFFF, (G, B), device=dev)
    else:
        sd = seeds
    # ---- compaction (valid tokens first, per network)
    mf = mask.reshape(G, B * L)
    cnt = mf.sum(1)
    if PACKED_ATTN:
        n_s = mask.sum(2)  # (G, B) valid tokens per sample
        M, Mv, NP = (int(z) for z in torch.stack([cnt.max(), cnt.sum(), (n_s * n_s).sum()]).tolist())  # 1 sync
    else:
        M = int(cnt.max())
    order = torch.argsort((~mf).to(torch.uint8), dim=1, stable=True)[:, :M]  # (G, M)
    vm = (torch.arange(M, device=dev)[None, :] < cnt[:, None])  # (G, M) real compacted slots
    b_of, l_of = order // L, order % L
    tid = t[l_of]  # (G, M) token ids
    sd_tok = None if sd is None else torch.gather(sd, 1, b_of)
    gat = lambda z: torch.gather(z, 1, order.unsqueeze(-1).expand(-1, -1, z.shape[-1]))
    xv = gat(x.reshape(G, B * L, D))
    lp = "mha.0."
    qkv_v = _lin(xv, g(lp + "mha.in_proj_weight"), g(lp + "mha.in_proj_bias")) * vm.unsqueeze(-1)
    if PACKED_ATTN:
        a = _pair_attention(qkv_v, b_of, tid, n_s, sd, p_drop, G, B, M, Mv, NP, H, dh)
    else:
        qkv = torch.zeros(G, B * L, 3 * D, device=dev, dtype=qkv_v.dtype).scatter(
            1, order.unsqueeze(-1).expand(-1, -1, 3 * D), qkv_v)
        qkv = qkv.view(G * B, L, 3, H, dh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        pad = ~mask.reshape(G * B, L)
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
        attn = scores.masked_fill(pad[:, None, None, :], float("-inf")).softmax(-1)
        attn = seeded_dropout(attn, [0, 0, torch.arange(H, device=dev).view(H, 1, 1), t.view(L, 1), t], p_drop,
                              None if sd is None else sd.reshape(G * B))
        a = gat((attn @ v).transpose(1, 2).reshape(G, B * L, D))
    a = _lin(a, g(lp + "mha.out_proj.weight"), g(lp + "mha.out_proj.bias"))
    x1 = _ln(a + xv, g(lp + "norm_attn.weight"), g(lp + "norm_attn.bias"))
    h = F.gelu(_lin(x1, g(lp + "l1.weight"), g(lp + "l1.bias")))
    h = _tok_dropout(h, sd_tok, [0, 1, tid.unsqueeze(-1), torch.arange(h.shape[-1], device=dev)], p_drop)
    h = _lin(h, g(lp + "l2.weight"), g(lp + "l2.bias"))
    h = _tok_dropout(h, sd_tok, [0, 2, tid.unsqueeze(-1), torch.arange(D, device=dev)], p_drop)
    x2 = _ln(h + x1, g(lp + "norm_ff.weight"), g(lp + "norm_ff.bias")) * vm.unsqueeze(-1)
    pooled = torch.zeros(G, B, D, device=dev, dtype=x2.dtype).scatter_add(1, b_of.unsqueeze(-1).expand(-1, -1, D), x2)
    return pooled / mask.sum(2, keepdim=True).to(x2.dtype)


def head(P, pre, z, n_layers=2):
    """MLP head: Linear -> LN -> LeakyReLU (x n_layers) -> Linear."""
    for i in range(n_layers):
        z = _lin(z, P[f"{pre}net.mlp.{3 * i}.weight"], P[f"{pre}net.mlp.{3 * i}.bias"])
        z = F.leaky_relu(_ln(z, P[f"{pre}net.mlp.{3 * i + 1}.weight"], P[f"{pre}net.mlp.{3 * i + 1}.bias"], eps=1e-3), 0.01)
    return _lin(z, P[f"{pre}net.mlp.{3 * n_layers}.weight"], P[f"{pre}net.mlp.{3 * n_layers}.bias"])


def actor_logits(P, obs, seeds=None, p_drop=0.0, id_shift=0):
    return head(P, "pi.", encode(P, "encoder.actor_encoder.", obs, seeds, p_drop, id_shift=id_shift))


def critic_value(P, obs, p_drop=0.0, train=False, opp_id=None):
    z = encode(P, "encoder.critic_encoder.", obs, None, p_drop, drop_random=train, opp_id=opp_id)
    return head(P, "vf.", z).squeeze(-1)


# ----------------------------------------------------------------------------------------- action dist
def split_logits(logits):
    return torch.split(logits, ACTION_NVEC, dim=-1)


def sample_actions(logits, greedy=False):
    """Returns actions (..., 4) long and their log-probs (...)."""
    acts, logp = [], 0
    for lg in split_logits(logits):
        lsm = F.log_softmax(lg.float(), -1)
        if greedy:
            a = lsm.argmax(-1)
        else:
            gumbel = -torch.log(-torch.log(torch.rand_like(lsm).clamp_(1e-20, 1.0)))
            a = (lsm + gumbel).argmax(-1)
        acts.append(a)
        logp = logp + lsm.gather(-1, a.unsqueeze(-1)).squeeze(-1)
    return torch.stack(acts, -1), logp


def logp_entropy(logits, actions):
    logp, ent = 0, 0
    for j, lg in enumerate(split_logits(logits)):
        lsm = F.log_softmax(lg.float(), -1)
        logp = logp + lsm.gather(-1, actions[..., j:j + 1]).squeeze(-1)
        ent = ent - (lsm.exp() * lsm).sum(-1)
    return logp, ent
