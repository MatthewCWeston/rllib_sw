"""
League PPO for SPACEWAR! on the GPU env (fastsw.env) with the RLlib-compatible network (fastsw.model).

Side 0 of every env is the learner. Envs are split into B blocks; side 1 of block b is played by a league
member or by the learner itself (self-play, both sides then produce training data). Each block keeps a
(current, previous) network pair: when a block switches opponent (every `switch_every` iterations,
staggered), envs that are mid-episode keep the previous network until their episode ends, so no episode
ever changes opponent. All side-1 networks are evaluated in one stacked forward per step.

Opponent selection per block switch: self-play with prob p_self, else PFSP over the league
(weight (1 - score)^2 + floor, score = learner win rate + draws/2 against that member).
"""
import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F

from fastsw.env import BatchedSW
from fastsw.model import (SWNet, actor_logits, critic_value, sample_actions, logp_entropy, stack_params,
                          unsqueeze_params)
from fastsw import evaluate as fev

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
OBS_KEYS = ("self", "opp", "mf", "mf_mask", "mh", "mh_mask")
SELF_ID = -1


def get_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--out", default="runs")
    ap.add_argument("--init", default="checkpoints_release/1111", help="RLlib ckpt or .pt; 'none' = from scratch")
    ap.add_argument("--resume", default=None, help="resume from a fastsw run dir (latest.pt)")
    ap.add_argument("--league-init", nargs="*", default=["checkpoints_release/1110", "checkpoints_release/1111"])
    ap.add_argument("--eval-agents", nargs="*", default=["checkpoints_release/pfsp", "checkpoints_release/1111",
                                                          "checkpoints_release/1110"])
    ap.add_argument("--n-envs", type=int, default=8192)
    ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--blocks", type=int, default=32)
    ap.add_argument("--switch-every", type=int, default=8)
    ap.add_argument("--p-self", type=float, default=0.35)
    ap.add_argument("--p-exploit", type=float, default=0.0,
                    help="fraction of block switches that draw (PFSP) only from members named with --exploit-prefix")
    ap.add_argument("--exploit-prefix", nargs="*", default=["ext:X"])
    ap.add_argument("--p-basic", type=float, default=0.0,
                    help="fraction of block switches that draw (PFSP) only from members named with --basic-prefix "
                         "(keeps simple/old styles in the training mix: guards against forgetting)")
    ap.add_argument("--basic-prefix", nargs="*", default=["checkpoints_release/", "ext:1110"])
    ap.add_argument("--id-critic", action="store_true", help="critic gets an opponent-identity embedding token")
    ap.add_argument("--n-ids", type=int, default=200)
    ap.add_argument("--bias-logits", default="", help="e.g. '6:2,1:1' adds to pi output bias (idx: 0-1 thrust,"
                    " 2-4 turn, 5-6 shoot, 7-8 hyperspace); applied at init and on each reset")
    ap.add_argument("--draw-reward", type=float, default=0.0,
                    help="reward for both sides at a draw (incl. truncation, then treated as terminal); exploiters: -1")
    ap.add_argument("--step-cost", type=float, default=0.0, help="reward -c per agent step for both sides (anti-passivity)")
    ap.add_argument("--pfsp-floor", type=float, default=0.05)
    ap.add_argument("--pfsp-uniform", type=float, default=0.0, help="mix this fraction of uniform sampling into PFSP")
    ap.add_argument("--random-orbit-prob", type=float, default=0.75)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--minibatch", type=int, default=32768)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--gamma", type=float, default=0.999)
    ap.add_argument("--lam", type=float, default=0.8)
    ap.add_argument("--ent", type=float, default=0.0)
    ap.add_argument("--vf-coef", type=float, default=1.0)
    ap.add_argument("--max-grad-norm", type=float, default=1.0)
    ap.add_argument("--dropout", type=float, default=None, help="override dropout (default: from init)")
    ap.add_argument("--snapshot-every", type=int, default=10)
    ap.add_argument("--eval-every", type=int, default=25)
    ap.add_argument("--eval-games", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=100000)
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-init-in-league", action="store_true")
    ap.add_argument("--league-dir", default=None, help="poll this dir for extra league members (*.pt)")
    ap.add_argument("--follow", default=None, help="run dir whose latest.pt replaces league member 0 (exploiter mode)")
    ap.add_argument("--follow-every", type=int, default=10)
    ap.add_argument("--reset-every", type=int, default=0, help="exploiter: reset actor every K iterations")
    ap.add_argument("--reset-from", default="follow", choices=["follow", "init"])
    ap.add_argument("--publish-dir", default=None, help="save actor snapshots here (for another run's league)")
    ap.add_argument("--publish-every", type=int, default=50)
    ap.add_argument("--mem-frac", type=float, default=0.0, help="cap this process's share of GPU memory")
    ap.add_argument("--vf-warmup", type=int, default=15, help="iterations of critic-only training at start")
    ap.add_argument("--target-kl", type=float, default=0.0, help="early-stop epochs when approx KL exceeds this")
    return ap.parse_args(argv)


def load_net(path, dropout=None, device="cuda", n_ids=None):
    if path.endswith(".pt"):
        ck = torch.load(path, map_location=device)
        cfg = dict(ck["cfg"])
        if n_ids is not None:
            cfg["n_ids"] = n_ids
        net = SWNet(**cfg)
        sd = {k: v for k, v in ck["state"].items() if n_ids is None or "opponent_id" not in k or
              v.shape[0] == n_ids}
        net.load_state_dict(sd, strict=False)
    else:
        net = SWNet.from_rllib(os.path.abspath(path), n_ids=n_ids)
    if dropout is not None:
        net.cfg["dropout"] = dropout
    return net.to(device)


def clone_actor(net):
    return {k: v.detach().clone() for k, v in net.actor_params().items()}


class League:
    def __init__(self, decay=0.995):
        self.names, self.params, self.wdl = [], [], []
        self.decay = decay

    def add(self, name, params):
        self.names.append(name)
        self.params.append(params)
        self.wdl.append(np.array([1.0, 0.0, 1.0]))  # weak prior: 50% score

    def update(self, counts):
        """counts: (n_members, 3) W/D/L of the learner vs each member from finished episodes."""
        for i, c in enumerate(counts):
            n = c.sum()
            if n > 0:
                self.wdl[i] = self.wdl[i] * (self.decay ** n) + c

    def score(self, i):
        w, d, l = self.wdl[i]
        return (w + d / 2) / max(w + d + l, 1e-9)

    def loss_rate(self, i):
        w, d, l = self.wdl[i]
        return l / max(w + d + l, 1e-9)

    def pfsp_probs(self, floor, uniform=0.0):
        # As in the original PFSP callback: weight = P(opponent beats learner)^2. Draws do NOT make an opponent
        # "hard" (weighting by (1 - score)^2 with draws as half-wins fed draw-heavy mirrors back into training
        # and collapsed the policy into passivity).
        lr_ = np.array([self.loss_rate(i) for i in range(len(self.names))])
        w = lr_ ** 2 + floor
        return (1 - uniform) * w / w.sum() + uniform / len(w)


def obs_slice(o, side):
    return {k: v[:, side] for k, v in o.items()}


def main(argv=None):
    a = get_args(argv)
    if a.mem_frac:
        torch.cuda.set_per_process_memory_fraction(a.mem_frac)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    rng = np.random.default_rng(a.seed)
    dev = "cuda"
    run_dir = os.path.join(a.out, a.name)
    os.makedirs(run_dir, exist_ok=True)
    json.dump(vars(a), open(os.path.join(run_dir, "args.json"), "w"), indent=1)
    logf = open(os.path.join(run_dir, "log.jsonl"), "a")

    # ---------------- learner
    NIDS = a.n_ids if a.id_critic else None
    if a.init == "none":
        net = SWNet(dropout=0.1 if a.dropout is None else a.dropout, n_ids=NIDS or 0).to(dev)
        ref = SWNet.from_rllib(os.path.abspath("checkpoints_release/1111")).to(dev)  # obs-norm statistics only
        with torch.no_grad():
            for (k, b), (k2, b2) in zip(net.named_buffers(), ref.named_buffers()):
                if "obs_norm" in k:
                    b.copy_(b2)
    else:
        net = load_net(a.init, a.dropout, n_ids=NIDS)
    p_drop = net.cfg["dropout"]

    def apply_bias(n_):
        if a.bias_logits:
            with torch.no_grad():
                b_ = dict(n_.named_parameters())["pi.net.mlp.6.bias"]
                for tok in a.bias_logits.split(","):
                    i_, v_ = tok.split(":")
                    b_[int(i_)] += float(v_)
    if not a.resume:
        apply_bias(net)
    ID_W = f"encoder.critic_encoder.embs.CRITIC_ONLY_opponent_id.weight"

    def init_id_row(member_index):
        """New league member: its critic id embedding starts as a copy of the 'self' row (as in the original)."""
        if a.id_critic and member_index + 1 < a.n_ids:
            with torch.no_grad():
                W = dict(net.named_parameters())[ID_W]
                W[member_index + 1] = W[0]
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=a.lr, eps=1e-5)
    league = League()
    it0 = 0
    if a.resume:
        ck = torch.load(os.path.join(a.resume, "latest.pt"), map_location=dev)
        net.load_state_dict(ck["state"])
        opt.load_state_dict(ck["opt"])
        it0 = ck["iter"]
        for nm in ck["league"]:
            if nm.startswith("snap:"):
                src = os.path.join(a.resume, nm[5:] + ".pt")
            elif nm.startswith("ext:"):
                src = os.path.join(a.league_dir, nm[4:] + ".pt")
            else:
                src = nm
            league.add(nm, clone_actor(load_net(src)))
        league.wdl = [np.array(x) for x in ck["league_wdl"]]
    else:
        for p in a.league_init:
            league.add(p, clone_actor(load_net(p)))
        if a.init != "none" and a.init not in a.league_init and not a.no_init_in_league:
            league.add(a.init, clone_actor(net))
    eval_params = [(os.path.basename(os.path.normpath(p)), clone_actor(load_net(p))) for p in a.eval_agents]

    # ---------------- env & blocks
    N, T, B = a.n_envs, a.T, a.blocks
    assert N % B == 0 and a.switch_every * T >= 822
    nb = N // B
    env = BatchedSW(N, random_orbit_prob=a.random_orbit_prob, seed=a.seed, compile=True)
    block_of = torch.arange(N, device=dev) // nb
    cur = [SELF_ID] * B
    prev = [SELF_ID] * B
    def pick_opponent():
        """Self-play with prob p_self; with prob p_exploit PFSP restricted to exploiter members; else PFSP."""
        r = rng.random()
        if r < a.p_self or not league.names:
            return SELF_ID
        pr = league.pfsp_probs(a.pfsp_floor, a.pfsp_uniform)
        for lo, share, prefixes in ((a.p_self, a.p_exploit, a.exploit_prefix),
                                    (a.p_self + a.p_exploit, a.p_basic, a.basic_prefix)):
            if share and lo <= r < lo + share:
                idx = [i for i, nm in enumerate(league.names) if any(nm.startswith(x) for x in prefixes)]
                if idx:
                    q = pr[idx] / pr[idx].sum()
                    return int(idx[int(rng.choice(len(idx), p=q))])
        return int(rng.choice(len(league.names), p=pr))

    for b in range(B):
        cur[b] = pick_opponent()
        prev[b] = cur[b]
    use_prev = torch.zeros(N, dtype=torch.bool, device=dev)

    # ---------------- storage
    o = env.obs()
    buf_obs = {k: torch.zeros((T + 1, N, 2) + v.shape[2:], dtype=v.dtype, device=dev) for k, v in o.items()}
    buf_act = torch.zeros(T, N, 2, 4, dtype=torch.long, device=dev)
    buf_seed = torch.zeros(T, N, 2, dtype=torch.long, device=dev)
    buf_rew = torch.zeros(T, N, 2, device=dev)
    buf_term = torch.zeros(T, N, dtype=torch.bool, device=dev)
    buf_done = torch.zeros(T, N, dtype=torch.bool, device=dev)
    buf_lmask = torch.zeros(T, N, 2, dtype=torch.bool, device=dev)
    buf_oid = torch.zeros(T + 1, N, 2, dtype=torch.long, device=dev)  # critic opponent id (0 = self)

    t_start = time.time()
    total_steps = 0
    for it in range(it0, a.iters):
        if time.time() - t_start > a.hours * 3600:
            break
        t_it = time.time()
        # ---------------- external league members / followed opponent
        if a.league_dir and os.path.isdir(a.league_dir) and it % 5 == 0:
            for f in sorted(os.listdir(a.league_dir)):
                nm = "ext:" + f[:-3]
                if f.endswith(".pt") and nm not in league.names and not f.startswith(a.name + "_"):
                    try:
                        league.add(nm, clone_actor(load_net(os.path.join(a.league_dir, f))))
                        init_id_row(len(league.names) - 1)
                        print(f"league += {nm}", flush=True)
                    except Exception as e:  # file still being written
                        print("league-dir load failed", f, e)
        if a.follow and it % a.follow_every == 0:
            try:
                fp = clone_actor(load_net(os.path.join(a.follow, "latest.pt")))
                for k in league.params[0]:
                    league.params[0][k].copy_(fp[k])
            except Exception as e:
                print("follow load failed", e)
        if a.reset_every and it > it0 and it % a.reset_every == 0:
            src = os.path.join(a.follow, "latest.pt") if a.reset_from == "follow" else a.init
            try:
                rn = load_net(src, a.dropout)
                apply_bias(rn)
                with torch.no_grad():
                    for (k, p_), (k2, p2) in zip(net.named_parameters(), rn.named_parameters()):
                        if not k.startswith("encoder.critic_encoder.") and not k.startswith("vf."):
                            p_.copy_(p2)
                            opt.state.pop(p_, None)
                print(f"actor reset from {src}", flush=True)
            except Exception as e:
                print("reset failed", e)
        # ---------------- block switches (staggered) and stacked side-1 params
        for b in range(B):
            if it > it0 and (it % a.switch_every) == (b % a.switch_every):
                prev[b] = cur[b]
                cur[b] = pick_opponent()
                use_prev[block_of == b] = True
        lp = clone_actor(net)
        P1 = stack_params([lp if m == SELF_ID else league.params[m] for m in cur + prev])
        cur_self = torch.tensor([m == SELF_ID for m in cur], device=dev)
        prev_self = torch.tensor([m == SELF_ID for m in prev], device=dev)
        cur_mem = torch.tensor([len(league.names) if m == SELF_ID else m for m in cur], device=dev)
        prev_mem = torch.tensor([len(league.names) if m == SELF_ID else m for m in prev], device=dev)
        counts = torch.zeros(len(league.names) + 1, 3, device=dev)
        P0 = unsqueeze_params(lp)
        # ---------------- rollout
        net.eval()
        with torch.no_grad():
            for t in range(T):
                for k in OBS_KEYS:
                    buf_obs[k][t] = o[k]
                s0 = torch.randint(0, 0x7FFFFFFF, (N,), device=dev)
                s1 = torch.randint(0, 0x7FFFFFFF, (N,), device=dev)
                lg0 = actor_logits(P0, {k: v[:, 0].unsqueeze(0) for k, v in o.items()}, s0.unsqueeze(0), p_drop)[0]
                o1 = {k: v[:, 1].reshape(B, nb, *v.shape[2:]) for k, v in o.items()}
                o1 = {k: torch.cat([v, v], 0) for k, v in o1.items()}
                ss = s1.view(B, nb)
                lg1 = actor_logits(P1, o1, torch.cat([ss, ss], 0), p_drop)  # (2B, nb, 9)
                lg1 = torch.where(use_prev.view(B, nb, 1), lg1[B:], lg1[:B]).reshape(N, -1)
                a0, _ = sample_actions(lg0)
                a1, _ = sample_actions(lg1)
                act = torch.stack([a0, a1], 1)
                side1_self = torch.where(use_prev, prev_self[block_of], cur_self[block_of])
                mem = torch.where(use_prev, prev_mem[block_of], cur_mem[block_of])
                buf_oid[t, :, 0] = torch.where(side1_self, 0, (mem + 1).clamp(max=a.n_ids - 1))
                o, r, term, trunc, valid = env.step(act)
                buf_act[t] = act
                buf_seed[t] = torch.stack([s0, s1], 1)
                buf_rew[t] = r - a.step_cost * valid.float().unsqueeze(1)
                buf_term[t] = term & valid
                if a.draw_reward:
                    drawn = (term | trunc) & valid & (r[:, 0] == 0)
                    buf_rew[t] = buf_rew[t] + a.draw_reward * drawn.float().unsqueeze(1)
                    buf_term[t] = buf_term[t] | drawn
                buf_done[t] = (term | trunc) & valid
                buf_lmask[t] = torch.stack([valid, valid & side1_self], 1)
                fin = (term | trunc) & valid
                res = torch.where(r[:, 0] > 0, 0, torch.where(r[:, 0] < 0, 2, 1))
                counts.view(-1).scatter_add_(0, mem * 3 + res, fin.float())
                use_prev = use_prev & valid  # envs reset in this call now play the block's current network
            for k in OBS_KEYS:
                buf_obs[k][T] = o[k]
            side1_self = torch.where(use_prev, prev_self[block_of], cur_self[block_of])
            mem = torch.where(use_prev, prev_mem[block_of], cur_mem[block_of])
            buf_oid[T, :, 0] = torch.where(side1_self, 0, (mem + 1).clamp(max=a.n_ids - 1))
        total_steps += N * T
        t_roll = time.time() - t_it
        counts = counts.cpu().numpy()
        league.update(counts[:-1])

        # ---------------- old logp, values, GAE (only where needed)
        t_up = time.time()
        with torch.no_grad():
            P = unsqueeze_params({**net.actor_params(), **net.critic_params()})
            flat = {k: v.reshape((T + 1) * N * 2, *v.shape[3:]) for k, v in buf_obs.items()}
            seeds_flat = buf_seed.reshape(-1)
            acts_flat = buf_act.reshape(-1, 4)
            oid_flat = buf_oid.reshape(-1)
            idx = buf_lmask.reshape(-1).nonzero().squeeze(1)  # learner samples (flat over T x N x 2)
            n_s = idx.numel()
            need_v = torch.zeros((T + 1) * N * 2, dtype=torch.bool, device=dev)
            need_v[idx] = True
            need_v[idx + 2 * N] = True  # successor obs (bootstrap values)
            vidx = need_v.nonzero().squeeze(1)
            values = torch.zeros((T + 1) * N * 2, device=dev)
            CH = 16384  # chunk for no-grad value/logp passes (pairwise attention memory ~ samples x tokens^2)
            for c in range(0, vidx.numel(), CH):
                j = vidx[c:c + CH]
                values[j] = critic_value(P, {k: v[j].unsqueeze(0) for k, v in flat.items()},
                                         opp_id=oid_flat[j].unsqueeze(0) if a.id_critic else None)[0]
            values = values.view(T + 1, N, 2)
            LP = torch.zeros(n_s, device=dev)
            for c in range(0, n_s, CH):
                j = idx[c:c + CH]
                lg = actor_logits(P, {k: v[j].unsqueeze(0) for k, v in flat.items()}, seeds_flat[j].unsqueeze(0), p_drop)[0]
                LP[c:c + CH], _ = logp_entropy(lg, acts_flat[j])
            adv = torch.zeros(T, N, 2, device=dev)
            last = torch.zeros(N, 2, device=dev)
            nterm = (~buf_term).float().unsqueeze(-1)
            ndone = (~buf_done).float().unsqueeze(-1)
            for t in reversed(range(T)):
                delta = buf_rew[t] + a.gamma * values[t + 1] * nterm[t] - values[t]
                last = delta + a.gamma * a.lam * ndone[t] * last
                adv[t] = last
            ret = adv + values[:T]
            A = adv.reshape(-1)[idx]
            A = (A - A.mean()) / (A.std() + 1e-8)
            R = ret.reshape(-1)[idx]
            V_old = values[:T].reshape(-1)[idx]
            ev = 1 - ((R - V_old).var() / (R.var() + 1e-8)).item()
        # ---------------- PPO epochs
        net.train()
        stats = dict(pl=0.0, vl=0.0, ent=0.0, kl=0.0, cf=0.0, n=0)
        stop = False
        for ep in range(a.epochs):
            order = torch.randperm(n_s, device=dev)
            for c in range(0, n_s - a.minibatch // 2, a.minibatch):
                j = order[c:c + a.minibatch]
                gi = idx[j]
                mb = {k: v[gi].unsqueeze(0) for k, v in flat.items()}
                Pt = unsqueeze_params({**net.actor_params(), **net.critic_params()})
                lg = actor_logits(Pt, mb, seeds_flat[gi].unsqueeze(0), p_drop)[0]
                logp, ent = logp_entropy(lg, acts_flat[gi])
                ratio = torch.exp(logp - LP[j])
                Aj = A[j]
                pl = -torch.min(ratio * Aj, ratio.clamp(1 - a.clip, 1 + a.clip) * Aj).mean()
                v = critic_value(Pt, mb, p_drop, train=True, opp_id=oid_flat[gi].unsqueeze(0) if a.id_critic else None)[0]
                vl = F.mse_loss(v, R[j])
                warm = it < a.vf_warmup and not a.resume
                loss = a.vf_coef * vl if warm else pl + a.vf_coef * vl - a.ent * ent.mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), a.max_grad_norm)
                opt.step()
                with torch.no_grad():
                    kl = ((ratio - 1) - torch.log(ratio)).mean().item()
                    stats["pl"] += pl.item(); stats["vl"] += vl.item(); stats["ent"] += ent.mean().item()
                    stats["kl"] += kl; stats["cf"] += ((ratio - 1).abs() > a.clip).float().mean().item()
                    stats["n"] += 1
                if a.target_kl and kl > a.target_kl:
                    stop = True
                    break
            if stop:
                break
        t_upd = time.time() - t_up
        nmb = max(stats.pop("n"), 1)
        stats = {k: v / nmb for k, v in stats.items()}

        # ---------------- league snapshot, logging, eval, checkpoint
        itn = it + 1
        snap = None
        if itn % a.snapshot_every == 0:
            snap = f"it{itn:05d}"
            league.add("snap:" + snap, clone_actor(net))
            init_id_row(len(league.names) - 1)
            torch.save({"cfg": net.cfg, "state": net.state_dict()}, os.path.join(run_dir, snap + ".pt"))
        fin_tot = counts.sum(0)
        sp = counts[-1]
        lg_c = counts[:-1].sum(0)
        rec = dict(it=itn, t=round(time.time() - t_start), steps=total_steps, sps=round(N * T / (time.time() - t_it)),
                   t_roll=round(t_roll, 2), t_upd=round(t_upd, 2), n_samples=n_s, ev=round(ev, 3),
                   **{k: round(v, 5) for k, v in stats.items()},
                   eps=int(fin_tot.sum()), league_score=round(float((lg_c[0] + lg_c[1] / 2) / max(lg_c.sum(), 1)), 3),
                   sp_draw=round(float(sp[1] / max(sp.sum(), 1)), 3),
                   draw=round(float(fin_tot[1] / max(fin_tot.sum(), 1)), 3), league=len(league.names))
        if a.eval_every and itn % a.eval_every == 0:
            names = ["learner"] + [n for n, _ in eval_params]
            params = [clone_actor(net)] + [p for _, p in eval_params]
            pairs = [(0, j) for j in range(1, len(params))] + [(j, 0) for j in range(1, len(params))]
            out = fev.play(pairs, params, a.eval_games // 2, p_drop=0.1, random_orbit_prob=0.0, seed=itn)
            k = len(params) - 1
            for j in range(k):
                w, d, l = out[j] + out[k + j][::-1]
                rec[f"vs_{names[j + 1]}"] = round(float((w + d / 2) / (w + d + l)), 3)
                rec[f"d_{names[j + 1]}"] = round(float(d / (w + d + l)), 3)
        if a.publish_dir and itn % a.publish_every == 0:
            os.makedirs(a.publish_dir, exist_ok=True)
            tmp = os.path.join(a.publish_dir, f".{a.name}_it{itn:05d}.tmp")
            torch.save({"cfg": net.cfg, "state": net.state_dict()}, tmp)
            os.replace(tmp, os.path.join(a.publish_dir, f"{a.name}_it{itn:05d}.pt"))
        print(json.dumps(rec), flush=True)
        logf.write(json.dumps(rec) + "\n")
        logf.flush()
        if itn % 10 == 0 or snap:
            torch.save({"cfg": net.cfg, "state": net.state_dict(), "opt": opt.state_dict(), "iter": itn,
                        "league": league.names, "league_wdl": [x.tolist() for x in league.wdl]},
                       os.path.join(run_dir, "latest.pt"))
            with open(os.path.join(run_dir, "league.json"), "w") as f:
                json.dump({n: [round(float(x), 2) for x in w] for n, w in zip(league.names, league.wdl)}, f)
    torch.save({"cfg": net.cfg, "state": net.state_dict(), "opt": opt.state_dict(), "iter": itn,
                "league": league.names, "league_wdl": [x.tolist() for x in league.wdl]},
               os.path.join(run_dir, "latest.pt"))
    torch.save({"cfg": net.cfg, "state": net.state_dict()}, os.path.join(run_dir, "final.pt"))


if __name__ == "__main__":
    main()
