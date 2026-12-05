#!/usr/bin/env python3
"""PPO multi-pool 5 min, DeepSets ~1.5M, sans TP/SL.

Warm start BC keep-heavy :
- pas de position -> ouvrir centre 35 % sur le meilleur pool ;
- position in-range -> keep ;
- position hors range -> reposition/switch centre 35 %.
Puis PPO cost-aware sur les panels synthetiques.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.portfolio_env import (  # noqa: E402
    BARS, WARMUP, PanelDataset, PanelSubset, RealPanelDataset, MixedPanelDataset,
    SubprocPortfolioEnv, VecPortfolioEnv,
)
from meteora_lp.portfolio_model import PortfolioPolicy  # noqa: E402
from meteora_lp.portfolio_batch_env import BatchedPortfolioEnv  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/home/legrandmonarqque/meteora-data/synthetic_v3_500gb"))
    ap.add_argument("--real-bars", type=pathlib.Path, default=pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl"))
    ap.add_argument("--real-index", type=pathlib.Path, default=pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl"))
    ap.add_argument("--real-eval-pools", type=pathlib.Path, default=ROOT / "runs" / "test_sets" / "real_eval_pools.txt")
    ap.add_argument("--real-fraction", type=float, default=0.0)
    ap.add_argument("--no-real", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "portfolio_ppo_1_5m")
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=BARS - WARMUP)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae", type=float, default=0.95)
    ap.add_argument("--clip", type=float, default=0.2)
    ap.add_argument("--ppo-epochs", type=int, default=2)
    ap.add_argument("--minibatch", type=int, default=2048)
    ap.add_argument("--ent-coef", type=float, default=0.02)
    ap.add_argument("--d-model", type=int, default=548)
    ap.add_argument("--env-workers", type=int, default=0)
    ap.add_argument("--batched-env", action="store_true")
    ap.add_argument("--epoch-sampler", action="store_true")
    ap.add_argument("--train-eval-panels", type=int, default=0)
    ap.add_argument("--select-metric", choices=("score", "net_t5", "robust"), default="score")
    ap.add_argument("--resume", type=pathlib.Path, default=None)
    ap.add_argument("--save-every", type=int, default=5)
    ap.add_argument("--reward-mode", choices=("capital", "hedged", "hedged_robust"), default="capital")
    ap.add_argument("--reward-scale", type=float, default=1.0)
    ap.add_argument("--reward-clip", type=float, default=2.0)
    ap.add_argument("--ret-clip", type=float, default=20.0)
    ap.add_argument("--vf-coef", type=float, default=0.5)
    ap.add_argument("--bc-panels", type=int, default=512)
    ap.add_argument("--bc-epochs", type=int, default=8)
    ap.add_argument("--bc-lr", type=float, default=1e-3)
    ap.add_argument("--bc-teacher", type=pathlib.Path, default=None,
                    help="checkpoint enseignant pour distiller les actions BC")
    ap.add_argument("--force-trade-iterations", type=int, default=0,
                    help="retire withdraw pendant les N premieres iterations")
    ap.add_argument("--bc-only", action="store_true")
    ap.add_argument("--init", type=pathlib.Path, default=None)
    ap.add_argument("--max-minutes", type=float, default=0.0)
    ap.add_argument("--max-panels", type=int, default=None)
    ap.add_argument("--fee-scale", type=float, default=1.0,
                    help="multiplicateur fees synthetiques (v3=1.0, v2=10.0)")
    ap.add_argument("--val-panels", type=int, default=128)
    ap.add_argument("--val-every", type=int, default=25)
    ap.add_argument("--val-fraction", type=float, default=0.02)
    ap.add_argument("--no-val", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    return ap.parse_args()


def heuristic(cand, glob, fee_thr: float = 5e-5, vol_max: float = 0.12,
              tax_max: float = 0.3):
    """Heuristique selective : ouvrir seulement si l'edge de fees est la.

    - pas de position : open sur le meilleur pool si fees attendues > seuil,
      pool non dead/launchpad, taxe raisonnable et volatilite acceptable ;
      sinon withdraw (cash).
    - position hors range : switch/reposition si un pool ok a un edge,
      sinon withdraw.
    - position in-range : keep, sauf pool devenu risqué.
    """
    b, k = cand.shape[0], cand.shape[1]
    has = glob[:, 0] > 0.5
    inr = glob[:, 1] > 0.5
    cur = cand[:, :, 16].argmax(axis=1)
    fees = cand[:, :, 15]
    vol4 = cand[:, :, 4]
    tax = cand[:, :, 10]
    dead = cand[:, :, 12] > 0.5
    launch = cand[:, :, 11] > 0.5
    ok = (fees > fee_thr) & ~dead & ~launch & (tax < tax_max) & (vol4 < vol_max)
    # meilleur pool autorise, ou -1 si aucun
    best = np.where(ok, fees, -1.0).argmax(axis=1)
    best_ok = ok[np.arange(b), best] & (fees[np.arange(b), best] > 0)
    risky_cur = dead[np.arange(b), cur] | launch[np.arange(b), cur] | (tax[np.arange(b), cur] >= tax_max) | (vol4[np.arange(b), cur] > vol_max)

    types = np.zeros(b, dtype=np.int64)
    # pas de position : open si edge, sinon cash. On n'autorise qu'une
    # ouverture par episode (turnover=0) pour eviter le churn open/withdraw.
    no_pos = ~has
    can_open = no_pos & (glob[:, 14] < 0.01)
    types = np.where(can_open, np.where(best_ok, 1, 3), types)
    types = np.where(no_pos & ~can_open, 3, types)
    # position hors range : on sort (pas de churn de reposition/switch en BC)
    types = np.where(has & ~inr, 3, types)
    # position in-range : keep sauf pool devenu risque
    types = np.where(has & inr & risky_cur, 3, types)

    trade = (types == 1)
    target = np.where(types == 1, best, 0)
    v = vol4[np.arange(b), target]
    widths = np.where(v > 0.10, 4, np.where(v > 0.05, 3, 2))
    sides = np.full(b, 2, dtype=np.int64)
    cands = np.where(trade, target, 0)
    widths = np.where(trade, widths, 0)
    sides = np.where(trade, sides, 0)
    return (types.astype(np.int64), cands.astype(np.int64),
            widths.astype(np.int64), sides.astype(np.int64))


def run_bc(model, ds, device, args, out):
    teacher = None
    if args.bc_teacher is not None and args.bc_teacher.exists():
        tck = torch.load(args.bc_teacher, map_location="cpu", weights_only=False)
        teacher = PortfolioPolicy(d=tck.get("config", {}).get("d", 548))
        teacher.load_state_dict(tck["state_dict"])
        teacher.to(device).eval()
        print("BC teacher", args.bc_teacher, "iteration", tck.get("iteration"), flush=True)
    n = min(args.bc_panels, len(ds))
    idx = np.random.choice(len(ds), size=n, replace=False)
    panels = [ds[int(i)] for i in idx]
    env = VecPortfolioEnv(panels)
    cand, glob = env.reset()
    T = args.horizon
    cs, gs, ats, acs, aws, ass = [], [], [], [], [], []
    for t in range(T):
        cs.append(cand); gs.append(glob)
        if teacher is not None:
            with torch.no_grad():
                (a_type, a_cand, a_w, a_s), _, _, _ = teacher.act(
                    torch.from_numpy(cand).to(device),
                    torch.from_numpy(glob).to(device),
                    deterministic=True,
                )
            a = (a_type.cpu().numpy(), a_cand.cpu().numpy(),
                 a_w.cpu().numpy(), a_s.cpu().numpy())
        else:
            a = heuristic(cand, glob)
        ats.append(a[0]); acs.append(a[1]); aws.append(a[2]); ass.append(a[3])
        cand, glob, _, done, _ = env.step(*a)
        if done.all():
            break
    c = torch.from_numpy(np.concatenate(cs, 0)).to(device)
    g = torch.from_numpy(np.concatenate(gs, 0)).to(device)
    at = torch.from_numpy(np.concatenate(ats, 0)).to(device)
    ac = torch.from_numpy(np.concatenate(acs, 0)).to(device)
    aw = torch.from_numpy(np.concatenate(aws, 0)).to(device)
    as_ = torch.from_numpy(np.concatenate(ass, 0)).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.bc_lr, weight_decay=1e-4)
    n = len(at)
    counts = np.bincount(at.cpu().numpy(), minlength=4).astype(int)
    print("BC samples", n, "type counts", counts.tolist(), flush=True)
    for epoch in range(args.bc_epochs):
        perm = torch.randperm(n, device=device)
        tot = 0.0
        for start in range(0, n, 1024):
            mb = perm[start:start + 1024]
            outm = model(c[mb], g[mb])
            loss = F.cross_entropy(outm.type_logits, at[mb])
            use_cand = (at[mb] == 2) | ((at[mb] == 1) & (g[mb][:, 0] < 0.5))
            if use_cand.any():
                loss = loss + 0.5 * F.cross_entropy(outm.cand_logits[use_cand], ac[mb][use_cand])
            tr = (at[mb] == 1) | (at[mb] == 2)
            if tr.any():
                loss = loss + 0.5 * F.cross_entropy(outm.width_logits[tr], aw[mb][tr])
                loss = loss + 0.5 * F.cross_entropy(outm.side_logits[tr], as_[mb][tr])
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += float(loss.detach())
        print(f"BC epoch {epoch+1}/{args.bc_epochs} loss={tot/max(1,(n+1023)//1024):.4f}", flush=True)
    torch.save({"state_dict": model.state_dict(),
                "config": {"d": args.d_model, "params": model.param_count()}}, out / "bc.pt")


class EpochSampler:
    def __init__(self, n: int, seed: int):
        self.n = int(n)
        self.rng = np.random.default_rng(int(seed))
        self.order = self.rng.permutation(self.n)
        self.pos = 0

    def next(self, k: int):
        k = int(k)
        if self.pos + k > self.n:
            self.order = self.rng.permutation(self.n)
            self.pos = 0
        idx = self.order[self.pos:self.pos + k]
        self.pos += k
        return idx


@torch.no_grad()
def evaluate_policy(model, panels, device, horizon: int = 288, reward_mode: str = "capital"):
    """Evaluation deterministe sur des panels tenus a l'ecart.

    Metrique principale = equite finale moyenne (1.0 = capital initial).
    Le score de selection est le rendement net moins la moitie du drawdown.
    """
    env = VecPortfolioEnv(panels, reward_mode=reward_mode)
    cand, glob = env.reset()
    infos = [e.info() for e in env.envs]
    for t in range(horizon):
        ct = torch.from_numpy(cand).to(device)
        gt = torch.from_numpy(glob).to(device)
        (a_type, a_cand, a_w, a_s), _, _, _ = model.act(ct, gt, deterministic=True)
        cand, glob, _, done, infos = env.step(a_type.cpu().numpy(), a_cand.cpu().numpy(),
                                              a_w.cpu().numpy(), a_s.cpu().numpy())
        if done.all():
            break
    eq = np.asarray([i["equity"] for i in infos], np.float32)
    dd = np.asarray([i["max_dd"] for i in infos], np.float32)
    ret = 100.0 * (eq - 1.0)
    dd_pct = 100.0 * dd
    score = float(ret.mean() - 0.5 * dd_pct.mean())
    lo, hi = np.percentile(ret, [5, 95])
    trimmed = ret[(ret >= lo) & (ret <= hi)]
    net_t5 = float(trimmed.mean()) if trimmed.size else float(ret.mean())
    return {
        "n": int(len(eq)),
        "equity": float(eq.mean()),
        "median_equity": float(np.median(eq)),
        "ret_pct": float(ret.mean()),
        "median_ret_pct": float(np.median(ret)),
        "std_ret_pct": float(ret.std()),
        "worst5_ret_pct": float(np.percentile(ret, 5)),
        "positive_pct": float((ret > 0).mean() * 100.0),
        "dd_pct": float(dd_pct.mean()),
        "score": score,
        "net_t5_pct": net_t5,
        "robust_pct": float(0.7 * net_t5 + 0.3 * np.median(ret)),
        "reps": float(np.mean([i["reps"] for i in infos])),
        "switches": float(np.mean([i["switches"] for i in infos])),
        "out_steps": float(np.mean([i["out_steps"] for i in infos])),
        "fees": float(np.mean([i["fees"] for i in infos])),
        "hedged": float(np.mean([i.get("hedged", 0.0) for i in infos])),
    }


def main():
    args = parse_args()
    if args.smoke:
        args.batch = min(args.batch, 8)
        args.iterations = min(args.iterations, 2)
        args.max_panels = args.max_panels or 200
        args.bc_panels = min(args.bc_panels, 32)
        args.bc_epochs = min(args.bc_epochs, 2)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device", device, flush=True)
    ds_syn = PanelDataset(args.data, max_panels=args.max_panels, fee_scale=args.fee_scale)
    if args.no_real or args.real_fraction <= 0:
        ds = ds_syn
        print("panels synthetic", len(ds), flush=True)
    else:
        reserved = set()
        rp = ROOT / "runs" / "test_sets" / "reserved_pools.txt"
        if rp.exists():
            reserved |= set(rp.read_text().split())
        if args.real_eval_pools.exists():
            reserved |= set(args.real_eval_pools.read_text().split())
        real = RealPanelDataset(args.real_bars, args.real_index, k=5, exclude=reserved)
        ds = MixedPanelDataset(ds_syn, real, real_fraction=args.real_fraction)
        print("panels synthetic", len(ds_syn), "real_train", len(real), "real_fraction", args.real_fraction, flush=True)

    # Split synthetique : validation tenue a l'ecart, jamais utilisee pour les gradients.
    if args.no_val or args.val_panels <= 0:
        ds_train, ds_val, val_panels = ds, None, None
        print("panels train", len(ds_train), "val 0", flush=True)
    else:
        n_all = len(ds)
        n_val = min(args.val_panels, max(1, int(n_all * args.val_fraction)))
        rng_split = np.random.default_rng(args.seed + 9137)
        perm = rng_split.permutation(n_all)
        val_idx, train_idx = perm[:n_val], perm[n_val:]
        ds_train = PanelSubset(ds, train_idx)
        ds_val = PanelSubset(ds, val_idx)
        val_panels = [ds_val[i] for i in range(len(ds_val))]
        print("panels train", len(ds_train), "val", len(ds_val), flush=True)

    train_eval_panels = None
    if args.train_eval_panels and args.train_eval_panels > 0:
        rng_te = np.random.default_rng(args.seed + 7717)
        n_te = min(int(args.train_eval_panels), len(ds_train))
        train_eval_panels = [ds_train[int(i)] for i in rng_te.choice(len(ds_train), n_te, replace=False)]
        print("train eval panels", n_te, flush=True)

    model = PortfolioPolicy(d=args.d_model).to(device)
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    resume_ck = None
    start_iter = 0
    if args.resume is not None and args.resume.exists():
        resume_ck = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_ck["state_dict"])
        start_iter = int(resume_ck.get("iteration") or 0)
        print("resume", args.resume, "iteration", start_iter, flush=True)
    elif args.init is not None and args.init.exists():
        ck = torch.load(args.init, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state_dict"])
        print("init", args.init, flush=True)
    elif args.bc_panels > 0:
        run_bc(model, ds_train, device, args, out)
    print("params", model.param_count(), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    if resume_ck is not None and "optimizer" in resume_ck:
        opt.load_state_dict(resume_ck["optimizer"])
        print("optimizer resumed", flush=True)
    history = (out / "history.jsonl").open("a")
    start = time.time()
    best_score = -1e9
    last_val = {}
    last_train = {}
    if resume_ck is not None:
        bp = out / "best.json"
        if bp.exists():
            b = json.loads(bp.read_text()); v = b.get("val") or b
            last_val = {f"val_{k}": v.get(k) for k in
                        ("n","equity","median_equity","ret_pct","median_ret_pct",
                         "std_ret_pct","worst5_ret_pct","positive_pct","dd_pct",
                         "score","net_t5_pct","robust_pct","reps","switches","out_steps","fees","hedged")}
            key = {"net_t5": "net_t5_pct", "robust": "robust_pct"}.get(args.select_metric, "score")
            best_score = float(v.get(key) or -1e9)
        print("resume best_score", best_score, flush=True)
    elif val_panels is not None:
        base = evaluate_policy(model, val_panels, device, args.horizon, args.reward_mode)
        print("VAL baseline", json.dumps(base), flush=True)
        last_val = {f"val_{k}": v for k, v in base.items()}
        torch.save({"state_dict": model.state_dict(),
                    "config": {"d": args.d_model, "params": model.param_count()},
                    "iteration": start_iter, "val": base}, out / "best.pt")
        best_score = float(base[{"net_t5": "net_t5_pct", "robust": "robust_pct"}.get(args.select_metric, "score")])
        (out / "best.json").write_text(json.dumps(base, indent=1))
    if args.bc_only:
        (out / "done.json").write_text(json.dumps({"done": True, "bc_only": True,
                                                    "params": model.param_count()}))
        print("BC-ONLY DONE", out, flush=True)
        return
    sampler = EpochSampler(len(ds_train), args.seed + 4242) if args.epoch_sampler else None
    env = None
    for it in range(start_iter + 1, args.iterations + 1):
        model.allow_withdraw = not (
            args.force_trade_iterations > 0 and it <= args.force_trade_iterations
        )
        # snapshot pour restaurer si une update produit des poids non finis
        last_good = {k: v.detach().clone() for k, v in model.state_dict().items()}
        idx = sampler.next(args.batch) if sampler is not None else np.random.choice(
            len(ds_train), size=args.batch, replace=False)
        panels = [ds_train[int(i)] for i in idx]
        if args.batched_env:
            if env is None:
                env = BatchedPortfolioEnv(panels, reward_mode=args.reward_mode)
                cand, glob = env.reset(panels)
            else:
                cand, glob = env.reset(panels)
        elif env is None:
            env = (SubprocPortfolioEnv(panels, reward_mode=args.reward_mode,
                                       n_workers=args.env_workers)
                   if args.env_workers > 0
                   else VecPortfolioEnv(panels, reward_mode=args.reward_mode))
            cand, glob = env.reset(panels)
        else:
            cand, glob = env.reset(panels)
        T, B = args.horizon, len(panels)
        cands = np.zeros((T, B, cand.shape[1], cand.shape[2]), np.float32)
        globs = np.zeros((T, B, glob.shape[1]), np.float32)
        acts_t = np.zeros((T, B), np.int64); acts_c = np.zeros((T, B), np.int64)
        acts_w = np.zeros((T, B), np.int64); acts_s = np.zeros((T, B), np.int64)
        logps = np.zeros((T, B), np.float32); vals = np.zeros((T, B), np.float32)
        rews = np.zeros((T, B), np.float32); dones = np.zeros((T, B), np.float32)
        for t in range(T):
            cands[t] = cand; globs[t] = glob
            ct = torch.from_numpy(cand).to(device); gt = torch.from_numpy(glob).to(device)
            with torch.no_grad():
                (a_type, a_cand, a_w, a_s), logp, ent, val = model.act(ct, gt)
                acts_t[t] = a_type.cpu().numpy(); acts_c[t] = a_cand.cpu().numpy()
                acts_w[t] = a_w.cpu().numpy(); acts_s[t] = a_s.cpu().numpy()
                logps[t] = logp.cpu().numpy(); vals[t] = val.cpu().numpy()
            cand, glob, reward, done, infos = env.step(acts_t[t], acts_c[t], acts_w[t], acts_s[t])
            rews[t] = np.clip(reward * args.reward_scale, -args.reward_clip, args.reward_clip)
            dones[t] = done.astype(np.float32)
        adv = np.zeros_like(rews); last = np.zeros(B, np.float32)
        for t in reversed(range(T)):
            next_val = np.zeros(B, np.float32) if t == T - 1 else vals[t + 1]
            delta = rews[t] + args.gamma * next_val * (1 - dones[t]) - vals[t]
            last = delta + args.gamma * args.gae * (1 - dones[t]) * last
            adv[t] = last
        ret = np.clip(adv + vals, -args.ret_clip, args.ret_clip)
        c = torch.from_numpy(cands.reshape(-1, cands.shape[2], cands.shape[3])).to(device)
        g = torch.from_numpy(globs.reshape(-1, globs.shape[2])).to(device)
        at = torch.from_numpy(acts_t.reshape(-1)).to(device); ac = torch.from_numpy(acts_c.reshape(-1)).to(device)
        aw = torch.from_numpy(acts_w.reshape(-1)).to(device); as_ = torch.from_numpy(acts_s.reshape(-1)).to(device)
        old_logp = torch.from_numpy(logps.reshape(-1)).to(device)
        adv_t = torch.from_numpy(adv.reshape(-1)).to(device)
        ret_t = torch.from_numpy(ret.reshape(-1)).to(device)
        adv_std = adv_t.std()
        if not torch.isfinite(adv_std) or float(adv_std) < 1e-6:
            adv_t = torch.zeros_like(adv_t)
        else:
            adv_t = ((adv_t - adv_t.mean()) / (adv_std + 1e-8)).clamp(-5, 5)
        n = len(at); total_loss = 0.0; bad_step = False
        for epoch in range(args.ppo_epochs):
            perm = torch.randperm(n, device=device)
            for start_i in range(0, n, args.minibatch):
                mb = perm[start_i:start_i + args.minibatch]
                new_logp, ent, value = model.evaluate_actions(c[mb], g[mb], (at[mb], ac[mb], aw[mb], as_[mb]))
                if not (torch.isfinite(new_logp).all() and torch.isfinite(value).all() and torch.isfinite(ent).all()):
                    print("NONFINITE skip", flush=True); continue
                log_ratio = (new_logp - old_logp[mb]).clamp(-20, 20)
                ratio = torch.exp(log_ratio)
                surr1 = ratio * adv_t[mb]
                surr2 = torch.clamp(ratio, 1 - args.clip, 1 + args.clip) * adv_t[mb]
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = F.smooth_l1_loss(value, ret_t[mb])
                loss = policy_loss + args.vf_coef * value_loss - args.ent_coef * ent.mean()
                if not torch.isfinite(loss):
                    print("NONFINITE skip", flush=True); continue
                opt.zero_grad()
                loss.backward()
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                if not torch.isfinite(grad_norm):
                    print("NONFINITE grad skip", flush=True)
                    opt.zero_grad()
                    continue
                opt.step()
                if not all(torch.isfinite(p).all() for p in model.parameters()):
                    print("NONFINITE weights -> restore", flush=True)
                    model.load_state_dict(last_good)
                    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
                    bad_step = True
                    break
                total_loss += float(loss.detach())
            if bad_step:
                break
        if isinstance(infos, dict):
            eq = np.asarray(infos["equity"], np.float32)
            info = {"iteration": it, "start_iter": start_iter,
                "elapsed_s": round(time.time() - start, 1),
                    "mean_reward": float(rews.mean()), "mean_equity": float(eq.mean()),
                    "min_equity": float(eq.min()), "max_equity": float(eq.max()),
                    "mean_reps": float(infos["reps"].mean()),
                    "mean_switches": float(infos["switches"].mean()),
                    "mean_out": float(infos["out_steps"].mean()),
                    "mean_hedged": float(infos["hedged"].mean()),
                    "policy_loss": total_loss / max(1, args.ppo_epochs * ((n + args.minibatch - 1) // args.minibatch))}
        else:
            eq = np.asarray([info["equity"] for info in infos], np.float32)
            info = {"iteration": it, "start_iter": start_iter,
                "elapsed_s": round(time.time() - start, 1),
                    "mean_reward": float(rews.mean()), "mean_equity": float(eq.mean()),
                    "min_equity": float(eq.min()), "max_equity": float(eq.max()),
                    "mean_reps": float(np.mean([i["reps"] for i in infos])),
                    "mean_switches": float(np.mean([i["switches"] for i in infos])),
                    "mean_out": float(np.mean([i["out_steps"] for i in infos])),
                    "mean_hedged": float(np.mean([i.get("hedged", 0.0) for i in infos])),
                    "policy_loss": total_loss / max(1, args.ppo_epochs * ((n + args.minibatch - 1) // args.minibatch))}
        if val_panels is not None and (it % args.val_every == 0 or it == 1 or it == args.iterations):
            prev_withdraw = model.allow_withdraw
            model.allow_withdraw = True
            val = evaluate_policy(model, val_panels, device, args.horizon, args.reward_mode)
            last_val = {f"val_{k}": v for k, v in val.items()}
            info.update(last_val)
            if train_eval_panels is not None:
                tr_eval = evaluate_policy(model, train_eval_panels, device, args.horizon, args.reward_mode)
                last_train = {"train_net_t5_pct": tr_eval["net_t5_pct"],
                              "train_net_mean_pct": tr_eval["ret_pct"],
                              "train_net_median_pct": tr_eval["median_ret_pct"],
                              "train_net_dd_pct": tr_eval["dd_pct"]}
                info.update(last_train)
            model.allow_withdraw = prev_withdraw
            select_value = float(val[{"net_t5": "net_t5_pct", "robust": "robust_pct"}.get(args.select_metric, "score")])
            if select_value > best_score:
                best_score = select_value
                torch.save({"state_dict": model.state_dict(),
                            "config": {"n_candidates_features": cand.shape[2],
                                       "n_global_features": glob.shape[1],
                                       "d": args.d_model,
                                       "params": model.param_count()},
                            "iteration": it, "val": val, "selection": args.select_metric,
                            "select_value": select_value}, out / "best.pt")
                (out / "best.json").write_text(json.dumps({"iteration": it, "val": val,
                                                           "selection": args.select_metric,
                                                           "select_value": select_value}, indent=1))
                print("BEST", json.dumps(val), flush=True)
            print("VAL", json.dumps(val), flush=True)
        info.update(last_val)
        info.update(last_train)
        history.write(json.dumps(info) + "\n"); history.flush()
        (out / "progress.json").write_text(json.dumps({"phase": "ppo", **info, "params": model.param_count(),
                                                       "total_iterations": args.iterations,
                                                       "device": str(device), "batch": args.batch}, indent=1))
        torch.save({"state_dict": model.state_dict(), "config": {"n_candidates_features": cand.shape[2],
                    "n_global_features": glob.shape[1], "d": args.d_model,
                    "params": model.param_count()}, "iteration": it}, out / "model.pt")
        if it % max(1, args.save_every) == 0 or it == args.iterations:
            torch.save({"state_dict": model.state_dict(), "optimizer": opt.state_dict(),
                        "config": {"n_candidates_features": cand.shape[2],
                                   "n_global_features": glob.shape[1], "d": args.d_model,
                                   "params": model.param_count()},
                        "iteration": it}, out / "latest.pt")
        print(json.dumps(info), flush=True)
        if args.max_minutes and time.time() - start > args.max_minutes * 60:
            print("time limit", flush=True); break
    if env is not None and callable(getattr(env, "close", None)):
        env.close()
    (out / "done.json").write_text(json.dumps({"done": True, "params": model.param_count()}))
    print("DONE", out, flush=True)


if __name__ == "__main__":
    main()
