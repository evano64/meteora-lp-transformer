#!/usr/bin/env python3
"""Selecteur v2 : features cross-sectionnelles + ranking loss.

Objectif : capitaliser sur le selecteur de pool. On garde les memes donnees
(26 255 pool-jours train, 5 319 test) et on ajoute :

- des rangs cross-sectionnels par jour (fee yield, volume, turnover, vol,
  return, drift) ;
- des agregats de marche par jour (mediane fee yield, vol, turnover, nb pools) ;
- une **listwise ranking loss** par jour, en plus du MSE/BCE de production.

Le modele reste un MLP 3 tetes, 5-fold par pool. Evaluation top-5, TP2/SL-0.5,
cout 0,05-0,10 %/reposition, avec et sans filtre de risque simple.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import selector_portfolio as sp  # noqa: E402
import finetune_selector_cost as fsc  # noqa: E402

TP, SL = 2.0, -0.5
CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "selector_rank_v2")
    ap.add_argument("--cost", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--rank-weight", type=float, default=0.5)
    ap.add_argument("--rank-temp", type=float, default=0.5)
    ap.add_argument("--day-batch", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def load_cached():
    Xtr = np.load(CACHE / "X_train.npy")
    Xte = np.load(CACHE / "X_test.npy")
    rows_tr = json.load(open(CACHE / "rows_train.json"))
    rows_te = json.load(open(CACHE / "rows_test.json"))
    labels = json.load(open(ROOT / "runs" / "best_fee_corrected" / "train_labels_v2.json"))["per_episode"]["PPO no-partial"]
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in json.load(open(ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"))["rows"]
               if not x.get("skipped")}
    return Xtr, Xte, rows_tr, rows_te, labels, actuals


def rank_pct(v):
    order = np.argsort(np.argsort(v))
    if len(v) <= 1:
        return np.zeros_like(order, dtype=np.float32)
    return (order / (len(v) - 1)).astype(np.float32)


def add_cross_section(X, rows):
    by_day = defaultdict(list)
    for i, r in enumerate(rows):
        by_day[int(r["timestamp"]) // 86400].append(i)
    cols = [0, 1, 3, 4, 5, 8]
    out = np.zeros((len(rows), X.shape[1] + len(cols) + 4), dtype=np.float32)
    for day, idxs in by_day.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        block = X[idxs]
        ranks = np.stack([rank_pct(block[:, j]) for j in cols], axis=1)
        med = np.asarray([np.median(block[:, j]) for j in (1, 4, 5)], dtype=np.float32)
        count = np.float32(np.log1p(len(idxs)))
        out[idxs, :X.shape[1]] = block
        out[idxs, X.shape[1]:X.shape[1] + len(cols)] = ranks
        out[idxs, X.shape[1] + len(cols):X.shape[1] + len(cols) + 3] = med
        out[idxs, -1] = count
    return out


def labels_train(rows, labels, cost):
    net = np.asarray([float(labels[str(r["index"])].get("net_pct") or 0.0) for r in rows], np.float32)
    reps = np.asarray([int(labels[str(r["index"])].get("repositions") or 0) for r in rows], np.float32)
    y = np.clip(net - cost * reps, SL, TP).astype(np.float32)
    return y, (y >= 1.0).astype(np.float32), (y <= -0.5).astype(np.float32), reps


def day_groups(rows):
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[int(r["timestamp"]) // 86400].append(i)
    return [np.asarray(v, dtype=np.int64) for v in by.values() if v]


def rank_loss(scores, targets, groups, temp):
    losses = []
    for idx in groups:
        s = scores[idx] / temp
        t = targets[idx]
        p = torch.softmax(t / temp, dim=0)
        losses.append(-(p * torch.log_softmax(s, dim=0)).sum())
    return torch.stack(losses).mean() if losses else torch.zeros((), device=scores.device)


def train_fold(Xtr, ytr, tr_idx, va_idx, groups_tr, args, device, seed):
    torch.manual_seed(seed)
    n_features = Xtr.shape[1]
    model = sp.Selector(n_features).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    xm = torch.from_numpy(Xtr[tr_idx].mean(0).astype(np.float32)).to(device)
    xs = torch.from_numpy((Xtr[tr_idx].std(0) + 1e-6).astype(np.float32)).to(device)
    # day batches over the training subset
    train_set = set(int(i) for i in tr_idx)
    day_batches = []
    for g in groups_tr:
        g2 = np.asarray([i for i in g if int(i) in train_set], dtype=np.int64)
        if len(g2):
            day_batches.append(g2)
    rng = np.random.default_rng(seed)
    best = None
    best_state = None
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(len(day_batches))
        total = 0.0
        nb = 0
        for start in range(0, len(order), args.day_batch):
            idx = np.concatenate([day_batches[j] for j in order[start:start + args.day_batch]])
            xb = torch.from_numpy(Xtr[idx]).to(device)
            xb = torch.clamp((xb - xm) / xs, -10, 10)
            yb = torch.from_numpy(ytr[0][idx]).to(device)
            tb = torch.from_numpy(ytr[1][idx]).to(device)
            db = torch.from_numpy(ytr[2][idx]).to(device)
            pn, pt, pd = model(xb)
            loss = F.mse_loss(pn, yb) + 0.5 * F.binary_cross_entropy_with_logits(pt, tb) + 0.5 * F.binary_cross_entropy_with_logits(pd, db)
            if args.rank_weight > 0:
                # ranking per day inside this day batch
                local_groups = []
                offset = 0
                for j in order[start:start + args.day_batch]:
                    g = day_batches[j]
                    local_groups.append(torch.arange(offset, offset + len(g), device=device))
                    offset += len(g)
                loss = loss + args.rank_weight * rank_loss(pn, yb, local_groups, args.rank_temp)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
            nb += len(idx)
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(Xtr[va_idx]).to(device)
            xv = torch.clamp((xv - xm) / xs, -10, 10)
            pn, pt, pd = model(xv)
            val = float(F.mse_loss(pn, torch.from_numpy(ytr[0][va_idx]).to(device))
                        + 0.5 * F.binary_cross_entropy_with_logits(pt, torch.from_numpy(ytr[1][va_idx]).to(device))
                        + 0.5 * F.binary_cross_entropy_with_logits(pd, torch.from_numpy(ytr[2][va_idx]).to(device)))
        print(f"  epoch {epoch+1:02d} train={total/max(nb,1):.5f} val={val:.5f}", flush=True)
        if best is None or val < best - 1e-6:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    return best_state, best, xm.cpu().numpy(), xs.cpu().numpy()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device", device, flush=True)
    Xtr, Xte, rows_tr, rows_te, labels, actuals = load_cached()
    print("base features", Xtr.shape, Xte.shape, flush=True)
    Xtr = add_cross_section(Xtr, rows_tr)
    Xte = add_cross_section(Xte, rows_te)
    print("cs features", Xtr.shape, Xte.shape, flush=True)
    y, yt, yd, reps = labels_train(rows_tr, labels, args.cost)
    print("labels", y.shape, "mean", float(y.mean()), "pos", float((y > 0).mean()), flush=True)
    pools = np.asarray([str(r["pool"]) for r in rows_tr])
    fold_id = np.asarray([zlib.crc32(p.encode()) % args.folds for p in pools], np.int64)
    groups_tr = day_groups(rows_tr)
    members = []
    for fold in range(args.folds):
        va_idx = np.nonzero(fold_id == fold)[0]
        tr_idx = np.nonzero(fold_id != fold)[0]
        if len(va_idx) < 200 or len(tr_idx) < 1000:
            rng = np.random.default_rng(args.seed + fold)
            mask = rng.random(len(rows_tr)) < 0.1
            va_idx = np.nonzero(mask)[0]
            tr_idx = np.nonzero(~mask)[0]
        print(f"fold {fold}: train={len(tr_idx)} val={len(va_idx)}", flush=True)
        state, val, xm, xs = train_fold(Xtr, (y, yt, yd), tr_idx, va_idx, groups_tr, args, device, args.seed + fold)
        members.append({"model": state, "x_mean": xm.astype(np.float32), "x_std": xs.astype(np.float32), "val_loss": float(val)})
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = {"members": members, "feature_names": [], "cost": args.cost, "rank_weight": args.rank_weight}
    torch.save(ckpt, args.out / "selector.pt")
    print("saved", args.out / "selector.pt", flush=True)
    for c in (0.01, 0.05, 0.10):
        print("NEW", json.dumps(fsc.eval_portfolio(ckpt, Xte, rows_te, actuals, c), indent=1), flush=True)
    prod = torch.load(ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt", map_location="cpu", weights_only=False)
    for c in (0.01, 0.05, 0.10):
        print("PROD", json.dumps(fsc.eval_portfolio(prod, Xte[:, :18], rows_te, actuals, c), indent=1), flush=True)


if __name__ == "__main__":
    main()
