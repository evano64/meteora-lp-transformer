#!/usr/bin/env python3
"""Fine-tune le selecteur cross-pool avec un cout de reposition realiste.

Le selecteur de production a ete entraine avec 1 bp/reposition. Ici on reprend
les 5 membres de l'ensemble et on les fine-tune sur les memes features avec un
label `net - cost * repositions`, puis on evalue le portefeuille top-5 a
plusieurs couts.

Usage:
  python scripts/finetune_selector_cost.py --mode finetune --cost 0.05 --out runs/finetune_selector_cost/c05
  python scripts/finetune_selector_cost.py --mode eval --checkpoint runs/finetune_selector_cost/c05/selector.pt
"""
from __future__ import annotations

import argparse
import bisect
import json
import math
import pathlib
import sys
import zlib
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.real_bars import RealBarsDataset  # noqa: E402
import selector_portfolio as sp  # noqa: E402

BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
TRAIN_LABELS = ROOT / "runs" / "best_fee_corrected" / "train_labels_v2.json"
TEST_FEATURES = ROOT / "runs" / "eval" / "ppo_no_partial_all.json"
TEST_ACTUALS = ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"
PROD = ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt"
CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"
TP, SL = 2.0, -0.5


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("finetune", "eval"), default="finetune")
    ap.add_argument("--cost", type=float, default=0.05, help="cout par reposition en %% du capital")
    ap.add_argument("--eval-costs", default="0.01,0.02,0.05,0.1,0.2")
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "finetune_selector_cost" / "c05")
    ap.add_argument("--checkpoint", type=pathlib.Path, default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def load_json(p):
    return json.load(open(p))


def build_or_load(split: str, labels: dict, dataset: RealBarsDataset):
    CACHE.mkdir(parents=True, exist_ok=True)
    xp = CACHE / f"X_{split}.npy"
    rp = CACHE / f"rows_{split}.json"
    if xp.exists() and rp.exists():
        return np.load(xp), load_json(rp)
    print(f"build features {split} ({len(labels)} labels)...", flush=True)
    X, rows = sp.build_features(dataset, labels)
    np.save(xp, X)
    rp.write_text(json.dumps(rows))
    print(f"cached {split}: X={X.shape} rows={len(rows)}", flush=True)
    return X, rows


def labels_for_train(rows, labels):
    ys_net, ys_t, ys_d = [], [], []
    for r in rows:
        lab = labels[str(r["index"])]
        net = float(lab.get("net_pct") or 0.0)
        reps = int(lab.get("repositions") or 0)
        ys_net.append(net)
        ys_t.append(1.0 if net >= 1.0 else 0.0)
        ys_d.append(1.0 if net <= -0.5 else 0.0)
    return np.asarray(ys_net, np.float32), np.asarray(ys_t, np.float32), np.asarray(ys_d, np.float32)


def actuals_for_test(rows, actuals):
    ys_net, ys_reps = [], []
    for r in rows:
        item = actuals.get(int(r["index"]))
        if item is None:
            ys_net.append(0.0); ys_reps.append(0)
        else:
            ys_net.append(float(item[0])); ys_reps.append(int(item[1]))
    return np.asarray(ys_net, np.float32), np.asarray(ys_reps, np.int32)


def loss_fn(pred_net, pred_t, pred_d, y_net, y_t, y_d):
    return (
        F.mse_loss(pred_net, y_net)
        + 0.5 * F.binary_cross_entropy_with_logits(pred_t, y_t)
        + 0.5 * F.binary_cross_entropy_with_logits(pred_d, y_d)
    )


def train_member(init_state, x_mean, x_std, Xtr, ytr, Xva, yva, args, device, seed):
    torch.manual_seed(seed)
    model = sp.Selector(Xtr.shape[1]).to(device)
    if init_state is not None:
        try:
            model.load_state_dict(init_state)
        except Exception as e:
            print("init state ignored:", e, flush=True)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    xm = torch.from_numpy(x_mean.astype(np.float32)).to(device)
    xs = torch.from_numpy(x_std.astype(np.float32)).to(device)
    best = None
    best_state = None
    bad = 0
    n = len(Xtr)
    for epoch in range(args.epochs):
        perm = torch.randperm(n)
        model.train()
        total = 0.0
        for start in range(0, n, args.batch):
            idx = perm[start:start + args.batch]
            xb = torch.from_numpy(Xtr[idx.numpy()]).to(device)
            xb = torch.clamp((xb - xm) / xs, -10, 10)
            yn = torch.from_numpy(ytr[0][idx.numpy()]).to(device)
            yt = torch.from_numpy(ytr[1][idx.numpy()]).to(device)
            yd = torch.from_numpy(ytr[2][idx.numpy()]).to(device)
            pn, pt, pd = model(xb)
            loss = loss_fn(pn, pt, pd, yn, yt, yd)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss) * len(idx)
        model.eval()
        with torch.no_grad():
            xv = torch.from_numpy(Xva).to(device)
            xv = torch.clamp((xv - xm) / xs, -10, 10)
            pn, pt, pd = model(xv)
            val = float(loss_fn(pn, pt, pd,
                                torch.from_numpy(yva[0]).to(device),
                                torch.from_numpy(yva[1]).to(device),
                                torch.from_numpy(yva[2]).to(device)))
        print(f"  epoch {epoch+1:02d} train={total/n:.5f} val={val:.5f}", flush=True)
        if best is None or val < best - 1e-6:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    return best_state, best


def predict(ckpt, X, device):
    pn_all, pt_all, pd_all = [], [], []
    for m in ckpt["members"]:
        model = sp.Selector(X.shape[1]).to(device)
        model.load_state_dict(m["model"])
        model.eval()
        Xs = np.clip((X - m["x_mean"]) / m["x_std"], -10, 10)
        with torch.no_grad():
            pn, pt, pd = model(torch.from_numpy(Xs.astype(np.float32)).to(device))
        pn_all.append(pn.cpu().numpy())
        pt_all.append(torch.sigmoid(pt).cpu().numpy())
        pd_all.append(torch.sigmoid(pd).cpu().numpy())
    return np.mean(pn_all, 0), np.mean(pt_all, 0), np.mean(pd_all, 0)


def eval_portfolio(ckpt, X, rows, actuals, cost, top_k=5, allocation="score_vol", floor=0.05, cap=0.50):
    pn, pt, pd = predict(ckpt, X, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    enriched = []
    for r, a, b, c in zip(rows, pn, pt, pd):
        item = actuals.get(int(r["index"]))
        if item is None:
            continue
        gross, reps = float(item[0]), int(item[1])
        actual = gross - cost * reps
        enriched.append({
            **r,
            "pred_net": float(a), "p_target": float(b), "p_danger": float(c),
            "score": float(a + 0.5 * (b - c)),
            "actual_gross": gross, "repositions": reps,
            "actual": actual, "clipped": float(np.clip(actual, SL, TP)),
        })
    by_day = defaultdict(list)
    for r in enriched:
        by_day[int(r["timestamp"]) // 86400].append(r)
    days = []
    equity = 1.0
    for d in sorted(by_day):
        cand = sorted(by_day[d], key=lambda r: r["score"], reverse=True)[:top_k]
        if not cand:
            continue
        w = sp.portfolio_weights(cand, allocation, floor, cap)
        raw = float(np.sum(w * np.asarray([r["actual"] for r in cand])))
        clipped = float(np.sum(w * np.asarray([r["clipped"] for r in cand])))
        equity *= 1 + clipped / 100
        days.append({"day": d, "raw": raw, "clipped": clipped, "pools": cand})
    summary = sp.summarize([x["clipped"] for x in days])
    return {"cost": cost, "summary": summary, "days": len(days)}


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device", device, "mode", args.mode, "cost", args.cost, flush=True)

    train_labels = load_json(TRAIN_LABELS)["per_episode"]["PPO no-partial"]
    test_labels = load_json(TEST_FEATURES)["per_episode"]["PPO no-partial"]
    actual_rows = load_json(TEST_ACTUALS)["rows"]
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in actual_rows if not x.get("skipped")}

    ds = RealBarsDataset(BARS, INDEX)
    Xtr, rows_tr = build_or_load("train", train_labels, ds)
    Xte, rows_te = build_or_load("test", test_labels, ds)

    if args.mode == "eval":
        ckpt_path = args.checkpoint or (args.out / "selector.pt")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        for c in [float(x) for x in args.eval_costs.split(",") if x.strip()]:
            print(json.dumps(eval_portfolio(ckpt, Xte, rows_te, actuals, c), indent=1), flush=True)
        return

    # Training rows: only those with a label; cost-adjusted target.
    y_net_all, y_t_all, y_d_all = labels_for_train(rows_tr, train_labels)
    y_net_all = y_net_all - args.cost * np.asarray([int(train_labels[str(r["index"])].get("repositions") or 0) for r in rows_tr], np.float32)
    y_net_all = np.clip(y_net_all, SL, TP).astype(np.float32)
    y_t_all = (y_net_all >= 1.0).astype(np.float32)
    y_d_all = (y_net_all <= -0.5).astype(np.float32)

    pools = np.asarray([str(r["pool"]) for r in rows_tr])
    fold_id = np.asarray([zlib.crc32(p.encode()) % args.folds for p in pools], np.int64)
    prod = torch.load(PROD, map_location="cpu", weights_only=False)
    members = []
    for fold in range(args.folds):
        va = fold_id == fold
        tr = ~va
        # If a fold is too small, fall back to a random 10% split.
        if va.sum() < 200 or tr.sum() < 1000:
            rng = np.random.default_rng(args.seed + fold)
            va = rng.random(len(rows_tr)) < 0.1
            tr = ~va
        init = prod["members"][fold]["model"] if fold < len(prod["members"]) else None
        # Use the production normalizer for transfer; recompute is unnecessary
        # because the features are identical.
        x_mean = prod["members"][fold]["x_mean"] if fold < len(prod["members"]) else Xtr[tr].mean(0)
        x_std = prod["members"][fold]["x_std"] if fold < len(prod["members"]) else Xtr[tr].std(0) + 1e-6
        ytr = (y_net_all[tr], y_t_all[tr], y_d_all[tr])
        yva = (y_net_all[va], y_t_all[va], y_d_all[va])
        print(f"fold {fold}: train={int(tr.sum())} val={int(va.sum())}", flush=True)
        state, val = train_member(init, x_mean, x_std, Xtr[tr], ytr, Xtr[va], yva, args, device, args.seed + fold)
        members.append({"model": state, "x_mean": np.asarray(x_mean, np.float32), "x_std": np.asarray(x_std, np.float32), "val_loss": float(val)})

    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = {"members": members, "feature_names": [], "cost": args.cost, "train_rows": len(rows_tr)}
    torch.save(ckpt, args.out / "selector.pt")
    print("saved", args.out / "selector.pt", flush=True)
    for c in [float(x) for x in args.eval_costs.split(",") if x.strip()]:
        print(json.dumps(eval_portfolio(ckpt, Xte, rows_te, actuals, c), indent=1), flush=True)


if __name__ == "__main__":
    main()
