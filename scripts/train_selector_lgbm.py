#!/usr/bin/env python3
"""Selecteur de pools — alternative LightGBM (regression + target/danger).

Meme data que le selecteur de production : 26 255 pool-jours train,
5 319 test, features 18 + rangs cross-sectionnels par jour.
On entraine 5 folds par pool, puis on average les 5 modeles sur le test.
Evaluation top-5, TP2/SL-0.5, cout 0.05/0.10 %/reposition.
"""
from __future__ import annotations

import json
import pathlib
import sys
import zlib
from collections import defaultdict

import numpy as np
import lightgbm as lgb

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"
TP, SL = 2.0, -0.5


def add_cross_section(X, rows):
    by_day = defaultdict(list)
    for i, r in enumerate(rows):
        by_day[int(r["timestamp"]) // 86400].append(i)
    cols = [0, 1, 3, 4, 5, 8]
    out = np.zeros((len(rows), X.shape[1] + len(cols) + 4), dtype=np.float32)
    for day, idxs in by_day.items():
        idxs = np.asarray(idxs, dtype=np.int64)
        block = X[idxs]
        ranks = []
        for j in cols:
            v = block[:, j]
            order = np.argsort(np.argsort(v))
            ranks.append((order / max(len(v) - 1, 1)).astype(np.float32))
        ranks = np.stack(ranks, axis=1)
        med = np.asarray([np.median(block[:, j]) for j in (1, 4, 5)], dtype=np.float32)
        count = np.float32(np.log1p(len(idxs)))
        out[idxs, :X.shape[1]] = block
        out[idxs, X.shape[1]:X.shape[1] + len(cols)] = ranks
        out[idxs, X.shape[1] + len(cols):X.shape[1] + len(cols) + 3] = med
        out[idxs, -1] = count
    return out


def clip(v, lo, hi):
    return max(lo, min(hi, float(v)))


def summary(vals):
    a = np.asarray(vals, float)
    s = np.sort(a)
    k = max(1, int(np.ceil(0.05 * len(a))))
    eq = np.concatenate(([1.0], np.cumprod(1 + a / 100)))
    peak = np.maximum.accumulate(eq)
    return {
        "n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
        "pct_1_2": float(((a >= 1) & (a <= 2)).mean() * 100),
        "pct_0_3": float(((a >= 0) & (a <= 3)).mean() * 100),
        "pct_positive": float((a > 0).mean() * 100),
        "cvar_5": float(s[:k].mean()),
        "multiple": float(eq[-1]),
        "max_dd": float(np.max((peak - eq) / peak) * 100),
    }


def constrain_weights(w, floor=0.05, cap=0.50):
    w = np.asarray(w, float)
    if w.sum() <= 0:
        w = np.ones(len(w), float)
    w = w / w.sum()
    for _ in range(100):
        w = np.maximum(w, floor)
        w = w / w.sum()
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        if not under.any():
            break
        w[under] += excess * w[under] / w[under].sum()
        w = w / w.sum()
    return w


def eval_portfolio(pn, pt, pd, rows, actuals, cost, top_k=5):
    by = defaultdict(list)
    for r, a, b, c in zip(rows, pn, pt, pd):
        item = actuals.get(int(r["index"]))
        if item is None:
            continue
        gross, reps = float(item[0]), int(item[1])
        by[int(r["timestamp"]) // 86400].append((a + 0.5 * (b - c), gross, reps, r))
    days = []
    for d in sorted(by):
        cand = sorted(by[d], key=lambda x: x[0], reverse=True)[:top_k]
        if not cand:
            continue
        score = np.asarray([max(x[0], 0.0) for x in cand])
        vol = np.asarray([max(float(x[3]["feats"][1]), 1e-3) for x in cand])
        raw = score / vol
        w = constrain_weights(raw)
        vals = [np.clip(x[1] - cost * x[2], SL, TP) for x in cand]
        days.append(float(np.sum(w * np.asarray(vals))))
    return summary(days)


def main():
    Xtr = np.load(CACHE / "X_train.npy")
    Xte = np.load(CACHE / "X_test.npy")
    rows_tr = json.load(open(CACHE / "rows_train.json"))
    rows_te = json.load(open(CACHE / "rows_test.json"))
    labels = json.load(open(ROOT / "runs" / "best_fee_corrected" / "train_labels_v2.json"))["per_episode"]["PPO no-partial"]
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in json.load(open(ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"))["rows"]
               if not x.get("skipped")}
    Xtr = add_cross_section(Xtr, rows_tr)
    Xte = add_cross_section(Xte, rows_te)
    net = np.asarray([float(labels[str(r["index"])].get("net_pct") or 0.0) for r in rows_tr], np.float32)
    reps = np.asarray([int(labels[str(r["index"])].get("repositions") or 0) for r in rows_tr], np.float32)
    y = np.clip(net - 0.05 * reps, SL, TP).astype(np.float32)
    yt = (y >= 1.0).astype(np.int32)
    yd = (y <= -0.5).astype(np.int32)
    pools = np.asarray([str(r["pool"]) for r in rows_tr])
    fold_id = np.asarray([zlib.crc32(p.encode()) % 5 for p in pools], np.int64)
    print("X", Xtr.shape, Xte.shape, "y mean", float(y.mean()), "target", float(yt.mean()), "danger", float(yd.mean()), flush=True)

    pred_net = np.zeros((5, len(Xte)), np.float32)
    pred_t = np.zeros((5, len(Xte)), np.float32)
    pred_d = np.zeros((5, len(Xte)), np.float32)
    for fold in range(5):
        tr = fold_id != fold
        va = fold_id == fold
        print("fold", fold, "train", int(tr.sum()), "val", int(va.sum()), flush=True)
        reg = lgb.LGBMRegressor(
            n_estimators=800, learning_rate=0.03, num_leaves=31, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=100 + fold,
            n_jobs=8, verbose=-1,
        )
        reg.fit(Xtr[tr], y[tr], eval_set=[(Xtr[va], y[va])], eval_metric="l2",
                callbacks=[lgb.early_stopping(50, verbose=False)])
        clf_t = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=200 + fold,
            n_jobs=8, verbose=-1, is_unbalance=True,
        )
        clf_t.fit(Xtr[tr], yt[tr], eval_set=[(Xtr[va], yt[va])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        clf_d = lgb.LGBMClassifier(
            n_estimators=500, learning_rate=0.03, num_leaves=31, min_child_samples=50,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, random_state=300 + fold,
            n_jobs=8, verbose=-1, is_unbalance=True,
        )
        clf_d.fit(Xtr[tr], yd[tr], eval_set=[(Xtr[va], yd[va])], eval_metric="binary_logloss",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
        pred_net[fold] = reg.predict(Xte)
        pred_t[fold] = clf_t.predict_proba(Xte)[:, 1]
        pred_d[fold] = clf_d.predict_proba(Xte)[:, 1]
        print("  best_iter", reg.best_iteration_, clf_t.best_iteration_, clf_d.best_iteration_, flush=True)

    pn = pred_net.mean(0); pt = pred_t.mean(0); pd = pred_d.mean(0)
    for cost in (0.01, 0.05, 0.10):
        print("LGBM", json.dumps(eval_portfolio(pn, pt, pd, rows_te, actuals, cost), indent=1), flush=True)
    np.savez(ROOT / "runs" / "selector_rank_v2" / "lgbm_test_preds.npz", pn=pn, pt=pt, pd=pd)


if __name__ == "__main__":
    main()
