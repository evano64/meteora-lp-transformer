#!/usr/bin/env python3
"""Grid de construction de portefeuille sur le selecteur de production.

On garde le ranking du selecteur et on teste :
- top_k 3/5/10, equal vs score/vol, floor/cap ;
- TP/SL 2/-0.5, 1.5/-0.5, 2/-0.3, sans TP/SL ;
- no-trade gate sur le score du top pool ou sur le desaccord de l'ensemble ;
- filtre vol <= 8.
Evaluation sur le test 5 319 pool-jours, cout 0,05 et 0,10 %/reposition.
"""
from __future__ import annotations

import itertools
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import selector_portfolio as sp  # noqa: E402

CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"
PROD = ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt"


def predict_members():
    X = np.load(CACHE / "X_test.npy")
    rows = json.load(open(CACHE / "rows_test.json"))
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in json.load(open(ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"))["rows"]
               if not x.get("skipped")}
    ck = torch.load(PROD, map_location="cpu", weights_only=False)
    scores = []
    for m in ck["members"]:
        model = sp.Selector(X.shape[1]); model.load_state_dict(m["model"]); model.eval()
        Xs = np.clip((X - m["x_mean"]) / m["x_std"], -10, 10)
        with torch.no_grad():
            pn, pt, pd = model(torch.from_numpy(Xs.astype(np.float32)))
        scores.append(pn.numpy() + 0.5 * (torch.sigmoid(pt).numpy() - torch.sigmoid(pd).numpy()))
    S = np.stack(scores, 0)
    return S.mean(0), S.std(0), rows, actuals


def constrain(w, floor, cap):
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


def summary(vals):
    a = np.asarray(vals, float)
    s = np.sort(a)
    k = max(1, int(np.ceil(0.05 * len(a))))
    eq = np.concatenate(([1.0], np.cumprod(1 + a / 100)))
    peak = np.maximum.accumulate(eq)
    return {
        "mean": float(a.mean()), "median": float(np.median(a)),
        "pct_1_2": float(((a >= 1) & (a <= 2)).mean() * 100),
        "pct_positive": float((a > 0).mean() * 100),
        "cvar_5": float(s[:k].mean()), "multiple": float(eq[-1]),
        "max_dd": float(np.max((peak - eq) / peak) * 100),
    }


def evaluate(score, std, rows, actuals, top_k, alloc, floor, cap, cost, tp, sl, gate_score, gate_std, vol_filter):
    by = defaultdict(list)
    for s, sd, r in zip(score, std, rows):
        item = actuals.get(int(r["index"]))
        if item is None:
            continue
        if vol_filter and float(r["feats"][1]) > 8.0:
            continue
        by[int(r["timestamp"]) // 86400].append((float(s), float(sd), float(item[0]), int(item[1]), r))
    days = []
    for d in sorted(by):
        cand = sorted(by[d], key=lambda x: x[0], reverse=True)
        if not cand:
            continue
        if gate_score > 0 and cand[0][0] < gate_score:
            continue
        if gate_std > 0 and cand[0][1] > gate_std:
            continue
        cand = cand[:top_k]
        if alloc == "equal":
            w = np.ones(len(cand)) / len(cand)
        else:
            raw = np.asarray([max(x[0], 0.0) / max(float(x[4]["feats"][1]), 1e-3) for x in cand])
            w = constrain(raw, floor, cap)
        vals = []
        for (_, _, gross, reps, _), wi in zip(cand, w):
            x = gross - cost * reps
            if tp is not None:
                x = min(x, tp)
            if sl is not None:
                x = max(x, sl)
            vals.append(x)
        days.append(float(np.sum(w * np.array(vals))))
    return summary(days)


def main():
    score, std, rows, actuals = predict_members()
    print("rows", len(rows), "score mean", float(score.mean()), "std mean", float(std.mean()), flush=True)
    baselines = {}
    for cost in (0.05, 0.10):
        baselines[cost] = evaluate(score, std, rows, actuals, 5, "score_vol", 0.05, 0.50, cost, 2.0, -0.5, 0.0, 0.0, False)
        print("baseline", cost, baselines[cost], flush=True)
    results = []
    for top_k, alloc, (floor, cap), (tp, sl), gs, gd, vf in itertools.product(
        (3, 5, 10), ("equal", "score_vol"), ((0.05, 0.50), (0.10, 0.40), (0.20, 0.50)),
        ((2.0, -0.5), (1.5, -0.5), (2.0, -0.3), (None, None)), (0.0, 0.2, 0.4, 0.6), (0.0, 0.1, 0.2, 0.3), (False, True)
    ):
        for cost in (0.05, 0.10):
            s = evaluate(score, std, rows, actuals, top_k, alloc, floor, cap, cost, tp, sl, gs, gd, vf)
            results.append({"top_k": top_k, "alloc": alloc, "floor": floor, "cap": cap, "tp": tp, "sl": sl,
                            "gate_score": gs, "gate_std": gd, "vol_filter": vf, "cost": cost, **s})
    out = ROOT / "runs" / "selector_portfolio_grid"
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"baseline": baselines, "results": results}, indent=1))
    for cost in (0.05, 0.10):
        rs = [r for r in results if r["cost"] == cost]
        rs.sort(key=lambda r: (r["multiple"], r["median"]), reverse=True)
        print(f"\nTOP cost={cost} by multiple")
        for r in rs[:10]:
            print(f"  mult={r['multiple']:.3f} mean={r['mean']:+.3f} med={r['median']:+.3f} 1-2={r['pct_1_2']:.1f} dd={r['max_dd']:.2f} | k={r['top_k']} {r['alloc']} floor={r['floor']} cap={r['cap']} tp={r['tp']} sl={r['sl']} gs={r['gate_score']} gd={r['gate_std']} vf={r['vol_filter']}")
        rs.sort(key=lambda r: (r["median"], r["mean"]), reverse=True)
        print(f"\nTOP cost={cost} by median")
        for r in rs[:10]:
            print(f"  m={r['median']:+.3f} mean={r['mean']:+.3f} 1-2={r['pct_1_2']:.1f} dd={r['max_dd']:.2f} mult={r['multiple']:.3f} | k={r['top_k']} {r['alloc']} floor={r['floor']} cap={r['cap']} tp={r['tp']} sl={r['sl']} gs={r['gate_score']} gd={r['gate_std']} vf={r['vol_filter']}")


if __name__ == "__main__":
    main()
