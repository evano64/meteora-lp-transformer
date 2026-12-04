#!/usr/bin/env python3
"""Backtest live-lite : selecteur top-1 + range 35 % statique, sans TP/SL.

Le vrai live du 30/11 a utilise le selecteur (pas le modele d'execution
single-pool) pour choisir MASK-SOL, puis un range 35 % centre tenu 22 h.
Ce script rejoue ce choix sur les 7 lots + un echantillon 4 Go et mesure le
rendement net 24 h, sans TP/SL.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
import selector_portfolio as sp  # noqa: E402
from meteora_lp.portfolio_env import PortfolioEnv  # noqa: E402
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
MANIFEST = ROOT / "runs" / "test_sets" / "manifest.json"
RESERVED = ROOT / "runs" / "test_sets" / "reserved_pools.txt"
SELECTOR = ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt"


def score_rows(X, rows):
    ck = torch.load(SELECTOR, map_location="cpu", weights_only=False)
    scores = []
    for m in ck["members"]:
        model = sp.Selector(X.shape[1])
        model.load_state_dict(m["model"]); model.eval()
        Xs = np.clip((X - m["x_mean"]) / m["x_std"], -10, 10)
        with torch.no_grad():
            pn, pt, pd = model(torch.from_numpy(Xs.astype(np.float32)))
        scores.append(pn.numpy() + 0.5 * (torch.sigmoid(pt).numpy() - torch.sigmoid(pd).numpy()))
    s = np.mean(scores, axis=0)
    for r, v in zip(rows, s):
        r["score"] = float(v)
    return rows


def features_for(ds, indices):
    labels = {}
    for idx in indices:
        bars, _ = ds.read_episode(int(idx))
        labels[str(int(idx))] = {"timestamp": int(bars[0].get("timestamp") or 0)}
    X, rows = sp.build_features(ds, labels)
    return score_rows(X, rows)


def panel_one(ds, idx):
    bars, meta = ds.read_episode(int(idx))
    return {
        "open": np.asarray([[float(b["open"]) for b in bars]], np.float32),
        "high": np.asarray([[float(b["high"]) for b in bars]], np.float32),
        "low": np.asarray([[float(b["low"]) for b in bars]], np.float32),
        "close": np.asarray([[float(b["close"]) for b in bars]], np.float32),
        "volume": np.asarray([[float(b["volume_sol"]) for b in bars]], np.float32),
        "fees": np.asarray([[float(b["fees_sol"]) for b in bars]], np.float32),
        "meta": [meta], "start_ts": None, "fee_scale": 1.0,
    }


def static_return(panel):
    env = PortfolioEnv(panel)
    cand, glob = env.reset()
    info = env.info()
    for t in range(240):
        if t == 0:
            at, ac, aw, ass = 1, 0, 4, 2  # open, 35 %, centre
        else:
            at, ac, aw, ass = 0, 0, 0, 0  # keep statique
        (cand, glob), _, done, info = env.step(at, ac, aw, ass)
        if done:
            break
    return {"equity": float(info["equity"]), "ret_pct": 100.0 * (float(info["equity"]) - 1.0),
            "max_dd": float(info["max_dd"]), "fees": float(info["fees"])}


def summarize(rows):
    r = np.asarray([x["ret_pct"] for x in rows], float)
    dd = np.asarray([x["max_dd"] for x in rows], float)
    lo, hi = np.percentile(r, [5, 95]) if len(r) >= 4 else (r.min(), r.max())
    trim = r[(r >= lo) & (r <= hi)]
    return {"n": len(r), "mean_ret_pct": float(r.mean()), "median_ret_pct": float(np.median(r)),
            "trim5_ret_pct": float(trim.mean()) if len(trim) else float(r.mean()),
            "pct_positive": float((r > 0).mean() * 100), "mean_dd_pct": float(100 * dd.mean()),
            "worst5_ret_pct": float(np.percentile(r, 5)) if len(r) >= 4 else float(r.min())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "live_lite_top1")
    ap.add_argument("--broad-groups", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-volume", type=float, default=0.0)
    ap.add_argument("--min-fees", type=float, default=0.0)
    args = ap.parse_args()
    ds = RealBarsDataset(BARS, INDEX)
    by_pool = defaultdict(list)
    for i, ep in enumerate(ds.episodes):
        by_pool[str(ep["pool"])].append(i)
    manifest = json.loads(MANIFEST.read_text())
    results = {}
    all_rows = []
    for s in manifest["sets"]:
        rows = []
        pools = [str(p["pool"]) for p in s["pools"]]
        max_ep = min(4, max((len(by_pool[p]) for p in pools), default=0))
        for j in range(max_ep):
            idxs = []
            for p in pools:
                if p in by_pool and j < len(by_pool[p]):
                    idxs.append(by_pool[p][j])
            if len(idxs) < 2:
                continue
            feats = features_for(ds, idxs)
            best = max(feats, key=lambda x: x["score"])
            ret = static_return(panel_one(ds, best["index"]))
            ret.update({"pool": best["pool"], "score": best["score"], "episode": best["index"]})
            rows.append(ret)
        all_rows.extend(rows)
        results[s["name"]] = {"type": s["type"], "rows": rows, "summary": summarize(rows)}
        print(s["name"], results[s["name"]]["summary"], flush=True)
    # 4 Go : groupes de 10 pools, top-1 par groupe, un episode par pool.
    reserved = set(RESERVED.read_text().split())
    all_pools = [p for p in sorted(by_pool) if p not in reserved]
    if args.min_volume > 0 or args.min_fees > 0:
        active = []
        for p in all_pools:
            try:
                idx = int(by_pool[p][0])
                bars, _ = ds.read_episode(idx)
                vol = sum(float(b["volume_sol"]) for b in bars)
                fees = sum(float(b["fees_sol"]) for b in bars)
                if vol >= args.min_volume and fees >= args.min_fees:
                    active.append(p)
            except Exception:
                pass
        all_pools = active
        print("active pools", len(all_pools), flush=True)
    rng = np.random.default_rng(args.seed)
    broad_rows = []
    for g in range(args.broad_groups):
        chosen = list(rng.choice(all_pools, size=min(10, len(all_pools)), replace=False))
        idxs = [int(rng.choice(by_pool[p])) for p in chosen]
        feats = features_for(ds, idxs)
        best = max(feats, key=lambda x: x["score"])
        ret = static_return(panel_one(ds, best["index"]))
        ret.update({"pool": best["pool"], "score": best["score"], "episode": best["index"]})
        broad_rows.append(ret)
        if (g + 1) % 10 == 0:
            print("broad", g + 1, "/", args.broad_groups, flush=True)
    all_rows.extend(broad_rows)
    results["real_4gb_top1"] = {"type": "real_broad", "rows": broad_rows,
                                "summary": summarize(broad_rows)}
    results["all"] = {"type": "aggregate", "rows": all_rows, "summary": summarize(all_rows)}
    print("real_4gb_top1", results["real_4gb_top1"]["summary"], flush=True)
    print("all", results["all"]["summary"], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["# Live-lite rejoue — selecteur top-1 + 35 % statique, sans TP/SL", "",
             "Le vrai live a utilise le selecteur (pas le modele single-pool d'execution) pour choisir un pool,",
             "puis un range 35 % centre tenu. Ce backtest rejoue ce choix sur les 7 lots et un echantillon 4 Go.", "",
             "| Jeu | n | Mean % | Median % | Trim5 % | Positifs | DD % | Worst5 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        s = r["summary"]
        lines.append(f"| {name} | {s['n']} | {s['mean_ret_pct']:+.2f} | {s['median_ret_pct']:+.2f} | "
                     f"{s['trim5_ret_pct']:+.2f} | {s['pct_positive']:.1f}% | {s['mean_dd_pct']:.1f} | {s['worst5_ret_pct']:+.1f} |")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
