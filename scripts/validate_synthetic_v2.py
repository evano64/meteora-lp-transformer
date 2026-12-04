#!/usr/bin/env python3
"""Compare les distributions du generateur synthetique v2 au reel."""
from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402


def stats(bars_file, index_file, sample, seed=0):
    ds = RealBarsDataset(bars_file, index_file)
    rng = random.Random(seed)
    idxs = rng.sample(range(len(ds.episodes)), min(sample, len(ds.episodes)))
    rows = []
    for i in idxs:
        bars, meta = ds.read_episode(i)
        c = np.array([float(b["close"]) for b in bars])
        h = np.array([float(b["high"]) for b in bars])
        l = np.array([float(b["low"]) for b in bars])
        v = np.array([float(b["volume_sol"]) for b in bars])
        f = np.array([float(b["fees_sol"]) for b in bars])
        s = np.array([float(b["swaps"]) for b in bars])
        r = np.diff(np.log(np.maximum(c, 1e-18)))
        sd = r.std()
        jump = float((np.abs(r) > 5 * sd).mean()) if sd > 0 else 0.0
        ac = float(np.corrcoef(np.abs(r[:-1]), np.abs(r[1:]))[0, 1]) if len(r) > 2 and np.std(np.abs(r)) > 0 else 0.0
        kurt = float(((r - r.mean()) ** 4).mean() / (r.var() ** 2 + 1e-18)) if r.var() > 0 else 0.0
        dd = float((np.maximum.accumulate(c) - c).max() / np.maximum.accumulate(c).max())
        tvl = float(meta.get("tvl") or 0)
        fee_rate = float(f.sum() / v.sum()) if v.sum() > 0 else 0.0
        rows.append(dict(
            sd=sd, jump=jump, ac=ac, kurt=kurt, day_ret=float(c[-1] / c[0] - 1),
            dd=dd, logv=np.log1p(v.mean()), logf=np.log1p(f.mean()),
            swaps=np.log1p(s.mean()), fee_rate=fee_rate,
            fee_tvl=float(f.sum() / tvl) if tvl > 0 else 0,
            tvl=tvl, bin_step=int(meta.get("bin_step", 20)),
            range_pct=float((h.max() - l.min()) / max(c[0], 1e-18)),
            zero_vol=float((v <= 0).mean()),
        ))
    return rows


def pct(vals):
    a = np.asarray(vals, float)
    a = a[np.isfinite(a)]
    if len(a) == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (float(np.percentile(a, 10)), float(np.percentile(a, 50)),
            float(np.percentile(a, 90)), float(a.mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real-bars", default="/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
    ap.add_argument("--real-index", default="/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
    ap.add_argument("--synth-bars", default=str(ROOT / "runs" / "synthetic_v2_smoke" / "bars.jsonl"))
    ap.add_argument("--synth-index", default=str(ROOT / "runs" / "synthetic_v2_smoke" / "index.pkl"))
    ap.add_argument("--real-sample", type=int, default=2500)
    ap.add_argument("--synth-sample", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--active-only", action="store_true")
    args = ap.parse_args()
    real = stats(args.real_bars, args.real_index, args.real_sample, args.seed)
    syn = stats(args.synth_bars, args.synth_index, args.synth_sample, args.seed)
    if args.active_only:
        real = [r for r in real if r["zero_vol"] < 0.5]
        syn = [r for r in syn if r["zero_vol"] < 0.5]
    print(f"{'metric':12s} {'real p10/p50/p90/mean':>40s} {'synth p10/p50/p90/mean':>40s}")
    for k in ("sd", "jump", "ac", "kurt", "day_ret", "dd", "logv", "logf", "swaps",
              "fee_rate", "fee_tvl", "tvl", "range_pct", "zero_vol"):
        a = pct([r[k] for r in real])
        b = pct([r[k] for r in syn])
        print(f"{k:12s} " + " ".join(f"{x:9.4g}" for x in a) + "   " + " ".join(f"{x:9.4g}" for x in b))
    print("real bin steps", {b: sum(1 for r in real if r["bin_step"] == b) for b in sorted(set(r["bin_step"] for r in real))})
    print("synth bin steps", {b: sum(1 for r in syn if r["bin_step"] == b) for b in sorted(set(r["bin_step"] for r in syn))})
    # cross-pool correlation on synthetic panels
    panels = pathlib.Path(args.synth_bars).parent / "panels.jsonl"
    if panels.exists():
        ds = RealBarsDataset(args.synth_bars, args.synth_index)
        cs = []
        for line in panels.open().read().splitlines()[:100]:
            g = json.loads(line)
            rets, vols = [], []
            for item in g["pools"]:
                bars, _ = ds.read_episode(item["episode"])
                c = np.array([float(b["close"]) for b in bars])
                v = np.array([float(b["volume_sol"]) for b in bars])
                rets.append(np.diff(np.log(np.maximum(c, 1e-18))))
                vols.append(np.log1p(v))
            R = np.corrcoef(np.stack(rets))
            V = np.corrcoef(np.stack(vols))
            n = len(rets)
            cs.append((R[np.triu_indices(n, 1)].mean(), V[np.triu_indices(n, 1)].mean()))
        if cs:
            print("synth cross-pool corr ret/vol mean",
                  float(np.mean([x[0] for x in cs])), float(np.mean([x[1] for x in cs])))


if __name__ == "__main__":
    main()
