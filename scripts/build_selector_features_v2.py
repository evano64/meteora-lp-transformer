#!/usr/bin/env python3
"""Construit les features selecteur v2 depuis les 24 h precedentes.

Ajoute aux 18 features de production :
- tendance 1h/4h/12h/24h/48h, distance EMA 1h/4h/12h, RSI, drawdown/run-up,
  position dans le range ;
- volatilite 1h/4h/24h et ratio, acceleration volume/fees/swaps 1h/4h ;
- flags pump/crash, above EMA ;
- rangs cross-sectionnels par jour + agregats de marche.

Aucune donnee future : on n'utilise que les bougies precedentes et le prix
d'ouverture courant. Cache dans runs/finetune_selector_cost/cache/.
"""
from __future__ import annotations

import bisect
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
sys.path.insert(0, str(ROOT))
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"
BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")


def ema(v, span):
    alpha = 2.0 / (span + 1.0)
    out = float(v[0])
    for x in v[1:]:
        out = alpha * float(x) + (1 - alpha) * out
    return out


def rsi(closes, period=14):
    if len(closes) <= period:
        return 50.0
    d = np.diff(closes[-period - 1:])
    up = np.maximum(d, 0).mean()
    dn = np.maximum(-d, 0).mean()
    if dn <= 1e-12:
        return 100.0
    rs = up / dn
    return 100.0 - 100.0 / (1.0 + rs)


def stats(bars):
    closes = np.asarray([float(b["close"]) for b in bars], np.float64)
    highs = np.asarray([float(b["high"]) for b in bars], np.float64)
    lows = np.asarray([float(b["low"]) for b in bars], np.float64)
    vols = np.asarray([float(b.get("volume_sol") or 0) for b in bars], np.float64)
    fees = np.asarray([float(b.get("fees_sol") or 0) for b in bars], np.float64)
    swaps = np.asarray([float(b.get("swaps") or 0) for b in bars], np.float64)
    return closes, highs, lows, vols, fees, swaps


def ret(closes, k):
    if len(closes) <= k:
        return 0.0
    return float(closes[-1] / max(closes[-k - 1], 1e-18) - 1.0)


def vol(closes, k):
    if len(closes) <= k + 1:
        return 0.0
    r = np.diff(np.log(np.maximum(closes[-k - 1:], 1e-18)))
    return float(np.std(r) * 100.0)


def accel(x, k):
    if len(x) < k or x.mean() <= 1e-12:
        return 1.0
    return float(x[-k:].mean() / x.mean())


def new_features(prev_bars, current_open, prev_prev_close):
    if not prev_bars:
        return [0.0] * 24
    c, h, l, v, f, s = stats(prev_bars)
    close = float(c[-1])
    r1, r4, r12, r24 = ret(c, 12), ret(c, 48), ret(c, 144), ret(c, len(c) - 1)
    e1, e4, e12 = ema(c[-12:], 12), ema(c[-48:], 48), ema(c[-144:], 144)
    rsi14 = rsi(c, 14) / 100.0
    hi, lo = float(h.max()), float(l.min())
    dd = close / max(hi, 1e-18) - 1.0
    ru = close / max(lo, 1e-18) - 1.0
    pos = (close - lo) / max(hi - lo, 1e-18)
    v1, v4, v24 = vol(c, 12), vol(c, 48), vol(c, len(c) - 1)
    va1, va4 = accel(v, 12), accel(v, 48)
    fa1, fa4 = accel(f, 12), accel(f, 48)
    sa1 = accel(s, 12)
    r48 = float(current_open / max(prev_prev_close, 1e-18) - 1.0) if prev_prev_close else 0.0
    pump = 1.0 if (r24 > 0.5 and v1 > 0.8) else 0.0
    crash = 1.0 if r24 < -0.3 else 0.0
    above = 1.0 if close > e4 else 0.0
    return [
        np.clip(r1, -0.5, 0.5), np.clip(r4, -1.0, 1.0), np.clip(r12, -2.0, 2.0),
        np.clip(r24, -2.0, 2.0), np.clip(r48, -2.0, 2.0),
        np.clip(close / max(e1, 1e-18) - 1.0, -1, 1),
        np.clip(close / max(e4, 1e-18) - 1.0, -1, 1),
        np.clip(close / max(e12, 1e-18) - 1.0, -1, 1),
        rsi14, np.clip(dd, -1.0, 0.0), np.clip(ru, 0.0, 5.0), np.clip(pos, 0.0, 1.0),
        np.clip(v1, 0, 20), np.clip(v4, 0, 20), np.clip(v24, 0, 20),
        np.clip(v1 / max(v24, 1e-9), 0, 10), np.clip(va1, 0, 10), np.clip(va4, 0, 10),
        np.clip(fa1, 0, 10), np.clip(fa4, 0, 10), np.clip(sa1, 0, 10),
        pump, crash, above,
    ]


def add_cs(X, rows, new_idx, med_idx):
    by_day = defaultdict(list)
    for i, r in enumerate(rows):
        by_day[int(r["timestamp"]) // 86400].append(i)
    cols = new_idx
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
        med = np.asarray([np.median(block[:, j]) for j in med_idx], dtype=np.float32)
        out[idxs, :X.shape[1]] = block
        out[idxs, X.shape[1]:X.shape[1] + len(cols)] = ranks
        out[idxs, X.shape[1] + len(cols):X.shape[1] + len(cols) + 3] = med
        out[idxs, -1] = np.float32(np.log1p(len(idxs)))
    return out


def build(split, Xbase, rows, ds, by_pool):
    print(f"build {split}: {len(rows)} rows", flush=True)
    new = np.zeros((len(rows), 24), dtype=np.float32)
    for n, r in enumerate(rows):
        idx = int(r["index"])
        ep = ds.episodes[idx]
        pool = str(ep["pool"])
        items = by_pool.get(pool, [])
        starts = [x[0] for x in items]
        pos = bisect.bisect_left(starts, int(ep["start"]))
        prev_idx = items[pos - 1][1] if pos > 0 else None
        prev2_idx = items[pos - 2][1] if pos > 1 else None
        prev_bars = ds.read_episode(prev_idx)[0] if prev_idx is not None else []
        prev2_bars = ds.read_episode(prev2_idx)[0] if prev2_idx is not None else []
        prev2_close = float(prev2_bars[-1]["close"]) if prev2_bars else 0.0
        current_open = float(10.0 ** float(Xbase[n, 16]))
        new[n] = new_features(prev_bars, current_open, prev2_close)
        if (n + 1) % 2000 == 0:
            print(" ", n + 1, flush=True)
    # indices des nouvelles features dans la matrice concaténée
    base_n = Xbase.shape[1]
    # rangs sur ret1h, ret4h, vol1h, vol_accel1h, fee_accel1h, drawdown, range_pos
    local_idx = [0, 1, 12, 16, 18, 9, 11]
    new_idx = [base_n + j for j in local_idx]
    X = np.concatenate([Xbase.astype(np.float32), new], axis=1)
    med_idx = [base_n + 0, base_n + 12, base_n + 18]
    X = add_cs(X, rows, new_idx, med_idx)
    names = [f"base_{i}" for i in range(base_n)] + [
        "ret_1h", "ret_4h", "ret_12h", "ret_24h", "ret_48h",
        "ema_1h_dist", "ema_4h_dist", "ema_12h_dist", "rsi14",
        "drawdown_24h", "runup_24h", "range_pos",
        "vol_1h", "vol_4h", "vol_24h", "vol_ratio",
        "volume_accel_1h", "volume_accel_4h",
        "fee_accel_1h", "fee_accel_4h", "swaps_accel_1h",
        "pump", "crash", "above_ema",
    ] + [f"rank_{i}" for i in range(len(local_idx))] + ["day_med_ret1h", "day_med_vol1h", "day_med_fee1h", "day_pools"]
    return X, rows, names


def main():
    ds = RealBarsDataset(BARS, INDEX)
    by_pool = defaultdict(list)
    for i, ep in enumerate(ds.episodes):
        by_pool[str(ep["pool"])].append((int(ep["start"]), i))
    for p in by_pool:
        by_pool[p].sort()
    out = {}
    for split in ("train", "test"):
        Xbase = np.load(CACHE / f"X_{split}.npy")
        rows = json.load(open(CACHE / f"rows_{split}.json"))
        X, rows, names = build(split, Xbase, rows, ds, by_pool)
        np.save(CACHE / f"X_{split}_v2.npy", X)
        (CACHE / f"rows_{split}_v2.json").write_text(json.dumps(rows))
        out[split] = X.shape
        print(split, X.shape, flush=True)
    (CACHE / "feature_names_v2.json").write_text(json.dumps(names))
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
