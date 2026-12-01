#!/usr/bin/env python3
"""Construit 7 lots de test reels : 3 types + 4 mixtes, 70 pools uniques.

Chaque lot = 10 pools actifs, tokens differents.
Types :
- extreme : forte vol / range difficile / faible fee yield ;
- normal : vol et fee medianes ;
- stable : faible vol / faible fee yield mais actif (pas mort).

Les 4 lots mixtes melangent les 3 types avec des pools differents des lots types.
Les 70 pools sont reserves : l'entrainement doit les exclure.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
OUT = ROOT / "runs" / "test_sets"
MAX_EPISODES_PER_POOL = 4


def zscore(v):
    a = np.asarray(v, float)
    return (a - np.nanmean(a)) / (np.nanstd(a) + 1e-12)


def pool_stats(ds: RealBarsDataset, idxs: list[int]):
    vol, rng, out35, fee_rate, fee_tvl, dd, jump, logv = [], [], [], [], [], [], [], []
    for i in idxs:
        bars, meta = ds.read_episode(i)
        c = np.asarray([float(b["close"]) for b in bars])
        h = np.asarray([float(b["high"]) for b in bars])
        l = np.asarray([float(b["low"]) for b in bars])
        v = np.asarray([float(b["volume_sol"]) for b in bars])
        f = np.asarray([float(b["fees_sol"]) for b in bars])
        ret = np.diff(np.log(np.maximum(c, 1e-18)))
        sd = float(ret.std())
        vol.append(sd)
        jump.append(float((np.abs(ret) > 5 * sd).mean()) if sd > 0 else 0.0)
        rng.append(float((h.max() - l.min()) / max(c[0], 1e-18)))
        center = float(c[0])
        lower, upper = center * 0.825, center * 1.175
        out35.append(float(((c < lower) | (c > upper)).mean()))
        dd.append(float((np.maximum.accumulate(c) - c).max() / np.maximum.accumulate(c).max()))
        if v.sum() > 0:
            fee_rate.append(float(f.sum() / v.sum()))
        tvl = float(meta.get("tvl") or 0.0)
        if tvl > 0:
            fee_tvl.append(float(f.sum() / tvl))
        logv.append(math.log1p(float(v.mean())))
    return {
        "vol5_med": float(np.median(vol)),
        "vol5_p90": float(np.percentile(vol, 90)),
        "range24_med": float(np.median(rng)),
        "range24_p90": float(np.percentile(rng, 90)),
        "out35_med": float(np.median(out35)),
        "fee_rate_med": float(np.median(fee_rate)) if fee_rate else 0.0,
        "fee_tvl_med": float(np.median(fee_tvl)) if fee_tvl else 0.0,
        "dd_med": float(np.median(dd)),
        "jump_med": float(np.median(jump)),
        "logvol_med": float(np.median(logv)),
        "episodes": len(idxs),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--cache", type=pathlib.Path, default=OUT / "pool_stats_all.json")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.cache.exists():
        stats = json.loads(args.cache.read_text())["pools"]
    else:
        ds = RealBarsDataset(BARS, INDEX)
        by_pool = defaultdict(list)
        for i, ep in enumerate(ds.episodes):
            by_pool[str(ep["pool"])].append(i)
        stats = {}
        pools = sorted(by_pool)
        for n, pool in enumerate(pools):
            stats[pool] = pool_stats(ds, by_pool[pool][:MAX_EPISODES_PER_POOL])
            if (n + 1) % 200 == 0:
                print("stats", n + 1, "/", len(pools), flush=True)
        args.cache.write_text(json.dumps({"pools": stats}, indent=1))
    # pools actifs : volume, fees, vol et range non nuls
    active = [p for p, s in stats.items()
              if s["vol5_med"] > 0.001 and s["fee_rate_med"] > 0.0
              and s["out35_med"] > 0.01 and s["logvol_med"] > -3.0]
    print("active pools", len(active), "total", len(stats), flush=True)
    if len(active) < 70:
        raise SystemExit(f"pas assez de pools actifs: {len(active)}")
    vol = np.asarray([stats[p]["vol5_med"] for p in active])
    rng = np.asarray([stats[p]["range24_med"] for p in active])
    out = np.asarray([stats[p]["out35_med"] for p in active])
    jump = np.asarray([stats[p]["jump_med"] for p in active])
    fee = np.asarray([stats[p]["fee_rate_med"] for p in active])
    stress = (0.40 * zscore(vol) + 0.25 * zscore(rng) + 0.25 * zscore(out)
              + 0.10 * zscore(jump) - 0.30 * zscore(fee))
    stable_score = -0.50 * zscore(vol) - 0.30 * zscore(rng) - 0.20 * zscore(fee) - 0.10 * zscore(out)
    used = set()

    def take(order, n):
        out_list = []
        for i in order:
            p = active[i]
            if p not in used:
                out_list.append(p)
                used.add(p)
            if len(out_list) >= n:
                break
        return out_list

    extreme = take(np.argsort(stress)[::-1], 10)
    stable = take(np.argsort(stable_score)[::-1], 10)
    med_vol = float(np.median(vol))
    med_fee = float(np.median(fee))
    normal_score = -np.abs(zscore(vol)) - 0.5 * np.abs(zscore(fee - med_fee))
    normal = take(np.argsort(normal_score)[::-1], 10)
    # classement des pools restants pour les mixtes
    rem = [p for p in active if p not in used]
    rem_idx = [active.index(p) for p in rem]
    rs, rv, rf = stress[rem_idx], vol[rem_idx], fee[rem_idx]
    e_cut = float(np.percentile(rs, 65))
    s_cut = float(np.percentile(rv, 35))
    classes = {}
    for p, si, vi, fi in zip(rem, rs, rv, rf):
        if si >= e_cut:
            classes[p] = "extreme"
        elif vi <= s_cut and fi <= float(np.median(rf)):
            classes[p] = "stable"
        else:
            classes[p] = "normal"
    by_class = defaultdict(list)
    for p, c in classes.items():
        by_class[c].append(p)
    mixes = [(4, 3, 3), (3, 4, 3), (3, 3, 4), (4, 4, 2)]
    mixed_sets = []
    cursor = {c: 0 for c in ("extreme", "normal", "stable")}
    for comp in mixes:
        chosen = []
        for c, cnt in zip(("extreme", "normal", "stable"), comp):
            avail = by_class[c]
            for p in avail[cursor[c]:cursor[c] + cnt]:
                if p not in used:
                    chosen.append(p)
                    used.add(p)
            cursor[c] += cnt
        if len(chosen) < 10:
            for p in rem:
                if len(chosen) >= 10:
                    break
                if p not in used:
                    chosen.append(p)
                    used.add(p)
        mixed_sets.append(chosen[:10])

    def pack(name, typ, plist):
        return {"name": name, "type": typ,
                "pools": [{"pool": p, **stats[p]} for p in plist]}

    sets = [
        pack("extreme", "extreme", extreme),
        pack("normal", "normal", normal),
        pack("stable", "stable", stable),
    ]
    for k, mix in enumerate(mixed_sets, 1):
        sets.append(pack(f"mixed_{k}", "mixed", mix))
    manifest = {
        "source": "real_bars_full",
        "method": "all active real pools, 4 episodes sampled per pool for classification",
        "n_sets": len(sets),
        "n_unique_pools": len(used),
        "reserved_pools": sorted(used),
        "sets": sets,
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    (args.out / "reserved_pools.txt").write_text("\n".join(sorted(used)) + "\n")
    lines = ["# Lots de test reels — 7 x 10 pools", "",
             "Pools actifs reels, 70 pools uniques reserves (exclus de l'entrainement).",
             "Chaque lot = 10 tokens differents.", "",
             "| Lot | Type | Vol5 med | Range med | Out35 | Fee rate | Fee/TVL |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for s in sets:
        ps = s["pools"]
        lines.append(
            f"| {s['name']} | {s['type']} | {np.median([p['vol5_med'] for p in ps]):.4f} | "
            f"{np.median([p['range24_med'] for p in ps]):.3f} | "
            f"{np.median([p['out35_med'] for p in ps]):.3f} | "
            f"{np.median([p['fee_rate_med'] for p in ps]):.4f} | "
            f"{np.median([p['fee_tvl_med'] for p in ps]):.2f} |"
        )
    lines += ["", "## Fichiers", "- `manifest.json` : pools + stats par lot.",
              "- `reserved_pools.txt` : liste a exclure de l'entrainement.",
              "- `pool_stats_all.json` : stats de tous les pools reels."]
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out / "manifest.json")
    print("sets", [(s["name"], len(s["pools"])) for s in sets], "unique", len(used))


if __name__ == "__main__":
    main()
