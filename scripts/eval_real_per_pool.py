#!/usr/bin/env python3
"""Vrai test reel per-pool, sans TP/SL.

Les 7 lots de test sont des ensembles de pools, pas des panels synchronises.
Le seul test valide est donc pool par pool : chaque pool est evalue sur tous
ses episodes reels, puis on agrege par pool (mediane) et par episode.

Inclut aussi un echantillon large du dataset naturel 4 Go, hors 70 pools
reserves. Aucun entrainement sur le reel.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.portfolio_env import BARS, WARMUP, PortfolioEnv  # noqa: E402
from meteora_lp.portfolio_model import PortfolioPolicy  # noqa: E402
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

BARS_FILE = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX_FILE = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
TESTSETS = ROOT / "runs" / "test_sets" / "manifest.json"
CKPT = ROOT / "runs" / "portfolio_ppo_clean_1_5m" / "best.pt"
OUT = ROOT / "runs" / "portfolio_eval_real_per_pool"


def load_model(path: pathlib.Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = PortfolioPolicy(d=ck.get("config", {}).get("d", 548))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def make_panel(ds: RealBarsDataset, ep_idx: int, fee_cap: float | None = None):
    bars, meta = ds.read_episode(int(ep_idx))
    keys = (("open", "open"), ("high", "high"), ("low", "low"),
            ("close", "close"), ("volume", "volume_sol"), ("fees", "fees_sol"))
    panel = {}
    for key, bkey in keys:
        arr = np.asarray([[float(b[bkey]) for b in bars]], np.float32)
        if key == "fees" and fee_cap is not None:
            arr = np.minimum(arr, np.float32(fee_cap))
        panel[key] = arr
    panel["meta"] = [meta]
    panel["start_ts"] = None
    panel["fee_scale"] = 1.0
    return panel


@torch.no_grad()
def run_episode(panel, model, device):
    env = PortfolioEnv(panel)
    cand, glob = env.reset()
    info = env.info()
    for _ in range(BARS - WARMUP):
        ct = torch.from_numpy(cand[None]).to(device)
        gt = torch.from_numpy(glob[None]).to(device)
        (a_type, a_cand, a_w, a_s), _, _, _ = model.act(ct, gt, deterministic=True)
        (cand, glob), _, done, info = env.step(int(a_type.item()), int(a_cand.item()),
                                               int(a_w.item()), int(a_s.item()))
        if done:
            break
    return {"equity": float(info["equity"]), "ret_pct": 100.0 * (float(info["equity"]) - 1.0),
            "max_dd": float(info["max_dd"]), "reps": int(info["reps"]),
            "switches": int(info["switches"]), "out_steps": int(info["out_steps"]),
            "fees": float(info["fees"])}


def summarize(rows, pool_ret_medians=None):
    rets = np.asarray([r["ret_pct"] for r in rows], float)
    dds = np.asarray([r["max_dd"] for r in rows], float)
    lo, hi = np.percentile(rets, [5, 95]) if len(rets) >= 4 else (rets.min(), rets.max())
    trimmed = rets[(rets >= lo) & (rets <= hi)]
    out = {
        "n_episodes": len(rows),
        "mean_ret_pct": float(rets.mean()),
        "median_ret_pct": float(np.median(rets)),
        "p25_ret_pct": float(np.percentile(rets, 25)),
        "p75_ret_pct": float(np.percentile(rets, 75)),
        "worst5_ret_pct": float(np.percentile(rets, 5)),
        "net_t5_pct": float(trimmed.mean()) if trimmed.size else float(rets.mean()),
        "positive_pct": float((rets > 0).mean() * 100.0),
        "mean_dd_pct": float(dds.mean() * 100.0),
        "mean_reps": float(np.mean([r["reps"] for r in rows])),
        "mean_switches": float(np.mean([r["switches"] for r in rows])),
        "mean_out": float(np.mean([r["out_steps"] for r in rows])),
        "mean_fees": float(np.mean([r["fees"] for r in rows])),
    }
    if pool_ret_medians:
        out["pool_median_ret_pct"] = float(np.median(pool_ret_medians))
        out["pool_mean_ret_pct"] = float(np.mean(pool_ret_medians))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, default=CKPT)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--broad-pools", type=int, default=500)
    ap.add_argument("--fee-cap", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(args.checkpoint, device)
    print("checkpoint", args.checkpoint, "iteration", ck.get("iteration"), "device", device, flush=True)
    ds = RealBarsDataset(BARS_FILE, INDEX_FILE)
    by_pool = defaultdict(list)
    for i, ep in enumerate(ds.episodes):
        by_pool[str(ep["pool"])].append(i)
    manifest = json.loads(TESTSETS.read_text())
    reserved = set(pathlib.Path(ROOT / "runs" / "test_sets" / "reserved_pools.txt").read_text().split())
    results = {}

    for s in manifest["sets"]:
        rows = []
        pool_medians = []
        for p in s["pools"]:
            pool = str(p["pool"])
            idxs = by_pool.get(pool, [])
            if not idxs:
                continue
            pool_rows = []
            for ep_idx in idxs:
                r = run_episode(make_panel(ds, ep_idx, args.fee_cap), model, device)
                r["pool"] = pool
                r["episode"] = int(ep_idx)
                pool_rows.append(r)
                rows.append(r)
            pool_medians.append(float(np.median([r["ret_pct"] for r in pool_rows])))
        results[s["name"]] = {"type": s["type"], "n_pools": len(pool_medians),
                              "summary": summarize(rows, pool_medians), "rows": rows}
        print(s["name"], "pools", len(pool_medians), results[s["name"]]["summary"], flush=True)

    # Dataset naturel 4 Go : un episode par pool, hors pools reserves.
    all_pools = [p for p in sorted(by_pool) if p not in reserved]
    rng = np.random.default_rng(args.seed)
    chosen = list(rng.choice(all_pools, size=min(args.broad_pools, len(all_pools)), replace=False))
    rows = []
    pool_medians = []
    for n, pool in enumerate(chosen):
        idxs = by_pool[pool]
        ep_idx = int(rng.choice(idxs))
        r = run_episode(make_panel(ds, ep_idx, args.fee_cap), model, device)
        r["pool"] = pool
        r["episode"] = ep_idx
        rows.append(r)
        pool_medians.append(r["ret_pct"])
        if (n + 1) % 100 == 0:
            print("broad", n + 1, "/", len(chosen), flush=True)
    results["real_4gb"] = {"type": "real_broad", "n_pools": len(chosen),
                           "summary": summarize(rows, pool_medians), "rows": rows}
    print("real_4gb", results["real_4gb"]["summary"], flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["# Test reel per-pool — brut, sans TP/SL", "",
             f"Checkpoint : `{args.checkpoint}` (iteration {ck.get('iteration')})", "",
             "Chaque pool est evalue sur tous ses episodes reels (K=1), puis agrege.",
             "Aucun TP/SL. Aucun entrainement sur le reel.", "",
             "| Lot | Type | Pools | Episodes | Mean % | Median % | NET_t5 % | Pool median % | P25 | P75 | Worst5 | Positifs | DD | Repos | Switches | Fees |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        s = r["summary"]
        lines.append(
            f"| {name} | {r['type']} | {r['n_pools']} | {s['n_episodes']} | "
            f"{s['mean_ret_pct']:+.2f} | {s['median_ret_pct']:+.2f} | {s['net_t5_pct']:+.2f} | "
            f"{s.get('pool_median_ret_pct', float('nan')):+.2f} | "
            f"{s['p25_ret_pct']:+.2f} | {s['p75_ret_pct']:+.2f} | {s['worst5_ret_pct']:+.2f} | "
            f"{s['positive_pct']:.1f}% | {s['mean_dd_pct']:.1f}% | {s['mean_reps']:.1f} | "
            f"{s['mean_switches']:.1f} | {s['mean_fees']:.4f} |")
    lines += ["", "Les 7 lots sont des ensembles de pools, pas des panels synchronises :",
              "le resultat portfolio 10 pools n'est pas valide. Le per-pool l'est.", ""]
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
