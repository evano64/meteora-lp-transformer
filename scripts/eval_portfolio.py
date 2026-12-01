#!/usr/bin/env python3
"""Evaluation raw (sans TP/SL) du policy multi-pool.

Phase 1 : 7 lots reels + panels aleatoires du dataset naturel 4 Go.
Aucun SL/TP. Le SL sera teste plus tard, separement.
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
from meteora_lp.portfolio_env import PortfolioEnv  # noqa: E402
from meteora_lp.portfolio_model import PortfolioPolicy  # noqa: E402
from meteora_lp.real_bars import RealBarsDataset  # noqa: E402

BARS = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl")
INDEX = pathlib.Path("/home/legrandmonarqque/meteora-data/real_bars_full/index.pkl")
TESTSETS = ROOT / "runs" / "test_sets" / "manifest.json"
CKPT = ROOT / "runs" / "portfolio_ppo_1_5m" / "model.pt"
OUT = ROOT / "runs" / "portfolio_eval_raw"


def load_model(path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    m = PortfolioPolicy()
    m.load_state_dict(ck["state_dict"])
    m.to(device).eval()
    return m, ck


def episode_arrays(ds, idx):
    bars, meta = ds.read_episode(idx)
    return {
        "open": np.asarray([[float(b["open"]) for b in bars]], np.float32),
        "high": np.asarray([[float(b["high"]) for b in bars]], np.float32),
        "low": np.asarray([[float(b["low"]) for b in bars]], np.float32),
        "close": np.asarray([[float(b["close"]) for b in bars]], np.float32),
        "volume": np.asarray([[float(b["volume_sol"]) for b in bars]], np.float32),
        "fees": np.asarray([[float(b["fees_sol"]) for b in bars]], np.float32),
        "meta": [meta],
    }


def panel_from_pools(ds, by_pool, pools):
    arrays = [episode_arrays(ds, by_pool[p][0]) for p in pools if p in by_pool and by_pool[p]]
    if not arrays:
        return None
    keys = ("open", "high", "low", "close", "volume", "fees")
    panel = {k: np.concatenate([a[k] for a in arrays], axis=0) for k in keys}
    panel["meta"] = [m for a in arrays for m in a["meta"]]
    panel["start_ts"] = None
    return panel


def run_panel(panel, model, device):
    env = PortfolioEnv(panel)
    cand, glob = env.reset()
    for t in range(288):
        ct = torch.from_numpy(cand[None]).to(device)
        gt = torch.from_numpy(glob[None]).to(device)
        (a_type, a_cand, a_w, a_s), _, _, _ = model.act(ct, gt, deterministic=True)
        # convention d'ouverture : comme en training, on force l'open a t=0
        if t == 0:
            a_type = torch.ones_like(a_type)
        (cand, glob), _, done, info = env.step(int(a_type.item()), int(a_cand.item()), int(a_w.item()), int(a_s.item()))
        if done:
            break
    return {"equity": float(info["equity"]), "ret_pct": 100.0 * (float(info["equity"]) - 1.0),
            "max_dd": float(info["max_dd"]), "reps": int(info["reps"]), "switches": int(info["switches"]),
            "out_steps": int(info["out_steps"]), "fees": float(info["fees"])}


def summarize(rows):
    rets = np.asarray([r["ret_pct"] for r in rows], float)
    dds = np.asarray([r["max_dd"] for r in rows], float)
    return {"n": len(rows), "mean_ret_pct": float(rets.mean()), "median_ret_pct": float(np.median(rets)),
            "pct_positive": float((rets > 0).mean() * 100), "mean_dd": float(dds.mean()),
            "mean_reps": float(np.mean([r["reps"] for r in rows])),
            "mean_switches": float(np.mean([r["switches"] for r in rows])),
            "mean_out": float(np.mean([r["out_steps"] for r in rows])),
            "mean_fees": float(np.mean([r["fees"] for r in rows]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, default=CKPT)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--real-panels", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(args.checkpoint, device)
    ds = RealBarsDataset(BARS, INDEX)
    by_pool = defaultdict(list)
    for i, ep in enumerate(ds.episodes):
        by_pool[str(ep["pool"])].append(i)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(TESTSETS.read_text())
    results = {}
    for s in manifest["sets"]:
        pools = [p["pool"] for p in s["pools"]]
        panel = panel_from_pools(ds, by_pool, pools)
        if panel is None:
            continue
        port_rows = [run_panel(panel, model, device)]
        per_rows = []
        for p in pools:
            pp = panel_from_pools(ds, by_pool, [p])
            if pp is not None:
                per_rows.append(run_panel(pp, model, device))
        results[s["name"]] = {"type": s["type"], "pools": len(panel["meta"]),
                              "portfolio": summarize(port_rows), "per_pool": summarize(per_rows),
                              "rows": port_rows, "per_pool_rows": per_rows}
        print(s["name"], "portfolio", results[s["name"]]["portfolio"], "per_pool", results[s["name"]]["per_pool"], flush=True)
    # panels aleatoires du dataset naturel held-out
    # le 4 Go reel est eval-only : tous les pools reels sauf les 70 pools des 7 lots
    reserved_file = ROOT / "runs" / "test_sets" / "reserved_pools.txt"
    reserved = set(reserved_file.read_text().split()) if reserved_file.exists() else set()
    all_pools = [p for p in sorted(by_pool) if p not in reserved]
    rng = np.random.default_rng(args.seed)
    broad = []
    for n in range(args.real_panels):
        pools = list(rng.choice(all_pools, size=min(10, len(all_pools)), replace=False))
        panel = panel_from_pools(ds, by_pool, pools)
        if panel is None:
            continue
        broad.append(run_panel(panel, model, device))
        if (n + 1) % 50 == 0:
            print("real panels", n + 1, flush=True)
    results["real_4gb"] = {"type": "real_broad", "pools": len(broad) * 10,
                           "portfolio": summarize(broad), "per_pool": summarize(broad), "rows": broad}
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["# Evaluation raw — sans TP/SL", "",
             f"Checkpoint : `{args.checkpoint}`", "",
             "| Lot | Type | Port mean | Port med | Port pos | Per-pool mean | Per-pool med | Per-pool pos | Repos | Switches | Out |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        p = r.get("portfolio", r.get("summary", {}))
        q = r.get("per_pool", p)
        lines.append(f"| {name} | {r['type']} | {p['mean_ret_pct']:+.2f}% | {p['median_ret_pct']:+.2f}% | "
                     f"{p['pct_positive']:.1f}% | {q['mean_ret_pct']:+.2f}% | {q['median_ret_pct']:+.2f}% | "
                     f"{q['pct_positive']:.1f}% | {q['mean_reps']:.1f} | {q['mean_switches']:.1f} | {q['mean_out']:.1f} |")
    lines += ["", "Aucun TP/SL. Le SL sera teste dans une phase separee.", ""]
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
