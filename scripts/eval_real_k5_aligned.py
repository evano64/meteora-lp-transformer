#!/usr/bin/env python3
"""Test reel K=5 timestamp-aligned, dans le format d'entrainement.

Contrairement au test per-pool (K=1), chaque panel contient 5 pools dont les
barres 5 min ont exactement les memes timestamps. Les pools sont pris dans les
lots reserves ; aucun pool de test n'a servi a l'entrainement.

Deux variantes :
- `reserved_random` : panels de 5 pools reserves, groupes par (epoch, half) ;
- `reserved_top5`  : top 5 pools reserves par volume moyen sur l'episode ;
- `eval300_random` : meme chose sur les 300 pools de validation reserves.

Le modele est evalue panel par panel, puis on agrege le `NET_t5` (moyenne
trimmee 5-95 %) comme dans le test per-pool.

`fee_lag=0` par defaut : les fees encaissees sont celles de la barre suivante.
`--fee-lag 1` reproduit l'ancien lookahead d'une barre.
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
RESERVED = ROOT / "runs" / "test_sets" / "reserved_pools.txt"
EVAL300 = ROOT / "runs" / "test_sets" / "real_eval_pools.txt"
CKPT = ROOT / "runs" / "portfolio_800k_5m_500gb_epoch" / "best.pt"
OUT = ROOT / "runs" / "portfolio_eval_real_k5_aligned_best2800"


def load_model(path: pathlib.Path, device):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = PortfolioPolicy(d=ck.get("config", {}).get("d", 400))
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck


def read_bars(ds: RealBarsDataset, ep_idx: int):
    bars, meta = ds.read_episode(int(ep_idx))
    return bars, dict(meta)


def make_panel(ds: RealBarsDataset, ep_idxs: list[int], fee_cap: float | None = None):
    bars_list, metas = [], []
    for ep_idx in ep_idxs:
        bars, meta = read_bars(ds, ep_idx)
        bars_list.append(bars)
        metas.append(meta)
    ts = [int(b[0]["timestamp"]) for b in bars_list]
    if len(set(ts)) != 1:
        raise ValueError(f"timestamps non alignes: {ts}")
    for bars in bars_list:
        stamps = [int(b["timestamp"]) for b in bars]
        if stamps != [ts[0] + 300 * i for i in range(BARS)]:
            raise ValueError("barres non contigues ou pas a 5 min")
    keys = (("open", "open"), ("high", "high"), ("low", "low"),
            ("close", "close"), ("volume", "volume_sol"), ("fees", "fees_sol"))
    panel = {}
    for key, bkey in keys:
        arr = np.asarray([[float(b[bkey]) for b in bars] for bars in bars_list], np.float32)
        if key == "fees" and fee_cap is not None:
            arr = np.minimum(arr, np.float32(fee_cap))
        panel[key] = arr
    panel["meta"] = metas
    panel["start_ts"] = ts[0]
    panel["fee_scale"] = 1.0
    return panel


@torch.no_grad()
def run_panel(panel, model, device, fee_lag: int = 0):
    env = PortfolioEnv(panel, fee_lag=fee_lag)
    cand, glob = env.reset()
    info = env.info()
    chosen = []
    for _ in range(BARS - WARMUP):
        ct = torch.from_numpy(cand[None]).to(device)
        gt = torch.from_numpy(glob[None]).to(device)
        (a_type, a_cand, a_w, a_s), _, _, _ = model.act(ct, gt, deterministic=True)
        a_type_i = int(a_type.item())
        a_cand_i = int(a_cand.item())
        if a_type_i in (1, 2):
            chosen.append(a_cand_i)
        (cand, glob), _, done, info = env.step(
            a_type_i, a_cand_i, int(a_w.item()), int(a_s.item())
        )
        if done:
            break
    return {
        "equity": float(info["equity"]),
        "ret_pct": 100.0 * (float(info["equity"]) - 1.0),
        "max_dd": float(info["max_dd"]),
        "reps": int(info["reps"]),
        "switches": int(info["switches"]),
        "out_steps": int(info["out_steps"]),
        "fees": float(info["fees"]),
        "chosen_pools": chosen,
    }


def run_baseline(panel, policy: str, fee_lag: int = 0):
    env = PortfolioEnv(panel, fee_lag=fee_lag)
    env.reset()
    t = env.t
    if policy == "first":
        pool = 0
    elif policy == "volume":
        pool = int(np.argmax(panel["volume"][:, t]))
    elif policy == "fee":
        pool = int(np.argmax(panel["fees"][:, t] / np.maximum(panel["volume"][:, t], 1e-9)))
    elif policy == "fee_tvl":
        tvl = np.asarray([max(float(m.get("tvl", 0)) / 70.0, 50.0) for m in panel["meta"]])
        pool = int(np.argmax(panel["fees"][:, t] / tvl))
    else:
        raise ValueError(policy)
    env.step(1, pool, 2, 2)
    info = env.info()
    while env.t < BARS:
        _, _, done, info = env.step(0, pool, 2, 2)
        if done:
            break
    return {
        "equity": float(info["equity"]),
        "ret_pct": 100.0 * (float(info["equity"]) - 1.0),
        "max_dd": float(info["max_dd"]),
        "reps": int(info["reps"]),
        "switches": int(info["switches"]),
        "out_steps": int(info["out_steps"]),
        "fees": float(info["fees"]),
    }


def evaluate_baselines(panels, fee_lag: int = 0):
    out = {}
    for policy in ("first", "volume", "fee", "fee_tvl"):
        out[policy] = summarize([
            run_baseline(item["panel"], policy, fee_lag=fee_lag) for item in panels
        ])
    return out


def single_pool_panel(panel, i: int):
    one = {}
    for key in ("open", "high", "low", "close", "volume", "fees"):
        one[key] = panel[key][i:i + 1]
    one["meta"] = [panel["meta"][i]]
    one["start_ts"] = panel["start_ts"]
    one["fee_scale"] = panel["fee_scale"]
    return one


def evaluate_k1_same(panels, model, device, fee_lag: int = 0):
    rows = []
    for item in panels:
        panel = item["panel"]
        for i in range(panel["close"].shape[0]):
            rows.append(run_panel(single_pool_panel(panel, i), model, device, fee_lag=fee_lag))
    return summarize(rows)


def summarize(rows):
    if not rows:
        return {
            "n_panels": 0, "mean_ret_pct": 0.0, "median_ret_pct": 0.0,
            "p25_ret_pct": 0.0, "p75_ret_pct": 0.0, "worst5_ret_pct": 0.0,
            "net_t5_pct": 0.0, "positive_pct": 0.0, "mean_dd_pct": 0.0,
            "mean_reps": 0.0, "mean_switches": 0.0, "mean_out": 0.0,
            "mean_fees": 0.0,
        }
    rets = np.asarray([r["ret_pct"] for r in rows], float)
    dds = np.asarray([r["max_dd"] for r in rows], float)
    lo, hi = np.percentile(rets, [5, 95]) if len(rets) >= 4 else (rets.min(), rets.max())
    trimmed = rets[(rets >= lo) & (rets <= hi)]
    return {
        "n_panels": len(rows),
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


def group_by_start(ds: RealBarsDataset):
    """Groupe les episodes par timestamp exact de leur premiere barre.

    L'epoch seul ne suffit pas : dans un meme epoch, les pools peuvent
    commencer a des heures differentes. Pour un panel K=5 aligne, il faut
    le meme timestamp de depart, pas seulement le meme epoch.
    """
    by_group = defaultdict(dict)
    with ds.bars_file.open("rb") as handle:
        for i, ep in enumerate(ds.episodes):
            handle.seek(int(ep["start"]))
            first = json.loads(handle.readline())
            by_group[int(first["timestamp"])][str(ep["pool"])] = int(i)
    return by_group


def build_random_panels(ds, by_group, pools: set[str], k: int, seed: int):
    """Chunk les pools disponibles par groupe en panels K=5 sans recouvrement."""
    rng = np.random.default_rng(seed)
    panels = []
    skipped = 0
    for start_ts, pool_to_ep in sorted(by_group.items()):
        avail = sorted(pools & set(pool_to_ep))
        if len(avail) < k:
            skipped += 1
            continue
        rng.shuffle(avail)
        for start in range(0, len(avail) - k + 1, k):
            chunk = avail[start:start + k]
            try:
                panel = make_panel(ds, [pool_to_ep[p] for p in chunk])
            except ValueError:
                continue
            ep0 = ds.episodes[pool_to_ep[chunk[0]]]
            panels.append({
                "panel": panel, "start_ts": start_ts,
                "epoch": int(ep0["epoch"]), "half": int(ep0["half"]),
                "pools": chunk, "kind": "random",
            })
    return panels, skipped


def build_top_panels(ds, by_group, pools: set[str], k: int):
    panels = []
    skipped = 0
    for start_ts, pool_to_ep in sorted(by_group.items()):
        avail = sorted(pools & set(pool_to_ep))
        if len(avail) < k:
            skipped += 1
            continue
        ranked = []
        for pool in avail:
            bars, _ = read_bars(ds, pool_to_ep[pool])
            vols = [float(b["volume_sol"]) for b in bars]
            ranked.append((float(np.mean(vols)), pool))
        ranked.sort(reverse=True)
        chunk = [p for _, p in ranked[:k]]
        try:
            panel = make_panel(ds, [pool_to_ep[p] for p in chunk])
        except ValueError:
            continue
        ep0 = ds.episodes[pool_to_ep[chunk[0]]]
        panels.append({
            "panel": panel, "start_ts": start_ts,
            "epoch": int(ep0["epoch"]), "half": int(ep0["half"]),
            "pools": chunk, "kind": "top5",
        })
    return panels, skipped


def evaluate(name, panels, model, device, out_rows=True, fee_lag: int = 0):
    rows = []
    for n, item in enumerate(panels):
        r = run_panel(item["panel"], model, device, fee_lag=fee_lag)
        r.update({"start_ts": item["start_ts"], "epoch": item["epoch"],
                  "half": item["half"], "pools": item["pools"],
                  "kind": item["kind"]})
        rows.append(r)
        if (n + 1) % 50 == 0:
            print(name, n + 1, "/", len(panels), flush=True)
    summary = summarize(rows)
    summary["n_windows"] = len(set(r["start_ts"] for r in rows))
    return {"summary": summary, "rows": rows if out_rows else []}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=pathlib.Path, default=CKPT)
    ap.add_argument("--out", type=pathlib.Path, default=OUT)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fee-cap", type=float, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-groups", type=int, default=0)
    ap.add_argument("--no-eval300", action="store_true")
    ap.add_argument("--all-real", action="store_true",
                    help="ajoute une source large avec tous les pools reels")
    ap.add_argument("--max-panels", type=int, default=0,
                    help="limite le nombre de panels random par source (0 = tout)")
    ap.add_argument("--fee-lag", type=int, default=0,
                    help="0 = fees de la barre suivante (correct), 1 = ancien lookahead")
    ap.add_argument("--no-top5", action="store_true")
    ap.add_argument("--no-rows", action="store_true")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--compare-k1", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_model(args.checkpoint, device)
    print("checkpoint", args.checkpoint, "iteration", ck.get("iteration"), "device", device, flush=True)
    ds = RealBarsDataset(BARS_FILE, INDEX_FILE)
    by_group = group_by_start(ds)
    reserved = set(RESERVED.read_text().split())
    eval300 = set(EVAL300.read_text().split())
    rng = np.random.default_rng(args.seed)

    sources = {"reserved70": reserved}
    if not args.no_eval300:
        sources["eval300"] = eval300
    if args.all_real:
        sources["all_real"] = set(str(e["pool"]) for e in ds.episodes)

    results = {
        "checkpoint": str(args.checkpoint),
        "iteration": ck.get("iteration"),
        "config": ck.get("config"),
        "protocol": {
            "k": args.k,
            "bars": BARS,
            "warmup": WARMUP,
            "decision_steps": BARS - WARMUP,
            "alignment": "same exact first-bar timestamp",
            "fee_scale": 1.0,
            "fee_cap": args.fee_cap,
            "sources": list(sources),
        },
        "sources": {},
    }

    for source_name, pool_set in sources.items():
        subset_groups = {}
        for key, pool_to_ep in by_group.items():
            if pool_set & set(pool_to_ep):
                subset_groups[key] = pool_to_ep
        if args.max_groups:
            keys = sorted(subset_groups)[:args.max_groups]
            subset_groups = {k: subset_groups[k] for k in keys}
        print(source_name, "groups", len(subset_groups), "pools", len(pool_set), flush=True)
        panels, skipped = build_random_panels(ds, subset_groups, pool_set, args.k, args.seed)
        if args.max_panels and len(panels) > args.max_panels:
            rng_panels = np.random.default_rng(args.seed + 104729)
            keep = rng_panels.choice(len(panels), size=args.max_panels, replace=False)
            panels = [panels[int(i)] for i in sorted(keep)]
        print(source_name, "random panels", len(panels), "skipped", skipped, flush=True)
        res = evaluate(f"{source_name}_random", panels, model, device,
                       out_rows=not args.no_rows, fee_lag=args.fee_lag)
        res["skipped_groups"] = skipped
        if not args.no_baselines:
            res["baselines"] = evaluate_baselines(panels, fee_lag=args.fee_lag)
        if args.compare_k1:
            print(source_name, "K=1 same windows", flush=True)
            res["k1_same"] = evaluate_k1_same(panels, model, device, fee_lag=args.fee_lag)
        results["sources"][f"{source_name}_random"] = res

        if not args.no_top5:
            panels_top, skipped_top = build_top_panels(ds, subset_groups, pool_set, args.k)
            print(source_name, "top5 panels", len(panels_top), "skipped", skipped_top, flush=True)
            res_top = evaluate(f"{source_name}_top5", panels_top, model, device,
                               out_rows=not args.no_rows, fee_lag=args.fee_lag)
            res_top["skipped_groups"] = skipped_top
            results["sources"][f"{source_name}_top5"] = res_top

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "results.json").write_text(json.dumps(results, indent=1))

    lines = [
        "# Test reel K=5 aligne",
        "",
        f"Checkpoint : `{args.checkpoint}` (iteration {ck.get('iteration')})",
        "",
        f"K={args.k}, {BARS} barres de 5 min, warmup {WARMUP}, "
        f"{BARS - WARMUP} decisions. Les 5 pools de chaque panel partagent "
        "exactement le meme timestamp de depart et la meme grille 5 min.",
        "Aucun TP/SL. Aucun entrainement sur le reel.",
        "",
        "| Source | Type | Panels | Windows | Mean % | Median % | NET_t5 % | Worst5 % | Positifs | DD | Switches |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, r in results["sources"].items():
        s = r["summary"]
        lines.append(
            f"| {name} | {name.split('_')[-1]} | {s['n_panels']} | {s['n_windows']} | "
            f"{s['mean_ret_pct']:+.2f} | {s['median_ret_pct']:+.2f} | "
            f"{s['net_t5_pct']:+.2f} | {s['worst5_ret_pct']:+.2f} | "
            f"{s['positive_pct']:.1f}% | {s['mean_dd_pct']:.1f}% | "
            f"{s['mean_switches']:.1f} |"
        )
    if args.compare_k1:
        lines += [
            "",
            "## Effet du format : K=1 sur les memes fenetres",
            "",
            "| Source | K | Mean % | Median % | NET_t5 % | Positifs | DD |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, r in results["sources"].items():
            if "k1_same" not in r:
                continue
            s = r["k1_same"]
            lines.append(
                f"| {name} | 1 | {s['mean_ret_pct']:+.2f} | "
                f"{s['median_ret_pct']:+.2f} | {s['net_t5_pct']:+.2f} | "
                f"{s['positive_pct']:.1f}% | {s['mean_dd_pct']:.1f}% |"
            )
    if not args.no_baselines:
        lines += [
            "",
            "## Baselines sur les panels random",
            "",
            "| Source | Policy | Mean % | Median % | NET_t5 % | Positifs | DD |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for name, r in results["sources"].items():
            for policy, s in r.get("baselines", {}).items():
                lines.append(
                    f"| {name} | {policy} | {s['mean_ret_pct']:+.2f} | "
                    f"{s['median_ret_pct']:+.2f} | {s['net_t5_pct']:+.2f} | "
                    f"{s['positive_pct']:.1f}% | {s['mean_dd_pct']:.1f}% |"
                )
    lines += [
        "",
        "`reserved70` = 70 pools du manifeste de test (7 lots). "
        "`eval300` = 300 pools de validation reserves, hors test strict.",
        "",
    ]
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
