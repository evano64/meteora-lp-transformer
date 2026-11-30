"""Construit le dataset des tokens ou le transformer perd (benchmark top 10).

Chaque token est stocke avec sa fenetre 5 min post-ATH, ses bins on-chain et ses
parametres de frais. Le fine-tuning genere ensuite des variantes synthetiques de
ces trajectoires (voir meteora_lp/hard_env.py).

Usage :
    python scripts/build_hard_dataset.py \
        --benchmark runs/bench_top_tokens.json \
        --out runs/hard_tokens.json
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_top_tokens import fetch_bins, fetch_ohlcv, regularize_window  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402

LOSERS = {
    "TTWO-SOL",
    "SPCX-SOL",
    "DacityCoin-SOL",
    "cbBTC-SOL",
    "STONK-SOL",
    "HYPE-SOL",
    "MET-SOL",
    "ANTHROPIC-SOL",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=pathlib.Path, default=ROOT / "runs" / "bench_top_tokens.json")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "hard_tokens.json")
    parser.add_argument("--holdout", type=str, default="MET-SOL,HYPE-SOL", help="tokens gardes pour le test de generalisation")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    report = json.loads(args.benchmark.read_text())
    rows = {row["name"]: row for row in report["tokens"] if "transformer" in row}
    holdout = [name.strip() for name in args.holdout.split(",") if name.strip()]
    layout = IdlLayout(json.loads((ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json").read_text()))
    tokens = []
    for name in sorted(LOSERS):
        if name not in rows:
            print(f"absent du benchmark: {name}")
            continue
        row = rows[name]
        print(f"=== {name} ({row['pool']})", flush=True)
        raw = fetch_ohlcv(row["pool"], "5m", row["window_start"], row["window_end"], args.refresh)
        bars, fill = regularize_window(raw, row["ath_timestamp"], row["window_end"], row["ath_close"])
        raw_bins = fetch_bins(row["pool"], layout, args.refresh)
        if not bars or not raw_bins:
            print("  donnees manquantes, ignore")
            continue
        clean_bars = [
            {
                "open": float(bar["open"]),
                "high": float(bar["high"]),
                "low": float(bar["low"]),
                "close": float(bar["close"]),
                "volume": float(bar["volume"]),
            }
            for bar in bars
        ]
        tokens.append(
            {
                "name": name,
                "pool": row["pool"],
                "ath_close": float(row["ath_close"]),
                "ath_timestamp": int(row["ath_timestamp"]),
                "window_start": int(row["window_start"]),
                "window_end": int(row["window_end"]),
                "bin_step": int(row["bin_step"]),
                "decimals": int(row["token_decimals"]),
                "fee_rate": float(row["fee_rate"]),
                "lp_share": float(row["lp_share"]),
                "tvl_sol": float(row["tvl_sol"]),
                "floor_value": int(round(float(row["floor_value_sol"]) * 1_000_000_000)),
                "bins_nonzero": int(row["bins_nonzero"]),
                "bars": clean_bars,
                "raw_bins": raw_bins,
                "existing_arrays": sorted({int(key) // 70 for key in raw_bins}),
                "benchmark_transformer_final_usd": float(row["transformer"]["final_usd_median"]),
                "benchmark_best_final_usd": float(max(row[key]["final_usd_median"] for key in ("fixed_range_20pct", "periodic_1h", "out_of_range_rebalance", "random", "transformer"))),
            }
        )
        print(
            f"  {len(clean_bars)} bougies | {len(raw_bins)} bins | remplissage {fill:.1f}% | "
            f"baisse {100*(clean_bars[-1]['close']/float(row['ath_close'])-1):.1f}%",
            flush=True,
        )
    payload = {
        "meta": {
            "source": str(args.benchmark),
            "created_at": time.time(),
            "holdout": holdout,
            "train_tokens": [token["name"] for token in tokens if token["name"] not in holdout],
            "holdout_tokens": [token["name"] for token in tokens if token["name"] in holdout],
            "note": "fenetres 5 min post-ATH; variantes synthetiques generees a l'entrainement",
        },
        "holdout": holdout,
        "tokens": tokens,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload))
    print(f"ecrit {args.out} ({args.out.stat().st_size/1e6:.2f} Mo) | {len(tokens)} tokens")
    print("train:", payload["meta"]["train_tokens"])
    print("holdout:", payload["meta"]["holdout_tokens"])


if __name__ == "__main__":
    main()
