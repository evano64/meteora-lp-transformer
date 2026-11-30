#!/usr/bin/env python3
"""Construit des bars OHLCV 5 min reelles depuis les events globaux Meteora.

Le scanner global a deja decode les swaps. On filtre les pools SOL les plus
actifs, on reconstruit le prix depuis ``active_bin_after`` + ``bin_step`` et on
agrege volume/frais en SOL par bucket de 5 minutes.

Sortie :
    <out>/bars.jsonl   : une ligne par (pool, epoch, bucket)
    <out>/meta.json    : pools, decimals, epochs, totaux

Le fichier est volontairement simple : le pipeline d'entrainement peut lire les
bars, construire des episodes de 288 barres (24 h) et rejouer le moteur DLMM.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import gzip
import json
import math
import pathlib
import sys
import time
import urllib.request
from collections import defaultdict
from typing import Any, Iterable

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.dlmm.qmath import SCALE_OFFSET, price_from_id  # noqa: E402
from scripts.helius_keys import load_keys  # noqa: E402

EVENTS_ROOT = pathlib.Path("/data/meteora/final/global_events")
MANIFEST = ROOT / "runs" / "data_2025" / "pool_manifest_4000.json"
DEFAULT_OUT = pathlib.Path("/data/meteora/final/real_bars_v2")
RPC = "https://mainnet.helius-rpc.com/?api-key={key}"
BUCKET_SECONDS = 300
BARS_PER_EPOCH = 576  # 2 jours de 288 bars
Q64 = float(1 << SCALE_OFFSET)

# Fallback si le RPC Helius est rate-limite. Les pools pilotes sont SOL-quotes.
SYMBOL_DECIMALS = {
    "WBTC": 8,
    "JITOSOL": 9,
    "JUP": 6,
    "USDT": 6,
    "INF": 9,
    "GRASS": 9,
    "DEGEN": 9,
    "ORE": 9,
    "GEOD": 9,
    "KMNO": 6,
    "ZBTC": 8,
    "WEN": 6,
    "EURC": 6,
    "MELANIA": 6,
    "PENGU": 6,
    "BONK": 5,
    "RENDER": 8,
    "RAY": 6,
}


def _rpc(url: str, method: str, params: list[Any], timeout: float = 20.0) -> Any:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params}).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode())
    if data.get("error"):
        raise RuntimeError(data["error"])
    return data.get("result")


def fetch_decimals(
    mints: Iterable[str],
    cache_path: pathlib.Path,
    hints: dict[str, int] | None = None,
) -> dict[str, int]:
    hints = hints or {}
    cache: dict[str, int] = {}
    if cache_path.exists():
        try:
            cache = {str(k): int(v) for k, v in json.loads(cache_path.read_text()).items()}
        except (OSError, ValueError):
            cache = {}
    keys = load_keys()
    for index, mint in enumerate(sorted(set(mints))):
        if mint in cache:
            continue
        decimals = hints.get(mint, 6)
        if keys:
            for attempt in range(min(3, len(keys))):
                key = keys[(index + attempt) % len(keys)]
                try:
                    result = _rpc(RPC.format(key=key), "getTokenSupply", [mint])
                    value = (result or {}).get("value") or {}
                    decimals = int(value.get("decimals", decimals))
                    break
                except Exception as exc:  # noqa: BLE001
                    if attempt == min(2, len(keys) - 1):
                        print(f"decimals {mint}: {exc} (fallback {decimals})", flush=True)
        cache[mint] = decimals
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(cache, indent=1, sort_keys=True))
    return {mint: cache.get(mint, hints.get(mint, 6)) for mint in mints}


def select_pools(max_pools: int, names: set[str] | None = None) -> dict[str, dict]:
    manifest = json.loads(MANIFEST.read_text())
    pools = manifest.get("pools") or manifest
    selected: list[dict] = []
    for item in pools:
        if str(item.get("token_y_symbol") or "").upper() != "SOL":
            continue
        if names and str(item.get("name")) not in names:
            continue
        try:
            volume = float(item.get("volume_24h") or 0.0)
        except (TypeError, ValueError):
            volume = 0.0
        selected.append((volume, item))
    selected.sort(key=lambda pair: pair[0], reverse=True)
    result: dict[str, dict] = {}
    for volume, item in selected[:max_pools]:
        pool = str(item["pool"])
        result[pool] = {
            "pool": pool,
            "name": item.get("name"),
            "bin_step": int(item.get("bin_step") or 0),
            "token_x": item.get("token_x"),
            "token_y": item.get("token_y"),
            "token_x_symbol": item.get("token_x_symbol"),
            "token_y_symbol": item.get("token_y_symbol"),
            "volume_24h": volume,
            "tvl": item.get("tvl"),
            "created_utc": item.get("created_utc"),
            "decimals_hint": SYMBOL_DECIMALS.get(
                str(item.get("token_x_symbol") or "").upper(), 6
            ),
        }
    return result


def synced_epochs() -> list[int]:
    epochs = []
    for path in EVENTS_ROOT.glob("epoch-*"):
        if (path / "SYNCED").exists():
            try:
                epochs.append(int(path.name.split("-")[1]))
            except (IndexError, ValueError):
                pass
    return sorted(epochs)


def epoch_events_path(epoch: int) -> pathlib.Path | None:
    base = EVENTS_ROOT / f"epoch-{epoch}"
    for name in ("events.jsonl.gz", "events.jsonl"):
        path = base / name
        if path.exists():
            return path
    return None


def iter_events(path: pathlib.Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    else:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def build_epoch(epoch: int, pools: dict[str, dict], decimals: dict[str, int]) -> list[dict]:
    path = epoch_events_path(epoch)
    if path is None:
        return []
    bars: dict[str, dict[int, dict]] = defaultdict(dict)
    for item in iter_events(path):
        pool = str(item.get("pool") or "")
        meta = pools.get(pool)
        if meta is None:
            continue
        event = item.get("event") or {}
        if event.get("event_type") != "swap":
            continue
        active = event.get("active_bin_after")
        if active is None:
            continue
        try:
            price = float(price_from_id(int(active), int(meta["bin_step"]))) / Q64
        except Exception:
            continue
        if not math.isfinite(price) or price <= 0:
            continue
        ts = int(item.get("block_time") or event.get("block_time") or 0)
        if ts <= 0:
            continue
        bucket = ts // BUCKET_SECONDS
        amount_in = int(event.get("amount_in") or 0)
        amount_out = int(event.get("amount_out") or 0)
        fee = int(event.get("fee") or 0)
        protocol_fee = int(event.get("protocol_fee") or 0)
        host_fee = int(event.get("host_fee") or 0)
        lp_fee = max(0, fee - protocol_fee - host_fee)
        swap_for_y = event.get("swap_for_y")
        if swap_for_y is None:
            raw = event.get("raw") or {}
            swap_for_y = ((raw.get("event") or {}).get("fields") or {}).get("swap_for_y")
        # swap_for_y=True : X -> Y (Y = SOL), le volume SOL est amount_out.
        # swap_for_y=False : Y -> X, le volume SOL est amount_in.
        if swap_for_y:
            volume_sol_raw = amount_out
            fee_sol_raw = lp_fee * price
        else:
            volume_sol_raw = amount_in
            fee_sol_raw = lp_fee
        bucket_data = bars[pool].get(bucket)
        if bucket_data is None:
            bucket_data = {
                "open": price,
                "high": price,
                "low": price,
                "close": price,
                "volume_raw": 0.0,
                "fees_raw": 0.0,
                "swaps": 0,
            }
            bars[pool][bucket] = bucket_data
        bucket_data["high"] = max(bucket_data["high"], price)
        bucket_data["low"] = min(bucket_data["low"], price)
        bucket_data["close"] = price
        bucket_data["volume_raw"] += float(volume_sol_raw)
        bucket_data["fees_raw"] += float(fee_sol_raw)
        bucket_data["swaps"] += 1

    rows: list[dict] = []
    for pool, buckets in bars.items():
        if not buckets:
            continue
        meta = pools[pool]
        first_bucket = min(buckets)
        last_bucket = max(buckets)
        # On emet une grille de 576 buckets a partir du premier bucket observe.
        start = first_bucket
        close = buckets[first_bucket]["close"]
        for index in range(BARS_PER_EPOCH):
            bucket = start + index
            data = buckets.get(bucket)
            if data is None:
                data = {
                    "open": close,
                    "high": close,
                    "low": close,
                    "close": close,
                    "volume_raw": 0.0,
                    "fees_raw": 0.0,
                    "swaps": 0,
                }
            close = data["close"]
            rows.append(
                {
                    "pool": pool,
                    "name": meta.get("name"),
                    "epoch": epoch,
                    "timestamp": bucket * BUCKET_SECONDS,
                    "open": data["open"],
                    "high": data["high"],
                    "low": data["low"],
                    "close": data["close"],
                    "volume_sol": data["volume_raw"] / 1e9,
                    "fees_sol": data["fees_raw"] / 1e9,
                    "swaps": data["swaps"],
                    "bin_step": meta["bin_step"],
                    "decimals": decimals.get(
                        str(meta.get("token_x")), meta.get("decimals_hint", 6)
                    ),
                }
            )
        _ = last_bucket
    return rows


def main() -> int:
    global EVENTS_ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-pools", type=int, default=30)
    parser.add_argument("--names", type=str, default="", help="liste de noms separes par des virgules")
    parser.add_argument("--epochs", type=str, default="synced", help="synced, all, ou liste 695,696,...")
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--events-root", type=pathlib.Path, default=EVENTS_ROOT)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--progress-file", type=pathlib.Path, default=None)
    args = parser.parse_args()

    EVENTS_ROOT = args.events_root
    names = {item.strip() for item in args.names.split(",") if item.strip()} or None
    pools = select_pools(args.max_pools, names)
    if not pools:
        raise SystemExit("aucun pool selectionne")
    decimals = fetch_decimals(
        [str(item.get("token_x")) for item in pools.values() if item.get("token_x")],
        args.out / "decimals.json",
        hints={
            str(item.get("token_x")): int(item.get("decimals_hint") or 6)
            for item in pools.values()
            if item.get("token_x")
        },
    )
    if args.epochs == "synced":
        epochs = synced_epochs()
    elif args.epochs == "all":
        epochs = sorted(int(p.name.split("-")[1]) for p in EVENTS_ROOT.glob("epoch-*"))
    else:
        epochs = sorted(int(item) for item in args.epochs.split(",") if item.strip())
    print(f"pools={len(pools)} epochs={len(epochs)} workers={args.workers}", flush=True)

    started = time.time()

    def write_progress(payload: dict) -> None:
        if args.progress_file is None:
            return
        payload = {"updated_at": time.time(), **payload}
        tmp = args.progress_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=1))
        tmp.replace(args.progress_file)

    args.out.mkdir(parents=True, exist_ok=True)
    args.progress_file.parent.mkdir(parents=True, exist_ok=True) if args.progress_file else None
    write_progress(
        {
            "phase": "build",
            "done": 0,
            "total": len(epochs),
            "pools": len(pools),
            "epochs": len(epochs),
            "bars": 0,
            "elapsed_s": 0.0,
            "message": "construction des bars 5 min depuis global_events",
        }
    )
    bars_path = args.out / "bars.jsonl"
    total_rows = 0
    done = 0
    with bars_path.open("w", encoding="utf-8") as handle:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {
                pool.submit(build_epoch, epoch, pools, decimals): epoch for epoch in epochs
            }
            for future in concurrent.futures.as_completed(futures):
                epoch = futures[future]
                done += 1
                try:
                    rows = future.result()
                except Exception as exc:  # noqa: BLE001
                    print(f"epoch {epoch}: ERROR {exc}", flush=True)
                    rows = []
                for row in rows:
                    handle.write(json.dumps(row, separators=(",", ":")) + "\n")
                total_rows += len(rows)
                print(f"epoch {epoch}: {len(rows)} bars ({done}/{len(epochs)})", flush=True)
                write_progress(
                    {
                        "phase": "build",
                        "done": done,
                        "total": len(epochs),
                        "pools": len(pools),
                        "epochs": len(epochs),
                        "bars": total_rows,
                        "elapsed_s": round(time.time() - started, 1),
                        "current_epoch": epoch,
                        "message": "construction des bars 5 min depuis global_events",
                    }
                )
    meta = {
        "pools": pools,
        "decimals": decimals,
        "epochs": epochs,
        "bars": total_rows,
        "bucket_seconds": BUCKET_SECONDS,
        "bars_per_epoch": BARS_PER_EPOCH,
        "bars_file": str(bars_path),
    }
    (args.out / "meta.json").write_text(json.dumps(meta, indent=1))
    write_progress(
        {
            "phase": "build_done",
            "done": len(epochs),
            "total": len(epochs),
            "pools": len(pools),
            "epochs": len(epochs),
            "bars": total_rows,
            "elapsed_s": round(time.time() - started, 1),
            "message": "bars full terminees",
        }
    )
    print(f"total bars={total_rows} -> {bars_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
