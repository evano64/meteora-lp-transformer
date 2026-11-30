#!/usr/bin/env python3
"""Sample DLMM activity on the Nov 2024 - Mar 2025 window.

We do not download the full chain. We stream a small number of 450-slot
windows per month through SQD Portal, decode the DLMM events, and aggregate
activity by pool. The result is used to rank candidate pools and to enforce
the "max 2 pools per token" rule.

Output:
  runs/data_2025/window_activity/pool_activity.json
  runs/data_2025/window_activity/pool_activity.csv
  runs/data_2025/window_activity/partial.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import pathlib
import sys
import time
from collections import defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
SAMPLE_DIR = ROOT / "runs/data_2025/sqd_sample"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(SAMPLE_DIR))

import sample_events as se  # noqa: E402

OUT = ROOT / "runs/data_2025/window_activity"
MONTHS = ["2024-11", "2024-12", "2025-01", "2025-02", "2025-03"]
WINDOW_DAYS = [2, 6, 10, 14, 18, 22, 26, 30]
WINDOW_SLOTS = 450


def windows_for_month(month: str, slots: int) -> list[dict[str, Any]]:
    year, mon = (int(part) for part in month.split("-"))
    if mon == 12:
        next_month = dt.date(year + 1, 1, 1)
    else:
        next_month = dt.date(year, mon + 1, 1)
    last_day = (next_month - dt.timedelta(days=1)).day
    days = [day for day in WINDOW_DAYS if day <= last_day]
    windows = []
    for day in days:
        start = dt.datetime(year, mon, day, 12, 0, tzinfo=dt.timezone.utc)
        windows.append(
            {
                "month": month,
                "label": start.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "timestamp": int(start.timestamp()),
                "slots": slots,
            }
        )
    return windows


def new_pool() -> dict[str, Any]:
    return {
        "swap_count": 0,
        "swap2_count": 0,
        "add_count": 0,
        "remove_count": 0,
        "claim_fee_count": 0,
        "position_create_count": 0,
        "position_close_count": 0,
        "rebalance_count": 0,
        "events_total": 0,
        "volume_x_raw": 0,
        "volume_y_raw": 0,
        "input_raw": 0,
        "fee_raw": 0,
        "n_swap_for_y": 0,
        "n_swap_for_x": 0,
        "first_ts": None,
        "last_ts": None,
        "slots": set(),
        "months": set(),
    }


def write_partial(
    path: pathlib.Path,
    *,
    windows: list[dict[str, Any]],
    pools: dict[str, dict[str, Any]],
    sampled_slots: int,
    done: int,
) -> None:
    payload = {
        "generated_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "source": "SQD Portal solana-mainnet, DLMM emit_cpi events",
        "windows": windows,
        "sampled_slots": sampled_slots,
        "completed_windows": done,
        "pools": {},
    }
    for pool, rec in pools.items():
        item = dict(rec)
        item["slots"] = len(item.get("slots") or [])
        item["months"] = sorted(item.get("months") or [])
        payload["pools"][pool] = item
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--months", nargs="*", default=MONTHS)
    parser.add_argument("--slots", type=int, default=WINDOW_SLOTS)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    decoder = se.IdlDecoder(str(ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json"))
    disc_to_name = {v: k for k, v in se.EVENT_DISC.items()}

    windows = []
    for month in args.months:
        windows.extend(windows_for_month(month, args.slots))

    pools: dict[str, dict[str, Any]] = defaultdict(new_pool)
    seen: set[tuple[int, Any, str]] = set()
    window_stats: list[dict[str, Any]] = []
    sampled_slots = 0
    started = time.time()

    print(f"{len(windows)} fenetres de {args.slots} slots", flush=True)
    for index, window in enumerate(windows, 1):
        try:
            start_block = se.resolve_block(window["timestamp"])
        except Exception as exc:  # noqa: BLE001
            print(f"[{index}/{len(windows)}] {window['label']} timestamp ERROR {exc}", flush=True)
            continue

        end_block = start_block + window["slots"] - 1
        try:
            rows = se.stream_events(start_block, end_block)
        except Exception as exc:  # noqa: BLE001
            print(f"[{index}/{len(windows)}] {window['label']} stream ERROR {exc}", flush=True)
            continue

        n_events = 0
        n_swaps = 0
        window_pools: set[str] = set()
        for row in rows:
            raw = row.get("data")
            if not raw:
                continue
            try:
                blob = se.base58_decode(raw)
            except Exception:
                continue
            if len(blob) < 16 or blob[:8].hex() != se.EMIT_CPI:
                continue
            name = disc_to_name.get(blob[8:16].hex())
            if name is None:
                continue
            key = (row["slot"], row["tx_index"], raw[:48])
            if key in seen:
                continue
            seen.add(key)
            try:
                event = decoder.decode_event_data(blob[8:])
            except Exception:
                continue
            fields = event.fields or {}
            pool = fields.get("lb_pair")
            if not pool:
                continue
            rec = pools[pool]
            rec["events_total"] += 1
            rec["slots"].add(row["slot"])
            rec["months"].add(window["month"])
            window_pools.add(pool)
            n_events += 1
            ts = row["timestamp"]
            if rec["first_ts"] is None or ts < rec["first_ts"]:
                rec["first_ts"] = ts
            if rec["last_ts"] is None or ts > rec["last_ts"]:
                rec["last_ts"] = ts

            if name == "Swap":
                rec["swap_count"] += 1
                n_swaps += 1
                amount_in = int(fields.get("amount_in") or 0)
                amount_out = int(fields.get("amount_out") or 0)
                fee = int(fields.get("fee") or 0)
                rec["input_raw"] += amount_in
                rec["fee_raw"] += fee
                if fields.get("swap_for_y"):
                    rec["n_swap_for_y"] += 1
                    rec["volume_x_raw"] += amount_in
                    rec["volume_y_raw"] += amount_out
                else:
                    rec["n_swap_for_x"] += 1
                    rec["volume_y_raw"] += amount_in
                    rec["volume_x_raw"] += amount_out
            elif name == "Swap2Evt":
                rec["swap2_count"] += 1
            elif name == "AddLiquidity":
                rec["add_count"] += 1
            elif name == "RemoveLiquidity":
                rec["remove_count"] += 1
            elif name in ("ClaimFee", "ClaimFee2"):
                rec["claim_fee_count"] += 1
            elif name == "PositionCreate":
                rec["position_create_count"] += 1
            elif name == "PositionClose":
                rec["position_close_count"] += 1
            elif name == "Rebalancing":
                rec["rebalance_count"] += 1

        sampled_slots += window["slots"]
        stat = {
            **window,
            "from_slot": start_block,
            "to_slot": end_block,
            "raw_rows": len(rows),
            "decoded_events": n_events,
            "swaps": n_swaps,
            "pools": len(window_pools),
        }
        window_stats.append(stat)
        write_partial(
            args.out / "partial.json",
            windows=window_stats,
            pools=pools,
            sampled_slots=sampled_slots,
            done=index,
        )
        elapsed = time.time() - started
        print(
            f"[{index}/{len(windows)}] {window['label']} "
            f"events={n_events} swaps={n_swaps} pools={len(window_pools)} "
            f"total_pools={len(pools)} elapsed={elapsed/60:.1f}min",
            flush=True,
        )
        time.sleep(0.5)

    payload = {
        "generated_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "source": "SQD Portal solana-mainnet, DLMM emit_cpi events",
        "window_start": "2024-11-01",
        "window_end": "2025-03-31",
        "windows": window_stats,
        "sampled_slots": sampled_slots,
        "completed_windows": len(window_stats),
        "pools": {},
    }
    rows_out = []
    for pool, rec in pools.items():
        item = dict(rec)
        item["slots"] = len(item.get("slots") or [])
        item["months"] = sorted(item.get("months") or [])
        payload["pools"][pool] = item
        rows_out.append(
            {
                "pool": pool,
                "swaps": item["swap_count"],
                "swap2": item["swap2_count"],
                "adds": item["add_count"],
                "removes": item["remove_count"],
                "claims": item["claim_fee_count"],
                "positions": item["position_create_count"],
                "closes": item["position_close_count"],
                "events": item["events_total"],
                "slots": item["slots"],
                "months": ",".join(item["months"]),
                "first_ts": item["first_ts"],
                "last_ts": item["last_ts"],
            }
        )

    json_path = args.out / "pool_activity.json"
    json_path.write_text(json.dumps(payload, indent=1))
    csv_path = args.out / "pool_activity.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0].keys()) if rows_out else ["pool"])
        writer.writeheader()
        writer.writerows(sorted(rows_out, key=lambda r: (-r["swaps"], r["pool"])))

    print(
        f"OK: {len(pools)} pools, {sampled_slots} slots, "
        f"{len(window_stats)} fenetres -> {json_path}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
