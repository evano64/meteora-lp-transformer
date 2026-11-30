#!/usr/bin/env python3
"""Merge global epoch scan shards into a per-day dataset, with window filtering.

Input:
  /data/meteora/final/global_events/epoch-<n>/events.jsonl

Output:
  /data/meteora/final/global_complete/events/<YYYY-MM-DD>/events.jsonl
  summaries: day, pool, global

Filtering:
  - pool must be in pool_manifest_4000.json
  - block_time must be between max(2024-11-01, pool creation) and 2025-03-31
  - only successful transactions were emitted by the scanner
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import pathlib
import shutil

WINDOW_START = dt.date(2024, 11, 1)
WINDOW_END = dt.date(2025, 3, 31)


def event_day(block_time: int) -> str:
    return dt.datetime.fromtimestamp(block_time, tz=dt.timezone.utc).date().isoformat()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--epochs-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/final/global_events"),
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path(
            "/home/legrandmonarqque/meteora-lp-transformer/runs/data_2025/pool_manifest_4000.json"
        ),
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/final/global_complete"),
    )
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())["pools"]
    pools = {}
    for item in manifest:
        address = str(item["pool"])
        created = dt.date.fromisoformat((item.get("created_utc") or "2024-11-01")[:10])
        pools[address] = {
            "name": item.get("name"),
            "start": max(WINDOW_START, created),
            "end": WINDOW_END,
        }

    if args.clean and args.out.exists():
        shutil.rmtree(args.out)
    events_root = args.out / "events"
    events_root.mkdir(parents=True, exist_ok=True)

    epoch_dirs = sorted(args.epochs_dir.glob("epoch-*"))
    if not epoch_dirs:
        raise SystemExit(f"aucun epoch dans {args.epochs_dir}")
    print(f"epochs={len(epoch_dirs)} pools={len(pools)}", flush=True)

    day_counts: collections.Counter = collections.Counter()
    day_pools: dict[str, set[str]] = collections.defaultdict(set)
    pool_counts: collections.Counter = collections.Counter()
    pool_days: dict[str, set[str]] = collections.defaultdict(set)
    handles: dict[str, object] = {}
    skipped_pool = 0
    skipped_window = 0
    slot_epoch_mismatch = 0
    total = 0
    missing_events: list[str] = []

    try:
        for epoch_dir in epoch_dirs:
            try:
                epoch = int(epoch_dir.name.split("-")[1])
            except (IndexError, ValueError):
                continue
            events_file = epoch_dir / "events.jsonl.gz"
            if not events_file.exists():
                events_file = epoch_dir / "events.jsonl"
            if not events_file.exists():
                if (epoch_dir / "SYNCED").exists():
                    missing_events.append(epoch_dir.name)
                print(f"skip {epoch_dir}: events.jsonl(.gz) absent", flush=True)
                continue
            print(f"merge {epoch_dir.name}", flush=True)
            if events_file.suffix == ".gz":
                import gzip

                source_handle = gzip.open(events_file, "rt")
            else:
                source_handle = events_file.open()
            with source_handle as source:
                for line in source:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    pool = str(row.get("pool") or "")
                    info = pools.get(pool)
                    if info is None:
                        skipped_pool += 1
                        continue
                    block_time = row.get("block_time")
                    if block_time is None:
                        skipped_window += 1
                        continue
                    day = event_day(int(block_time))
                    if not (info["start"].isoformat() <= day <= info["end"].isoformat()):
                        skipped_window += 1
                        continue
                    slot = int(row.get("slot") or 0)
                    if slot // 432_000 != epoch:
                        slot_epoch_mismatch += 1
                        continue
                    handle = handles.get(day)
                    if handle is None:
                        day_dir = events_root / day
                        day_dir.mkdir(parents=True, exist_ok=True)
                        handle = (day_dir / "events.jsonl").open("w")
                        handles[day] = handle
                    handle.write(
                        json.dumps(row, separators=(",", ":"), default=str) + "\n"
                    )
                    day_counts[day] += 1
                    day_pools[day].add(pool)
                    pool_counts[pool] += 1
                    pool_days[pool].add(day)
                    total += 1
    finally:
        for handle in handles.values():
            handle.close()

    if missing_events:
        raise SystemExit(
            "epochs SYNCED sans events.jsonl: " + ", ".join(missing_events)
        )

    # Sort each day by slot/signature and count unique signatures.
    day_summary = {}
    for day in sorted(day_counts):
        path = events_root / day / "events.jsonl"
        rows = [json.loads(line) for line in path.open() if line.strip()]
        rows.sort(key=lambda item: (int(item.get("slot") or 0), str(item.get("signature") or "")))
        with path.open("w") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":"), default=str) + "\n")
        unique = len({str(row.get("signature")) for row in rows})
        day_summary[day] = {
            "events": len(rows),
            "unique_signatures": unique,
            "pools": len(day_pools[day]),
            "bytes": path.stat().st_size,
        }

    pool_summary = {
        address: {
            "name": info["name"],
            "events": int(pool_counts.get(address, 0)),
            "days": len(pool_days.get(address, set())),
            "start": info["start"].isoformat(),
            "end": info["end"].isoformat(),
        }
        for address, info in pools.items()
    }
    global_summary = {
        "window": {"start": WINDOW_START.isoformat(), "end": WINDOW_END.isoformat()},
        "pools": len(pools),
        "epochs": len(epoch_dirs),
        "events": total,
        "days": len(day_counts),
        "skipped_pool": skipped_pool,
        "skipped_window": skipped_window,
        "slot_epoch_mismatch": slot_epoch_mismatch,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (args.out / "summary.json").write_text(json.dumps(global_summary, indent=2))
    (args.out / "day_summary.json").write_text(json.dumps(day_summary, indent=2))
    (args.out / "pool_summary.json").write_text(json.dumps(pool_summary, indent=2))
    print(json.dumps(global_summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
