#!/usr/bin/env python3
"""Validate the merged global dataset against the manifest and LIBRA reference."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import pathlib

WINDOW_START = dt.date(2024, 11, 1)
WINDOW_END = dt.date(2025, 3, 31)
LIBRA = "13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/final/global_complete"),
    )
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=pathlib.Path(
            "/home/legrandmonarqque/meteora-lp-transformer/runs/data_2025/pool_manifest_4000.json"
        ),
    )
    parser.add_argument(
        "--libra-reference",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/final/libra_complete"),
    )
    parser.add_argument("--strict-libra", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text())["pools"]
    pools = {}
    for item in manifest:
        address = str(item["pool"])
        created = dt.date.fromisoformat((item.get("created_utc") or "2024-11-01")[:10])
        pools[address] = (max(WINDOW_START, created), WINDOW_END)

    summary = json.loads((args.dataset / "summary.json").read_text())
    day_summary = json.loads((args.dataset / "day_summary.json").read_text())
    pool_summary = json.loads((args.dataset / "pool_summary.json").read_text())
    errors: list[str] = []
    warnings: list[str] = []

    if len(pool_summary) != len(pools):
        errors.append(f"pool_summary {len(pool_summary)} != manifest {len(pools)}")

    total = 0
    days_seen = set()
    libra_global: dict[str, list[str]] = collections.defaultdict(list)
    for day in sorted(day_summary):
        path = args.dataset / "events" / day / "events.jsonl"
        if not path.exists():
            errors.append(f"{day}: fichier absent")
            continue
        day_obj = dt.date.fromisoformat(day)
        if not (WINDOW_START <= day_obj <= WINDOW_END):
            errors.append(f"{day}: hors fenêtre")
        seen_hashes: set[bytes] = set()
        count = 0
        with path.open() as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                pool = str(row.get("pool") or "")
                if pool not in pools:
                    errors.append(f"{day}: pool inconnue {pool[:12]}")
                    continue
                if row.get("event", {}).get("pool") != pool:
                    errors.append(f"{day}: event.pool != pool")
                if pool == LIBRA:
                    libra_global[str(row.get("signature"))].append(
                        json.dumps(row.get("event"), sort_keys=True, default=str)
                    )
                block_time = row.get("block_time")
                if block_time is None:
                    errors.append(f"{day}: block_time null")
                    continue
                row_day = dt.datetime.fromtimestamp(
                    int(block_time), tz=dt.timezone.utc
                ).date()
                start, end = pools[pool]
                if not (start <= row_day <= end):
                    errors.append(f"{day}: {pool[:8]} hors fenêtre pool")
                if int(row.get("slot") or 0) <= 0:
                    errors.append(f"{day}: slot invalide")
                digest = hashlib.sha1(line.encode()).digest()
                if digest in seen_hashes:
                    errors.append(f"{day}: doublon exact")
                seen_hashes.add(digest)
                count += 1
        total += count
        days_seen.add(day)
        if int(day_summary[day].get("events") or 0) != count:
            errors.append(f"{day}: summary {day_summary[day].get('events')} != {count}")

    if int(summary.get("events") or 0) != total:
        errors.append(f"summary events {summary.get('events')} != {total}")
    if total <= 0 or not days_seen:
        errors.append("dataset global vide")

    # Cross-check LIBRA on the days present in the global dataset.
    libra_checked = 0
    libra_diff = 0
    libra_missing = 0
    if args.libra_reference.exists():
        reference_days = args.libra_reference / "events"
        for day in sorted(days_seen):
            ref_file = reference_days / day / "events.jsonl"
            if not ref_file.exists():
                continue
            ref_by_sig: dict[str, list[str]] = collections.defaultdict(list)
            for line in ref_file.open():
                row = json.loads(line)
                if row.get("event", {}).get("pool") != LIBRA:
                    continue
                ref_by_sig[str(row.get("signature"))].append(
                    json.dumps(row.get("event"), sort_keys=True, default=str)
                )
            for sig, ref_events in ref_by_sig.items():
                global_events = libra_global.get(sig)
                if global_events is None:
                    libra_missing += 1
                    continue
                libra_checked += 1
                if sorted(global_events) != sorted(ref_events):
                    libra_diff += 1
        if args.strict_libra and (libra_missing or libra_diff):
            errors.append(
                f"LIBRA: missing={libra_missing} diff={libra_diff} checked={libra_checked}"
            )
        elif libra_missing or libra_diff:
            warnings.append(
                f"LIBRA partiel: missing={libra_missing} diff={libra_diff} checked={libra_checked}"
            )

    result = {
        "ok": not errors,
        "errors": errors[:100],
        "error_count": len(errors),
        "warnings": warnings,
        "pools": len(pool_summary),
        "days": len(days_seen),
        "events": total,
        "libra_checked": libra_checked,
        "libra_diff": libra_diff,
        "libra_missing": libra_missing,
        "generated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    (args.dataset / "validation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2), flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
