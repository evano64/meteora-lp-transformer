#!/usr/bin/env python3
"""Build the 4,000-pool manifest for the Nov 2024 - Mar 2025 window.

Inputs:
  - Meteora API pool list (all pools, metadata + current/cumulative metrics)
  - SQD window activity (sampled swaps/events per pool)
  - February 2025 ranked sample (known active pools with monthly estimates)

Selection:
  - only pools created on/before 2025-03-31
  - max 2 pools per base token
  - prioritize pools sampled active in the window
  - keep the known February 2025 top pools
  - limit pools created before 2024-11-01 (they need a state replay)
  - fill to 4,000

Output:
  runs/data_2025/pool_manifest_4000.json
  runs/data_2025/pool_manifest_4000.csv
  runs/data_2025/pool_manifest_4000_summary.json
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import pathlib
from collections import Counter
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
API_JSONL = ROOT / "runs/data_2025/meteora_api/meteora_all_pools.jsonl"
ACTIVITY = ROOT / "runs/data_2025/window_activity/pool_activity.json"
FEB_MANIFEST = ROOT / "runs/data_2025/feb2025_pool_manifest.json"
OUT = ROOT / "runs/data_2025/pool_manifest_4000.json"

WINDOW_START = "2024-11-01T00:00:00+00:00"
WINDOW_END = "2025-03-31T23:59:59+00:00"

QUOTE_MINTS = {
    "So11111111111111111111111111111111111111112": "SOL",
    "EPjFWdd5AufqSSqeM2qN1xzybapC8G4wEGGkZwyTDt1v": "USDC",
    "Es9vMFrzaCERmJfrF4H2FYD4KCoNkY11McCe8BenwNYB": "USDT",
}
QUOTE_SYMBOLS = {"SOL", "USDC", "USDT", "USDG", "PYUSD", "USDS"}


def _float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _log1p(value: float) -> float:
    return math.log1p(max(0.0, value))


def load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def load_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text()) if path.exists() else {}


def base_token(api: dict[str, Any], feb: dict[str, Any] | None) -> tuple[str, str]:
    tx = api.get("token_x")
    ty = api.get("token_y")
    txs = (api.get("token_x_symbol") or "").upper()
    tys = (api.get("token_y_symbol") or "").upper()

    if feb:
        fx = feb.get("token_x") or []
        fy = feb.get("token_y") or []
        if isinstance(fx, list) and len(fx) >= 2:
            tx, txs = fx[1], (fx[0] or "").upper()
        if isinstance(fy, list) and len(fy) >= 2:
            ty, tys = fy[1], (fy[0] or "").upper()

    # The base token is the non-quote side. If both sides are quote assets
    # (SOL/USDC, USDC/USDT, ...), use the pair as the token key so that the
    # "max 2 pools per token" rule does not collapse every SOL-USDC pool into
    # a single "SOL" bucket.
    x_is_quote = tx in QUOTE_MINTS or txs in QUOTE_SYMBOLS
    y_is_quote = ty in QUOTE_MINTS or tys in QUOTE_SYMBOLS
    if x_is_quote and y_is_quote:
        first, second = sorted(((tx or "", txs), (ty or "", tys)), key=lambda item: item[0])
        return f"{first[0]}|{second[0]}", f"{first[1]}-{second[1]}"
    if y_is_quote and not x_is_quote:
        return tx or "", txs
    if x_is_quote and not y_is_quote:
        return ty or "", tys
    return tx or "", txs


def quote_symbol(api: dict[str, Any], feb: dict[str, Any] | None) -> str:
    if feb and feb.get("quote"):
        return str(feb["quote"]).upper()
    ty = api.get("token_y")
    tys = (api.get("token_y_symbol") or "").upper()
    tx = api.get("token_x")
    txs = (api.get("token_x_symbol") or "").upper()
    if ty in QUOTE_MINTS:
        return QUOTE_MINTS[ty]
    if tys in QUOTE_SYMBOLS:
        return tys
    if tx in QUOTE_MINTS:
        return QUOTE_MINTS[tx]
    if txs in QUOTE_SYMBOLS:
        return txs
    return "OTHER"


def created_in_window(created: str | None) -> bool:
    return bool(created and WINDOW_START <= created <= WINDOW_END)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--api-jsonl", type=pathlib.Path, default=API_JSONL)
    parser.add_argument("--activity", type=pathlib.Path, default=ACTIVITY)
    parser.add_argument("--feb-manifest", type=pathlib.Path, default=FEB_MANIFEST)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--target", type=int, default=4000)
    parser.add_argument("--max-per-token", type=int, default=2)
    parser.add_argument("--max-old-share", type=float, default=0.10)
    parser.add_argument("--allow-token-relax", action="store_true")
    args = parser.parse_args()

    api_rows = load_jsonl(args.api_jsonl)
    activity = load_json(args.activity)
    activity_pools = activity.get("pools") or {}
    feb = load_json(args.feb_manifest)
    feb_rows = {
        row["pool"]: row
        for row in (feb.get("pools_full") or feb.get("pools_recommended") or [])
        if row.get("pool")
    }

    print(
        f"API={len(api_rows)} activity={len(activity_pools)} feb={len(feb_rows)}",
        flush=True,
    )

    candidates: list[dict[str, Any]] = []
    skipped = Counter()
    for api in api_rows:
        pool = api.get("pool")
        if not pool:
            skipped["no_pool"] += 1
            continue
        if api.get("is_blacklisted"):
            skipped["blacklisted"] += 1
            continue
        created = api.get("created_utc")
        if not created or created < "2023-01-01":
            skipped["bad_created"] += 1
            continue
        if created > WINDOW_END:
            skipped["after_window"] += 1
            continue
        if not api.get("token_x") or not api.get("token_y"):
            skipped["missing_token"] += 1
            continue

        feb_row = feb_rows.get(pool)
        act = activity_pools.get(pool) or {}
        in_window = created_in_window(created)
        sampled_swaps = _int(act.get("swap_count"))
        sampled_events = _int(act.get("events_total"))
        feb_swaps = _float((feb_row or {}).get("swaps_month_est"))
        feb_volume = _float((feb_row or {}).get("volume_usd_month_est"))
        tvl = _float(api.get("tvl"))
        cumulative_volume = _float(api.get("cumulative_volume"))
        age_days = 1.0
        try:
            age_days = max(
                1.0,
                (
                    dt.datetime.now(tz=dt.timezone.utc)
                    - dt.datetime.fromisoformat(created)
                ).total_seconds()
                / 86400,
            )
        except Exception:
            pass
        daily_cumulative = cumulative_volume / age_days

        token_key, token_symbol = base_token(api, feb_row)
        if not token_key:
            skipped["no_base_token"] += 1
            continue

        known_feb = bool(feb_row)
        # For known February pools, the monthly estimate is the best activity
        # signal. For the others, the window sample wins over the lifetime
        # cumulative volume. Creation inside the window is only a tie-breaker:
        # it must not outrank a pool with 20x more activity.
        if known_feb:
            activity_score = _log1p(feb_swaps) + 0.2 * _log1p(feb_volume)
            source = "feb2025_sample"
        elif sampled_events > 0:
            activity_score = _log1p(sampled_swaps) + 0.2 * _log1p(sampled_events)
            source = "window_sample"
        else:
            activity_score = _log1p(daily_cumulative) + 0.1 * _log1p(cumulative_volume)
            source = "api_lifetime"

        candidates.append(
            {
                "pool": pool,
                "name": api.get("name") or (feb_row or {}).get("name"),
                "token_x": api.get("token_x"),
                "token_x_symbol": api.get("token_x_symbol"),
                "token_y": api.get("token_y"),
                "token_y_symbol": api.get("token_y_symbol"),
                "token_key": token_key,
                "token_key_symbol": token_symbol,
                "quote": quote_symbol(api, feb_row),
                "bin_step": api.get("bin_step") or (feb_row or {}).get("bin_step"),
                "created_utc": created,
                "created_in_window": in_window,
                "tvl": tvl,
                "volume_24h": _float(api.get("volume_24h")),
                "cumulative_volume": cumulative_volume,
                "cumulative_fees": _float(api.get("cumulative_fees")),
                "sampled_swaps": sampled_swaps,
                "sampled_events": sampled_events,
                "sampled_months": act.get("months") or [],
                "feb_swaps_month_est": feb_swaps,
                "feb_volume_usd_month_est": feb_volume,
                "activity_source": source,
                "known_feb": known_feb,
                "activity_score": round(activity_score, 6),
                "state_initial": "empty" if in_window else "replay_or_snapshot",
            }
        )

    if not candidates:
        raise SystemExit("aucun candidat: verifier les entrees")

    # Activity first; creation inside the window and TVL are tie-breakers.
    candidates.sort(
        key=lambda r: (
            -int(r["known_feb"]),
            -r["activity_score"],
            -int(r["created_in_window"]),
            -r["tvl"],
            r["pool"],
        )
    )

    selected: list[dict[str, Any]] = []
    selected_pools: set[str] = set()
    token_counts: Counter[str] = Counter()
    old_count = 0
    max_old = int(args.target * args.max_old_share)

    def try_add(row: dict[str, Any], *, enforce_old: bool, cap: int) -> bool:
        nonlocal old_count
        if len(selected) >= args.target:
            return False
        if row["pool"] in selected_pools:
            return False
        key = row["token_key"]
        if token_counts[key] >= cap:
            return False
        if enforce_old and not row["created_in_window"] and old_count >= max_old:
            return False
        selected.append(row)
        selected_pools.add(row["pool"])
        token_counts[key] += 1
        if not row["created_in_window"]:
            old_count += 1
        return True

    # Pass 1: known February pools first, with the token cap.
    for row in candidates:
        if row["known_feb"]:
            try_add(row, enforce_old=False, cap=args.max_per_token)

    # Pass 2: sampled active pools, created inside the window first.
    for row in candidates:
        if len(selected) >= args.target:
            break
        if row["sampled_events"] <= 0 or row["known_feb"]:
            continue
        try_add(row, enforce_old=True, cap=args.max_per_token)

    # Pass 3: sampled active pools created before the window, within the old cap.
    for row in candidates:
        if len(selected) >= args.target:
            break
        if row["sampled_events"] <= 0 or row["known_feb"]:
            continue
        try_add(row, enforce_old=True, cap=args.max_per_token)

    # Pass 4: fill with the remaining candidates, still respecting the old cap.
    for row in candidates:
        if len(selected) >= args.target:
            break
        if row["pool"] in selected_pools:
            continue
        try_add(row, enforce_old=True, cap=args.max_per_token)

    # Pass 5: if the token cap blocks us, optionally relax it.
    if len(selected) < args.target and args.allow_token_relax:
        for cap in (args.max_per_token + 1, args.max_per_token + 2, 10**6):
            for row in candidates:
                if len(selected) >= args.target:
                    break
                if row["pool"] in selected_pools:
                    continue
                try_add(row, enforce_old=False, cap=cap)

    # Re-rank the final selection by the same criteria for stable output.
    selected.sort(
        key=lambda r: (
            -int(r["known_feb"]),
            -r["activity_score"],
            -int(r["created_in_window"]),
            -r["tvl"],
            r["pool"],
        )
    )
    token_order: Counter[str] = Counter()
    for index, row in enumerate(selected, 1):
        row["manifest_rank"] = index
        token_order[row["token_key"]] += 1
        row["token_pool_index"] = token_order[row["token_key"]]
        if index <= 150:
            row["size_tier"] = "top"
            row["est_bins"] = 465
        elif index <= 500:
            row["size_tier"] = "high"
            row["est_bins"] = 150
        elif index <= 1500:
            row["size_tier"] = "mid"
            row["est_bins"] = 50
        else:
            row["size_tier"] = "tail"
            row["est_bins"] = 15
        del row["activity_score"]

    out_payload = {
        "generated_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "window": {"start": WINDOW_START, "end": WINDOW_END},
        "rules": {
            "target": args.target,
            "max_per_token": args.max_per_token,
            "max_old_share": args.max_old_share,
            "old_pools_included": old_count,
            "token_relax": bool(args.allow_token_relax),
        },
        "inputs": {
            "api_pools": len(api_rows),
            "activity_pools": len(activity_pools),
            "feb_pools": len(feb_rows),
            "candidates": len(candidates),
        },
        "counts": {
            "selected": len(selected),
            "known_feb": sum(1 for r in selected if r["known_feb"]),
            "sampled_active": sum(1 for r in selected if r["sampled_events"] > 0),
            "created_in_window": sum(1 for r in selected if r["created_in_window"]),
            "old_pools": sum(1 for r in selected if not r["created_in_window"]),
            "distinct_tokens": len({r["token_key"] for r in selected}),
        },
        "distributions": {
            "size_tiers": dict(Counter(r["size_tier"] for r in selected).most_common()),
            "quotes": dict(Counter(r["quote"] for r in selected).most_common()),
            "bin_steps": {
                str(k): v
                for k, v in Counter(r["bin_step"] for r in selected).most_common()
            },
            "created_month": dict(
                Counter((r["created_utc"] or "")[:7] for r in selected).most_common()
            ),
        },
        "size_estimate": {
            "months": 5,
            "intervals_per_month": 8640,
            "bin_bytes_central": 35,
            "bin_rows": sum(r["est_bins"] * 8640 * 5 for r in selected),
            "bin_gb_central": round(
                sum(r["est_bins"] * 8640 * 5 for r in selected) * 35 / 1e9, 1
            ),
            "note": "bins avec liquidite seulement; estimation avant pilote",
        },
        "skipped": dict(skipped),
        "pools": selected,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out_payload, indent=1))

    csv_path = args.out.with_suffix(".csv")
    fields = [
        "manifest_rank",
        "pool",
        "name",
        "token_key",
        "token_key_symbol",
        "token_x",
        "token_x_symbol",
        "token_y",
        "token_y_symbol",
        "quote",
        "bin_step",
        "created_utc",
        "created_in_window",
        "state_initial",
        "tvl",
        "volume_24h",
        "cumulative_volume",
        "sampled_swaps",
        "sampled_events",
        "feb_swaps_month_est",
        "feb_volume_usd_month_est",
        "activity_source",
        "known_feb",
        "token_pool_index",
        "size_tier",
        "est_bins",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in selected:
            writer.writerow({key: row.get(key) for key in fields})

    summary = {
        key: out_payload[key]
        for key in (
            "generated_at_utc",
            "window",
            "rules",
            "inputs",
            "counts",
            "distributions",
            "size_estimate",
            "skipped",
        )
    }
    summary_path = args.out.with_name(args.out.stem + "_summary.json")
    summary_path.write_text(json.dumps(summary, indent=2))

    print(json.dumps(summary, indent=2))
    print(f"wrote {args.out} and {csv_path}", flush=True)


if __name__ == "__main__":
    main()
