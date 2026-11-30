#!/usr/bin/env python3
"""Estimate the size of the Meteora DLMM 5-minute dataset.

The estimate is deliberately explicit: every assumption is a CLI option or a
constant below, so we can replace it with measured values after the pilot.

Units are decimal GB/TB (1 GB = 1e9 bytes), like disk vendors.
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

INTERVALS_PER_MONTH = 30 * 24 * 12  # 5-minute bars
SECONDS_PER_MONTH = 30 * 24 * 3600


@dataclass(frozen=True)
class Tier:
    name: str
    pools: int
    bins_per_pool: float
    swap_share: float
    event_rate: float  # liquidity events per swap


def _read_manifest(path: Path | None) -> dict[str, Any]:
    if path is None:
        return {}
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise SystemExit(f"manifest inattendu: {path}")
    return data


def _fmt_int(value: float) -> str:
    return f"{int(round(value)):,}".replace(",", " ")


def _fmt_bytes(value: float) -> str:
    gb = value / 1e9
    if gb >= 1000:
        return f"{gb / 1000:.2f} To"
    return f"{gb:.1f} Go"


def build_tiers(
    *,
    pools: int,
    top_pools: int,
    top_bins: float,
    top_swap_share: float,
    tier2_pools: int,
    tier2_bins: float,
    tier2_swap_share: float,
    tier3_pools: int,
    tier3_bins: float,
    tier3_swap_share: float,
    tail_bins: float,
) -> list[Tier]:
    top_pools = min(top_pools, pools)
    tier2_pools = min(tier2_pools, max(0, pools - top_pools))
    tier3_pools = min(tier3_pools, max(0, pools - top_pools - tier2_pools))
    tail_pools = max(0, pools - top_pools - tier2_pools - tier3_pools)

    tier2_share = max(0.0, tier2_swap_share)
    tier3_share = max(0.0, tier3_swap_share)
    tail_share = max(0.0, 1.0 - top_swap_share - tier2_share - tier3_share)

    tiers = [
        Tier("top", top_pools, top_bins, top_swap_share, 0.05),
        Tier("high", tier2_pools, tier2_bins, tier2_share, 0.03),
        Tier("mid", tier3_pools, tier3_bins, tier3_share, 0.02),
        Tier("tail", tail_pools, tail_bins, tail_share, 0.01),
    ]
    return [t for t in tiers if t.pools > 0]


def estimate(
    *,
    tiers: list[Tier],
    months: float,
    swaps_per_month: float,
    raw_swaps: str,
    bin_bytes: tuple[float, float, float],
    pool_bytes: tuple[float, float, float],
    event_bytes: tuple[float, float, float],
    swap_bytes: tuple[float, float, float],
    position_ratio: float,
    overhead: float,
) -> dict[str, Any]:
    intervals = INTERVALS_PER_MONTH * months
    total_swaps = swaps_per_month * months

    components = {
        "bin_state_5m": [0.0, 0.0, 0.0],
        "pool_state_5m": [0.0, 0.0, 0.0],
        "liquidity_events": [0.0, 0.0, 0.0],
        "positions": [0.0, 0.0, 0.0],
        "swaps_raw": [0.0, 0.0, 0.0],
    }

    tier_rows: list[dict[str, Any]] = []
    for tier in tiers:
        swaps = total_swaps * tier.swap_share
        bins = tier.pools * tier.bins_per_pool
        bin_rows = bins * intervals
        pool_rows = tier.pools * intervals
        events = swaps * tier.event_rate
        positions = events * position_ratio

        for i, nbytes in enumerate(bin_bytes):
            components["bin_state_5m"][i] += bin_rows * nbytes
        for i, nbytes in enumerate(pool_bytes):
            components["pool_state_5m"][i] += pool_rows * nbytes
        for i, nbytes in enumerate(event_bytes):
            components["liquidity_events"][i] += events * nbytes
            components["positions"][i] += positions * nbytes

        tier_rows.append(
            {
                "tier": tier.name,
                "pools": tier.pools,
                "bins_per_pool": tier.bins_per_pool,
                "bin_rows": bin_rows,
                "swap_share": tier.swap_share,
                "swaps": swaps,
                "events": events,
            }
        )

    if raw_swaps == "all":
        raw_share = 1.0
    elif raw_swaps == "none":
        raw_share = 0.0
    elif raw_swaps == "top":
        raw_share = tiers[0].swap_share if tiers else 0.0
    else:
        # A pool-count budget: interpolate the swap coverage from the tiers.
        wanted = max(0, int(raw_swaps))
        covered_pools = 0
        raw_share = 0.0
        for tier in tiers:
            if covered_pools >= wanted:
                break
            take = min(tier.pools, wanted - covered_pools)
            raw_share += tier.swap_share * (take / tier.pools)
            covered_pools += take
    raw_rows = total_swaps * raw_share
    for i, nbytes in enumerate(swap_bytes):
        components["swaps_raw"][i] += raw_rows * nbytes

    subtotal = [sum(v[i] for v in components.values()) for i in range(3)]
    total = [v * (1.0 + overhead) for v in subtotal]

    return {
        "months": months,
        "intervals": intervals,
        "total_swaps": total_swaps,
        "raw_share": raw_share,
        "raw_rows": raw_rows,
        "tiers": tier_rows,
        "components": components,
        "subtotal": subtotal,
        "total": total,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pools", type=int, default=4000)
    parser.add_argument("--months", type=float, default=5.0)
    parser.add_argument("--top-pools", type=int, default=150)
    parser.add_argument("--top-bins", type=float, default=465.0)
    parser.add_argument("--top-swap-share", type=float, default=0.7726)
    parser.add_argument("--tier2-pools", type=int, default=350)
    parser.add_argument("--tier2-bins", type=float, default=150.0)
    parser.add_argument("--tier2-swap-share", type=float, default=0.15)
    parser.add_argument("--tier3-pools", type=int, default=1000)
    parser.add_argument("--tier3-bins", type=float, default=50.0)
    parser.add_argument("--tier3-swap-share", type=float, default=0.06)
    parser.add_argument("--tail-bins", type=float, default=15.0)
    parser.add_argument("--swaps-per-month", type=float, default=467_308_368.0)
    parser.add_argument(
        "--raw-swaps",
        default="all",
        help="'all', 'none', 'top', or a number of top pools to keep raw swaps for",
    )
    parser.add_argument("--position-ratio", type=float, default=0.20)
    parser.add_argument("--overhead", type=float, default=0.10)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--target-tb", type=float, default=4.0)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    manifest = _read_manifest(args.manifest)
    coverage = manifest.get("coverage", {}) if manifest else {}
    if coverage:
        args.swaps_per_month = float(
            coverage.get("swaps_month_est_total", args.swaps_per_month)
        )
        args.top_swap_share = float(
            coverage.get("swaps_share_recommended", args.top_swap_share)
        )
        bins = coverage.get("estimated_bins_recommended")
        top_pools = coverage.get("pool_count_recommended") or args.top_pools
        if bins and top_pools:
            args.top_bins = float(bins) / float(top_pools)

    tiers = build_tiers(
        pools=args.pools,
        top_pools=args.top_pools,
        top_bins=args.top_bins,
        top_swap_share=args.top_swap_share,
        tier2_pools=args.tier2_pools,
        tier2_bins=args.tier2_bins,
        tier2_swap_share=args.tier2_swap_share,
        tier3_pools=args.tier3_pools,
        tier3_bins=args.tier3_bins,
        tier3_swap_share=args.tier3_swap_share,
        tail_bins=args.tail_bins,
    )

    result = estimate(
        tiers=tiers,
        months=args.months,
        swaps_per_month=args.swaps_per_month,
        raw_swaps=str(args.raw_swaps),
        bin_bytes=(20.0, 35.0, 60.0),
        pool_bytes=(60.0, 90.0, 140.0),
        event_bytes=(100.0, 150.0, 220.0),
        swap_bytes=(70.0, 110.0, 180.0),
        position_ratio=args.position_ratio,
        overhead=args.overhead,
    )

    if args.json:
        print(json.dumps(result, indent=2))
        return

    print("=== Estimation capacite dataset Meteora DLMM (5 min) ===")
    print(f"pools={args.pools}  mois={args.months:g}  barres/mois={INTERVALS_PER_MONTH}")
    print(
        f"swaps/mois={_fmt_int(args.swaps_per_month)}  "
        f"swaps total={_fmt_int(result['total_swaps'])}"
    )
    print(
        f"raw swaps: part={result['raw_share'] * 100:.1f}%  "
        f"lignes={_fmt_int(result['raw_rows'])}"
    )
    print()
    print(
        f"{'tier':<6} {'pools':>6} {'bins/pool':>9} {'bin rows':>16} "
        f"{'swap share':>10} {'swaps':>16}"
    )
    for row in result["tiers"]:
        print(
            f"{row['tier']:<6} {row['pools']:>6} {row['bins_per_pool']:>9.0f} "
            f"{_fmt_int(row['bin_rows']):>16} {row['swap_share'] * 100:>9.1f}% "
            f"{_fmt_int(row['swaps']):>16}"
        )
    print()
    print(f"{'composant':<20} {'bas':>10} {'central':>10} {'haut':>10}")
    for name, values in result["components"].items():
        print(
            f"{name:<20} {_fmt_bytes(values[0]):>10} {_fmt_bytes(values[1]):>10} "
            f"{_fmt_bytes(values[2]):>10}"
        )
    print(f"{'sous-total':<20} {_fmt_bytes(result['subtotal'][0]):>10} "
          f"{_fmt_bytes(result['subtotal'][1]):>10} {_fmt_bytes(result['subtotal'][2]):>10}")
    print(f"{'total + marge':<20} {_fmt_bytes(result['total'][0]):>10} "
          f"{_fmt_bytes(result['total'][1]):>10} {_fmt_bytes(result['total'][2]):>10}")
    print()
    target_bytes = args.target_tb * 1e12
    central = result["total"][1]
    print(
        f"Cible {args.target_tb:g} To: central={_fmt_bytes(central)}, "
        f"marge={_fmt_bytes(target_bytes - central)} "
        f"({'OK' if central <= target_bytes else 'DEPASSEMENT'})"
    )


if __name__ == "__main__":
    main()
