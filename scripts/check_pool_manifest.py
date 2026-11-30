#!/usr/bin/env python3
"""Validate a pool manifest before using it for signatures/fetching."""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from collections import Counter
from typing import Any

BASE58_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=pathlib.Path)
    parser.add_argument("--target", type=int, default=4000)
    parser.add_argument("--max-per-token", type=int, default=2)
    args = parser.parse_args()

    data = json.loads(args.manifest.read_text())
    pools = data.get("pools") or []
    errors: list[str] = []
    warnings: list[str] = []

    if len(pools) != args.target:
        errors.append(f"nombre de pools {len(pools)} != cible {args.target}")

    seen: set[str] = set()
    token_counts: Counter[str] = Counter()
    invalid_addresses = 0
    after_window = 0
    missing_fields = 0

    for row in pools:
        pool = row.get("pool")
        if not pool or pool in seen:
            errors.append(f"pool manquante ou dupliquee: {pool}")
            continue
        seen.add(pool)
        if not BASE58_RE.match(pool):
            invalid_addresses += 1
        token = row.get("token_key")
        if not token:
            missing_fields += 1
            continue
        token_counts[token] += 1
        if row.get("created_utc") and row["created_utc"] > "2025-03-31T23:59:59+00:00":
            after_window += 1
        if row.get("state_initial") not in {"empty", "replay_or_snapshot"}:
            warnings.append(f"state_initial inattendu pour {pool}: {row.get('state_initial')}")

    over_cap = {token: count for token, count in token_counts.items() if count > args.max_per_token}
    if over_cap:
        errors.append(f"{len(over_cap)} tokens au-dessus du cap {args.max_per_token}: {list(over_cap.items())[:5]}")
    if invalid_addresses:
        errors.append(f"{invalid_addresses} adresses invalides")
    if after_window:
        errors.append(f"{after_window} pools creees apres la fenetre")
    if missing_fields:
        errors.append(f"{missing_fields} pools sans token_key")

    summary = {
        "manifest": str(args.manifest),
        "pools": len(pools),
        "distinct_pools": len(seen),
        "distinct_tokens": len(token_counts),
        "max_pools_per_token": max(token_counts.values()) if token_counts else 0,
        "tokens_over_cap": len(over_cap),
        "created_in_window": sum(1 for r in pools if r.get("created_in_window")),
        "state_empty": sum(1 for r in pools if r.get("state_initial") == "empty"),
        "state_replay": sum(1 for r in pools if r.get("state_initial") == "replay_or_snapshot"),
        "sampled_active": sum(1 for r in pools if (r.get("sampled_events") or 0) > 0),
        "known_feb": sum(1 for r in pools if r.get("known_feb")),
        "quotes": dict(Counter(r.get("quote") for r in pools).most_common()),
        "size_tiers": dict(Counter(r.get("size_tier") for r in pools).most_common()),
        "errors": errors,
        "warnings": warnings[:20],
    }
    print(json.dumps(summary, indent=2))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
