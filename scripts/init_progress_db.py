#!/usr/bin/env python3
"""Initialize the dataset progress SQLite database from a pool manifest."""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import progress  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/pool_manifest_4000.json",
    )
    parser.add_argument(
        "--db",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/progress.sqlite",
    )
    parser.add_argument("--start", default="2024-11-01")
    parser.add_argument("--end", default="2025-03-31")
    args = parser.parse_args()

    conn = progress.connect(args.db)
    result = progress.init_from_manifest(
        conn, args.manifest, start=args.start, end=args.end
    )
    totals = progress.totals(conn)
    print(json.dumps({"init": result, "totals": totals}, indent=2))
    conn.close()


if __name__ == "__main__":
    main()
