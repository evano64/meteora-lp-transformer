#!/usr/bin/env python3
"""Pilot: fetch signatures for one pool/time window with Helius.

Uses `getTransactionsForAddress` with a blockTime filter and
`transactionDetails: "signatures"`. This avoids paginating through all the
post-window history of `getSignaturesForAddress`.

Cost: 10 credits per page (up to 1,000 signatures).

Usage:
  export SOLANA_RPC_URL_FILE=~/.config/meteora/helius.env
  python scripts/pilot_helius_gtfa.py \
      --pool 13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD \
      --start 2025-02-15T00:00:00Z --end 2025-02-15T01:00:00Z \
      --limit 5000 --out runs/data_2025/helius_pilot
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import progress, rpc  # noqa: E402


def parse_time(value: str) -> dt.datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--limit", type=int, default=0, help="0 = toutes les signatures")
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--rps", type=float, default=10.0)
    parser.add_argument(
        "--progress-db",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/progress.sqlite",
    )
    args = parser.parse_args()

    start = parse_time(args.start)
    end = parse_time(args.end)
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp())

    url = rpc.resolve_rpc_url()
    config = rpc.RpcConfig(
        url=url, timeout_s=60.0, max_retries=8, rps=args.rps, commitment="finalized"
    )
    client = rpc.SolanaRPCClient(config)
    print(f"RPC: {client.endpoint}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    out_path = args.out / "signatures.jsonl"
    progress_conn = progress.connect(args.progress_db) if args.progress_db else None
    if progress_conn is not None:
        count = progress_conn.execute("SELECT COUNT(*) FROM pools").fetchone()[0]
        if count == 0:
            progress.init_from_manifest(
                progress_conn,
                ROOT / "runs/data_2025/pool_manifest_4000.json",
                start="2024-11-01",
                end="2025-03-31",
            )
        progress.start_pool(progress_conn, args.pool, "signatures")

    total = 0
    pages = 0
    token: str | None = None
    started = dt.datetime.now(tz=dt.timezone.utc)

    with out_path.open("w") as handle:
        while True:
            options: dict[str, Any] = {
                "transactionDetails": "signatures",
                "sortOrder": "asc",
                "limit": min(1000, args.page_size),
                "filters": {
                    "blockTime": {"gte": start_ts, "lt": end_ts},
                    "status": "succeeded",
                },
            }
            if token:
                options["paginationToken"] = token
            result = client.call("getTransactionsForAddress", [args.pool, options])
            pages += 1
            data = (result or {}).get("data") or []
            for item in data:
                handle.write(
                    json.dumps(
                        {
                            "pool": args.pool,
                            "signature": item.get("signature"),
                            "slot": item.get("slot"),
                            "block_time": item.get("blockTime"),
                            "transaction_index": item.get("transactionIndex"),
                            "err": item.get("err"),
                        },
                        separators=(",", ":"),
                    )
                    + "\n"
                )
            handle.flush()
            total += len(data)
            token = (result or {}).get("paginationToken")
            if progress_conn is not None:
                progress.update_signatures(
                    progress_conn,
                    args.pool,
                    signatures_done=total,
                    signatures_total=None,
                )
            print(
                f"page {pages}: +{len(data)} total={total} token={token}",
                flush=True,
            )
            if not data or not token:
                break
            if args.limit and total >= args.limit:
                break

    if progress_conn is not None:
        progress.update_signatures(
            progress_conn,
            args.pool,
            signatures_done=total,
            signatures_total=total if not args.limit else None,
        )
        progress_conn.execute(
            "UPDATE pools SET stage='fetch', updated_at=? WHERE pool=?",
            (progress.utc_now(), args.pool),
        )
        progress_conn.commit()
        progress_conn.close()

    summary = {
        "pool": args.pool,
        "start": start.isoformat(),
        "end": end.isoformat(),
        "pages": pages,
        "signatures": total,
        "credits_estimate": pages * 10,
        "out": str(out_path),
        "elapsed_s": round(
            (dt.datetime.now(tz=dt.timezone.utc) - started).total_seconds(), 1
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
