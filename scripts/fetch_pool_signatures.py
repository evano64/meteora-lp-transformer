#!/usr/bin/env python3
"""Fetch pool signatures for the Nov 2024 - Mar 2025 window.

Free-first design:
  - Helius Free plan: 1,000,000 credits/month.
  - getSignaturesForAddress costs 1 credit and returns up to 1,000 signatures.
  - So ~1 billion signatures/month are possible on the free plan, at 10 req/s.
  - This script fetches ONLY signatures. Transaction bodies come later from
    Old Faithful (sig_to_cid + cid_to_offset_and_size + HTTP Range), which is
    free data.

The script paginates backwards from the newest signature and stops when it
reaches the window start. Post-window signatures are skipped, but they still
consume pagination calls because the RPC has no time filter.

Usage:
  export SOLANA_RPC_URL='https://mainnet.helius-rpc.com/?api-key=...'
  python scripts/fetch_pool_signatures.py \
      --manifest runs/data_2025/pool_manifest_4000.json \
      --out /data/meteora/signatures \
      --start 2024-11-01 --end 2025-04-01 \
      --rps 10 --max-calls 1000000

Pilot:
  python scripts/fetch_pool_signatures.py \
      --manifest runs/data_2025/pool_manifest_4000.json \
      --pool 13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD \
      --start 2025-02-15 --end 2025-02-15 \
      --out runs/data_2025/signatures_pilot --max-pages 20
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import progress, rpc  # noqa: E402


def parse_day(value: str) -> dt.datetime:
    return dt.datetime.strptime(value, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)


def load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    data = json.loads(path.read_text())
    pools = data.get("pools")
    if not isinstance(pools, list):
        raise SystemExit(f"manifest inattendu: {path}")
    return pools


def cursor_path(out: pathlib.Path, pool: str) -> pathlib.Path:
    return out / f"pool={pool}" / "cursor.json"


def signatures_path(out: pathlib.Path, pool: str) -> pathlib.Path:
    return out / f"pool={pool}" / "signatures.jsonl"


def load_cursor(out: pathlib.Path, pool: str) -> dict[str, Any]:
    path = cursor_path(out, pool)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}


def save_cursor(out: pathlib.Path, pool: str, cursor: dict[str, Any]) -> None:
    path = cursor_path(out, pool)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(cursor, indent=1))
    tmp.replace(path)


def estimate_calls(pool_rows: list[dict[str, Any]], months: float = 5.0) -> int:
    """Rough call estimate: swaps/month x months / 1,000."""
    total = 0
    for row in pool_rows:
        swaps = float(row.get("feb_swaps_month_est") or 0.0)
        total += swaps * months / 1000.0
    return int(total)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--start", default="2024-11-01")
    parser.add_argument("--end", default="2025-03-31")
    parser.add_argument("--pool", action="append", default=[], help="pool a traiter (repetable)")
    parser.add_argument("--limit-pools", type=int, default=0)
    parser.add_argument("--max-pages", type=int, default=0, help="0 = illimite")
    parser.add_argument("--max-calls", type=int, default=0, help="0 = illimite")
    parser.add_argument("--rps", type=float, default=10.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--retries", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--progress-db",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/progress.sqlite",
        help="base SQLite du dashboard (creer avec init_progress_db.py)",
    )
    parser.add_argument("--progress-every-pages", type=int, default=10)
    args = parser.parse_args()

    start = parse_day(args.start)
    end = parse_day(args.end) + dt.timedelta(days=1)
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp()) - 1

    rows = load_manifest(args.manifest)
    wanted = set(args.pool)
    if wanted:
        rows = [row for row in rows if row.get("pool") in wanted]
    if args.limit_pools:
        rows = rows[: args.limit_pools]
    if not rows:
        raise SystemExit("aucune pool a traiter")

    args.out.mkdir(parents=True, exist_ok=True)
    print(
        f"pools={len(rows)} fenetre={args.start}->{args.end} "
        f"out={args.out} rps={args.rps}",
        flush=True,
    )

    if args.dry_run:
        estimate = estimate_calls(rows)
        print(
            f"dry-run: ~{estimate:,} appels getSignaturesForAddress "
            f"(~{estimate / 1_000_000:.2f}M credits, "
            f"~{estimate * 1000 / 1e9:.2f}B signatures estimees)".replace(",", " "),
            flush=True,
        )
        return

    try:
        url = rpc.resolve_rpc_url()
    except rpc.RPCConfigError as exc:
        raise SystemExit(f"{exc}\nDefinir SOLANA_RPC_URL avec une cle Helius gratuite.") from exc

    config = rpc.RpcConfig(
        url=url,
        timeout_s=args.timeout,
        max_retries=args.retries,
        rps=args.rps,
        commitment="finalized",
    )
    client = rpc.SolanaRPCClient(config)
    print(f"RPC: {client.endpoint}", flush=True)

    progress_conn = None
    if args.progress_db:
        progress_conn = progress.connect(args.progress_db)
        count = progress_conn.execute("SELECT COUNT(*) FROM pools").fetchone()[0]
        if count == 0:
            init = progress.init_from_manifest(
                progress_conn, args.manifest, start=args.start, end=args.end
            )
            print(f"progress db initialisee: {init['pools']} pools", flush=True)

    total_calls = 0
    total_signatures = 0
    started = time.time()
    summary_path = args.out / "fetch_summary.json"
    summary: dict[str, Any] = {
        "started_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "manifest": str(args.manifest),
        "window": {"start": args.start, "end": args.end},
        "pools": {},
    }

    for index, row in enumerate(rows, 1):
        pool = row.get("pool")
        if not pool:
            continue
        if args.max_calls and total_calls >= args.max_calls:
            print("budget max-calls atteint, arret", flush=True)
            break

        if progress_conn is not None:
            progress.start_pool(progress_conn, pool, "signatures")
        cursor = load_cursor(args.out, pool)
        before = cursor.get("last_signature")
        pool_calls = int(cursor.get("calls") or 0)
        pool_signatures = int(cursor.get("signatures") or 0)
        pool_pages = int(cursor.get("pages") or 0)
        reached_start = bool(cursor.get("reached_start"))
        if reached_start:
            print(f"[{index}/{len(rows)}] {pool} deja termine", flush=True)
            continue

        out_path = signatures_path(args.out, pool)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if out_path.exists() else "w"
        last_block_time: int | None = None

        with out_path.open(mode) as handle:
            while True:
                if args.max_pages and pool_pages >= args.max_pages:
                    break
                if args.max_calls and total_calls >= args.max_calls:
                    break

                options: dict[str, Any] = {"limit": 1000, "commitment": "finalized"}
                if before:
                    options["before"] = before

                result = client.call("getSignaturesForAddress", [pool, options])
                total_calls += 1
                pool_calls += 1
                pool_pages += 1
                if not result:
                    reached_start = True
                    break
                if not isinstance(result, list):
                    raise SystemExit(f"getSignaturesForAddress({pool}): reponse inattendue")

                page_written = 0
                for item in result:
                    signature = item.get("signature")
                    if not signature:
                        continue
                    block_time = item.get("blockTime")
                    if block_time is not None:
                        block_time = int(block_time)
                        last_block_time = block_time
                        if block_time < start_ts:
                            reached_start = True
                            continue
                        if block_time > end_ts:
                            continue
                    record = {
                        "pool": pool,
                        "signature": signature,
                        "slot": item.get("slot"),
                        "block_time": block_time,
                        "err": item.get("err"),
                        "memo": item.get("memo"),
                        "confirmation_status": item.get("confirmationStatus"),
                    }
                    handle.write(json.dumps(record, separators=(",", ":")) + "\n")
                    page_written += 1

                handle.flush()
                pool_signatures += page_written
                total_signatures += page_written
                before = result[-1].get("signature") or before

                save_cursor(
                    args.out,
                    pool,
                    {
                        "last_signature": before,
                        "last_block_time": last_block_time,
                        "calls": pool_calls,
                        "pages": pool_pages,
                        "signatures": pool_signatures,
                        "reached_start": reached_start,
                        "updated_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
                    },
                )

                if len(result) < 1000:
                    reached_start = True
                if reached_start:
                    break
                if progress_conn is not None and (
                    pool_pages % max(1, args.progress_every_pages) == 0
                ):
                    estimate = None
                    if row.get("feb_swaps_month_est"):
                        estimate = int(float(row["feb_swaps_month_est"]) * 5)
                    progress.update_signatures(
                        progress_conn,
                        pool,
                        signatures_done=pool_signatures,
                        signatures_total=estimate,
                    )
                if pool_pages % 10 == 0:
                    print(
                        f"[{index}/{len(rows)}] {pool} pages={pool_pages} "
                        f"signatures={pool_signatures} calls_total={total_calls}",
                        flush=True,
                    )

        if progress_conn is not None:
            estimate = None
            if row.get("feb_swaps_month_est"):
                estimate = int(float(row["feb_swaps_month_est"]) * 5)
            progress.update_signatures(
                progress_conn,
                pool,
                signatures_done=pool_signatures,
                signatures_total=estimate,
            )
            progress_conn.execute(
                "UPDATE pools SET stage='fetch', updated_at=? WHERE pool=?",
                (progress.utc_now(), pool),
            )
            progress_conn.commit()

        summary["pools"][pool] = {
            "name": row.get("name"),
            "calls": pool_calls,
            "pages": pool_pages,
            "signatures": pool_signatures,
            "reached_start": reached_start,
            "last_block_time": last_block_time,
            "feb_swaps_month_est": row.get("feb_swaps_month_est"),
        }
        summary["calls"] = total_calls
        summary["signatures"] = total_signatures
        summary["credits_estimate"] = total_calls
        summary["elapsed_s"] = round(time.time() - started, 1)
        summary_path.write_text(json.dumps(summary, indent=1))

        print(
            f"[{index}/{len(rows)}] {pool} {row.get('name') or ''} "
            f"pages={pool_pages} signatures={pool_signatures} "
            f"done={reached_start} calls_total={total_calls}",
            flush=True,
        )

    summary["finished_at_utc"] = dt.datetime.now(tz=dt.timezone.utc).isoformat()
    summary["calls"] = total_calls
    summary["signatures"] = total_signatures
    summary["credits_estimate"] = total_calls
    summary["elapsed_s"] = round(time.time() - started, 1)
    summary_path.write_text(json.dumps(summary, indent=1))
    if progress_conn is not None:
        progress_conn.close()
    print(
        f"OK: calls={total_calls} signatures={total_signatures} "
        f"credits~{total_calls} -> {summary_path}",
        flush=True,
    )


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
