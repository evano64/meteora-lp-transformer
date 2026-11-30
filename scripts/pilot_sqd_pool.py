#!/usr/bin/env python3
"""Pilot: stream all DLMM instructions for one pool and one time window.

Uses the SQD Portal `mentionsAccount` filter, so we do not need a signature
list first. This is the fastest way to validate the decoder on LIBRA.

Public Portal: no key, ~2 req/s, ~50 MB/month.
Testing Portal: free key, ~1 GB/month, send `x-api-key`.

Usage:
  python scripts/pilot_sqd_pool.py \
      --pool 13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD \
      --start 2025-02-15T00:00:00Z --end 2025-02-15T01:00:00Z \
      --out runs/pilot_libra
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer.decode import IdlDecoder, base58_decode  # noqa: E402

PORTAL = "https://portal.sqd.dev/datasets/solana-mainnet"
DLMM = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"
EMIT_CPI = "e445a52e51cb9a1d"
EVENT_DISC = {
    "AddLiquidity": "1f5e7d5ae3343dba",
    "Swap": "516ce3becdd00ac4",
    "Swap2Evt": "2e7452d7941b544d",
    "RemoveLiquidity": "74f461e8671f983a",
    "ClaimFee": "4b7a9a308c4a7ba3",
    "ClaimFee2": "e8abf2613a4d232d",
    "PositionCreate": "908efc549d352579",
    "PositionClose": "ffc4106b1cca3580",
    "Rebalancing": "006d75b33d5bc7c8",
    "CompositionFee": "80977b6a1166718e",
    "LbPairCreate": "b94afc7d1bd7bc6f",
}
DISC_TO_NAME = {v: k for k, v in EVENT_DISC.items()}
USER_AGENT = "meteora-lp-pilot/1.0"


def parse_time(value: str) -> dt.datetime:
    if value.endswith("Z"):
        value = value[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(value)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def http_json(
    url: str,
    *,
    api_key: str | None = None,
    timeout: float = 60.0,
    retries: int = 10,
) -> Any:
    headers = {"User-Agent": USER_AGENT}
    if api_key:
        headers["x-api-key"] = api_key
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503, 504, 529):
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                delay = float(retry_after) if retry_after else min(30.0, 1.5 * attempt)
                print(f"  timestamp HTTP {exc.code}, retry {attempt}/{retries} in {delay:.1f}s", flush=True)
                time.sleep(delay)
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            delay = min(30.0, 1.5 * attempt)
            print(f"  timestamp {type(exc).__name__}, retry {attempt}/{retries} in {delay:.1f}s", flush=True)
            time.sleep(delay)
    raise RuntimeError(f"timestamp request failed: {last}")


def resolve_block(timestamp: int, *, api_key: str | None = None) -> int:
    data = http_json(f"{PORTAL}/timestamps/{timestamp}/block", api_key=api_key)
    return int(data["block_number"])


def load_timestamps(path: pathlib.Path | None) -> dict[int, int]:
    if path is None or not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return {}
    return {int(key): int(value) for key, value in raw.items()}


def post_stream(body: dict[str, Any], *, api_key: str | None = None, timeout: float = 180.0) -> tuple[int, str]:
    headers = {"Content-Type": "application/json", "User-Agent": USER_AGENT}
    if api_key:
        headers["x-api-key"] = api_key
    request = urllib.request.Request(
        f"{PORTAL}/stream",
        data=json.dumps(body).encode(),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return int(response.status), response.read().decode("utf-8", errors="replace")


def stream_range(
    *,
    pool: str,
    from_block: int,
    to_block: int,
    chunk_slots: int,
    api_key: str | None,
    retries: int,
    raw_path: pathlib.Path,
    event_path: pathlib.Path,
    decoder: IdlDecoder,
) -> dict[str, Any]:
    counts = Counter()
    totals: dict[str, Any] = defaultdict(int)
    blocks_seen = 0
    instructions_seen = 0
    emitted_events = 0
    cursor = from_block
    chunks = 0
    started = time.time()

    with raw_path.open("w") as raw_handle, event_path.open("w") as event_handle:
        while cursor <= to_block:
            end = min(to_block, cursor + chunk_slots - 1)
            body = {
                "type": "solana",
                "fromBlock": cursor,
                "toBlock": end,
                "fields": {
                    "block": {"number": True, "timestamp": True},
                    "transaction": {"signatures": True},
                    "instruction": {
                        "programId": True,
                        "accounts": True,
                        "data": True,
                        "transactionIndex": True,
                    },
                },
                "instructions": [{"programId": [DLMM], "mentionsAccount": [pool]}],
            }

            raw = ""
            for attempt in range(1, retries + 1):
                try:
                    status, raw = post_stream(body, api_key=api_key)
                    if status == 204:
                        raw = ""
                    break
                except urllib.error.HTTPError as exc:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after else min(30.0, 1.5 * attempt)
                    print(
                        f"  chunk {cursor}-{end}: HTTP {exc.code}, retry {attempt}/{retries} in {delay:.1f}s",
                        flush=True,
                    )
                    time.sleep(delay)
                except Exception as exc:  # noqa: BLE001
                    delay = min(30.0, 1.5 * attempt)
                    print(
                        f"  chunk {cursor}-{end}: {type(exc).__name__}, retry {attempt}/{retries} in {delay:.1f}s",
                        flush=True,
                    )
                    time.sleep(delay)
            else:
                raise SystemExit(f"chunk {cursor}-{end} echoue apres {retries} essais")

            last_block = cursor - 1
            lines = [line for line in raw.splitlines() if line.strip()]
            for line in lines:
                block = json.loads(line)
                header = block.get("header") or {}
                number = int(header.get("number", last_block))
                timestamp = int(header.get("timestamp") or 0)
                last_block = max(last_block, number)
                blocks_seen += 1
                transactions = block.get("transactions") or []
                instructions = block.get("instructions") or []
                for ix in instructions:
                    accounts = ix.get("accounts") or []
                    if pool not in accounts:
                        continue
                    tx_index = ix.get("transactionIndex")
                    signature = None
                    if isinstance(tx_index, int) and 0 <= tx_index < len(transactions):
                        sigs = (transactions[tx_index] or {}).get("signatures") or []
                        if sigs:
                            signature = sigs[0]
                    data = ix.get("data")
                    instructions_seen += 1
                    raw_handle.write(
                        json.dumps(
                            {
                                "slot": number,
                                "timestamp": timestamp,
                                "transaction_index": tx_index,
                                "signature": signature,
                                "accounts": accounts,
                                "data": data,
                            },
                            separators=(",", ":"),
                        )
                        + "\n"
                    )
                    if not data:
                        continue
                    try:
                        blob = base58_decode(data)
                    except Exception:
                        counts["bad_base58"] += 1
                        continue
                    if len(blob) < 16 or blob[:8].hex() != EMIT_CPI:
                        counts["non_emit_cpi"] += 1
                        continue
                    name = DISC_TO_NAME.get(blob[8:16].hex())
                    if name is None:
                        counts["unknown_event"] += 1
                        continue
                    try:
                        event = decoder.decode_event_data(blob[8:])
                    except Exception:
                        counts[f"decode_error_{name}"] += 1
                        continue
                    fields = event.fields or {}
                    lb_pair = fields.get("lb_pair")
                    counts[name] += 1
                    emitted_events += 1
                    if name == "Swap":
                        totals["amount_in_raw"] += int(fields.get("amount_in") or 0)
                        totals["amount_out_raw"] += int(fields.get("amount_out") or 0)
                        totals["fee_raw"] += int(fields.get("fee") or 0)
                        totals["protocol_fee_raw"] += int(fields.get("protocol_fee") or 0)
                        if fields.get("swap_for_y"):
                            totals["swap_for_y"] += 1
                        else:
                            totals["swap_for_x"] += 1
                    if name in ("AddLiquidity", "RemoveLiquidity"):
                        totals["liquidity_events"] += 1
                    event_handle.write(
                        json.dumps(
                            {
                                "slot": number,
                                "timestamp": timestamp,
                                "signature": signature,
                                "event": name,
                                "pool": lb_pair,
                                "fields": fields,
                            },
                            separators=(",", ":"),
                            default=str,
                        )
                        + "\n"
                    )

            chunks += 1
            print(
                f"  chunk {chunks}: {cursor}-{end} blocks={blocks_seen} "
                f"instructions={instructions_seen} events={emitted_events} "
                f"last={last_block} elapsed={time.time()-started:.1f}s",
                flush=True,
            )
            if last_block < cursor:
                break
            cursor = last_block + 1
            time.sleep(0.2)

    return {
        "from_block": from_block,
        "to_block": to_block,
        "blocks_seen": blocks_seen,
        "instructions_seen": instructions_seen,
        "events": emitted_events,
        "chunks": chunks,
        "event_counts": dict(counts),
        "swap_totals_raw": dict(totals),
        "elapsed_s": round(time.time() - started, 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", default="13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD")
    parser.add_argument("--start", default="2025-02-15T00:00:00Z")
    parser.add_argument("--end", default="2025-02-15T01:00:00Z")
    parser.add_argument("--chunk-slots", type=int, default=10_000)
    parser.add_argument("--max-slots", type=int, default=0, help="limiter la fenetre (test)")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--retries", type=int, default=10)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs/pilot_libra")
    parser.add_argument(
        "--timestamps",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/sqd_sample/timestamps.json",
        help="cache timestamp -> block pour eviter l'endpoint /timestamps",
    )
    args = parser.parse_args()

    start = parse_time(args.start)
    end = parse_time(args.end)
    start_ts = int(start.timestamp())
    end_ts = int(end.timestamp()) - 1
    print(f"pool={args.pool} start={start.isoformat()} end={end.isoformat()}", flush=True)
    print("resolution des blocs...", flush=True)
    cache = load_timestamps(args.timestamps)
    if start_ts in cache:
        from_block = cache[start_ts]
        print(f"  start depuis cache: {from_block}", flush=True)
    else:
        from_block = resolve_block(start_ts, api_key=args.api_key)
    if end_ts in cache:
        to_block = cache[end_ts]
        print(f"  end depuis cache: {to_block}", flush=True)
    else:
        # Solana: ~0.4 s par slot. Marge de 10 % pour les slots sautes.
        seconds = max(1, end_ts - start_ts + 1)
        to_block = from_block + int(seconds / 0.4 * 1.1)
        print(f"  end estime: {to_block}", flush=True)
    if args.max_slots:
        to_block = min(to_block, from_block + args.max_slots - 1)
    print(f"blocks {from_block} -> {to_block} ({to_block - from_block + 1} slots)", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    decoder = IdlDecoder(str(ROOT / "vendor/dlmm-sdk/idls/dlmm.json"))
    summary = stream_range(
        pool=args.pool,
        from_block=from_block,
        to_block=to_block,
        chunk_slots=max(1, args.chunk_slots),
        api_key=args.api_key,
        retries=max(1, args.retries),
        raw_path=args.out / "raw_instructions.jsonl",
        event_path=args.out / "events.jsonl",
        decoder=decoder,
    )
    summary.update(
        {
            "pool": args.pool,
            "start_utc": start.isoformat(),
            "end_utc": end.isoformat(),
            "generated_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
            "raw_instructions": str(args.out / "raw_instructions.jsonl"),
            "events": str(args.out / "events.jsonl"),
        }
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
