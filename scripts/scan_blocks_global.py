#!/usr/bin/env python3
"""Scan blocks and decode every transaction touching one of the manifest pools.

This avoids the signature API entirely. It is the fully VPS/Old-Faithful path:

  slot range -> getBlock full -> account-key filter -> IdlDecoder -> events

Usage:
  python scripts/scan_blocks_global.py \
      --manifest runs/data_2025/pool_manifest_4000.json \
      --slot-start 320702364 --slots 1000 \
      --rpc http://127.0.0.1:8899 --out /tmp/scan_test --workers 4
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer.decode import IdlDecoder  # noqa: E402

_thread_local = threading.local()
PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / max(0.1, rps)
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            wait = self.next_at - now
            if wait > 0:
                time.sleep(wait)
                now = time.monotonic()
            self.next_at = max(now, self.next_at) + self.interval


class KeyPool:
    """Round-robin pool of RPC endpoints (Helius keys), each rate-limited."""

    def __init__(self, urls: list[str], rps: float):
        if not urls:
            raise ValueError("KeyPool needs at least one endpoint")
        self.entries: list[dict[str, Any]] = [
            {"url": url, "limiter": RateLimiter(rps), "cooldown": 0.0}
            for url in urls
        ]
        self.lock = threading.Lock()
        self.index = 0

    def acquire(self) -> dict[str, Any]:
        with self.lock:
            now = time.monotonic()
            count = len(self.entries)
            for _ in range(count):
                entry = self.entries[self.index % count]
                self.index += 1
                if entry["cooldown"] <= now:
                    return entry
            entry = min(self.entries, key=lambda item: item["cooldown"])
            wait = entry["cooldown"] - now
        if wait > 0:
            time.sleep(wait)
        return entry

    def cool(self, entry: dict[str, Any], seconds: float = 20.0) -> None:
        entry["cooldown"] = time.monotonic() + seconds


def decoder() -> IdlDecoder:
    if not hasattr(_thread_local, "decoder"):
        _thread_local.decoder = IdlDecoder(
            str(ROOT / "vendor/dlmm-sdk/idls/dlmm.json")
        )
    return _thread_local.decoder


def rpc_call(
    key_pool: KeyPool, method: str, params: list[Any], timeout: float
) -> tuple[Any, int]:
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    ).encode()
    last: Exception | None = None
    for attempt in range(8):
        entry = key_pool.acquire()
        entry["limiter"].wait()
        try:
            request = urllib.request.Request(
                entry["url"],
                data=body,
                headers={
                    "Content-Type": "application/json",
                    "User-Agent": "meteora-global-scan/1.0",
                },
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            return json.loads(raw), len(raw)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code == 429:
                key_pool.cool(entry, 25.0)
                continue
            if exc.code in (500, 502, 503, 504, 520, 521, 522, 523, 524, 529):
                time.sleep(min(12.0, 1.5 * (attempt + 1)))
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(12.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"{method} failed: {last}")


def account_keys(tx: dict[str, Any]) -> set[str]:
    message = (tx.get("transaction") or {}).get("message") or {}
    keys: set[str] = set()
    for key in message.get("accountKeys") or []:
        if isinstance(key, str):
            keys.add(key)
        elif isinstance(key, dict) and key.get("pubkey"):
            keys.add(str(key["pubkey"]))
    loaded = (tx.get("meta") or {}).get("loadedAddresses") or {}
    for group in ("writable", "readonly"):
        for key in loaded.get(group) or []:
            keys.add(str(key))
    return keys


def scan_slot(
    key_pool: KeyPool,
    slot: int,
    pool_set: set[str],
    *,
    timeout: float,
    program_id: str = "",
) -> dict[str, Any]:
    started = time.time()
    data = None
    nbytes = 0
    failures: list[str] = []
    try:
        data, nbytes = rpc_call(
            key_pool,
            "getBlock",
            [
                slot,
                {
                    "encoding": "json",
                    "transactionDetails": "full",
                    "rewards": False,
                    "maxSupportedTransactionVersion": 0,
                },
            ],
            timeout,
        )
    except Exception as exc:  # noqa: BLE001
        failures.append(f"{type(exc).__name__}: {exc}")
        data = None
    if data is not None and data.get("error"):
        message = str(data["error"])
        if (
            "-32009" in message
            or "was skipped" in message
            or "missing in long-term storage" in message
        ):
            return {
                "slot": slot,
                "error": None,
                "events": [],
                "errors": [],
                "bytes": nbytes,
                "skipped": True,
                "elapsed": time.time() - started,
            }
        failures.append(message)
        data = None
    if data is None:
        return {
            "slot": slot,
            "error": "; ".join(failures[-3:]) or "rpc failed",
            "events": [],
            "errors": failures or ["rpc failed"],
            "bytes": nbytes,
            "elapsed": time.time() - started,
        }
    block = data.get("result")
    if not block:
        return {
            "slot": slot,
            "error": None,
            "events": [],
            "errors": [],
            "bytes": nbytes,
            "elapsed": time.time() - started,
        }

    events: list[dict[str, Any]] = []
    errors: list[str] = []
    matched = 0
    transactions = block.get("transactions") or []
    for tx in transactions:
        keys = account_keys(tx)
        if program_id and program_id not in keys:
            continue
        if not (keys & pool_set):
            continue
        # The signature pipeline uses Helius status=succeeded. Match it:
        # failed arbitrage/bot transactions must not create dataset events.
        if (tx.get("meta") or {}).get("err") is not None:
            continue
        matched += 1
        tx["slot"] = slot
        tx["blockTime"] = block.get("blockTime")
        try:
            report = decoder().decode_transaction_detailed(tx, include_failed=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"decode {slot}: {type(exc).__name__}: {exc}")
            continue
        for event in report.events:
            pool = event.get("pool")
            if pool not in pool_set:
                continue
            events.append(
                {
                    "slot": slot,
                    "signature": (tx.get("transaction") or {}).get("signatures", [""])[0],
                    "block_time": block.get("blockTime"),
                    "pool": pool,
                    "event": event,
                }
            )
    return {
        "slot": slot,
        "error": None,
        "events": events,
        "errors": errors,
        "bytes": nbytes,
        "transactions": len(transactions),
        "matched": matched,
        "elapsed": time.time() - started,
    }


def _atomic_json(path: pathlib.Path, payload: dict) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--slot-start", type=int, required=True)
    parser.add_argument("--slots", type=int, required=True)
    parser.add_argument("--rpc", default="http://127.0.0.1:8899")
    parser.add_argument("--fallback-rpc", action="append", default=[])
    parser.add_argument("--fallback-rps", type=float, default=2.0)
    parser.add_argument("--helius-key", action="append", default=[])
    parser.add_argument("--helius-keys-file", type=pathlib.Path)
    parser.add_argument("--rps", type=float, default=4.5)
    parser.add_argument("--program-id", default="")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--batch-size", type=int, default=1000)
    args = parser.parse_args()

    urls: list[str] = []
    if args.helius_key:
        urls.extend(
            f"https://mainnet.helius-rpc.com/?api-key={key}"
            for key in args.helius_key
        )
    if args.helius_keys_file and args.helius_keys_file.exists():
        for raw in args.helius_keys_file.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                line = line.split("=", 1)[1].strip()
            line = line.strip().strip('"').strip("'")
            if not line or line.startswith("http") or "/" in line:
                continue
            urls.append(f"https://mainnet.helius-rpc.com/?api-key={line}")
    if not urls:
        urls = [args.rpc]
    key_pool = KeyPool(urls, args.rps)
    print(f"endpoints={len(urls)} rps_per_key={args.rps}", flush=True)

    manifest = json.loads(args.manifest.read_text())
    pools = manifest.get("pools") or manifest
    pool_set = {str(item["pool"]) for item in pools}
    print(f"pools={len(pool_set)} slots={args.slots}", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    events_path = args.out / "events.jsonl"
    checkpoint_path = args.out / "checkpoint.json"
    errors_path = args.out / "errors.jsonl"
    decode_errors_path = args.out / "decode_errors.jsonl"

    checkpoint = {}
    if checkpoint_path.exists():
        try:
            checkpoint = json.loads(checkpoint_path.read_text())
        except ValueError:
            checkpoint = {}

    end_slot = args.slot_start + args.slots
    resume = (
        checkpoint.get("slot_start") == args.slot_start
        and checkpoint.get("slots") == args.slots
        and not checkpoint.get("done")
        and events_path.exists()
    )
    if resume:
        next_slot = max(args.slot_start, int(checkpoint.get("next_slot") or args.slot_start))
        total_events = int(checkpoint.get("events") or 0)
        total_matched = int(checkpoint.get("matched") or 0)
        total_skipped = int(checkpoint.get("skipped") or 0)
        decode_errors = int(checkpoint.get("decode_errors") or 0)
        persistent_errors = int(checkpoint.get("persistent_errors") or 0)
        total_bytes = int(checkpoint.get("bytes") or 0)
        recovered = int(checkpoint.get("recovered") or 0)
        events_bytes = int(checkpoint.get("events_bytes") or 0)
        if events_bytes and events_path.stat().st_size >= events_bytes:
            # drop any events written after the last validated checkpoint
            os.truncate(events_path, events_bytes)
        elif events_path.stat().st_size < events_bytes:
            print("checkpoint/events incoherent -> restart", flush=True)
            resume = False
            next_slot = args.slot_start
            total_events = total_matched = total_skipped = 0
            decode_errors = persistent_errors = 0
            total_bytes = recovered = events_bytes = 0
        if resume:
            print(
                f"RESUME slot {next_slot} ({next_slot - args.slot_start}/{args.slots} done)",
                flush=True,
            )
    if not resume:
        next_slot = args.slot_start
        total_events = total_matched = total_skipped = 0
        decode_errors = persistent_errors = 0
        total_bytes = recovered = events_bytes = 0
        if errors_path.exists():
            errors_path.unlink()
        if decode_errors_path.exists():
            decode_errors_path.unlink()
        print(f"START slot {args.slot_start} ({args.slots} slots)", flush=True)

    mode = "a" if resume else "w"
    started = time.time()
    processed_this_run = 0
    batch_size = max(1, args.batch_size)

    with events_path.open(mode) as handle, ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        for batch_start in range(next_slot, end_slot, batch_size):
            batch_end = min(batch_start + batch_size, end_slot)
            batch = list(range(batch_start, batch_end))
            futures = {
                pool.submit(
                    scan_slot,
                    key_pool,
                    slot,
                    pool_set,
                    timeout=args.timeout,
                    program_id=args.program_id,
                ): slot
                for slot in batch
            }
            failed: list[int] = []
            for future in as_completed(futures):
                result = future.result()
                slot = futures[future]
                for message in result.get("errors") or []:
                    decode_errors += 1
                    with decode_errors_path.open("a") as error_handle:
                        error_handle.write(
                            json.dumps({"slot": slot, "error": str(message)}, default=str) + "\n"
                        )
                if result.get("error") is not None:
                    failed.append(slot)
                    continue
                total_bytes += int(result.get("bytes") or 0)
                total_matched += int(result.get("matched") or 0)
                total_skipped += int(result.get("skipped") or 0)
                for item in result.get("events") or []:
                    handle.write(json.dumps(item, separators=(",", ":"), default=str) + "\n")
                    total_events += 1
            handle.flush()

            for slot in failed:
                result = scan_slot(
                    key_pool,
                    slot,
                    pool_set,
                    timeout=args.timeout,
                    program_id=args.program_id,
                )
                for message in result.get("errors") or []:
                    decode_errors += 1
                    with decode_errors_path.open("a") as error_handle:
                        error_handle.write(
                            json.dumps({"slot": slot, "error": str(message)}, default=str) + "\n"
                        )
                if result.get("error") is not None:
                    persistent_errors += 1
                    with errors_path.open("a") as error_handle:
                        error_handle.write(
                            json.dumps({"slot": slot, "error": result.get("error")}, default=str)
                            + "\n"
                        )
                    continue
                recovered += 1
                total_bytes += int(result.get("bytes") or 0)
                total_matched += int(result.get("matched") or 0)
                total_skipped += int(result.get("skipped") or 0)
                for item in result.get("events") or []:
                    handle.write(json.dumps(item, separators=(",", ":"), default=str) + "\n")
                    total_events += 1
            handle.flush()

            processed_this_run += len(batch)
            events_bytes = events_path.stat().st_size
            checkpoint = {
                "slot_start": args.slot_start,
                "slots": args.slots,
                "next_slot": batch_end,
                "events": total_events,
                "matched": total_matched,
                "skipped": total_skipped,
                "decode_errors": decode_errors,
                "persistent_errors": persistent_errors,
                "bytes": total_bytes,
                "recovered": recovered,
                "events_bytes": events_bytes,
                "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "done": False,
            }
            _atomic_json(checkpoint_path, checkpoint)
            elapsed = max(0.001, time.time() - started)
            done_total = batch_end - args.slot_start
            print(
                f"{done_total}/{args.slots} slots matched={total_matched} "
                f"events={total_events} errors={persistent_errors} "
                f"transient={decode_errors} "
                f"{processed_this_run/elapsed:.2f} slots/s",
                flush=True,
            )

    elapsed = max(0.001, time.time() - started)
    summary = {
        "pool_count": len(pool_set),
        "slot_start": args.slot_start,
        "slots": args.slots,
        "matched_transactions": total_matched,
        "skipped_slots": total_skipped,
        "failed_slots": persistent_errors,
        "recovered_slots": recovered,
        "events": total_events,
        "errors": persistent_errors,
        "transient_errors": decode_errors,
        "bytes": total_bytes,
        "elapsed_s": round(elapsed, 1),
        "slots_per_s": round(processed_this_run / elapsed, 3),
        "workers": args.workers,
    }
    _atomic_json(args.out / "summary.json", summary)
    checkpoint["done"] = True
    checkpoint["next_slot"] = end_slot
    _atomic_json(checkpoint_path, checkpoint)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
