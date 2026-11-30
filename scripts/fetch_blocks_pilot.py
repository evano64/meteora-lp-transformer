#!/usr/bin/env python3
"""Fetch blocks once and decode all target transactions in each block.

This is the optimized path:
  signatures grouped by slot -> one getBlock per slot -> decode target txs.

The local faithful-cli RPC must be running with the epoch config and enough
cache:
  faithful-cli rpc --listen=127.0.0.1:8899 --max-cache=4096 epoch.yml

Usage:
  python scripts/fetch_blocks_pilot.py \
      --signatures runs/data_2025/helius_pilot/signatures.jsonl \
      --out runs/data_2025/blocks_pilot \
      --workers 16 --limit-slots 100
"""

from __future__ import annotations

import argparse
import collections
import json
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
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.indexer import progress  # noqa: E402
from meteora_lp.indexer.decode import IdlDecoder  # noqa: E402
from rpc_pool import RpcPool  # noqa: E402

_thread_local = threading.local()


def decoder() -> IdlDecoder:
    if not hasattr(_thread_local, "decoder"):
        _thread_local.decoder = IdlDecoder(
            str(ROOT / "vendor/dlmm-sdk/idls/dlmm.json")
        )
    return _thread_local.decoder


def rpc_call(
    rpc: Any,
    method: str,
    params: list[Any],
    *,
    timeout: float = 300.0,
    retries: int = 3,
) -> tuple[Any, int]:
    if hasattr(rpc, "call"):
        return rpc.call(method, params, timeout=timeout)
    url = str(rpc)
    body = json.dumps(
        {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    ).encode()
    last: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            request = urllib.request.Request(
                url,
                data=body,
                headers={"Content-Type": "application/json", "User-Agent": "meteora-lp-blocks/1.0"},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                raw = response.read()
            return json.loads(raw), len(raw)
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(15.0, 1.5 * attempt))
                continue
            raise
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(min(15.0, 1.5 * attempt))
    raise RuntimeError(f"{method} failed after {retries} attempts: {last}")


def load_targets(path: pathlib.Path) -> dict[int, dict[str, dict[str, Any]]]:
    by_slot: dict[int, dict[str, dict[str, Any]]] = collections.defaultdict(dict)
    for line in path.open():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        slot = row.get("slot")
        sig = row.get("signature")
        if slot is None or not sig:
            continue
        by_slot[int(slot)][sig] = row
    return dict(by_slot)


def process_slot(
    rpc: Any,
    slot: int,
    targets: dict[str, dict[str, Any]],
    *,
    timeout: float,
) -> dict[str, Any]:
    started = time.time()
    data: dict[str, Any] | None = None
    nbytes = 0
    last_error: str | None = None
    for attempt in range(3):
        try:
            data, nbytes = rpc_call(
                rpc,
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
                timeout=timeout,
            )
        except Exception as exc:  # noqa: BLE001
            last_error = f"rpc: {type(exc).__name__}: {exc}"
            time.sleep(0.5 * (attempt + 1))
            continue
        if data.get("error"):
            last_error = str(data["error"])
            lowered = last_error.lower()
            if "not found" in lowered or "skipped" in lowered:
                break
            time.sleep(0.5 * (attempt + 1))
            continue
        last_error = None
        break
    if data is None or data.get("error"):
        return {
            "slot": slot,
            "error": last_error or "rpc: unknown error",
            "elapsed": time.time() - started,
            "bytes": nbytes,
            "targets": len(targets),
            "events": [],
            "errors": [last_error or "rpc: unknown error"],
        }
    block = data.get("result")
    if not block:
        return {
            "slot": slot,
            "error": "null block",
            "elapsed": time.time() - started,
            "bytes": nbytes,
            "targets": len(targets),
            "events": [],
        }

    transactions = block.get("transactions") or []
    tx_by_sig: dict[str, dict[str, Any]] = {}
    for tx in transactions:
        sigs = (tx.get("transaction") or {}).get("signatures") or []
        for sig in sigs:
            if sig in targets:
                tx["slot"] = slot
                tx["blockTime"] = block.get("blockTime")
                tx_by_sig[sig] = tx
                break

    events: list[dict[str, Any]] = []
    errors: list[str] = []
    dec = decoder()
    for sig in targets:
        tx = tx_by_sig.get(sig)
        if tx is None:
            errors.append(f"missing tx {sig}")
            continue
        try:
            report = dec.decode_transaction_detailed(tx, include_failed=True)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"decode {sig}: {type(exc).__name__}: {exc}")
            continue
        for event in report.events:
            events.append(
                {
                    "slot": slot,
                    "signature": sig,
                    "block_time": block.get("blockTime"),
                    "event": event,
                }
            )
    return {
        "slot": slot,
        "error": None,
        "elapsed": time.time() - started,
        "bytes": nbytes,
        "targets": len(targets),
        "transactions": len(transactions),
        "matched": len(tx_by_sig),
        "events": events,
        "errors": errors,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signatures", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--rpc", default="http://127.0.0.1:8899")
    parser.add_argument("--rpc-pool", type=pathlib.Path, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--limit-slots", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--progress-db", type=pathlib.Path, default=None)
    parser.add_argument("--pool", default="")
    parser.add_argument("--day", default="2025-02-15")
    parser.add_argument("--complete-day", action="store_true")
    args = parser.parse_args()

    by_slot = load_targets(args.signatures)
    slots = sorted(by_slot.items())
    if args.limit_slots:
        slots = slots[: args.limit_slots]
    total_targets = sum(len(t) for _, t in slots)
    block_times = [
        int(row["block_time"])
        for targets in by_slot.values()
        for row in targets.values()
        if row.get("block_time") is not None
    ]
    coverage_seconds = (
        min(86400, max(1, max(block_times) - min(block_times) + 1))
        if block_times
        else 0
    )
    print(
        f"slots={len(slots)} target_signatures={total_targets} "
        f"coverage={coverage_seconds}s workers={args.workers}",
        flush=True,
    )

    args.out.mkdir(parents=True, exist_ok=True)
    events_path = args.out / "events.jsonl"
    rpc_target: Any = args.rpc
    if args.rpc_pool is not None:
        rpc_target = RpcPool.from_file(args.rpc_pool, timeout=args.timeout)
        names = ", ".join(endpoint.name for endpoint in rpc_target.endpoints)
        print(f"rpc pool: {names}", flush=True)
    started = time.time()
    done = 0
    total_bytes = 0
    total_events = 0
    total_matched = 0
    total_errors = 0
    total_block_txs = 0
    slot_times: list[float] = []
    progress_conn = progress.connect(args.progress_db) if args.progress_db else None
    if progress_conn is not None and args.pool:
        progress_conn.execute(
            "DELETE FROM workers WHERE pool=?", (args.pool,)
        )
        progress_conn.execute(
            "DELETE FROM recent_batches WHERE pool=? AND day=?",
            (args.pool, args.day),
        )
        progress_conn.commit()
        progress.mark_day(
            progress_conn,
            args.pool,
            args.day,
            stage="decode",
            status="running",
            slots_total=len(slots),
            slots_done=0,
            events=0,
            txs=0,
            coverage_seconds=coverage_seconds,
        )
    write_lock = threading.Lock()

    with events_path.open("w") as events_handle, ThreadPoolExecutor(
        max_workers=max(1, args.workers)
    ) as pool:
        futures = {}
        for slot, targets in slots:
            futures[
                pool.submit(
                    process_slot,
                    rpc_target,
                    slot,
                    targets,
                    timeout=args.timeout,
                )
            ] = slot
        for future in as_completed(futures):
            result = future.result()
            done += 1
            total_bytes += int(result.get("bytes") or 0)
            total_block_txs += int(result.get("transactions") or 0)
            total_matched += int(result.get("matched") or 0)
            total_errors += int(result.get("error") is not None) + len(
                result.get("errors") or []
            )
            slot_times.append(float(result.get("elapsed") or 0))
            events = result.get("events") or []
            total_events += len(events)
            last_event = None
            if events:
                ev = events[-1].get("event") or {}
                last_event = (
                    f"{ev.get('event_type')} {str(ev.get('pool'))[:8]} "
                    f"in={ev.get('amount_in')} out={ev.get('amount_out')}"
                )
            if progress_conn is not None and args.pool:
                elapsed_slot = float(result.get("elapsed") or 0)
                progress.update_worker(
                    progress_conn,
                    f"{args.pool[:8]}-{result.get('slot')}",
                    pool=args.pool,
                    day=args.day,
                    slot=result.get("slot"),
                    stage="decode",
                    targets=int(result.get("targets") or 0),
                    matched=int(result.get("matched") or 0),
                    events=len(events),
                    bytes_=int(result.get("bytes") or 0),
                    tx_per_s=(
                        int(result.get("matched") or 0) / elapsed_slot
                        if elapsed_slot
                        else 0.0
                    ),
                    slots_per_s=(1.0 / elapsed_slot if elapsed_slot else 0.0),
                    status="done" if not result.get("error") else "error",
                    last_event=last_event,
                )
                progress.add_batch(
                    progress_conn,
                    pool=args.pool,
                    day=args.day,
                    slot=int(result.get("slot") or 0),
                    stage="decode",
                    targets=int(result.get("targets") or 0),
                    matched=int(result.get("matched") or 0),
                    events=len(events),
                    bytes_=int(result.get("bytes") or 0),
                    elapsed_s=elapsed_slot,
                    status=(
                        "ok"
                        if not result.get("error") and not result.get("errors")
                        else "error"
                    ),
                    error=str(result.get("error")) if result.get("error") else None,
                    last_event=last_event,
                )
            with write_lock:
                for item in events:
                    events_handle.write(
                        json.dumps(item, separators=(",", ":"), default=str) + "\n"
                    )
                events_handle.flush()
            if progress_conn is not None and args.pool:
                if done % 50 == 0 or done == len(slots):
                    progress.mark_day(
                        progress_conn,
                        args.pool,
                        args.day,
                        stage="decode",
                        status="running",
                        signatures=total_targets,
                        txs=total_matched,
                        events=total_events,
                        slots_total=len(slots),
                        slots_done=done,
                        blocks_done=done,
                        coverage_seconds=coverage_seconds,
                        bytes_raw=total_bytes,
                    )
            if done % 25 == 0 or done == len(slots):
                elapsed = time.time() - started
                print(
                    f"{done}/{len(slots)} slots  targets={total_matched}/{total_targets}  "
                    f"events={total_events}  errors={total_errors}  "
                    f"{total_bytes/1e6:.0f} MB  {done/elapsed:.2f} slots/s  "
                    f"{total_matched/elapsed:.2f} tx/s  elapsed={elapsed/60:.1f}min",
                    flush=True,
                )

    elapsed = time.time() - started
    summary = {
        "slots": len(slots),
        "target_signatures": total_targets,
        "matched_transactions": total_matched,
        "events": total_events,
        "slots_total": len(slots),
        "coverage_seconds": coverage_seconds,
        "errors": total_errors,
        "block_transactions_seen": total_block_txs,
        "bytes": total_bytes,
        "elapsed_s": round(elapsed, 1),
        "slots_per_s": round(len(slots) / elapsed, 3) if elapsed else 0,
        "tx_per_s": round(total_matched / elapsed, 3) if elapsed else 0,
        "mb_per_s": round(total_bytes / 1e6 / elapsed, 3) if elapsed else 0,
        "avg_slot_s": round(sum(slot_times) / len(slot_times), 3) if slot_times else 0,
        "workers": args.workers,
        "events_path": str(events_path),
        "rpc_pool": (
            rpc_target.stats() if hasattr(rpc_target, "stats") else None
        ),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if progress_conn is not None:
        if args.pool and args.complete_day:
            missing = max(0, total_targets - total_matched)
            incomplete = missing > 0 or total_errors > 0
            if incomplete:
                progress.mark_day(
                    progress_conn,
                    args.pool,
                    args.day,
                    stage="error",
                    status="error",
                    signatures=total_targets,
                    txs=total_matched,
                    events=total_events,
                    slots_total=len(slots),
                    slots_done=len(slots),
                    blocks_done=len(slots),
                    coverage_seconds=coverage_seconds,
                    bytes_raw=total_bytes,
                    error=f"incomplete: {missing} missing, {total_errors} errors",
                )
                progress_conn.close()
                print(
                    f"INCOMPLETE {args.day}: missing={missing} errors={total_errors}",
                    flush=True,
                )
                raise SystemExit(2)
            progress.mark_day(
                progress_conn,
                args.pool,
                args.day,
                stage="done",
                status="complete",
                signatures=total_targets,
                txs=total_matched,
                events=total_events,
                slots_total=len(slots),
                slots_done=len(slots),
                blocks_done=len(slots),
                coverage_seconds=coverage_seconds,
                bytes_raw=total_bytes,
            )
        progress_conn.close()


if __name__ == "__main__":
    main()
