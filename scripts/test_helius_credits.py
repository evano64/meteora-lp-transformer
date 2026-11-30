#!/usr/bin/env python3
"""Teste le debit et le cout en credits d'une cle Helius sur getBlock.

Exemple sur un VPS :

    python3 scripts/test_helius_credits.py \
        --slots 1000 --workers 4 --rps-per-key 9 --project-fleet 12

Le script ne fait aucun filtre Meteora : il mesure uniquement le transport.
Il affiche aussi les en-tetes HTTP contenant "credit", "rate" ou "retry"
si Helius en expose, ce qui permet de verifier le cout reel par appel.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import statistics
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from helius_keys import DEFAULT_ENV, key_url, load_keys, mask  # noqa: E402

TOTAL_BLOCKS = 70 * 432_000  # plan global 695 -> 764
CREDITS_MONTH = 1_000_000    # plan Free


class RateLimiter:
    def __init__(self, rps: float):
        self.interval = 1.0 / max(0.1, rps)
        self.next_at = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        with self.lock:
            now = time.monotonic()
            delay = self.next_at - now
            if delay > 0:
                time.sleep(delay)
                now = time.monotonic()
            self.next_at = max(now, self.next_at) + self.interval


def get_block(
    url: str, slot: int, timeout: float, headers_out: dict[str, str]
) -> dict:
    body = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getBlock",
            "params": [
                slot,
                {
                    "encoding": "json",
                    "transactionDetails": "full",
                    "rewards": False,
                    "maxSupportedTransactionVersion": 0,
                },
            ],
        }
    ).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "helius-credit-test/1.0",
        },
        method="POST",
    )
    started = time.time()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read()
            code = response.status
            headers = dict(response.headers)
    except urllib.error.HTTPError as exc:
        raw = exc.read()
        code = exc.code
        headers = dict(exc.headers or {})
    except Exception as exc:  # noqa: BLE001
        return {
            "slot": slot,
            "ok": False,
            "http": 0,
            "error": f"{type(exc).__name__}: {exc}",
            "bytes": 0,
            "seconds": time.time() - started,
        }
    elapsed = time.time() - started
    for name, value in headers.items():
        lower = name.lower()
        if any(word in lower for word in ("credit", "rate", "retry", "limit")):
            headers_out[lower] = value
    try:
        data = json.loads(raw)
    except Exception:  # noqa: BLE001
        preview = raw[:160].decode("utf-8", "replace").replace("\n", " ")
        return {
            "slot": slot,
            "ok": False,
            "http": code,
            "error": f"reponse non JSON http={code} body={preview}",
            "bytes": len(raw),
            "seconds": elapsed,
        }
    if data.get("error"):
        message = str(data["error"])
        skipped = (
            "-32009" in message
            or "skipped" in message.lower()
            or "long-term" in message.lower()
        )
        return {
            "slot": slot,
            "ok": False,
            "skipped": skipped,
            "http": code,
            "error": message,
            "bytes": len(raw),
            "seconds": elapsed,
        }
    result = data.get("result") or {}
    return {
        "slot": slot,
        "ok": True,
        "http": code,
        "bytes": len(raw),
        "seconds": elapsed,
        "txs": len(result.get("transactions") or []),
        "block_time": result.get("blockTime"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keys-file", default=str(DEFAULT_ENV))
    parser.add_argument("--key", default="", help="tester une seule cle")
    parser.add_argument("--slot-start", type=int, default=300_240_000)
    parser.add_argument("--slots", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--rps-per-key", type=float, default=9.0)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--project-fleet", type=int, default=12)
    parser.add_argument("--check", action="store_true", help="lister les cles")
    args = parser.parse_args()

    keys = [args.key] if args.key else load_keys(args.keys_file)
    if not keys:
        raise SystemExit(
            f"Aucune cle dans {args.keys_file}. "
            "Colle les cles puis relance."
        )

    print(f"cles trouvees : {len(keys)}")
    for index, key in enumerate(keys, 1):
        print(f"  {index:02d}  {mask(key)}")
    coverage = len(keys) * CREDITS_MONTH / TOTAL_BLOCKS
    print(f"couverture credits (1 credit/bloc) : {coverage:.1%}")
    print(f"couverture credits (10 credits/bloc): {coverage / 10:.1%}")
    if args.check:
        return

    limiters = [RateLimiter(args.rps_per_key) for _ in keys]
    urls = [key_url(key) for key in keys]
    headers_out: dict[str, str] = {}
    slots = list(range(args.slot_start, args.slot_start + args.slots))

    def work(index: int) -> dict:
        slot = slots[index]
        limiter = limiters[index % len(limiters)]
        limiter.wait()
        url = urls[index % len(urls)]
        return get_block(url, slot, args.timeout, headers_out)

    started = time.time()
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futures = [pool.submit(work, index) for index in range(len(slots))]
        for done, future in enumerate(as_completed(futures), 1):
            results.append(future.result())
            if done % 100 == 0 or done == len(slots):
                elapsed = time.time() - started
                print(f"{done}/{len(slots)} {done / elapsed:.2f} blocs/s", flush=True)
    elapsed = time.time() - started

    ok = [r for r in results if r.get("ok")]
    skipped = [r for r in results if r.get("skipped")]
    failed = [r for r in results if not r.get("ok") and not r.get("skipped")]
    total_bytes = sum(int(r.get("bytes") or 0) for r in results)
    ok_bytes = sum(int(r.get("bytes") or 0) for r in ok)
    latencies = [float(r["seconds"]) for r in ok]

    blocks_per_s = len(ok) / elapsed if elapsed else 0.0
    mb_per_s = total_bytes / elapsed / 1_000_000 if elapsed else 0.0
    avg_mb = ok_bytes / len(ok) / 1_000_000 if ok else 0.0
    fleet = max(1, args.project_fleet)
    fleet_blocks_s = blocks_per_s * fleet
    project_hours = TOTAL_BLOCKS / fleet_blocks_s / 3600 if fleet_blocks_s else 0.0
    credits = len(ok) * 1  # 1 credit par getBlock (docs Helius)

    http_codes: dict[str, int] = {}
    for result in results:
        code = str(result.get("http"))
        http_codes[code] = http_codes.get(code, 0) + 1

    summary = {
        "keys": len(keys),
        "slots_requested": len(slots),
        "ok": len(ok),
        "skipped": len(skipped),
        "failed": len(failed),
        "http_codes": http_codes,
        "elapsed_s": round(elapsed, 2),
        "blocks_per_s_one_vps": round(blocks_per_s, 3),
        "mb_per_s_one_vps": round(mb_per_s, 3),
        "avg_block_mb": round(avg_mb, 3),
        "latency_p50_s": round(statistics.median(latencies), 3) if latencies else None,
        "latency_p95_s": (
            round(sorted(latencies)[int(len(latencies) * 0.95)], 3) if latencies else None
        ),
        "credits_used_this_test_hypothesis_1x": credits,
        "credits_if_10x": credits * 10,
        "fleet_vps": fleet,
        "fleet_blocks_per_s": round(fleet_blocks_s, 2),
        "projected_hours_all_70_epochs": round(project_hours, 1),
        "projected_days_all_70_epochs": round(project_hours / 24, 1),
        "credits_needed_all_70_epochs_1x": TOTAL_BLOCKS,
        "keys_needed_all_70_epochs_1x": -(-TOTAL_BLOCKS // CREDITS_MONTH),
        "credits_needed_all_70_epochs_10x": TOTAL_BLOCKS * 10,
        "keys_needed_all_70_epochs_10x": -(-TOTAL_BLOCKS * 10 // CREDITS_MONTH),
    }
    if headers_out:
        summary["credit_headers"] = headers_out
    if failed:
        summary["first_errors"] = [str(r.get("error"))[:200] for r in failed[:5]]

    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
