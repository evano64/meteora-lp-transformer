#!/usr/bin/env python3
"""Fetch all Meteora DLMM pools from the public API.

The API returns ~137k pools in 2026. We only need the metadata and the
current/cumulative metrics to build a first candidate manifest. Historical
activity for the Nov 2024 - Mar 2025 window will be added later from SQD,
BigQuery or the archive signatures.

Output:
  runs/data_2025/meteora_api/page_0001.json ...
  runs/data_2025/meteora_api/meteora_all_pools.jsonl
  runs/data_2025/meteora_api/summary.json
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
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any

API = "https://dlmm.datapi.meteora.ag/pools"
OUT = pathlib.Path("runs/data_2025/meteora_api")
USER_AGENT = "meteora-lp-dataset/1.0"


def utc_iso(ms: Any) -> str | None:
    try:
        value = int(ms)
    except (TypeError, ValueError):
        return None
    return dt.datetime.fromtimestamp(value / 1000, tz=dt.timezone.utc).isoformat()


def fetch_page(page: int, page_size: int, retries: int = 8) -> dict[str, Any]:
    url = f"{API}?page={page}&page_size={page_size}&sort_by=tvl:desc"
    last: Exception | None = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=120) as response:
                data = json.loads(response.read())
            if not isinstance(data, dict) or "data" not in data:
                raise ValueError(f"page {page}: reponse inattendue")
            return data
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code in (429, 500, 502, 503, 504, 529):
                time.sleep(min(30, 1.5 * (attempt + 1)))
                continue
            raise
        except Exception as exc:  # noqa: BLE001 - retry network errors
            last = exc
            time.sleep(min(30, 1.5 * (attempt + 1)))
    raise RuntimeError(f"page {page} echouee: {last}")


def normalize(row: dict[str, Any]) -> dict[str, Any]:
    tx = row.get("token_x") or {}
    ty = row.get("token_y") or {}
    config = row.get("pool_config") or {}
    volume = row.get("volume") or {}
    fees = row.get("fees") or {}
    cumulative = row.get("cumulative_metrics") or {}
    return {
        "pool": row.get("address"),
        "name": row.get("name"),
        "token_x": tx.get("address"),
        "token_x_symbol": tx.get("symbol"),
        "token_x_name": tx.get("name"),
        "token_x_verified": tx.get("is_verified"),
        "token_y": ty.get("address"),
        "token_y_symbol": ty.get("symbol"),
        "token_y_name": ty.get("name"),
        "token_y_verified": ty.get("is_verified"),
        "bin_step": config.get("bin_step"),
        "base_fee_pct": config.get("base_fee_pct"),
        "created_at_ms": row.get("created_at"),
        "created_utc": utc_iso(row.get("created_at")),
        "tvl": row.get("tvl"),
        "current_price": row.get("current_price"),
        "volume_24h": volume.get("24h"),
        "fees_24h": fees.get("24h"),
        "cumulative_volume": cumulative.get("volume"),
        "cumulative_fees": cumulative.get("fees"),
        "is_blacklisted": row.get("is_blacklisted"),
        "launchpad": row.get("launchpad"),
        "tags": row.get("tags") or [],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--page-size", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-pages", type=int, default=0)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    first = fetch_page(1, args.page_size)
    pages = int(first.get("pages") or 1)
    total = int(first.get("total") or 0)
    if args.max_pages:
        pages = min(pages, args.max_pages)
    print(f"API: total={total} pages={pages} page_size={args.page_size}", flush=True)

    page_path = args.out / "page_0001.json"
    page_path.write_text(json.dumps(first, ensure_ascii=False))
    rows: list[dict[str, Any]] = list(first.get("data") or [])

    def work(page: int) -> tuple[int, dict[str, Any]]:
        return page, fetch_page(page, args.page_size)

    if pages > 1:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futures = {pool.submit(work, page): page for page in range(2, pages + 1)}
            done = 1
            for future in as_completed(futures):
                page, data = future.result()
                (args.out / f"page_{page:04d}.json").write_text(
                    json.dumps(data, ensure_ascii=False)
                )
                rows.extend(data.get("data") or [])
                done += 1
                if done % 20 == 0 or done == pages:
                    print(f"  {done}/{pages} pages, {len(rows)} pools", flush=True)

    normalized = []
    seen: set[str] = set()
    for row in rows:
        item = normalize(row)
        pool = item.get("pool")
        if not pool or pool in seen:
            continue
        seen.add(pool)
        normalized.append(item)

    normalized.sort(key=lambda r: (r.get("tvl") or 0), reverse=True)
    jsonl = args.out / "meteora_all_pools.jsonl"
    with jsonl.open("w") as handle:
        for item in normalized:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")

    created = [r for r in normalized if r.get("created_utc")]
    before_window = [
        r for r in created if r["created_utc"] < "2025-04-01T00:00:00+00:00"
    ]
    summary = {
        "fetched_at_utc": dt.datetime.now(tz=dt.timezone.utc).isoformat(),
        "api_total": total,
        "pages": pages,
        "rows": len(normalized),
        "unique_pools": len(seen),
        "created_before_2025_04_01": len(before_window),
        "blacklisted": sum(1 for r in normalized if r.get("is_blacklisted")),
        "elapsed_s": round(time.time() - started, 1),
        "output": str(jsonl),
    }
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
