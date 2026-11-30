#!/usr/bin/env python3
"""Fetch real signatures for the 4,000-pool manifest (Helius gtfa, free key).

One pool at a time, resumable, with a hard credit budget.
Outputs:
  /data/meteora/final/global_signatures/<pool>/signatures.jsonl
  /data/meteora/final/global_signatures/index.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
OUT = pathlib.Path("/data/meteora/final/global_signatures")
INDEX = OUT / "index.json"
LOG = OUT / "fetch.log"
WINDOW_START = dt.date(2024, 11, 1)
WINDOW_END = dt.date(2025, 3, 31)


def load_index() -> dict:
    if INDEX.exists():
        try:
            return json.loads(INDEX.read_text())
        except ValueError:
            return {}
    return {}


def save_index(index: dict) -> None:
    INDEX.parent.mkdir(parents=True, exist_ok=True)
    INDEX.write_text(json.dumps(index, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit-pools", type=int, default=0)
    parser.add_argument("--max-credits", type=int, default=850_000)
    parser.add_argument("--rps", type=float, default=10.0)
    args = parser.parse_args()

    manifest = json.loads(
        (ROOT / "runs/data_2025/pool_manifest_4000.json").read_text()
    )["pools"]
    manifest.sort(key=lambda item: int(item.get("manifest_rank") or 999999))
    OUT.mkdir(parents=True, exist_ok=True)
    index = load_index()
    credits = sum(int(item.get("credits") or 0) for item in index.values())
    done = 0
    started = time.time()

    for pool in manifest:
        if args.limit_pools and done >= args.limit_pools:
            break
        address = pool["pool"]
        if address in index and index[address].get("status") == "done":
            continue
        created = (pool.get("created_utc") or "")[:10]
        if not created:
            continue
        created_date = dt.date.fromisoformat(created)
        if created_date > WINDOW_END:
            index[address] = {
                "status": "outside_window",
                "pool": address,
                "created": created,
                "credits": 0,
            }
            save_index(index)
            continue
        start = max(WINDOW_START, created_date).isoformat()
        end = (WINDOW_END + dt.timedelta(days=1)).isoformat()
        out = OUT / address
        out.mkdir(parents=True, exist_ok=True)
        summary_path = out / "summary.json"
        if summary_path.exists():
            data = json.loads(summary_path.read_text())
            index[address] = {
                "status": "done",
                "pool": address,
                "name": pool.get("name"),
                "created": created,
                "start": start,
                "signatures": int(data.get("signatures") or 0),
                "pages": int(data.get("pages") or 0),
                "credits": int(data.get("credits_estimate") or 0),
                "elapsed_s": data.get("elapsed_s"),
            }
            credits += index[address]["credits"]
            save_index(index)
            continue
        if credits >= args.max_credits:
            print(f"STOP credits {credits} >= {args.max_credits}", flush=True)
            break

        command = [
            sys.executable,
            str(ROOT / "scripts/pilot_helius_gtfa.py"),
            "--pool",
            address,
            "--start",
            f"{start}T00:00:00Z",
            "--end",
            f"{end}T00:00:00Z",
            "--out",
            str(out),
            "--rps",
            str(args.rps),
        ]
        print(
            f"[{pool.get('manifest_rank')}] {address} {start}->{end}",
            flush=True,
        )
        with LOG.open("a") as handle:
            handle.write("\n$ " + " ".join(command) + "\n")
            handle.flush()
            code = subprocess.run(
                command, stdout=handle, stderr=subprocess.STDOUT
            ).returncode
            handle.write(f"\n[exit {code}]\n")
            handle.flush()
        if code != 0:
            index[address] = {
                "status": "error",
                "pool": address,
                "name": pool.get("name"),
                "created": created,
                "error": f"exit {code}",
                "credits": 0,
            }
            save_index(index)
            continue
        data = json.loads(summary_path.read_text())
        index[address] = {
            "status": "done",
            "pool": address,
            "name": pool.get("name"),
            "created": created,
            "start": start,
            "signatures": int(data.get("signatures") or 0),
            "pages": int(data.get("pages") or 0),
            "credits": int(data.get("credits_estimate") or 0),
            "elapsed_s": data.get("elapsed_s"),
        }
        credits += index[address]["credits"]
        save_index(index)
        done += 1
        print(
            f"  sigs={index[address]['signatures']} credits={credits}",
            flush=True,
        )

    print(
        json.dumps(
            {
                "pools_done": len(index),
                "credits": credits,
                "elapsed_s": round(time.time() - started, 1),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
