#!/usr/bin/env python3
"""Continuous pool backfill: one full day at a time.

For each day:
  1. fetch all signatures via Helius getTransactionsForAddress
  2. fetch blocks once and decode all target transactions
  3. mark the day complete in the progress DB

The dashboard follows `runs/data_2025/progress.sqlite` in real time.

Usage:
  export SOLANA_RPC_URL_FILE=~/.config/meteora/helius.env
  python scripts/run_pool_continuous.py \
      --pool 13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD \
      --start-day 2025-02-14 --end-day 2025-03-31 \
      --workers 16 \
      --out-root /data/meteora/final/libra_continuous
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import subprocess
import sys
import time
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import progress  # noqa: E402

ENV_FILE = pathlib.Path.home() / ".config/meteora/helius.env"


def load_env() -> dict[str, str]:
    env = os.environ.copy()
    if env.get("SOLANA_RPC_URL"):
        return env
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line.startswith("SOLANA_RPC_URL="):
                env["SOLANA_RPC_URL"] = line.split("=", 1)[1]
                return env
    raise SystemExit(
        "SOLANA_RPC_URL absent. Faire:\n"
        "  export SOLANA_RPC_URL_FILE=~/.config/meteora/helius.env"
    )


def day_range(start: dt.date, end: dt.date):
    current = start
    while current <= end:
        yield current
        current += dt.timedelta(days=1)


def run(cmd: list[str], *, env: dict[str, str], log_path: pathlib.Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a") as log:
        log.write("\n$ " + " ".join(cmd) + "\n")
        log.flush()
        process = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.write(f"\n[exit {process.returncode}]\n")
        log.flush()
        return process.returncode


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--start-day", default="")
    parser.add_argument("--end-day", default="2025-03-31")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument(
        "--progress-db",
        type=pathlib.Path,
        default=ROOT / "runs/data_2025/progress.sqlite",
    )
    parser.add_argument(
        "--out-root",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/final/libra_continuous"),
    )
    parser.add_argument("--max-days", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--rpc-pool", type=pathlib.Path, default=None)
    parser.add_argument("--ensure-indexes", action="store_true")
    parser.add_argument("--ensure-rpc-service", default="")
    args = parser.parse_args()

    env = load_env()
    db = progress.connect(args.progress_db)
    row = db.execute(
        "SELECT created_utc, days_total FROM pools WHERE pool=?", (args.pool,)
    ).fetchone()
    if row is None:
        raise SystemExit(f"pool absente du progress DB: {args.pool}")
    start_day = (
        dt.date.fromisoformat(args.start_day)
        if args.start_day
        else dt.date.fromisoformat((row["created_utc"] or "2024-11-01")[:10])
    )
    end_day = dt.date.fromisoformat(args.end_day)
    days = list(day_range(start_day, end_day))
    if args.max_days:
        days = days[: args.max_days]
    db.close()

    args.out_root.mkdir(parents=True, exist_ok=True)
    log_path = args.out_root / "run.log"
    print(
        f"continuous run pool={args.pool} days={len(days)} "
        f"({start_day} -> {end_day}) workers={args.workers}",
        flush=True,
    )

    for index, day in enumerate(days, 1):
        day_str = day.isoformat()
        next_day = (day + dt.timedelta(days=1)).isoformat()
        db = progress.connect(args.progress_db)
        existing = db.execute(
            "SELECT status FROM pool_days WHERE pool=? AND day=?",
            (args.pool, day_str),
        ).fetchone()
        db.close()
        if existing and existing["status"] == "complete":
            print(f"[{index}/{len(days)}] {day_str} deja complete, skip", flush=True)
            continue

        sig_out = args.out_root / "signatures" / day_str
        event_out = args.out_root / "events" / day_str
        print(f"[{index}/{len(days)}] {day_str} signatures -> {sig_out}", flush=True)
        sig_cmd = [
            sys.executable,
            str(ROOT / "scripts/pilot_helius_gtfa.py"),
            "--pool",
            args.pool,
            "--start",
            f"{day_str}T00:00:00Z",
            "--end",
            f"{next_day}T00:00:00Z",
            "--out",
            str(sig_out),
            "--progress-db",
            str(args.progress_db),
        ]
        for attempt in range(1, args.retries + 1):
            if run(sig_cmd, env=env, log_path=log_path) == 0:
                break
            print(f"  signatures failed ({attempt}/{args.retries})", flush=True)
            time.sleep(5)
        else:
            print(f"ABORT {day_str}: signatures", flush=True)
            raise SystemExit(1)

        sig_file = sig_out / "signatures.jsonl"
        if not sig_file.exists() or sig_file.stat().st_size == 0:
            print(f"ABORT {day_str}: aucune signature", flush=True)
            raise SystemExit(1)

        if args.ensure_indexes:
            ensure_cmd = [
                sys.executable,
                str(ROOT / "scripts/ensure_epoch_indexes.py"),
                "--signatures",
                str(sig_file),
            ]
            if args.ensure_rpc_service:
                ensure_cmd += ["--restart-service", args.ensure_rpc_service]
            print(
                f"[{index}/{len(days)}] {day_str} index epochs -> {sig_file}",
                flush=True,
            )
            for attempt in range(1, args.retries + 1):
                if run(ensure_cmd, env=env, log_path=log_path) == 0:
                    break
                print(
                    f"  index epochs failed ({attempt}/{args.retries})",
                    flush=True,
                )
                time.sleep(10)
            else:
                print(f"ABORT {day_str}: index epochs", flush=True)
                raise SystemExit(1)

        print(f"[{index}/{len(days)}] {day_str} blocks -> {event_out}", flush=True)
        block_cmd = [
            sys.executable,
            str(ROOT / "scripts/fetch_blocks_pilot.py"),
            "--signatures",
            str(sig_file),
            "--out",
            str(event_out),
            "--workers",
            str(args.workers),
            "--progress-db",
            str(args.progress_db),
            "--pool",
            args.pool,
            "--day",
            day_str,
            "--complete-day",
        ]
        if args.rpc_pool is not None:
            block_cmd += ["--rpc-pool", str(args.rpc_pool)]
        for attempt in range(1, args.retries + 1):
            if run(block_cmd, env=env, log_path=log_path) == 0:
                break
            print(f"  blocks failed ({attempt}/{args.retries})", flush=True)
            time.sleep(10)
        else:
            print(f"ABORT {day_str}: blocks", flush=True)
            raise SystemExit(1)

        db = progress.connect(args.progress_db)
        state = db.execute(
            "SELECT status, days_done, days_total FROM pools WHERE pool=?",
            (args.pool,),
        ).fetchone()
        db.close()
        print(
            f"[{index}/{len(days)}] {day_str} OK "
            f"pool_days={state['days_done']}/{state['days_total']}",
            flush=True,
        )

    print("continuous run termine", flush=True)


if __name__ == "__main__":
    main()
