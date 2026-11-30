#!/usr/bin/env python3
"""Aggregate global scan progress from the 12 workers into a JSON file."""

from __future__ import annotations

import datetime as dt
import json
import pathlib
import re
import subprocess

IPS = [
    "46.224.5.23",
    "116.202.98.247",
    "116.202.103.253",
    "46.224.69.97",
    "46.224.77.41",
    "5.75.229.215",
    "5.75.243.68",
    "91.99.87.77",
    "91.99.80.211",
    "167.233.238.252",
    "2.28.30.117",
    "142.132.226.121",
]
TOTAL_EPOCHS = 69
SLOTS_PER_EPOCH = 432_000
TOTAL_SLOTS = TOTAL_EPOCHS * SLOTS_PER_EPOCH
HOURLY_EUR = 0.01056
OUT = pathlib.Path("/data/meteora/final/global_progress.json")
STATUS = pathlib.Path("/data/meteora/final/global_status")
START = pathlib.Path("/data/meteora/final/global_start.txt")
CACHE = pathlib.Path("/data/meteora/final/global_progress_cache.json")

LINE = re.compile(
    r"^(\d+)/432000 slots.*?events=(\d+).*?errors=(\d+).*?([0-9.]+) slots/s"
)


def ssh(ip: str, command: str, timeout: int = 20) -> str:
    try:
        result = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                f"ConnectTimeout={timeout}",
                "-i",
                str(pathlib.Path.home() / ".ssh/meteora_vps"),
                f"root@{ip}",
                command,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 5,
        )
        return result.stdout.strip()
    except Exception:  # noqa: BLE001
        return ""


def done_epochs() -> int:
    count = 0
    for path in STATUS.glob("status-*.json"):
        try:
            data = json.loads(path.read_text())
        except (OSError, ValueError):
            continue
        for item in (data.get("epochs") or {}).values():
            if item.get("status") == "done":
                count += 1
    return count


def main() -> None:
    if not START.exists():
        START.write_text(dt.datetime.now(dt.timezone.utc).isoformat())
    started = dt.datetime.fromisoformat(START.read_text())
    now = dt.datetime.now(dt.timezone.utc)
    elapsed_h = max(0.001, (now - started).total_seconds() / 3600)

    try:
        cache = json.loads(CACHE.read_text())
    except (OSError, ValueError):
        cache = {}
    new_cache = {}
    workers = []
    current_slots = 0
    current_rate = 0.0
    errors = 0
    total_completed = 0
    for ip in IPS:
        remote = (
            "systemctl is-active meteora-global; "
            "tail -1 /data/meteora/global/worker.log; "
            "python3 -c \"import glob,json;"
            "print(sum(1 for p in glob.glob('/data/meteora/global/events/epoch-*/summary.json') "
            "if json.load(open(p)).get('slots')==432000 and json.load(open(p)).get('errors')==0))\""
        )
        text = ssh(ip, remote)
        lines = text.splitlines()
        previous = cache.get(ip) or {}
        fail_count = int(previous.get("fail_count") or 0)
        completed_remote = int(previous.get("completed") or 0)
        if len(lines) >= 2 and lines[-1].strip().isdigit():
            completed_remote = int(lines[-1].strip())
            last = lines[-2] if len(lines) >= 3 else ""
        else:
            last = lines[-1] if len(lines) > 1 else ""
        service_active = bool(len(lines) > 1 and lines[0].strip() == "active")
        match = LINE.search(last)
        if not lines:
            # SSH failed: keep the last known values; OFFLINE only after 2 misses.
            fail_count += 1
            slots = int(previous.get("current_slots") or 0)
            events = int(previous.get("current_events") or 0)
            errs = int(previous.get("current_errors") or 0)
            rate = float(previous.get("current_slots_per_s") or 0.0)
            active = fail_count < 2
            stale = True
        else:
            fail_count = 0
            active = service_active
            stale = not (service_active and match)
            if match:
                slots = int(match.group(1))
                events = int(match.group(2))
                errs = int(match.group(3))
                rate = float(match.group(4))
            else:
                slots = int(previous.get("current_slots") or 0)
                events = int(previous.get("current_events") or 0)
                errs = int(previous.get("current_errors") or 0)
                rate = float(previous.get("current_slots_per_s") or 0.0)
        new_cache[ip] = {
            "current_slots": slots,
            "current_events": events,
            "current_errors": errs,
            "current_slots_per_s": rate,
            "fail_count": fail_count,
            "completed": completed_remote,
        }
        current_slots += slots
        current_rate += rate
        errors += errs
        total_completed += completed_remote
        workers.append(
            {
                "ip": ip,
                "active": active,
                "stale": stale,
                "current_slots": slots,
                "current_events": events,
                "current_errors": errs,
                "current_slots_per_s": rate,
                "last": last,
            }
        )
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(new_cache, indent=2))

    completed = total_completed if total_completed else done_epochs()
    scanned = min(TOTAL_SLOTS, completed * SLOTS_PER_EPOCH + current_slots)
    remaining = max(0, TOTAL_SLOTS - scanned)
    eta_h = remaining / current_rate / 3600 if current_rate > 0 else None
    projected_cost = HOURLY_EUR * len(IPS) * (elapsed_h + (eta_h or 0))
    payload = {
        "updated_at": now.isoformat(),
        "started_at": started.isoformat(),
        "elapsed_hours": round(elapsed_h, 2),
        "workers_total": len(IPS),
        "workers_active": sum(1 for item in workers if item["active"]),
        "epochs_done": completed,
        "epochs_total": TOTAL_EPOCHS,
        "slots_scanned": scanned,
        "slots_total": TOTAL_SLOTS,
        "percent": round(scanned / TOTAL_SLOTS * 100, 4),
        "aggregate_slots_per_s": round(current_rate, 2),
        "errors": errors,
        "eta_hours": round(eta_h, 1) if eta_h is not None else None,
        "projected_cost_eur": round(projected_cost, 2),
        "workers": workers,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_name(OUT.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(OUT)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
