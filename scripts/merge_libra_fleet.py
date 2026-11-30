#!/usr/bin/env python3
"""Merge LIBRA production days + fleet epoch shards into one clean dataset."""

from __future__ import annotations

import json
import pathlib
import shutil

ROOT = pathlib.Path("/data/meteora/final")
PROD = ROOT / "libra_prod_exact" / "events"
FLEET = ROOT / "libra_fleet"
SHARDS = FLEET / "shards"
FEVENTS = FLEET / "events"
OUT = ROOT / "libra_complete"
DAYS = [(f"2025-02-{d:02d}" if d <= 28 else None) for d in range(14, 29)]
# Build the full date range explicitly.
import datetime as dt

start = dt.date(2025, 2, 14)
end = dt.date(2025, 3, 31)
days = [(start + dt.timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]


def read_summary(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


OUT.mkdir(parents=True, exist_ok=True)
master = {"pool": "13jW1a4xRjpG8Fx9HsBuHzCkBRThsFgzGoThc5LbmjUD", "days": {}}
errors: list[str] = []
fleet_used: dict[str, list[int]] = {}

for day in days:
    out_dir = OUT / "events" / day
    out_dir.mkdir(parents=True, exist_ok=True)
    prod_file = PROD / day / "events.jsonl"
    if prod_file.exists():
        shutil.copyfile(prod_file, out_dir / "events.jsonl")
        summary = read_summary(PROD / day / "summary.json")
        summary.setdefault("source", "production")
        master["days"][day] = summary
        continue

    epoch_dirs = sorted(FLEET.glob(f"events/*/{day}"))
    if not epoch_dirs:
        # Day without signatures: valid empty day.
        (out_dir / "events.jsonl").write_text("")
        shard_days = list(SHARDS.glob(f"*/{day}.jsonl"))
        targets = 0
        slots = 0
        for shard in shard_days:
            targets += sum(1 for _ in shard.open())
            slots += len({json.loads(line)["slot"] for line in shard.open()})
        summary = {
            "slots": slots,
            "target_signatures": targets,
            "matched_transactions": 0,
            "events": 0,
            "errors": 0,
            "source": "fleet-empty",
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        master["days"][day] = summary
        continue

    merged: list[dict] = []
    total_slots = 0
    total_targets = 0
    total_matched = 0
    total_events = 0
    total_errors = 0
    epochs = []
    for epoch_dir in epoch_dirs:
        epoch = int(epoch_dir.parent.name)
        data = read_summary(epoch_dir / "summary.json")
        if not data:
            errors.append(f"{day} epoch {epoch}: summary absent")
            continue
        epochs.append(epoch)
        total_slots += int(data.get("slots") or 0)
        total_targets += int(data.get("target_signatures") or 0)
        total_matched += int(data.get("matched_transactions") or 0)
        total_events += int(data.get("events") or 0)
        total_errors += int(data.get("errors") or 0)
        with (epoch_dir / "events.jsonl").open() as handle:
            for line in handle:
                line = line.strip()
                if line:
                    merged.append(json.loads(line))
    merged.sort(key=lambda item: (int(item.get("slot") or 0), str(item.get("signature") or "")))
    with (out_dir / "events.jsonl").open("w") as handle:
        for item in merged:
            handle.write(json.dumps(item, separators=(",", ":"), default=str) + "\n")
    summary = {
        "slots": total_slots,
        "target_signatures": total_targets,
        "matched_transactions": total_matched,
        "events": total_events,
        "errors": total_errors,
        "epochs": epochs,
        "source": "fleet",
        "events_written": len(merged),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    master["days"][day] = summary
    fleet_used[day] = epochs
    if total_matched != total_targets or total_errors:
        errors.append(
            f"{day}: matched={total_matched}/{total_targets} errors={total_errors}"
        )

master["errors"] = errors
master["generated_at"] = dt.datetime.now(dt.timezone.utc).isoformat()
(OUT / "summary.json").write_text(json.dumps(master, indent=2))

print("days", len(master["days"]), "errors", len(errors))
print("total_events", sum(int(d.get("events") or 0) for d in master["days"].values()))
print("total_targets", sum(int(d.get("target_signatures") or 0) for d in master["days"].values()))
print("total_matched", sum(int(d.get("matched_transactions") or 0) for d in master["days"].values()))
print("fleet_days", len(fleet_used))
for err in errors:
    print("ERROR", err)
