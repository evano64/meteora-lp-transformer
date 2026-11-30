#!/usr/bin/env python3
"""Audit du quota Helius via l'Admin API (source officielle des crédits).

Lit les clés dans ``helius.env``, le mapping slot -> project_id dans
``helius_projects.json``, interroge

    GET https://admin-api.helius.xyz/v0/admin/projects/{id}/usage

puis compare le total restant au nombre de slots restants pour 69 / 68 / 67
epochs.  La clé 01 (compte d'origine) n'a pas de project_id connu : son solde
est une estimation configurable (``key01_remaining``).

Ecrit un JSON lisible par le dashboard dans ``/data/meteora/final/helius_quota.json``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import pathlib
import sys
import urllib.error
import urllib.request

DEFAULT_ENV = pathlib.Path.home() / ".config/meteora/helius.env"
DEFAULT_PROJECTS = pathlib.Path.home() / ".config/meteora/helius_projects.json"
DEFAULT_PROGRESS = pathlib.Path("/data/meteora/final/global_progress.json")
DEFAULT_OUT = pathlib.Path("/data/meteora/final/helius_quota.json")
ADMIN_URL = "https://admin-api.helius.xyz/v0/admin/projects/{pid}/usage"


def mask(key: str) -> str:
    if len(key) <= 12:
        return "***"
    return f"{key[:6]}…{key[-4:]}"


def load_env(path: pathlib.Path) -> dict[str, str]:
    slots: dict[str, str] = {}
    if not path.exists():
        return slots
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        value = value.strip().strip('"').strip("'")
        if not value:
            continue
        if name.startswith("HELIUS_KEY_"):
            slots[name[len("HELIUS_KEY_"):]] = value
        elif "api-key=" in value:
            slots.setdefault(f"{len(slots) + 1:02d}", value.split("api-key=", 1)[1].split("&", 1)[0])
    return slots


def admin_usage(key: str, project_id: str, timeout: float) -> dict:
    req = urllib.request.Request(ADMIN_URL.format(pid=project_id))
    req.add_header("X-Api-Key", key)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode())


def previous_values(path: pathlib.Path) -> dict[str, dict]:
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    return {str(k.get("slot")): k for k in data.get("keys", []) if k.get("slot") is not None}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env", type=pathlib.Path, default=DEFAULT_ENV)
    parser.add_argument("--projects", type=pathlib.Path, default=DEFAULT_PROJECTS)
    parser.add_argument("--progress", type=pathlib.Path, default=DEFAULT_PROGRESS)
    parser.add_argument("--out", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--epochs", type=int, default=69)
    parser.add_argument("--slots-per-epoch", type=int, default=432_000)
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--key01-remaining", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="sortie JSON uniquement")
    args = parser.parse_args()

    keys = load_env(args.env)
    try:
        projects = json.loads(args.projects.read_text())
    except (OSError, ValueError):
        projects = {}
    project_map = projects.get("projects") or {}
    key01_remaining = args.key01_remaining
    if key01_remaining is None:
        key01_remaining = int(projects.get("key01_remaining") or 990_000)

    previous = previous_values(args.out)
    rows: list[dict] = []
    known_remaining = 0
    for slot in sorted(keys, key=lambda s: int(s) if s.isdigit() else 0):
        key = keys[slot]
        meta = project_map.get(slot) or {}
        project = meta.get("project")
        project_id = meta.get("project_id")
        used = None
        remaining = None
        stale = False
        error = None
        if project_id:
            try:
                data = admin_usage(key, project_id, args.timeout)
                used = data.get("creditsUsed")
                remaining = data.get("creditsRemaining")
            except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, ValueError) as exc:
                error = str(exc)[:120]
                stale = True
        if remaining is None and slot == "01":
            remaining = key01_remaining
            used = 1_000_000 - remaining
        if remaining is None and slot in previous:
            remaining = previous[slot].get("remaining")
            used = previous[slot].get("used")
            stale = True
        if remaining is not None:
            known_remaining += int(remaining)
        rows.append(
            {
                "slot": slot,
                "masked": mask(key),
                "project": project,
                "used": used,
                "remaining": remaining,
                "stale": stale,
                "error": error,
            }
        )

    scanned = 0
    try:
        progress = json.loads(args.progress.read_text())
        scanned = int(progress.get("slots_scanned") or 0)
    except (OSError, ValueError):
        pass

    total_remaining = known_remaining
    margins: dict[str, int] = {}
    remaining_slots: dict[str, int] = {}
    for n in (args.epochs, args.epochs - 1, args.epochs - 2):
        need = max(0, n * args.slots_per_epoch - scanned)
        remaining_slots[str(n)] = need
        margins[str(n)] = int(total_remaining - need)

    payload = {
        "updated_at": dt.datetime.now(dt.timezone.utc).isoformat(),
        "keys": rows,
        "key_count": len(rows),
        "known_remaining": int(known_remaining),
        "key01_remaining": int(key01_remaining),
        "total_remaining": int(total_remaining),
        "scanned": scanned,
        "remaining_slots": remaining_slots,
        "margins": margins,
        "epochs": args.epochs,
        "slots_per_epoch": args.slots_per_epoch,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=1))
    if args.json:
        print(json.dumps(payload))
        return 0

    print(f"Helius quota @ {payload['updated_at']}")
    print(f"keys={len(rows)} known_remaining={known_remaining:,} total={total_remaining:,}")
    print(f"scanned={scanned:,}")
    for n in (args.epochs, args.epochs - 1, args.epochs - 2):
        print(f"  {n} epochs: need={remaining_slots[str(n)]:,} margin={margins[str(n)]:+,}")
    low = [r for r in rows if r["remaining"] is not None and r["remaining"] < 100_000]
    if low:
        print("low keys:")
        for r in sorted(low, key=lambda x: x["remaining"]):
            print(f"  slot {r['slot']} {r['project'] or '-':14s} rem={r['remaining']:>9,}")
    bad = [r for r in rows if r["stale"]]
    if bad:
        print(f"stale/error keys: {len(bad)} (dernières valeurs conservées)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
