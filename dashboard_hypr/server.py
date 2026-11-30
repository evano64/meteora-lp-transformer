#!/usr/bin/env python3
"""Hyprland-style telemetry dashboard for the Meteora dataset fleet.

Serves a single-page UI + a consolidated /api/status JSON built from the real
files on disk (no fake data):

  /data/meteora/final/global_progress.json
  /data/meteora/final/global_plan70.json
  /data/meteora/final/global_status/status-*.json
  /data/meteora/final/global_events/epoch-*/SYNCED
  /data/meteora/final/helius_schedule.json
  ~/.config/meteora/helius.env
"""
from __future__ import annotations

import json
import os
import pathlib
import re
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

ROOT = pathlib.Path(__file__).resolve().parent
STATIC = ROOT / "static"
FINAL = pathlib.Path("/data/meteora/final")
PROGRESS = FINAL / "global_progress.json"
PLAN = FINAL / "global_plan69.json"
STATUS = FINAL / "global_status"
EVENTS = FINAL / "global_events"
SCHEDULE = FINAL / "helius_schedule.json"
QUOTA = FINAL / "helius_quota.json"
ENV = pathlib.Path.home() / ".config/meteora/helius.env"
HISTORY = pathlib.Path("/tmp/opencode/dashboard_history.json")
MAXFILE = pathlib.Path("/tmp/opencode/dashboard_max.json")

EPOCH_SLOTS = 432_000
START_TS = 1_731_094_306  # 2024-11-08T19:31:46Z
CACHE: dict[str, tuple[float, object]] = {}
LOCK = threading.Lock()


def read_json(path: pathlib.Path, default):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def cached(key: str, ttl: float, fn):
    now = time.time()
    with LOCK:
        hit = CACHE.get(key)
        if hit and now - hit[0] < ttl:
            return hit[1]
    value = fn()
    with LOCK:
        CACHE[key] = (time.time(), value)
    return value


def dir_size_gb(path: pathlib.Path) -> float:
    if not path.exists():
        return 0.0
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return round(total / 1e9, 2)


def load_keys() -> list[str]:
    keys: list[str] = []
    try:
        for raw in ENV.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                line = line.split("=", 1)[1].strip()
            line = line.strip().strip('"').strip("'")
            if not line or line.startswith("http") or "/" in line:
                continue
            keys.append(line)
    except OSError:
        pass
    return keys


def mask(key: str) -> str:
    return f"{key[:6]}…{key[-4:]}" if len(key) > 12 else "***"


def append_history(sample: dict) -> list[dict]:
    history = read_json(HISTORY, [])
    if not isinstance(history, list):
        history = []
    if not history or time.time() - float(history[-1].get("t", 0)) > 25:
        history.append(sample)
        history = history[-240:]
        try:
            HISTORY.write_text(json.dumps(history))
        except OSError:
            pass
    return history


def build_status() -> dict:
    progress = read_json(PROGRESS, {})
    plan = read_json(PLAN, {})
    schedule = read_json(SCHEDULE, {})
    quota = read_json(QUOTA, {})

    workers_plan = {w.get("ip"): w for w in plan.get("workers", [])}
    progress_workers = {w.get("ip"): w for w in progress.get("workers", [])}

    status_by_ip: dict[str, dict] = {}
    if STATUS.exists():
        for path in STATUS.glob("status-*.json"):
            data = read_json(path, {})
            if data.get("ip"):
                status_by_ip[data["ip"]] = data

    synced = set()
    if EVENTS.exists():
        for path in EVENTS.glob("epoch-*"):
            if (path / "SYNCED").exists():
                try:
                    synced.add(int(path.name.split("-")[1]))
                except (IndexError, ValueError):
                    pass

    epoch_start = int(schedule.get("epoch_start") or 695)
    epoch_end = int(schedule.get("epoch_end") or 763)
    workers = []
    epoch_states: dict[int, dict] = {}
    for ip, wp in workers_plan.items():
        idx = int(wp.get("index", 0))
        pp = progress_workers.get(ip, {})
        st = status_by_ip.get(ip, {})
        epochs = [int(e) for e in wp.get("epochs", [])]
        status_epochs = st.get("epochs") or {}
        current = None
        for e in epochs:
            if not (epoch_start <= e <= epoch_end):
                continue
            entry = status_epochs.get(str(e)) or {}
            if entry.get("status") == "running":
                current = e
                break
        if current is None:
            for e in epochs:
                if e not in synced and (status_epochs.get(str(e)) or {}).get("status") != "done":
                    current = e
                    break
        last = str(pp.get("last") or "")
        current_slots = int(pp.get("current_slots") or 0)
        workers.append(
            {
                "index": idx,
                "ip": ip,
                "active": bool(pp.get("active")),
                "stale": bool(pp.get("stale")),
                "slots": current_slots,
                "slots_per_s": round(float(pp.get("current_slots_per_s") or 0), 2),
                "events": int(pp.get("current_events") or 0),
                "errors": int(pp.get("current_errors") or 0),
                "epoch": current,
                "epoch_progress": round(current_slots / EPOCH_SLOTS, 4),
                "epochs": epochs,
                "last": last,
                "status_epochs": status_epochs,
            }
        )
        for e in epochs:
            if not (epoch_start <= e <= epoch_end):
                continue
            entry = status_epochs.get(str(e)) or {}
            state = "pending"
            if e in synced:
                state = "synced"
            elif entry.get("status") == "running":
                state = "running"
            elif entry.get("status") == "done":
                state = "done"
            elif entry.get("status") == "error":
                state = "error"
            epoch_states[e] = {"epoch": e, "worker": idx, "ip": ip, "status": state}

    workers.sort(key=lambda w: w["index"])
    epochs_sorted = [epoch_states[e] for e in sorted(epoch_states)]

    keys = load_keys()
    usage = schedule.get("usage") or {}
    quota_by_slot = {str(q.get("slot")): q for q in quota.get("keys", [])}
    key_cards = []
    for i, k in enumerate(keys, 1):
        slot = f"{i:02d}"
        q = quota_by_slot.get(slot, {})
        key_cards.append(
            {
                "masked": mask(k),
                "usage": int(usage.get(k, 0)),
                "slot": slot,
                "used": q.get("used"),
                "remaining": q.get("remaining"),
                "project": q.get("project"),
                "stale": bool(q.get("stale")),
            }
        )

    now = time.time()
    updated = progress.get("updated_at")
    age = None
    if updated:
        try:
            age = round(now - time.mktime(time.strptime(updated[:19], "%Y-%m-%dT%H:%M:%S")) + time.timezone, 1)
        except ValueError:
            age = None

    totals = {
        "percent": round(float(progress.get("percent") or 0), 3),
        "slots_scanned": int(progress.get("slots_scanned") or 0),
        "slots_total": int(progress.get("slots_total") or 29_808_000),
        "events": 0,
        "errors": int(progress.get("errors") or 0),
        "eta_hours": round(float(progress.get("eta_hours") or 0), 1),
        "slots_per_s": round(float(progress.get("aggregate_slots_per_s") or 0), 1),
        "workers_active": int(progress.get("workers_active") or 0),
        "workers_total": len(workers),
        "keys": len(key_cards),
        "quota_remaining": quota.get("total_remaining"),
        "quota_margin": (quota.get("margins") or {}).get("69"),
        "quota_margin_68": (quota.get("margins") or {}).get("68"),
        "quota_updated": quota.get("updated_at"),
        "epochs_done": int(progress.get("epochs_done") or 0),
        "epochs_total": int(progress.get("epochs_total") or 69),
        "synced_epochs": len(synced),
        "synced_gb": cached("synced_gb", 300, lambda: dir_size_gb(EVENTS)),
        "age_s": age,
        "cost_eur": round(float(progress.get("projected_cost_eur") or 0), 2),
    }
    cur_slots = sum(int(w["slots"]) for w in workers)
    cur_events = sum(int(w["events"]) for w in workers)
    event_rate = cur_events / cur_slots if cur_slots else 0.0
    totals["events"] = int(totals["slots_scanned"] * event_rate)
    totals["event_rate"] = round(event_rate, 3)
    active_workers = [w for w in workers if w["active"]]
    totals["avg_epoch_progress"] = round(
        sum(float(w["epoch_progress"]) for w in active_workers) / max(1, len(active_workers)), 4
    )
    maxdata = read_json(MAXFILE, {})
    max_slots = max(int(maxdata.get("max_slots", 0)), totals["slots_scanned"])
    max_events = max(int(maxdata.get("max_events", 0)), totals["events"])
    max_pct = max(float(maxdata.get("max_pct", 0)), totals["percent"])
    try:
        MAXFILE.write_text(json.dumps({"max_slots": max_slots, "max_events": max_events, "max_pct": max_pct}))
    except OSError:
        pass
    totals["max_slots"] = max_slots
    totals["max_events"] = max_events
    totals["max_pct"] = max_pct

    sample = {
        "t": now,
        "slots_per_s": totals["slots_per_s"],
        "slots": totals["slots_scanned"],
        "percent": totals["percent"],
    }
    history = append_history(sample)

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "totals": totals,
        "workers": workers,
        "epochs": epochs_sorted,
        "keys": key_cards,
        "history": history[-120:],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "MeteoraHypr/1.0"

    def log_message(self, *_args):  # silence
        pass

    def _send(self, status: int, body: bytes, content_type: str, cache: str = "no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        try:
            self.wfile.write(body)
        except BrokenPipeError:
            pass

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/api/status", "/api/status/"):
            try:
                payload = json.dumps(build_status(), separators=(",", ":"))
                self._send(200, payload.encode(), "application/json")
            except Exception as exc:  # noqa: BLE001
                self._send(500, json.dumps({"error": str(exc)}).encode(), "application/json")
            return
        if path in ("/", "/index.html"):
            path = "/index.html"
        target = (STATIC / path.lstrip("/")).resolve()
        if not str(target).startswith(str(STATIC.resolve())) or not target.exists():
            self._send(404, b"not found", "text/plain")
            return
        mime = {
            ".html": "text/html; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".js": "application/javascript; charset=utf-8",
            ".svg": "image/svg+xml",
            ".png": "image/png",
            ".woff2": "font/woff2",
        }.get(target.suffix, "application/octet-stream")
        cache = "no-store" if target.suffix in {".html", ".js", ".css"} else "public, max-age=3600"
        self._send(200, target.read_bytes(), mime, cache)


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()
    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"dashboard on http://{args.host}:{args.port}", flush=True)
    httpd.serve_forever()


if __name__ == "__main__":
    main()
