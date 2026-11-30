#!/usr/bin/env python3
"""Fleet watchdog: recover stuck Meteora scan VPS.

Every run, for each VPS:
  - SSH `systemctl is-active meteora-global`
  - if SSH fails twice in a row and the server is running -> reboot via Hetzner API
  - if SSH works but the service is inactive -> start it
  - if SSH works and active -> reset the failure counter

State: /tmp/opencode/fleet_watchdog.json
Log:   /tmp/opencode/fleet_watchdog.log
"""
from __future__ import annotations

import json
import pathlib
import re
import subprocess
import time
import urllib.request
import datetime as dt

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
STATE = pathlib.Path("/tmp/opencode/fleet_watchdog.json")
LOG = pathlib.Path("/tmp/opencode/fleet_watchdog.log")
KEY = pathlib.Path.home() / ".ssh/meteora_vps"
HETZNER = pathlib.Path.home() / ".config/meteora/hetzner.env"
REBOOT_AFTER = 3


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(line + "\n")


def ssh(ip: str, command: str, timeout: int = 20) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            [
                "ssh",
                "-o", "BatchMode=yes",
                "-o", f"ConnectTimeout={timeout}",
                "-o", "ServerAliveInterval=5",
                "-i", str(KEY),
                f"root@{ip}",
                command,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 8,
        )
        if result.returncode == 255:
            return False, ""
        return True, result.stdout.strip()
    except Exception:  # noqa: BLE001
        return False, ""


def hetzner_servers() -> dict[str, dict]:
    try:
        token = re.search(r"[A-Za-z0-9]{40,}", HETZNER.read_text()).group(0)
    except (OSError, AttributeError):
        return {}
    request = urllib.request.Request("https://api.hetzner.cloud/v1/servers?per_page=50")
    request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read())
    except Exception:  # noqa: BLE001
        return {}
    out = {}
    for server in data.get("servers", []):
        ip = (server.get("public_net") or {}).get("ipv4", {}).get("ip", "")
        if ip:
            out[ip] = {"id": server["id"], "name": server["name"], "status": server["status"]}
    return out


def network_mbps(server_id: int, token: str, minutes: int = 5) -> float:
    end = dt.datetime.now(dt.timezone.utc)
    start = end - dt.timedelta(minutes=minutes)
    url = (
        f"https://api.hetzner.cloud/v1/servers/{server_id}/metrics?type=network"
        f"&start={start.strftime('%Y-%m-%dT%H:%M:%SZ')}"
        f"&end={end.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    )
    request = urllib.request.Request(url)
    request.add_header("Authorization", "Bearer " + token)
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            data = json.loads(response.read())
    except Exception:  # noqa: BLE001
        return -1.0
    for key, series in (data.get("metrics", {}).get("time_series") or {}).items():
        if "bandwidth.in" in key:
            values = [float(v[1]) for v in series.get("values", []) if v[1] is not None]
            if values:
                return max(values) / 1e6
    return 0.0


def reboot(server_id: int, token: str) -> bool:
    request = urllib.request.Request(
        f"https://api.hetzner.cloud/v1/servers/{server_id}/actions/reset",
        data=b"",
        method="POST",
    )
    request.add_header("Authorization", "Bearer " + token)
    request.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status in (200, 201)
    except Exception:  # noqa: BLE001
        return False


def main() -> None:
    try:
        token = re.search(r"[A-Za-z0-9]{40,}", HETZNER.read_text()).group(0)
    except (OSError, AttributeError):
        log("ERROR: token Hetzner introuvable")
        return
    try:
        state = json.loads(STATE.read_text())
    except (OSError, ValueError):
        state = {}
    servers = hetzner_servers()
    for ip in IPS:
        ok, output = ssh(ip, "systemctl is-active meteora-global")
        service = output.splitlines()[-1].strip() if output else ""
        if ok:
            state[ip] = 0
            if service != "active":
                log(f"{ip} service={service} -> start")
                ssh(ip, "systemctl start meteora-global")
            continue
        state[ip] = int(state.get(ip) or 0) + 1
        server = servers.get(ip) or {}
        log(f"{ip} SSH FAIL #{state[ip]} (hetzner={server.get('status', '?')})")
        if state[ip] >= REBOOT_AFTER and server.get("status") == "running":
            mbps = network_mbps(int(server["id"]), token)
            if mbps > 1.0:
                log(f"{ip} SSH FAIL #{state[ip]} but network={mbps:.1f} MB/s -> scan active, no reboot")
                state[ip] = 0
                continue
            if reboot(int(server["id"]), token):
                log(f"{ip} HARD RESET requested (server {server.get('name')})")
                state[ip] = 0
            else:
                log(f"{ip} HARD RESET failed")
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
