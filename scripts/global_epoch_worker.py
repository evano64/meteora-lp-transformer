#!/usr/bin/env python3
"""Global epoch scan worker.

Each worker gets a list of Solana epochs. For each epoch:
  - download/localize the epoch index
  - start faithful-cli RPC for that epoch
  - scan all 432,000 slots with scan_blocks_global.py
  - stop RPC, write status

No signatures API. Outputs events per epoch on the VPS; the local PC pulls them.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = pathlib.Path("/opt/meteora")
INDEXES = pathlib.Path("/data/meteora/indexes")
EPOCHS = INDEXES / "epochs"
GLOBAL = pathlib.Path("/data/meteora/global")
EVENTS = GLOBAL / "events"
RPC_PID = pathlib.Path("/tmp/global_rpc.pid")
RPC_LOG = GLOBAL / "rpc.log"
WORKER_LOG = GLOBAL / "worker.log"


def log(message: str) -> None:
    line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}"
    print(line, flush=True)
    WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with WORKER_LOG.open("a") as handle:
        handle.write(line + "\n")


def run(cmd: list[str], *, timeout: int | None = None) -> int:
    log("RUN " + " ".join(cmd))
    with WORKER_LOG.open("a") as handle:
        proc = subprocess.run(
            cmd, stdout=handle, stderr=subprocess.STDOUT, timeout=timeout
        )
    log(f"EXIT {proc.returncode} " + " ".join(cmd[:3]))
    return proc.returncode


def stop_rpc() -> None:
    if not RPC_PID.exists():
        return
    try:
        pid = int(RPC_PID.read_text().strip())
        os.kill(pid, signal.SIGTERM)
    except (ValueError, ProcessLookupError, OSError):
        pass
    RPC_PID.unlink(missing_ok=True)
    time.sleep(1)


def port_open() -> bool:
    try:
        with socket.create_connection(("127.0.0.1", 8899), timeout=2):
            return True
    except OSError:
        return False


def wait_epoch_ready(epoch: int) -> None:
    payload = json.dumps(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "getBlock",
            "params": [
                epoch * 432_000,
                {
                    "encoding": "json",
                    "transactionDetails": "none",
                    "rewards": False,
                    "maxSupportedTransactionVersion": 0,
                },
            ],
        }
    ).encode()
    last = ""
    for _ in range(90):
        request = urllib.request.Request(
            "http://127.0.0.1:8899",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                data = json.loads(response.read())
            if data.get("result"):
                return
            error = str(data.get("error") or "")
            last = error
            if (
                "-32009" in error
                or "was skipped" in error
                or "missing in long-term storage" in error
            ):
                return
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(2)
    raise SystemExit(f"RPC epoch {epoch} pas pret: {last}")


def start_rpc(epoch: int) -> None:
    stop_rpc()
    # A manually-started RPC from a previous benchmark may still own port 8899.
    # It would answer getBlock with the wrong epoch and poison every scan.
    subprocess.run(["pkill", "-x", "faithful-cli"], check=False)
    for _ in range(20):
        if not port_open():
            break
        time.sleep(0.5)
    config = EPOCHS / f"epoch-{epoch}.yml"
    if not config.exists():
        raise SystemExit(f"config absente: {config}")
    log(f"start rpc epoch {epoch}")
    with RPC_LOG.open("a") as handle:
        proc = subprocess.Popen(
            [
                "/usr/local/bin/faithful-cli",
                "rpc",
                "--listen=127.0.0.1:8899",
                "--max-cache=1024",
                str(config),
            ],
            stdout=handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    RPC_PID.write_text(str(proc.pid))
    for _ in range(90):
        if port_open():
            wait_epoch_ready(epoch)
            return
        time.sleep(1)
    raise SystemExit("RPC ne demarre pas")


def free_gb() -> float:
    return shutil.disk_usage("/").free / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=pathlib.Path, required=True)
    parser.add_argument("--helius-keys", type=pathlib.Path, default=None)
    parser.add_argument("--helius-schedule", type=pathlib.Path, default=None)
    parser.add_argument("--helius-rps", type=float, default=4.5)
    parser.add_argument("--scan-workers", type=int, default=6)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text())
    worker = plan["worker"]

    helius_keys: list[str] = []
    helius_schedule: dict[str, list[str]] = {}
    if args.helius_schedule and args.helius_schedule.exists():
        schedule_data = json.loads(args.helius_schedule.read_text())
        helius_schedule = schedule_data.get("epochs") or {}
    elif args.helius_keys and args.helius_keys.exists():
        for raw in args.helius_keys.read_text().splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                line = line.split("=", 1)[1].strip()
            line = line.strip().strip('"').strip("'")
            if not line or line.startswith("http") or "/" in line:
                continue
            helius_keys.append(line)
        helius_keys = helius_keys[
            (int(worker["index"]) - 1) :: int(
                plan.get("total_workers")
                or len(plan.get("workers") or [])
                or 12
            )
        ]

    GLOBAL.mkdir(parents=True, exist_ok=True)
    EVENTS.mkdir(parents=True, exist_ok=True)
    if helius_schedule:
        log(
            f"HELIUS SCHEDULE worker={worker['index']} "
            f"epochs={len(helius_schedule)} rps={args.helius_rps} "
            f"scan_workers={args.scan_workers}"
        )
    elif helius_keys:
        log(
            f"HELIUS MODE worker={worker['index']} keys={len(helius_keys)} "
            f"rps={args.helius_rps} scan_workers={args.scan_workers}"
        )
    status_path = GLOBAL / f"status-{worker['index']}.json"
    if status_path.exists():
        try:
            status = json.loads(status_path.read_text())
        except ValueError:
            status = {}
    else:
        status = {}
    status.update(
        {
            "worker": worker["index"],
            "ip": worker["ip"],
            "epochs": status.get("epochs") or {},
            "errors": status.get("errors") or [],
            "resumed_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
    )
    status.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    status_path.write_text(json.dumps(status, indent=2))

    for epoch in worker["epochs"]:
        epoch = int(epoch)
        epoch_keys = (
            helius_schedule.get(str(epoch))
            if helius_schedule
            else helius_keys
        )
        if helius_schedule and not epoch_keys:
            log(f"SKIP epoch {epoch} hors planning")
            status["epochs"][str(epoch)] = {"status": "skipped_outside_window"}
            status_path.write_text(json.dumps(status, indent=2))
            continue
        out = EVENTS / f"epoch-{epoch}"
        if status["epochs"].get(str(epoch), {}).get("status") == "done":
            log(f"SKIP done epoch {epoch}")
            continue
        try:
            previous = json.loads((out / "summary.json").read_text())
            if int(previous.get("errors") or 0) == 0:
                status["epochs"][str(epoch)] = {
                    "status": "done",
                    "slots": previous.get("slots"),
                    "matched": previous.get("matched_transactions"),
                    "events": previous.get("events"),
                    "errors": previous.get("errors"),
                    "elapsed_s": previous.get("elapsed_s"),
                }
                status_path.write_text(json.dumps(status, indent=2))
                log(f"SKIP existing epoch {epoch}")
                continue
        except (OSError, ValueError):
            pass
        status["epochs"][str(epoch)] = {"status": "running"}
        status_path.write_text(json.dumps(status, indent=2))
        start_slot = epoch * 432_000
        if not epoch_keys:
            probe = GLOBAL / f"probe-{epoch}.jsonl"
            probe.parent.mkdir(parents=True, exist_ok=True)
            probe.write_text(json.dumps({"slot": start_slot}) + "\n")
            code = 1
            for attempt in range(1, 4):
                code = run(
                    [
                        sys.executable,
                        str(ROOT / "scripts/ensure_epoch_indexes.py"),
                        "--signatures",
                        str(probe),
                        "--indexes-dir",
                        str(INDEXES),
                        "--configs-dir",
                        str(EPOCHS),
                        "--keep-previous",
                        "0",
                    ]
                )
                if code == 0:
                    break
                log(f"INDEX RETRY epoch {epoch} attempt={attempt} code={code}")
                time.sleep(60)
            if code != 0:
                status["epochs"][str(epoch)] = {"status": "index_error"}
                status["errors"].append(f"epoch {epoch}: index")
                status_path.write_text(json.dumps(status, indent=2))
                continue
            while free_gb() < 5:
                log(f"WAIT_DISK epoch {epoch} free={free_gb():.1f}G")
                time.sleep(300)
            rpc_started = False
            for attempt in range(1, 4):
                try:
                    start_rpc(epoch)
                    rpc_started = True
                    break
                except SystemExit as exc:
                    log(f"RPC RETRY epoch {epoch} attempt={attempt}: {exc}")
                    stop_rpc()
                    time.sleep(30)
            if not rpc_started:
                status["epochs"][str(epoch)] = {"status": "rpc_error"}
                status["errors"].append(f"epoch {epoch}: rpc")
                status_path.write_text(json.dumps(status, indent=2))
                continue
        else:
            while free_gb() < 5:
                log(f"WAIT_DISK epoch {epoch} free={free_gb():.1f}G")
                time.sleep(300)
            log(f"HELIUS epoch {epoch} start={start_slot}")

        out = EVENTS / f"epoch-{epoch}"
        cmd = [
            sys.executable,
            str(ROOT / "scripts/scan_blocks_global.py"),
            "--manifest",
            str(ROOT / "runs/data_2025/pool_manifest_4000.json"),
            "--slot-start",
            str(start_slot),
            "--slots",
            "432000",
            "--out",
            str(out),
            "--workers",
            str(args.scan_workers),
        ]
        if epoch_keys:
            for key in epoch_keys:
                cmd += ["--helius-key", key]
            cmd += ["--rps", str(args.helius_rps)]
        else:
            cmd += ["--rpc", "http://127.0.0.1:8899"]
        code = run(cmd, timeout=172800)
        if not epoch_keys:
            stop_rpc()
        summary = {}
        try:
            summary = json.loads((out / "summary.json").read_text())
        except (OSError, ValueError):
            pass
        ok = code == 0 and int(summary.get("errors") or 0) == 0
        status["epochs"][str(epoch)] = {
            "status": "done" if ok else "error",
            "slots": summary.get("slots"),
            "matched": summary.get("matched_transactions"),
            "events": summary.get("events"),
            "errors": summary.get("errors"),
            "elapsed_s": summary.get("elapsed_s"),
        }
        if not ok:
            status["errors"].append(f"epoch {epoch}")
        status_path.write_text(json.dumps(status, indent=2))
        log(f"EPOCH {epoch} status={status['epochs'][str(epoch)]['status']}")

    stop_rpc()
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2))
    log("WORKER DONE " + json.dumps({"errors": status["errors"]}))


if __name__ == "__main__":
    main()
