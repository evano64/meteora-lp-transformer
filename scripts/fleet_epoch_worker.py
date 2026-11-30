#!/usr/bin/env python3
"""Fleet worker: process one or more Solana epochs for LIBRA.

Each worker gets a JSON plan with:
  epochs: [{epoch, days:[...], sigs, slots}]

For each epoch:
  1. download/localize the epoch indexes
  2. start a local faithful-cli RPC for that epoch
  3. fetch/decode each day shard
  4. stop the RPC and write status

No database writes. Outputs go to /data/meteora/fleet/events/<epoch>/<day>.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import signal
import socket
import subprocess
import sys
import time

ROOT = pathlib.Path("/opt/meteora")
INDEXES = pathlib.Path("/data/meteora/indexes")
EPOCHS = INDEXES / "epochs"
FLEET = pathlib.Path("/data/meteora/fleet")
SHARDS = FLEET / "shards"
EVENTS = FLEET / "events"
RPC_PID = pathlib.Path("/tmp/fleet_rpc.pid")
RPC_LOG = pathlib.Path("/data/meteora/fleet/rpc.log")
WORKER_LOG = pathlib.Path("/data/meteora/fleet/worker.log")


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
            cmd,
            stdout=handle,
            stderr=subprocess.STDOUT,
            timeout=timeout,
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


def start_rpc(epoch: int) -> None:
    stop_rpc()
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
    for _ in range(60):
        if port_open():
            time.sleep(3)
            return
        time.sleep(1)
    raise SystemExit("RPC ne demarre pas")


def summary(path: pathlib.Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=pathlib.Path, required=True)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text())
    worker = plan["worker"]
    EVENTS.mkdir(parents=True, exist_ok=True)
    status_path = FLEET / f"status-{worker['index']}.json"
    status: dict = {
        "worker": worker["index"],
        "ip": worker["ip"],
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "epochs": {},
        "days": {},
        "errors": [],
    }
    status_path.write_text(json.dumps(status, indent=2))

    for task in worker["epochs"]:
        epoch = int(task["epoch"])
        status["epochs"][str(epoch)] = {"status": "running"}
        first = task["days"][0]
        first_sig = SHARDS / str(epoch) / f"{first}.jsonl"
        code = run(
            [
                sys.executable,
                str(ROOT / "scripts/ensure_epoch_indexes.py"),
                "--signatures",
                str(first_sig),
                "--indexes-dir",
                str(INDEXES),
                "--configs-dir",
                str(EPOCHS),
            ]
        )
        if code != 0:
            status["epochs"][str(epoch)] = {"status": "index_error"}
            status["errors"].append(f"epoch {epoch}: index")
            status_path.write_text(json.dumps(status, indent=2))
            continue
        try:
            start_rpc(epoch)
        except SystemExit as exc:
            status["epochs"][str(epoch)] = {"status": "rpc_error", "error": str(exc)}
            status["errors"].append(f"epoch {epoch}: {exc}")
            status_path.write_text(json.dumps(status, indent=2))
            continue

        for day in task["days"]:
            sig = SHARDS / str(epoch) / f"{day}.jsonl"
            out = EVENTS / str(epoch) / day
            out.mkdir(parents=True, exist_ok=True)
            status["days"][day] = {"status": "running", "epoch": epoch}
            status_path.write_text(json.dumps(status, indent=2))
            code = run(
                [
                    sys.executable,
                    str(ROOT / "scripts/fetch_blocks_pilot.py"),
                    "--signatures",
                    str(sig),
                    "--out",
                    str(out),
                    "--workers",
                    "4",
                    "--rpc",
                    "http://127.0.0.1:8899",
                ],
                timeout=7200,
            )
            data = summary(out / "summary.json")
            ok = (
                code == 0
                and int(data.get("errors") or 0) == 0
                and int(data.get("matched_transactions") or 0)
                == int(data.get("target_signatures") or 0)
            )
            status["days"][day] = {
                "status": "done" if ok else "error",
                "epoch": epoch,
                "slots": data.get("slots"),
                "targets": data.get("target_signatures"),
                "matched": data.get("matched_transactions"),
                "events": data.get("events"),
                "errors": data.get("errors"),
                "elapsed_s": data.get("elapsed_s"),
            }
            if not ok:
                status["errors"].append(f"{day} epoch {epoch}")
            status_path.write_text(json.dumps(status, indent=2))
            log(f"DAY {day} epoch {epoch} status={status['days'][day]['status']}")
        stop_rpc()
        status["epochs"][str(epoch)] = {"status": "done"}
        status_path.write_text(json.dumps(status, indent=2))

    stop_rpc()
    status["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    status_path.write_text(json.dumps(status, indent=2))
    log("WORKER DONE " + json.dumps({"errors": status["errors"]}))


if __name__ == "__main__":
    main()
