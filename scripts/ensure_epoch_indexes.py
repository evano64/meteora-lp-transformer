#!/usr/bin/env python3
"""Ensure the Old Faithful epoch indexes needed by a day are local.

The remote `cid-to-offset` indexes are several GB and faithful-cli's HTTP
range reads on them are unreliable under concurrency (EOF / failed to find
offset). This script:

  1. reads the min/max slot from a signatures.jsonl file
  2. derives the Solana epochs covering that range
  3. downloads cid-to-offset + slot-to-cid for each needed epoch
  4. points the epoch configs to the local files
  5. removes indexes for epochs that are no longer needed
  6. restarts the RPC service so the new configs are loaded

It is safe to run repeatedly. Existing complete files are reused.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

FILES = "https://files.old-faithful.net"
SLOTS_PER_EPOCH = 432_000


def signature_slot_range(path: pathlib.Path) -> tuple[int, int, list[int]]:
    minimum = 1 << 62
    maximum = -1
    first_slots: list[int] = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            slot = row.get("slot")
            if slot is None:
                continue
            slot = int(slot)
            minimum = min(minimum, slot)
            maximum = max(maximum, slot)
            if len(first_slots) < 8 and slot not in first_slots:
                first_slots.append(slot)
    if maximum < 0:
        raise SystemExit(f"aucun slot dans {path}")
    return minimum, maximum, first_slots


def parse_root_cid(raw: bytes) -> str:
    needle = bytes.fromhex("d82a5825")
    index = raw.find(needle)
    if index < 0:
        raise ValueError("CID racine introuvable dans le header CAR")
    wrapped = raw[index + len(needle) : index + len(needle) + 37]
    if len(wrapped) != 37 or wrapped[0] != 0:
        raise ValueError("CID racine invalide")
    cid = wrapped[1:]
    return "b" + base64.b32encode(cid).decode().lower().rstrip("=")


def fetch_header(epoch: int, timeout: int = 60) -> bytes:
    url = f"{FILES}/{epoch}/epoch-{epoch}.car"
    request = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-65535", "User-Agent": "meteora-epoch-index/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(65536)


class EpochIndexes:
    def __init__(self, indexes_dir: pathlib.Path, configs_dir: pathlib.Path):
        self.indexes_dir = indexes_dir
        self.configs_dir = configs_dir
        self.cache_path = indexes_dir / "epoch_cids.json"
        self.cache: dict[str, str] = {}
        if self.cache_path.exists():
            try:
                self.cache = json.loads(self.cache_path.read_text())
            except (OSError, ValueError):
                self.cache = {}

    def root_cid(self, epoch: int) -> str:
        key = str(epoch)
        if key in self.cache:
            return self.cache[key]
        cid = parse_root_cid(fetch_header(epoch))
        self.cache[key] = cid
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self.cache, indent=2) + "\n")
        return cid

    def config_path(self, epoch: int) -> pathlib.Path:
        return self.configs_dir / f"epoch-{epoch}.yml"

    def set_config(
        self,
        epoch: int,
        cid: str,
        *,
        local_cid: pathlib.Path | None,
        local_slot: pathlib.Path | None,
    ) -> bool:
        path = self.config_path(epoch)
        if not path.exists():
            raise SystemExit(f"config absente: {path}")
        base = f"{FILES}/{epoch}/epoch-{epoch}-{cid}-mainnet-"
        targets = {
            "cid_to_offset_and_size": (
                str(local_cid) if local_cid else f"{base}cid-to-offset-and-size.index"
            ),
            "slot_to_cid": (
                str(local_slot) if local_slot else f"{base}slot-to-cid.index"
            ),
        }
        lines = path.read_text().splitlines()
        current = ""
        changed = False
        for index, line in enumerate(lines):
            stripped = line.strip()
            if stripped.endswith(":") and not stripped.startswith("uri:"):
                current = stripped[:-1]
            elif stripped.startswith("uri:") and current in targets:
                new_line = f"    uri: {targets[current]}"
                if lines[index] != new_line:
                    lines[index] = new_line
                    changed = True
        if changed:
            path.write_text("\n".join(lines) + "\n")
        return changed

    def local_paths(self, epoch: int) -> tuple[pathlib.Path, pathlib.Path]:
        base = self.indexes_dir / str(epoch)
        return base / "cid-to-offset.index", base / "slot-to-cid.index"

    @staticmethod
    def remote_size(url: str, timeout: int = 60) -> int:
        request = urllib.request.Request(
            url,
            method="HEAD",
            headers={"User-Agent": "meteora-epoch-index/1.0"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            length = response.headers.get("Content-Length")
            if length is None:
                raise RuntimeError(f"content-length absent: {url}")
            return int(length)

    def download(self, url: str, destination: pathlib.Path) -> bool:
        expected = self.remote_size(url)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and destination.stat().st_size == expected:
            return False
        temp = destination.with_name(destination.name + ".tmp")
        if temp.exists() and temp.stat().st_size > expected:
            temp.unlink()
        free = shutil.disk_usage(self.indexes_dir).free
        if free < expected + 2 * 1024**3:
            raise SystemExit(
                f"espace insuffisant pour {destination}: "
                f"besoin {expected / 1e9:.1f} Go, libre {free / 1e9:.1f} Go"
            )
        print(
            f"download {url} -> {destination} ({expected / 1e9:.1f} Go)",
            flush=True,
        )
        command = [
            "curl",
            "-L",
            "--fail",
            "--retry",
            "5",
            "--retry-delay",
            "3",
            "--continue-at",
            "-",
            "--silent",
            "--show-error",
            "--max-time",
            "3600",
            "-o",
            str(temp),
            url,
        ]
        subprocess.run(command, check=True)
        actual = temp.stat().st_size
        if actual != expected:
            raise RuntimeError(
                f"taille incorrecte pour {destination}: {actual} != {expected}"
            )
        temp.replace(destination)
        return True

    def remove_epoch(self, epoch: int) -> None:
        cid = self.root_cid(epoch)
        self.set_config(epoch, cid, local_cid=None, local_slot=None)
        directory = self.indexes_dir / str(epoch)
        if directory.exists():
            print(f"remove old index {directory}", flush=True)
            shutil.rmtree(directory)

    def local_epochs(self) -> set[int]:
        return {
            int(path.name)
            for path in self.indexes_dir.iterdir()
            if path.is_dir() and path.name.isdigit()
        }


def rpc_get_block(slot: int, timeout: int = 60) -> bool:
    payload = {
        "jsonrpc": "2.0",
        "id": 1,
        "method": "getBlock",
        "params": [
            slot,
            {
                "encoding": "json",
                "transactionDetails": "none",
                "rewards": False,
                "maxSupportedTransactionVersion": 0,
            },
        ],
    }
    request = urllib.request.Request(
        "http://127.0.0.1:8899",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            data = json.loads(response.read())
    except Exception:  # noqa: BLE001
        return False
    return isinstance(data.get("result"), dict)


def restart_and_wait(service: str, slots: list[int]) -> None:
    print(f"restart {service}", flush=True)
    subprocess.run(["systemctl", "restart", service], check=True)
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", 8899), timeout=2):
                pass
        except OSError:
            time.sleep(2)
            continue
        for slot in slots[:4]:
            if rpc_get_block(slot):
                print(f"rpc ready (slot {slot})", flush=True)
                return
        time.sleep(3)
    raise SystemExit("RPC non disponible apres redemarrage")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--signatures", type=pathlib.Path, required=True)
    parser.add_argument(
        "--indexes-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/indexes"),
    )
    parser.add_argument(
        "--configs-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/indexes/epochs"),
    )
    parser.add_argument("--restart-service", default="")
    parser.add_argument("--keep-previous", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    minimum, maximum, slots = signature_slot_range(args.signatures)
    first_epoch = minimum // SLOTS_PER_EPOCH
    last_epoch = maximum // SLOTS_PER_EPOCH
    needed = set(range(first_epoch, last_epoch + 1))
    keep = set(needed)
    for offset in range(1, args.keep_previous + 1):
        if first_epoch - offset >= 0:
            keep.add(first_epoch - offset)
    print(
        f"slots {minimum}..{maximum} epochs {sorted(needed)} keep {sorted(keep)}",
        flush=True,
    )

    indexes = EpochIndexes(args.indexes_dir, args.configs_dir)
    changed = False

    for epoch in sorted(indexes.local_epochs() - keep):
        if args.dry_run:
            print(f"would remove epoch {epoch}", flush=True)
            continue
        indexes.remove_epoch(epoch)
        changed = True

    for epoch in sorted(needed):
        cid = indexes.root_cid(epoch)
        local_cid, local_slot = indexes.local_paths(epoch)
        base = f"{FILES}/{epoch}/epoch-{epoch}-{cid}-mainnet-"
        cid_url = f"{base}cid-to-offset-and-size.index"
        slot_url = f"{base}slot-to-cid.index"
        if args.dry_run:
            cid_ok = local_cid.exists()
            slot_ok = local_slot.exists()
            print(
                f"epoch {epoch}: cid_local={cid_ok} slot_local={slot_ok} "
                f"cid_url={cid_url}",
                flush=True,
            )
            continue
        if indexes.download(cid_url, local_cid):
            changed = True
        if indexes.download(slot_url, local_slot):
            changed = True
        if indexes.set_config(
            epoch, cid, local_cid=local_cid, local_slot=local_slot
        ):
            changed = True

    if args.dry_run:
        print("dry-run: aucune modification", flush=True)
        return

    if changed and args.restart_service:
        restart_and_wait(args.restart_service, slots)
    elif not changed:
        print("index deja en place, pas de redemarrage", flush=True)
    else:
        print("index mis a jour; redemarrage RPC non demande", flush=True)


if __name__ == "__main__":
    main()
