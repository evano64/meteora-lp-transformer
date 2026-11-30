#!/usr/bin/env python3
"""Build faithful-cli epoch configs for a range of Solana epochs.

For each epoch:
  - read the CAR header (first 64 KiB) to get the root CID
  - use local cid_to_offset/slot_to_cid indexes if present
  - otherwise use the public HTTP indexes
  - write /data/meteora/indexes/epochs/epoch-<n>.yml

The RPC server can then serve all epochs:
  faithful-cli rpc --listen=127.0.0.1:8899 --max-cache=2048 \
      /data/meteora/indexes/epochs/*.yml
"""

from __future__ import annotations

import argparse
import base64
import pathlib
import sys
import urllib.request

FILES = "https://files.old-faithful.net"


def fetch_header(epoch: int, timeout: int = 60) -> bytes:
    url = f"{FILES}/{epoch}/epoch-{epoch}.car"
    request = urllib.request.Request(
        url,
        headers={"Range": "bytes=0-65535", "User-Agent": "meteora-lp-config/1.0"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read(65536)


def root_cid(raw: bytes) -> str:
    needle = bytes.fromhex("d82a5825")
    index = raw.find(needle)
    if index < 0:
        raise ValueError("CID racine introuvable dans le header CAR")
    wrapped = raw[index + len(needle) : index + len(needle) + 37]
    if len(wrapped) != 37 or wrapped[0] != 0:
        raise ValueError("CID racine invalide")
    cid = wrapped[1:]
    return "b" + base64.b32encode(cid).decode().lower().rstrip("=")


def make_config(
    epoch: int,
    cid: str,
    *,
    local_dir: pathlib.Path,
    use_local: bool,
) -> str:
    base = f"{FILES}/{epoch}/epoch-{epoch}-{cid}-mainnet-"
    local = local_dir / str(epoch)
    cid_offset = local / "cid-to-offset.index"
    slot_cid = local / "slot-to-cid.index"
    cid_offset_uri = (
        str(cid_offset)
        if use_local and cid_offset.exists()
        else f"{base}cid-to-offset-and-size.index"
    )
    slot_cid_uri = (
        str(slot_cid)
        if use_local and slot_cid.exists()
        else f"{base}slot-to-cid.index"
    )
    return f"""epoch: {epoch}
version: 1
data:
  car:
    uri: {FILES}/{epoch}/epoch-{epoch}.car
indexes:
  cid_to_offset_and_size:
    uri: {cid_offset_uri}
  slot_to_cid:
    uri: {slot_cid_uri}
  sig_to_cid:
    uri: {base}sig-to-cid.index
  sig_exists:
    uri: {base}sig-exists.index
  slot_to_blocktime:
    uri: {base}slot-to-blocktime.index
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-epoch", type=int, required=True)
    parser.add_argument("--end-epoch", type=int, required=True)
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/indexes/epochs"),
    )
    parser.add_argument(
        "--local-dir",
        type=pathlib.Path,
        default=pathlib.Path("/data/meteora/indexes"),
    )
    parser.add_argument("--use-local", action="store_true", default=True)
    parser.add_argument("--no-local", action="store_false", dest="use_local")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ok = 0
    failed = 0
    for epoch in range(args.start_epoch, args.end_epoch + 1):
        try:
            raw = fetch_header(epoch)
            cid = root_cid(raw)
        except Exception as exc:  # noqa: BLE001
            print(f"epoch {epoch}: header ERROR {type(exc).__name__}: {exc}", flush=True)
            failed += 1
            continue
        path = args.out_dir / f"epoch-{epoch}.yml"
        path.write_text(
            make_config(
                epoch, cid, local_dir=args.local_dir, use_local=args.use_local
            )
        )
        cid_offset = args.local_dir / str(epoch) / "cid-to-offset.index"
        slot_cid = args.local_dir / str(epoch) / "slot-to-cid.index"
        print(
            f"epoch {epoch}: {cid} local_cid_offset={cid_offset.exists()} "
            f"local_slot_cid={slot_cid.exists()} -> {path}",
            flush=True,
        )
        ok += 1

    print(f"OK={ok} failed={failed} out={args.out_dir}", flush=True)


if __name__ == "__main__":
    main()
