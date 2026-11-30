"""Recupere un snapshot complet d'un pool DLMM mainnet pour execution hors-chaine.

Le snapshot contient le bytecode du programme deploye, le compte LbPair, l'oracle,
les BinArray autour de la bin active, les reserves et les mints. Il est utilise par
vendor/simcheck (LiteSVM) pour executer de vrais swaps et comparer au simulateur.

Usage :
    python scripts/fetch_pool_snapshot.py --out runs/snapshot_solusdc [--pool ADRESSE] [--arrays 3]
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_onchain import IdlLayout, http_json, rpc  # noqa: E402

DEFAULT_POOL = "HTvjzsfX3yU6BUodCjZ5vZkUrAxMDTrBs3CJaq43ashR"  # SOL-USDC, bin step 1
PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"
IDL_URL = "https://raw.githubusercontent.com/MeteoraAg/dlmm-sdk/main/idls/dlmm.json"


def program_elf(program_id: str) -> bytes:
    account = rpc("getAccountInfo", [program_id, {"encoding": "base64"}])["result"]["value"]
    data = base64.b64decode(account["data"][0])
    if len(data) == 36:
        programdata = _b58(data[4:36])
        raw = base64.b64decode(rpc("getAccountInfo", [programdata, {"encoding": "base64"}])["result"]["value"]["data"][0])
        return raw[45:]
    return data


def _b58(data: bytes) -> str:
    alphabet = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
    number = int.from_bytes(data, "big")
    out = ""
    while number:
        number, rest = divmod(number, 58)
        out = alphabet[rest] + out
    return "1" * (len(data) - len(data.lstrip(b"\0"))) + out


def fetch(snapshot_dir: pathlib.Path, pool_address: str, arrays_each_side: int) -> None:
    layout = IdlLayout(http_json(IDL_URL))
    snapshot_dir.mkdir(parents=True, exist_ok=True)

    (snapshot_dir / "program.so").write_bytes(program_elf(PROGRAM_ID))

    lb_account = rpc("getAccountInfo", [pool_address, {"encoding": "base64"}])["result"]["value"]
    lb_raw = base64.b64decode(lb_account["data"][0])
    lb = layout.decode_struct("LbPair", lb_raw, 8)
    active = lb["active_id"]
    active_array = active // 70
    arrays = list(range(active_array - arrays_each_side, active_array + arrays_each_side + 1))
    offset = 8 + layout.relative_offset("BinArray", "lb_pair")
    all_arrays = rpc("getProgramAccounts", [PROGRAM_ID, {"encoding": "base64", "filters": [
        {"dataSize": 10136}, {"memcmp": {"offset": offset, "bytes": pool_address}}]}])["result"]
    by_index = {}
    for entry in all_arrays:
        raw = base64.b64decode(entry["account"]["data"][0])
        by_index[layout.decode_struct("BinArray", raw, 8)["index"]] = entry["pubkey"]
    missing = [index for index in arrays if index not in by_index]
    if missing:
        raise RuntimeError(f"bin arrays absentes: {missing}")
    array_keys = [by_index[index] for index in arrays]

    def to_b58(hex_string: str) -> str:
        return _b58(bytes.fromhex(hex_string))

    mints = [to_b58(lb["token_x_mint"]), to_b58(lb["token_y_mint"])]
    reserves = [to_b58(lb["reserve_x"]), to_b58(lb["reserve_y"])]
    oracle = to_b58(lb["oracle"])
    keys = [pool_address, oracle, *mints, *reserves, *array_keys]

    accounts = {}
    for start in range(0, len(keys), 100):
        chunk = keys[start:start + 100]
        result = rpc("getMultipleAccounts", [chunk, {"encoding": "base64"}])["result"]["value"]
        for key, value in zip(chunk, result):
            if value is None:
                raise RuntimeError(f"compte absent: {key}")
            accounts[key] = {"data": value["data"][0], "owner": value["owner"], "lamports": value["lamports"]}

    clock_account = rpc("getAccountInfo", ["SysvarC1ock11111111111111111111111111111111", {"encoding": "base64"}])["result"]["value"]
    clock_raw = base64.b64decode(clock_account["data"][0])
    slot = int.from_bytes(clock_raw[0:8], "little", signed=False)
    timestamp = int.from_bytes(clock_raw[32:40], "little", signed=True)

    manifest = {
        "pool": pool_address,
        "program": PROGRAM_ID,
        "active_id": active,
        "bin_step": lb["bin_step"],
        "token_x_mint": mints[0],
        "token_y_mint": mints[1],
        "reserve_x": reserves[0],
        "reserve_y": reserves[1],
        "oracle": oracle,
        "bin_array_indices": arrays,
        "bin_arrays": array_keys,
        "program_flags": [lb["token_mint_x_program_flag"], lb["token_mint_y_program_flag"]],
        "collect_fee_mode": lb["parameters"]["collect_fee_mode"],
        "function_type": lb["parameters"]["function_type"],
        "accounts": accounts,
        "slot": slot,
        "timestamp": timestamp,
    }
    (snapshot_dir / "snapshot.json").write_text(json.dumps(manifest))
    print(f"snapshot ecrit dans {snapshot_dir}")
    print(f"pool {pool_address} bin_step {lb['bin_step']} active {active} arrays {arrays}")
    print(f"programme {len((snapshot_dir / 'program.so').read_bytes())} octets, {len(accounts)} comptes")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", default=DEFAULT_POOL)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--arrays", type=int, default=3, help="nombre de bin arrays de chaque cote")
    args = parser.parse_args()
    fetch(args.out, args.pool, args.arrays)


if __name__ == "__main__":
    main()
