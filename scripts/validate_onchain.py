"""Valide le moteur contre la chaine Solana (RPC public + IDL Meteora).

Controles :
1. prix Q64.64 recalcules par le moteur == champ `price` stocke dans les BinArray on-chain ;
2. loyer d'un BinArray : formule (128 + taille) x 3480 x 2 == lamports reels ;
3. frais de base d'un pool recalcules vs l'API Meteora (si disponible).

Usage : python scripts/validate_onchain.py [--write-fixtures]
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.chain import BIN_ARRAY_ACCOUNT_SIZE, BIN_ARRAY_RENT, LB_PAIR_ACCOUNT_SIZE  # noqa: E402
from meteora_lp.dlmm.qmath import price_from_id  # noqa: E402

RPC_URL = "https://api.mainnet-beta.solana.com"
IDL_URL = "https://raw.githubusercontent.com/MeteoraAg/dlmm-sdk/main/idls/dlmm.json"
API_POOLS_URL = "https://dlmm.datapi.meteora.ag/pools?page=1&page_size=100"
PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"
SOL_USDC_POOL = "HTvjzsfX3yU6BUodCjZ5vZkUrAxMDTrBs3CJaq43ashR"
FIXTURE = ROOT / "tests" / "fixtures" / "onchain_bin_prices.json"

PRIMITIVES = {
    "u8": (1, 1), "i8": (1, 1), "bool": (1, 1), "u16": (2, 2), "i16": (2, 2),
    "u32": (4, 4), "i32": (4, 4), "u64": (8, 8), "i64": (8, 8), "u128": (16, 16),
    "i128": (16, 16), "pubkey": (32, 1),
}


def http_json(url: str, payload: dict | None = None):
    data = json.dumps(payload).encode() if payload is not None else None
    headers = {"content-type": "application/json", "user-agent": "Mozilla/5.0 (X11; Linux x86_64)"}
    request = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def rpc(method: str, params: list):
    body = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
    return http_json(RPC_URL, body)


class IdlLayout:
    """Decode des comptes Anchor (repr C, alignement comme Rust)."""

    def __init__(self, idl: dict) -> None:
        self.types = {t["name"]: t for t in idl["types"]}

    def size_align(self, ty) -> tuple[int, int]:
        if isinstance(ty, str):
            return PRIMITIVES[ty]
        if "array" in ty:
            inner, count = ty["array"]
            size, align = self.size_align(inner)
            return size * count, align
        name = ty["defined"] if isinstance(ty["defined"], str) else ty["defined"]["name"]
        offset, max_align = 0, 1
        for field in self.types[name]["type"]["fields"]:
            size, align = self.size_align(field["type"])
            offset = -(-offset // align) * align + size
            max_align = max(max_align, align)
        return -(-offset // max_align) * max_align, max_align

    def relative_offset(self, struct: str, field_name: str) -> int:
        offset = 0
        for field in self.types[struct]["type"]["fields"]:
            size, align = self.size_align(field["type"])
            offset = -(-offset // align) * align
            if field["name"] == field_name:
                return offset
            offset += size
        raise KeyError(field_name)

    def decode(self, ty, buf: bytes, pos: int):
        if isinstance(ty, str):
            if ty == "pubkey":
                return base64.b16encode(buf[pos:pos + 32]).decode().lower()
            if ty == "bool":
                return buf[pos] != 0
            size = PRIMITIVES[ty][0]
            return int.from_bytes(buf[pos:pos + size], "little", signed=ty.startswith("i"))
        if "array" in ty:
            inner, count = ty["array"]
            stride = self.size_align(inner)[0]
            return [self.decode(inner, buf, pos + i * stride) for i in range(count)]
        name = ty["defined"] if isinstance(ty["defined"], str) else ty["defined"]["name"]
        return self.decode_struct(name, buf, pos)

    def decode_struct(self, struct: str, buf: bytes, start: int) -> dict:
        result = {}
        offset = 0
        for field in self.types[struct]["type"]["fields"]:
            size, align = self.size_align(field["type"])
            offset = -(-offset // align) * align
            result[field["name"]] = self.decode(field["type"], buf, start + offset)
            offset += size
        return result


def fetch_program_accounts(filters: list) -> list:
    response = rpc("getProgramAccounts", [PROGRAM_ID, {"encoding": "base64", "filters": filters}])
    if "result" not in response:
        raise RuntimeError(f"getProgramAccounts a echoue: {response.get('error')}")
    return response["result"]


def check_pool(layout: IdlLayout, pool_address: str, max_arrays: int = 40):
    account = rpc("getAccountInfo", [pool_address, {"encoding": "base64"}])["result"]["value"]
    raw = base64.b64decode(account["data"][0])
    pool = layout.decode_struct("LbPair", raw, 8)
    bin_step = pool["bin_step"]
    offset = 8 + layout.relative_offset("BinArray", "lb_pair")
    arrays = fetch_program_accounts([
        {"dataSize": BIN_ARRAY_ACCOUNT_SIZE},
        {"memcmp": {"offset": offset, "bytes": pool_address}},
    ])
    checked = matches = 0
    samples = []
    mismatches = []
    for entry in arrays[:max_arrays]:
        data = base64.b64decode(entry["account"]["data"][0])
        bin_array = layout.decode_struct("BinArray", data, 8)
        for i, bin_ in enumerate(bin_array["bins"]):
            onchain = bin_["price"]
            if onchain == 0:
                continue
            bin_id = bin_array["index"] * 70 + i
            mine = price_from_id(bin_id, bin_step)
            checked += 1
            if mine == onchain:
                matches += 1
                if len(samples) < 400:
                    samples.append({"bin_step": bin_step, "bin_id": bin_id, "price": str(onchain)})
            elif len(mismatches) < 5:
                mismatches.append({"bin_id": bin_id, "onchain": str(onchain), "engine": str(mine)})
    rent_ok = None
    if entry is not None and arrays:
        lamports = arrays[0]["account"]["lamports"]
        rent_ok = lamports == BIN_ARRAY_RENT
    summary = {
        "pool": pool_address,
        "bin_step": bin_step,
        "base_factor": pool["parameters"]["base_factor"],
        "protocol_share": pool["parameters"]["protocol_share"],
        "lb_pair_bytes": len(raw),
        "lb_pair_size_ok": len(raw) == LB_PAIR_ACCOUNT_SIZE,
        "bin_arrays": len(arrays),
        "prices_checked": checked,
        "exact_matches": matches,
        "mismatches": mismatches,
        "bin_array_rent_ok": rent_ok,
    }
    return summary, samples


def api_pools() -> list[dict]:
    try:
        return http_json(API_POOLS_URL)["data"]
    except Exception:  # noqa: BLE001
        return []


def check_api_fee(pool: dict, base_factor: int, power: int) -> dict:
    config = pool["pool_config"]
    expected = float(config["base_fee_pct"])
    engine = base_factor * config["bin_step"] * 10 * 10**power / 1e9 * 100
    return {
        "api_base_fee_pct": expected,
        "engine_base_fee_pct": engine,
        "match": abs(expected - engine) < 1e-9,
        "api_protocol_fee_pct": config["protocol_fee_pct"],
    }


def pick_second_pool(entries: list[dict]) -> str | None:
    for pool in entries:
        config = pool["pool_config"]
        if config["bin_step"] != 1 and config["pair_type"] == 0 and pool["tvl"] > 1e5:
            return pool["address"]
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write-fixtures", action="store_true")
    args = parser.parse_args()

    layout = IdlLayout(http_json(IDL_URL))
    entries = api_pools()
    by_address = {pool["address"]: pool for pool in entries}
    pools = [SOL_USDC_POOL]
    second = pick_second_pool(entries)
    if second:
        pools.append(second)

    all_samples = []
    reports = []
    for address in pools:
        summary, samples = check_pool(layout, address)
        if address in by_address:
            summary["api_fee_check"] = check_api_fee(by_address[address], summary["base_factor"], 0)
        else:
            summary["api_fee_check"] = {"skipped": "pool absent de l'API"}
        reports.append(summary)
        all_samples.extend(samples[:200])
        print(json.dumps(summary, indent=2, ensure_ascii=False))

    total = sum(r["prices_checked"] for r in reports)
    exact = sum(r["exact_matches"] for r in reports)
    print(f"\nPrix on-chain reproduits bit a bit : {exact}/{total}")
    if args.write_fixtures:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        FIXTURE.write_text(json.dumps(all_samples, indent=1))
        print(f"Fixture ecrite : {FIXTURE} ({len(all_samples)} points)")
    if exact != total:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
