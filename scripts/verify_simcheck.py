"""Compare le moteur Python aux swaps executes par le vrai programme DLMM (LiteSVM).

Entree : JSON produit par vendor/simcheck (comptes bruts base64 avant/apres chaque swap).
    SIMCHECK_OUT=... ./target/debug/simcheck runs/snapshot_solusdc runs/simcheck/swaps.json

Pour chaque swap : decode l'etat pre-swap, rejoue le swap avec meteora_lp.dlmm.pool.LbPool,
puis compare l'etat post-swap champ par champ avec celui du programme.
"""

from __future__ import annotations

import argparse
import base64
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.dlmm.pool import LbPool, PoolParams  # noqa: E402
from validate_onchain import IdlLayout, http_json, IDL_URL  # noqa: E402


def decode_state(layout: IdlLayout, state: dict) -> tuple[dict, dict[int, dict]]:
    lb = layout.decode_struct("LbPair", base64.b64decode(state["lb_pair"]), 8)
    arrays = {}
    for raw in state["bin_arrays"].values():
        array = layout.decode_struct("BinArray", base64.b64decode(raw), 8)
        arrays[array["index"]] = array
    return lb, arrays


def build_pool(lb: dict, arrays: dict[int, dict], timestamp: int) -> LbPool:
    parameters = lb["parameters"]
    params = PoolParams(
        bin_step=lb["bin_step"],
        base_factor=parameters["base_factor"],
        filter_period=parameters["filter_period"],
        decay_period=parameters["decay_period"],
        reduction_factor=parameters["reduction_factor"],
        variable_fee_control=parameters["variable_fee_control"],
        max_volatility_accumulator=parameters["max_volatility_accumulator"],
        protocol_share=parameters["protocol_share"],
        base_fee_power_factor=parameters["base_fee_power_factor"],
        collect_fee_mode=parameters["collect_fee_mode"],
    )
    v = lb["v_parameters"]
    pool = LbPool(params, active_id=lb["active_id"], now=v["last_update_timestamp"])
    pool.volatility_accumulator = v["volatility_accumulator"]
    pool.volatility_reference = v["volatility_reference"]
    pool.index_reference = v["index_reference"]
    pool.last_update_timestamp = v["last_update_timestamp"]
    pool.protocol_fee_x = int(lb["protocol_fee"]["amount_x"])
    pool.protocol_fee_y = int(lb["protocol_fee"]["amount_y"])
    for index, array in arrays.items():
        for i, bin_ in enumerate(array["bins"]):
            if not any(int(bin_[k]) for k in ("amount_x", "amount_y", "liquidity_supply", "fee_amount_x_per_token_stored", "fee_amount_y_per_token_stored")):
                continue
            b = pool.bin(index * 70 + i)
            b.amount_x = int(bin_["amount_x"])
            b.amount_y = int(bin_["amount_y"])
            b.liquidity_supply = int(bin_["liquidity_supply"])
            b.fee_x_per_share = int(bin_["fee_amount_x_per_token_stored"])
            b.fee_y_per_share = int(bin_["fee_amount_y_per_token_stored"])
    return pool


def compare(pool: LbPool, lb_expected: dict, arrays_expected: dict[int, dict]) -> list[str]:
    problems = []
    if pool.active_id != lb_expected["active_id"]:
        problems.append(f"active_id {pool.active_id} != {lb_expected['active_id']}")
    v_expected = lb_expected["v_parameters"]
    for field, attr in (
        ("volatility_accumulator", "volatility_accumulator"),
        ("volatility_reference", "volatility_reference"),
        ("index_reference", "index_reference"),
        ("last_update_timestamp", "last_update_timestamp"),
    ):
        if getattr(pool, attr) != v_expected[field]:
            problems.append(f"{field} {getattr(pool, attr)} != {v_expected[field]}")
    protocol_expected = lb_expected["protocol_fee"]
    if pool.protocol_fee_x != int(protocol_expected["amount_x"]):
        problems.append(f"protocol_fee_x {pool.protocol_fee_x} != {protocol_expected['amount_x']}")
    if pool.protocol_fee_y != int(protocol_expected["amount_y"]):
        problems.append(f"protocol_fee_y {pool.protocol_fee_y} != {protocol_expected['amount_y']}")
    checked = 0
    for index, array in arrays_expected.items():
        for i, expected in enumerate(array["bins"]):
            bin_id = index * 70 + i
            mine = pool.bins.get(bin_id)
            for field, attr in (
                ("amount_x", "amount_x"),
                ("amount_y", "amount_y"),
                ("liquidity_supply", "liquidity_supply"),
                ("fee_amount_x_per_token_stored", "fee_x_per_share"),
                ("fee_amount_y_per_token_stored", "fee_y_per_share"),
            ):
                want = int(expected[field])
                got = getattr(mine, attr) if mine is not None else 0
                if want or got:
                    checked += 1
                    if want != got:
                        problems.append(f"bin {bin_id} {field}: {got} != {want}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("swaps", type=pathlib.Path)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--show-bins", type=int, default=3, help="nombre d ecarts de bins affiches")
    args = parser.parse_args()

    layout = IdlLayout(http_json(IDL_URL))
    records = json.loads(args.swaps.read_text())
    exact = 0
    for number, record in enumerate(records):
        lb_pre, arrays_pre = decode_state(layout, record["pre"])
        lb_post, arrays_post = decode_state(layout, record["post"])
        pool = build_pool(lb_pre, arrays_pre, record["pre"]["timestamp"])
        result = pool.swap(int(record["amount_in_requested"]), bool(record["swap_for_y"]), now=record.get("timestamp", record["pre"]["timestamp"]))
        problems = compare(pool, lb_post, arrays_post)
        consumed_expected = int(record["amount_in_consumed"])
        out_expected = int(record["amount_out"])
        if result.amount_in != consumed_expected:
            problems.append(f"amount_in {result.amount_in} != {consumed_expected}")
        if result.amount_out != out_expected:
            problems.append(f"amount_out {result.amount_out} != {out_expected}")
        status = "OK" if not problems else "ECART"
        if not problems:
            exact += 1
        print(f"swap {number:2d} sens_y={bool(record['swap_for_y'])!s:5} "
              f"demande={int(record['amount_in_requested']):>16} consomme={result.amount_in:>16} "
              f"sorti={result.amount_out:>16} bin={pool.active_id:>8} -> {status}")
        if problems and args.verbose:
            for problem in problems[: args.show_bins * 6]:
                print("   ", problem)
            if len(problems) > args.show_bins * 6:
                print(f"    ... {len(problems) - args.show_bins * 6} autres")
    print(f"\nSwaps identiques au programme : {exact}/{len(records)}")
    if exact != len(records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
