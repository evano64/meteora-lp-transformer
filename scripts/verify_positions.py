"""Compare la gestion de position du moteur Python aux operations reelles du programme.

Entree : JSON produit par `simcheck positions` (depot, swaps, claim_fee, retrait).
Le script rejoue la meme sequence avec meteora_lp et compare :
  - montants X/Y effectivement utilises au depot ;
  - parts par bin (liquidity_shares) ;
  - etat des bins (montants, parts) apres depot et apres chaque swap ;
  - frais reclames par claim_fee ;
  - montants rendus par le retrait total.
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
from meteora_lp.dlmm.position import Position  # noqa: E402
from validate_onchain import IdlLayout, http_json, IDL_URL  # noqa: E402


def decode_state(layout: IdlLayout, state: dict):
    lb = layout.decode_struct("LbPair", base64.b64decode(state["lb_pair"]), 8)
    arrays = {}
    for raw in state["bin_arrays"].values():
        array = layout.decode_struct("BinArray", base64.b64decode(raw), 8)
        arrays[array["index"]] = array
    return lb, arrays


def build_pool(lb: dict, arrays: dict[int, dict]) -> LbPool:
    p = lb["parameters"]
    v = lb["v_parameters"]
    params = PoolParams(
        bin_step=lb["bin_step"], base_factor=p["base_factor"], filter_period=p["filter_period"],
        decay_period=p["decay_period"], reduction_factor=p["reduction_factor"],
        variable_fee_control=p["variable_fee_control"], max_volatility_accumulator=p["max_volatility_accumulator"],
        protocol_share=p["protocol_share"], base_fee_power_factor=p["base_fee_power_factor"],
        collect_fee_mode=p["collect_fee_mode"],
    )
    pool = LbPool(params, active_id=lb["active_id"], now=v["last_update_timestamp"])
    pool.volatility_accumulator = v["volatility_accumulator"]
    pool.volatility_reference = v["volatility_reference"]
    pool.index_reference = v["index_reference"]
    pool.last_update_timestamp = v["last_update_timestamp"]
    pool.protocol_fee_x = int(lb["protocol_fee"]["amount_x"])
    pool.protocol_fee_y = int(lb["protocol_fee"]["amount_y"])
    pool.claimed_fee_x = int(lb["total_claimed_fee_x_amount"]) if "total_claimed_fee_x_amount" in lb else 0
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


def compare_bins(pool: LbPool, arrays_expected: dict[int, dict], label: str) -> list[str]:
    problems = []
    for index, array in arrays_expected.items():
        for i, expected in enumerate(array["bins"]):
            bin_id = index * 70 + i
            mine = pool.bins.get(bin_id)
            for field, attr in (("amount_x", "amount_x"), ("amount_y", "amount_y"), ("liquidity_supply", "liquidity_supply"),
                                ("fee_amount_x_per_token_stored", "fee_x_per_share"),
                                ("fee_amount_y_per_token_stored", "fee_y_per_share")):
                want = int(expected[field])
                got = getattr(mine, attr) if mine is not None else 0
                if want or got:
                    if want != got:
                        problems.append(f"{label} bin {bin_id} {field}: {got} != {want}")
    return problems


def compare_lb(pool: LbPool, lb_expected: dict, label: str) -> list[str]:
    problems = []
    if pool.active_id != lb_expected["active_id"]:
        problems.append(f"{label} active_id {pool.active_id} != {lb_expected['active_id']}")
    for field, attr in (("volatility_accumulator", "volatility_accumulator"), ("volatility_reference", "volatility_reference"),
                        ("index_reference", "index_reference"), ("last_update_timestamp", "last_update_timestamp")):
        if getattr(pool, attr) != lb_expected["v_parameters"][field]:
            problems.append(f"{label} {field} {getattr(pool, attr)} != {lb_expected['v_parameters'][field]}")
    if pool.protocol_fee_x != int(lb_expected["protocol_fee"]["amount_x"]):
        problems.append(f"{label} protocol_fee_x {pool.protocol_fee_x} != {lb_expected['protocol_fee']['amount_x']}")
    if pool.protocol_fee_y != int(lb_expected["protocol_fee"]["amount_y"]):
        problems.append(f"{label} protocol_fee_y {pool.protocol_fee_y} != {lb_expected['protocol_fee']['amount_y']}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("records", type=pathlib.Path)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    layout = IdlLayout(http_json(IDL_URL))
    records = json.loads(args.records.read_text())
    add = records[0]
    lb_pre, arrays_pre = decode_state(layout, add["pre"])
    pool = build_pool(lb_pre, arrays_pre)
    position = Position.open(add["lower_bin_id"], add["width"])
    used_x, used_y = position.deposit(pool, int(add["amount_x"]), int(add["amount_y"]), "spot")
    user_before = add["user_before"]
    user_after = add["user_after"]
    delta_x = int(user_before["x"]) - int(user_after["x"])
    delta_y = int(user_before["y"]) - int(user_after["y"])

    program_position = layout.decode_struct("PositionV2", base64.b64decode(add["position"]), 8)
    program_shares = [int(s) for s in program_position["liquidity_shares"]]

    problems = []
    if used_x != delta_x:
        problems.append(f"depot X utilise {used_x} != {delta_x}")
    if used_y != delta_y:
        problems.append(f"depot Y utilise {used_y} != {delta_y}")
    for i in range(add["width"]):
        mine = position.shares[i]
        theirs = program_shares[i]
        if mine != theirs:
            problems.append(f"parts bin {add['lower_bin_id'] + i}: {mine} != {theirs}")
    problems += compare_lb(pool, layout.decode_struct("LbPair", base64.b64decode(add["post"]["lb_pair"]), 8), "depot")
    problems += compare_bins(pool, decode_state(layout, add["post"])[1], "depot")
    print(f"depot : X utilise {used_x} (programme {delta_x}) | Y utilise {used_y} (programme {delta_y})")
    print(f"        parts identiques: {sum(1 for i in range(add['width']) if position.shares[i] == program_shares[i])}/{add['width']}")

    swap_number = 0
    for record in records[1:]:
        stage = record.get("stage", "swap")
        if stage == "swap":
            lb_post = layout.decode_struct("LbPair", base64.b64decode(record["post"]["lb_pair"]), 8)
            result = pool.swap(int(record["amount_in_requested"]), bool(record["swap_for_y"]), now=record.get("timestamp", record["pre"]["timestamp"]))
            problems += compare_lb(pool, lb_post, f"swap {swap_number}")
            problems += compare_bins(pool, decode_state(layout, record["post"])[1], f"swap {swap_number}")
            if result.amount_in != int(record["amount_in_consumed"]):
                problems.append(f"swap {swap_number} amount_in {result.amount_in} != {record['amount_in_consumed']}")
            if result.amount_out != int(record["amount_out"]):
                problems.append(f"swap {swap_number} amount_out {result.amount_out} != {record['amount_out']}")
            print(f"swap {swap_number}: consomme {result.amount_in} | sorti {result.amount_out}")
            swap_number += 1
        elif stage == "claim":
            fx, fy = position.claim_fees(pool)
            claimed_x = int(record["user_after"]["x"]) - int(record["user_before"]["x"])
            claimed_y = int(record["user_after"]["y"]) - int(record["user_before"]["y"])
            if fx != claimed_x:
                problems.append(f"claim X {fx} != {claimed_x}")
            if fy != claimed_y:
                problems.append(f"claim Y {fy} != {claimed_y}")
            print(f"claim: X {fx} (programme {claimed_x}) | Y {fy} (programme {claimed_y})")
        elif stage == "remove":
            out_x, out_y = position.withdraw_all(pool)
            got_x = int(record["user_after"]["x"]) - int(record["user_before"]["x"])
            got_y = int(record["user_after"]["y"]) - int(record["user_before"]["y"])
            if out_x != got_x:
                problems.append(f"retrait X {out_x} != {got_x}")
            if out_y != got_y:
                problems.append(f"retrait Y {out_y} != {got_y}")
            problems += compare_bins(pool, decode_state(layout, record["post"])[1], "retrait")
            print(f"retrait: X {out_x} (programme {got_x}) | Y {out_y} (programme {got_y})")

    if args.verbose:
        for problem in problems[:80]:
            print("  ECART:", problem)
    print(f"\nEcarts: {len(problems)}")
    if problems:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
