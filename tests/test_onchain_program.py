"""Tests de non-regression contre le vrai programme DLMM execute dans LiteSVM.

Les fixtures (tests/fixtures/simcheck) ont ete produites par:
  - scripts/fetch_pool_snapshot.py  : snapshot d'un pool mainnet + ELF du programme deploye
  - vendor/simcheck (Rust/LiteSVM)  : execution de swaps, depot, claim_fee, retrait
  - scripts/verify_*.py             : comparaison avec le moteur Python

Ces tests verifient les proprietes exactes demontrees :
  - 12/12 swaps identiques champ par champ ;
  - emission de parts exacte (formule valeur Q64.64) ;
  - reclamation de frais exacte ;
  - retrait exact.
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.dlmm.pool import Bin, LbPool, PoolParams  # noqa: E402
from meteora_lp.dlmm.position import Position, _mint_shares  # noqa: E402
from meteora_lp.dlmm.qmath import price_from_id  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "simcheck"
LAYOUT = IdlLayout(json.loads((FIXTURES / "dlmm_idl.json").read_text()))


def decode_state(state: dict) -> tuple[dict, dict[int, dict]]:
    lb = LAYOUT.decode_struct("LbPair", base64.b64decode(state["lb_pair"]), 8)
    arrays = {}
    for raw in state["bin_arrays"].values():
        array = LAYOUT.decode_struct("BinArray", base64.b64decode(raw), 8)
        arrays[array["index"]] = array
    return lb, arrays


def flat_bins(arrays: dict[int, dict]) -> dict[int, dict]:
    return {index * 70 + i: b for index, a in arrays.items() for i, b in enumerate(a["bins"])}


def build_pool(lb: dict, arrays: dict[int, dict]) -> LbPool:
    p = lb["parameters"]
    v = lb["v_parameters"]
    pool = LbPool(
        PoolParams(
            bin_step=lb["bin_step"], base_factor=p["base_factor"], filter_period=p["filter_period"],
            decay_period=p["decay_period"], reduction_factor=p["reduction_factor"],
            variable_fee_control=p["variable_fee_control"], max_volatility_accumulator=p["max_volatility_accumulator"],
            protocol_share=p["protocol_share"], base_fee_power_factor=p["base_fee_power_factor"],
            collect_fee_mode=p["collect_fee_mode"],
        ),
        active_id=lb["active_id"],
        now=v["last_update_timestamp"],
    )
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


def state_problems(pool: LbPool, lb_expected: dict, arrays_expected: dict[int, dict]) -> list[str]:
    problems = []
    if pool.active_id != lb_expected["active_id"]:
        problems.append(f"active_id {pool.active_id} != {lb_expected['active_id']}")
    for field, attr in (
        ("volatility_accumulator", "volatility_accumulator"),
        ("volatility_reference", "volatility_reference"),
        ("index_reference", "index_reference"),
        ("last_update_timestamp", "last_update_timestamp"),
    ):
        if getattr(pool, attr) != lb_expected["v_parameters"][field]:
            problems.append(f"{field} {getattr(pool, attr)} != {lb_expected['v_parameters'][field]}")
    if pool.protocol_fee_x != int(lb_expected["protocol_fee"]["amount_x"]):
        problems.append("protocol_fee_x")
    if pool.protocol_fee_y != int(lb_expected["protocol_fee"]["amount_y"]):
        problems.append("protocol_fee_y")
    for index, array in arrays_expected.items():
        for i, expected in enumerate(array["bins"]):
            bin_id = index * 70 + i
            mine = pool.bins.get(bin_id)
            for field, attr in (
                ("amount_x", "amount_x"), ("amount_y", "amount_y"),
                ("liquidity_supply", "liquidity_supply"),
                ("fee_amount_x_per_token_stored", "fee_x_per_share"),
                ("fee_amount_y_per_token_stored", "fee_y_per_share"),
            ):
                want = int(expected[field])
                got = getattr(mine, attr) if mine is not None else 0
                if want != got:
                    problems.append(f"bin {bin_id} {field}: {got} != {want}")
    return problems


class SwapAgainstProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads((FIXTURES / "swaps.json").read_text())

    def test_all_swaps_match_exactly(self):
        self.assertEqual(len(self.records), 12)
        for number, record in enumerate(self.records):
            with self.subTest(swap=number):
                lb_pre, arrays_pre = decode_state(record["pre"])
                lb_post, arrays_post = decode_state(record["post"])
                pool = build_pool(lb_pre, arrays_pre)
                result = pool.swap(int(record["amount_in_requested"]), bool(record["swap_for_y"]), now=record["timestamp"])
                self.assertEqual(result.amount_in, int(record["amount_in_consumed"]))
                self.assertEqual(result.amount_out, int(record["amount_out"]))
                self.assertEqual(state_problems(pool, lb_post, arrays_post), [])


class PositionAgainstProgramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads((FIXTURES / "positions.json").read_text())
        cls.add = cls.records[0]
        cls.claim = next(r for r in cls.records if r.get("stage") == "claim")
        cls.remove = next(r for r in cls.records if r.get("stage") == "remove")
        cls.pre_add = flat_bins(decode_state(cls.add["pre"])[1])
        cls.post_add = flat_bins(decode_state(cls.add["post"])[1])
        cls.position_add = LAYOUT.decode_struct("PositionV2", base64.b64decode(cls.add["position"]), 8)
        cls.position_claim = LAYOUT.decode_struct("PositionV2", base64.b64decode(cls.claim["position"]), 8)
        cls.pre_claim = flat_bins(decode_state(cls.claim["pre"])[1])
        cls.pre_remove = flat_bins(decode_state(cls.remove["pre"])[1])
        cls.lb = decode_state(cls.add["pre"])[0]

    def test_mint_formula_is_exact_on_program_amounts(self):
        lower, width = self.add["lower_bin_id"], self.add["width"]
        step = self.lb["bin_step"]
        checked = 0
        for i, bin_id in enumerate(range(lower, lower + width)):
            pre = self.pre_add[bin_id]
            post = self.post_add[bin_id]
            dx = int(post["amount_x"]) - int(pre["amount_x"])
            dy = int(post["amount_y"]) - int(pre["amount_y"])
            bin_state = Bin(amount_x=int(pre["amount_x"]), amount_y=int(pre["amount_y"]), liquidity_supply=int(pre["liquidity_supply"]))
            shares, _, _ = _mint_shares(bin_state, price_from_id(bin_id, step), dx, dy)
            self.assertEqual(shares, int(self.position_add["liquidity_shares"][i]), f"bin {bin_id}")
            checked += 1
        self.assertEqual(checked, width)

    def test_deposit_value_rule_and_residual(self):
        lb_pre = decode_state(self.add["pre"])[0]
        pool = build_pool(lb_pre, decode_state(self.add["pre"])[1])
        position = Position.open(self.add["lower_bin_id"], self.add["width"])
        used_x, used_y = position.deposit(pool, int(self.add["amount_x"]), int(self.add["amount_y"]), "spot")
        program_x = int(self.add["user_before"]["x"]) - int(self.add["user_after"]["x"])
        program_y = int(self.add["user_before"]["y"]) - int(self.add["user_after"]["y"])
        self.assertEqual(used_y, program_y)
        self.assertLess(abs(used_x - program_x) / program_x, 1e-6)
        active = lb_pre["active_id"]
        values = []
        for bin_id in range(self.add["lower_bin_id"], self.add["lower_bin_id"] + self.add["width"]):
            dx = int(self.post_add[bin_id]["amount_x"]) - int(self.pre_add[bin_id]["amount_x"])
            dy = int(self.post_add[bin_id]["amount_y"]) - int(self.pre_add[bin_id]["amount_y"])
            price = price_from_id(bin_id, self.lb["bin_step"])
            values.append((dx * price + (dy << 64)) / (1 << 64))
        lower_bins = [v for b, v in zip(range(self.add["lower_bin_id"], self.add["lower_bin_id"] + self.add["width"]), values) if b < active]
        self.assertTrue(all(abs(v - 4866487) < 1e-9 for v in lower_bins))

    def test_claim_formula_is_exact(self):
        lower, width = self.add["lower_bin_id"], self.add["width"]
        total_x = total_y = 0
        for i, bin_id in enumerate(range(lower, lower + width)):
            share = int(self.position_add["liquidity_shares"][i])
            delta_x = int(self.pre_claim[bin_id]["fee_amount_x_per_token_stored"]) - int(self.post_add[bin_id]["fee_amount_x_per_token_stored"])
            delta_y = int(self.pre_claim[bin_id]["fee_amount_y_per_token_stored"]) - int(self.post_add[bin_id]["fee_amount_y_per_token_stored"])
            if share and (delta_x or delta_y):
                total_x += ((share >> 64) * delta_x) >> 64
                total_y += ((share >> 64) * delta_y) >> 64
        claimed_x = int(self.claim["user_after"]["x"]) - int(self.claim["user_before"]["x"])
        claimed_y = int(self.claim["user_after"]["y"]) - int(self.claim["user_before"]["y"])
        self.assertEqual((total_x, total_y), (claimed_x, claimed_y))

    def test_withdraw_formula_is_exact(self):
        lower, width = self.add["lower_bin_id"], self.add["width"]
        out_x = out_y = 0
        for i, bin_id in enumerate(range(lower, lower + width)):
            share = int(self.position_claim["liquidity_shares"][i])
            supply = int(self.pre_remove[bin_id]["liquidity_supply"])
            if share and supply:
                out_x += share * int(self.pre_remove[bin_id]["amount_x"]) // supply
                out_y += share * int(self.pre_remove[bin_id]["amount_y"]) // supply
        got_x = int(self.remove["user_after"]["x"]) - int(self.remove["user_before"]["x"])
        got_y = int(self.remove["user_after"]["y"]) - int(self.remove["user_before"]["y"])
        self.assertEqual((out_x, out_y), (got_x, got_y))


if __name__ == "__main__":
    unittest.main()
