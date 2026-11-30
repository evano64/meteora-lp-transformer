import unittest

from meteora_lp.chain import (
    BIN_ARRAY_RENT,
    FeeModel,
    INIT_BIN_ARRAY_TX,
    OPEN_POSITION_TXS,
    POSITION_RENT,
    rent_exempt_minimum,
)
from meteora_lp.dlmm.pool import LbPool, PoolParams
from meteora_lp.dlmm.position import Position
from meteora_lp.dlmm.strategy import BPS, bin_weights_bps


class StrategyTests(unittest.TestCase):
    def test_two_sided_shapes_sum_to_full_weight(self):
        bin_ids = list(range(-10, 11))
        for shape in ("spot", "curve", "bidask"):
            with self.subTest(shape=shape):
                xs, ys = bin_weights_bps(shape, bin_ids, active_id=0)
                self.assertEqual(sum(xs), BPS)
                self.assertEqual(sum(ys), BPS)
                self.assertTrue(all(x >= 0 for x in xs) and all(y >= 0 for y in ys))

    def test_side_composition(self):
        bin_ids = list(range(-5, 6))
        xs, ys = bin_weights_bps("curve", bin_ids, active_id=0)
        for bin_id, x, y in zip(bin_ids, xs, ys):
            if bin_id < 0:
                self.assertEqual(x, 0)
            if bin_id > 0:
                self.assertEqual(y, 0)

    def test_curve_peaks_at_active_and_bidask_at_edges(self):
        bin_ids = list(range(-20, 21))
        xs_curve, ys_curve = bin_weights_bps("curve", bin_ids, active_id=0)
        xs_ask, ys_ask = bin_weights_bps("bidask", bin_ids, active_id=0)
        active = bin_ids.index(0)
        self.assertEqual(max(range(len(bin_ids)), key=lambda i: xs_curve[i] + ys_curve[i]), active)
        self.assertGreater(xs_ask[-1], xs_ask[active])

    def test_one_sided_above_only_holds_x(self):
        bin_ids = list(range(5, 15))
        for shape in ("spot", "curve", "bidask"):
            xs, ys = bin_weights_bps(shape, bin_ids, active_id=0)
            self.assertEqual(sum(ys), 0)
            self.assertLessEqual(sum(xs), BPS)
            self.assertGreater(sum(xs), BPS - 10)

    def test_unsorted_bins_rejected(self):
        with self.assertRaises(ValueError):
            bin_weights_bps("spot", [2, 1], active_id=0)


class PositionTests(unittest.TestCase):
    def make_pool(self) -> LbPool:
        return LbPool(PoolParams(bin_step=100, base_factor=2500), active_id=0, now=0)

    def test_deposit_then_withdraw_without_trades_returns_inventory(self):
        pool = self.make_pool()
        position = Position.open(-10, 21)
        used_x, used_y = position.deposit(pool, 10**12, 10**12, "spot")
        self.assertGreater(used_x, 0)
        self.assertGreater(used_y, 0)
        out_x, out_y = position.withdraw_all(pool)
        self.assertLessEqual(out_x, used_x)
        self.assertLessEqual(out_y, used_y)
        self.assertGreater(out_x, used_x * 999 // 1000)
        self.assertGreater(out_y, used_y * 999 // 1000)
        self.assertEqual(pool.reserve_x, used_x - out_x)

    def test_fees_split_pro_rata_between_positions(self):
        pool = self.make_pool()
        a = Position.open(-5, 11)
        b = Position.open(-5, 11)
        a.deposit(pool, 10**12, 10**12, "spot")
        b.deposit(pool, 10**12, 10**12, "spot")
        pool.swap(10**11, swap_for_y=True, now=10)
        fa, _ = a.claim_fees(pool)
        fb, _ = b.claim_fees(pool)
        self.assertGreater(fa, 0)
        self.assertLessEqual(abs(fa - fb), max(fa, fb) // 100 + 2)

    def test_new_deposit_does_not_earn_past_fees(self):
        pool = self.make_pool()
        first = Position.open(-5, 11)
        first.deposit(pool, 10**12, 10**12, "spot")
        pool.swap(10**11, swap_for_y=True, now=10)
        late = Position.open(-5, 11)
        late.deposit(pool, 10**12, 10**12, "spot")
        fees_late, _ = late.claim_fees(pool)
        self.assertLessEqual(fees_late, 2)

    def test_position_out_of_range_earns_nothing(self):
        pool = self.make_pool()
        position = Position.open(10, 5)
        position.deposit(pool, 10**12, 0, "spot")
        pool.swap(10**9, swap_for_y=True, now=10)
        fx, fy = position.claim_fees(pool)
        self.assertEqual((fx, fy), (0, 0))


class ChainCostTests(unittest.TestCase):
    def test_rent_matches_onchain_bin_array(self):
        self.assertEqual(rent_exempt_minimum(10_136), 71_437_440)
        self.assertEqual(BIN_ARRAY_RENT, 71_437_440)

    def test_position_rent(self):
        self.assertEqual(POSITION_RENT, (128 + 8_120) * 6_960)

    def test_priority_fee_is_ceiling_of_cu_price(self):
        model = FeeModel(priority_micro_lamports_per_cu=100_000)
        cost = model.tx_cost(OPEN_POSITION_TXS[1])
        self.assertEqual(cost, 5_000 + 26_158)
        self.assertEqual(FeeModel(priority_micro_lamports_per_cu=1).tx_cost(OPEN_POSITION_TXS[0]), 5_000 + 1)

    def test_compute_units_are_measured_onchain(self):
        self.assertEqual(OPEN_POSITION_TXS[0].compute_units, 10_288)
        self.assertEqual(OPEN_POSITION_TXS[1].compute_units, 261_575)
        self.assertEqual(INIT_BIN_ARRAY_TX.compute_units, 211_868)


if __name__ == "__main__":
    unittest.main()
