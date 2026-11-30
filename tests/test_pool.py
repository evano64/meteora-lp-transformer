import unittest

from meteora_lp.dlmm.pool import LbPool, PoolParams, compute_fee_from_amount
from meteora_lp.dlmm.position import Position
from meteora_lp.dlmm.qmath import ONE, price_from_id


def make_pool(**overrides) -> LbPool:
    params = PoolParams(bin_step=100, base_factor=2500, **overrides)
    return LbPool(params, active_id=0, now=0)


def fill_bin(pool: LbPool, bin_id: int, amount_x: int, amount_y: int, shares: int = 1_000_000 << 64) -> None:
    b = pool.bin(bin_id)
    b.amount_x += amount_x
    b.amount_y += amount_y
    b.liquidity_supply += shares
    pool.reserve_x += amount_x
    pool.reserve_y += amount_y


def reserves_identity_gap(pool: LbPool) -> tuple[int, int]:
    bins_x = sum(b.amount_x for b in pool.bins.values())
    bins_y = sum(b.amount_y for b in pool.bins.values())
    gap_x = pool.reserve_x - (bins_x + pool.protocol_fee_x + pool.lp_fee_x - pool.claimed_fee_x)
    gap_y = pool.reserve_y - (bins_y + pool.protocol_fee_y + pool.lp_fee_y - pool.claimed_fee_y)
    return gap_x, gap_y


class FeeFormulaTests(unittest.TestCase):
    def test_base_fee_rate_matches_documented_formula(self):
        params = PoolParams(bin_step=100, base_factor=2500)
        self.assertEqual(params.base_fee_rate, 2_500_000)
        self.assertEqual(PoolParams(bin_step=1, base_factor=10000).base_fee_rate, 100_000)

    def test_variable_fee_rate(self):
        params = PoolParams(bin_step=100, base_factor=2500, variable_fee_control=7500)
        self.assertEqual(params.variable_fee_rate(100_000), 7_500_000)
        self.assertEqual(params.total_fee_rate(100_000), 10_000_000)
        self.assertEqual(params.variable_fee_rate(0), 0)

    def test_total_fee_is_capped_at_ten_percent(self):
        params = PoolParams(bin_step=400, base_factor=50000, variable_fee_control=120000)
        self.assertEqual(params.total_fee_rate(350_000), 100_000_000)

    def test_fee_on_gross_amount_is_ceiling(self):
        self.assertEqual(compute_fee_from_amount(1_000_000, 2_500_000), 2_500)
        self.assertEqual(compute_fee_from_amount(1, 2_500_000), 1)


class SwapTests(unittest.TestCase):
    def test_single_bin_swap_consumes_bin_and_keeps_active_id(self):
        pool = make_pool()
        fill_bin(pool, 0, amount_x=0, amount_y=10_000_000_000)
        price = price_from_id(0, 100)
        amount_in = 1_000_000
        result = pool.swap(amount_in, swap_for_y=True, now=10)
        fee = result.lp_fee + result.protocol_fee
        self.assertEqual(result.active_id, 0)
        self.assertEqual(result.bins_crossed, 1)
        self.assertEqual(result.amount_in, amount_in)
        self.assertEqual(fee, compute_fee_from_amount(amount_in, 2_500_000))
        self.assertEqual(result.amount_out, (price * (amount_in - fee)) >> 64)
        self.assertEqual(pool.bins[0].amount_x, amount_in - fee)
        self.assertEqual(reserves_identity_gap(pool), (0, 0))

    def test_swap_crosses_bins_and_moves_active_id_down(self):
        pool = make_pool()
        for bin_id in (0, -1, -2):
            fill_bin(pool, bin_id, amount_x=0, amount_y=1_000)
        result = pool.swap(10**12, swap_for_y=True, now=10)
        self.assertEqual(result.active_id, -3)
        self.assertEqual(result.bins_crossed, 3)
        self.assertEqual(reserves_identity_gap(pool), (0, 0))

    def test_stop_bin_is_respected(self):
        pool = make_pool()
        for bin_id in (0, 1, 2, 3):
            fill_bin(pool, bin_id, amount_x=1_000, amount_y=0)
        result = pool.swap(10**15, swap_for_y=False, now=10, stop_bin_id=2)
        self.assertEqual(result.active_id, 2)
        self.assertEqual(pool.bins[2].amount_x, 1_000)

    def test_volatility_accumulator_grows_with_bins_crossed(self):
        pool = make_pool(filter_period=0, decay_period=10_000)
        for bin_id in (0, -1, -2, -3):
            fill_bin(pool, bin_id, amount_x=0, amount_y=10)
        pool.swap(10**12, swap_for_y=True, now=100)
        self.assertEqual(pool.volatility_accumulator, 3 * 10_000)

    def test_fee_on_output_mode(self):
        pool = make_pool(collect_fee_mode=1)
        fill_bin(pool, 0, amount_x=0, amount_y=10**12)
        result = pool.swap(10**9, swap_for_y=True, now=10)
        self.assertGreater(result.lp_fee + result.protocol_fee, 0)
        self.assertEqual(pool.protocol_fee_y + pool.lp_fee_y, result.lp_fee + result.protocol_fee)
        self.assertEqual(reserves_identity_gap(pool), (0, 0))


class ConservationTests(unittest.TestCase):
    def test_reserves_identity_after_mixed_flow(self):
        pool = make_pool()
        position = Position.open(-10, 21)
        position.deposit(pool, 10**12, 10**12, "spot")
        other = Position.open(-5, 11)
        other.deposit(pool, 10**11, 10**11, "curve")
        for i in range(40):
            pool.swap(10**9 + i * 1000, swap_for_y=(i % 2 == 0), now=60 * i)
        self.assertEqual(reserves_identity_gap(pool), (0, 0))
        claimed_x, claimed_y = position.claim_fees(pool)
        self.assertGreater(claimed_x + claimed_y, 0)
        self.assertEqual(reserves_identity_gap(pool), (0, 0))


if __name__ == "__main__":
    unittest.main()
