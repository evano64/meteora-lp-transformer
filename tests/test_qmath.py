import json
import pathlib
import unittest

from meteora_lp.dlmm.qmath import (
    ONE,
    bin_array_index,
    mul_div,
    mul_shr,
    price_from_id,
    shl_div,
)

FIXTURE = pathlib.Path(__file__).parent / "fixtures" / "onchain_bin_prices.json"


class OnchainPriceTests(unittest.TestCase):
    def test_prices_match_onchain_bit_for_bit(self):
        points = json.loads(FIXTURE.read_text())
        self.assertGreater(len(points), 300)
        for point in points:
            with self.subTest(bin_step=point["bin_step"], bin_id=point["bin_id"]):
                self.assertEqual(
                    price_from_id(point["bin_id"], point["bin_step"]), int(point["price"])
                )


class ArithmeticTests(unittest.TestCase):
    def test_price_of_bin_zero_is_one(self):
        self.assertEqual(price_from_id(0, 25), ONE)

    def test_opposite_bins_are_inverse(self):
        for bin_step in (1, 25, 100):
            up = price_from_id(500, bin_step)
            down = price_from_id(-500, bin_step)
            self.assertAlmostEqual(up * down / (ONE * ONE), 1.0, places=9)

    def test_mul_div_rounding(self):
        self.assertEqual(mul_div(7, 3, 2), 10)
        self.assertEqual(mul_div(7, 3, 2, round_up=True), 11)
        self.assertEqual(mul_shr(3, ONE, 64, round_up=True), 3)
        self.assertEqual(shl_div(1, 3 * ONE, 64, round_up=True), 1)

    def test_bin_array_index_is_floor(self):
        self.assertEqual(bin_array_index(0), 0)
        self.assertEqual(bin_array_index(69), 0)
        self.assertEqual(bin_array_index(70), 1)
        self.assertEqual(bin_array_index(-1), -1)
        self.assertEqual(bin_array_index(-70), -1)
        self.assertEqual(bin_array_index(-71), -2)


if __name__ == "__main__":
    unittest.main()
