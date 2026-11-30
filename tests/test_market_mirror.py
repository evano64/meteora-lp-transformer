import unittest

import numpy as np

from meteora_lp.market import mirror_path, sample_garch, sample_market


class MirrorTests(unittest.TestCase):
    def test_mean_reverting_mirror_is_exact_sign_flip(self):
        checked = 0
        for seed in range(60):
            path = sample_market(np.random.default_rng(seed), 300, mean_reversion_prob=1.0)
            self.assertTrue(path.params["mean_reverting"])
            checked += 1
            np.testing.assert_allclose(mirror_path(path).log_price, -path.log_price)
        self.assertEqual(checked, 60)

    def test_default_market_has_no_mean_reverting_regime(self):
        flags = [sample_market(np.random.default_rng(seed), 50).params["mean_reverting"] for seed in range(200)]
        self.assertFalse(any(flags))

    def test_mirror_preserves_martingale_price(self):
        values, mirrored = [], []
        for seed in range(400):
            path = sample_market(np.random.default_rng(20_000 + seed), 240)
            if path.params["mean_reverting"]:
                continue
            values.append(np.exp(path.log_price[-1]))
            mirrored.append(np.exp(mirror_path(path).log_price[-1]))
        self.assertGreater(len(values), 100)
        self.assertLess(abs(np.mean(values) - 1.0), 0.15)
        self.assertLess(abs(np.mean(mirrored) - 1.0), 0.15)

    def test_mirror_flag_is_recorded(self):
        path = sample_market(np.random.default_rng(3), 100)
        self.assertFalse(path.params["mirrored"])
        self.assertTrue(mirror_path(path).params["mirrored"])




class GarchGeneratorTests(unittest.TestCase):
    def test_shapes_and_finiteness(self):
        path = sample_garch(np.random.default_rng(5), 400)
        self.assertEqual(path.log_price.shape, (401,))
        self.assertTrue(np.isfinite(path.log_price).all())
        self.assertTrue((path.sigma > 0).all())
        self.assertTrue((path.activity > 0).all())

    def test_deterministic_given_seed(self):
        a = sample_garch(np.random.default_rng(7), 200)
        b = sample_garch(np.random.default_rng(7), 200)
        np.testing.assert_array_equal(a.log_price, b.log_price)

    def test_martingale_price(self):
        ends = [np.exp(sample_garch(np.random.default_rng(30_000 + s), 240).log_price[-1]) for s in range(300)]
        self.assertLess(abs(float(np.mean(ends)) - 1.0), 0.15)


if __name__ == "__main__":
    unittest.main()
