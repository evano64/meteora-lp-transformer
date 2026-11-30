"""Tests unitaires des features v2.

Les tests construisent des marches synthetiques et des positions simples, sans
dependre de ``env.py`` ni d'un dataset. Ils verifient les shapes, les signes, les
formules, les regimes, les valeurs extremes et la gestion des NaN.
"""

from __future__ import annotations

import math
import unittest

import numpy as np

from meteora_lp.dlmm.pool import LbPool, PoolParams
from meteora_lp.dlmm.position import Position
from meteora_lp.features_v2 import (
    DEFAULT_NORMALIZATION,
    FEATURE_GROUPS,
    FEATURE_NAMES_V2,
    N_FEATURES_V2,
    FeatureConfigV2,
    FeatureExtractorV2,
    FeatureVector,
    MarketState,
    NormalizationStats,
    PoolState,
    PositionState,
    estimate_entry_cost_sol,
    extract_features_v2,
    fit_normalization,
    normalize_features,
    normalization_from_dict,
    normalization_to_dict,
    vectorize,
)


def price_path(log_returns: list[float], start: float = 100.0) -> list[float]:
    prices = [start]
    for value in log_returns:
        prices.append(prices[-1] * math.exp(value))
    return prices


def feed_prices(
    prices: list[float],
    *,
    volumes: list[float] | None = None,
    tvl: float = 1000.0,
    fee_rate: float = 0.01,
    bin_step: int = 100,
    active_bin: int | None = 0,
    bins: dict[int, float] | None = None,
    position: PositionState | None = None,
    default_capital: float = 100.0,
    high: float | None = None,
) -> tuple[FeatureVector, FeatureExtractorV2]:
    extractor = FeatureExtractorV2(default_capital_sol=default_capital)
    result: FeatureVector | None = None
    for index, price in enumerate(prices):
        volume = volumes[index] if volumes is not None else 10.0
        result = extractor.update(
            MarketState(
                price=price,
                volume_sol=volume,
                tvl_sol=tvl,
                fee_rate=fee_rate,
                bin_step=bin_step,
                active_bin=active_bin,
                bins=bins,
                high=price if high is None else high,
            ),
            position=position,
        )
    assert result is not None
    return result, extractor


class FeatureSchemaTests(unittest.TestCase):
    def test_names_and_groups_are_consistent(self):
        self.assertEqual(len(FEATURE_NAMES_V2), N_FEATURES_V2)
        self.assertEqual(len(set(FEATURE_NAMES_V2)), N_FEATURES_V2)
        grouped = {name for names in FEATURE_GROUPS.values() for name in names}
        self.assertEqual(grouped, set(FEATURE_NAMES_V2))

    def test_vector_shape_and_dict_roundtrip(self):
        features = FeatureVector.from_mapping({"ret_1": 0.5, "vol_fast": 0.2})
        self.assertEqual(features.values.shape, (N_FEATURES_V2,))
        self.assertTrue(np.isfinite(features.values).all())
        self.assertEqual(features["ret_1"], 0.5)
        self.assertEqual(features["vol_fast"], 0.2)
        self.assertEqual(features.as_dict()["ret_1"], 0.5)
        self.assertEqual(len(features), N_FEATURES_V2)
        np.testing.assert_allclose(vectorize(features), features.values)
        np.testing.assert_allclose(vectorize(features.as_dict()), features.values)

    def test_vectorize_mapping_order_and_missing_values(self):
        values = vectorize({"ret_1": 1.25, "inconnu": 99.0})
        self.assertEqual(values.shape, (N_FEATURES_V2,))
        self.assertEqual(values[FEATURE_NAMES_V2.index("ret_1")], 1.25)
        self.assertEqual(values.sum(), 1.25)
        with self.assertRaises(ValueError):
            vectorize([1.0, 2.0])

    def test_extract_function_and_reset(self):
        extractor = FeatureExtractorV2()
        first = extract_features_v2(100.0, extractor=extractor)
        self.assertEqual(first["ret_1"], 0.0)
        second = extract_features_v2(101.0, extractor=extractor)
        self.assertGreater(second["ret_1"], 0.0)
        extractor.reset()
        third = extractor.update(MarketState(price=50.0))
        self.assertEqual(third["ret_1"], 0.0)
        self.assertEqual(third["ret_3"], 0.0)


class MomentumAndVolatilityTests(unittest.TestCase):
    def test_signed_returns_up_and_down(self):
        up, _ = feed_prices(price_path([0.001] * 60))
        for name, expected in (
            ("ret_1", 0.001),
            ("ret_3", 0.003),
            ("ret_12", 0.012),
            ("ret_48", 0.048),
        ):
            self.assertAlmostEqual(up[name], expected, places=10)
        self.assertAlmostEqual(up["ret_accel"], 0.0, places=12)

        down, _ = feed_prices(price_path([-0.001] * 60))
        for name in ("ret_1", "ret_3", "ret_12", "ret_48"):
            self.assertLess(down[name], 0.0)
        self.assertAlmostEqual(down["ret_accel"], 0.0, places=12)

    def test_returns_are_zero_during_warmup(self):
        features, _ = feed_prices([100.0, 101.0, 102.0])
        self.assertAlmostEqual(features["ret_1"], math.log(102.0 / 101.0), places=10)
        self.assertEqual(features["ret_3"], 0.0)
        self.assertEqual(features["ret_12"], 0.0)
        self.assertEqual(features["ret_48"], 0.0)

    def test_drawdown_from_recent_high(self):
        features, _ = feed_prices([100.0, 110.0, 120.0, 90.0])
        self.assertAlmostEqual(features["drawdown_recent"], 90.0 / 120.0 - 1.0, places=10)
        at_high, _ = feed_prices([100.0, 110.0, 120.0])
        self.assertEqual(at_high["drawdown_recent"], 0.0)

    def test_drawdown_uses_high_field(self):
        extractor = FeatureExtractorV2()
        extractor.update(MarketState(price=100.0, high=150.0))
        features = extractor.update(MarketState(price=120.0, high=120.0))
        self.assertAlmostEqual(features["drawdown_recent"], 120.0 / 150.0 - 1.0, places=10)

    def test_ewma_volatility_reacts_to_a_spike(self):
        calm_returns = [0.0001 if index % 2 == 0 else -0.0001 for index in range(60)]
        calm, _ = feed_prices(price_path(calm_returns))
        self.assertLess(calm["vol_fast"], 0.001)
        self.assertLess(calm["vol_slow"], 0.001)

        spike = calm_returns + [-0.05, 0.05, -0.05, 0.05, -0.05]
        stressed, _ = feed_prices(price_path(spike))
        self.assertGreater(stressed["vol_fast"], stressed["vol_slow"])
        self.assertGreater(stressed["vol_fast"], 0.01)
        self.assertGreaterEqual(stressed["vol_ratio"], 1.0)


class FlowAndLiquidityTests(unittest.TestCase):
    def test_volume_turnover_and_fee_yield(self):
        features, _ = feed_prices(
            [100.0] * 48,
            volumes=[10.0] * 48,
            tvl=1000.0,
            fee_rate=0.01,
        )
        self.assertAlmostEqual(features["volume_sol_log"], math.log1p(10.0), places=10)
        self.assertAlmostEqual(features["volume_rel"], 1.0, places=10)
        self.assertAlmostEqual(features["turnover_24h"], 2.88, places=10)
        self.assertAlmostEqual(features["fee_yield_bar"], 1e-4, places=12)
        self.assertAlmostEqual(features["fee_yield_24h"], 0.0288, places=10)
        self.assertAlmostEqual(features["tvl_sol_log"], math.log1p(1000.0), places=10)

    def test_volume_relative_detects_a_burst(self):
        features, _ = feed_prices([100.0] * 48, volumes=[10.0] * 47 + [30.0])
        self.assertGreater(features["volume_rel"], 1.0)
        features, _ = feed_prices([100.0] * 48, volumes=[10.0] * 47 + [1.0])
        self.assertLess(features["volume_rel"], 1.0)

    def test_liquidity_concentration_and_hhi(self):
        near_bins = {bin_id: 1.0 for bin_id in range(-5, 6)}
        near, _ = feed_prices([100.0] * 48, bins=near_bins)
        self.assertAlmostEqual(near["liq_near_frac"], 1.0, places=10)
        self.assertAlmostEqual(near["liq_hhi"], 1.0 / 11.0, places=10)
        self.assertAlmostEqual(near["liq_total_value_log"], math.log1p(11.0), places=10)

        far_bins = {bin_id: 1.0 for bin_id in range(100, 111)}
        far, _ = feed_prices([100.0] * 48, bins=far_bins)
        self.assertEqual(far["liq_near_frac"], 0.0)
        self.assertAlmostEqual(far["liq_hhi"], 1.0 / 11.0, places=10)

    def test_raw_bin_tuples_are_normalized(self):
        bins = {0: (0, 0, 1 << 64), 1: (0, 0, 2 << 64), 2: (0, 0, 3 << 64)}
        features, _ = feed_prices([100.0] * 48, bins=bins)
        self.assertAlmostEqual(features["liq_total_value_log"], math.log1p(6.0), places=10)
        self.assertAlmostEqual(features["liq_near_frac"], 1.0, places=10)
        self.assertAlmostEqual(features["liq_hhi"], 14.0 / 36.0, places=10)

    def test_invalid_bins_are_ignored(self):
        bins = {0: float("nan"), 1: -5.0, 2: 1.0}
        features, _ = feed_prices([100.0] * 48, bins=bins)
        self.assertAlmostEqual(features["liq_total_value_log"], math.log1p(1.0), places=10)
        self.assertAlmostEqual(features["liq_hhi"], 1.0, places=10)

    def test_pool_state_supplies_liquidity_metadata(self):
        extractor = FeatureExtractorV2()
        pool = PoolState(
            active_bin=2,
            bin_step=100,
            bins={0: 1.0, 1: 1.0, 2: 2.0, 3: 1.0},
            tvl_sol=500.0,
            fee_rate=0.02,
        )
        features = extractor.update(MarketState(price=100.0, volume_sol=5.0), pool=pool)
        self.assertEqual(features["liq_near_frac"], 1.0)
        self.assertAlmostEqual(features["liq_hhi"], 7.0 / 25.0, places=10)
        self.assertAlmostEqual(features["tvl_sol_log"], math.log1p(500.0), places=10)
        self.assertAlmostEqual(features["fee_rate"], 0.02, places=10)


class PositionAndPortfolioTests(unittest.TestCase):
    def _position(self, lower: int, upper: int) -> PositionState:
        return PositionState(
            lower_bin=lower,
            upper_bin=upper,
            width=upper - lower + 1,
            token_amount=1.0,
            sol_amount=100.0,
            equity_sol=200.0,
            capital_sol=100.0,
        )

    def test_position_in_range_distance_and_side(self):
        in_range, _ = feed_prices(
            [100.0] * 48,
            active_bin=0,
            bins={0: 1.0},
            position=self._position(-10, 9),
        )
        self.assertEqual(in_range["has_position"], 1.0)
        self.assertEqual(in_range["in_range"], 1.0)
        self.assertEqual(in_range["pos_side"], 0.0)
        self.assertEqual(in_range["pos_dist_active_bins"], 0.0)
        self.assertAlmostEqual(in_range["pos_active_offset"], 0.5, places=10)
        self.assertEqual(in_range["pos_width_bins"], 20.0)
        self.assertAlmostEqual(
            in_range["pos_width_pct"], math.expm1(20 * math.log1p(0.01)), places=10
        )
        self.assertAlmostEqual(in_range["pos_value_frac"], 1.0, places=10)

        above, _ = feed_prices(
            [100.0] * 48,
            active_bin=15,
            bins={15: 1.0},
            position=self._position(-10, 9),
        )
        self.assertEqual(above["in_range"], 0.0)
        self.assertEqual(above["pos_side"], -1.0)
        self.assertEqual(above["pos_dist_active_bins"], 6.0)
        self.assertAlmostEqual(above["pos_dist_active_norm"], 0.3, places=10)
        self.assertAlmostEqual(above["pos_active_offset"], 1.25, places=10)

        below, _ = feed_prices(
            [100.0] * 48,
            active_bin=-15,
            bins={-15: 1.0},
            position=self._position(-10, 9),
        )
        self.assertEqual(below["in_range"], 0.0)
        self.assertEqual(below["pos_side"], 1.0)
        self.assertEqual(below["pos_dist_active_bins"], -5.0)
        self.assertAlmostEqual(below["pos_dist_active_norm"], -0.25, places=10)

    def test_no_position_is_neutral(self):
        features, _ = feed_prices([100.0] * 48, bins={0: 1.0})
        self.assertEqual(features["has_position"], 0.0)
        self.assertEqual(features["in_range"], 0.0)
        self.assertEqual(features["pos_side"], 0.0)
        self.assertEqual(features["pos_width_bins"], 0.0)
        self.assertEqual(features["pos_value_frac"], 0.0)
        self.assertEqual(features["pnl_cum"], 0.0)

    def test_inventory_fractions_and_imbalance(self):
        position = PositionState(
            lower_bin=-5,
            upper_bin=5,
            width=11,
            token_amount=10.0,
            sol_amount=5.0,
            wallet_sol=35.0,
            equity_sol=100.0,
            capital_sol=100.0,
        )
        features, _ = feed_prices([2.0] * 48, position=position)
        self.assertAlmostEqual(features["inv_token_frac"], 1.0 / 3.0, places=10)
        self.assertAlmostEqual(features["inv_sol_frac"], 2.0 / 3.0, places=10)
        self.assertAlmostEqual(features["inv_imbalance"], -1.0 / 3.0, places=10)
        self.assertAlmostEqual(features["pos_value_frac"], 0.25, places=10)
        self.assertAlmostEqual(
            features["inventory_token_log"], math.log1p(10.0), places=10
        )
        self.assertAlmostEqual(features["inventory_sol_log"], math.log1p(40.0), places=10)

    def test_pnl_drawdown_and_time_since_open(self):
        extractor = FeatureExtractorV2()
        pnl_path = (0.10, 0.20, 0.05)
        result: FeatureVector | None = None
        for pnl in pnl_path:
            position = PositionState(
                lower_bin=-5,
                upper_bin=5,
                width=11,
                token_amount=1.0,
                sol_amount=100.0,
                equity_sol=200.0,
                capital_sol=100.0,
                pnl_pct=pnl,
            )
            result = extractor.update(MarketState(price=100.0), position=position)
        assert result is not None
        self.assertAlmostEqual(result["pnl_cum"], 0.05, places=10)
        self.assertAlmostEqual(result["pnl_drawdown"], -0.15, places=10)
        self.assertAlmostEqual(
            result["time_since_open"],
            math.log1p(2.0) / math.log1p(288.0),
            places=10,
        )

        opened = extractor.update(
            MarketState(price=100.0),
            position=PositionState(
                lower_bin=-5,
                upper_bin=5,
                width=11,
                capital_sol=100.0,
                opened_bars=288.0,
            ),
        )
        self.assertAlmostEqual(opened["time_since_open"], 1.0, places=10)

    def test_pnl_sol_is_used_when_pnl_pct_missing(self):
        features, _ = feed_prices(
            [100.0] * 48,
            position=PositionState(
                lower_bin=-5,
                upper_bin=5,
                width=11,
                capital_sol=100.0,
                pnl_sol=7.0,
            ),
        )
        self.assertAlmostEqual(features["pnl_cum"], 0.07, places=10)
        self.assertAlmostEqual(features["pnl_drawdown"], 0.0, places=10)

    def test_entry_cost_ratio_and_estimate(self):
        position = PositionState(
            lower_bin=-5,
            upper_bin=5,
            width=11,
            token_amount=1.0,
            sol_amount=100.0,
            capital_sol=100.0,
            entry_cost_sol=2.0,
        )
        features, _ = feed_prices([100.0] * 48, position=position)
        self.assertAlmostEqual(features["entry_cost_ratio"], 0.02, places=10)

        base = estimate_entry_cost_sol(10)
        more_arrays = estimate_entry_cost_sol(10, n_new_bin_arrays=2)
        higher_priority = estimate_entry_cost_sol(
            10, priority_micro_lamports_per_cu=1_000_000
        )
        self.assertGreater(base, 0.0)
        self.assertGreater(more_arrays, base)
        self.assertGreater(higher_priority, base)


class RegimeTests(unittest.TestCase):
    def test_regime_one_hot_and_classes(self):
        calm_returns = [0.0001 if index % 2 == 0 else -0.0001 for index in range(60)]
        calm, _ = feed_prices(price_path(calm_returns))
        self.assertEqual(calm["regime_calm"], 1.0)

        range_returns = [0.02 if index % 2 == 0 else -0.02 for index in range(60)]
        range_, _ = feed_prices(price_path(range_returns))
        self.assertEqual(range_["regime_range"], 1.0)

        trend, _ = feed_prices(price_path([0.005] * 60))
        self.assertEqual(trend["regime_trend"], 1.0)
        self.assertGreater(trend["trend_strength"], 1.0)

        crash, _ = feed_prices(price_path([-0.03] * 60))
        self.assertEqual(crash["regime_crash"], 1.0)

        for features in (calm, range_, trend, crash):
            total = (
                features["regime_calm"]
                + features["regime_range"]
                + features["regime_trend"]
                + features["regime_crash"]
            )
            self.assertAlmostEqual(total, 1.0, places=12)

    def test_calm_stays_calm_on_flat_prices(self):
        features, _ = feed_prices([100.0] * 60)
        self.assertEqual(features["regime_calm"], 1.0)
        self.assertEqual(features["trend_strength"], 0.0)


class RobustnessTests(unittest.TestCase):
    def test_nan_and_extreme_inputs_are_finite(self):
        extractor = FeatureExtractorV2(default_capital_sol=10.0)
        extractor.update(
            MarketState(
                price=float("nan"),
                volume_sol=float("inf"),
                tvl_sol=float("nan"),
                fee_rate=float("inf"),
                bin_step=-100,
                active_bin=10**9,
                bins={0: float("nan"), 1: -3.0, 2: 1e300},
            )
        )
        features = extractor.update(
            MarketState(
                price=1e300,
                volume_sol=-5.0,
                tvl_sol=1e-300,
                fee_rate=-1.0,
                bin_step=10**9,
                active_bin=-10**9,
                bins={0: (0, 0, 10**400), 1: (float("nan"), 1.0, 0)},
            ),
            position=PositionState(
                lower_bin=10**9,
                upper_bin=-10**9,
                width=-5,
                token_amount=float("inf"),
                sol_amount=float("nan"),
                pending_fee_token=float("inf"),
                pending_fee_sol=-1.0,
                equity_sol=float("nan"),
                entry_cost_sol=float("inf"),
                capital_sol=0.0,
                pnl_pct=float("nan"),
                opened_bars=float("nan"),
                new_bin_arrays=-3,
                priority_micro=-1,
            ),
        )
        self.assertTrue(np.isfinite(features.values).all())
        self.assertEqual(features.values.shape, (N_FEATURES_V2,))
        self.assertTrue(np.isfinite(normalize_features(features)).all())
        self.assertTrue(all(math.isfinite(value) for value in features.tolist()))

    def test_zero_price_falls_back_to_last_valid_price(self):
        extractor = FeatureExtractorV2()
        extractor.update(MarketState(price=100.0))
        features = extractor.update(MarketState(price=0.0))
        self.assertTrue(np.isfinite(features.values).all())
        self.assertEqual(features["ret_1"], 0.0)
        self.assertEqual(features["drawdown_recent"], 0.0)

    def test_deterministic_for_same_inputs(self):
        prices = price_path([0.003, -0.002, 0.001, -0.004] * 15)
        first, _ = feed_prices(prices, bins={0: 1.0, 1: 2.0})
        second, _ = feed_prices(prices, bins={0: 1.0, 1: 2.0})
        np.testing.assert_allclose(first.values, second.values)

    def test_raw_lbpool_and_position_objects_are_supported(self):
        pool = LbPool(PoolParams(bin_step=100, base_factor=10_000), active_id=0)
        position = Position.open(-10, 21)
        position.deposit(pool, 10**12, 10**12, "spot")
        extractor = FeatureExtractorV2(default_capital_sol=10.0)
        features = extractor.update(
            MarketState(
                price=pool.price_float(),
                volume_sol=1.0,
                tvl_sol=1000.0,
                fee_rate=pool.total_fee_rate() / 1e9,
            ),
            pool=pool,
            position=position,
            wallet_sol=10.0,
            equity_sol=1000.0,
        )
        self.assertTrue(np.isfinite(features.values).all())
        self.assertEqual(features["has_position"], 1.0)
        self.assertEqual(features["in_range"], 1.0)
        self.assertGreater(features["liq_near_frac"], 0.9)
        self.assertGreater(features["liq_hhi"], 0.0)
        self.assertGreater(features["tvl_sol_log"], 0.0)
        self.assertGreater(features["entry_cost_ratio"], 0.0)


class NormalizationTests(unittest.TestCase):
    def test_default_normalization_is_finite_and_clipped(self):
        features = FeatureVector.from_mapping({name: 1e6 for name in FEATURE_NAMES_V2})
        normalized = normalize_features(features)
        self.assertEqual(normalized.shape, (N_FEATURES_V2,))
        self.assertTrue(np.isfinite(normalized).all())
        self.assertLessEqual(float(np.abs(normalized).max()), DEFAULT_NORMALIZATION.clip)

    def test_fit_and_transform(self):
        rng = np.random.default_rng(7)
        samples = [
            FeatureVector.from_mapping(
                {
                    "ret_1": float(rng.normal(0.0, 0.01)),
                    "vol_fast": float(abs(rng.normal(0.02, 0.005))),
                    "pnl_cum": float(rng.normal(0.0, 0.1)),
                    "regime_calm": 1.0 if index % 2 == 0 else 0.0,
                }
            )
            for index in range(50)
        ]
        stats = fit_normalization(samples)
        self.assertEqual(len(stats.names), N_FEATURES_V2)
        normalized = np.vstack([normalize_features(sample, stats) for sample in samples])
        self.assertEqual(normalized.shape, (50, N_FEATURES_V2))
        self.assertTrue(np.isfinite(normalized).all())
        self.assertLessEqual(float(np.abs(normalized).max()), stats.clip)
        self.assertEqual(stats.scale[stats.names.index("regime_calm")], 1.0)

    def test_normalization_serialization_roundtrip(self):
        stats = fit_normalization(
            [
                {
                    name: float(index + row)
                    for index, name in enumerate(FEATURE_NAMES_V2)
                }
                for row in (0.0, 1.0)
            ]
        )
        restored = normalization_from_dict(normalization_to_dict(stats))
        self.assertEqual(restored.names, stats.names)
        np.testing.assert_allclose(restored.center, stats.center)
        np.testing.assert_allclose(restored.scale, stats.scale)
        self.assertEqual(restored.clip, stats.clip)

    def test_empty_fit_raises(self):
        with self.assertRaises(ValueError):
            fit_normalization([])
        with self.assertRaises(ValueError):
            fit_normalization([{}], min_scale=0.0)

    def test_bad_stats_are_rejected(self):
        with self.assertRaises(ValueError):
            NormalizationStats(names=("a",), center=(0.0,), scale=(0.0,))
        with self.assertRaises(ValueError):
            NormalizationStats(names=("a",), center=(float("nan"),), scale=(1.0,))


class ConfigTests(unittest.TestCase):
    def test_invalid_config_is_rejected(self):
        with self.assertRaises(ValueError):
            FeatureConfigV2(fast_halflife=0.0)
        with self.assertRaises(ValueError):
            FeatureConfigV2(drawdown_window=0)
        with self.assertRaises(ValueError):
            FeatureConfigV2(seconds_per_bar=0.0)

    def test_custom_config_changes_windows(self):
        extractor = FeatureExtractorV2(FeatureConfigV2(volume_window=2))
        extractor.update(MarketState(price=100.0, volume_sol=100.0))
        features = extractor.update(MarketState(price=100.0, volume_sol=1.0))
        self.assertLess(features["volume_rel"], 1.0)


if __name__ == "__main__":
    unittest.main()
