"""Tests de la tete predictive : labels, losses, masquage, evaluation, overfit."""

from __future__ import annotations

import math
import pathlib
import tempfile
import unittest

import numpy as np
import torch

from meteora_lp.env import ACTION_HEAD_SIZES, FEATURE_NAMES, N_FEATURES
from meteora_lp.model import LPTransformer
from meteora_lp.predictive import (
    PREDICTIVE_FEATURE_NAMES,
    PredictiveConfig,
    PredictiveHead,
    PredictiveMasks,
    PredictiveModule,
    PredictiveOutputs,
    PredictiveTargets,
    TargetScaler,
    TransformerLatentAdapter,
    attach_predictive_head,
    build_features_from_bars,
    build_labels_from_bars,
    evaluate_predictions,
    forward_labels,
    load_predictive_checkpoint,
    masked_bce_loss,
    masked_huber_loss,
    predictive_loss,
    roc_auc,
    save_predictive_checkpoint,
)


def tiny_config(**overrides: object) -> PredictiveConfig:
    base: dict[str, object] = {
        "volume_horizons": (1, 2),
        "volatility_horizons": (1, 2),
        "fee_horizon": 2,
        "fee_offsets": (-2, -1, 0, 1, 2),
        "crash_horizon": 2,
        "crash_drawdown": 0.1,
        "hidden": 32,
    }
    base.update(overrides)
    return PredictiveConfig(**base)


def make_bars(
    close: np.ndarray,
    volume: np.ndarray,
    *,
    high: np.ndarray | None = None,
    low: np.ndarray | None = None,
) -> list[dict[str, float]]:
    close = np.asarray(close, dtype=np.float64)
    volume = np.asarray(volume, dtype=np.float64)
    if high is None:
        high = close * 1.001
    if low is None:
        low = close * 0.999
    return [
        {
            "open": float(close[index]),
            "high": float(high[index]),
            "low": float(low[index]),
            "close": float(close[index]),
            "volume": float(volume[index]),
        }
        for index in range(close.size)
    ]


class ForwardLabelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.config = tiny_config()
        self.close = np.array([100.0, 101.0, 99.0, 102.0, 100.0, 103.0, 98.0, 105.0])
        self.volume = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
        self.high = self.close * 1.002
        self.low = self.close * 0.998

    def test_shapes_and_tail_nan(self) -> None:
        labels = forward_labels(
            self.close,
            self.volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=self.high,
            low=self.low,
            config=self.config,
        )
        self.assertEqual(labels.volume.shape, (len(self.close), 2))
        self.assertEqual(labels.volatility.shape, (len(self.close), 2))
        self.assertEqual(labels.fee_yield.shape, (len(self.close), 5))
        self.assertEqual(labels.crash.shape, (len(self.close),))
        self.assertTrue(np.isnan(labels.volume[-1]).all())
        self.assertTrue(np.isnan(labels.volume[-2, 1]))
        self.assertTrue(np.isfinite(labels.volume[-2, 0]))
        self.assertTrue(np.isnan(labels.crash[-1]))

    def test_forward_volume_alignment(self) -> None:
        labels = forward_labels(
            self.close,
            self.volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=self.high,
            low=self.low,
            config=self.config,
        )
        for horizon_index, horizon in enumerate(self.config.volume_horizons):
            for t in range(len(self.close) - horizon - 1):
                expected_volume = self.volume[t + 1:t + horizon + 1].sum()
                expected = math.log1p(100.0 * expected_volume / 1000.0)
                self.assertAlmostEqual(
                    float(labels.volume[t, horizon_index]), expected, places=6
                )

    def test_forward_volatility_alignment(self) -> None:
        labels = forward_labels(
            self.close,
            self.volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=self.high,
            low=self.low,
            config=self.config,
        )
        returns = np.diff(np.log(self.close))
        for horizon_index, horizon in enumerate(self.config.volatility_horizons):
            for t in range(len(self.close) - horizon - 1):
                squared = returns[t:t + horizon] ** 2
                expected = math.log1p(100.0 * math.sqrt(float(squared.sum())))
                self.assertAlmostEqual(
                    float(labels.volatility[t, horizon_index]), expected, places=5
                )

    def test_crash_label(self) -> None:
        close = np.array([100.0, 100.0, 100.0, 100.0, 80.0, 80.0])
        low = np.array([99.0, 99.0, 99.0, 99.0, 78.0, 79.0])
        high = np.array([101.0, 101.0, 101.0, 101.0, 81.0, 81.0])
        labels = forward_labels(
            close,
            np.ones_like(close),
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=high,
            low=low,
            config=tiny_config(crash_drawdown=0.10, crash_horizon=2),
        )
        # t=1 voit les bougies 2 et 3 (pas encore la chute) -> pas de crash.
        self.assertEqual(float(labels.crash[1]), 0.0)
        # t=2 voit la chute de la bougie 4 (low 78 vs close 100) -> crash.
        self.assertEqual(float(labels.crash[2]), 1.0)
        self.assertTrue(np.isnan(labels.crash[-1]))

    def test_fee_yield_localization(self) -> None:
        close = np.array([100.0, 100.0, 100.0])
        high = np.array([100.0, 100.0 * 1.01**2, 100.0 * 1.01**2])
        low = np.array([100.0, 100.0, 100.0 * 1.01**2])
        labels = forward_labels(
            close,
            np.array([10.0, 10.0, 10.0]),
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=high,
            low=low,
            config=tiny_config(fee_horizon=1, fee_offsets=(-2, -1, 0, 1, 2)),
        )
        row = labels.fee_yield[0]
        self.assertEqual(float(row[0]), 0.0)  # offset -2
        self.assertEqual(float(row[1]), 0.0)  # offset -1
        self.assertGreater(float(row[2]), 0.0)  # offset 0
        self.assertGreater(float(row[3]), 0.0)  # offset +1
        self.assertGreater(float(row[4]), 0.0)  # offset +2

    def test_liquidity_argument_reduces_yield_where_liquid(self) -> None:
        close = np.array([100.0, 100.0, 100.0])
        high = np.array([100.0, 100.0 * 1.01**2, 100.0 * 1.01**2])
        low = np.array([100.0, 100.0, 100.0 * 1.01**2])
        common = dict(
            close=close,
            volume=np.array([10.0, 10.0, 10.0]),
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=high,
            low=low,
            config=tiny_config(fee_horizon=1, fee_offsets=(-2, -1, 0, 1, 2)),
        )
        uniform = forward_labels(**common)
        concentrated = forward_labels(
            **common, liquidity=np.array([0.01, 0.01, 100.0, 0.01, 0.01])
        )
        self.assertLess(float(concentrated.fee_yield[0, 2]), float(uniform.fee_yield[0, 2]))

    def test_missing_values_propagate(self) -> None:
        close = self.close.copy()
        volume = self.volume.copy()
        volume[3] = np.nan
        labels = forward_labels(
            close,
            volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=self.high,
            low=self.low,
            config=self.config,
        )
        self.assertTrue(np.isnan(labels.volume[2, 0]))
        self.assertTrue(np.isnan(labels.volume[2, 1]))
        self.assertTrue(np.isfinite(labels.volume[1, 0]))
        self.assertTrue(np.isnan(labels.volume[1, 1]))

        close_with_nan = self.close.copy()
        close_with_nan[4] = np.nan
        low_with_nan = self.low.copy()
        low_with_nan[4] = np.nan
        high_with_nan = self.high.copy()
        high_with_nan[4] = np.nan
        labels_close = forward_labels(
            close_with_nan,
            self.volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=high_with_nan,
            low=low_with_nan,
            config=self.config,
        )
        self.assertTrue(np.isnan(labels_close.volatility[3, 0]))
        self.assertTrue(np.isnan(labels_close.volatility[2, 1]))
        self.assertTrue(np.isnan(labels_close.crash[3]))
        self.assertTrue(np.isfinite(labels_close.volume[3, 0]))

    def test_build_labels_from_bars_matches_arrays(self) -> None:
        bars = make_bars(self.close, self.volume, high=self.high, low=self.low)
        from_bars = build_labels_from_bars(
            bars,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            sol_price_usd=1.0,
            config=self.config,
        )
        direct = forward_labels(
            self.close,
            self.volume,
            bin_step=100.0,
            fee_rate=0.01,
            tvl_sol=1000.0,
            high=self.high,
            low=self.low,
            config=self.config,
        )
        for name in ("volume", "volatility", "fee_yield", "crash"):
            np.testing.assert_allclose(
                getattr(from_bars, name), getattr(direct, name), equal_nan=True
            )

    def test_validation_errors(self) -> None:
        with self.assertRaises(ValueError):
            forward_labels([100.0], [1.0], bin_step=0.0, fee_rate=0.01, tvl_sol=1.0)
        with self.assertRaises(ValueError):
            forward_labels([100.0], [1.0], bin_step=100.0, fee_rate=0.01, tvl_sol=0.0)
        with self.assertRaises(ValueError):
            forward_labels(
                [100.0, 101.0],
                [1.0],
                bin_step=100.0,
                fee_rate=0.01,
                tvl_sol=1.0,
            )


class FeatureTests(unittest.TestCase):
    def test_feature_shape_and_finiteness(self) -> None:
        close = np.linspace(100.0, 120.0, 64)
        volume = np.full(64, 10.0)
        volume[7] = np.nan
        close[11] = np.nan
        bars = make_bars(close, volume)
        features = build_features_from_bars(
            bars, bin_step=100.0, fee_rate=0.02, tvl_sol=1000.0
        )
        self.assertEqual(features.shape, (64, N_FEATURES))
        self.assertTrue(np.isfinite(features).all())
        self.assertTrue(np.all(np.abs(features) <= 10.0))
        self.assertEqual(len(PREDICTIVE_FEATURE_NAMES), N_FEATURES)

    def test_action_onehot_matches_env_reset(self) -> None:
        bars = make_bars(np.full(4, 100.0), np.ones(4))
        features = build_features_from_bars(
            bars, bin_step=100.0, fee_rate=0.01, tvl_sol=100.0
        )
        offset = len(FEATURE_NAMES)
        for size in ACTION_HEAD_SIZES:
            self.assertEqual(float(features[0, offset]), 1.0)
            offset += size

    def test_features_are_causal(self) -> None:
        rng = np.random.default_rng(0)
        close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, 40)))
        volume = rng.lognormal(2.0, 0.5, 40)
        bars = make_bars(close, volume)
        altered = make_bars(close, volume)
        for index in range(25, 40):
            altered[index]["close"] = float(close[index] * 5.0)
            altered[index]["volume"] = float(volume[index] * 10.0)
        original_features = build_features_from_bars(
            bars, bin_step=100.0, fee_rate=0.01, tvl_sol=1000.0
        )
        altered_features = build_features_from_bars(
            altered, bin_step=100.0, fee_rate=0.01, tvl_sol=1000.0
        )
        np.testing.assert_allclose(
            original_features[:25], altered_features[:25], rtol=0.0, atol=0.0
        )


class LossMaskingTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(0)
        self.config = tiny_config()

    def _random_outputs(self, batch: int = 2, length: int = 6) -> PredictiveOutputs:
        return PredictiveOutputs(
            volume=torch.randn(batch, length, 2, requires_grad=True),
            volatility=torch.randn(batch, length, 2, requires_grad=True),
            fee_yield=torch.randn(batch, length, 5, requires_grad=True),
            crash_logit=torch.randn(batch, length, requires_grad=True),
        )

    def _random_targets(self, batch: int = 2, length: int = 6) -> PredictiveTargets:
        return PredictiveTargets(
            volume=torch.randn(batch, length, 2),
            volatility=torch.randn(batch, length, 2),
            fee_yield=torch.randn(batch, length, 5),
            crash=torch.randint(0, 2, (batch, length)).float(),
        )

    def test_huber_masking_ignores_entries_outside_mask(self) -> None:
        prediction = torch.randn(3, 4)
        target = torch.randn(3, 4)
        mask = torch.tensor(
            [[True, False, True, False], [False, True, False, True], [True, True, False, False]]
        )
        base = masked_huber_loss(prediction, target, mask, delta=1.0)
        modified = target.clone()
        modified[~mask] = 1e6
        self.assertTrue(torch.allclose(base, masked_huber_loss(prediction, modified, mask)))

    def test_nan_targets_are_ignored(self) -> None:
        prediction = torch.zeros(1, 5, 2)
        target = torch.randn(1, 5, 2)
        target[0, 2, 1] = float("nan")
        target[0, 0, 0] = float("nan")
        loss_nan = predictive_loss(
            PredictiveOutputs(
                volume=prediction,
                volatility=torch.zeros(1, 5, 2),
                fee_yield=torch.zeros(1, 5, 5),
                crash_logit=torch.zeros(1, 5),
            ),
            PredictiveTargets(
                volume=target,
                volatility=torch.zeros(1, 5, 2),
                fee_yield=torch.zeros(1, 5, 5),
                crash=torch.zeros(1, 5),
            ),
            config=self.config,
        )
        self.assertTrue(torch.isfinite(loss_nan["loss"]))

    def test_all_missing_family_gives_zero_loss(self) -> None:
        outputs = self._random_outputs()
        targets = self._random_targets()
        targets.fee_yield[:] = float("nan")
        targets.crash[:] = float("nan")
        losses = predictive_loss(outputs, targets, config=self.config)
        self.assertEqual(float(losses["fee_yield_loss"].detach()), 0.0)
        self.assertEqual(float(losses["crash_loss"].detach()), 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))
        losses["loss"].backward()
        for output in (outputs.volume, outputs.volatility, outputs.fee_yield, outputs.crash_logit):
            self.assertIsNotNone(output.grad)
            self.assertTrue(torch.isfinite(output.grad).all())

    def test_masks_and_valid_mask_are_combined(self) -> None:
        outputs = self._random_outputs()
        targets = self._random_targets()
        masks = PredictiveMasks(
            volume=torch.zeros(2, 6, 2, dtype=torch.bool),
            valid=torch.tensor([[True, True, False, False, False, False]] * 2),
        )
        losses = predictive_loss(outputs, targets, config=self.config, masks=masks)
        # Volume entierement masque, les autres familles n'utilisent que t < 2.
        self.assertEqual(float(losses["volume_loss"].detach()), 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))

    def test_bce_masking(self) -> None:
        logits = torch.randn(2, 4)
        target = torch.tensor([[0.0, 1.0, float("nan"), 0.0], [1.0, 0.0, 1.0, float("nan")]])
        base = masked_bce_loss(logits, target)
        modified = target.clone()
        modified[torch.isnan(modified)] = 0.0
        self.assertTrue(torch.allclose(base, masked_bce_loss(logits, modified, mask=torch.isfinite(target))))
        self.assertEqual(float(masked_bce_loss(logits, torch.full_like(target, float("nan")))), 0.0)

    def test_shape_mismatch_raises(self) -> None:
        with self.assertRaises(ValueError):
            masked_huber_loss(torch.zeros(2, 3), torch.zeros(2, 4))


class HeadTests(unittest.TestCase):
    def test_output_shapes(self) -> None:
        config = tiny_config()
        head = PredictiveHead(7, config)
        outputs = head(torch.randn(3, 9, 7))
        self.assertEqual(outputs.volume.shape, (3, 9, 2))
        self.assertEqual(outputs.volatility.shape, (3, 9, 2))
        self.assertEqual(outputs.fee_yield.shape, (3, 9, 5))
        self.assertEqual(outputs.crash_logit.shape, (3, 9))
        probabilities = outputs.crash_prob()
        self.assertTrue(((probabilities >= 0.0) & (probabilities <= 1.0)).all())

    def test_nan_inputs_give_finite_outputs(self) -> None:
        head = PredictiveHead(4, tiny_config())
        latent = torch.randn(2, 5, 4)
        latent[0, 1, 2] = float("nan")
        latent[1, 3, 0] = float("inf")
        outputs = head(latent)
        for tensor in (outputs.volume, outputs.volatility, outputs.fee_yield, outputs.crash_logit):
            self.assertTrue(torch.isfinite(tensor).all())

    def test_extra_features(self) -> None:
        head = PredictiveHead(4, tiny_config(), extra_dim=3)
        outputs = head(torch.randn(2, 5, 4), torch.randn(2, 5, 3))
        self.assertEqual(outputs.volume.shape, (2, 5, 2))
        with self.assertRaises(ValueError):
            head(torch.randn(2, 5, 4))
        with self.assertRaises(ValueError):
            head(torch.randn(2, 5, 4), torch.randn(2, 5, 2))
        with self.assertRaises(ValueError):
            head(torch.randn(2, 5, 4, 1))

    def test_transformer_adapter_and_module(self) -> None:
        torch.manual_seed(0)
        model = LPTransformer(
            N_FEATURES, max_len=16, d_model=24, n_heads=4, n_layers=1, ff_dim=48
        )
        adapter = TransformerLatentAdapter(model, freeze=True)
        sequence = torch.randn(2, 10, N_FEATURES)
        latent = adapter(sequence)
        self.assertEqual(latent.shape, (2, 10, 24))
        self.assertEqual(len(list(adapter.parameters())), 0)
        self.assertTrue(all(not parameter.requires_grad for parameter in model.parameters()))

        module = PredictiveModule(model, tiny_config())
        outputs = module(sequence)
        self.assertEqual(outputs.volume.shape, (2, 10, 2))
        self.assertEqual(outputs.fee_yield.shape, (2, 10, 5))

    def test_adapter_rejects_too_long_sequence(self) -> None:
        model = LPTransformer(N_FEATURES, max_len=8, d_model=16, n_heads=4, n_layers=1, ff_dim=32)
        adapter = TransformerLatentAdapter(model)
        with self.assertRaises(ValueError):
            adapter(torch.randn(1, 9, N_FEATURES))

    def test_attach_predictive_head(self) -> None:
        torch.manual_seed(0)
        model = LPTransformer(
            N_FEATURES, max_len=16, d_model=24, n_heads=4, n_layers=1, ff_dim=48
        )
        config = tiny_config()
        head = PredictiveHead(24, config)
        sequence = torch.randn(2, 10, N_FEATURES)
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "latent_head.pt"
            save_predictive_checkpoint(path, head, config)
            module = attach_predictive_head(model, path)
            outputs = module(sequence)
            self.assertEqual(outputs.volume.shape, (2, 10, 2))
            self.assertEqual(outputs.fee_yield.shape, (2, 10, 5))
            self.assertIsNone(module.scaler)
            with self.assertRaises(ValueError):
                bad_path = pathlib.Path(directory) / "bad.pt"
                save_predictive_checkpoint(bad_path, PredictiveHead(8, config), config)
                attach_predictive_head(model, bad_path)


class ScalerAndCheckpointTests(unittest.TestCase):
    def setUp(self) -> None:
        config = tiny_config()
        close = np.linspace(100.0, 115.0, 32)
        volume = np.linspace(1.0, 20.0, 32)
        self.labels = forward_labels(
            close,
            volume,
            bin_step=100.0,
            fee_rate=0.02,
            tvl_sol=1000.0,
            high=close * 1.004,
            low=close * 0.996,
            config=config,
        )
        self.config = config
        self.scaler = TargetScaler.fit(self.labels)

    def test_scaler_roundtrip_is_physical(self) -> None:
        targets, _ = self.labels.to_torch()
        restored = self.scaler.denormalize_targets(self.scaler.normalize(targets))
        expected = PredictiveTargets(
            volume=torch.expm1(targets.volume),
            volatility=torch.expm1(targets.volatility),
            fee_yield=torch.expm1(targets.fee_yield),
            crash=targets.crash,
        )
        for name in ("volume", "volatility", "fee_yield"):
            np.testing.assert_allclose(
                getattr(restored, name).numpy(),
                getattr(expected, name).numpy(),
                rtol=2e-4,
                atol=1e-3,
                equal_nan=True,
            )

    def test_checkpoint_roundtrip(self) -> None:
        torch.manual_seed(0)
        head = PredictiveHead(N_FEATURES, self.config)
        head.eval()
        with tempfile.TemporaryDirectory() as directory:
            path = pathlib.Path(directory) / "head.pt"
            save_predictive_checkpoint(
                path,
                head,
                self.config,
                scaler=self.scaler,
                metadata={"test": True, "epoch": 3},
                feature_names=PREDICTIVE_FEATURE_NAMES,
            )
            loaded = load_predictive_checkpoint(path)
        self.assertEqual(loaded.config.fee_offsets, self.config.fee_offsets)
        self.assertEqual(loaded.metadata["epoch"], 3)
        self.assertEqual(loaded.feature_names, PREDICTIVE_FEATURE_NAMES)
        self.assertIsNotNone(loaded.scaler)
        sequence = torch.randn(2, 6, N_FEATURES)
        with torch.no_grad():
            expected = head(sequence)
            actual = loaded.head(sequence)
        for name in ("volume", "volatility", "fee_yield", "crash_logit"):
            self.assertTrue(
                torch.allclose(getattr(expected, name), getattr(actual, name), atol=1e-6)
            )
        # Le scaler recharge produite les memes unites physiques.
        outputs = loaded.scaler.denormalize_outputs(actual)  # type: ignore[union-attr]
        self.assertTrue((outputs.volume >= 0.0).all())
        self.assertTrue((outputs.fee_yield >= 0.0).all())


class EvaluationTests(unittest.TestCase):
    def test_perfect_predictions(self) -> None:
        config = tiny_config()
        outputs = PredictiveOutputs(
            volume=torch.tensor([[[1.0, 2.0], [3.0, 4.0]]]),
            volatility=torch.tensor([[[0.5, 0.7], [0.9, 1.1]]]),
            fee_yield=torch.tensor([[[1.0, 2.0, 3.0, 4.0, 5.0], [2.0, 3.0, 4.0, 5.0, 6.0]]]),
            crash_logit=torch.tensor([[5.0, -5.0]]),
        )
        targets = PredictiveTargets(
            volume=outputs.volume.clone(),
            volatility=outputs.volatility.clone(),
            fee_yield=outputs.fee_yield.clone(),
            crash=torch.tensor([[1.0, 0.0]]),
        )
        metrics = evaluate_predictions(outputs, targets, config=config)
        for key in ("volume_mae_5m", "volume_mae_10m", "volatility_mae_5m", "fee_yield_mae"):
            self.assertAlmostEqual(metrics[key], 0.0, places=6)
        self.assertAlmostEqual(metrics["crash_auc"], 1.0, places=6)
        self.assertLess(metrics["crash_brier"], 1e-3)

    def test_auc_known_cases(self) -> None:
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]), 0.75)
        self.assertAlmostEqual(roc_auc([0, 0, 1, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        self.assertTrue(math.isnan(roc_auc([0, 0, 0], [0.1, 0.2, 0.3])))
        self.assertTrue(math.isnan(roc_auc([0, 1], [float("nan"), 0.5])))

    def test_masks_restrict_metrics(self) -> None:
        config = tiny_config()
        outputs = PredictiveOutputs(
            volume=torch.ones(1, 4, 2),
            volatility=torch.ones(1, 4, 2),
            fee_yield=torch.ones(1, 4, 5),
            crash_logit=torch.zeros(1, 4),
        )
        targets = PredictiveTargets(
            volume=torch.ones(1, 4, 2),
            volatility=torch.ones(1, 4, 2),
            fee_yield=torch.ones(1, 4, 5),
            crash=torch.tensor([[0.0, 1.0, 0.0, 1.0]]),
        )
        targets.volume[0, 2:] = 100.0
        masks = PredictiveMasks(valid=torch.tensor([[True, True, False, False]]))
        metrics = evaluate_predictions(outputs, targets, config=config, masks=masks)
        self.assertEqual(metrics["volume_n_5m"], 2.0)
        self.assertAlmostEqual(metrics["volume_mae_5m"], 0.0, places=6)
        self.assertEqual(metrics["crash_n"], 2.0)


class OverfitTests(unittest.TestCase):
    def test_overfit_small_synthetic_batch(self) -> None:
        torch.manual_seed(0)
        config = tiny_config(hidden=48)
        batch, length, dimension = 3, 10, 6
        features = torch.randn(batch, length, dimension)
        noise = 0.01 * torch.randn(batch, length)
        volume = torch.stack(
            [
                0.7 * features[..., 0] - 0.4 * features[..., 1] + noise,
                0.5 * features[..., 2] + noise,
            ],
            dim=-1,
        )
        volatility = torch.stack(
            [
                torch.sigmoid(features[..., 3]) + noise,
                torch.sigmoid(features[..., 4] - features[..., 0]) + noise,
            ],
            dim=-1,
        )
        fee_yield = torch.stack(
            [
                0.6 * features[..., 0],
                0.4 * features[..., 1],
                -0.5 * features[..., 2],
                0.3 * features[..., 3],
                0.2 * features[..., 4],
            ],
            dim=-1,
        )
        crash = (features[..., 0] + features[..., 1] > 0.0).float()
        targets = PredictiveTargets(
            volume=volume,
            volatility=volatility,
            fee_yield=fee_yield,
            crash=crash,
        )
        # Quelques cibles manquantes pour verifier que l'overfit passe par le masque.
        targets.volume[:, -2:, 1] = float("nan")
        targets.crash[:, -1] = float("nan")
        head = PredictiveHead(dimension, config)
        optimizer = torch.optim.Adam(head.parameters(), lr=0.03)
        initial = None
        final = None
        for step in range(300):
            outputs = head(features)
            losses = predictive_loss(outputs, targets, config=config)
            if initial is None:
                initial = float(losses["loss"].detach())
            final = float(losses["loss"].detach())
            optimizer.zero_grad(set_to_none=True)
            losses["loss"].backward()
            optimizer.step()
        self.assertIsNotNone(initial)
        self.assertIsNotNone(final)
        self.assertLess(final, 0.45 * float(initial))
        head.eval()
        with torch.no_grad():
            predictions = head(features)
        mask = torch.isfinite(targets.volume[..., 0])
        prediction = predictions.volume[..., 0][mask]
        target = targets.volume[..., 0][mask]
        correlation = float(
            torch.corrcoef(torch.stack([prediction, target]))[0, 1]
        )
        self.assertGreater(correlation, 0.9)


class ConfigTests(unittest.TestCase):
    def test_list_inputs_are_coerced(self) -> None:
        config = PredictiveConfig(
            volume_horizons=[1, 3],
            volatility_horizons=[2],
            fee_offsets=[-1, 0, 1],
        )
        self.assertEqual(config.volume_horizons, (1, 3))
        self.assertEqual(config.fee_offsets, (-1, 0, 1))

    def test_invalid_config_raises(self) -> None:
        with self.assertRaises(ValueError):
            PredictiveConfig(fee_offsets=())
        with self.assertRaises(ValueError):
            PredictiveConfig(fee_offsets=(0, -1, 1))
        with self.assertRaises(ValueError):
            PredictiveConfig(crash_drawdown=1.5)
        with self.assertRaises(ValueError):
            PredictiveConfig(volume_horizons=(2, 2))


if __name__ == "__main__":
    unittest.main()
