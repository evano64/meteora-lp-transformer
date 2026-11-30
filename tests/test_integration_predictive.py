"""Tests d'integration de la tete predictive auxiliaire dans le modele et PPO.

Couverture :

- comportement par defaut inchange (pas de tete, pas de loss, checkpoint legacy) ;
- attachement de `PredictiveHead` au latent de `LPTransformer.norm` ;
- shapes, masquage NaN, alignement causal des labels construits depuis un rollout ;
- loss auxiliaire dans `ppo_update` et logs separes ;
- smoke training 2 iterations avec `predictive_head=True` ;
- round-trip de checkpoint et chargement d'un ancien checkpoint ;
- parsing des options CLI.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import tempfile
import unittest
from dataclasses import asdict

import numpy as np
import torch

from meteora_lp.env import (
    ACTION_HEAD_SIZES,
    N_FEATURES,
    EnvConfig,
    LPEnv,
    action_head_sizes,
    feature_dim,
)
from meteora_lp.model import LPTransformer
from meteora_lp.ppo import (
    TrainConfig,
    _load_init_state,
    advantages,
    collect_rollouts,
    ppo_update,
    predictive_config_from_train,
    predictive_targets_from_series,
    train,
)
from meteora_lp.predictive import (
    PredictiveConfig,
    PredictiveMasks,
    PredictiveOutputs,
    PredictiveTargets,
    TransformerLatentAdapter,
    predictive_loss,
)
from meteora_lp.vec_env import LocalVecEnv

CPU = torch.device("cpu")
ROOT = pathlib.Path(__file__).resolve().parents[1]

BASE = {
    "decisions": 8,
    "ctx": 4,
    "capital_sol_fixed": 5.0,
    "p0_sol_fixed": 1e-4,
    "tvl_sol_fixed": 100.0,
    "turnover_fixed": 8.0,
    "retail_rate_fixed": 0.05,
    "priority_micro_fixed": 100_000,
}


def small_config(**overrides) -> PredictiveConfig:
    params = {
        "volume_horizons": (1, 2, 3),
        "volatility_horizons": (1, 2),
        "fee_horizon": 2,
        "fee_offsets": (-1, 0, 1),
        "crash_horizon": 2,
        "crash_drawdown": 0.05,
        "hidden": 16,
    }
    params.update(overrides)
    return PredictiveConfig(**params)


def make_vec(n_envs: int = 3, **overrides) -> LocalVecEnv:
    cfg = dict(BASE)
    cfg.update(overrides)
    return LocalVecEnv(EnvConfig(**cfg), n_envs)


def make_model(vec: LocalVecEnv, *, predictive: PredictiveConfig | None, seed: int = 0) -> LPTransformer:
    torch.manual_seed(seed)
    return LPTransformer(
        vec.n_features,
        max_len=BASE["decisions"] + 1,
        d_model=16,
        n_heads=2,
        n_layers=1,
        ff_dim=32,
        head_sizes=vec.action_head_sizes,
        predictive_config=predictive,
    )


def synthetic_series():
    """Une serie de 8 intervalles/9 decisions avec une chute de 6 % a t=2 -> t=3."""

    prices = np.full((1, 9), np.nan, dtype=np.float64)
    prices[0, 1:] = [100.0, 101.0, 95.0, 102.0, 98.0, 97.0, 103.0, 100.0]
    volume = np.asarray([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]], dtype=np.float64)
    return prices, volume


class DefaultCompatibilityTests(unittest.TestCase):
    def test_flags_are_disabled_by_default(self):
        self.assertFalse(EnvConfig().predictive_head)
        cfg = TrainConfig()
        self.assertFalse(cfg.predictive_head)
        self.assertEqual(cfg.predictive_coef, 0.1)

    def test_predictive_flag_does_not_change_dimensions(self):
        baseline = EnvConfig()
        enabled = EnvConfig(predictive_head=True)
        self.assertEqual(feature_dim(enabled), feature_dim(baseline))
        self.assertEqual(action_head_sizes(enabled), action_head_sizes(baseline))

    def test_default_model_has_no_predictive_head(self):
        vec = make_vec(2)
        try:
            model = make_model(vec, predictive=None)
        finally:
            vec.close()
        self.assertIsNone(model.predictive_head)
        self.assertIsNone(model.predictive_config)
        self.assertFalse(any(key.startswith("predictive_head.") for key in model.state_dict()))
        logits, values = model(torch.randn(2, 4, model.n_features))
        self.assertEqual(len(logits), len(ACTION_HEAD_SIZES))
        self.assertEqual(tuple(values.shape), (2, 4))

    def test_default_rollout_has_no_predictive_payload(self):
        vec = make_vec(2)
        try:
            model = make_model(vec, predictive=None)
            data = collect_rollouts(vec, model, BASE["decisions"], [1, 2], CPU)
        finally:
            vec.close()
        self.assertNotIn("predictive_targets", data)
        self.assertNotIn("predictive_masks", data)
        cfg = TrainConfig(epochs=1, minibatch_envs=2)
        adv, returns = advantages(data["rewards"] * 0.1, data["values"], 0.99, 0.95)
        data["adv"] = adv.astype(np.float32)
        data["returns"] = returns.astype(np.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = ppo_update(model, optimizer, data, cfg, CPU)
        self.assertEqual(
            set(stats),
            {"policy_loss", "value_loss", "entropy", "clip_frac", "approx_kl"},
        )
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))


class PredictiveHeadAttachmentTests(unittest.TestCase):
    def test_head_reads_norm_latent_and_shapes(self):
        vec = make_vec(2)
        try:
            config = small_config()
            model = make_model(vec, predictive=config)
        finally:
            vec.close()
        seq = torch.randn(2, 6, model.n_features)
        logits, values, hidden = model(seq, return_hidden=True)
        self.assertEqual(tuple(hidden.shape), (2, 6, 16))
        outputs = model.predictive_head(hidden)
        self.assertEqual(tuple(outputs.volume.shape), (2, 6, 3))
        self.assertEqual(tuple(outputs.volatility.shape), (2, 6, 2))
        self.assertEqual(tuple(outputs.fee_yield.shape), (2, 6, 3))
        self.assertEqual(tuple(outputs.crash_logit.shape), (2, 6))
        adapter = TransformerLatentAdapter(model, freeze=False)
        self.assertTrue(torch.allclose(adapter(seq), hidden, atol=1e-6))
        self.assertEqual(len(logits), len(ACTION_HEAD_SIZES))
        self.assertEqual(tuple(values.shape), (2, 6))

    def test_head_does_not_change_policy_outputs(self):
        vec = make_vec(2)
        try:
            model = make_model(vec, predictive=small_config()).eval()
        finally:
            vec.close()
        seq = torch.randn(2, 5, model.n_features)
        with torch.no_grad():
            logits_before, values_before = model(seq)
            for parameter in model.predictive_head.parameters():
                parameter.add_(torch.randn_like(parameter))
            logits_after, values_after = model(seq)
        for before, after in zip(logits_before, logits_after):
            self.assertTrue(torch.equal(before, after))
        self.assertTrue(torch.equal(values_before, values_after))

    def test_nan_inputs_produce_finite_predictions(self):
        head = LPTransformer(
            4,
            max_len=4,
            d_model=8,
            n_heads=2,
            n_layers=1,
            ff_dim=16,
            predictive_config=small_config(),
        ).predictive_head
        latent = torch.tensor([[[float("nan"), 1.0, 2.0, float("inf"), 0.0, 1.0, 2.0, 3.0]]])
        outputs = head(latent)
        for tensor in (outputs.volume, outputs.volatility, outputs.fee_yield, outputs.crash_logit):
            self.assertTrue(torch.isfinite(tensor).all())


class LabelAlignmentTests(unittest.TestCase):
    def build(self, prices=None, volume=None, config=None):
        if prices is None or volume is None:
            prices, volume = synthetic_series()
        return predictive_targets_from_series(
            prices,
            volume,
            tvl_sol=np.asarray([100.0]),
            bin_step=np.asarray([25.0]),
            fee_rate=np.asarray([0.01]),
            config=config or small_config(),
        )

    def test_shapes_and_masks(self):
        targets, masks = self.build()
        self.assertEqual(tuple(targets.volume.shape), (1, 9, 3))
        self.assertEqual(tuple(targets.volatility.shape), (1, 9, 2))
        self.assertEqual(tuple(targets.fee_yield.shape), (1, 9, 3))
        self.assertEqual(tuple(targets.crash.shape), (1, 9))
        for name in ("volume", "volatility", "fee_yield", "crash"):
            target = getattr(targets, name)
            mask = getattr(masks, name)
            self.assertTrue(torch.equal(mask, torch.isfinite(target)))

    def test_volume_label_matches_future_sum(self):
        _, volume = synthetic_series()
        targets, _ = self.build()
        for horizon_index, horizon in enumerate((1, 2, 3)):
            for t in range(0, 8 - horizon + 1):
                expected = np.log1p(100.0 * volume[0, t : t + horizon].sum() / 100.0)
                self.assertAlmostEqual(
                    float(targets.volume[0, t, horizon_index]),
                    float(expected),
                    places=5,
                    msg=f"t={t} h={horizon}",
                )

    def test_volume_labels_are_causal(self):
        prices, volume = synthetic_series()
        baseline, _ = self.build(prices, volume)
        changed_volume = volume.copy()
        changed_volume[0, 6] += 1000.0
        changed, _ = self.build(prices, changed_volume)
        # h=3 a t=3 utilise les intervalles 3, 4, 5 : non affecte par le 6.
        self.assertTrue(torch.allclose(baseline.volume[:, :4], changed.volume[:, :4], atol=1e-6))
        # h=3 a t=4 utilise l'intervalle 6 : affecte.
        self.assertFalse(torch.allclose(baseline.volume[:, 4], changed.volume[:, 4]))

    def test_price_labels_do_not_use_past_prices(self):
        prices, volume = synthetic_series()
        baseline, _ = self.build(prices, volume)
        changed_prices = prices.copy()
        changed_prices[0, 1] *= 1.5
        changed, _ = self.build(changed_prices, volume)
        # Les labels a t>=2 n'utilisent que p_t et apres ; p_1 est du passe.
        for family in ("volume", "volatility", "fee_yield", "crash"):
            self.assertTrue(
                torch.allclose(
                    getattr(baseline, family)[:, 2:],
                    getattr(changed, family)[:, 2:],
                    atol=1e-6,
                    equal_nan=True,
                ),
                family,
            )

    def test_fee_and_volatility_are_nan_at_first_decision(self):
        targets, masks = self.build()
        self.assertFalse(bool(masks.fee_yield[0, 0].any()))
        self.assertFalse(bool(masks.volatility[0, 0].any()))
        self.assertFalse(bool(masks.crash[0, 0]))
        # Le volume ne depend pas du prix initial : il reste disponible.
        self.assertTrue(bool(masks.volume[0, 0].all()))

    def test_last_positions_are_masked(self):
        targets, masks = self.build()
        self.assertFalse(bool(masks.volume[0, 8].any()))
        self.assertFalse(bool(masks.volume[0, 6, 2]))  # t=6 + h=3 > 8

    def test_crash_label_on_known_drawdown(self):
        targets, _ = self.build(config=small_config(crash_horizon=1))
        # Chute de 101 -> 95 a l'intervalle 2 : label crash a t=2.
        self.assertEqual(float(targets.crash[0, 2]), 1.0)
        # Montee 100 -> 101 a l'intervalle 1 : pas de crash a t=1.
        self.assertEqual(float(targets.crash[0, 1]), 0.0)

    def test_fee_yield_positive_around_active_bin(self):
        targets, masks = self.build()
        self.assertTrue(bool(masks.fee_yield[0, 2].all()))
        self.assertTrue((targets.fee_yield[0, 2] > 0).all())


class PredictiveLossTests(unittest.TestCase):
    def make_outputs_targets(self):
        torch.manual_seed(3)
        outputs = PredictiveOutputs(
            volume=torch.randn(2, 5, 3),
            volatility=torch.randn(2, 5, 2),
            fee_yield=torch.randn(2, 5, 3),
            crash_logit=torch.randn(2, 5),
        )
        targets = PredictiveTargets(
            volume=torch.randn(2, 5, 3),
            volatility=torch.randn(2, 5, 2),
            fee_yield=torch.randn(2, 5, 3),
            crash=torch.randint(0, 2, (2, 5)).float(),
        )
        masks = PredictiveMasks(
            volume=torch.ones(2, 5, 3, dtype=torch.bool),
            volatility=torch.ones(2, 5, 2, dtype=torch.bool),
            fee_yield=torch.ones(2, 5, 3, dtype=torch.bool),
            crash=torch.ones(2, 5, dtype=torch.bool),
        )
        return outputs, targets, masks

    def test_masked_targets_are_ignored(self):
        outputs, targets, masks = self.make_outputs_targets()
        masks.volume[0, 0] = False
        targets.volume[0, 0] = -1e6
        baseline = predictive_loss(outputs, targets, config=small_config(), masks=masks)
        targets.volume[0, 0] = 1e6
        changed = predictive_loss(outputs, targets, config=small_config(), masks=masks)
        self.assertTrue(torch.equal(baseline["volume_loss"], changed["volume_loss"]))

    def test_nan_targets_are_ignored(self):
        outputs, targets, masks = self.make_outputs_targets()
        baseline = predictive_loss(outputs, targets, config=small_config(), masks=masks)
        targets.fee_yield[1, 4] = float("nan")
        changed = predictive_loss(outputs, targets, config=small_config(), masks=masks)
        # On retire 3 elements sur 30 : la moyenne change, mais reste finie et
        # le loss des autres familles est identique.
        self.assertTrue(torch.isfinite(changed["loss"]))
        self.assertTrue(torch.equal(baseline["volume_loss"], changed["volume_loss"]))

    def test_fully_masked_family_is_zero(self):
        outputs, targets, masks = self.make_outputs_targets()
        masks.fee_yield.fill_(False)
        losses = predictive_loss(outputs, targets, config=small_config(), masks=masks)
        self.assertEqual(float(losses["fee_yield_loss"]), 0.0)
        self.assertTrue(torch.isfinite(losses["loss"]))


class RolloutIntegrationTests(unittest.TestCase):
    def test_env_info_exposes_label_inputs(self):
        env = LPEnv(EnvConfig(**{**BASE, "predictive_head": True}))
        env.reset(seed=0)
        first = dict(env.last_info)
        self.assertGreater(first["price"], 0.0)
        self.assertGreater(first["tvl_sol"], 0.0)
        self.assertGreater(first["bin_step"], 0)
        self.assertIn("flow_sol", first)
        self.assertIn("economic_fee_rate", first)
        self.assertGreaterEqual(first["economic_fee_rate"], 0.0)
        env.step([0, 0, 0, 0])
        second = env.last_info
        self.assertGreater(second["price"], 0.0)
        self.assertIn("flow_sol", second)
        self.assertNotEqual(first["price"], second["price"])

    def test_collect_rollouts_builds_targets(self):
        config = small_config()
        vec = make_vec(3)
        try:
            model = make_model(vec, predictive=config)
            data = collect_rollouts(
                vec,
                model,
                BASE["decisions"],
                [1, 2, 3],
                CPU,
                predictive_config=config,
            )
        finally:
            vec.close()
        targets = data["predictive_targets"]
        masks = data["predictive_masks"]
        self.assertEqual(tuple(targets.volume.shape), (3, 9, 3))
        self.assertEqual(tuple(targets.crash.shape), (3, 9))
        self.assertTrue(bool(masks.volume.any()))
        self.assertGreater(data["predictive_stats"]["label_valid_volume"], 0.5)

    def test_ppo_update_logs_predictive_losses_and_auc(self):
        config = small_config()
        vec = make_vec(4)
        try:
            model = make_model(vec, predictive=config)
            data = collect_rollouts(
                vec,
                model,
                BASE["decisions"],
                [1, 2, 3, 4],
                CPU,
                predictive_config=config,
            )
        finally:
            vec.close()
        # Force les deux classes pour rendre l'AUC calculable.
        data["predictive_targets"].crash.zero_()
        data["predictive_targets"].crash[:, ::2] = 1.0
        data["predictive_masks"].crash.fill_(True)
        cfg = TrainConfig(
            epochs=1,
            minibatch_envs=2,
            predictive_head=True,
            predictive_coef=0.5,
            predictive_horizons=(1, 2, 3),
            predictive_fee_horizon=2,
            predictive_crash_horizon=2,
            predictive_hidden=16,
        )
        adv, returns = advantages(data["rewards"] * 0.1, data["values"], 0.99, 0.95)
        data["adv"] = adv.astype(np.float32)
        data["returns"] = returns.astype(np.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = ppo_update(model, optimizer, data, cfg, CPU)
        expected = {
            "pred_loss",
            "pred_volume_loss",
            "pred_vol_loss",
            "pred_fee_loss",
            "pred_crash_loss",
            "pred_crash_auc",
        }
        self.assertTrue(expected.issubset(stats))
        for key in ("pred_loss", "pred_volume_loss", "pred_vol_loss", "pred_fee_loss", "pred_crash_loss"):
            self.assertTrue(np.isfinite(stats[key]), key)
            self.assertGreaterEqual(stats[key], 0.0, key)
        self.assertIsNotNone(stats["pred_crash_auc"])
        self.assertTrue(np.isfinite(stats["pred_crash_auc"]))
        head_grads = [
            parameter.grad
            for parameter in model.predictive_head.parameters()
            if parameter.grad is not None
        ]
        self.assertTrue(head_grads)
        self.assertGreater(sum(float(grad.abs().sum()) for grad in head_grads), 0.0)

    def test_predictive_coef_zero_leaves_head_untouched(self):
        config = small_config()
        vec = make_vec(2)
        try:
            model = make_model(vec, predictive=config)
            data = collect_rollouts(
                vec,
                model,
                BASE["decisions"],
                [1, 2],
                CPU,
                predictive_config=config,
            )
        finally:
            vec.close()
        before = [parameter.detach().clone() for parameter in model.predictive_head.parameters()]
        cfg = TrainConfig(
            epochs=1,
            minibatch_envs=2,
            predictive_head=True,
            predictive_coef=0.0,
            predictive_horizons=(1, 2, 3),
            predictive_fee_horizon=2,
            predictive_crash_horizon=2,
            predictive_hidden=16,
        )
        adv, returns = advantages(data["rewards"] * 0.1, data["values"], 0.99, 0.95)
        data["adv"] = adv.astype(np.float32)
        data["returns"] = returns.astype(np.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        ppo_update(model, optimizer, data, cfg, CPU)
        for previous, current in zip(before, model.predictive_head.parameters()):
            self.assertTrue(torch.equal(previous, current.detach()))

    def test_detach_latent_controls_transformer_gradient(self):
        config = small_config()
        vec = make_vec(2)
        try:
            reference = make_model(vec, predictive=config, seed=7)
            data = collect_rollouts(
                vec,
                reference,
                BASE["decisions"],
                [1, 2],
                CPU,
                predictive_config=config,
            )
        finally:
            vec.close()
        adv, returns = advantages(data["rewards"] * 0.1, data["values"], 0.99, 0.95)
        data["adv"] = adv.astype(np.float32)
        data["returns"] = returns.astype(np.float32)
        # Avantage nul : la loss PPO n'envoie aucun gradient au transformer, ce qui
        # isole le gradient de la loss predictive.
        data["adv"][:] = 0.0

        def gradient_norm(detach: bool) -> float:
            model = make_model(vec, predictive=config, seed=7)
            model.load_state_dict(reference.state_dict())
            cfg = TrainConfig(
                epochs=1,
                minibatch_envs=2,
                predictive_head=True,
                predictive_coef=1.0,
                predictive_horizons=(1, 2, 3),
                predictive_fee_horizon=2,
                predictive_crash_horizon=2,
                predictive_hidden=16,
                predictive_detach_latent=detach,
                vf_coef=0.0,
                ent_coef=0.0,
            )
            optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
            ppo_update(model, optimizer, data, cfg, CPU)
            grad = model.in_proj.weight.grad
            return 0.0 if grad is None else float(grad.norm())

        detached = gradient_norm(True)
        attached = gradient_norm(False)
        self.assertLess(detached, 1e-6)
        self.assertGreater(attached, 1e-4)


class CheckpointTests(unittest.TestCase):
    def test_round_trip_with_predictive_head(self):
        config = small_config()
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            vec = make_vec(2)
            try:
                model = make_model(vec, predictive=config).eval()
            finally:
                vec.close()
            seq = torch.randn(2, 5, model.n_features)
            with torch.no_grad():
                baseline = model.predictive_head(model(seq, return_hidden=True)[2])
            path = folder / "head_roundtrip.pt"
            torch.save(
                {
                    "model": model.state_dict(),
                    "predictive_config": asdict(config),
                    "predictive_head": True,
                },
                path,
            )
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            restored = LPTransformer(
                model.n_features,
                max_len=model.max_len,
                d_model=16,
                n_heads=2,
                n_layers=1,
                ff_dim=32,
                head_sizes=model.head_sizes,
                predictive_config=PredictiveConfig(**checkpoint["predictive_config"]),
            )
            restored.load_state_dict(checkpoint["model"])
            restored.eval()
            self.assertIsNotNone(restored.predictive_head)
            with torch.no_grad():
                outputs = restored.predictive_head(restored(seq, return_hidden=True)[2])
            for key in ("volume", "volatility", "fee_yield", "crash_logit"):
                self.assertTrue(
                    torch.allclose(getattr(baseline, key), getattr(outputs, key), atol=1e-6),
                    key,
                )

    def test_legacy_checkpoint_loads_into_predictive_model(self):
        vec = make_vec(2)
        try:
            legacy = make_model(vec, predictive=None, seed=1)
            predictive_model = make_model(vec, predictive=small_config(), seed=2)
        finally:
            vec.close()
        _load_init_state(predictive_model, legacy.state_dict())
        for name in ("in_proj.weight", "encoder.layers.0.linear1.weight", "value.weight"):
            self.assertTrue(
                torch.equal(legacy.state_dict()[name], predictive_model.state_dict()[name]),
                name,
            )

    def test_predictive_checkpoint_loads_into_legacy_model(self):
        vec = make_vec(2)
        try:
            predictive_model = make_model(vec, predictive=small_config(), seed=3).eval()
            legacy = make_model(vec, predictive=None, seed=4).eval()
        finally:
            vec.close()
        legacy.load_state_dict(predictive_model.state_dict())
        seq = torch.randn(2, 5, predictive_model.n_features)
        with torch.no_grad():
            logits_a, values_a = predictive_model(seq)
            logits_b, values_b = legacy(seq)
        for first, second in zip(logits_a, logits_b):
            self.assertTrue(torch.allclose(first, second, atol=1e-6))
        self.assertTrue(torch.allclose(values_a, values_b, atol=1e-6))

    def test_init_resets_incompatible_head_shapes(self):
        vec = make_vec(2)
        try:
            source = make_model(vec, predictive=small_config(), seed=5)
            target = make_model(
                vec,
                predictive=small_config(
                    volume_horizons=(1, 2),
                    volatility_horizons=(1,),
                    fee_offsets=(-2, -1, 0, 1, 2),
                    fee_horizon=2,
                    crash_horizon=2,
                    hidden=8,
                ),
                seed=6,
            )
        finally:
            vec.close()
        source_head = {key: value.clone() for key, value in source.state_dict().items() if key.startswith("predictive_head.")}
        _load_init_state(target, source.state_dict())
        # Le transformer est charge ; les tetes de shape incompatible sont
        # laissees a leur initialisation (pas d'erreur).
        self.assertTrue(
            torch.equal(
                source.state_dict()["in_proj.weight"],
                target.state_dict()["in_proj.weight"],
            )
        )
        self.assertEqual(tuple(target.predictive_head.volume_head.weight.shape), (2, 8))
        with torch.no_grad():
            outputs = target.predictive_head(torch.randn(2, 4, 16))
        for tensor in (outputs.volume, outputs.volatility, outputs.fee_yield, outputs.crash_logit):
            self.assertTrue(torch.isfinite(tensor).all())
        self.assertTrue(source_head)  # sanity : la source avait bien une tete

    def test_existing_run_checkpoint_still_loads(self):
        path = ROOT / "runs" / "lp_v6_general_stage2" / "latest.pt"
        if not path.exists():
            self.skipTest("checkpoint existant absent")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        train_meta = checkpoint["train"]
        model = LPTransformer(
            N_FEATURES,
            max_len=289,
            d_model=train_meta["d_model"],
            n_heads=train_meta["n_heads"],
            n_layers=train_meta["n_layers"],
            ff_dim=train_meta["ff_dim"],
        )
        model.load_state_dict(checkpoint["model"])
        self.assertIsNone(model.predictive_head)


class TrainSmokeTests(unittest.TestCase):
    def run_smoke(self, folder: pathlib.Path, predictive: bool) -> pathlib.Path:
        cfg = TrainConfig(
            iterations=2 if predictive else 1,
            n_envs=2,
            n_workers=1,
            epochs=1,
            minibatch_envs=2,
            lr=1e-3,
            d_model=16,
            n_layers=1,
            n_heads=2,
            ff_dim=32,
            seed=5,
            checkpoint_every=1,
            out_dir=str(folder),
            env_kind="base",
            per_token_limit=4,
            predictive_head=predictive,
            predictive_coef=0.2,
            predictive_horizons=(1, 2, 3),
            predictive_fee_horizon=3,
            predictive_crash_horizon=3,
            predictive_hidden=16,
        )
        env_cfg = EnvConfig(**BASE)
        checkpoint = train(cfg, env_cfg)
        self.assertTrue(checkpoint.exists())
        return checkpoint

    def test_smoke_two_iterations_with_predictive_head(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            checkpoint_path = self.run_smoke(folder, predictive=True)
            records = [
                json.loads(line)
                for line in (folder / "log.jsonl").read_text().splitlines()
                if line.strip()
            ]
            self.assertEqual(len(records), 2)
            for record in records:
                self.assertTrue(record["predictive_head"])
                self.assertIsNotNone(record["pred_loss"])
                self.assertGreaterEqual(record["pred_loss"], 0.0)
                self.assertIn("pred_volume_loss", record)
                self.assertIn("pred_vol_loss", record)
                self.assertIn("pred_fee_loss", record)
                self.assertIn("pred_crash_auc", record)
                self.assertGreater(record["label_valid_volume"], 0.0)
            config = json.loads((folder / "config.json").read_text())
            self.assertTrue(config["train"]["predictive_head"])
            self.assertTrue(config["env"]["predictive_head"])
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertTrue(checkpoint["predictive_head"])
            self.assertIsNotNone(checkpoint["predictive_config"])
            self.assertTrue(
                any(key.startswith("predictive_head.") for key in checkpoint["model"])
            )
            restored_config = PredictiveConfig(**checkpoint["predictive_config"])
            restored = LPTransformer(
                checkpoint["n_features"],
                max_len=BASE["decisions"] + 1,
                d_model=16,
                n_heads=2,
                n_layers=1,
                ff_dim=32,
                head_sizes=tuple(checkpoint["action_head_sizes"]),
                predictive_config=checkpoint["predictive_config"],
            )
            self.assertEqual(restored.predictive_config, restored_config)
            restored.load_state_dict(checkpoint["model"])
            restored.eval()
            with torch.no_grad():
                outputs = restored(torch.randn(2, 5, checkpoint["n_features"]), return_hidden=True)
            self.assertTrue(torch.isfinite(outputs[2]).all())

    def test_smoke_default_has_no_predictive_payload(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = pathlib.Path(folder)
            checkpoint_path = self.run_smoke(folder, predictive=False)
            record = json.loads((folder / "log.jsonl").read_text().splitlines()[0])
            self.assertFalse(record["predictive_head"])
            self.assertNotIn("pred_loss", record)
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            self.assertFalse(checkpoint["predictive_head"])
            self.assertIsNone(checkpoint["predictive_config"])
            self.assertFalse(
                any(key.startswith("predictive_head.") for key in checkpoint["model"])
            )


class CliParsingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "scripts" / "train_general.py"
        spec = importlib.util.spec_from_file_location("train_general_cli", path)
        module = importlib.util.module_from_spec(spec)
        assert spec.loader is not None
        spec.loader.exec_module(module)
        cls.module = module

    def test_parse_horizons(self):
        self.assertEqual(self.module.parse_int_list("1,3,12"), (1, 3, 12))
        self.assertEqual(self.module.parse_int_list("-6:6"), tuple(range(-6, 7)))
        self.assertEqual(self.module.parse_int_list("3:1"), (3, 2, 1))

    def test_parse_invalid(self):
        with self.assertRaises(Exception):
            self.module.parse_int_list("a,b")
        with self.assertRaises(Exception):
            self.module.parse_int_list("1,,3")


class ConfigBuilderTests(unittest.TestCase):
    def test_predictive_config_from_train(self):
        cfg = TrainConfig(
            predictive_head=True,
            predictive_horizons=(1, 3, 12),
            predictive_fee_offsets=(-2, -1, 0, 1, 2),
            predictive_fee_horizon=6,
            predictive_crash_horizon=12,
            predictive_crash_drawdown=0.03,
            predictive_hidden=64,
        )
        config = predictive_config_from_train(cfg, minutes_per_decision=5)
        self.assertEqual(config.volume_horizons, (1, 3, 12))
        self.assertEqual(config.volatility_horizons, (1, 3, 12))
        self.assertEqual(config.fee_offsets, (-2, -1, 0, 1, 2))
        self.assertEqual(config.fee_horizon, 6)
        self.assertEqual(config.crash_horizon, 12)
        self.assertEqual(config.crash_drawdown, 0.03)
        self.assertEqual(config.hidden, 64)
        self.assertEqual(config.minutes_per_decision, 5)

    def test_rollout_horizon_too_short_raises(self):
        prices, volume = synthetic_series()
        with self.assertRaises(ValueError):
            predictive_targets_from_series(
                prices,
                volume,
                tvl_sol=np.asarray([100.0]),
                bin_step=np.asarray([25.0]),
                fee_rate=np.asarray([0.01]),
                config=small_config(fee_horizon=20),
            )


if __name__ == "__main__":
    unittest.main()
