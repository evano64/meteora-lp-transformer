"""Tests d'integration du coeur : features v2, largeurs v2 et modele d'execution.

Les tests verifient :

- la compatibilite par defaut (shapes, rollouts bit a bit, checkpoints) ;
- le layout features v2 / n_features / feature_names / dimension du transformer ;
- les largeurs v2 sur GTA6 (1 bin et 0.5 %) ;
- les couts d'execution (priority fee, slippage, echec atomique, claim) ;
- un smoke training de 2 iterations avec `features_v2=True` et `widths_v2=True`.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import tempfile
import unittest
from dataclasses import asdict

import numpy as np
import torch

from meteora_lp.actions_v2 import WIDTH_LABELS as WIDTH_LABELS_V2
from meteora_lp.actions_v2 import WIDTH_PCTS as WIDTH_PCTS_V2
from meteora_lp.chain import LAMPORTS_PER_SOL, POSITION_RENT
from meteora_lp.dlmm.pool import PoolParams
from meteora_lp.dlmm.qmath import price_from_id
from meteora_lp.env import (
    ACTION_HEAD_SIZES,
    ACTION_HEAD_SIZES_V2,
    FEATURE_NAMES,
    N_FEATURES,
    WIDTH_PCTS,
    EnvConfig,
    LPEnv,
    action_head_sizes,
    bin_of_price,
    feature_dim,
    feature_names_for,
)
from meteora_lp.features_v2 import FEATURE_NAMES_V2, N_FEATURES_V2
from meteora_lp.hard_env import HardTokenEnv
from meteora_lp.market import MarketPath
from meteora_lp.model import LPTransformer
from meteora_lp.ppo import TrainConfig, collect_rollouts, train
from meteora_lp.vec_env import LocalVecEnv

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

# Digest d'un rollout deterministe produit par la version AVANT integration
# (env par defaut, 8 pas, seed 42, actions issues de default_rng(7)).
LEGACY_DIGEST = "feb13f89c151bc3a3f6ff83577e42e16f9431519ba50c2fb159792144e201543"


def make_env(**overrides) -> LPEnv:
    cfg = dict(BASE)
    cfg.update(overrides)
    return LPEnv(EnvConfig(**cfg))


def random_actions(seed: int, count: int, head_sizes=ACTION_HEAD_SIZES):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield [int(rng.integers(size)) for size in head_sizes]


class _ZeroFeeModel:
    """Modele de frais neutre pour un HardTokenEnv minimal."""

    def fee(self, env, decision: int) -> int:
        return 0


class _FixedFeeModel:
    """Modele de frais constant, pour tarifer un claim externe."""

    def __init__(self, fee_lamports: int = 1_000_000) -> None:
        self.fee_lamports = int(fee_lamports)

    def fee(self, env, decision: int) -> int:
        return self.fee_lamports


class _StubHardDataset:
    """Dataset minimal deterministe : prix plat, aucune liquidite reelle."""

    def __init__(self, decisions: int = 6, fee_model=None) -> None:
        self.decisions = decisions
        self.fee_model = fee_model or _ZeroFeeModel()

    def sample(self, rng: np.random.Generator, decisions: int = 6, augment: bool = True) -> dict:
        n = self.decisions
        p0 = 1e-4
        bars = [
            {"open": p0, "high": p0 * 1.001, "low": p0 * 0.999, "close": p0, "volume": 1000.0}
            for _ in range(n)
        ]
        path = MarketPath(
            log_price=np.zeros(n * 5 + 1),
            activity=np.ones(n * 5),
            sigma=np.zeros(n * 5),
            params={"generator": "stub"},
        )
        start = bin_of_price(p0 * 10 ** (9 - 6), 25)
        return {
            "name": "STUB",
            "ath_close": p0,
            "bars": bars,
            "chute": [True] * n,
            "path": path,
            "real_bins": {str(start): (0, 0, 0)},
            "existing_arrays": (),
            "bin_step": 25,
            "decimals": 6,
            "fee_rate": 1e-3,
            "tvl_sol": 100.0,
            "floor_value": 0,
            "lp_share": 0.5,
            "observed_volume": np.zeros(n),
            "fee_model": self.fee_model,
            "decisions": n,
        }


def make_hard_env(*, decisions: int = 6, fee_model=None, **overrides) -> HardTokenEnv:
    cfg = dict(BASE)
    cfg.update(decisions=decisions, ctx=4, gas_sol=0.2, turnover_fixed=0.0)
    cfg.update(overrides)
    return HardTokenEnv(_StubHardDataset(decisions, fee_model), EnvConfig(**cfg))


GTA6_BIN_STEP = 20
GTA6_ACTIVE = -4537
GTA6_P0_SOL = price_from_id(GTA6_ACTIVE, GTA6_BIN_STEP) / (1 << 64) * 1e6 / 1e9


def gta6_params() -> PoolParams:
    return PoolParams(
        bin_step=GTA6_BIN_STEP,
        base_factor=10000,
        filter_period=30,
        decay_period=600,
        reduction_factor=5000,
        variable_fee_control=20000,
        max_volatility_accumulator=350000,
        protocol_share=1000,
        collect_fee_mode=0,
        fee_scale=1e-9,
    )


def make_gta6_env(**overrides) -> LPEnv:
    cfg = EnvConfig(
        decisions=4,
        ctx=2,
        pool_params_override=gta6_params(),
        p0_sol_fixed=GTA6_P0_SOL,
        capital_sol_fixed=5.0,
        tvl_sol_fixed=100.0,
        turnover_fixed=0.0,
        retail_rate_fixed=0.05,
        priority_micro_fixed=100_000,
        **overrides,
    )
    return LPEnv(cfg)


class DefaultCompatibilityTests(unittest.TestCase):
    def test_defaults_preserve_legacy_layout(self):
        cfg = EnvConfig()
        self.assertFalse(cfg.features_v2)
        self.assertFalse(cfg.widths_v2)
        self.assertFalse(cfg.execution_model)
        self.assertEqual(action_head_sizes(cfg), ACTION_HEAD_SIZES)
        self.assertEqual(feature_dim(cfg), N_FEATURES)
        self.assertEqual(feature_names_for(cfg)[: len(FEATURE_NAMES)], FEATURE_NAMES)
        self.assertEqual(EnvConfig(**asdict(cfg)), cfg)

    def test_default_env_shapes_and_names(self):
        env = make_env()
        obs = env.reset(seed=1)
        self.assertEqual(env.n_features, N_FEATURES)
        self.assertEqual(env.action_head_sizes, ACTION_HEAD_SIZES)
        self.assertEqual(env.width_pcts, WIDTH_PCTS)
        self.assertEqual(len(env.feature_names), env.n_features)
        self.assertEqual(obs.shape, (BASE["ctx"], N_FEATURES))
        self.assertTrue(np.isfinite(obs).all())

    def test_default_rollout_is_bit_identical_to_legacy(self):
        env = make_env()
        obs = env.reset(seed=42)
        digest = hashlib.sha256(np.asarray(obs, dtype=np.float32).tobytes())
        rng = np.random.default_rng(7)
        for _ in range(BASE["decisions"]):
            action = [int(rng.integers(size)) for size in ACTION_HEAD_SIZES]
            window, reward, _, _ = env.step(action)
            digest.update(np.asarray(window, dtype=np.float32).tobytes())
            digest.update(np.float64(reward).tobytes())
        self.assertEqual(digest.hexdigest(), LEGACY_DIGEST)

    def test_default_info_has_no_execution_fields(self):
        env = make_env()
        env.reset(seed=2)
        _, _, _, info = env.step([1, 2, 2, 0])
        self.assertNotIn("exec_action", info)
        self.assertNotIn("exec_cost_sol", info)

    def test_old_checkpoint_config_still_loads(self):
        # Un ancien checkpoint ne contient pas les nouveaux champs : les defauts
        # doivent reconstruire exactement le modele historique.
        old_env = {
            "decisions": 8,
            "ctx": 4,
            "capital_sol_fixed": 5.0,
            "p0_sol_fixed": 1e-4,
            "tvl_sol_fixed": 100.0,
            "turnover_fixed": 8.0,
            "retail_rate_fixed": 0.05,
            "priority_micro_fixed": 100_000,
            "reward_mode": "hedged",
        }
        cfg = EnvConfig(**old_env)
        self.assertFalse(cfg.features_v2)
        self.assertEqual(feature_dim(cfg), N_FEATURES)
        model = LPTransformer(feature_dim(cfg), max_len=9, d_model=32, n_heads=4, n_layers=2, ff_dim=64)
        state = model.state_dict()
        self.assertEqual(tuple(state["in_proj.weight"].shape), (32, N_FEATURES))
        self.assertEqual(tuple(state["heads.1.weight"].shape), (len(WIDTH_PCTS), 32))
        fresh = LPTransformer(feature_dim(cfg), max_len=9, d_model=32, n_heads=4, n_layers=2, ff_dim=64)
        fresh.load_state_dict(state)


class FeatureLayoutTests(unittest.TestCase):
    def test_feature_dim_for_all_flag_combinations(self):
        for features_v2 in (False, True):
            for widths_v2 in (False, True):
                cfg = EnvConfig(features_v2=features_v2, widths_v2=widths_v2)
                expected = (
                    len(FEATURE_NAMES)
                    + (N_FEATURES_V2 if features_v2 else 0)
                    + sum(ACTION_HEAD_SIZES_V2 if widths_v2 else ACTION_HEAD_SIZES)
                )
                self.assertEqual(feature_dim(cfg), expected)
                self.assertEqual(len(feature_names_for(cfg)), expected)

    def test_features_v2_window_layout_and_names(self):
        env = make_env(features_v2=True, decisions=6)
        window = env.reset(seed=3)
        self.assertEqual(env.n_features, N_FEATURES + N_FEATURES_V2)
        self.assertEqual(window.shape, (BASE["ctx"], env.n_features))
        self.assertTrue(np.isfinite(window).all())
        self.assertEqual(env.feature_names[: len(FEATURE_NAMES)], FEATURE_NAMES)
        self.assertEqual(
            env.feature_names[len(FEATURE_NAMES): len(FEATURE_NAMES) + N_FEATURES_V2],
            FEATURE_NAMES_V2,
        )
        # Les blocs one-hot d'action restent en fin de vecteur, un 1 par tete.
        offset = len(FEATURE_NAMES) + N_FEATURES_V2
        cursor = offset
        for size in ACTION_HEAD_SIZES:
            self.assertEqual(float(window[-1, cursor: cursor + size].sum()), 1.0)
            cursor += size
        self.assertEqual(cursor, env.n_features)
        # Les features v2 ne sont pas toutes nulles apres quelques pas.
        for t in range(3):
            window, _, _, _ = env.step([1, 2, 2, 0] if t == 0 else [0, 0, 0, 0])
        v2_block = window[-1, len(FEATURE_NAMES): len(FEATURE_NAMES) + N_FEATURES_V2]
        self.assertGreater(float(np.abs(v2_block).sum()), 0.0)

    def test_widths_v2_head_and_onehot(self):
        env = make_env(widths_v2=True)
        window = env.reset(seed=4)
        self.assertEqual(env.action_head_sizes, ACTION_HEAD_SIZES_V2)
        self.assertEqual(env.action_head_sizes, (3, 8, 5, 3))
        self.assertEqual(env.n_features, N_FEATURES + 3)
        self.assertEqual(window.shape, (BASE["ctx"], env.n_features))
        width_offset = len(FEATURE_NAMES) + 3
        self.assertEqual(float(window[-1, width_offset: width_offset + 8].sum()), 1.0)
        self.assertIn("action_width_1_bin", env.feature_names)
        self.assertIn("action_width_35_pct", env.feature_names)
        self.assertEqual(len(WIDTH_PCTS_V2), 8)
        self.assertEqual(len(WIDTH_LABELS_V2), 8)

    def test_hard_env_exposes_features_v2_layout(self):
        env = make_hard_env(features_v2=True, widths_v2=True)
        obs = env.reset(seed=5)
        self.assertEqual(env.n_features, N_FEATURES + N_FEATURES_V2 + 3)
        self.assertEqual(obs.shape, (BASE["ctx"], env.n_features))
        for t in range(4):
            obs, reward, _, info = env.step([1, 0, 2, 0] if t == 0 else [0, 0, 0, 0])
            self.assertEqual(obs.shape, (BASE["ctx"], env.n_features))
            self.assertTrue(np.isfinite(obs).all())
            self.assertTrue(math.isfinite(reward))
            self.assertEqual(info["token"], "STUB")

    def test_vec_env_reads_dimension_from_env(self):
        cfg = EnvConfig(**{**BASE, "features_v2": True, "widths_v2": True})
        vec = LocalVecEnv(cfg, 2)
        try:
            obs = vec.reset([11, 12])
            self.assertEqual(vec.n_features, N_FEATURES + N_FEATURES_V2 + 3)
            self.assertEqual(vec.action_head_sizes, ACTION_HEAD_SIZES_V2)
            # LocalVecEnv renvoie la derniere ligne de chaque fenetre.
            self.assertEqual(obs.shape, (2, vec.n_features))
            feats, rewards, infos = vec.step(np.zeros((2, len(vec.action_head_sizes)), dtype=np.int64))
            self.assertEqual(feats.shape, (2, vec.n_features))
            self.assertEqual(rewards.shape, (2,))
            self.assertEqual(len(infos), 2)
        finally:
            vec.close()

    def test_ppo_rollout_uses_env_dimension(self):
        cfg = EnvConfig(**{**BASE, "decisions": 4, "features_v2": True, "widths_v2": True})
        vec = LocalVecEnv(cfg, 2)
        try:
            torch.manual_seed(0)
            model = LPTransformer(
                vec.n_features,
                max_len=cfg.decisions + 1,
                d_model=16,
                n_heads=2,
                n_layers=1,
                ff_dim=32,
                head_sizes=vec.action_head_sizes,
            )
            data = collect_rollouts(vec, model, cfg.decisions, [1, 2], torch.device("cpu"))
        finally:
            vec.close()
        self.assertEqual(data["feats"].shape, (2, cfg.decisions + 1, vec.n_features))
        self.assertEqual(data["actions"].shape, (2, cfg.decisions, len(vec.action_head_sizes)))
        self.assertTrue(np.isfinite(data["logps"]).all())
        self.assertTrue(np.isfinite(data["values"]).all())


class WidthsV2Tests(unittest.TestCase):
    def test_legacy_widths_unchanged(self):
        env = make_gta6_env()
        env.reset(seed=0)
        self.assertEqual(env.pool.active_id, GTA6_ACTIVE)
        self.assertEqual([env._width_bins(i) for i in range(5)], [10, 25, 48, 70, 70])

    def test_gta6_one_bin_and_half_percent(self):
        env = make_gta6_env(widths_v2=True)
        env.reset(seed=0)
        self.assertEqual(env.pool.active_id, GTA6_ACTIVE)
        self.assertEqual(
            [env._width_bins(i) for i in range(8)],
            [1, 3, 5, 10, 25, 48, 70, 70],
        )

    def test_gta6_open_one_bin_is_exactly_one_bin(self):
        env = make_gta6_env(widths_v2=True)
        env.reset(seed=0)
        active = env.pool.active_id
        executed = env._apply_action(1, 0, 2, 0)
        self.assertTrue(executed)
        self.assertIsNotNone(env.position)
        assert env.position is not None
        self.assertEqual(env.position.width, 1)
        self.assertEqual(env.position.lower_bin_id, active)
        self.assertEqual(env.position.upper_bin_id, active)

    def test_gta6_open_half_percent_is_three_bins(self):
        env = make_gta6_env(widths_v2=True)
        env.reset(seed=0)
        active = env.pool.active_id
        executed = env._apply_action(1, 1, 2, 0)
        self.assertTrue(executed)
        assert env.position is not None
        self.assertEqual(env.position.width, 3)
        self.assertEqual(env.position.lower_bin_id, active - 1)
        self.assertEqual(env.position.upper_bin_id, active + 1)


class ExecutionTests(unittest.TestCase):
    def test_open_adds_slippage_on_top_of_legacy_cost(self):
        plain = make_env()
        exec_env = make_env(execution_model=True, execution_slippage_bps=10.0)
        plain.reset(seed=3)
        exec_env.reset(seed=3)
        gas_plain = plain.gas
        gas_exec = exec_env.gas
        self.assertTrue(plain._apply_action(1, 3, 2, 0))
        self.assertTrue(exec_env._apply_action(1, 3, 2, 0))
        extra = (gas_exec - exec_env.gas) - (gas_plain - plain.gas)
        result = exec_env.last_exec
        assert result is not None
        self.assertTrue(result.success)
        self.assertEqual(result.action.value, "open")
        self.assertGreater(result.cost_lamports, 0)
        self.assertGreater(result.slippage_lamports, 0)
        self.assertEqual(extra, result.slippage_lamports)
        self.assertLessEqual(result.slippage_lamports, 5_000_001)
        # Le loyer de position reste identique dans les deux modes.
        self.assertEqual(exec_env.rent_locked, plain.rent_locked)
        self.assertEqual(exec_env.rent_locked, POSITION_RENT)

    def test_step_exposes_execution_info(self):
        env = make_env(execution_model=True)
        env.reset(seed=6)
        _, reward, _, info = env.step([1, 2, 2, 0])
        self.assertTrue(math.isfinite(reward))
        self.assertEqual(info["exec_action"], "open")
        self.assertTrue(info["exec_success"])
        self.assertGreater(info["exec_cost_sol"], 0.0)
        self.assertGreater(info["exec_tx_fee_sol"], 0.0)
        self.assertGreaterEqual(info["exec_slippage_sol"], 0.0)

    def test_failure_is_atomic_and_charged(self):
        env = make_env(
            execution_model=True,
            execution_failure_probability=1.0,
            execution_retry_attempts=0,
        )
        env.reset(seed=7)
        gas_before = env.gas
        self.assertFalse(env._apply_action(1, 0, 2, 0))
        self.assertIsNone(env.position)
        self.assertEqual(env.rent_locked, 0)
        self.assertGreater(gas_before - env.gas, 0)
        self.assertLess(gas_before - env.gas, POSITION_RENT)
        assert env.last_exec is not None
        self.assertFalse(env.last_exec.success)
        self.assertEqual(env.last_exec.attempts, 1)

    def test_failure_without_charges_leaves_gas(self):
        env = make_env(
            execution_model=True,
            execution_failure_probability=1.0,
            execution_retry_attempts=0,
            execution_charge_fee_on_failure=False,
        )
        env.reset(seed=7)
        gas_before = env.gas
        self.assertFalse(env._apply_action(1, 0, 2, 0))
        self.assertEqual(env.gas, gas_before)

    def test_close_refunds_rent_and_charges_fee(self):
        env = make_env(execution_model=True)
        env.reset(seed=8)
        self.assertTrue(env._apply_action(1, 2, 2, 0))
        gas_before = env.gas
        self.assertTrue(env._apply_action(2, 0, 0, 0))
        self.assertIsNone(env.position)
        self.assertEqual(env.rent_locked, 0)
        self.assertGreater(env.gas, gas_before)  # loyer rembourse > frais
        assert env.last_exec is not None
        self.assertEqual(env.last_exec.action.value, "withdraw")
        self.assertTrue(env.last_exec.success)

    def test_failed_close_keeps_position(self):
        env = make_env(execution_model=True)
        env.reset(seed=8)
        self.assertTrue(env._apply_action(1, 2, 2, 0))
        from dataclasses import replace

        assert env.exec_cfg is not None
        env.exec_cfg = replace(env.exec_cfg, failure_probability=1.0, retry_attempts=0)
        self.assertFalse(env._apply_action(2, 0, 0, 0))
        self.assertIsNotNone(env.position)
        self.assertEqual(env.rent_locked, POSITION_RENT)

    def test_reposition_keeps_single_position_rent(self):
        env = make_env(execution_model=True, execution_slippage_bps=0.0)
        env.reset(seed=9)
        self.assertTrue(env._apply_action(1, 2, 2, 0))
        gas_before = env.gas
        self.assertTrue(env._apply_action(1, 3, 2, 0))
        assert env.last_exec is not None
        self.assertEqual(env.last_exec.action.value, "reposition")
        self.assertEqual(env.rent_locked, POSITION_RENT)
        self.assertLess(gas_before - env.gas, POSITION_RENT)

    def test_execution_is_deterministic_given_seed(self):
        def rollout() -> tuple[float, float]:
            env = make_env(execution_model=True, execution_slippage_bps=7.0)
            env.reset(seed=12)
            total = 0.0
            for action in ([1, 2, 2, 0], [1, 3, 1, 1], [0, 0, 0, 0], [2, 0, 0, 0]):
                _, reward, _, _ = env.step(action)
                total += reward
            return total, float(env.gas)

        first = rollout()
        second = rollout()
        self.assertEqual(first, second)

    def test_external_fee_claim_is_charged(self):
        plain = make_hard_env(fee_model=_FixedFeeModel(1_000_000), execution_model=False)
        exec_env = make_hard_env(fee_model=_FixedFeeModel(1_000_000), execution_model=True)
        plain.reset(seed=10)
        exec_env.reset(seed=10)
        plain.step([1, 0, 2, 0])
        exec_env.step([1, 0, 2, 0])
        gas_plain = plain.gas
        gas_exec = exec_env.gas
        _, _, _, info_plain = plain.step([0, 0, 0, 0])
        _, _, _, info_exec = exec_env.step([0, 0, 0, 0])
        self.assertGreater(info_exec["external_fee_sol"], 0.0)
        self.assertTrue(info_exec["external_fee_claimed"])
        claim_cost = int(round(info_exec["claim_exec_cost_sol"] * LAMPORTS_PER_SOL))
        self.assertGreater(claim_cost, 0)
        # Au pas 2 (keep), seul le claim externe differe entre les deux modes :
        # le mode execution deduit le cout du claim du gas.
        self.assertEqual((gas_plain - plain.gas) - (gas_exec - exec_env.gas), -claim_cost)
        self.assertAlmostEqual(info_plain["external_fee_sol"], info_exec["external_fee_sol"])

    def test_failed_external_claim_does_not_credit_fee(self):
        env = make_hard_env(fee_model=_FixedFeeModel(1_000_000), execution_model=True)
        env.reset(seed=10)
        env.step([1, 0, 2, 0])
        from dataclasses import replace

        assert env.exec_cfg is not None
        env.exec_cfg = replace(env.exec_cfg, failure_probability=1.0, retry_attempts=0)
        fee_before = float(env.external_fee_y)
        _, _, _, info = env.step([0, 0, 0, 0])
        self.assertFalse(info["external_fee_claimed"])
        self.assertEqual(float(env.external_fee_y), fee_before)
        self.assertFalse(info["claim_exec_success"])


def _write_smoke_dataset(path: pathlib.Path, decisions: int = 6) -> None:
    bars = []
    price = 1e-4
    for index in range(decisions):
        close = price * math.exp(0.002 * math.sin(index))
        bars.append(
            {
                "open": price,
                "high": max(price, close) * 1.01,
                "low": min(price, close) * 0.99,
                "close": close,
                "volume": 1000.0,
            }
        )
        price = close
    token = {
        "name": "SMOKE",
        "ath_close": 1e-4,
        "bars": bars,
        "bin_step": 25,
        "decimals": 6,
        "raw_bins": {},
        "existing_arrays": [],
        "fee_rate": 0.01,
        "tvl_sol": 100.0,
        "floor_value": 0,
        "lp_share": 0.5,
    }
    path.write_text(
        json.dumps({"meta": {"name": "smoke"}, "holdout": [], "tokens": [token]}),
        encoding="utf-8",
    )


class SmokeTrainingTests(unittest.TestCase):
    def test_two_iterations_with_features_and_widths_v2(self):
        with tempfile.TemporaryDirectory(prefix="lp_smoke_") as tmp:
            root = pathlib.Path(tmp)
            dataset = root / "dataset.json"
            _write_smoke_dataset(dataset)
            out = root / "run"
            env_cfg = EnvConfig(
                decisions=6,
                ctx=4,
                features_v2=True,
                widths_v2=True,
                capital_sol_fixed=1.0,
                gas_sol=0.2,
                retail_rate_fixed=0.05,
                turnover_fixed=0.0,
                priority_micro_fixed=100_000,
            )
            train_cfg = TrainConfig(
                iterations=2,
                n_envs=2,
                n_workers=1,
                epochs=1,
                minibatch_envs=2,
                d_model=16,
                n_layers=1,
                n_heads=2,
                ff_dim=32,
                seed=5,
                checkpoint_every=1,
                out_dir=str(out),
                env_kind="hard",
                dataset_path=str(dataset),
            )
            checkpoint = train(train_cfg, env_cfg)
            self.assertTrue(checkpoint.is_file())
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(saved["n_features"], N_FEATURES + N_FEATURES_V2 + 3)
            self.assertEqual(saved["action_head_sizes"], list(ACTION_HEAD_SIZES_V2))
            self.assertTrue(saved["features_v2"])
            self.assertTrue(saved["widths_v2"])
            self.assertFalse(saved["execution_model"])
            self.assertEqual(
                tuple(saved["model"]["in_proj.weight"].shape),
                (16, N_FEATURES + N_FEATURES_V2 + 3),
            )
            self.assertEqual(tuple(saved["model"]["heads.1.weight"].shape), (8, 16))
            # La config complete est stockee dans le checkpoint.
            self.assertTrue(saved["env"]["features_v2"])
            self.assertTrue(saved["env"]["widths_v2"])
            self.assertEqual(EnvConfig(**saved["env"]), env_cfg)
            lines = (out / "log.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            for line in lines:
                record = json.loads(line)
                self.assertTrue(math.isfinite(record["hedged_return_mean"]))
                self.assertTrue(math.isfinite(record["net_pct_mean"]))
            status = json.loads((out / "status.json").read_text(encoding="utf-8"))
            self.assertFalse(status["running"])
            self.assertEqual(status["n_features"], N_FEATURES + N_FEATURES_V2 + 3)


if __name__ == "__main__":
    unittest.main()
