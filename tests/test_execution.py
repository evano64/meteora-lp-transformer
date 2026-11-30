"""Tests de la couche d'execution : frais, slippage, echecs, claim/compound.

Les valeurs de reference viennent de ``meteora_lp/chain.py`` (compute units et
loyers mesures on-chain) et des formules documentees dans ``execution.py``.
"""

from __future__ import annotations

import json

import pytest

from meteora_lp.chain import (
    BIN_ARRAY_RENT,
    CLOSE_POSITION_TXS,
    FeeModel,
    INIT_BIN_ARRAY_TX,
    LAMPORTS_PER_SOL,
    OPEN_POSITION_TXS,
    POSITION_RENT,
    SIGNATURE_FEE_LAMPORTS,
)
from meteora_lp.dlmm.pool import LbPool, PoolParams
from meteora_lp.dlmm.position import Position
from meteora_lp.env import EnvConfig, LPEnv
from meteora_lp.execution import (
    CLAIM_TXS,
    COMPOUND_TXS,
    WITHDRAW_ONLY_TXS,
    ExecutionAction,
    ExecutionConfig,
    action_transactions,
    compute_bundle_cost,
    estimate_fee_lamports,
    position_notional_lamports,
    priority_fee_lamports,
    simulate_action,
    simulate_claim,
    simulate_compound,
    simulate_open,
    simulate_reposition,
    simulate_withdraw,
    transaction_cost_lamports,
)


class FakeRng:
    """Generateur deterministe pour controler les tirages d'echec et de bruit."""

    def __init__(self, random_values: list[float], normal_values: list[float] | None = None) -> None:
        self._random = list(random_values)
        self._normal = list(normal_values or [])

    def random(self) -> float:
        if not self._random:
            raise AssertionError("tirages random epuises")
        return self._random.pop(0)

    def normal(self, loc: float = 0.0, scale: float = 1.0) -> float:
        if not self._normal:
            raise AssertionError("tirages normal epuises")
        return self._normal.pop(0)


def config(**overrides: object) -> ExecutionConfig:
    base: dict[str, object] = {
        "priority_micro_lamports_per_cu": 100_000.0,
        "slippage_bps": 10.0,
        "failure_probability": 0.0,
        "retry_attempts": 0,
        "latency_ms": 0.0,
        "latency_jitter_ms": 0.0,
    }
    base.update(overrides)
    return ExecutionConfig(**base)  # type: ignore[arg-type]


def fee_model(cfg: ExecutionConfig) -> FeeModel:
    return FeeModel(priority_micro_lamports_per_cu=int(cfg.priority_micro_lamports_per_cu))


class TestPriorityFee:
    def test_priority_fee_is_ceiling_of_cu_times_price(self):
        value = priority_fee_lamports(261_575, 100_000)
        assert value == 26_158
        assert priority_fee_lamports(10_288, 1) == 1
        assert priority_fee_lamports(0, 100_000) == 0
        assert priority_fee_lamports(123, 0.0) == 0
        assert priority_fee_lamports(1, 0.5) == 1

    def test_priority_fee_matches_chain_fee_model(self):
        model = FeeModel(priority_micro_lamports_per_cu=100_000)
        for tx in OPEN_POSITION_TXS + CLOSE_POSITION_TXS + (INIT_BIN_ARRAY_TX,):
            assert (
                transaction_cost_lamports(tx, 100_000)
                == model.tx_cost(tx)
                == tx.signatures * SIGNATURE_FEE_LAMPORTS
                + priority_fee_lamports(tx.compute_units, 100_000)
            )

    def test_bundle_cost_breakdown(self):
        cfg = config()
        breakdown = compute_bundle_cost(OPEN_POSITION_TXS, cfg)
        assert breakdown.transactions == 2
        assert breakdown.compute_units == sum(tx.compute_units for tx in OPEN_POSITION_TXS)
        assert breakdown.priority_lamports + breakdown.signature_lamports == breakdown.total_lamports
        assert breakdown.total_lamports == fee_model(cfg).open_cost()

    def test_estimate_fee_matches_chain_for_each_action(self):
        cfg = config()
        model = fee_model(cfg)
        assert estimate_fee_lamports(cfg, ExecutionAction.OPEN) == model.open_cost()
        assert estimate_fee_lamports(cfg, ExecutionAction.WITHDRAW) == model.close_cost()
        assert estimate_fee_lamports(cfg, ExecutionAction.CLAIM) == model.tx_cost(CLAIM_TXS[0])
        assert (
            estimate_fee_lamports(cfg, ExecutionAction.COMPOUND)
            == model.tx_cost(COMPOUND_TXS[0]) + model.tx_cost(COMPOUND_TXS[1])
        )
        assert (
            estimate_fee_lamports(cfg, ExecutionAction.REPOSITION)
            == model.open_cost() + model.close_cost()
        )
        assert (
            estimate_fee_lamports(cfg, ExecutionAction.OPEN, 2)
            == model.open_cost() + 2 * model.bin_array_cost()
        )

    def test_compute_unit_buffer_increases_fee(self):
        plain = config()
        buffered = config(compute_unit_buffer=1.2)
        assert estimate_fee_lamports(buffered, ExecutionAction.OPEN) > estimate_fee_lamports(
            plain, ExecutionAction.OPEN
        )

    def test_invalid_priority_inputs(self):
        with pytest.raises(ValueError):
            priority_fee_lamports(-1, 100_000)
        with pytest.raises(ValueError):
            priority_fee_lamports(1.5, 100_000)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            priority_fee_lamports(1_000, -1.0)
        with pytest.raises(ValueError):
            priority_fee_lamports(1_000, 1e12)
        with pytest.raises(ValueError):
            transaction_cost_lamports(OPEN_POSITION_TXS[0], 100_000, signature_fee_lamports=-1)


class TestActionCosts:
    def test_open_cost_rent_and_slippage(self):
        cfg = config()
        notional = 10 * LAMPORTS_PER_SOL
        result = simulate_open(cfg, notional, new_bin_arrays=1, rng=1)
        model = fee_model(cfg)
        assert result.success
        assert result.tx_fee_lamports == model.open_cost() + model.bin_array_cost()
        assert result.rent_paid_lamports == POSITION_RENT + BIN_ARRAY_RENT
        assert result.rent_refunded_lamports == 0
        assert result.sunken_rent_lamports == BIN_ARRAY_RENT
        assert result.slippage_lamports == notional * 10 // 10_000
        assert result.cost_lamports == (
            result.tx_fee_lamports + BIN_ARRAY_RENT + result.slippage_lamports
        )
        assert result.cash_cost_lamports == result.tx_fee_lamports + POSITION_RENT + BIN_ARRAY_RENT
        assert result.all_in_lamports == result.cash_cost_lamports + result.slippage_lamports
        assert result.new_bin_arrays == 1

    def test_reposition_rent_is_neutral(self):
        cfg = config()
        result = simulate_reposition(cfg, 5 * LAMPORTS_PER_SOL, new_bin_arrays=0, rng=1)
        model = fee_model(cfg)
        assert result.success
        assert result.tx_fee_lamports == model.open_cost() + model.close_cost()
        assert result.rent_paid_lamports == POSITION_RENT
        assert result.rent_refunded_lamports == POSITION_RENT
        assert result.net_rent_lamports == 0
        assert result.sunken_rent_lamports == 0
        assert result.cost_lamports == result.tx_fee_lamports + result.slippage_lamports
        assert result.cash_cost_lamports == result.tx_fee_lamports

    def test_close_withdraw_refunds_position_rent(self):
        cfg = config()
        result = simulate_withdraw(cfg, 5 * LAMPORTS_PER_SOL, rng=1)
        model = fee_model(cfg)
        assert result.success
        assert result.tx_fee_lamports == model.close_cost()
        assert result.rent_paid_lamports == 0
        assert result.rent_refunded_lamports == POSITION_RENT
        assert result.slippage_lamports == 0  # un retrait DLMM ne swap pas
        assert result.cost_lamports == result.tx_fee_lamports
        assert result.cash_cost_lamports == result.tx_fee_lamports - POSITION_RENT
        assert result.cash_cost_lamports < 0  # remboursement net

    def test_partial_withdraw_keeps_position_rent(self):
        cfg = config()
        result = simulate_withdraw(cfg, LAMPORTS_PER_SOL, close_position=False, rng=1)
        model = fee_model(cfg)
        assert result.tx_fee_lamports == model.tx_cost(WITHDRAW_ONLY_TXS[0])
        assert result.rent_refunded_lamports == 0
        assert result.sunken_rent_lamports == 0

    def test_claim_has_no_rent_and_no_slippage_by_default(self):
        cfg = config()
        result = simulate_claim(cfg, 2 * LAMPORTS_PER_SOL, rng=1)
        model = fee_model(cfg)
        assert result.tx_fee_lamports == model.tx_cost(CLAIM_TXS[0])
        assert result.rent_paid_lamports == 0
        assert result.slippage_lamports == 0
        assert result.cost_lamports == result.tx_fee_lamports

    def test_compound_claims_and_redeposits_with_slippage(self):
        cfg = config()
        result = simulate_compound(cfg, LAMPORTS_PER_SOL, rng=1)
        model = fee_model(cfg)
        assert result.tx_fee_lamports == model.tx_cost(COMPOUND_TXS[0]) + model.tx_cost(
            COMPOUND_TXS[1]
        )
        assert result.slippage_lamports == LAMPORTS_PER_SOL * 10 // 10_000
        assert result.cost_lamports == result.tx_fee_lamports + result.slippage_lamports

    def test_slippage_overrides_per_action(self):
        cfg = config(withdraw_slippage_bps=5.0, claim_slippage_bps=3.0, compound_slippage_bps=2.0)
        withdrawn = simulate_withdraw(cfg, 10**9, rng=1)
        claimed = simulate_claim(cfg, 10**9, rng=1)
        compounded = simulate_compound(cfg, 10**9, rng=1)
        assert withdrawn.slippage_lamports == 500_000
        assert claimed.slippage_lamports == 300_000
        assert compounded.slippage_lamports == 200_000

    def test_zero_notional_has_no_slippage(self):
        cfg = config()
        for runner in (simulate_open, simulate_reposition, simulate_withdraw):
            result = runner(cfg, 0, rng=1)
            assert result.slippage_lamports == 0


class TestSlippage:
    def test_latency_adds_adverse_slippage(self):
        cfg = config(
            latency_ms=500.0,
            slippage_bps=5.0,
            slippage_bps_per_second=10.0,
        )
        result = simulate_open(cfg, 10**9, rng=1)
        # 5 bps de base + 0,5 s x 10 bps/s = 10 bps
        assert result.slippage_bps == pytest.approx(10.0)
        assert result.slippage_lamports == 1_000_000

    def test_slippage_noise_is_drawn(self):
        cfg = config(slippage_sigma_bps=20.0)
        result = simulate_open(cfg, 10**9, rng=FakeRng(random_values=[0.5], normal_values=[25.0]))
        assert result.slippage_bps == pytest.approx(35.0)
        assert result.slippage_lamports == 3_500_000

    def test_slippage_tolerance_failure(self):
        cfg = config(
            slippage_bps=10.0,
            slippage_sigma_bps=100.0,
            max_slippage_bps=50.0,
            retry_attempts=1,
        )
        rng = FakeRng(random_values=[0.5, 0.5], normal_values=[100.0, 100.0])
        result = simulate_open(cfg, LAMPORTS_PER_SOL, rng=rng)
        assert not result.success
        assert result.attempts == 2
        assert result.failed_attempts == 2
        assert "slippage" in (result.error or "")
        assert result.slippage_lamports == 0
        assert result.rent_paid_lamports == 0
        assert result.cost_lamports == result.tx_fee_lamports

    def test_slippage_is_capped_at_tolerance_for_success(self):
        cfg = config(slippage_bps=10.0, slippage_sigma_bps=10.0, max_slippage_bps=50.0)
        result = simulate_open(cfg, 10**9, rng=FakeRng(random_values=[0.5], normal_values=[35.0]))
        assert result.success
        assert result.slippage_bps == pytest.approx(45.0)
        assert result.slippage_lamports == 4_500_000


class TestFailuresAndRetries:
    def test_always_failing_transaction_runs_all_attempts(self):
        cfg = config(failure_probability=1.0, retry_attempts=2)
        result = simulate_open(cfg, LAMPORTS_PER_SOL, new_bin_arrays=1, rng=1)
        assert not result.success
        assert result.attempts == 3
        assert result.failed_attempts == 3
        assert result.rent_paid_lamports == 0
        assert result.rent_refunded_lamports == 0
        assert result.sunken_rent_lamports == 0
        assert result.slippage_lamports == 0
        assert result.cost_lamports == result.tx_fee_lamports
        txs = action_transactions(ExecutionAction.OPEN, 1)
        expected = sum(
            compute_bundle_cost(txs, cfg, priority_multiplier=1.5**attempt).total_lamports
            for attempt in range(3)
        )
        assert result.tx_fee_lamports == expected
        assert result.priority_micro_lamports_per_cu == pytest.approx(100_000 * 1.5**2)

    def test_retry_succeeds_after_one_failure(self):
        cfg = config(failure_probability=0.5, retry_attempts=1)
        rng = FakeRng(random_values=[0.1, 0.9])
        result = simulate_open(cfg, LAMPORTS_PER_SOL, rng=rng)
        assert result.success
        assert result.attempts == 2
        assert result.failed_attempts == 1
        txs = action_transactions(ExecutionAction.OPEN)
        expected = compute_bundle_cost(txs, cfg, priority_multiplier=1.0).total_lamports + (
            compute_bundle_cost(txs, cfg, priority_multiplier=1.5).total_lamports
        )
        assert result.tx_fee_lamports == expected
        assert result.rent_paid_lamports == POSITION_RENT
        assert result.slippage_lamports == LAMPORTS_PER_SOL * 10 // 10_000

    def test_retry_priority_is_higher(self):
        cfg = config(failure_probability=1.0, retry_attempts=1)
        first_only = config(failure_probability=1.0, retry_attempts=0)
        one = simulate_open(first_only, 10**9, rng=1)
        two = simulate_open(cfg, 10**9, rng=1)
        txs = action_transactions(ExecutionAction.OPEN)
        base = compute_bundle_cost(txs, cfg, priority_multiplier=1.0).total_lamports
        retried = compute_bundle_cost(txs, cfg, priority_multiplier=1.5).total_lamports
        assert one.tx_fee_lamports == base
        assert two.tx_fee_lamports == base + retried
        assert retried > base

    def test_no_fee_charged_on_dropped_transaction(self):
        cfg = config(failure_probability=1.0, retry_attempts=2, charge_fee_on_failure=False)
        result = simulate_claim(cfg, 10**9, rng=1)
        assert not result.success
        assert result.tx_fee_lamports == 0
        assert result.cost_lamports == 0

    def test_retry_without_failure_fee_charges_only_success(self):
        cfg = config(
            failure_probability=0.5,
            retry_attempts=1,
            charge_fee_on_failure=False,
        )
        result = simulate_claim(cfg, 10**9, rng=FakeRng([0.1, 0.9]))
        assert result.success
        assert result.attempts == 2
        expected = compute_bundle_cost(
            CLAIM_TXS, cfg, priority_multiplier=1.5
        ).total_lamports
        assert result.tx_fee_lamports == expected

    def test_failed_claim_does_not_apply_slippage(self):
        cfg = config(failure_probability=1.0, claim_slippage_bps=10.0, retry_attempts=0)
        result = simulate_claim(cfg, 10**9, rng=1)
        assert not result.success
        assert result.slippage_lamports == 0


class TestBoundsAndValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"priority_micro_lamports_per_cu": -1.0},
            {"priority_micro_lamports_per_cu": 1e12},
            {"slippage_bps": -0.1},
            {"slippage_bps": 200.0},
            {"slippage_sigma_bps": -1.0},
            {"slippage_bps_per_second": -1.0},
            {"max_slippage_bps": 10_000.1},
            {"withdraw_slippage_bps": -1.0},
            {"claim_slippage_bps": 1_000.0},
            {"compound_slippage_bps": -1.0},
            {"failure_probability": -0.1},
            {"failure_probability": 1.1},
            {"retry_attempts": -1},
            {"retry_attempts": 11},
            {"retry_priority_multiplier": 0.5},
            {"latency_ms": -1.0},
            {"latency_jitter_ms": -1.0},
            {"latency_ms": 100.0, "max_latency_ms": 50.0},
            {"max_latency_ms": 0.0},
            {"compute_unit_buffer": 0.5},
            {"compute_unit_buffer": 20.0},
            {"signature_fee_lamports": -1},
            {"rent_position_lamports": -1},
            {"rent_bin_array_lamports": -1},
            {"signature_fee_lamports": 1.5},
            {"priority_micro_lamports_per_cu": 1e8, "retry_attempts": 10, "retry_priority_multiplier": 10.0},
        ],
    )
    def test_invalid_config_is_rejected(self, kwargs):
        with pytest.raises(ValueError):
            config(**kwargs)

    def test_invalid_simulation_inputs(self):
        cfg = config()
        with pytest.raises(ValueError):
            simulate_open(cfg, -1)
        with pytest.raises(ValueError):
            simulate_open(cfg, 1.0)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            simulate_open(cfg, 10, -1)
        with pytest.raises(ValueError):
            simulate_open(cfg, 10, 257)
        with pytest.raises(ValueError):
            simulate_open(cfg, 10, timestamp=-1.0)
        with pytest.raises(ValueError):
            simulate_action(cfg, "inconnue")
        with pytest.raises(ValueError):
            simulate_action(cfg, ExecutionAction.CLAIM, 10, 1)
        with pytest.raises(ValueError):
            action_transactions(ExecutionAction.WITHDRAW, 1)
        with pytest.raises(ValueError):
            compute_bundle_cost((), cfg)

    def test_action_transactions_close_variants(self):
        assert action_transactions(ExecutionAction.WITHDRAW, close_position=True) == CLOSE_POSITION_TXS
        assert action_transactions(ExecutionAction.WITHDRAW, close_position=False) == WITHDRAW_ONLY_TXS
        assert action_transactions(ExecutionAction.CLAIM) == CLAIM_TXS
        assert action_transactions(ExecutionAction.COMPOUND) == COMPOUND_TXS

    def test_bps_zero_is_allowed(self):
        cfg = config(slippage_bps=0.0, max_slippage_bps=0.0, withdraw_slippage_bps=0.0)
        result = simulate_open(cfg, 10**9, rng=1)
        assert result.slippage_lamports == 0

    def test_numpy_integers_are_accepted(self):
        import numpy as np

        cfg = config()
        assert priority_fee_lamports(np.int64(261_575), 100_000) == 26_158
        result = simulate_open(
            cfg,
            np.int64(10**9),
            np.int64(1),
            rng=1,
        )
        assert result.success
        assert result.new_bin_arrays == 1


class TestEnvironmentHooks:
    def test_from_env_reads_fee_model(self):
        env = LPEnv(EnvConfig(decisions=1, priority_micro_fixed=123_456))
        env.reset(seed=0)
        cfg = ExecutionConfig.from_env(env)
        assert cfg.priority_micro_lamports_per_cu == 123_456
        assert cfg.signature_fee_lamports == SIGNATURE_FEE_LAMPORTS

    def test_from_env_rejects_non_env_object(self):
        with pytest.raises(TypeError):
            ExecutionConfig.from_env(object())
        with pytest.raises(TypeError):
            ExecutionConfig.from_env(type("E", (), {"cfg": object()})())

    def test_to_fee_model_round_trip(self):
        cfg = config(priority_micro_lamports_per_cu=123_456)
        model = cfg.to_fee_model()
        assert model.priority_micro_lamports_per_cu == 123_456
        assert model.signature_fee == SIGNATURE_FEE_LAMPORTS
        assert model.open_cost() == estimate_fee_lamports(cfg, ExecutionAction.OPEN)

    def test_position_notional_includes_pending_fees(self):
        pool = LbPool(PoolParams(bin_step=100, base_factor=2500), active_id=0, now=0)
        position = Position.open(-2, 5)
        used_x, used_y = position.deposit(pool, 10**9, 10**9, "spot")
        assert used_x > 0 and used_y > 0
        before = position_notional_lamports(position, pool)
        pool.swap(10**8, swap_for_y=True, now=10)
        after = position_notional_lamports(position, pool)
        assert before > 0
        assert after != before
        amount_x, amount_y = position.amounts(pool)
        pending_x, pending_y = position.peek_pending_fees(pool)
        expected = (
            ((amount_x + pending_x) * pool.price(pool.active_id) >> 64) + amount_y + pending_y
        )
        assert after == expected

    def test_result_to_dict_is_json_serialisable(self):
        result = simulate_open(config(), 10**9, rng=1)
        payload = result.to_dict()
        assert payload["action"] == "open"
        assert payload["cost_sol"] == pytest.approx(result.cost_lamports / LAMPORTS_PER_SOL)
        json.dumps(payload)


class TestDeterminism:
    def test_same_seed_gives_same_result(self):
        cfg = config(
            failure_probability=0.1,
            retry_attempts=2,
            latency_jitter_ms=100.0,
            slippage_sigma_bps=20.0,
        )
        first = simulate_reposition(cfg, 5 * LAMPORTS_PER_SOL, 1, rng=42)
        second = simulate_reposition(cfg, 5 * LAMPORTS_PER_SOL, 1, rng=42)
        assert first == second

    def test_different_seeds_change_random_draws(self):
        cfg = config(
            failure_probability=0.0,
            latency_jitter_ms=100.0,
            slippage_sigma_bps=20.0,
        )
        first = simulate_open(cfg, 5 * LAMPORTS_PER_SOL, rng=0)
        second = simulate_open(cfg, 5 * LAMPORTS_PER_SOL, rng=1)
        assert (first.latency_ms, first.slippage_lamports) != (
            second.latency_ms,
            second.slippage_lamports,
        )

    def test_timestamp_and_completion(self):
        cfg = config(latency_ms=250.0)
        result = simulate_claim(cfg, 10**9, timestamp=1_700_000_000.0, rng=1)
        assert result.timestamp == 1_700_000_000.0
        assert result.completion_timestamp == pytest.approx(1_700_000_000.25)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
