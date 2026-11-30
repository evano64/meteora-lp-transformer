"""Tests unitaires du harness d'évaluation sélectionné.

Les tests couvrent les métriques pures (drawdown, agrégats, décomposition),
la sélection du split test, le recentrage des bins, les baselines analytiques
et un épisode synthétique bout-en-bout dans l'environnement LP.
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
from dataclasses import replace

import numpy as np
import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
for _path in (str(ROOT), str(ROOT / "scripts")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import benchmark_top_tokens as bench  # noqa: E402
import eval_report  # noqa: E402
import evaluate_selected as es  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv  # noqa: E402


def episode_stub(**overrides):
    """Épisode synthétique complet pour tester les agrégateurs."""
    episode = {
        "name": "T",
        "pool": "pool",
        "policy": "transformer",
        "policy_kind": "env",
        "seed": 0,
        "segment": 0,
        "segment_start_day": 0.0,
        "segment_end_day": 1.0,
        "days": 1.0,
        "p0": 1.0,
        "p_end": 1.0,
        "initial_sol": 10.0,
        "final_equity_sol": 10.0,
        "hodl_sol": 10.0,
        "final_pnl_pct": 0.0,
        "hodl_pnl_pct": 0.0,
        "excess_vs_hodl_pct": 0.0,
        "token_hold_pnl_pct": 0.0,
        "excess_vs_token_hold_pct": 0.0,
        "profitable": False,
        "beats_hodl": False,
        "fees_sol": 0.0,
        "fees_pct": 0.0,
        "fees_external_sol": 0.0,
        "fees_internal_sol": 0.0,
        "costs_sol": 0.0,
        "costs_pct": 0.0,
        "il_sol": 0.0,
        "il_pct": 0.0,
        "decomposition_valid": True,
        "repositions": 0,
        "in_range_pct": 0.0,
        "in_range_when_open_pct": None,
        "position_pct": 0.0,
        "max_drawdown_pct": 0.0,
        "underwater_pct": 0.0,
        "underwater_hours": 0.0,
        "time_to_breakeven_hours": 0.0,
        "breakeven_reached": True,
        "final_position_open": False,
    }
    episode.update(overrides)
    return episode


def make_bars(count: int = 16) -> list[dict]:
    """Bougies synthétiques douces autour de 0.001 SOL."""
    bars = []
    price = 0.001
    for index in range(count):
        close = price * (1.0 + 0.01 * math.sin(index))
        bars.append(
            {
                "open": price,
                "high": max(price, close) * 1.002,
                "low": min(price, close) * 0.998,
                "close": close,
                "volume": 1_000.0,
            }
        )
        price = close
    return bars


def make_context(**overrides) -> es.EpisodeContext:
    context = es.EpisodeContext(
        name="T",
        pool="pool",
        policy="fixed_range_20pct",
        seed=1,
        segment=0,
        segment_start_day=0.0,
        segment_end_day=1.0,
        days=1.0,
        p0=0.001,
        p_end=0.001,
    )
    return replace(context, **overrides)


def test_split_segments():
    assert es.split_segments(list(range(10)), 4, 2) == [(0, 4), (4, 8), (8, 10)]
    assert es.split_segments(list(range(10)), 4, 3) == [(0, 4), (4, 10)]
    assert es.split_segments(list(range(6)), 4, 3) == [(0, 6)]
    assert es.split_segments(list(range(2)), 4, 3) == []
    with pytest.raises(ValueError):
        es.split_segments(list(range(10)), 0, 1)


def test_drawdown_stats():
    stats = es.drawdown_stats([120.0, 90.0, 95.0, 130.0], initial=100.0, hours_per_step=1.0)
    assert stats["max_drawdown_pct"] == pytest.approx(25.0)
    assert stats["underwater_pct"] == pytest.approx(40.0)
    assert stats["underwater_hours"] == pytest.approx(2.0)
    assert stats["time_to_breakeven_hours"] == pytest.approx(2.0)
    assert stats["breakeven_reached"] is True

    flat = es.drawdown_stats([110.0, 120.0], initial=100.0, hours_per_step=0.5)
    assert flat["max_drawdown_pct"] == pytest.approx(0.0)
    assert flat["underwater_pct"] == pytest.approx(0.0)
    assert flat["time_to_breakeven_hours"] == pytest.approx(0.0)
    assert flat["breakeven_reached"] is True

    never = es.drawdown_stats([120.0, 90.0, 95.0], initial=100.0, hours_per_step=1.0)
    assert never["max_drawdown_pct"] == pytest.approx(25.0)
    assert never["time_to_breakeven_hours"] is None
    assert never["breakeven_reached"] is False


def test_decompose_pnl():
    decomposition = es.decompose_pnl(fees_sol=2.0, costs_sol=0.5, excess_sol=1.0)
    assert decomposition["il_sol"] == pytest.approx(0.5)
    assert decomposition["fees_sol"] - decomposition["costs_sol"] - decomposition["il_sol"] == pytest.approx(1.0)


def test_aggregate_episodes():
    episodes = [
        episode_stub(
            pool="a",
            final_pnl_pct=10.0,
            excess_vs_hodl_pct=5.0,
            fees_pct=2.0,
            il_pct=1.0,
            max_drawdown_pct=3.0,
            breakeven_reached=True,
            time_to_breakeven_hours=1.0,
            repositions=2.0,
            in_range_pct=50.0,
        ),
        episode_stub(
            pool="a",
            final_pnl_pct=-5.0,
            excess_vs_hodl_pct=-2.0,
            fees_pct=1.0,
            il_pct=4.0,
            max_drawdown_pct=8.0,
            breakeven_reached=False,
            time_to_breakeven_hours=None,
            repositions=4.0,
            in_range_pct=30.0,
        ),
        episode_stub(
            pool="b",
            final_pnl_pct=0.0,
            excess_vs_hodl_pct=0.0,
            fees_pct=0.0,
            il_pct=None,
            max_drawdown_pct=0.0,
            breakeven_reached=True,
            time_to_breakeven_hours=0.0,
            repositions=0.0,
            in_range_pct=10.0,
            segment=1,
            segment_start_day=1.0,
            segment_end_day=2.0,
        ),
    ]
    aggregate = es.aggregate_episodes(episodes)
    assert aggregate["episodes"] == 3
    assert aggregate["tokens"] == 2
    assert aggregate["segments"] == 2
    assert aggregate["pnl_pct_median"] == pytest.approx(0.0)
    assert aggregate["pnl_pct_mean"] == pytest.approx(5.0 / 3.0)
    assert aggregate["profitable_pct"] == pytest.approx(100.0 / 3.0)
    assert aggregate["negative_episodes_pct"] == pytest.approx(100.0 / 3.0)
    assert aggregate["beats_hodl_pct"] == pytest.approx(100.0 / 3.0)
    assert aggregate["fees_pct_median"] == pytest.approx(1.0)
    assert aggregate["il_pct_median"] == pytest.approx(2.5)
    assert aggregate["breakeven_reached_pct"] == pytest.approx(200.0 / 3.0)
    assert aggregate["time_to_breakeven_hours_median"] == pytest.approx(0.5)
    assert aggregate["repositions_median"] == pytest.approx(2.0)
    assert aggregate["in_range_pct_median"] == pytest.approx(30.0)
    assert aggregate["max_drawdown_pct_median"] == pytest.approx(3.0)
    assert aggregate["pnl_pct_p05"] <= aggregate["pnl_pct_median"] <= aggregate["pnl_pct_p95"]


def test_aggregate_empty():
    aggregate = es.aggregate_episodes([])
    assert aggregate["episodes"] == 0
    assert aggregate["tokens"] == 0
    assert aggregate.get("pnl_pct_median") is None


def test_aggregate_pool_medians():
    pools = [
        {
            "policies": {
                "x": {"pnl_pct_median": 10.0, "excess_vs_hodl_pct_median": 5.0},
            }
        },
        {
            "policies": {
                "x": {"pnl_pct_median": -2.0, "excess_vs_hodl_pct_median": -1.0},
            }
        },
    ]
    aggregate = es.aggregate_pool_medians(pools, "x")
    assert aggregate["pools"] == 2
    assert aggregate["pnl_pct_median"] == pytest.approx(4.0)
    assert aggregate["profitable_pools_pct"] == pytest.approx(50.0)
    assert aggregate["beats_hodl_pools_pct"] == pytest.approx(50.0)


def test_analytic_baselines():
    context = make_context(p0=100.0, p_end=90.0)
    prices = [100.0, 110.0, 90.0]
    no_trade = es.analytic_episode(context, prices, capital_sol=10.0, gas_sol=0.5, weight=0.5)
    assert no_trade["excess_vs_hodl_pct"] == pytest.approx(0.0, abs=1e-9)
    assert no_trade["fees_pct"] == pytest.approx(0.0)
    assert no_trade["il_pct"] == pytest.approx(0.0)
    assert no_trade["max_drawdown_pct"] > 0.0
    assert no_trade["breakeven_reached"] is False

    hodl = es.analytic_episode(
        replace(context, policy="hodl_token"),
        prices,
        capital_sol=10.0,
        gas_sol=0.5,
        weight=1.0,
    )
    assert hodl["il_pct"] is None
    assert hodl["excess_vs_hodl_pct"] < 0.0
    assert hodl["final_pnl_pct"] < no_trade["final_pnl_pct"]


def test_fee_share_cap():
    assert es.fee_share_cap(10.0, 90.0) == pytest.approx(0.1)
    assert es.fee_share_cap(10.0, 0.0) == pytest.approx(1.0)
    assert es.fee_share_cap(0.0, 90.0) == pytest.approx(1.0)
    assert 0.0 < es.fee_share_cap(1.19, 1338.0) < 0.01


def test_recenter_bins():
    raw = {"100": [1, 2, 3], "101": [0, 5, 6]}
    shifted = es.recenter_bins(raw, bin_step=10, decimals=6, p0=1.0, snapshot_price=0.5)
    shift = es.bin_of_price(1.0 * 10 ** (9 - 6), 10) - es.bin_of_price(0.5 * 10 ** (9 - 6), 10)
    assert set(shifted) == {str(100 + shift), str(101 + shift)}
    assert shifted[str(100 + shift)] == [1, 2, 3]
    unchanged = es.recenter_bins(raw, bin_step=10, decimals=6, p0=1.0, snapshot_price=0.0)
    assert unchanged == {"100": [1, 2, 3], "101": [0, 5, 6]}


def test_select_token_entries():
    manifest = {
        "tokens": [
            {"name": "B", "pool": "p2", "split": "test"},
            {"name": "A", "pool": "p1", "split": "test"},
            {"name": "C", "pool": "p3", "split": "train"},
        ]
    }
    assert [entry["name"] for entry in es.select_token_entries(manifest, "test")] == ["A", "B"]
    assert [entry["name"] for entry in es.select_token_entries(manifest, "test", limit=1)] == ["A"]
    assert [entry["name"] for entry in es.select_token_entries(manifest, "test", token_filter="p2")] == ["B"]
    with pytest.raises(ValueError):
        es.select_token_entries(manifest, "all")


def test_load_manifest_validation(tmp_path):
    path = tmp_path / "manifest.json"
    path.write_text("{}")
    with pytest.raises(ValueError):
        es.load_manifest(path)
    with pytest.raises(FileNotFoundError):
        es.load_manifest(tmp_path / "missing.json")


def test_sanitize_for_json():
    payload = {
        "a": float("nan"),
        "b": [float("inf"), -float("inf"), 1.0],
        "c": np.float32(2.5),
        "d": np.int64(3),
        "e": pathlib.Path("x"),
        "f": np.array([1.0, np.nan]),
    }
    clean = es.sanitize_for_json(payload)
    assert clean["a"] is None
    assert clean["b"] == [None, None, 1.0]
    assert clean["c"] == pytest.approx(2.5)
    assert clean["d"] == 3
    assert clean["e"] == "x"
    assert clean["f"] == [1.0, None]
    json.dumps(clean, allow_nan=False)


def test_choose_actions_deterministic_and_sampled():
    logits = [
        torch.tensor([[0.0, 2.0, 1.0], [3.0, 0.0, 1.0]]),
        torch.zeros(2, 5),
        torch.zeros(2, 5),
        torch.zeros(2, 3),
    ]
    actions = es.choose_actions(logits, sample=False)
    assert actions[0][0] == 1
    assert actions[1][0] == 0
    sampled = es.choose_actions(
        logits,
        sample=True,
        generators=[torch.Generator().manual_seed(0), torch.Generator().manual_seed(1)],
    )
    assert len(sampled) == 2
    for action in sampled:
        assert len(action) == 4
        assert 0 <= action[0] <= 2
        assert 0 <= action[1] <= 4
        assert 0 <= action[2] <= 4
        assert 0 <= action[3] <= 2


def test_build_env_bundle_recentered(tmp_path):
    bars = make_bars(16)
    payload = {
        "bars": bars,
        "raw_bins": {
            str(100 + index): [0, 1_000_000, 1_000_000 << 64] for index in range(20)
        },
    }
    spec = es.TokenSpec(
        name="T",
        pool="pool",
        split="test",
        file=tmp_path / "token.json",
        fee_rate=0.003,
        lp_share=0.9,
        bin_step=10,
        decimals=6,
        tvl_sol=100.0,
        floor_value=1_000,
        window_start=0,
        window_end=0,
    )
    options = es.EvalOptions(capital_sol=5.0, gas_sol=0.01, context=8)
    bundle = es.build_env_bundle(spec, payload, 0, len(bars), options)
    assert len(bundle.window) == len(bars)
    assert bundle.p0 > 0
    assert bundle.liquidity is not None
    assert bundle.env.cfg.decisions == len(bars)
    observation = bundle.env.reset(seed=7)
    assert observation.shape == (8, 35)


def test_affordable_width_index():
    bars = make_bars(8)
    path = bench.Path(bench.path_from(bars, bars[0]["open"]))
    config = EnvConfig(
        decisions=len(bars),
        minutes_per_decision=5,
        ctx=8,
        market_path=path,
        p0_sol_fixed=bars[0]["open"],
        capital_sol_fixed=5.0,
        gas_sol=1.0,
        tvl_sol_fixed=100.0,
        turnover_fixed=5.0,
        retail_rate_fixed=1.0,
        priority_micro_fixed=100_000,
        synthetic_bg=True,
    )
    env = LPEnv(config)
    env.reset(seed=1)
    assert es.affordable_width_index(env, 3) == 3
    env.cfg = replace(env.cfg, gas_sol=0.001)
    env.reset(seed=1)
    assert 0 <= es.affordable_width_index(env, 3) <= 3


def test_env_episode_smoke():
    bars = make_bars(16)
    path = bench.Path(bench.path_from(bars, bars[0]["open"]))
    config = EnvConfig(
        decisions=len(bars),
        minutes_per_decision=5,
        ctx=8,
        market_path=path,
        p0_sol_fixed=bars[0]["open"],
        capital_sol_fixed=5.0,
        gas_sol=0.01,
        tvl_sol_fixed=100.0,
        turnover_fixed=5.0,
        retail_rate_fixed=1.0,
        priority_micro_fixed=100_000,
        synthetic_bg=True,
    )
    env = LPEnv(config)
    bundle = es.EnvBundle(
        env=env,
        liquidity=None,
        window=bars,
        p0=bars[0]["open"],
        p_end=bars[-1]["close"],
    )
    options = es.EvalOptions(capital_sol=5.0, gas_sol=0.01, context=8)
    trace = es.run_episode(
        bundle,
        spec=None,
        options=options,
        policy_name="fixed_range_20pct",
        policy=baselines.FixedRange(),
        seed=3,
        model=None,
        device=torch.device("cpu"),
    )
    assert len(trace.equity) == len(bars)
    assert len(trace.in_range) == len(bars)
    context = make_context(
        policy="fixed_range_20pct",
        seed=3,
        p0=bundle.p0,
        p_end=bundle.p_end,
        days=len(bars) * 5.0 / (24.0 * 60.0),
    )
    episode = es.finalize_episode(context, trace, options)
    assert math.isfinite(episode["final_pnl_pct"])
    assert episode["decomposition_valid"] is True
    assert episode["fees_sol"] >= 0.0
    assert episode["fees_sol"] - episode["costs_sol"] - episode["il_sol"] == pytest.approx(
        episode["excess_vs_hodl_pct"] * episode["initial_sol"] / 100.0,
        abs=1e-9,
    )


def test_report_markdown_and_csv_smoke(tmp_path):
    meta = {
        "dataset": "runs/selected_dataset",
        "split": "test",
        "checkpoint": "models/grand_generaliste.pt",
        "checkpoint_sha256": "abcdef1234567890",
        "policies": ["transformer", "fixed_range_20pct", "no_trade", "hodl_token"],
        "seeds": 1,
        "seed0": 1,
        "segment_days": 1.0,
        "segment_bars": 288,
        "min_segment_bars": 72,
        "capital_sol": 1.0,
        "gas_sol": 0.1,
        "initial_sol": 1.1,
        "fee_mode": "range",
        "recenter_bins": True,
        "synthetic_bg": False,
        "device": "cpu",
        "runtime_s": 12.0,
        "n_tokens_ok": 1,
        "n_tokens_skipped": 0,
        "n_episodes": 4,
        "limits": ["limite de test"],
    }
    episodes = [
        episode_stub(policy="transformer", final_pnl_pct=3.0, excess_vs_hodl_pct=2.0),
        episode_stub(policy="fixed_range_20pct", final_pnl_pct=1.0, excess_vs_hodl_pct=0.5),
        episode_stub(policy="no_trade", final_pnl_pct=-1.0, excess_vs_hodl_pct=0.0, il_pct=0.0),
        episode_stub(policy="hodl_token", final_pnl_pct=-4.0, excess_vs_hodl_pct=-3.0, il_pct=None),
    ]
    report = es.build_report(meta, episodes, [{"name": "T", "pool": "pool", "status": "ok"}], [])
    report = es.sanitize_for_json(report)
    markdown = eval_report.render_markdown(report)
    assert "# Évaluation" in markdown
    assert "Vue d'ensemble" in markdown
    assert "Walk-forward" in markdown
    assert "Agrégats par pool" in markdown
    assert "Limites" in markdown
    assert "limite de test" in markdown
    assert "Transformer (sample)" in markdown
    assert "HODL 100% token" in markdown
    csv_path = tmp_path / "report.csv"
    eval_report.report_to_csv(report, csv_path)
    first_line = csv_path.read_text(encoding="utf-8").splitlines()[0]
    assert first_line.startswith("checkpoint,split,token,pool,policy")
