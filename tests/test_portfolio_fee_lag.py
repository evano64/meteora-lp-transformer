"""Regression : les fees creditees apres une action sont celles de la barre suivante."""
from __future__ import annotations

import numpy as np

from meteora_lp.portfolio_batch_env import BatchedPortfolioEnv
from meteora_lp.portfolio_env import BARS, WARMUP, PortfolioEnv


def make_panel(fees: np.ndarray):
    close = np.ones((1, BARS), np.float32)
    zeros = np.zeros((1, BARS), np.float32)
    return {
        "open": close.copy(), "high": close.copy(), "low": close.copy(),
        "close": close.copy(), "volume": zeros.copy(), "fees": fees.astype(np.float32),
        "meta": [{"bin_step": 20, "decimals": 6, "tvl": 100_000, "tax_bps": 0,
                  "launchpad": False, "dead": False}],
        "start_ts": 0, "fee_scale": 1.0,
    }


def test_no_fee_lookahead():
    fees = np.zeros((1, BARS), np.float32)
    fees[0, WARMUP] = 1.0
    env = PortfolioEnv(make_panel(fees), fee_lag=0)
    env.reset()
    env.step(1, 0, 2, 2)
    assert env.info()["fees"] == 0.0

    fees[0, WARMUP] = 0.0
    fees[0, WARMUP + 1] = 1.0
    env = PortfolioEnv(make_panel(fees), fee_lag=0)
    env.reset()
    env.step(1, 0, 2, 2)
    assert env.info()["fees"] > 0.0


def test_batch_no_fee_lookahead():
    fees = np.zeros((1, BARS), np.float32)
    fees[0, WARMUP] = 1.0
    env = BatchedPortfolioEnv([make_panel(fees)])
    env.step(np.array([1]), np.array([0]), np.array([2]), np.array([2]))
    assert env.info()["fees"][0] == 0.0

    fees[0, WARMUP] = 0.0
    fees[0, WARMUP + 1] = 1.0
    env = BatchedPortfolioEnv([make_panel(fees)])
    env.step(np.array([1]), np.array([0]), np.array([2]), np.array([2]))
    assert env.info()["fees"][0] > 0.0
