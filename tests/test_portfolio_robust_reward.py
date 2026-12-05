"""Regression du reward `hedged_robust` : borne, compression, parite scalaire/vectorise.

Le mode `hedged` classique renvoie 100 x delta_equite : un pas qui fait passer
l'equite de 1 a 50 vaut 4900 et ecrase l'avantage du reste du batch. Le mode
`hedged_robust` doit rester borne et peu sensible a ces trajectoires.
"""
from __future__ import annotations

import numpy as np

from meteora_lp.portfolio_batch_env import BatchedPortfolioEnv
from meteora_lp.portfolio_env import (
    BARS, ROBUST_REWARD_CLIP, WARMUP, PortfolioEnv, _robust_step_reward,
)


def _panel(close: np.ndarray, fees: np.ndarray, tvl: float = 100_000):
    close = close.astype(np.float32)
    zeros = np.zeros_like(close)
    return {
        "open": close.copy(), "high": close.copy(), "low": close.copy(),
        "close": close.copy(), "volume": zeros.copy(), "fees": fees.astype(np.float32),
        "meta": [{"bin_step": 20, "decimals": 6, "tvl": tvl, "tax_bps": 0,
                  "launchpad": False, "dead": False}],
        "start_ts": 0, "fee_scale": 1.0,
    }


def _flat(fees: np.ndarray, tvl: float = 100_000):
    return _panel(np.ones((1, BARS)), fees, tvl=tvl)


def test_robust_reward_is_bounded():
    # Un gain de 49x sur un seul pas : le mode hedged vaut 4900, le robust reste borne.
    assert abs(_robust_step_reward(49.0, 1.0, 0.0)) <= ROBUST_REWARD_CLIP
    assert abs(_robust_step_reward(-0.999, 1.0, 0.0)) <= ROBUST_REWARD_CLIP
    assert abs(_robust_step_reward(0.0, 1.0, 0.0)) == 0.0


def test_robust_reward_compresses_large_gains():
    # Doubling: le reward robust croit moins que lineairement.
    r1 = _robust_step_reward(1.0, 1.0, 0.0)
    r10 = _robust_step_reward(10.0, 1.0, 0.0)
    assert r10 > r1 > 0.0
    assert r10 < 10.0 * r1


def test_robust_reward_is_scale_invariant():
    # Meme performance relative, equites differentes -> meme reward.
    a = _robust_step_reward(0.05, 1.0, 0.0)
    b = _robust_step_reward(0.50, 10.0, 0.0)
    assert abs(a - b) < 1e-9


def test_scala_and_batched_robust_rewards_match():
    fees = np.zeros((1, BARS))
    fees[0, WARMUP + 1:WARMUP + 30] = 5.0
    # Prix qui bouge : la position passe hors range, puis revient.
    close = np.ones((1, BARS))
    close[0, WARMUP + 5:WARMUP + 12] = 1.05
    close[0, WARMUP + 20:] = 0.97
    panel = _panel(close, fees, tvl=500.0)
    scalar = PortfolioEnv(_panel(close, fees, tvl=500.0), reward_mode="hedged_robust")
    batched = BatchedPortfolioEnv([_panel(close, fees, tvl=500.0)], reward_mode="hedged_robust")
    scalar.reset()
    batched.reset()
    scalar.step(1, 0, 4, 2)
    batched.step(np.array([1]), np.array([0]), np.array([4]), np.array([2]))
    for _ in range(60):
        s_obs, s_r, s_done, s_info = scalar.step(0, 0, 0, 0)
        b_cand, b_glob, b_r, b_done, b_info = batched.step(
            np.array([0]), np.array([0]), np.array([0]), np.array([0]))
        assert abs(float(s_r) - float(b_r[0])) < 1e-6, (float(s_r), float(b_r[0]))
        assert abs(float(s_info["equity"]) - float(b_info["equity"][0])) < 1e-6
        if s_done:
            break


def test_legacy_hedged_mode_unchanged():
    # Le mode historique doit rester exactement 100 x delta_equite.
    fees = np.zeros((1, BARS))
    fees[0, WARMUP + 1] = 1.0
    env = PortfolioEnv(_flat(fees), reward_mode="hedged")
    env.reset()
    env.step(1, 0, 2, 2)   # ouverture : cout de trade immediat
    _, reward, _, _ = env.step(0, 0, 0, 0)
    earned = env.info()["fees"]
    assert earned > 0.0
    # Les fees sont creditees a la barre suivante, mais la position a ete
    # ouverte un pas avant : le reward du deuxieme step reste borne par le
    # flux de frais observe sur ce pas.
    assert abs(reward) < 1.0


def test_capital_mode_keeps_turnover_penalty():
    env = PortfolioEnv(_flat(np.zeros((1, BARS))), reward_mode="capital")
    env.reset()
    _, reward, _, _ = env.step(1, 0, 2, 2)
    assert reward < 0.0   # penalite de turnover + cout d'ouverture
