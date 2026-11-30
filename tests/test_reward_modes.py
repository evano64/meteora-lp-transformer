"""Tests des modes de recompense : hedged (defaut), pnl, breakeven, gate et metriques.

Les tests verifient :
  - la compatibilite du mode `hedged` par defaut (formule historique) ;
  - l'egalite des modes `pnl` et `breakeven` avec leur base economique ;
  - l'identite comptable `net = frais - couts - IL` et la conservation des cumuls ;
  - les penalites incrementales, le bonus de retour a l'equilibre et la penalite terminale ;
  - le stop-loss (`breakeven_gate`) dans `LPEnv` et `HardTokenEnv` ;
  - l'exposition des metriques dans `info` et dans les rollouts PPO.
"""

from __future__ import annotations

import json
import unittest
from dataclasses import asdict

import numpy as np

from meteora_lp.env import (
    ACTION_HEAD_SIZES,
    KEEP,
    LPEnv,
    N_FEATURES,
    REPOSITION,
    REWARD_MODES,
    SIGN_EPS_PCT,
    EnvConfig,
    bin_of_price,
    WITHDRAW,
)
from meteora_lp.market import MarketPath

BASE_ENV = {
    "decisions": 24,
    "ctx": 8,
    "capital_sol_fixed": 5.0,
    "p0_sol_fixed": 1e-4,
    "tvl_sol_fixed": 100.0,
    "turnover_fixed": 8.0,
    "retail_rate_fixed": 0.05,
    "priority_micro_fixed": 100_000,
}


def make_env(**overrides) -> LPEnv:
    cfg = dict(BASE_ENV)
    cfg.update(overrides)
    return LPEnv(EnvConfig(**cfg))


def random_actions(seed: int, count: int):
    rng = np.random.default_rng(seed)
    for _ in range(count):
        yield [int(rng.integers(size)) for size in ACTION_HEAD_SIZES]


class _ZeroFeeModel:
    """Modele de frais neutre pour les tests de HardTokenEnv."""

    def fee(self, env, decision: int) -> int:
        return 0


class _StubHardDataset:
    """Dataset minimal et deterministe : prix plat, un seul bin initialise."""

    def __init__(self, decisions: int = 10) -> None:
        self.decisions = decisions

    def sample(self, rng: np.random.Generator, decisions: int = 10, augment: bool = True) -> dict:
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
            "fee_model": _ZeroFeeModel(),
            "decisions": n,
        }


class ConfigTests(unittest.TestCase):
    def test_default_config_is_hedged_and_roundtrips(self):
        cfg = EnvConfig()
        self.assertEqual(cfg.reward_mode, "hedged")
        self.assertEqual(cfg.breakeven_basis, "net")
        self.assertFalse(cfg.breakeven_gate)
        self.assertEqual(cfg.negative_penalty, 0.0)
        self.assertEqual(cfg.drawdown_penalty, 0.0)
        self.assertEqual(cfg.terminal_penalty, 0.0)
        self.assertEqual(cfg.breakeven_bonus, 0.0)
        self.assertEqual(cfg.gate_threshold_pct, -5.0)
        self.assertEqual(cfg.gate_action, "withdraw")
        self.assertIn("hedged", REWARD_MODES)
        # Utile pour recharge un checkpoint : asdict(env_cfg) doit rester valide.
        self.assertEqual(EnvConfig(**asdict(cfg)), cfg)

    def test_invalid_config_rejected(self):
        for kwargs in (
            {"reward_mode": "inconnu"},
            {"breakeven_basis": "inconnu"},
            {"gate_action": "inconnu"},
            {"negative_penalty": -1.0},
            {"drawdown_penalty": -1.0},
            {"terminal_penalty": -1.0},
            {"breakeven_bonus": -1.0},
        ):
            with self.assertRaises(ValueError):
                EnvConfig(**kwargs)


class HedgedModeTests(unittest.TestCase):
    def test_hedged_matches_legacy_formula_and_cumulative_identity(self):
        env = make_env()
        env.reset(seed=31)
        total_hedged = 0.0
        total_fees = 0.0
        total_costs = 0.0
        negative_steps = 0
        for action in random_actions(4, env.cfg.decisions):
            previous = env.snapshot
            _, reward, done, info = env.step(action)
            equity, tokens, price, D = env.snapshot
            prev_equity, prev_tokens, prev_price, prev_D = previous
            expected = 100.0 * (equity - prev_equity - prev_tokens * (price - prev_price)) / env.h0
            self.assertAlmostEqual(reward, expected, places=9)
            self.assertAlmostEqual(info["reward_hedged"], expected, places=9)
            self.assertAlmostEqual(info["reward_pnl"], 100.0 * (D - prev_D), places=9)
            self.assertAlmostEqual(info["cum_pnl_pct"], 100.0 * D, places=10)

            total_hedged += info["reward_hedged"]
            self.assertAlmostEqual(info["cum_net_pct"], total_hedged, places=8)
            self.assertAlmostEqual(
                info["cum_fees_pct"] - info["cum_costs_pct"] - info["cum_il_pct"],
                info["cum_net_pct"],
                places=9,
            )
            total_fees += info["fees_interval_sol"]
            total_costs += info["costs_interval_sol"]
            self.assertAlmostEqual(info["cum_fees_sol"], total_fees, places=12)
            self.assertAlmostEqual(info["cum_costs_sol"], total_costs, places=12)
            self.assertGreaterEqual(info["cum_fees_pct"], 0.0)
            self.assertGreaterEqual(info["cum_costs_pct"], 0.0)
            self.assertGreaterEqual(info["max_drawdown_pct"], 0.0)
            self.assertGreaterEqual(info["peak_net_pct"], 0.0)
            negative_steps += int(info["cum_net_pct"] < -SIGN_EPS_PCT)
            self.assertEqual(info["negative_steps"], negative_steps)
            json.dumps(info)
            if done:
                break
        self.assertTrue(done)

    def test_pure_hold_has_zero_reward_and_zero_net(self):
        env = make_env()
        env.reset(seed=7)
        for _ in range(env.cfg.decisions):
            _, reward, _, info = env.step([KEEP, 0, 0, 0])
            self.assertAlmostEqual(reward, 0.0, places=12)
        self.assertAlmostEqual(info["cum_net_pct"], 0.0, places=12)
        self.assertAlmostEqual(info["cum_fees_pct"], 0.0, places=12)
        self.assertAlmostEqual(info["cum_costs_pct"], 0.0, places=12)
        self.assertEqual(info["negative_steps"], 0)
        self.assertEqual(info["time_to_breakeven"], -1)
        self.assertFalse(info["breakeven_hit"])


class ModeTests(unittest.TestCase):
    def test_pnl_mode_reward_is_delta_d(self):
        env = make_env(reward_mode="pnl")
        env.reset(seed=12)
        total = 0.0
        for action in random_actions(21, env.cfg.decisions):
            _, reward, done, info = env.step(action)
            self.assertAlmostEqual(reward, info["reward_pnl"], places=12)
            total += reward
            if done:
                break
        self.assertAlmostEqual(total, info["cum_pnl_pct"], places=8)

    def test_breakeven_mode_net_basis_matches_hedged(self):
        env = make_env(reward_mode="breakeven")
        env.reset(seed=13)
        for action in random_actions(5, env.cfg.decisions):
            _, reward, done, info = env.step(action)
            self.assertAlmostEqual(reward, info["reward_hedged"], places=12)
            if done:
                break

    def test_breakeven_mode_pnl_basis_matches_pnl(self):
        env = make_env(reward_mode="breakeven", breakeven_basis="pnl")
        env.reset(seed=14)
        for action in random_actions(6, env.cfg.decisions):
            _, reward, done, info = env.step(action)
            self.assertAlmostEqual(reward, info["reward_pnl"], places=12)
            if done:
                break

    def test_basis_switch_selects_the_right_rail(self):
        env = make_env(breakeven_basis="pnl")
        env.reset(seed=15)
        env.snapshot = (*env.snapshot[:3], -0.05)
        env.cum_net = 0.05 * env.h0
        self.assertAlmostEqual(env._basis_pct(), -5.0, places=12)
        env.cfg = EnvConfig(**{**asdict(env.cfg), "breakeven_basis": "net"})
        self.assertAlmostEqual(env._basis_pct(), 5.0, places=12)


class ShapingTests(unittest.TestCase):
    def test_incremental_penalties_and_negative_metrics(self):
        env = make_env(
            reward_mode="breakeven",
            negative_penalty=0.5,
            drawdown_penalty=0.25,
            terminal_penalty=2.0,
            decisions=4,
        )
        env.reset(seed=16)
        env.cum_net = -0.05 * env.h0
        env._prev_neg_depth = 5.0
        env._prev_drawdown = 5.0
        prev_depth = 5.0
        prev_dd = 5.0
        for step in range(4):
            _, reward, done, info = env.step([KEEP, 0, 0, 0])
            depth = max(0.0, -info["cum_net_pct"])
            drawdown = info["drawdown_pct"]
            self.assertEqual(info["negative_steps"], step + 1)
            self.assertAlmostEqual(info["penalty_negative"], -0.5 * max(0.0, depth - prev_depth), places=9)
            self.assertAlmostEqual(info["penalty_drawdown"], -0.25 * max(0.0, drawdown - prev_dd), places=9)
            if done:
                self.assertAlmostEqual(info["penalty_terminal"], -2.0 * depth, places=9)
            else:
                self.assertEqual(info["penalty_terminal"], 0.0)
            expected = (
                info["reward_base"]
                + info["penalty_negative"]
                + info["penalty_drawdown"]
                + info["breakeven_bonus"]
                + info["penalty_terminal"]
            )
            self.assertAlmostEqual(reward, expected, places=9)
            prev_depth, prev_dd = depth, drawdown

    def test_penalties_are_bounded_by_total_depth(self):
        env = make_env(
            reward_mode="breakeven",
            negative_penalty=0.5,
            drawdown_penalty=0.25,
            decisions=8,
        )
        env.reset(seed=17)
        env.cum_net = -0.05 * env.h0
        total_penalties = 0.0
        max_depth = 0.0
        max_drawdown = 0.0
        for _ in range(8):
            _, _, _, info = env.step([KEEP, 0, 0, 0])
            total_penalties += info["penalty_negative"] + info["penalty_drawdown"]
            max_depth = max(max_depth, max(0.0, -info["cum_net_pct"]))
            max_drawdown = max(max_drawdown, info["drawdown_pct"])
        # Sur cette trajectoire monotone, la somme des increments egale le maximum
        # atteint : le total est facture une fois, pas a chaque pas.
        self.assertAlmostEqual(total_penalties, -0.5 * max_depth - 0.25 * max_drawdown, places=9)

    def test_breakeven_bonus_fires_once_and_tracks_time(self):
        env = make_env(reward_mode="breakeven", breakeven_bonus=2.5, decisions=5)
        env.reset(seed=18)
        env.cum_net = -0.05 * env.h0
        env._prev_neg_depth = 5.0
        _, _, _, info = env.step([KEEP, 0, 0, 0])
        self.assertLess(info["cum_net_pct"], 0.0)
        self.assertFalse(info["breakeven_hit"])
        self.assertEqual(info["time_to_breakeven"], -1)
        self.assertEqual(info["breakeven_bonus"], 0.0)

        env.wallet_y += 1_000_000_000  # +1 SOL de frais : le net repasse au-dessus de zero.
        _, _, _, info = env.step([KEEP, 0, 0, 0])
        self.assertGreaterEqual(info["cum_net_pct"], 0.0)
        self.assertTrue(info["breakeven_hit"])
        self.assertEqual(info["time_to_breakeven"], 2)
        self.assertAlmostEqual(info["breakeven_bonus"], 2.5, places=12)

        _, _, _, info = env.step([KEEP, 0, 0, 0])
        self.assertEqual(info["breakeven_bonus"], 0.0)
        self.assertEqual(info["time_to_breakeven"], 2)


class GateTests(unittest.TestCase):
    def test_gate_forces_withdraw_then_blocks_reopening(self):
        env = make_env(
            reward_mode="breakeven",
            breakeven_gate=True,
            gate_threshold_pct=1e9,  # gate actif des que le net est fini.
            gate_action="withdraw",
            decisions=5,
        )
        env.reset(seed=19)
        _, _, _, info = env.step([REPOSITION, 2, 2, 0])
        self.assertFalse(info["gated"])
        self.assertTrue(info["executed"])
        self.assertIsNotNone(env.position)

        _, _, _, info = env.step([REPOSITION, 2, 2, 0])
        self.assertTrue(info["gated"])
        self.assertTrue(info["gate_blocked"])
        self.assertTrue(info["executed"])
        self.assertIsNone(env.position)
        self.assertEqual(env.last_action[0], WITHDRAW)
        self.assertEqual(info["action_type"], WITHDRAW)
        self.assertEqual(info["requested_action_type"], REPOSITION)

        _, _, _, info = env.step([REPOSITION, 2, 2, 0])
        self.assertTrue(info["gated"])
        self.assertTrue(info["gate_blocked"])
        self.assertFalse(info["executed"])
        self.assertIsNone(env.position)
        self.assertEqual(env.last_action[0], KEEP)
        self.assertEqual(info["action_type"], KEEP)
        self.assertEqual(info["requested_action_type"], REPOSITION)

    def test_gate_forces_withdraw_even_on_keep(self):
        env = make_env(
            reward_mode="breakeven",
            breakeven_gate=True,
            gate_threshold_pct=1e9,
            gate_action="withdraw",
            decisions=4,
        )
        env.reset(seed=24)
        env.step([REPOSITION, 2, 2, 0])
        self.assertIsNotNone(env.position)
        _, _, _, info = env.step([KEEP, 0, 0, 0])
        self.assertTrue(info["gated"])
        self.assertTrue(info["gate_blocked"])
        self.assertIsNone(env.position)
        self.assertEqual(env.last_action[0], WITHDRAW)
        self.assertEqual(info["action_type"], WITHDRAW)
        self.assertEqual(info["requested_action_type"], KEEP)

    def test_gate_keep_preserves_position(self):
        env = make_env(
            reward_mode="breakeven",
            breakeven_gate=True,
            gate_threshold_pct=1e9,
            gate_action="keep",
            decisions=4,
        )
        env.reset(seed=20)
        env.step([REPOSITION, 2, 2, 0])
        self.assertIsNotNone(env.position)
        _, _, _, info = env.step([REPOSITION, 1, 1, 0])
        self.assertTrue(info["gate_blocked"])
        self.assertIsNotNone(env.position)
        self.assertEqual(env.last_action[0], KEEP)
        self.assertEqual(info["action_type"], KEEP)
        self.assertEqual(info["requested_action_type"], REPOSITION)

    def test_gate_disabled_does_not_change_actions(self):
        env = make_env(reward_mode="breakeven", decisions=4)
        env.reset(seed=22)
        env.step([REPOSITION, 2, 2, 0])
        _, _, _, info = env.step([REPOSITION, 1, 1, 0])
        self.assertFalse(info["gated"])
        self.assertFalse(info["gate_blocked"])
        self.assertTrue(info["executed"])
        self.assertIsNotNone(env.position)

    def test_gate_threshold_is_respected(self):
        env = make_env(
            reward_mode="breakeven",
            breakeven_gate=True,
            gate_threshold_pct=-100.0,
            decisions=4,
        )
        env.reset(seed=23)
        env.step([REPOSITION, 2, 2, 0])
        _, _, _, info = env.step([REPOSITION, 1, 1, 0])
        self.assertFalse(info["gated"])
        self.assertTrue(info["executed"])


class HardEnvRewardTests(unittest.TestCase):
    def test_hard_env_shares_reward_contract(self):
        from meteora_lp.hard_env import HardTokenEnv

        cfg = EnvConfig(
            decisions=8,
            ctx=4,
            reward_mode="breakeven",
            capital_sol_fixed=5.0,
            gas_sol=0.5,
            p0_sol_fixed=1e-4,
            tvl_sol_fixed=100.0,
            turnover_fixed=0.0,
            retail_rate_fixed=0.01,
            priority_micro_fixed=100_000,
        )
        env = HardTokenEnv(_StubHardDataset(8), cfg)
        env.reset(seed=3)
        env.chute = [True] * len(env.chute)
        total_costs = 0.0
        total_fees = 0.0
        for step in range(8):
            gas_rent_before = env.gas + env.rent_locked
            action = [REPOSITION, 1, 1, 0] if step % 2 == 0 else [KEEP, 0, 0, 0]
            _, reward, done, info = env.step(action)
            total_costs += max(0, gas_rent_before - (env.gas + env.rent_locked))
            total_fees += info["fees_interval_sol"]
            self.assertEqual(info["token"], "STUB")
            self.assertAlmostEqual(
                info["cum_fees_pct"] - info["cum_costs_pct"] - info["cum_il_pct"],
                info["cum_net_pct"],
                places=9,
            )
            self.assertAlmostEqual(info["cum_costs_sol"], total_costs / 1_000_000_000, places=12)
            self.assertAlmostEqual(info["cum_fees_sol"], total_fees, places=12)
            self.assertAlmostEqual(reward, info["reward_base"] + info["penalty_negative"]
                                   + info["penalty_drawdown"] + info["breakeven_bonus"]
                                   + info["penalty_terminal"], places=9)
            if step == 0:
                self.assertGreater(info["cum_costs_pct"], 0.0)  # loyer de BinArray froid
            if done:
                break
        self.assertTrue(done)

    def test_hard_env_gate_applies_after_chute_mask(self):
        from meteora_lp.hard_env import HardTokenEnv

        cfg = EnvConfig(
            decisions=5,
            ctx=4,
            reward_mode="breakeven",
            breakeven_gate=True,
            gate_threshold_pct=1e9,
            capital_sol_fixed=5.0,
            gas_sol=0.5,
            p0_sol_fixed=1e-4,
            tvl_sol_fixed=100.0,
            turnover_fixed=0.0,
            retail_rate_fixed=0.01,
            priority_micro_fixed=100_000,
        )
        env = HardTokenEnv(_StubHardDataset(5), cfg)
        env.reset(seed=4)
        env.chute = [True] * len(env.chute)
        env.step([REPOSITION, 1, 1, 0])
        self.assertIsNotNone(env.position)
        _, _, _, info = env.step([REPOSITION, 1, 1, 0])
        self.assertTrue(info["gate_blocked"])
        self.assertIsNone(env.position)


class PpoLoggingTests(unittest.TestCase):
    def test_collect_rollouts_exposes_net_metrics(self):
        torch = __import__("torch")
        from meteora_lp.model import LPTransformer
        from meteora_lp.ppo import collect_rollouts
        from meteora_lp.vec_env import LocalVecEnv

        cfg = EnvConfig(decisions=5, ctx=4, reward_mode="breakeven")
        vec = LocalVecEnv(cfg, 2)
        torch.manual_seed(0)
        model = LPTransformer(N_FEATURES, max_len=6, d_model=16, n_heads=2, n_layers=1, ff_dim=32)
        data = collect_rollouts(vec, model, 5, [1, 2], torch.device("cpu"))
        for key in (
            "final_net",
            "final_pnl",
            "final_fees",
            "final_costs",
            "final_il",
            "max_drawdown",
            "negative_steps",
            "gated_steps",
            "time_to_breakeven",
            "breakeven_hit",
        ):
            self.assertIn(key, data)
            self.assertEqual(data[key].shape, (2,))
        self.assertTrue(np.isfinite(data["final_net"]).all())
        self.assertTrue(np.isfinite(data["rewards"]).all())
        self.assertTrue(np.isfinite(data["final_il"]).all())


if __name__ == "__main__":
    unittest.main()
