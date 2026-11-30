import unittest

import numpy as np

from meteora_lp.chain import POSITION_RENT
from meteora_lp.env import ACTION_HEAD_SIZES, EnvConfig, LPEnv, N_FEATURES
from meteora_lp.market import sample_market
from tests.test_pool import reserves_identity_gap

SMALL = EnvConfig(decisions=48, ctx=16)


def random_actions(rng: np.random.Generator, n: int):
    for _ in range(n):
        yield [int(rng.integers(size)) for size in ACTION_HEAD_SIZES]


class MarketTests(unittest.TestCase):
    def test_shapes_and_finiteness(self):
        path = sample_market(np.random.default_rng(3), 500)
        self.assertEqual(path.log_price.shape, (501,))
        self.assertEqual(path.activity.shape, (500,))
        self.assertTrue(np.isfinite(path.log_price).all())
        self.assertTrue((path.activity > 0).all())
        self.assertTrue((path.sigma > 0).all())

    def test_deterministic_given_seed(self):
        a = sample_market(np.random.default_rng(11), 200)
        b = sample_market(np.random.default_rng(11), 200)
        np.testing.assert_array_equal(a.log_price, b.log_price)

    def test_no_systematic_direction_on_average(self):
        ends = [sample_market(np.random.default_rng(s), 240).log_price[-1] for s in range(150)]
        self.assertLess(abs(float(np.mean(ends))), 0.5)


class EnvTests(unittest.TestCase):
    def test_window_shape_and_padding(self):
        env = LPEnv(SMALL)
        window = env.reset(seed=1)
        self.assertEqual(window.shape, (SMALL.ctx, N_FEATURES))
        self.assertTrue(np.isfinite(window).all())
        self.assertTrue(np.all(window[:-1] == 0))

    def test_episode_runs_to_completion_and_pnl_telescopes(self):
        env = LPEnv(SMALL)
        env.reset(seed=2)
        rng = np.random.default_rng(0)
        pnl = 0.0
        steps = 0
        done = False
        info = env.last_info
        for action in random_actions(rng, SMALL.decisions):
            window, reward, done, info = env.step(action)
            pnl += info["reward_pnl"]
            steps += 1
            self.assertEqual(window.shape, (SMALL.ctx, N_FEATURES))
            self.assertTrue(np.isfinite(window).all())
            self.assertTrue(np.isfinite(reward))
            if done:
                break
        self.assertTrue(done)
        self.assertEqual(steps, SMALL.decisions)
        self.assertAlmostEqual(pnl, 100.0 * info["D"], places=6)

    def test_pool_reserves_identity_holds_through_episode(self):
        env = LPEnv(SMALL)
        env.reset(seed=3)
        rng = np.random.default_rng(1)
        for action in random_actions(rng, SMALL.decisions):
            env.step(action)
            self.assertEqual(reserves_identity_gap(env.pool), (0, 0))

    def test_same_seed_same_outcome(self):
        def rollout(seed):
            env = LPEnv(SMALL)
            env.reset(seed=seed)
            rng = np.random.default_rng(seed)
            return [env.step(a)[1] for a in random_actions(rng, SMALL.decisions)]

        np.testing.assert_allclose(rollout(5), rollout(5))

    def test_reposition_then_withdraw_accounting(self):
        env = LPEnv(SMALL)
        env.reset(seed=4)
        gas_before = env.gas
        _, _, _, info = env.step([1, 2, 2, 0])
        self.assertTrue(info["executed"])
        self.assertIsNotNone(env.position)
        self.assertEqual(env.rent_locked, POSITION_RENT)
        self.assertLessEqual(env.wallet_x, env.x0 // 1000)
        self.assertLess(env.gas, gas_before)
        _, _, _, info = env.step([2, 0, 0, 0])
        self.assertIsNone(env.position)
        self.assertEqual(env.rent_locked, 0)
        self.assertLess(env.gas, gas_before)
        self.assertGreater(env.gas, gas_before - 10**7)

    def test_one_sided_position_above_price_holds_only_token(self):
        env = LPEnv(SMALL)
        env.reset(seed=6)
        active = env.pool.active_id
        env._apply_action(1, 1, 0, 0)
        self.assertIsNotNone(env.position)
        self.assertEqual(env.position.lower_bin_id, active + 1)
        self.assertEqual(env.wallet_y, env.y0)
        self.assertLessEqual(env.wallet_x, env.x0 // 1000)

    def test_no_reward_from_pure_hold(self):
        env = LPEnv(SMALL)
        env.reset(seed=7)
        rewards = [env.step([0, 0, 0, 0])[1] for _ in range(SMALL.decisions)]
        self.assertTrue(all(abs(r) < 1e-9 for r in rewards))


if __name__ == "__main__":
    unittest.main()
