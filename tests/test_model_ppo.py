import unittest

import numpy as np
import torch

from meteora_lp.env import ACTION_HEAD_SIZES, EnvConfig, N_FEATURES
from meteora_lp.model import LPTransformer
from meteora_lp.ppo import (
    TrainConfig,
    advantages,
    collect_rollouts,
    log_prob_and_entropy,
    ppo_update,
)
from meteora_lp.vec_env import LocalVecEnv

CPU = torch.device("cpu")


def small_model(max_len: int = 12) -> LPTransformer:
    torch.manual_seed(0)
    return LPTransformer(N_FEATURES, max_len=max_len, d_model=32, n_heads=4, n_layers=2, ff_dim=64)


class TransformerTests(unittest.TestCase):
    def test_output_shapes(self):
        model = small_model()
        logits, value = model(torch.randn(3, 10, N_FEATURES))
        self.assertEqual([tuple(head.shape) for head in logits], [(3, 10, n) for n in ACTION_HEAD_SIZES])
        self.assertEqual(tuple(value.shape), (3, 10))

    def test_future_tokens_do_not_change_past_outputs(self):
        model = small_model().eval()
        x = torch.randn(2, 12, N_FEATURES)
        y = x.clone()
        y[:, 7:] = torch.randn(2, 5, N_FEATURES)
        with torch.no_grad():
            logits_a, value_a = model(x)
            logits_b, value_b = model(y)
        for head_a, head_b in zip(logits_a, logits_b):
            self.assertTrue(torch.allclose(head_a[:, :7], head_b[:, :7], atol=1e-5))
            self.assertFalse(torch.allclose(head_a[:, 7:], head_b[:, 7:]))
        self.assertTrue(torch.allclose(value_a[:, :7], value_b[:, :7], atol=1e-5))

    def test_prefix_inference_matches_full_sequence(self):
        model = small_model().eval()
        x = torch.randn(2, 12, N_FEATURES)
        with torch.no_grad():
            full_logits, full_value = model(x)
            for t in range(12):
                prefix_logits, prefix_value = model(x[:, : t + 1])
                for head_full, head_prefix in zip(full_logits, prefix_logits):
                    self.assertTrue(torch.allclose(head_full[:, t], head_prefix[:, -1], atol=1e-5))
                self.assertTrue(torch.allclose(full_value[:, t], prefix_value[:, -1], atol=1e-5))


class PpoTests(unittest.TestCase):
    def test_rollout_log_probs_match_full_sequence_recomputation(self):
        cfg = EnvConfig(decisions=6, ctx=4)
        vec = LocalVecEnv(cfg, 2)
        model = small_model(max_len=7).eval()
        data = collect_rollouts(vec, model, 6, [11, 12], CPU)
        with torch.no_grad():
            logits, values = model(torch.from_numpy(data["feats"]))
        for t in range(6):
            last = [head[:, t] for head in logits]
            logp, _ = log_prob_and_entropy(last, torch.from_numpy(data["actions"][:, t]))
            np.testing.assert_allclose(logp.numpy(), data["logps"][:, t], atol=1e-4)
        np.testing.assert_allclose(values.numpy()[:, :7], data["values"], atol=1e-4)

    def test_update_runs_and_returns_finite_stats(self):
        cfg = EnvConfig(decisions=6, ctx=4)
        vec = LocalVecEnv(cfg, 3)
        model = small_model(max_len=7)
        data = collect_rollouts(vec, model, 6, [1, 2, 3], CPU)
        adv, returns = advantages(data["rewards"] * 0.1, data["values"], 0.99, 0.95)
        data["adv"] = adv.astype(np.float32)
        data["returns"] = returns.astype(np.float32)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        stats = ppo_update(model, optimizer, data, TrainConfig(epochs=1, minibatch_envs=2), CPU)
        self.assertTrue(all(np.isfinite(value) for value in stats.values()))


if __name__ == "__main__":
    unittest.main()
