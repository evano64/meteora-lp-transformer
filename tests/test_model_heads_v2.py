"""Tests de l'integration des 7 tetes factorisees dans le transformer."""

from __future__ import annotations

import torch

from meteora_lp.actions_v2 import FACTORIZED_HEAD_SIZES
from meteora_lp.model import LPTransformer


def test_model_defaults_to_seven_heads() -> None:
    model = LPTransformer(
        n_features=35,
        max_len=289,
        d_model=128,
        n_heads=4,
        n_layers=4,
        ff_dim=512,
    )
    assert model.head_sizes == FACTORIZED_HEAD_SIZES
    seq = torch.randn(2, 16, 35)
    logits, value = model(seq)
    assert len(logits) == 7
    assert [tuple(item.shape) for item in logits] == [
        (2, 16, size) for size in FACTORIZED_HEAD_SIZES
    ]
    assert tuple(value.shape) == (2, 16)
    params = sum(p.numel() for p in model.parameters())
    assert 700_000 < params < 1_000_000, params
    print(f"params={params}")


def test_legacy_head_sizes_still_supported() -> None:
    model = LPTransformer(
        n_features=35,
        max_len=32,
        d_model=32,
        n_heads=4,
        n_layers=1,
        ff_dim=64,
        head_sizes=(3, 5, 5, 3),
    )
    assert model.head_sizes == (3, 5, 5, 3)
    logits, _ = model(torch.randn(1, 4, 35))
    assert [tuple(item.shape) for item in logits] == [(1, 4, 3), (1, 4, 5), (1, 4, 5), (1, 4, 3)]
