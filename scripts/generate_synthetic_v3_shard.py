#!/usr/bin/env python3
"""Genere un shard synthetique v3."""
from __future__ import annotations

import argparse
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.synthetic_v3 import generate_dataset  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=pathlib.Path, required=True)
ap.add_argument("--groups", type=int, required=True)
ap.add_argument("--k", type=int, default=5)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--start-ts", type=int, default=1767225600)
args = ap.parse_args()

out, n = generate_dataset(
    args.out,
    n_groups=args.groups,
    k=args.k,
    seed=args.seed,
    start_ts=args.start_ts,
    shard=args.shard,
)
print("generated", out, "episodes", n)
