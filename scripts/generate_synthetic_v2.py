#!/usr/bin/env python3
"""Genere un dataset synthetique v2 compatible real_bars."""
from __future__ import annotations
import argparse, pathlib, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.synthetic_v2 import generate_dataset

ap = argparse.ArgumentParser()
ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "synthetic_v2")
ap.add_argument("--groups", type=int, default=500, help="nombre d'episodes marche")
ap.add_argument("--k", type=int, default=5, help="pools par groupe/panneau")
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--start-ts", type=int, default=1767225600)
args = ap.parse_args()
out, n = generate_dataset(args.out, n_groups=args.groups, k=args.k, seed=args.seed, start_ts=args.start_ts)
print("generated", out, "episodes", n, "bars", n*288, "groups", args.groups, "k", args.k)
