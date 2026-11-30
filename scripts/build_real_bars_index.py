#!/usr/bin/env python3
"""Construit l'index des episodes (pool, epoch, half) d'un bars.jsonl.

Exemple :
    python scripts/build_real_bars_index.py \
        --bars-file /home/legrandmonarqque/meteora-data/real_bars_full/bars.jsonl \
        --index-file /home/legrandmonarqque/meteora-data/real_bars_full/index.pkl
"""

from __future__ import annotations

import argparse
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.real_bars import build_index  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, required=True)
    parser.add_argument("--index-file", type=pathlib.Path, default=None)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()
    started = time.time()
    index_path = build_index(
        args.bars_file,
        args.index_file,
        max_episodes=args.max_episodes,
    )
    print(f"index={index_path} en {time.time() - started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
