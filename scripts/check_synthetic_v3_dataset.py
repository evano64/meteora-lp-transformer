#!/usr/bin/env python3
"""Verifie l'integrite du dataset synthetique v3 sharde."""
from __future__ import annotations

import argparse
import json
import pathlib
import pickle
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--expected-episodes", type=int, default=5_750_000)
    ap.add_argument("--expected-shards", type=int, default=16)
    args = ap.parse_args()

    manifest_path = args.data / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    shards = sorted(s for s in args.data.glob("shard_*") if s.is_dir())
    total_episodes = 0
    total_panels = 0
    total_bytes = 0
    total_bars = 0
    errors = []
    for shard in shards:
        idx_path = shard / "index.pkl"
        bars_path = shard / "bars.jsonl"
        panels_path = shard / "panels.jsonl"
        if not idx_path.exists() or not bars_path.exists() or not panels_path.exists():
            errors.append(f"{shard.name}: fichier manquant")
            continue
        idx = pickle.loads(idx_path.read_bytes())
        episodes = idx.get("episodes", [])
        total_episodes += len(episodes)
        total_bars += sum(int(e.get("bars", 0)) for e in episodes)
        with panels_path.open() as f:
            n_panels = sum(1 for line in f if line.strip())
        total_panels += n_panels
        total_bytes += bars_path.stat().st_size + idx_path.stat().st_size + panels_path.stat().st_size
        log_path = shard.parent / f"{shard.name}.log"
        if log_path.exists():
            log = log_path.read_text(errors="replace")
            if "Traceback" in log or "Error" in log:
                errors.append(f"{shard.name}: erreur dans le log")
    summary = {
        "data": str(args.data),
        "generator": manifest.get("generator"),
        "shards": len(shards),
        "episodes": total_episodes,
        "bars": total_bars,
        "panels": total_panels,
        "bytes": total_bytes,
        "gib": round(total_bytes / 1024**3, 2),
        "errors": errors,
    }
    print(json.dumps(summary, indent=1))
    ok = (
        len(shards) == args.expected_shards
        and total_episodes == args.expected_episodes
        and total_panels * 5 == total_episodes
        and not errors
    )
    if not ok:
        print("CHECK FAILED", file=sys.stderr)
        raise SystemExit(1)
    print("CHECK OK")


if __name__ == "__main__":
    main()
