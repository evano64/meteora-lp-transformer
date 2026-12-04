#!/usr/bin/env python3
"""Genere un dataset synthetique v3 en shards paralleles."""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--episodes", type=int, required=True)
    ap.add_argument("--shards", type=int, default=16)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "plan.json").write_text(json.dumps({
        "episodes_requested": args.episodes, "shards": args.shards,
        "k": args.k, "seed": args.seed, "generator": "synthetic_v3",
    }) + "\n")
    groups_total = int(math.ceil(args.episodes / args.k))
    base = groups_total // args.shards
    rem = groups_total % args.shards
    procs = []
    t0 = time.time()
    for i in range(args.shards):
        groups = base + (1 if i < rem else 0)
        if groups <= 0:
            continue
        shard_dir = args.out / f"shard_{i:02d}"
        log = open(args.out / f"shard_{i:02d}.log", "w")
        cmd = [
            sys.executable, str(ROOT / "scripts" / "generate_synthetic_v3_shard.py"),
            "--out", str(shard_dir), "--groups", str(groups), "--k", str(args.k),
            "--seed", str(args.seed + i), "--shard", str(i),
        ]
        procs.append((i, groups, shard_dir, log,
                      subprocess.Popen(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT)))
        print("started shard", i, "groups", groups, flush=True)
    failed = []
    for i, groups, shard_dir, log, proc in procs:
        rc = proc.wait()
        log.close()
        print("shard", i, "rc", rc, "elapsed", round(time.time() - t0, 1), flush=True)
        if rc != 0:
            failed.append(i)
    if failed:
        raise SystemExit(f"shards failed: {failed}")
    manifest = {
        "generator": "synthetic_v3", "episodes_requested": args.episodes,
        "k": args.k, "shards": args.shards,
        "episodes": sum((base + (1 if i < rem else 0)) * args.k for i in range(args.shards)),
        "dirs": [str(args.out / f"shard_{i:02d}") for i in range(args.shards)],
        "elapsed_s": round(time.time() - t0, 1),
    }
    (args.out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print("DONE", json.dumps(manifest), flush=True)


if __name__ == "__main__":
    main()
