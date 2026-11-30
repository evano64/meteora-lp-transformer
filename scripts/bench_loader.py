"""Benchmark du loader de datasets (JSON vs shards NumPy).

Mesures principales :

- temps d'indexation / de demarrage du dataset ;
- temps de parsing JSON (lecture + ``json.loads``) ;
- temps d'echantillonnage de N tokens (``HardTokenDataset.sample``) ;
- hit/miss/evictions du cache LRU et octets mis en cache ;
- RSS courant, pic RSS et croissance apres warmup (detection de fuite) ;
- temps d'un rollout complet (chargement + simulation) et estimation du temps
  de collecte par iteration PPO.

Exemples ::

    python scripts/bench_loader.py --dataset runs/synthetic_30gb \\
        --samples 1000 --index-dir runs_agent/loader_index \\
        --out runs_agent/bench_json.json

    python scripts/bench_loader.py --dataset runs_agent/shards/synthetic_30gb \\
        --samples 1000 --out runs_agent/bench_shards.json

    python scripts/bench_loader.py --dataset runs/synthetic_30gb \\
        --compare runs_agent/shards/synthetic_30gb --samples 1000 \\
        --out runs_agent/bench_compare.json
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import time
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meteora_lp.env import ACTION_HEAD_SIZES, EnvConfig  # noqa: E402
from meteora_lp.hard_env import HardTokenDataset, HardTokenEnv  # noqa: E402
from meteora_lp.loader import (  # noqa: E402
    AUTO_INDEX_DIR,
    format_bytes,
    peak_rss_mb,
    rss_mb,
)


def _percentiles(values_ms: list[float]) -> dict[str, float]:
    if not values_ms:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    array = np.asarray(values_ms, dtype=np.float64)
    return {
        "mean_ms": float(array.mean()),
        "median_ms": float(np.median(array)),
        "p95_ms": float(np.percentile(array, 95)),
        "max_ms": float(array.max()),
    }


def _memory_total_mb() -> float:
    try:
        with open("/proc/meminfo", "r", encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) / 1024.0
    except (OSError, ValueError):
        pass
    return 0.0


def _parse_benchmark(dataset: HardTokenDataset, files: int) -> dict[str, Any]:
    """Microbenchmark lecture + parsing de payloads, hors cache."""
    records = dataset.tokens
    if not records:
        return {"files": 0}
    count = max(1, min(files, len(records)))
    indices = np.linspace(0, len(records) - 1, count, dtype=int)
    read_ms: list[float] = []
    parse_ms: list[float] = []
    sizes: list[int] = []
    source = dataset._source
    for index in indices:
        record = records[int(index)]
        if dataset.format == "json":
            path = dataset.dir / record.file if dataset.dir is not None else None
            if path is None:
                continue
            started = time.perf_counter()
            raw = path.read_bytes()
            read_ms.append((time.perf_counter() - started) * 1000.0)
            started = time.perf_counter()
            payload = json.loads(raw)
            parse_ms.append((time.perf_counter() - started) * 1000.0)
            sizes.append(len(raw))
            del payload
        else:
            if source is None:
                continue
            started = time.perf_counter()
            payload = source.load(record)
            parse_ms.append((time.perf_counter() - started) * 1000.0)
            read_ms.append(0.0)
            sizes.append(
                (len(payload["bars"]) * 5 + len(payload["raw_bins"]) * 7) * 8
            )
            del payload
    total_bytes = float(sum(sizes))
    total_parse_s = float(sum(parse_ms)) / 1000.0
    return {
        "files": len(sizes),
        "read": _percentiles(read_ms),
        "parse": _percentiles(parse_ms),
        "mean_mb": (total_bytes / max(len(sizes), 1)) / 1e6,
        "mb_per_s": (total_bytes / 1e6) / max(total_parse_s, 1e-9),
        "engine": "json" if dataset.format == "json" else "shards",
    }


def _sample_benchmark(dataset: HardTokenDataset, args: argparse.Namespace) -> dict[str, Any]:
    """Echantillonne ``args.samples`` tokens et suit le RSS + le cache."""
    rng = np.random.default_rng(args.seed)
    for _ in range(args.warmup):
        dataset.sample(rng, decisions=args.decisions)
    del rng
    gc.collect()
    dataset.reset_stats()
    rss_before = rss_mb()
    rng = np.random.default_rng(args.seed + 1)
    times_ms: list[float] = []
    timeline: list[dict[str, float]] = []
    step = max(1, args.samples // 10)
    sample = None
    started = time.perf_counter()
    for index in range(args.samples):
        tick = time.perf_counter()
        sample = dataset.sample(rng, decisions=args.decisions)
        times_ms.append((time.perf_counter() - tick) * 1000.0)
        if (index + 1) % step == 0:
            timeline.append({"samples": index + 1, "rss_mb": rss_mb()})
        if sample is None:
            raise RuntimeError("echantillonnage vide")
    elapsed = time.perf_counter() - started
    del sample, rng
    gc.collect()
    rss_after = rss_mb()
    stats = dataset.stats()
    stats["timing"] = _percentiles(times_ms)
    stats["total_seconds"] = elapsed
    stats["samples_per_second"] = args.samples / max(elapsed, 1e-9)
    stats["rss_before_mb"] = rss_before
    stats["rss_after_mb"] = rss_after
    stats["rss_growth_mb"] = rss_after - rss_before
    stats["rss_peak_mb"] = max(peak_rss_mb(), rss_after)
    stats["rss_timeline"] = timeline
    stats["cache_bytes_human"] = format_bytes(stats["bytes"])
    return stats


def _hot_cache_benchmark(dataset: HardTokenDataset, args: argparse.Namespace) -> dict[str, Any]:
    """Mesure le cache sur un sous-ensemble chaud (tokens repetes)."""
    if args.hot_tokens <= 0 or args.hot_tokens > len(dataset.tokens):
        return {}
    original = dataset.tokens
    dataset.tokens = original[:args.hot_tokens]
    try:
        for record in dataset.tokens:
            dataset.payload_for(record)
        dataset.reset_stats()
        rng = np.random.default_rng(args.seed + 2)
        times_ms = []
        for _ in range(args.hot_samples):
            tick = time.perf_counter()
            dataset.sample(rng, decisions=args.decisions)
            times_ms.append((time.perf_counter() - tick) * 1000.0)
        stats = dataset.stats()
        stats["timing"] = _percentiles(times_ms)
        stats["samples"] = args.hot_samples
        stats["samples_per_second"] = args.hot_samples / max(sum(times_ms) / 1000.0, 1e-9)
        stats["hot_tokens"] = len(dataset.tokens)
        return stats
    finally:
        dataset.tokens = original


def _rollout_benchmark(dataset: HardTokenDataset, args: argparse.Namespace) -> dict[str, Any]:
    """Mesure un episode complet (chargement du token + simulation)."""
    cfg = EnvConfig(
        decisions=args.horizon,
        ctx=args.ctx,
        capital_sol_fixed=max(100.0 / 71.9 - 0.2, 0.1),
        gas_sol=0.2,
        retail_rate_fixed=0.01,
        turnover_fixed=0.0,
        priority_micro_fixed=100_000,
    )
    env = HardTokenEnv(dataset, cfg)
    loads = []
    sims = []
    for episode in range(max(1, args.rollout_episodes)):
        seed = args.seed + episode
        started = time.perf_counter()
        env.reset(seed=seed)
        loads.append((time.perf_counter() - started) * 1000.0)
        action_rng = np.random.default_rng(seed)
        started = time.perf_counter()
        done = False
        steps = 0
        while not done:
            action = [int(action_rng.integers(size)) for size in ACTION_HEAD_SIZES]
            _, _, done, _ = env.step(action)
            steps += 1
        sims.append((time.perf_counter() - started) * 1000.0)
        if steps != args.horizon:
            raise RuntimeError(f"rollout de {steps} pas au lieu de {args.horizon}")
    load_ms = float(np.mean(loads))
    sim_ms = float(np.mean(sims))
    total_ms = load_ms + sim_ms
    chunk = math.ceil(args.n_envs / max(1, args.n_workers))
    return {
        "episodes": max(1, args.rollout_episodes),
        "horizon": args.horizon,
        "load_ms": load_ms,
        "sim_ms": sim_ms,
        "total_ms": total_ms,
        "loader_share": load_ms / max(total_ms, 1e-9),
        "episodes_per_second": 1000.0 / max(total_ms, 1e-9),
        "n_envs": args.n_envs,
        "n_workers": args.n_workers,
        "estimated_collect_seconds": chunk * total_ms / 1000.0,
        "estimated_collect_seconds_sequential": args.n_envs * total_ms / 1000.0,
    }


def _run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    rss_before_dataset = rss_mb()
    if args.index_dir is None:
        index_dir: pathlib.Path | None | object = AUTO_INDEX_DIR
    elif str(args.index_dir).strip().lower() in {"", "0", "none", "off"}:
        index_dir = None
    else:
        index_dir = pathlib.Path(args.index_dir)
    dataset = HardTokenDataset(
        args.dataset,
        train=not args.eval_split,
        max_fee_rate=args.max_fee_rate,
        min_tvl_usd=args.min_tvl,
        min_volume_24h=args.min_volume,
        cache_entries=0 if args.no_cache else args.cache_entries,
        cache_bytes=args.cache_bytes,
        index_dir=index_dir,
        verify_files=args.verify_files,
        source=args.source,
    )
    index_seconds = time.perf_counter() - started
    rss_after_dataset = rss_mb()
    try:
        parse = _parse_benchmark(dataset, args.parse_files)
        sampling = _sample_benchmark(dataset, args)
        hot = _hot_cache_benchmark(dataset, args)
        rollout = _rollout_benchmark(dataset, args)
        index_info = {
            "seconds": index_seconds,
            "internal_seconds": dataset.index_seconds,
            "source": dataset.index_source,
            "format": dataset.format,
            "tokens": len(dataset.tokens),
            "rss_before_mb": rss_before_dataset,
            "rss_after_mb": rss_after_dataset,
        }
        return {
            "dataset": str(pathlib.Path(args.dataset).resolve()),
            "split": "val/test" if args.eval_split else "train",
            "decisions": args.decisions,
            "config": {
                "cache_entries": 0 if args.no_cache else args.cache_entries,
                "cache_bytes": args.cache_bytes,
                "index_dir": args.index_dir,
                "verify_files": args.verify_files,
                "source": args.source,
                "samples": args.samples,
                "warmup": args.warmup,
                "seed": args.seed,
                "parse_files": args.parse_files,
                "hot_tokens": args.hot_tokens,
                "hot_samples": args.hot_samples,
            },
            "machine": {
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "cpu_count": os.cpu_count(),
                "mem_total_mb": _memory_total_mb(),
            },
            "index": index_info,
            "payload_parse": parse,
            "sampling": sampling,
            "hot_cache": hot,
            "rollout": rollout,
            "total_seconds": time.perf_counter() - started,
        }
    finally:
        dataset.close()


def _print_summary(result: dict[str, Any]) -> None:
    index = result["index"]
    parse = result["payload_parse"]
    sampling = result["sampling"]
    timing = sampling["timing"]
    cache = sampling
    rollout = result["rollout"]
    print()
    print(f"dataset      : {result['dataset']}")
    print(f"format       : {index['format']} ({index['source']})")
    print(f"tokens       : {index['tokens']} ({result['split']})")
    print(f"index        : {index['seconds'] * 1000:.1f} ms, RSS {index['rss_after_mb']:.1f} Mio")
    if parse.get("files"):
        print(
            f"parsing      : {parse['files']} payloads, {parse['parse']['mean_ms']:.2f} ms moyen "
            f"({parse['mb_per_s']:.1f} Mo/s, lecture {parse['read']['mean_ms']:.2f} ms)"
        )
    print(
        f"sampling     : {result['config']['samples']} tokens, {timing['mean_ms']:.2f} ms/token "
        f"({timing['median_ms']:.2f} median, {timing['p95_ms']:.2f} p95), "
        f"{sampling['samples_per_second']:.1f} tok/s"
    )
    print(
        f"cache        : hits={cache['hits']} misses={cache['misses']} "
        f"hit_rate={cache['hit_rate']:.1%} evictions={cache['evictions']} "
        f"entries={cache['entries']}/{cache['max_entries']} "
        f"{cache['cache_bytes_human']}/{format_bytes(cache['max_bytes'] or 0)}"
    )
    print(
        f"chargements  : {cache['payload_loads']} payloads, "
        f"{cache['payload_load_mean_ms']:.2f} ms moyen, "
        f"{format_bytes(cache['payload_bytes_read'])} lus"
    )
    print(
        f"memoire      : {sampling['rss_before_mb']:.1f} Mio avant, "
        f"{sampling['rss_after_mb']:.1f} Mio apres, croissance {sampling['rss_growth_mb']:+.1f} Mio, "
        f"pic {sampling['rss_peak_mb']:.1f} Mio"
    )
    if result.get("hot_cache"):
        hot = result["hot_cache"]
        print(
            f"cache chaud  : {hot['hot_tokens']} tokens, hit_rate={hot['hit_rate']:.1%}, "
            f"{hot['timing']['mean_ms']:.2f} ms/token"
        )
    print(
        f"rollout      : chargement {rollout['load_ms']:.1f} ms + simulation "
        f"{rollout['sim_ms']:.1f} ms = {rollout['total_ms']:.1f} ms "
        f"(loader {rollout['loader_share']:.0%})"
    )
    print(
        f"estimation   : {rollout['n_envs']} envs / {rollout['n_workers']} workers "
        f"~ {rollout['estimated_collect_seconds']:.2f} s par iteration de collecte"
    )
    print()


def _forward_arguments(args: argparse.Namespace, dataset: str, out: pathlib.Path) -> list[str]:
    command = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--child",
        "--dataset",
        str(dataset),
        "--out",
        str(out),
    ]

    def add(flag: str, value: Any) -> None:
        if value is not None:
            command.extend([flag, str(value)])

    add("--samples", args.samples)
    add("--warmup", args.warmup)
    add("--decisions", args.decisions)
    add("--seed", args.seed)
    add("--parse-files", args.parse_files)
    add("--rollout-episodes", args.rollout_episodes)
    add("--horizon", args.horizon)
    add("--ctx", args.ctx)
    add("--n-envs", args.n_envs)
    add("--n-workers", args.n_workers)
    add("--cache-entries", args.cache_entries)
    add("--cache-bytes", args.cache_bytes)
    add("--index-dir", args.index_dir)
    add("--hot-tokens", args.hot_tokens)
    add("--hot-samples", args.hot_samples)
    add("--max-fee-rate", args.max_fee_rate)
    add("--min-tvl", args.min_tvl)
    add("--min-volume", args.min_volume)
    add("--source", args.source)
    for flag, enabled in (
        ("--no-cache", args.no_cache),
        ("--eval-split", args.eval_split),
        ("--verify-files", args.verify_files),
    ):
        if enabled:
            command.append(flag)
    return command


def _compare(args: argparse.Namespace) -> int:
    """Execute le benchmark dans deux sous-processus (RSS non contaminee)."""
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tempdir = pathlib.Path(tempfile.mkdtemp(prefix="bench_loader_", dir=str(out.parent)))
    results = []
    try:
        for index, dataset in enumerate((args.dataset, args.compare)):
            child_out = tempdir / f"run_{index}.json"
            command = _forward_arguments(args, dataset, child_out)
            completed = subprocess.run(command, cwd=str(ROOT), capture_output=True, text=True)
            if completed.stdout:
                print(completed.stdout, end="")
            if completed.returncode != 0:
                print(completed.stderr, file=sys.stderr)
                raise SystemExit(f"benchmark enfant echoue pour {dataset}")
            results.append(json.loads(child_out.read_text(encoding="utf-8")))
        print()
        print(f"{'metrique':<26}{'JSON':>14}{'shards':>14}{'gain':>12}")
        rows = [
            ("index (ms)", results[0]["index"]["seconds"] * 1000, results[1]["index"]["seconds"] * 1000),
            ("parse (ms)", results[0]["payload_parse"]["parse"]["mean_ms"], results[1]["payload_parse"]["parse"]["mean_ms"]),
            ("sample (ms)", results[0]["sampling"]["timing"]["mean_ms"], results[1]["sampling"]["timing"]["mean_ms"]),
            ("sampling (tok/s)", results[0]["sampling"]["samples_per_second"], results[1]["sampling"]["samples_per_second"]),
            ("rollout (ms)", results[0]["rollout"]["total_ms"], results[1]["rollout"]["total_ms"]),
            ("collect (s)", results[0]["rollout"]["estimated_collect_seconds"], results[1]["rollout"]["estimated_collect_seconds"]),
            ("RSS pic (Mio)", results[0]["sampling"]["rss_peak_mb"], results[1]["sampling"]["rss_peak_mb"]),
        ]
        for label, left, right in rows:
            gain = (left / right - 1.0) if right else 0.0
            print(f"{label:<26}{left:>14.2f}{right:>14.2f}{gain:>+11.1%}")
        print()
        out.write_text(json.dumps({"runs": results, "compare": True}, indent=2), encoding="utf-8")
        print(f"resultats : {out}")
        return 0
    finally:
        for path in tempdir.glob("*"):
            try:
                path.unlink()
            except OSError:
                pass
        try:
            tempdir.rmdir()
        except OSError:
            pass


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, default=pathlib.Path("runs_agent/bench_loader.json"))
    parser.add_argument("--samples", type=int, default=1000)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--decisions", type=int, default=288)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--parse-files", type=int, default=20)
    parser.add_argument("--rollout-episodes", type=int, default=2)
    parser.add_argument("--horizon", type=int, default=288)
    parser.add_argument("--ctx", type=int, default=64)
    parser.add_argument("--n-envs", type=int, default=128)
    parser.add_argument("--n-workers", type=int, default=14)
    parser.add_argument("--cache-entries", type=int, default=8)
    parser.add_argument("--cache-bytes", type=int, default=64 * 1024 * 1024)
    parser.add_argument("--index-dir", type=str, default=None)
    parser.add_argument("--hot-tokens", type=int, default=32)
    parser.add_argument("--hot-samples", type=int, default=500)
    parser.add_argument("--max-fee-rate", type=float, default=None)
    parser.add_argument("--min-tvl", type=float, default=None)
    parser.add_argument("--min-volume", type=float, default=None)
    parser.add_argument("--source", choices=("auto", "json", "shards"), default="auto")
    parser.add_argument("--eval-split", action="store_true")
    parser.add_argument("--verify-files", action="store_true")
    parser.add_argument("--no-cache", action="store_true", help="cache desactive (cache_entries=0)")
    parser.add_argument("--compare", type=pathlib.Path, default=None, help="second dataset a comparer")
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)

    if args.compare and not args.child:
        return _compare(args)
    result = _run(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _print_summary(result)
    print(f"resultats : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
