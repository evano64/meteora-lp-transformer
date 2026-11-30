"""Genere un gros dataset synthetique OHLCV + bins a partir du dataset reel.

Methode : bootstrap par blocs conditionne par regime, avec bruit et sauts.
- les blocs de bougies reelles conservent les correlations OHLCV ;
- les regimes (calme, range, tendance, crash) sont echantillonnes ;
- chaque serie est unique (graine, blocs, bruit, échelle) ;
- les bins sont perturbes (liquidite totale et par bin) ;
- les contraintes OHLC sont verifiees.

Sortie compatible avec `meteora_lp/hard_env.py` : manifest.json + tokens/*.json
(bars + raw_bins), avec split par pool source pour eviter les fuites.

Usage pilote :
  python scripts/build_synthetic_dataset.py --source runs/selected_dataset \
      --out runs/synthetic_pilot --target-gb 1

Puis :
  python scripts/build_synthetic_dataset.py --source runs/selected_dataset \
      --out runs/synthetic_30gb --target-gb 30
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BARS_PER_DAY = 288
REGIMES = ("calm", "range", "trend_up", "trend_down", "crash")


def log(msg: str) -> None:
    print(msg, flush=True)


def write_json(path: pathlib.Path, payload) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload))
    tmp.replace(path)


def load_source_tokens(source: pathlib.Path) -> list[dict]:
    manifest = json.loads((source / "manifest.json").read_text())
    tokens = []
    for token in manifest.get("tokens", []):
        file = token.get("file")
        if not file:
            continue
        path = source / file
        if not path.exists():
            continue
        tokens.append({**token, "_path": path})
    if not tokens:
        raise SystemExit(f"aucun token dans {source}")
    return tokens


def load_payload(token: dict) -> tuple[list[dict], dict]:
    payload = json.loads(token["_path"].read_text())
    bars = payload.get("bars") or []
    bins = payload.get("raw_bins") or {}
    if len(bars) < 72 or not bins:
        raise ValueError("payload incomplet")
    return bars, bins


def arrays_from_bars(bars: list[dict]) -> tuple[np.ndarray, ...]:
    o = np.array([float(b["open"]) for b in bars], dtype=np.float64)
    h = np.array([float(b["high"]) for b in bars], dtype=np.float64)
    l = np.array([float(b["low"]) for b in bars], dtype=np.float64)
    c = np.array([float(b["close"]) for b in bars], dtype=np.float64)
    v = np.array([float(b["volume"]) for b in bars], dtype=np.float64)
    return o, h, l, c, v


def classify_regimes(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Regime par bougie : calme, range, tendance haut/bas, crash."""
    n = len(c)
    r = np.zeros(n, dtype=np.float64)
    r[1:] = np.log(np.maximum(c[1:], 1e-18) / np.maximum(c[:-1], 1e-18))
    abs_r = np.abs(r)
    # volatilite realisee sur 24 bougies (2 h)
    vol = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - 23)
        vol[i] = float(np.std(r[lo:i + 1])) if i > lo else 0.0
    trend = np.zeros(n, dtype=np.float64)
    for i in range(n):
        lo = max(0, i - 23)
        trend[i] = c[i] / max(c[lo], 1e-18) - 1.0
    q = np.quantile(vol[vol > 0], [0.5, 0.85]) if np.any(vol > 0) else (0.0, 0.0)
    regime = np.full(n, 1, dtype=np.int8)  # range
    regime[vol <= q[0]] = 0  # calm
    regime[(vol > q[1])] = 1  # range/volatile
    regime[(trend > 0.02) & (vol > q[0])] = 2  # trend up
    regime[(trend < -0.02) & (vol > q[0])] = 3  # trend down
    regime[(r < -3.0 * np.maximum(vol, 1e-9)) & (abs_r > 0)] = 4  # crash
    return regime


def pick_block_start(regime: np.ndarray, wanted: int, rng: np.random.Generator, length: int) -> int:
    candidates = np.flatnonzero(regime == wanted)
    if len(candidates) == 0:
        candidates = np.arange(len(regime))
    max_start = max(0, len(regime) - length)
    candidates = candidates[candidates <= max_start]
    if len(candidates) == 0:
        return int(rng.integers(0, max_start + 1))
    return int(candidates[int(rng.integers(len(candidates)))])


def next_regime(current: int, rng: np.random.Generator) -> int:
    # Chaine de Markov simple : on reste souvent dans le meme regime.
    if current == 0:  # calm
        probs = np.array([0.55, 0.30, 0.10, 0.04, 0.01])
    elif current == 1:  # range / volatile
        probs = np.array([0.18, 0.45, 0.15, 0.15, 0.07])
    elif current == 2:  # trend up
        probs = np.array([0.08, 0.25, 0.45, 0.10, 0.12])
    elif current == 3:  # trend down
        probs = np.array([0.08, 0.22, 0.10, 0.42, 0.18])
    else:  # crash
        probs = np.array([0.10, 0.20, 0.10, 0.20, 0.40])
    return int(rng.choice(len(probs), p=probs / probs.sum()))


def generate_bars(
    base: tuple[np.ndarray, ...],
    regime: np.ndarray,
    rng: np.random.Generator,
    days: int,
    volume_model: dict,
    base_stats: dict,
) -> list[dict] | None:
    o, h, l, c, v = base
    n_out = days * BARS_PER_DAY
    if len(c) < 48 or n_out <= 0:
        return None
    out: list[dict] = []
    prev_close = float(c[0] * math.exp(rng.normal(0.0, 0.20)))
    if prev_close <= 0 or not math.isfinite(prev_close):
        prev_close = float(c[0])
    current_regime = int(rng.integers(0, len(REGIMES)))
    while len(out) < n_out:
        length = int(rng.integers(4, 17))
        start = pick_block_start(regime, current_regime, rng, length)
        end = min(len(c), start + length)
        if end <= start:
            break
        # Echelle de volatilite et drift selon le regime.
        if current_regime == 0:
            vol_scale = rng.uniform(0.55, 0.85)
            drift = rng.normal(0.0, 0.00002)
            wick_scale = rng.uniform(0.7, 1.1)
            volume_scale = rng.uniform(0.6, 1.0)
        elif current_regime == 2:
            vol_scale = rng.uniform(0.90, 1.20)
            drift = rng.normal(0.00003, 0.00002)
            wick_scale = rng.uniform(0.9, 1.4)
            volume_scale = rng.uniform(0.9, 1.5)
        elif current_regime == 3:
            vol_scale = rng.uniform(0.95, 1.30)
            drift = rng.normal(-0.00003, 0.00002)
            wick_scale = rng.uniform(0.9, 1.5)
            volume_scale = rng.uniform(0.9, 1.5)
        elif current_regime == 4:
            vol_scale = rng.uniform(1.25, 1.90)
            drift = rng.normal(-0.00006, 0.00004)
            wick_scale = rng.uniform(1.2, 2.2)
            volume_scale = rng.uniform(1.2, 2.5)
        else:
            vol_scale = rng.uniform(0.75, 1.10)
            drift = rng.normal(0.0, 0.00003)
            wick_scale = rng.uniform(0.8, 1.2)
            volume_scale = rng.uniform(0.8, 1.2)
        noise_std = max(1e-6, 0.20 * float(base_stats.get("ret_std", 0.0)))
        # Saut rare : une bougie avec un choc de queue.
        jump_at = int(rng.integers(0, max(1, end - start))) if rng.random() < 0.08 else -1
        for j in range(start, end):
            if len(out) >= n_out:
                break
            prev_base = float(c[j - 1]) if j > 0 else float(o[j])
            prev_base = max(prev_base, 1e-18)
            r_open = math.log(max(float(o[j]), 1e-18) / prev_base)
            r_close = math.log(max(float(c[j]), 1e-18) / prev_base)
            noise_open = float(rng.normal(0.0, noise_std))
            noise_close = float(rng.normal(0.0, noise_std))
            jump = 0.0
            if jump_at == j - start:
                jump = float(rng.choice([-1.0, 1.0]) * abs(rng.normal(0.0, 0.012)))
            open_syn = prev_close * math.exp(vol_scale * r_open + drift + noise_open + jump)
            close_syn = prev_close * math.exp(vol_scale * r_close + drift + noise_close + jump)
            if not (math.isfinite(open_syn) and math.isfinite(close_syn)) or open_syn <= 0 or close_syn <= 0:
                open_syn = close_syn = prev_close
            upper = max(float(h[j]) / max(float(o[j]), float(c[j]), 1e-18) - 1.0, 0.0)
            lower = max(min(float(o[j]), float(c[j])) / max(float(l[j]), 1e-18) - 1.0, 0.0)
            high_syn = max(open_syn, close_syn) * (1.0 + upper * wick_scale + abs(rng.normal(0.0, 0.0002)))
            low_syn = min(open_syn, close_syn) / (1.0 + lower * wick_scale + abs(rng.normal(0.0, 0.0002)))
            high_syn = max(high_syn, open_syn, close_syn)
            low_syn = min(low_syn, open_syn, close_syn)
            if low_syn <= 0:
                low_syn = min(open_syn, close_syn)
            abs_ret_syn = abs(r_close)
            base_ret_abs = abs(math.log(max(float(c[j]), 1e-18) / max(float(c[j - 1]) if j > 0 else float(o[j]), 1e-18)))
            ratio = (abs_ret_syn + 1e-9) / (base_ret_abs + 1e-9)
            volume_syn = float(v[j]) * volume_scale * (ratio ** 0.7)
            volume_syn *= math.exp(float(rng.normal(0.0, 0.12)))
            volume_syn = max(0.0, volume_syn)
            out.append(
                {
                    "open": float(open_syn),
                    "high": float(high_syn),
                    "low": float(low_syn),
                    "close": float(close_syn),
                    "volume": float(volume_syn),
                }
            )
            prev_close = close_syn
        current_regime = next_regime(current_regime, rng)
    if len(out) < n_out:
        return None
    return out


def perturb_bins(raw_bins: dict, rng: np.random.Generator) -> tuple[dict, float]:
    total_factor = math.exp(float(rng.normal(0.0, 0.25)))
    out: dict[str, list[int]] = {}
    for key, value in raw_bins.items():
        if not isinstance(value, (list, tuple)) or len(value) < 3:
            continue
        ax, ay, supply = (int(value[0]), int(value[1]), int(value[2]))
        factor = total_factor * math.exp(float(rng.normal(0.0, 0.15)))
        ax2 = max(0, int(ax * factor))
        ay2 = max(0, int(ay * factor))
        sup2 = max(0, int(supply * factor))
        out[str(key)] = [ax2, ay2, sup2]
    return out, total_factor


def check_bars(bars: list[dict]) -> bool:
    for bar in bars:
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])
        v = float(bar["volume"])
        if not all(math.isfinite(x) for x in (o, h, l, c, v)):
            return False
        if o <= 0 or h <= 0 or l <= 0 or c <= 0 or v < 0:
            return False
        if h < max(o, c) - 1e-12 or l > min(o, c) + 1e-12 or h < l:
            return False
    return True


def quick_stats(bars: list[dict]) -> dict:
    c = np.array([b["close"] for b in bars], dtype=np.float64)
    v = np.array([b["volume"] for b in bars], dtype=np.float64)
    r = np.diff(np.log(np.maximum(c, 1e-18)))
    abs_r = np.abs(r)
    acf1 = float(np.corrcoef(abs_r[:-1], abs_r[1:])[0, 1]) if len(abs_r) > 2 and np.std(abs_r) > 0 else 0.0
    vol_corr = float(np.corrcoef(v[1:], abs_r)[0, 1]) if len(abs_r) > 2 and np.std(v[1:]) > 0 else 0.0
    kurt = float(np.mean((r - r.mean()) ** 4) / max(np.var(r), 1e-18) ** 2) if len(r) > 2 else 0.0
    return {"bars": len(bars), "ret_std": float(np.std(r)), "kurtosis": kurt, "acf_abs": acf1, "vol_corr": vol_corr}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=pathlib.Path, default=ROOT / "runs" / "selected_dataset")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "synthetic_30gb")
    parser.add_argument("--target-gb", type=float, default=30.0)
    parser.add_argument("--days", type=int, default=30)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--max-series", type=int, default=0, help="0 = pas de limite, on s'arrete a target-gb")
    parser.add_argument("--check-every", type=int, default=100)
    args = parser.parse_args()

    source_tokens = load_source_tokens(args.source)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokens").mkdir(exist_ok=True)
    rng = np.random.default_rng(args.seed)
    target_bytes = int(args.target_gb * (1024 ** 3))
    log(f"{len(source_tokens)} pools source | cible {args.target_gb:.1f} GB | {args.days} j/serie")

    # Charger les bases et leurs regimes une fois.
    bases: list[dict] = []
    for token in source_tokens:
        try:
            bars, bins = load_payload(token)
            arrays = arrays_from_bars(bars)
            regime = classify_regimes(*arrays)
            base_stats = quick_stats(bars)
            o, h, l, c, v = arrays
            r = np.diff(np.log(np.maximum(c, 1e-18)))
            abs_r = np.abs(r)
            logv = np.log1p(np.maximum(v[1:], 0.0)) if len(v) > 1 else np.array([0.0])
            if len(abs_r) > 2 and np.var(abs_r) > 0 and len(logv) == len(abs_r):
                b = float(np.cov(logv, abs_r)[0, 1] / max(np.var(abs_r), 1e-18))
                a = float(np.mean(logv) - b * np.mean(abs_r))
                resid = logv - (a + b * abs_r)
                volume_model = {"a": a, "b": b, "resid": resid, "noise": 0.05}
            else:
                volume_model = {"a": float(np.mean(logv)) if len(logv) else 0.0, "b": 0.0,
                                "resid": np.zeros(max(1, len(logv))), "noise": 0.05}
        except Exception as exc:
            log(f"  skip {token.get('name')}: {exc}")
            continue
        bases.append({"token": token, "bars": bars, "bins": bins, "arrays": arrays, "regime": regime,
                      "volume_model": volume_model, "base_stats": base_stats,
                      "name": token.get("name", "?"), "split": token.get("split", "train")})
    if not bases:
        raise SystemExit("aucune base exploitable")
    log(f"{len(bases)} bases chargees")

    manifest_tokens: list[dict] = []
    total_bytes = 0
    series = 0
    seen_hashes: set[str] = set()
    status_path = args.out / "status.json"
    manifest_path = args.out / "manifest.json"
    started = time.time()
    by_split: dict[str, int] = defaultdict(int)

    def write_status(running: bool = True, current: str = "") -> None:
        write_json(
            status_path,
            {
                "running": running,
                "target_gb": args.target_gb,
                "bytes": total_bytes,
                "gb": round(total_bytes / 1024 ** 3, 3),
                "series": series,
                "splits": dict(by_split),
                "current": current,
                "elapsed_s": round(time.time() - started, 1),
                "source": str(args.source),
                "days": args.days,
            },
        )

    index_path = args.out / "index.jsonl"
    with index_path.open("w") as index_handle:
        while total_bytes < target_bytes:
            if args.max_series and series >= args.max_series:
                break
            base = bases[series % len(bases)]
            token = base["token"]
            bars = None
            stats = None
            for attempt in range(8):
                candidate = generate_bars(
                    base["arrays"], base["regime"], rng, args.days,
                    base["volume_model"], base["base_stats"],
                )
                if candidate is None or not check_bars(candidate):
                    continue
                candidate_stats = quick_stats(candidate)
                if not (math.isfinite(candidate_stats["ret_std"]) and candidate_stats["ret_std"] > 0):
                    continue
                bs = base["base_stats"]
                std_ratio = candidate_stats["ret_std"] / max(bs["ret_std"], 1e-9)
                acf_diff = abs(candidate_stats["acf_abs"] - bs["acf_abs"])
                vol_diff = abs(candidate_stats["vol_corr"] - bs["vol_corr"])
                if 0.35 <= std_ratio <= 2.8 and acf_diff <= 0.45 and vol_diff <= 0.45:
                    bars, stats = candidate, candidate_stats
                    break
                bars, stats = candidate, candidate_stats
            if bars is None or stats is None:
                continue
            digest = hashlib.sha1(
                json.dumps([round(b["close"], 12) for b in bars[:32]], sort_keys=True).encode()
            ).hexdigest()
            if digest in seen_hashes:
                continue
            seen_hashes.add(digest)
            bins, bin_factor = perturb_bins(base["bins"], rng)
            source_token = base["token"]
            synth_id = f"synth_{source_token['pool'][:10]}_{series:06d}"
            entry = {
                "name": f"{base['name']}-SYN{series:05d}",
                "pool": synth_id,
                "base_pool": source_token["pool"],
                "source_name": base["name"],
                "synthetic": True,
                "file": f"tokens/{synth_id}.json",
                "split": base["split"],
                "ath_close": float(bars[0]["close"]),
                "ath_timestamp": int(source_token.get("ath_timestamp", 0) or 0),
                "window_start": 0,
                "window_end": 0,
                "bin_step": int(source_token.get("bin_step", 10) or 10),
                "decimals": int(source_token.get("decimals", 6) or 6),
                "fee_rate": float(source_token.get("fee_rate", 0.0) or 0.0),
                "lp_share": float(source_token.get("lp_share", 1.0) or 1.0),
                "tvl_sol": float(source_token.get("tvl_sol", 0.0) or 0.0) * bin_factor,
                "floor_value": int(float(source_token.get("floor_value", 0.0) or 0.0) * bin_factor),
                "bins_nonzero": sum(1 for value in bins.values() if value[2] > 0),
                "existing_arrays": source_token.get("existing_arrays", []),
                "fill_pct": float(source_token.get("fill_pct", 0.0) or 0.0),
                "created_at": int(source_token.get("created_at", 0) or 0),
                "age_days": float(source_token.get("age_days", 0.0) or 0.0),
                "tvl_usd": float(source_token.get("tvl_usd", 0.0) or 0.0) * bin_factor,
                "volume_24h_usd": float(source_token.get("volume_24h_usd", 0.0) or 0.0) * bin_factor,
                "turnover": float(source_token.get("turnover", 0.0) or 0.0),
                "synthetic_stats": stats,
                "synthetic_seed": int(rng.integers(0, 2**31 - 1)),
            }
            payload = {"name": entry["name"], "pool": synth_id, "bars": bars, "raw_bins": bins}
            path = args.out / entry["file"]
            write_json(path, payload)
            size = path.stat().st_size
            total_bytes += size
            series += 1
            by_split[entry["split"]] += 1
            manifest_tokens.append(entry)
            index_handle.write(json.dumps({"series": series, "file": entry["file"], "bytes": size}) + "\n")
            if series % 50 == 0:
                write_status(current=entry["name"])
                log(f"  {series} series | {total_bytes / 1024**3:.3f} GB | {entry['name']}")
            if series % 500 == 0:
                write_json(
                    manifest_path,
                    {
                        "meta": {
                            "source": str(args.source),
                            "generated_at": time.time(),
                            "target_gb": args.target_gb,
                            "days": args.days,
                            "series": len(manifest_tokens),
                            "bytes": total_bytes,
                            "generator": "regime block bootstrap + bin perturbation",
                            "note": "bootstrap conditionne par regime; split par pool source",
                        },
                        "tokens": manifest_tokens,
                    },
                )

    # Fin : manifest complet + status.
    manifest = {
        "meta": {
            "source": str(args.source),
            "generated_at": time.time(),
            "target_gb": args.target_gb,
            "days": args.days,
            "series": len(manifest_tokens),
            "bytes": total_bytes,
            "gb": round(total_bytes / 1024 ** 3, 3),
            "generator": "regime block bootstrap + bin perturbation",
            "note": "bootstrap conditionne par regime; split par pool source",
        },
        "tokens": manifest_tokens,
    }
    write_json(manifest_path, manifest)
    write_status(running=False)
    log(f"termine: {len(manifest_tokens)} series | {total_bytes / 1024**3:.3f} GB | splits {dict(by_split)}")
    log(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
