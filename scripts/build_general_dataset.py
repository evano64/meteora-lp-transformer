"""Construit le dataset general (x20+) de tokens Meteora pour le pre-entrainement.

Objectif : le plus de diversite possible, pas seulement les tokens a gros volume.
On ratisse plusieurs tris (volume, TVL, frais, bin step, age), on deduplique par
token, on exclut les 10 tokens du benchmark, puis on echantillonne par strates
(frais x bin step x age x TVL). Chaque token garde sa fenetre 5 min post-ATH,
ses bins on-chain et ses parametres de frais.

Sortie :
    runs/general_dataset/manifest.json
    runs/general_dataset/tokens/<pool>.json
    runs/general_dataset/status.json

Usage :
    python scripts/build_general_dataset.py --target 300
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time
import traceback
import urllib.parse
from collections import defaultdict

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_top_tokens as b  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402

SOL_MINT = b.SOL_MINT
API = b.API
BENCHMARK_SYMBOLS = {"TTWO", "GTA6", "MIHAO", "SPCX", "DACITYCOIN", "CBBTC", "STONK", "HYPE", "MET", "ANTHROPIC"}
STABLE_SYMBOLS = {"USDC", "USDT", "USDS", "PYUSD", "FDUSD", "WSOL", "SOL", "USDE", "SUSDE"}
SORTS = (
    ("volume_24h:desc", 2),
    ("tvl:desc", 2),
    ("fee_tvl_ratio_24h:desc", 2),
    ("fee_pct:asc", 2),
    ("fee_pct:desc", 2),
    ("bin_step:asc", 2),
    ("bin_step:desc", 2),
    ("pool_created_at:desc", 2),
    ("pool_created_at:asc", 2),
)


def api_get(url: str):
    return b.api_get(url)


def fee_rate_of(pool: dict) -> float:
    cumulative = pool.get("cumulative_metrics") or {}
    volume = float(cumulative.get("volume", 0.0) or 0.0)
    fees = float(cumulative.get("fees", 0.0) or 0.0)
    if volume > 0 and fees > 0:
        return fees / volume
    try:
        volume = float(pool["volume"]["24h"])
        fees = float(pool["fees"]["24h"])
    except (KeyError, TypeError):
        return 0.0
    return fees / volume if volume > 0 else 0.0


def fetch_candidates(pages: int = 2) -> dict[str, dict]:
    candidates: dict[str, dict] = {}
    now = time.time()
    for sort_by, n_pages in SORTS:
        for page in range(1, min(n_pages, pages) + 1):
            params = {
                "page": page,
                "page_size": 100,
                "sort_by": sort_by,
                "filter_by": f"is_blacklisted=false && token_y={SOL_MINT} && tvl>=10000",
            }
            url = f"{API}/pools?{urllib.parse.urlencode(params)}"
            try:
                data = api_get(url)["data"]
            except Exception as error:
                print(f"  tri {sort_by} page {page}: {error}", flush=True)
                break
            for pool in data:
                token = pool.get("token_x") or {}
                symbol = str(token.get("symbol", "")).upper()
                address = token.get("address")
                if not address or symbol in BENCHMARK_SYMBOLS or symbol in STABLE_SYMBOLS:
                    continue
                age_days = (now - pool["created_at"] / 1000) / 86400
                if age_days < 5 or float(pool.get("tvl", 0.0)) < 10_000:
                    continue
                rate = fee_rate_of(pool)
                if rate <= 0:
                    continue
                volume = float(pool["volume"]["24h"])
                current = candidates.get(address)
                if current is None or volume > float(current["volume"]["24h"]):
                    candidates[address] = pool
        print(f"  tri {sort_by}: {len(candidates)} tokens candidats", flush=True)
    return candidates


def pick_diverse(candidates: list[dict], target: int, seed: int) -> list[dict]:
    if len(candidates) <= target:
        return candidates
    rates = np.array([candidate["fee_rate"] for candidate in candidates])
    q1, q2, q3 = np.quantile(rates, [0.25, 0.5, 0.75])
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for candidate in candidates:
        rate = candidate["fee_rate"]
        fee_bucket = 0 if rate <= q1 else 1 if rate <= q2 else 2 if rate <= q3 else 3
        step = candidate["bin_step"]
        bin_bucket = 0 if step <= 4 else 1 if step <= 20 else 2 if step <= 100 else 3
        age = candidate["age_days"]
        age_bucket = 0 if age <= 15 else 1 if age <= 45 else 2 if age <= 120 else 3
        tvl = candidate["tvl_usd"]
        tvl_bucket = 0 if tvl <= 50_000 else 1 if tvl <= 200_000 else 2 if tvl <= 1_000_000 else 3
        candidate["_stratum"] = (fee_bucket, bin_bucket, age_bucket, tvl_bucket)
        candidate["_fee_bucket"] = fee_bucket
        candidate["_bin_bucket"] = bin_bucket
        candidate["_age_bucket"] = age_bucket
        candidate["_tvl_bucket"] = tvl_bucket
        groups[candidate["_stratum"]].append(candidate)
    rng = np.random.default_rng(seed)
    for group in groups.values():
        rng.shuffle(group)
    keys = sorted(groups)
    picked = []
    while len(picked) < target:
        progressed = False
        for key in keys:
            group = groups[key]
            if group:
                picked.append(group.pop())
                progressed = True
                if len(picked) >= target:
                    break
        if not progressed:
            break
    if len(picked) < target:
        remaining = [candidate for group in groups.values() for candidate in group]
        remaining.sort(key=lambda candidate: -candidate["volume_24h"])
        picked.extend(remaining[: target - len(picked)])
    return picked


def write_json(path: pathlib.Path, payload) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload))
    temp.replace(path)


def collect_one(pool: dict, layout: IdlLayout, window_days: int, min_bars: int, refresh: bool) -> tuple[dict | None, dict | None, str]:
    address = pool["address"]
    ath = b.find_ath(address, pool["created_at"], refresh)
    if ath is None:
        return None, None, "pas d'ATH"
    ath_ts = int(ath["timestamp"])
    ath_close = float(ath["close"])
    if ath_close <= 0:
        return None, None, "ATH avec un close nul"
    end = min(int(time.time()), ath_ts + 300 + window_days * 288 * 300)
    raw = b.fetch_ohlcv(address, "5m", ath_ts + 300, end, refresh)
    bars, fill = b.regularize_window(raw, ath_ts, end, ath_close, window_days)
    if len(bars) < min_bars:
        return None, None, f"fenetre trop courte ({len(bars)} bougies)"
    raw_bins = b.fetch_bins(address, layout, refresh)
    if not raw_bins:
        return None, None, "pas de bins"
    values = [int(value[2]) >> 64 for value in raw_bins.values() if (int(value[2]) >> 64) > 0]
    total = sum(values)
    if total <= 0:
        return None, None, "liquidite nulle"
    floor_value = int(total / len(values))
    tvl_sol = total / 1_000_000_000
    decimals = int(pool["token_x"]["decimals"])
    bin_step = int(pool["pool_config"]["bin_step"])
    protocol_pct = float(pool["pool_config"].get("protocol_fee_pct") or 10.0)
    lp_share = max(0.0, 1.0 - protocol_pct / 100.0)
    rate = fee_rate_of(pool)
    clean_bars = [
        {
            "open": float(bar["open"]),
            "high": float(bar["high"]),
            "low": float(bar["low"]),
            "close": float(bar["close"]),
            "volume": float(bar["volume"]),
        }
        for bar in bars
    ]
    token = {
        "name": str(pool["token_x"]["symbol"]),
        "pool": address,
        "bars": clean_bars,
        "raw_bins": raw_bins,
    }
    meta = {
        "name": str(pool["token_x"]["symbol"]),
        "pool": address,
        "file": f"tokens/{address}.json",
        "ath_close": ath_close,
        "ath_timestamp": ath_ts,
        "window_start": int(bars[0].get("timestamp", ath_ts + 300)),
        "window_end": int(bars[-1].get("timestamp", end)),
        "bin_step": bin_step,
        "decimals": decimals,
        "fee_rate": float(rate),
        "lp_share": lp_share,
        "tvl_sol": tvl_sol,
        "floor_value": floor_value,
        "bins_nonzero": len(values),
        "existing_arrays": sorted({int(key) // 70 for key in raw_bins}),
        "fill_pct": round(float(fill), 2),
        "created_at": int(pool["created_at"]),
        "age_days": round((time.time() - pool["created_at"] / 1000) / 86400, 2),
        "tvl_usd": float(pool["tvl"]),
        "volume_24h_usd": float(pool["volume"]["24h"]),
        "turnover": float(pool["volume"]["24h"]) / max(float(pool["tvl"]), 1.0),
        "fee_bucket": int(pool.get("_fee_bucket", 0)),
        "bin_bucket": int(pool.get("_bin_bucket", 0)),
        "age_bucket": int(pool.get("_age_bucket", 0)),
        "tvl_bucket": int(pool.get("_tvl_bucket", 0)),
        "source_sort": ", ".join(pool.get("_sources", [])),
    }
    return token, meta, ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", type=int, default=300, help="nombre de tokens a collecter")
    parser.add_argument("--pages", type=int, default=2, help="pages par tri")
    parser.add_argument("--window-days", type=int, default=7)
    parser.add_argument("--min-bars", type=int, default=72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "general_dataset")
    parser.add_argument("--cache-dir", type=pathlib.Path, default=ROOT / "runs" / "general_cache")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "tokens").mkdir(exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    b.CACHE = args.cache_dir
    layout = IdlLayout(json.loads((ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json").read_text()))
    status_path = args.out / "status.json"
    manifest_path = args.out / "manifest.json"
    started = time.time()

    def write_status(**kwargs) -> None:
        payload = {
            "running": True,
            "target": args.target,
            "started_at": started,
            "updated_at": time.time(),
            "elapsed_s": round(time.time() - started, 1),
            **kwargs,
        }
        write_json(status_path, payload)

    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        selected = manifest.get("tokens", [])
        print(f"reprise: {len(selected)} tokens dans le manifest", flush=True)
    else:
        print("collecte des candidats (9 tris x 2 pages)...", flush=True)
        candidates = fetch_candidates(args.pages)
        print(f"{len(candidates)} tokens candidats apres filtres", flush=True)
        prepared = []
        for pool in candidates.values():
            prepared.append(
                {
                    **pool,
                    "_fee_rate": fee_rate_of(pool),
                    "fee_rate": fee_rate_of(pool),
                    "bin_step": int(pool["pool_config"]["bin_step"]),
                    "age_days": (time.time() - pool["created_at"] / 1000) / 86400,
                    "tvl_usd": float(pool["tvl"]),
                    "volume_24h": float(pool["volume"]["24h"]),
                    "turnover": float(pool["volume"]["24h"]) / max(float(pool["tvl"]), 1.0),
                    "_sources": [sort for sort, _ in SORTS],
                }
            )
        selected = pick_diverse(prepared, args.target * 6 // 5, args.seed)
        rng = np.random.default_rng(args.seed)
        rng.shuffle(selected)
        n = len(selected)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        manifest_tokens = []
        for index, pool in enumerate(selected):
            split = "train" if index < n_train else "val" if index < n_train + n_val else "test"
            manifest_tokens.append(
                {
                    "name": str(pool["token_x"]["symbol"]),
                    "pool": pool["address"],
                    "created_at": int(pool["created_at"]),
                    "split": split,
                    "fee_rate_hint": float(pool["fee_rate"]),
                }
            )
        manifest = {
            "meta": {
                "source": "Meteora DLMM API + on-chain BinArray",
                "created_at": time.time(),
                "target": args.target,
                "selected": n,
                "pages_per_sort": args.pages,
                "sorts": [sort for sort, _ in SORTS],
                "window_days": args.window_days,
                "benchmark_excluded": sorted(BENCHMARK_SYMBOLS),
                "note": "fenetres 5 min post-ATH; variantes generees a l'entrainement",
            },
            "tokens": manifest_tokens,
        }
        write_json(manifest_path, manifest)
        print(f"selection: {n} tokens ({n_train} train / {n_val} val / {n - n_train - n_val} test)", flush=True)

    collected = [token for token in manifest["tokens"] if token.get("file") and (args.out / token["file"]).exists()]
    collected_pools = {token["pool"] for token in collected}
    write_status(collected=len(collected), selected=len(manifest["tokens"]), current=None, failed=[])
    failures = []
    for index, entry in enumerate(list(manifest["tokens"])):
        if len(collected) >= args.target:
            break
        address = entry["pool"]
        if address in collected_pools:
            continue
        pool = {
            "address": address,
            "created_at": entry["created_at"],
            "token_x": {"symbol": entry["name"], "decimals": 6},
            "pool_config": {"bin_step": 10, "protocol_fee_pct": 10.0},
            "tvl": 0.0,
            "volume": {"24h": 0.0},
        }
        # Les metadonnees de selection sont dans le manifest; on les recharge si possible.
        # Pour les reprises, on re-fetch le pool complet via l'API.
        try:
            pool = api_get(f"{API}/pools/{address}")
        except Exception:
            pass
        write_status(collected=len(collected), selected=len(manifest["tokens"]), current=entry["name"], failed=failures[-10:])
        print(f"[{len(collected)+1}/{args.target}] {entry['name']} ({address})", flush=True)
        try:
            token, meta, error = collect_one(pool, layout, args.window_days, args.min_bars, args.refresh)
        except Exception as exc:
            traceback.print_exc()
            token, meta, error = None, None, repr(exc)
        if token is None or meta is None:
            print(f"  ignore: {error}", flush=True)
            failures.append({"name": entry["name"], "pool": address, "reason": error})
            entry["error"] = error
            write_json(manifest_path, manifest)
            continue
        meta["split"] = entry["split"]
        write_json(args.out / meta["file"], token)
        entry.update(meta)
        collected.append(entry)
        collected_pools.add(address)
        write_json(manifest_path, manifest)
        write_status(collected=len(collected), selected=len(manifest["tokens"]), current=entry["name"], failed=failures[-10:])
        print(
            f"  ok: {len(meta.get('existing_arrays', []))} arrays | {meta['bins_nonzero']} bins | "
            f"{meta['age_days']:.1f} j | frais {100*meta['fee_rate']:.3f}% | TVL {meta['tvl_usd']:.0f} $",
            flush=True,
        )
    manifest["meta"]["collected"] = len(collected)
    manifest["meta"]["failures"] = len(failures)
    manifest["meta"]["finished_at"] = time.time()
    write_json(manifest_path, manifest)
    splits = defaultdict(int)
    for token in collected:
        splits[token["split"]] += 1
    write_status(
        collected=len(collected),
        selected=len(manifest["tokens"]),
        current=None,
        failed=failures[-20:],
        running=False,
        finished_at=time.time(),
        splits=dict(splits),
    )
    print(f"termine: {len(collected)} tokens collectes | splits {dict(splits)} | {len(failures)} echecs", flush=True)
    print(f"manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
