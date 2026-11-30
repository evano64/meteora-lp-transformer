"""Benchmark des 10 tokens SOL les plus volumineux sur Meteora (DLMM).

Contraintes demandees :
  - l'agent demarre **apres l'ATH** du token : aucune donnee anterieure n'entre
    dans ses observations ;
  - il ne peut **ouvrir ou repositionner que sur une chute** : rendement 1 h
    negatif (ou prix sous le close de l'ATH pour les 12 premieres bougies) ;
  - le retrait reste toujours autorise ;
  - 100 $ fictifs par token, sur les 7 jours qui suivent l'ATH (ou moins si le
    token est plus recent).

Modele de frais "champ moyen" (voir scripts/replay_meanfield.py) :
  part_agent = valeur_position / (valeur_liquidite_on-chain_dans_le_range + valeur_position)
  frais      = volume_reel_de_la_bougie x taux_de_frais_reel x part_LP
               x part_agent x fraction_de_la_bougie_dans_le_range

La valeur de liquidite on-chain vient du snapshot actuel des BinArray. Les bins
absents du snapshot recoivent une valeur plancher egale a la valeur moyenne d'un
bin du pool : c'est une hypothese conservatrice (les autres LP auraient occupe
ces bins).

Usage :
    python scripts/benchmark_top_tokens.py --checkpoint runs/lp_v4/latest.pt --seeds 3
    python scripts/benchmark_top_tokens.py --checkpoint runs/lp_v4/latest.pt --only GTA6 --seeds 1
"""

from __future__ import annotations

import argparse
import base64
import bisect
import json
import math
import pathlib
import sys
import time
import traceback
import urllib.parse
import urllib.request

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_model  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.dlmm.qmath import price_from_id  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv, bin_of_price  # noqa: E402
from meteora_lp.ppo import sample_actions  # noqa: E402
from replay_real_chart import max_drawdown  # noqa: E402
from replay_meanfield import PoolLiquidity  # noqa: E402
from validate_onchain import BIN_ARRAY_ACCOUNT_SIZE, PROGRAM_ID, IdlLayout, rpc  # noqa: E402

API = "https://dlmm.datapi.meteora.ag"
SOL_MINT = "So11111111111111111111111111111111111111112"
SOL_PRICE = 71.9
BARS_PER_DAY = 288
WINDOW_DAYS = 7
MIN_BARS = 72
LP_SHARE_DEFAULT = 0.9
CACHE = ROOT / "runs"
IDL_PATH = ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json"

CHUNK_SECONDS = {"5m": 6 * 3600, "1h": 4 * 86400, "24h": 90 * 86400}
TF_SECONDS = {"5m": 300, "1h": 3600, "24h": 86400}


def api_get(url: str):
    request = urllib.request.Request(url, headers={"user-agent": "Mozilla/5.0"})
    return json.loads(urllib.request.urlopen(request, timeout=120).read())


def _cache_path(name: str) -> pathlib.Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    return CACHE / name


def fetch_ohlcv(pool: str, timeframe: str, start: int, end: int, refresh: bool = False) -> list[dict]:
    """OHLCV sur [start, end], decoupe en tranches acceptees par l'API (max ~100 bougies)."""
    start, end = int(start), int(end)
    now = int(time.time())
    end = min(end, now)
    if end <= start:
        return []
    cache = _cache_path(f"bench_{timeframe}_{pool}_{start}_{end}.json")
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    rows: list[dict] = []
    cursor = start
    chunk = CHUNK_SECONDS[timeframe]
    while cursor < end:
        chunk_end = min(cursor + chunk, end)
        try:
            data = api_get(
                f"{API}/pools/{pool}/ohlcv?timeframe={timeframe}"
                f"&start_time={cursor}&end_time={chunk_end}"
            )["data"]
        except Exception:
            if chunk > TF_SECONDS[timeframe] * 10:
                chunk //= 2
                continue
            break
        for row in data:
            ts = int(row["timestamp"])
            if start <= ts <= end and ts <= now and (not rows or ts > rows[-1]["timestamp"]):
                rows.append(row)
        if not data:
            cursor = chunk_end + TF_SECONDS[timeframe]
            time.sleep(0.03)
            continue
        last = max(int(row["timestamp"]) for row in data)
        cursor = last + TF_SECONDS[timeframe] if last >= cursor else chunk_end + TF_SECONDS[timeframe]
        time.sleep(0.03)
    cache.write_text(json.dumps(rows))
    return rows


def top_tokens(count: int = 10) -> list[dict]:
    params = {
        "page": 1,
        "page_size": 100,
        "sort_by": "volume_24h:desc",
        "filter_by": f"is_blacklisted=false && token_y={SOL_MINT}",
    }
    pools = api_get(f"{API}/pools?{urllib.parse.urlencode(params)}")["data"]
    now = time.time()
    by_token: dict[str, dict] = {}
    for pool in pools:
        age_days = (now - pool["created_at"] / 1000) / 86400
        if age_days < 5 or pool["tvl"] < 10_000:
            continue
        token = pool["token_x"]["address"]
        current = by_token.get(token)
        if current is None or pool["volume"]["24h"] > current["volume"]["24h"]:
            by_token[token] = pool
    ranked = sorted(by_token.values(), key=lambda p: -p["volume"]["24h"])
    return ranked[:count]


def find_ath(pool: str, created_at_ms: int, refresh: bool) -> dict | None:
    """ATH global : lancement (5 min) puis 24 h -> heure -> bougie 5 min."""
    now = int(time.time())
    created = int(created_at_ms) // 1000
    launch = fetch_ohlcv(pool, "5m", created, min(now, created + 24 * 3600), refresh)
    launch_best = max(launch, key=lambda row: float(row["high"])) if launch else None
    daily = fetch_ohlcv(pool, "24h", created, now, refresh)
    if daily:
        day = max(daily, key=lambda row: float(row["high"]))
        if launch_best is None or float(day["high"]) > float(launch_best["high"]):
            day_ts = int(day["timestamp"])
            hourly = fetch_ohlcv(pool, "1h", day_ts, min(now, day_ts + 24 * 3600), refresh)
            if hourly:
                hour = max(hourly, key=lambda row: float(row["high"]))
                hour_ts = int(hour["timestamp"])
                bars = fetch_ohlcv(pool, "5m", hour_ts, min(now, hour_ts + 3600), refresh)
                if bars:
                    best = max(bars, key=lambda row: float(row["high"]))
                    if launch_best is None or float(best["high"]) > float(launch_best["high"]):
                        return best
    return launch_best


def regularize_window(
    raw: list[dict],
    ath_ts: int,
    end_ts: int,
    ath_close: float,
    window_days: int = WINDOW_DAYS,
) -> tuple[list[dict], float]:
    """Grille 5 min sans trou ; les bougies manquantes sont plates et sans volume."""
    end_ts = min(int(end_ts), ath_ts + 300 + window_days * BARS_PER_DAY * 300)
    n_slots = min(window_days * BARS_PER_DAY, max(0, (end_ts - (ath_ts + 300)) // 300 + 1))
    by_ts = {int(row["timestamp"]): row for row in raw}
    grid: list[dict] = []
    previous = float(ath_close)
    present = 0
    for index in range(n_slots):
        ts = ath_ts + 300 + index * 300
        row = by_ts.get(ts)
        if row is None:
            row = {
                "timestamp": ts,
                "open": previous,
                "high": previous,
                "low": previous,
                "close": previous,
                "volume": 0.0,
                "timestamp_str": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(ts)),
                "filled": True,
            }
        else:
            previous = float(row["close"])
            present += 1
        grid.append(row)
    fill_pct = 100.0 * present / n_slots if n_slots else 0.0
    return grid, fill_pct


def path_from(window: list[dict], p0: float) -> dict:
    """Chemin close-only : open -> close, puis plat jusqu'a la fin de la bougie."""
    n = len(window)
    log_price = np.zeros(n * 5 + 1)
    volume = np.zeros(n * 5)
    for i, row in enumerate(window):
        open_, close = float(row["open"]), float(row["close"])
        for k, price in enumerate((open_, close, close, close, close)):
            log_price[i * 5 + k + 1] = math.log(price / p0)
        volume[i * 5:(i + 1) * 5] = float(row["volume"]) / SOL_PRICE
    mean = float(volume.mean()) if volume.size and volume.mean() > 0 else 1.0
    activity = volume / mean
    return {
        "log_price": log_price,
        "activity": activity,
        "sigma": np.zeros(n * 5),
        "params": {
            "daily_sd": 0.0,
            "vol_sd": 0.0,
            "jump_comp": 0.0,
            "mirrored": False,
            "mean_reverting": False,
            "generator": "real_chart",
        },
    }


class Path:
    def __init__(self, data: dict) -> None:
        self.log_price = data["log_price"]
        self.activity = data["activity"]
        self.sigma = data["sigma"]
        self.params = data["params"]


def chute_flags(window: list[dict], ath_close: float) -> list[bool]:
    """Drapeau causal : a la decision t, on ne connait que les closes <= t-1."""
    closes = [float(row["close"]) for row in window]
    flags = [False] * len(closes)
    for t in range(1, len(closes)):
        if t <= 12:
            flags[t] = closes[t - 1] < ath_close
        else:
            flags[t] = closes[t - 1] < closes[t - 13]
    return flags


def rebalance_bins(raw_bins: dict, bin_step: int, start_bin: int) -> dict:
    """Reconstruit les bins on-chain au prix de depart (valeur = supply >> 64)."""
    real = {}
    for key, (amount_x, amount_y, supply) in raw_bins.items():
        bin_id = int(key)
        value = int(supply) >> 64
        if value <= 0:
            continue
        try:
            price = price_from_id(bin_id, bin_step)
        except Exception:
            continue
        if price <= 0:
            continue
        if bin_id < start_bin:
            real[key] = (0, value, int(supply))
        elif bin_id > start_bin:
            real[key] = (((value << 64) // price), 0, int(supply))
        else:
            dy = value // 2
            real[key] = ((((value - dy) << 64) // price), dy, int(supply))
    return real


def fetch_bins(pool: str, layout: IdlLayout, refresh: bool = False) -> dict:
    cache = _cache_path(f"bench_bins_{pool}.json")
    if cache.exists() and not refresh:
        return json.loads(cache.read_text())
    offset = 8 + layout.relative_offset("BinArray", "lb_pair")
    response = None
    for attempt in range(4):
        try:
            response = rpc(
                "getProgramAccounts",
                [
                    PROGRAM_ID,
                    {
                        "encoding": "base64",
                        "filters": [
                            {"dataSize": BIN_ARRAY_ACCOUNT_SIZE},
                            {"memcmp": {"offset": offset, "bytes": pool}},
                        ],
                    },
                ],
            )
            if "result" in response:
                break
        except Exception:
            response = None
        time.sleep(2.0 * (attempt + 1))
    if response is None or "result" not in response:
        raise RuntimeError(f"getProgramAccounts a echoue pour {pool}: {response}")
    bins = {}
    for entry in response["result"]:
        array = layout.decode_struct("BinArray", base64.b64decode(entry["account"]["data"][0]), 8)
        for i, bin_ in enumerate(array["bins"]):
            supply = int(bin_["liquidity_supply"])
            if supply:
                bins[str(array["index"] * 70 + i)] = [
                    int(bin_["amount_x"]),
                    int(bin_["amount_y"]),
                    supply,
                ]
    cache.write_text(json.dumps(bins))
    return bins


def make_env(
    window: list[dict],
    p0_ui: float,
    real_bins: dict,
    bin_step: int,
    fee_rate: float,
    tvl_sol: float,
    observed_volume_sol: np.ndarray,
    existing_arrays: tuple[int, ...],
    token_decimals: int,
) -> LPEnv:
    path = Path(path_from(window, p0_ui))
    params = PoolParams(
        bin_step=int(bin_step),
        base_factor=10000,
        filter_period=30,
        decay_period=600,
        reduction_factor=5000,
        variable_fee_control=20000,
        max_volatility_accumulator=350000,
        protocol_share=1000,
        collect_fee_mode=0,
        fee_scale=1e-9,
    )
    cfg = EnvConfig(
        decisions=len(window),
        minutes_per_decision=5,
        ctx=64,
        market_path=path,
        pool_params_override=params,
        tvl_sol_fixed=float(tvl_sol),
        turnover_fixed=0.0,
        capital_sol_fixed=max(100.0 / SOL_PRICE - 0.2, 0.1),
        p0_sol_fixed=float(p0_ui),
        retail_rate_fixed=0.01,
        priority_micro_fixed=100_000,
        existing_bin_arrays=existing_arrays,
        real_bins=real_bins,
        synthetic_bg=False,
        observed_fee_rate=float(fee_rate),
        observed_volume_sol=observed_volume_sol,
        gas_sol=0.2,
        token_decimals=int(token_decimals),
    )
    return LPEnv(cfg)


def position_price_bounds(env: LPEnv, bin_step: int) -> tuple[float, float] | None:
    position = env.position
    if position is None:
        return None
    low = price_from_id(position.lower_bin_id, bin_step) / (1 << 64)
    try:
        high = price_from_id(position.upper_bin_id + 1, bin_step) / (1 << 64)
    except Exception:
        high = float("inf")
    return low, high


def per_bin_fee_for_bar(
    env: LPEnv,
    liquidity: PoolLiquidity,
    bar: dict,
    bin_step: int,
    token_decimals: int,
    fee_rate: float,
    lp_share: float,
    order: str = "high_first",
    supply_override: dict | None = None,
) -> int:
    """Frais par bin : repartit le volume de la bougie sur les bins traverses.

    Contrairement au mode "range", on utilise la part reelle de l'agent dans
    chaque bin (shares / total shares) et on ajoute un plancher de shares aux
    bins ou l'agent est seul. Le snapshot de liquidite reste statique.
    """
    position = env.position
    if position is None:
        return 0
    raw_factor = 10.0 ** (9 - token_decimals)
    open_ = float(bar["open"]) * raw_factor
    high = float(bar["high"]) * raw_factor
    low = float(bar["low"]) * raw_factor
    close = float(bar["close"]) * raw_factor
    if min(open_, high, low, close) <= 0:
        return 0
    points = (open_, high, low, close) if order == "high_first" else (open_, low, high, close)
    segments = []
    total_move = 0.0
    for p1, p2 in zip(points[:-1], points[1:]):
        if p1 <= 0 or p2 <= 0:
            continue
        move = abs(math.log(p2 / p1))
        if move <= 1e-12:
            continue
        b1 = bin_of_price(p1, bin_step)
        b2 = bin_of_price(p2, bin_step)
        segments.append((move, min(b1, b2), max(b1, b2)))
        total_move += move
    if total_move <= 0:
        b = bin_of_price(close, bin_step)
        segments = [(1.0, b, b)]
        total_move = 1.0
    volume_sol = float(bar["volume"]) / SOL_PRICE
    floor_shares = int(liquidity.floor_value) << 64
    lower = position.lower_bin_id
    upper = position.upper_bin_id
    fee_sol = 0.0
    for move, lo, hi in segments:
        volume_segment = volume_sol * (move / total_move)
        n_bins = hi - lo + 1
        volume_bin = volume_segment / n_bins
        for bin_id in range(max(lo, lower), min(hi, upper) + 1):
            shares = position.shares[bin_id - lower]
            if shares <= 0:
                continue
            if supply_override is not None and str(bin_id) in supply_override:
                supply = int(supply_override[str(bin_id)])
            else:
                bin_state = env.pool.bin(bin_id)
                supply = int(bin_state.liquidity_supply)
            if supply <= 0:
                denom = shares + floor_shares
            elif supply <= shares:
                denom = shares + floor_shares
            else:
                denom = supply
            share = shares / max(denom, 1)
            fee_sol += volume_bin * fee_rate * lp_share * share
    return int(fee_sol * 1_000_000_000)


def fee_for_bar(
    env: LPEnv,
    liquidity: PoolLiquidity,
    bar: dict,
    bin_step: int,
    token_decimals: int,
    fee_rate: float,
    lp_share: float,
) -> int:
    """Frais reels de la bougie attribues a l'agent (modele champ moyen)."""
    position = env.position
    if position is None:
        return 0
    bounds = position_price_bounds(env, bin_step)
    if bounds is None:
        return 0
    raw_factor = 10.0 ** (9 - token_decimals)
    low, high = float(bar["low"]) * raw_factor, float(bar["high"]) * raw_factor
    close = float(bar["close"]) * raw_factor
    if high <= 0 or close <= 0:
        return 0
    if high - low <= 1e-18:
        overlap = 1.0 if bounds[0] <= close <= bounds[1] else 0.0
    else:
        overlap = max(0.0, min(high, bounds[1]) - max(low, bounds[0])) / (high - low)
        overlap = min(1.0, overlap)
    if overlap <= 0:
        return 0
    x, y = position.amounts(env.pool)
    agent_value = x * close + y
    if agent_value <= 0:
        return 0
    real_value = liquidity.range_value(position.lower_bin_id, position.upper_bin_id)
    share = agent_value / (real_value + agent_value)
    fee_sol = (float(bar["volume"]) / SOL_PRICE) * fee_rate * lp_share * share * overlap
    return int(fee_sol * 1_000_000_000)


def run_token(
    env: LPEnv,
    model,
    device: torch.device,
    name: str,
    policy,
    seed: int,
    liquidity: PoolLiquidity,
    window: list[dict],
    flags: list[bool],
    fee_rate: float,
    lp_share: float,
    bin_step: int,
    token_decimals: int,
    max_len: int,
    fixed_width: int,
    fee_mode: str = "range",
    fee_order: str = "high_first",
) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7919)
    observation = env.reset(seed=seed)
    env.external_fee_y = 0
    history = [observation[-1]]
    done = False
    t = 0
    info = env.last_info
    fees_sol = 0.0
    equities = []
    in_range = []
    while not done:
        if name == "transformer":
            sequence = torch.from_numpy(np.stack(history[-max_len:])[None]).to(device)
            with torch.no_grad():
                logits, _ = model(sequence)
                last = [head[:, -1] for head in logits]
                action = [int(value) for value in sample_actions(last)[0].tolist()]
        elif name == "fixed_range_20pct":
            action = [baselines.REPOSITION, fixed_width, baselines.MID_SIDE, baselines.SPOT] if (
                not info["has_position"] and flags[t]
            ) else [0, 0, 0, 0]
        else:
            action = policy.act(info, t, rng)
        if action[0] == baselines.REPOSITION and not flags[t]:
            action = [0, 0, 0, 0]
        observation, _, done, info = env.step(action)
        history.append(observation[-1])
        if fee_mode == "perbin":
            fee = per_bin_fee_for_bar(env, liquidity, window[t], bin_step, token_decimals, fee_rate, lp_share, fee_order)
        else:
            fee = fee_for_bar(env, liquidity, window[t], bin_step, token_decimals, fee_rate, lp_share)
        if fee:
            env.wallet_y += fee
            env.external_fee_y += fee
            fees_sol += fee / 1_000_000_000
        in_range.append(info["in_range"])
        equities.append(info["equity_sol"] + fee / 1_000_000_000)
        t += 1
    p_final = env._p_ext_raw(env.decision * 5)
    x, y = env.position.amounts(env.pool) if env.position is not None else (0, 0)
    equity = env.wallet_x * p_final + env.wallet_y + env.gas + env.rent_locked + x * p_final + y
    hodl = env.x0 * p_final + env.y0 + env.gas0
    return {
        "final_abs": float(equity / env.h0 - 1.0),
        "excess_vs_hodl": float((equity - hodl) / env.h0),
        "fees_sol": float(fees_sol),
        "repositions": int(env.repositions),
        "in_range_pct": float(np.mean(in_range)) if in_range else 0.0,
        "max_drawdown_pct": float(max_drawdown(equities)),
        "equity_sol": float(equity / 1_000_000_000),
        "hodl_sol": float(hodl / 1_000_000_000),
    }


def summarize(results: list[dict]) -> dict:
    final = np.array([100.0 * (1.0 + r["final_abs"]) for r in results])
    absolute = np.array([r["final_abs"] for r in results])
    excess = np.array([r["excess_vs_hodl"] for r in results])
    return {
        "final_usd_median": round(float(np.median(final)), 2),
        "final_usd_mean": round(float(final.mean()), 2),
        "final_usd_min": round(float(final.min()), 2),
        "final_usd_max": round(float(final.max()), 2),
        "hodl_usd_mean": round(float(SOL_PRICE * np.mean([r["hodl_sol"] for r in results])), 2),
        "pnl_pct_median": round(float(100.0 * np.median(absolute)), 2),
        "fees_usd_mean": round(float(SOL_PRICE * np.mean([r["fees_sol"] for r in results])), 2),
        "repositions_mean": round(float(np.mean([r["repositions"] for r in results])), 1),
        "in_range_pct_mean": round(float(100.0 * np.mean([r["in_range_pct"] for r in results])), 1),
        "max_drawdown_pct_mean": round(float(np.mean([r["max_drawdown_pct"] for r in results])), 1),
        "pct_profitable": round(float(100.0 * np.mean(absolute > 0)), 1),
        "pct_beats_hodl": round(float(100.0 * np.mean(excess > 0)), 1),
    }


def process_token(
    token: dict,
    model,
    device: torch.device,
    layout: IdlLayout,
    seeds: range,
    fixed_width: int,
    refresh: bool,
    fee_mode: str = "range",
    fee_order: str = "high_first",
) -> dict:
    pool = token["address"]
    name = token["name"]
    print(f"=== {name} ({pool}) volume24h {token['volume']['24h']:.0f} $", flush=True)
    ath = find_ath(pool, token["created_at"], refresh)
    if ath is None:
        return {"name": name, "pool": pool, "skipped": "pas d'ATH"}
    ath_ts = int(ath["timestamp"])
    ath_close = float(ath["close"])
    now = int(time.time())
    end_ts = min(now, ath_ts + 300 + WINDOW_DAYS * BARS_PER_DAY * 300)
    raw = fetch_ohlcv(pool, "5m", ath_ts + 300, end_ts, refresh)
    window, fill_pct = regularize_window(raw, ath_ts, end_ts, ath_close)
    if len(window) < MIN_BARS:
        return {
            "name": name,
            "pool": pool,
            "skipped": f"fenetre post-ATH trop courte ({len(window)} bougies)",
            "ath_timestamp": ath_ts,
        }
    raw_bins = fetch_bins(pool, layout, refresh)
    if not raw_bins:
        return {"name": name, "pool": pool, "skipped": "pas de bins"}
    bin_step = int(token["pool_config"]["bin_step"])
    token_decimals = int(token["token_x"]["decimals"])
    protocol_pct = float(token["pool_config"].get("protocol_fee_pct") or 10.0)
    lp_share = max(0.0, 1.0 - protocol_pct / 100.0)
    cumulative = token.get("cumulative_metrics") or {}
    fee_rate = float(cumulative.get("fees", 0.0)) / max(float(cumulative.get("volume", 0.0)), 1.0)
    if fee_rate <= 0:
        fee_rate = float(token["fees"]["24h"]) / max(float(token["volume"]["24h"]), 1.0)
    values = [int(value[2]) >> 64 for value in raw_bins.values() if (int(value[2]) >> 64) > 0]
    total_value = sum(values)
    if total_value <= 0:
        return {"name": name, "pool": pool, "skipped": "liquidite nulle"}
    floor_value = int(total_value / len(values))
    tvl_sol = total_value / 1_000_000_000
    p0_raw = ath_close * (10.0 ** (9 - token_decimals))
    start_bin = math.floor(math.log(p0_raw) / math.log1p(bin_step / 1e4))
    real_bins = rebalance_bins(raw_bins, bin_step, start_bin)
    if not real_bins:
        return {"name": name, "pool": pool, "skipped": "bins non reconstruits"}
    existing_arrays = tuple(sorted({int(key) // 70 for key in raw_bins}))
    liquidity = PoolLiquidity(raw_bins, floor_value=floor_value)
    flags = chute_flags(window, ath_close)
    observed_volume_sol = np.array([float(row["volume"]) / SOL_PRICE for row in window], dtype=np.float64)
    env = make_env(
        window, ath_close, real_bins, bin_step, fee_rate, tvl_sol,
        observed_volume_sol, existing_arrays, token_decimals,
    )
    first_close = float(window[0]["close"])
    last_close = float(window[-1]["close"])
    result = {
        "name": name,
        "pool": pool,
        "volume_24h_usd": round(float(token["volume"]["24h"]), 2),
        "tvl_usd": round(float(token["tvl"]), 2),
        "age_days": round((time.time() - token["created_at"] / 1000) / 86400, 2),
        "ath_timestamp": ath_ts,
        "ath_timestamp_str": ath.get("timestamp_str"),
        "ath_high": float(ath["high"]),
        "ath_close": ath_close,
        "window_start": int(window[0]["timestamp"]),
        "window_end": int(window[-1]["timestamp"]),
        "bars": len(window),
        "days": round(len(window) / BARS_PER_DAY, 2),
        "fill_pct": round(fill_pct, 2),
        "first_close": first_close,
        "last_close": last_close,
        "drop_pct": round(100.0 * (last_close / ath_close - 1.0), 2),
        "chute_pct": round(100.0 * float(np.mean(flags)), 1),
        "bin_step": bin_step,
        "token_decimals": token_decimals,
        "protocol_fee_pct": protocol_pct,
        "lp_share": round(lp_share, 3),
        "fee_rate": round(fee_rate, 6),
        "tvl_sol": round(tvl_sol, 1),
        "floor_value_sol": round(floor_value / 1_000_000_000, 4),
        "bins_nonzero": len(values),
        "bins_loaded": len(real_bins),
    }
    policies = {
        "fixed_range_20pct": None,
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    for pname, policy in policies.items():
        results = [
            run_token(
                env, model, device, pname, policy, seed, liquidity, window, flags,
                fee_rate, lp_share, bin_step, token_decimals, model.max_len, fixed_width,
                fee_mode, fee_order,
            )
            for seed in seeds
        ]
        result[pname] = summarize(results)
    results = [
        run_token(
            env, model, device, "transformer", None, seed, liquidity, window, flags,
            fee_rate, lp_share, bin_step, token_decimals, model.max_len, fixed_width,
            fee_mode, fee_order,
        )
        for seed in seeds
    ]
    result["transformer"] = summarize(results)
    print(
        f"  ATH {ath_close:.6e} -> {last_close:.6e} ({result['drop_pct']}%) | "
        f"chute {result['chute_pct']}% | {result['days']} j | remplissage {result['fill_pct']}%",
        flush=True,
    )
    print(
        f"  transformer {result['transformer']['final_usd_median']:.0f} $ | "
        f"fixed {result['fixed_range_20pct']['final_usd_median']:.0f} $ | "
        f"random {result['random']['final_usd_median']:.0f} $ | "
        f"HODL {result['transformer']['hodl_usd_mean']:.2f} $",
        flush=True,
    )
    return result


def aggregate(tokens: list[dict]) -> dict:
    complete = [token for token in tokens if "transformer" in token]
    if not complete:
        return {}
    keys = ["transformer", "fixed_range_20pct", "periodic_1h", "out_of_range_rebalance", "random"]
    result = {}
    for key in keys:
        finals = [token[key]["final_usd_median"] for token in complete]
        result[key] = {
            "median_token_final_usd": round(float(np.median(finals)), 2),
            "mean_token_final_usd": round(float(np.mean(finals)), 2),
            "pct_tokens_profitable": round(float(100.0 * np.mean(np.array(finals) > 100.0)), 1),
            "median_fees_usd": round(float(np.median([token[key]["fees_usd_mean"] for token in complete])), 2),
            "median_repositions": round(float(np.median([token[key]["repositions_mean"] for token in complete])), 1),
            "median_in_range_pct": round(float(np.median([token[key]["in_range_pct_mean"] for token in complete])), 1),
            "median_drawdown_pct": round(float(np.median([token[key]["max_drawdown_pct_mean"] for token in complete])), 1),
        }
    transformer = result["transformer"]["median_token_final_usd"]
    for key in keys[1:]:
        result["transformer"][f"wins_vs_{key}"] = int(
            sum(token["transformer"]["final_usd_median"] > token[key]["final_usd_median"] for token in complete)
        )
    result["transformer"]["median_final_vs_all"] = transformer
    result["tokens_complete"] = len(complete)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--seed0", type=int, default=50_000)
    parser.add_argument("--max-tokens", type=int, default=10)
    parser.add_argument("--only", type=str, default=None, help="filtre sur le nom ou l'adresse du pool")
    parser.add_argument("--select", type=str, default=None, help="liste de noms separes par des virgules (benchmark fixe)")
    parser.add_argument("--refresh", action="store_true", help="ignore les caches OHLCV/bins")
    parser.add_argument("--fee-mode", choices=("range", "perbin"), default="range", help="mode de frais")
    parser.add_argument("--fee-order", choices=("high_first", "low_first"), default="high_first")
    parser.add_argument("--out", type=pathlib.Path, default=CACHE / "bench_top_tokens.json")
    args = parser.parse_args()

    layout = IdlLayout(json.loads(IDL_PATH.read_text()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    fixed_width = baselines.nearest_width(0.20)
    tokens = top_tokens(args.max_tokens)
    if args.select:
        names = [name.strip() for name in args.select.split(",") if name.strip()]
        by_name = {token["name"]: token for token in tokens}
        previous_path = CACHE / "bench_top_tokens_v5hard_fixed.json"
        previous = {}
        if previous_path.exists():
            previous = {row["name"]: row for row in json.loads(previous_path.read_text())["tokens"]}
        selected = []
        for name in names:
            token = by_name.get(name)
            if token is None and name in previous:
                try:
                    token = api_get(f"{API}/pools/{previous[name]['pool']}")
                except Exception as error:
                    print(f"impossible de recuperer {name}: {error}", flush=True)
                    token = None
            if token is not None:
                selected.append(token)
        tokens = selected
        print(f"benchmark fixe: {len(tokens)} tokens", flush=True)
    if args.only:
        needle = args.only.lower()
        tokens = [token for token in tokens if needle in token["name"].lower() or needle in token["address"].lower()]
    selection = [
        {
            "name": token["name"],
            "pool": token["address"],
            "volume_24h_usd": round(float(token["volume"]["24h"]), 2),
            "tvl_usd": round(float(token["tvl"]), 2),
        }
        for token in tokens
    ]
    report = {"selection": selection, "tokens": [], "aggregate": {}}
    seeds = range(args.seed0, args.seed0 + args.seeds)
    for token in tokens:
        try:
            report["tokens"].append(process_token(token, model, device, layout, seeds, fixed_width, args.refresh, args.fee_mode, args.fee_order))
        except Exception as error:
            traceback.print_exc()
            report["tokens"].append({"name": token["name"], "pool": token["address"], "skipped": f"erreur: {error}"})
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))
    report["aggregate"] = aggregate(report["tokens"])
    args.out.write_text(json.dumps(report, indent=2))
    print(json.dumps(report["aggregate"], indent=2), flush=True)


if __name__ == "__main__":
    main()
