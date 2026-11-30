"""Paper trading live sur les 10 tokens Meteora les plus volumineux.

- 100 $ fictifs par token (1,19 SOL de trading + 0,20 SOL de gas).
- Decisions toutes les 5 minutes, 12 decisions = 1 heure.
- Bins on-chain au demarrage, prix/volume reels a chaque bougie.
- Le modele est le Grand Generaliste (ou un checkpoint choisi).

Limite importante : les bins sont un snapshot au demarrage ; les frais sont
repartis par bin avec le volume reel de chaque bougie, mais les evenements
add/remove/swap entre deux snapshots ne sont pas streames. Ce n'est donc pas
"exact au swap" : c'est exact au snapshot de depart, approximatif entre.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_top_tokens import (  # noqa: E402
    API,
    SOL_PRICE,
    api_get,
    fetch_bins,
    fetch_ohlcv,
    per_bin_fee_for_bar,
    rebalance_bins,
    top_tokens,
)
from evaluate import load_model  # noqa: E402
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.dlmm.qmath import price_from_id  # noqa: E402
from meteora_lp.env import (  # noqa: E402
    ACTION_TYPES,
    SIDE_FRACTIONS,
    WIDTH_PCTS,
    EnvConfig,
    LPEnv,
    bin_of_price,
)
from meteora_lp.market import MarketPath  # noqa: E402
from meteora_lp.meanfield import PoolLiquidity  # noqa: E402
from meteora_lp.ppo import sample_actions  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402

STATUS = ROOT / "runs" / "live_paper" / "status.json"
HISTORY = ROOT / "runs" / "live_paper" / "history.jsonl"
ACTION_STRS = {0: "keep", 1: "reposition", 2: "withdraw"}


def write_json(path: pathlib.Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload))
    temp.replace(path)


def regular_history(pool: str, now: int) -> list[dict]:
    """Dernieres 289 bougies 5 min, grille reguliere."""
    end = (now // 300) * 300
    start = end - 289 * 300
    raw = fetch_ohlcv(pool, "5m", start, end, refresh=True)
    by_ts = {int(row["timestamp"]): row for row in raw}
    grid = []
    previous = None
    for ts in range(start, end, 300):
        row = by_ts.get(ts)
        if row is None:
            if previous is None:
                continue
            row = {
                "timestamp": ts,
                "open": previous,
                "high": previous,
                "low": previous,
                "close": previous,
                "volume": 0.0,
            }
        else:
            previous = float(row["close"])
        grid.append(row)
    if not grid:
        raise RuntimeError(f"pas d'historique pour {pool}")
    while len(grid) < 289:
        last = dict(grid[0])
        last["open"] = last["high"] = last["low"] = last["close"]
        last["volume"] = 0.0
        grid.insert(0, last)
    return grid[-289:]


def history_features(bars: list[dict], tvl_sol: float, fee_rate: float, bin_step: int, capital_sol: float):
    closes = [float(bar["close"]) for bar in bars]
    volumes = [float(bar["volume"]) for bar in bars]
    alpha_fast = 0.5 ** (1.0 / 6.0)
    alpha_slow = 0.5 ** (1.0 / 48.0)
    var_fast = 0.0
    var_slow = 0.0
    rows = []
    onehot = np.zeros(16, dtype=np.float32)
    offset = 0
    for size, index in zip((3, 5, 5, 3), (0, 0, 0, 0)):
        onehot[offset + index] = 1.0
        offset += size
    for i in range(1, len(bars)):
        ret = math.log(closes[i] / closes[i - 1]) if closes[i - 1] > 0 else 0.0
        var_fast = alpha_fast * var_fast + (1 - alpha_fast) * ret * ret
        var_slow = alpha_slow * var_slow + (1 - alpha_slow) * ret * ret
        vol_fast = math.sqrt(var_fast)
        vol_slow = math.sqrt(var_slow)
        volume_sol = volumes[i] / SOL_PRICE
        flow = math.log1p(volume_sol / max(tvl_sol, 1e-9) * 100.0) / 2.0
        swaps = math.log1p(max(1.0, volumes[i] / 500.0)) / 2.0
        features = [
            abs(ret) * 100.0 / 3.0,
            vol_fast * 100.0 / 3.0,
            vol_slow * 100.0 / 3.0,
            flow,
            swaps,
            fee_rate * 100.0,
            math.log10(100_000) / 3.0 - 1.0,
            bin_step / 100.0,
            math.log10(max(capital_sol, 1e-9)),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.428,
            0.0,
            0.0,
        ]
        rows.append(np.concatenate([np.asarray(features, dtype=np.float32), onehot]))
    return rows, var_fast, var_slow


def make_env(
    token: dict,
    bars: list[dict],
    p0_ui: float,
    real_bins: dict,
    raw_bins: dict,
    existing: tuple[int, ...],
    tvl_sol: float,
    capital_usd: float = 100.0,
    gas_sol: float = 0.2,
) -> LPEnv:
    bin_step = int(token["pool_config"]["bin_step"])
    decimals = int(token["token_x"]["decimals"])
    protocol = float(token["pool_config"].get("protocol_fee_pct") or 10.0)
    cumulative = token.get("cumulative_metrics") or {}
    fee_rate = float(cumulative.get("fees", 0.0)) / max(float(cumulative.get("volume", 0.0)), 1.0)
    if fee_rate <= 0:
        fee_rate = float(token["fees"]["24h"]) / max(float(token["volume"]["24h"]), 1.0)
    n = len(bars)
    log_price = np.zeros(n * 5 + 1)
    volume = np.zeros(n * 5)
    for i, bar in enumerate(bars):
        open_ = float(bar["open"])
        close = float(bar["close"])
        for k, price in enumerate((open_, close, close, close, close)):
            log_price[i * 5 + k + 1] = math.log(price / p0_ui)
        volume[i * 5:(i + 1) * 5] = float(bar["volume"]) / SOL_PRICE
    mean = float(volume.mean()) if volume.mean() > 0 else 1.0
    path = MarketPath(
        log_price=log_price,
        activity=volume / mean,
        sigma=np.zeros(n * 5),
        params={"generator": "live"},
    )
    params = PoolParams(
        bin_step=bin_step,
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
    observed = np.array([float(bar["volume"]) / SOL_PRICE for bar in bars], dtype=np.float64)
    cfg = EnvConfig(
        decisions=len(bars),
        minutes_per_decision=5,
        ctx=64,
        market_path=path,
        pool_params_override=params,
        tvl_sol_fixed=float(tvl_sol),
        turnover_fixed=0.0,
        capital_sol_fixed=max(capital_usd / SOL_PRICE - gas_sol, 0.1),
        p0_sol_fixed=float(p0_ui),
        retail_rate_fixed=0.01,
        priority_micro_fixed=100_000,
        existing_bin_arrays=existing,
        real_bins=real_bins,
        synthetic_bg=False,
        observed_fee_rate=float(fee_rate),
        observed_volume_sol=observed,
        gas_sol=gas_sol,
        token_decimals=decimals,
    )
    return LPEnv(cfg)


def choose_action(model, device, history: list[np.ndarray], chute: bool, max_len: int) -> list[int]:
    sequence = torch.from_numpy(np.stack(history[-max_len:])[None]).to(device)
    with torch.no_grad():
        logits, _ = model(sequence)
        last = [head[:, -1] for head in logits]
        action = [int(value) for value in sample_actions(last)[0].tolist()]
    if action[0] == 1 and not chute:
        action = [0, 0, 0, 0]
    return action


def raw_price_to_ui(raw_price: float, decimals: int) -> float:
    return raw_price / (10 ** (9 - decimals))


def fetch_price(pool: str) -> float | None:
    try:
        request = urllib.request.Request(
            f"{API}/pools/{pool}", headers={"user-agent": "Mozilla/5.0"}
        )
        with urllib.request.urlopen(request, timeout=4) as response:
            data = json.loads(response.read())
        return float(data["current_price"])
    except Exception:
        return None


def ticker_loop(states: list[dict], stop_event: threading.Event, path: pathlib.Path) -> None:
    history = []
    executor = ThreadPoolExecutor(max_workers=min(8, len(states)))
    while not stop_event.is_set():
        started = time.time()
        prices = list(executor.map(fetch_price, [state["pool"] for state in states]))
        now = time.time()
        tokens = []
        for state, fetched in zip(states, prices):
            price = fetched if fetched is not None else float(state.get("last_price", state["p0"]))
            state["last_price"] = price
            env = state["env"]
            position = env.position
            decimals = state["decimals"]
            price_raw = price * (10 ** (9 - decimals))
            if position is not None:
                lower_raw = price_from_id(position.lower_bin_id, state["bin_step"]) / (1 << 64)
                upper_raw = price_from_id(position.upper_bin_id + 1, state["bin_step"]) / (1 << 64)
                lower = raw_price_to_ui(lower_raw, decimals)
                upper = raw_price_to_ui(upper_raw, decimals)
                range_pct = (upper / lower - 1.0) * 100.0 if lower > 0 else 0.0
                bins = position.width
                x, y = position.amounts(env.pool)
            else:
                lower = upper = None
                range_pct = 0.0
                bins = 0
                x = y = 0
            equity_sol = (
                env.wallet_x * price_raw + env.wallet_y + env.gas + env.rent_locked
                + x * price_raw + y
            ) / 1_000_000_000
            hodl_sol = (env.x0 * price_raw + env.y0 + env.gas0) / 1_000_000_000
            equity_usd = equity_sol * SOL_PRICE
            hodl_usd = hodl_sol * SOL_PRICE
            tokens.append(
                {
                    "name": state["token"]["name"],
                    "pool": state["pool"],
                    "price": price,
                    "lower_price": lower,
                    "upper_price": upper,
                    "range_pct": round(range_pct, 4),
                    "bins": bins,
                    "has_position": position is not None,
                    "equity_usd": round(equity_usd, 2),
                    "hodl_usd": round(hodl_usd, 2),
                    "lp_pnl_usd": round(equity_usd - hodl_usd, 2),
                    "fees_usd": round(state["fees_sol"] * SOL_PRICE, 2),
                }
            )
        history.append({"t": now, "tokens": tokens})
        history = history[-30:]
        write_json(path, {"t": now, "tokens": tokens, "history": history})
        stop_event.wait(max(0.2, 2.0 - (time.time() - started)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=ROOT / "models" / "grand_generaliste.pt")
    parser.add_argument("--max-tokens", type=int, default=10)
    parser.add_argument("--only", type=str, default=None)
    parser.add_argument("--hours", type=float, default=1.0)
    parser.add_argument("--debug", action="store_true", help="rejoue les 12 dernieres bougies sans attendre")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "live_paper")
    args = parser.parse_args()

    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    status_path = out / "status.json"
    history_path = out / "history.jsonl"
    layout = IdlLayout(json.loads((ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json").read_text()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    max_len = model.max_len
    cycles = max(1, int(round(args.hours * 12)))
    now = int(time.time())
    boundary = ((now // 300) + 1) * 300
    tokens = top_tokens(args.max_tokens)
    if args.only:
        needle = args.only.lower()
        tokens = [token for token in tokens if needle in token["name"].lower() or needle in token["address"].lower()]
    if not tokens:
        raise SystemExit("aucun token")

    states = []
    for token in tokens:
        pool = token["address"]
        print(f"init {token['name']} {pool}", flush=True)
        bars = regular_history(pool, now)
        if args.debug:
            if len(bars) < cycles + 20:
                print(f"  historique insuffisant pour {token['name']}", flush=True)
                continue
            context_bars = bars[:-cycles]
            live_bars = [dict(bar) for bar in bars[-cycles:]]
            p0 = float(context_bars[-1]["close"])
        else:
            context_bars = bars
            live_bars = [
                {"open": float(bars[-1]["close"]), "high": float(bars[-1]["close"]),
                 "low": float(bars[-1]["close"]), "close": float(bars[-1]["close"]), "volume": 0.0}
                for _ in range(cycles)
            ]
            p0 = float(bars[-1]["close"])
        raw_bins = fetch_bins(pool, layout, refresh=True)
        values = [int(value[2]) >> 64 for value in raw_bins.values() if (int(value[2]) >> 64) > 0]
        if not values:
            print(f"  pas de bins pour {token['name']}, ignore", flush=True)
            continue
        floor_value = int(sum(values) / len(values))
        tvl_sol = sum(values) / 1_000_000_000
        bin_step = int(token["pool_config"]["bin_step"])
        decimals = int(token["token_x"]["decimals"])
        p0_raw = p0 * (10.0 ** (9 - decimals))
        start_bin = math.floor(math.log(p0_raw) / math.log1p(bin_step / 1e4))
        real_bins = rebalance_bins(raw_bins, bin_step, start_bin)
        existing = tuple(sorted({int(key) // 70 for key in raw_bins}))
        protocol = float(token["pool_config"].get("protocol_fee_pct") or 10.0)
        lp_share = max(0.0, 1.0 - protocol / 100.0)
        cumulative = token.get("cumulative_metrics") or {}
        fee_rate = float(cumulative.get("fees", 0.0)) / max(float(cumulative.get("volume", 0.0)), 1.0)
        if fee_rate <= 0:
            fee_rate = float(token["fees"]["24h"]) / max(float(token["volume"]["24h"]), 1.0)
        capital_sol = max(100.0 / SOL_PRICE - 0.2, 0.1)
        hist_rows, hist_var_fast, hist_var_slow = history_features(context_bars, tvl_sol, fee_rate, bin_step, capital_sol)
        env = make_env(token, live_bars, p0, real_bins, raw_bins, existing, tvl_sol)
        env.reset(seed=42)
        env.external_fee_y = 0
        env.vol_fast_var = hist_var_fast
        env.vol_slow_var = hist_var_slow
        env.prev_pool_log = math.log(max(env.pool.price_float(), 1e-18))
        live_reset = env._feats[-1]
        model_history = hist_rows[-288:] + [live_reset]
        closes = [float(bar["close"]) for bar in context_bars]
        states.append(
            {
                "token": token,
                "pool": pool,
                "env": env,
                "raw_bins": raw_bins,
                "liquidity": PoolLiquidity(raw_bins, floor_value=floor_value),
                "bin_step": bin_step,
                "decimals": decimals,
                "fee_rate": fee_rate,
                "lp_share": lp_share,
                "tvl_sol": tvl_sol,
                "model_history": model_history,
                "closes": closes,
                "p0": p0,
                "live_bars": live_bars,
                "fees_sol": 0.0,
                "actions": 0,
                "last_action": "keep",
                "last_bar": None,
                "error": None,
            }
        )

    start = time.time()
    end = start + cycles * 300
    write_json(
        status_path,
        {
            "running": True,
            "mode": "debug" if args.debug else "live",
            "started_at": start,
            "ends_at": end,
            "cycles": cycles,
            "model": str(args.checkpoint),
            "capital_per_token": 100.0,
            "tokens": [],
            "total_equity_usd": 0.0,
            "note": "bins snapshot au demarrage; frais par bin avec volume reel; pas de flux add/remove/swap",
        },
    )

    for state in states:
        env = state["env"]
        chute = False
        if len(state["closes"]) >= 13:
            chute = state["closes"][-1] < state["closes"][-13]
        action = choose_action(model, device, state["model_history"], chute, max_len)
        env.last_action = tuple(action)
        env._apply_action(action[0], action[1], action[2], action[3])
        state["actions"] += 1
        state["last_action"] = ACTION_STRS.get(action[0], "?")
        state["chute"] = chute

    initial_tokens = []
    for state in states:
        env = state["env"]
        info = env.last_info or {}
        equity_usd = float(info.get("equity_sol", 100.0 / SOL_PRICE)) * SOL_PRICE
        hodl_usd = float(info.get("hodl_sol", 100.0 / SOL_PRICE)) * SOL_PRICE
        position = env.position
        initial_tokens.append(
            {
                "name": state["token"]["name"],
                "pool": state["pool"],
                "price": state["p0"],
                "last_action": state["last_action"],
                "chute": bool(state.get("chute", False)),
                "has_position": position is not None,
                "lower": position.lower_bin_id if position else None,
                "upper": position.upper_bin_id if position else None,
                "lower_price": None,
                "upper_price": None,
                "range_pct": 0.0,
                "bins": position.width if position else 0,
                "p0": state["p0"],
                "bin_step": state["bin_step"],
                "decimals": state["decimals"],
                "in_range": bool(info.get("in_range", False)),
                "equity_usd": round(equity_usd, 2),
                "hodl_usd": round(hodl_usd, 2),
                "lp_pnl_usd": round(equity_usd - hodl_usd, 2),
                "vs_hodl_pct": 0.0,
                "fees_usd": 0.0,
                "repositions": 0,
                "actions": state["actions"],
                "error": state["error"],
            }
        )
    write_json(
        status_path,
        {
            "running": True,
            "mode": "debug" if args.debug else "live",
            "started_at": start,
            "ends_at": end,
            "cycles": cycles,
            "cycle": 0,
            "model": str(args.checkpoint),
            "capital_per_token": 100.0,
            "total_equity_usd": round(sum(t["equity_usd"] for t in initial_tokens), 2),
            "total_hodl_usd": round(sum(t["hodl_usd"] for t in initial_tokens), 2),
            "total_lp_pnl_usd": round(sum(t["lp_pnl_usd"] for t in initial_tokens), 2),
            "total_initial_usd": 100.0 * len(states),
            "tokens": initial_tokens,
            "note": "HODL = 50% SOL / 50% token + gas, sans LP. LP vs HODL = equity - HODL. Bins snapshot au demarrage, frais par bin avec volume reel, pas de flux add/remove/swap.",
        },
    )

    stop_event = threading.Event()
    ticker_thread = threading.Thread(
        target=ticker_loop, args=(states, stop_event, out / "ticker.json"), daemon=True
    )
    ticker_thread.start()

    for t in range(cycles):
        bar_start = boundary + t * 300
        bar_end = bar_start + 300
        if not args.debug:
            wait = bar_end + 8 - time.time()
            if wait > 0:
                time.sleep(wait)
        for state in states:
            token = state["token"]
            env = state["env"]
            bar_start_ts = bar_start
            if args.debug:
                bar = state["live_bars"][t]
            else:
                bar = None
                for _ in range(6):
                    try:
                        rows = fetch_ohlcv(state["pool"], "5m", bar_start_ts - 300, bar_end + 120, refresh=True)
                    except Exception:
                        rows = []
                    for row in rows:
                        if int(row["timestamp"]) == bar_start_ts:
                            bar = row
                            break
                    if bar is not None:
                        break
                    time.sleep(5)
                if bar is None:
                    last = state["closes"][-1]
                    bar = {"timestamp": bar_start_ts, "open": last, "high": last, "low": last, "close": last, "volume": 0.0}
                    state["error"] = f"bougie manquante {bar_start_ts}"
            state["last_bar"] = bar
            open_ = float(bar["open"])
            high = float(bar["high"])
            low = float(bar["low"])
            close = float(bar["close"])
            base = t * 5
            for k, price in enumerate((open_, high, low, close, close)):
                env.market.log_price[base + k + 1] = math.log(max(price, 1e-18) / state["p0"])
            env.market.activity[base:base + 5] = 1.0
            if env.cfg.observed_volume_sol is not None:
                env.cfg.observed_volume_sol[t] = float(bar["volume"]) / SOL_PRICE
            try:
                fresh_bins = fetch_bins(state["pool"], layout, refresh=True)
                if fresh_bins:
                    fresh_values = [int(value[2]) >> 64 for value in fresh_bins.values() if (int(value[2]) >> 64) > 0]
                    if fresh_values:
                        state["raw_bins"] = fresh_bins
                        state["liquidity"] = PoolLiquidity(
                            fresh_bins, floor_value=int(sum(fresh_values) / len(fresh_values))
                        )
            except Exception:
                pass
            volume_sol, swaps = env._simulate_interval()
            fee = per_bin_fee_for_bar(
                env,
                state["liquidity"],
                bar,
                state["bin_step"],
                state["decimals"],
                state["fee_rate"],
                state["lp_share"],
                order="high_first",
                supply_override={key: int(value[2]) for key, value in state["raw_bins"].items()},
            )
            if fee:
                env.wallet_y += fee
                env.external_fee_y += fee
                state["fees_sol"] += fee / 1_000_000_000
            env.decision += 1
            flow_sol = float(bar["volume"]) / SOL_PRICE
            flow_swaps = max(1, int(float(bar["volume"]) / 500.0))
            env._feats.append(env._measure(volume_sol, swaps, flow_sol, flow_swaps))
            state["model_history"].append(env._feats[-1])
            state["closes"].append(close)
            state["last_bar"] = bar
            info = env.last_info
            chute = state["closes"][-1] < state["closes"][-13] if len(state["closes"]) >= 13 else False
            state["chute"] = chute
            if t + 1 < cycles:
                action = choose_action(model, device, state["model_history"], chute, max_len)
                env.last_action = tuple(action)
                env._apply_action(action[0], action[1], action[2], action[3])
                state["actions"] += 1
                state["last_action"] = ACTION_STRS.get(action[0], "?")

        payload_tokens = []
        total = 0.0
        total_hodl = 0.0
        for state in states:
            env = state["env"]
            info = env.last_info or {}
            equity_sol = float(info.get("equity_sol", env.snapshot[0] / 1_000_000_000 if env.snapshot else 0.0))
            equity_usd = equity_sol * SOL_PRICE
            hodl_sol = float(info.get("hodl_sol", env.h0 / 1_000_000_000))
            hodl_usd = hodl_sol * SOL_PRICE
            total += equity_usd
            total_hodl += hodl_usd
            position = env.position
            payload_tokens.append(
                {
                    "name": state["token"]["name"],
                    "pool": state["pool"],
                    "price": float(state["last_bar"]["close"]) if state["last_bar"] else state["p0"],
                    "last_action": state["last_action"],
                    "chute": bool(state.get("chute", False)),
                    "has_position": position is not None,
                    "lower": position.lower_bin_id if position else None,
                    "upper": position.upper_bin_id if position else None,
                    "lower_price": None,
                    "upper_price": None,
                    "range_pct": 0.0,
                    "bins": position.width if position else 0,
                    "p0": state["p0"],
                    "bin_step": state["bin_step"],
                    "decimals": state["decimals"],
                    "in_range": bool(info.get("in_range", False)),
                    "equity_usd": round(equity_usd, 2),
                    "hodl_usd": round(hodl_usd, 2),
                    "lp_pnl_usd": round(equity_usd - hodl_usd, 2),
                    "vs_hodl_pct": round(100.0 * float(info.get("D", 0.0)), 2),
                    "fees_usd": round(state["fees_sol"] * SOL_PRICE, 2),
                    "repositions": int(env.repositions),
                    "actions": state["actions"],
                    "error": state["error"],
                }
            )
        payload = {
            "running": t + 1 < cycles,
            "mode": "debug" if args.debug else "live",
            "started_at": start,
            "ends_at": end,
            "cycles": cycles,
            "cycle": t + 1,
            "model": str(args.checkpoint),
            "capital_per_token": 100.0,
            "total_equity_usd": round(total, 2),
            "total_hodl_usd": round(total_hodl, 2),
            "total_lp_pnl_usd": round(total - total_hodl, 2),
            "total_initial_usd": 100.0 * len(states),
            "tokens": payload_tokens,
            "note": "HODL = 50%% SOL / 50%% token + gas, sans LP. LP vs HODL = equity - HODL. Bins snapshot au demarrage, frais par bin avec volume reel, pas de flux add/remove/swap.",
        }
        write_json(status_path, payload)
        with history_path.open("a") as handle:
            handle.write(json.dumps({"t": time.time(), **payload}) + "\n")
        print(json.dumps({"cycle": t + 1, "total": payload["total_equity_usd"], "tokens": [(x["name"], x["equity_usd"]) for x in payload_tokens]}), flush=True)

    stop_event.set()
    print("paper live termine", flush=True)


if __name__ == "__main__":
    main()
