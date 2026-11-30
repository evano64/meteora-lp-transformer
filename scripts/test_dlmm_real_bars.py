#!/usr/bin/env python3
"""Test du moteur DLMM sur les bars 5 min reelles du dataset global.

Construit un MarketPath depuis 288 bars (24 h), injecte le chemin reel dans
LPEnv, ouvre une position v2 (allocation/retrait partiel actifs) puis compare
quelques strategies. Affiche fees, IL, net, drawdown et temps dans le range.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.actions_v2 import keep, open_reposition, withdraw_total  # noqa: E402
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv  # noqa: E402
from meteora_lp.market import MarketPath  # noqa: E402


def load_bars(path: pathlib.Path, pool: str, epoch: int) -> list[dict]:
    bars = []
    with path.open() as handle:
        for line in handle:
            item = json.loads(line)
            if item.get("pool") == pool and int(item.get("epoch", -1)) == epoch:
                bars.append(item)
    bars.sort(key=lambda item: item["timestamp"])
    if len(bars) < 288:
        raise SystemExit(f"pas assez de bars: {len(bars)}")
    return bars[:288]


def bars_to_path(bars: list[dict]) -> tuple[MarketPath, float, np.ndarray, np.ndarray, float]:
    p0 = float(bars[0]["open"])
    n = len(bars)
    minutes = n * 5
    log_price = np.zeros(minutes + 1, dtype=np.float64)
    raw_volume = np.zeros(minutes, dtype=np.float64)
    hourly_volume = np.zeros(24, dtype=np.float64)
    hourly_swaps = np.zeros(24, dtype=np.float64)
    total_fees = 0.0
    for index, bar in enumerate(bars):
        open_, high, low, close = (float(bar[k]) for k in ("open", "high", "low", "close"))
        points = (open_, high, low, close, close)
        for offset, price in enumerate(points):
            log_price[index * 5 + offset + 1] = math.log(max(price, 1e-18) / p0)
        volume = float(bar["volume_sol"])
        raw_volume[index * 5:(index + 1) * 5] = volume / 5.0
        hour = index // 12
        if hour < 24:
            hourly_volume[hour] += volume
            hourly_swaps[hour] += float(bar["swaps"])
        total_fees += float(bar["fees_sol"])
    mean_volume = float(raw_volume.mean())
    activity = raw_volume / mean_volume if mean_volume > 0 else np.ones_like(raw_volume)
    activity = np.clip(activity, 0.0, 5.0)
    params = {
        "daily_sd": 0.0,
        "vol_sd": 0.0,
        "jump_comp": 0.0,
        "mirrored": False,
        "mean_reverting": False,
        "generator": "global_events_real_bars",
    }
    path = MarketPath(
        log_price=log_price,
        activity=activity,
        sigma=np.zeros(minutes, dtype=np.float64),
        params=params,
    )
    total_volume = float(np.sum(hourly_volume))
    fee_rate = total_fees / total_volume if total_volume > 0 else 0.003
    return path, p0, hourly_volume, hourly_swaps, fee_rate


def run_strategy(
    bars: list[dict],
    *,
    width: int | None,
    side: float = 0.5,
    shape: str = "spot",
    allocation: float = 1.0,
    capital: float = 10.0,
    tvl: float = 1000.0,
    withdraw_after: int | None = None,
) -> dict:
    path, p0, hourly_volume, hourly_swaps, fee_rate = bars_to_path(bars)
    decimals = int(bars[0].get("decimals", 6))
    bin_step = int(bars[0].get("bin_step", 20))
    params = PoolParams(
        bin_step=bin_step,
        base_factor=10000,
        variable_fee_control=40000,
        protocol_share=1000,
    )
    cfg = EnvConfig(
        decisions=24,
        minutes_per_decision=60,
        heads_v2=True,
        widths_v2=True,
        features_v2=False,
        market_path=path,
        pool_params_override=params,
        p0_sol_fixed=p0 * 10.0 ** (decimals - 9),
        token_decimals=decimals,
        capital_sol_fixed=capital,
        tvl_sol_fixed=tvl,
        retail_rate_fixed=4.0,
        turnover_fixed=min(20.0, float(np.sum(hourly_volume)) / max(tvl, 1.0)),
        observed_volume_sol=hourly_volume,
        observed_swaps=hourly_swaps,
        observed_fee_rate=float(fee_rate),
        breakeven_gate=False,
        negative_penalty=0.0,
        drawdown_penalty=0.0,
        terminal_penalty=0.0,
    )
    env = LPEnv(cfg)
    env.reset(seed=0)
    if width is not None:
        env.step_v2(open_reposition(0, width, side, shape, allocation))
    for step in range(1, 24):
        if withdraw_after is not None and step == withdraw_after:
            env.step_v2(withdraw_total())
        else:
            env.step_v2(keep())
    info = env.last_info
    return {
        "width": width,
        "side": side,
        "shape": shape,
        "allocation": allocation,
        "price_start": p0,
        "price_end": float(bars[-1]["close"]),
        "volume_sol": float(np.sum(hourly_volume)),
        "observed_fees_sol": float(np.sum([b["fees_sol"] for b in bars])),
        "fee_rate": fee_rate,
        "cum_fees_pct": info.get("cum_fees_pct"),
        "cum_il_pct": info.get("cum_il_pct"),
        "cum_net_pct": info.get("cum_net_pct"),
        "cum_pnl_pct": info.get("cum_pnl_pct"),
        "max_drawdown_pct": info.get("max_drawdown_pct"),
        "repositions": info.get("repositions"),
        "in_range": info.get("in_range"),
        "has_position": info.get("has_position"),
        "equity_sol": info.get("equity_sol"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bars-file", type=pathlib.Path, default=pathlib.Path("/data/meteora/final/real_bars_pilot/bars.jsonl"))
    parser.add_argument("--pool", default="7qt1qBnQ5CNNpMH1no6jYAzuyazP5QWXsUZB7dot5kga")
    parser.add_argument("--epoch", type=int, default=695)
    parser.add_argument("--capital", type=float, default=10.0)
    parser.add_argument("--tvl", type=float, default=1000.0)
    args = parser.parse_args()

    bars = load_bars(args.bars_file, args.pool, args.epoch)
    name = bars[0].get("name", args.pool)
    print(f"pool={name} epoch={args.epoch} bars={len(bars)} bin_step={bars[0]['bin_step']} decimals={bars[0]['decimals']}")
    print(f"price {bars[0]['open']:.6g} -> {bars[-1]['close']:.6g} | volume={sum(b['volume_sol'] for b in bars):.2f} SOL | fees={sum(b['fees_sol'] for b in bars):.4f} SOL")
    strategies = [
        (None, 0.5, "spot", 1.0, None),
        (2, 0.5, "spot", 1.0, None),
        (4, 0.5, "spot", 1.0, None),
        (5, 0.5, "spot", 1.0, None),
        (4, 0.0, "spot", 1.0, None),
        (4, 1.0, "spot", 1.0, None),
        (4, 0.5, "curve", 1.0, None),
        (4, 0.5, "bidask", 1.0, None),
        (4, 0.5, "spot", 0.5, None),
        (4, 0.5, "spot", 1.0, 12),
    ]
    for width, side, shape, allocation, withdraw_after in strategies:
        result = run_strategy(
            bars,
            width=width,
            side=side,
            shape=shape,
            allocation=allocation,
            capital=args.capital,
            tvl=args.tvl,
            withdraw_after=withdraw_after,
        )
        label = "keep" if width is None else f"w{width}/s{side}/{shape}/a{allocation}" + (f"/wd{withdraw_after}" if withdraw_after else "")
        print(
            f"{label:28s} net={result['cum_net_pct']:+7.2f}% fees={result['cum_fees_pct']:+6.2f}% "
            f"il={result['cum_il_pct']:+7.2f}% dd={result['max_drawdown_pct']:5.2f}% "
            f"in_range={result['in_range']} pos={result['has_position']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
