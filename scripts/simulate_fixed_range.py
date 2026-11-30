"""Simulation d'un range fixe sur un pool, pour estimer frais et IL.

Le screener donne un rendement conservateur (part = capital / TVL). Ce script
mesure ce qui se passe si on met tout le capital dans un range etroit autour du
prix, avec le moteur DLMM et les frais par bin.

Attention : la liquidite concurrente est le snapshot actuel, pas la liquidite
historique. Les resultats sont donc une estimation, pas un backtest exact.

Usage :
  python scripts/simulate_fixed_range.py \
      --pool 9ViFN1A2FG2aL69Uu3dZwVMbcSdKuuMM5PLouZmguK2e \
      --capitals 100,500,1000 --width 0.02 --hours 24 --mode both
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_top_tokens import (  # noqa: E402
    API,
    SOL_PRICE,
    api_get,
    fetch_bins,
    per_bin_fee_for_bar,
    rebalance_bins,
)
from live_paper import make_env, regular_history  # noqa: E402
from meteora_lp.env import WIDTH_PCTS  # noqa: E402
from meteora_lp.meanfield import PoolLiquidity  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402


def nearest_width(width_pct: float) -> int:
    return min(range(len(WIDTH_PCTS)), key=lambda i: abs(WIDTH_PCTS[i] - width_pct))


def load_pool(pool: str) -> tuple[dict, dict]:
    data = api_get(f"{API}/pools/{pool}")
    token = {
        "address": pool,
        "name": data.get("name") or pool,
        "pool_config": data.get("pool_config") or {},
        "token_x": data.get("token_x") or {},
        "cumulative_metrics": data.get("cumulative_metrics") or {},
        "fees": data.get("fees") or {},
        "volume": data.get("volume") or {},
    }
    return token, data


def simulate(
    env,
    bars: list[dict],
    liquidity: PoolLiquidity,
    raw_bins: dict,
    bin_step: int,
    decimals: int,
    fee_rate: float,
    lp_share: float,
    width_idx: int,
    p0: float,
    rebalance: bool,
) -> dict:
    env.reset(seed=42)
    env.external_fee_y = 0
    env.prev_pool_log = math.log(max(env.pool.price_float(), 1e-18))
    opened = env._apply_action(1, width_idx, 2, 0)
    if not opened or env.position is None:
        raise RuntimeError("ouverture impossible (gas/rent insuffisant ?)")

    fees_sol = 0.0
    in_range_count = 0
    equities: list[float] = []
    info = env.last_info or {}
    for i, bar in enumerate(bars):
        open_ = float(bar["open"])
        high = float(bar["high"])
        low = float(bar["low"])
        close = float(bar["close"])
        base = i * 5
        for k, price in enumerate((open_, high, low, close, close)):
            env.market.log_price[base + k + 1] = math.log(max(price, 1e-18) / p0)
        env.market.activity[base:base + 5] = 1.0
        if env.cfg.observed_volume_sol is not None:
            env.cfg.observed_volume_sol[i] = float(bar["volume"]) / SOL_PRICE
        volume_sol, swaps = env._simulate_interval()
        fee = per_bin_fee_for_bar(
            env,
            liquidity,
            bar,
            bin_step,
            decimals,
            fee_rate,
            lp_share,
            order="high_first",
            supply_override={key: int(value[2]) for key, value in raw_bins.items()},
        )
        if fee:
            env.wallet_y += fee
            env.external_fee_y += fee
            fees_sol += fee / 1_000_000_000
        env.decision += 1
        flow_sol = float(bar["volume"]) / SOL_PRICE
        flow_swaps = max(1, int(float(bar["volume"]) / 500.0))
        env._feats.append(env._measure(volume_sol, swaps, flow_sol, flow_swaps))
        info = env.last_info or {}
        equities.append(float(info.get("equity_sol", 0.0)))
        if info.get("in_range"):
            in_range_count += 1
        if rebalance and env.position is not None and not info.get("in_range"):
            if env._apply_action(1, width_idx, 2, 0):
                pass

    equity_sol = float(info.get("equity_sol", 0.0))
    hodl_sol = float(info.get("hodl_sol", 0.0))
    final_usd = equity_sol * SOL_PRICE
    hodl_usd = hodl_sol * SOL_PRICE
    return {
        "final_usd": round(final_usd, 2),
        "hodl_usd": round(hodl_usd, 2),
        "lp_vs_hodl_usd": round(final_usd - hodl_usd, 2),
        "fees_usd": round(fees_sol * SOL_PRICE, 2),
        "fees_sol": round(fees_sol, 6),
        "in_range_pct": round(100.0 * in_range_count / max(1, len(bars)), 1),
        "repositions": int(env.repositions),
        "start_price": float(bars[0]["open"]),
        "end_price": float(bars[-1]["close"]),
        "price_change_pct": round(100.0 * (float(bars[-1]["close"]) / float(bars[0]["open"]) - 1.0), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pool", required=True)
    parser.add_argument("--capitals", type=str, default="100,500,1000")
    parser.add_argument("--width", type=float, default=0.02, help="largeur du range (0.02 = 2 %)")
    parser.add_argument("--hours", type=float, default=24.0)
    parser.add_argument("--mode", choices=("static", "rebalance", "both"), default="both")
    parser.add_argument("--gas-sol", type=float, default=0.2)
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "fixed_range_sim.json")
    args = parser.parse_args()

    layout = IdlLayout(json.loads((ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json").read_text()))
    token, pool_data = load_pool(args.pool)
    pool = token["address"]
    name = token["name"]
    bin_step = int(token["pool_config"]["bin_step"])
    decimals = int(token["token_x"]["decimals"])
    protocol = float(token["pool_config"].get("protocol_fee_pct") or 10.0)
    lp_share = max(0.0, 1.0 - protocol / 100.0)
    cumulative = token.get("cumulative_metrics") or {}
    fee_rate = float(cumulative.get("fees", 0.0)) / max(float(cumulative.get("volume", 0.0)), 1.0)
    if fee_rate <= 0:
        fee_rate = float(token["fees"]["24h"]) / max(float(token["volume"]["24h"]), 1.0)

    cycles = max(1, int(round(args.hours * 12)))
    now = int(time.time())
    bars = regular_history(pool, now)[-cycles:]
    if len(bars) < cycles:
        raise SystemExit(f"historique insuffisant: {len(bars)} bougies")
    p0 = float(bars[0]["open"])
    raw_bins = fetch_bins(pool, layout, refresh=True)
    values = [int(value[2]) >> 64 for value in raw_bins.values() if (int(value[2]) >> 64) > 0]
    if not values:
        raise SystemExit("pas de bins")
    floor_value = int(sum(values) / len(values))
    tvl_sol = sum(values) / 1_000_000_000
    p0_raw = p0 * (10.0 ** (9 - decimals))
    start_bin = math.floor(math.log(p0_raw) / math.log1p(bin_step / 1e4))
    real_bins = rebalance_bins(raw_bins, bin_step, start_bin)
    existing = tuple(sorted({int(key) // 70 for key in raw_bins}))
    liquidity = PoolLiquidity(raw_bins, floor_value=floor_value)
    width_idx = nearest_width(args.width)

    modes = ("static", "rebalance") if args.mode == "both" else (args.mode,)
    results = []
    for capital in [float(item) for item in args.capitals.split(",") if item.strip()]:
        for mode in modes:
            raw_copy = copy.deepcopy(raw_bins)
            real_copy = rebalance_bins(raw_copy, bin_step, start_bin)
            liquidity_copy = PoolLiquidity(raw_copy, floor_value=floor_value)
            env = make_env(
                token, bars, p0, real_copy, raw_copy, existing, tvl_sol,
                capital_usd=capital, gas_sol=args.gas_sol,
            )
            try:
                result = simulate(
                    env, bars, liquidity_copy, raw_copy, bin_step, decimals,
                    fee_rate, lp_share, width_idx, p0, mode == "rebalance",
                )
            except Exception as exc:
                result = {"error": str(exc)}
            results.append(
                {
                    "pool": pool,
                    "name": name,
                    "capital_usd": capital,
                    "mode": mode,
                    "width_pct": WIDTH_PCTS[width_idx],
                    "hours": args.hours,
                    "gas_sol": args.gas_sol,
                    **result,
                }
            )
            if "error" not in result:
                print(
                    f"{name:<16} {capital:>6.0f}$ {mode:<9} "
                    f"final {result['final_usd']:>8.2f}$  HODL {result['hodl_usd']:>8.2f}$  "
                    f"LP-HODL {result['lp_vs_hodl_usd']:>8.2f}$  frais {result['fees_usd']:>7.2f}$  "
                    f"in-range {result['in_range_pct']:>5.1f}%  repos {result['repositions']:>3}  "
                    f"prix {result['price_change_pct']:+.1f}%",
                    flush=True,
                )
            else:
                print(f"{name} {capital:.0f}$ {mode}: erreur {result['error']}", flush=True)

    payload = {
        "generated_at": now,
        "pool": pool,
        "name": name,
        "bin_step": bin_step,
        "decimals": decimals,
        "fee_rate": fee_rate,
        "lp_share": lp_share,
        "tvl_sol_snapshot": round(tvl_sol, 2),
        "width_pct": WIDTH_PCTS[width_idx],
        "hours": args.hours,
        "results": results,
        "note": "liquidity concurrente = snapshot actuel; pas un backtest historique exact",
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nEcrit : {args.out}")


if __name__ == "__main__":
    main()
