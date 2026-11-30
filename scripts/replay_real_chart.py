"""Backtest sur le chart reel d'un pool DLMM (OHLCV 5 min) avec un capital impose.

Le chemin de prix est injecte dans l'environnement (aucune generation synthetique).
Le volume de chaque bougie pilote le flux retail ; les arbitragistes suivent le prix
reel. Les parametres du pool (bin step, frais) viennent de l'etat on-chain.

Hypotheses explicites :
  - le prix intra-bougie suit open -> high -> low -> close (ou low -> high) ;
  - la TVL de fond represente la liquidite concurrente dans le range de l'agent ;
  - une fraction du volume reel est attribuee au retail, le reste vient de l'arbitrage ;
  - le prix SOL/USD est constant ;
  - les limit orders du pool (function_type 2) ne sont pas modelises.

Usage :
    python scripts/replay_real_chart.py --checkpoint runs/lp_v4/latest.pt \
        --ohlcv runs/gta6_ohlcv_5m.json --pool-data runs/gta6_meta.json \
        --capital-usd 100 --sol-price 71.9 --bg-tvl 100 --retail-share 0.5 --seeds 5
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from dataclasses import replace

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_model  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.dlmm.pool import PoolParams  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv  # noqa: E402
from meteora_lp.market import MarketPath  # noqa: E402
from meteora_lp.ppo import sample_actions  # noqa: E402

MINUTES_PER_BAR = 5


def build_path(rows: list[dict], sol_price: float, retail_share: float, mode: str) -> tuple[MarketPath, float, float]:
    p0 = float(rows[0]["open"])
    n = len(rows)
    log_price = np.zeros(n * MINUTES_PER_BAR + 1)
    raw_volume = np.zeros(n * MINUTES_PER_BAR)
    previous_close = p0
    for i, row in enumerate(rows):
        open_, high, low, close = (float(row[k]) for k in ("open", "high", "low", "close"))
        if mode == "close":
            points = (open_, close, close, close, close)
        elif mode == "high_first":
            points = (open_, high, low, close, close)
        else:
            points = (open_, low, high, close, close)
        for k, price in enumerate(points):
            log_price[i * MINUTES_PER_BAR + k + 1] = math.log(price / p0)
        volume_sol = float(row["volume"]) / sol_price * retail_share
        raw_volume[i * MINUTES_PER_BAR:(i + 1) * MINUTES_PER_BAR] = volume_sol
        previous_close = close
    mean_volume = float(raw_volume.mean())
    activity = raw_volume / mean_volume if mean_volume > 0 else np.ones_like(raw_volume)
    params = {"daily_sd": 0.0, "vol_sd": 0.0, "jump_comp": 0.0, "mirrored": False, "mean_reverting": False, "generator": "real_chart"}
    return MarketPath(log_price=log_price, activity=activity, sigma=np.full(n * MINUTES_PER_BAR, 0.0), params=params), p0, mean_volume


def replay_model(model, env: LPEnv, device: torch.device, seed: int, max_len: int, sample: bool) -> dict:
    torch.manual_seed(seed)
    window = env.reset(seed=seed)
    history = [window[-1]]
    hedged = 0.0
    equities = []
    in_range = []
    done = False
    info = env.last_info
    while not done:
        sequence = torch.from_numpy(np.stack(history[-max_len:])[None]).to(device)
        with torch.no_grad():
            logits, _ = model(sequence)
            last = [head[:, -1] for head in logits]
            if sample:
                action = [int(value) for value in sample_actions(last)[0].tolist()]
            else:
                action = [int(head.argmax(-1).item()) for head in last]
        window, reward, done, info = env.step(action)
        history.append(window[-1])
        hedged += reward
        equities.append(info["equity_sol"])
        in_range.append(info["in_range"])
    return {
        "final_D": float(info["D"]),
        "hedged_return": hedged,
        "fees_sol": float(info["fee_total_sol"]),
        "repositions": int(info["repositions"]),
        "equity_sol": float(info["equity_sol"]),
        "hodl_sol": float(info["hodl_sol"]),
        "in_range_pct": float(np.mean(in_range)) if in_range else 0.0,
        "max_drawdown_pct": float(max_drawdown(equities)),
        "volume_sol": float(info.get("volume_sol", 0.0)),
    }


def max_drawdown(equities: list[float]) -> float:
    peak = -float("inf")
    worst = 0.0
    for value in equities:
        peak = max(peak, value)
        if peak > 0:
            worst = min(worst, (value - peak) / peak)
    return 100.0 * worst


def summarize(results: list[dict], capital_usd: float, sol_price: float, total_sol: float) -> dict:
    final = np.array([capital_usd * (1.0 + r["final_D"]) for r in results])
    return {
        "final_usd_median": round(float(np.median(final)), 2),
        "final_usd_mean": round(float(final.mean()), 2),
        "final_usd_min": round(float(final.min()), 2),
        "final_usd_max": round(float(final.max()), 2),
        "pnl_pct_median": round(float(100 * np.median([r["final_D"] for r in results])), 2),
        "fees_usd_mean": round(float(sol_price * np.mean([r["fees_sol"] for r in results])), 2),
        "repositions_mean": round(float(np.mean([r["repositions"] for r in results])), 1),
        "in_range_pct_mean": round(float(100 * np.mean([r["in_range_pct"] for r in results])), 1),
        "max_drawdown_pct_mean": round(float(np.mean([r["max_drawdown_pct"] for r in results])), 1),
        "hodl_usd": round(float(capital_usd * np.mean([r["hodl_sol"] for r in results]) / total_sol), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--ohlcv", type=pathlib.Path, required=True)
    parser.add_argument("--pool-data", type=pathlib.Path, required=True)
    parser.add_argument("--capital-usd", type=float, default=100.0)
    parser.add_argument("--sol-price", type=float, default=71.9)
    parser.add_argument("--gas-sol", type=float, default=0.2)
    parser.add_argument("--bg-tvl", type=float, default=100.0, help="liquidite concurrente (SOL)")
    parser.add_argument("--bg-refresh", type=int, default=60, help="recentrage du fond en minutes")
    parser.add_argument("--retail-share", type=float, default=0.5)
    parser.add_argument("--path-mode", choices=("close", "high_first", "low_first"), default="close")
    parser.add_argument("--real-bins", type=pathlib.Path, default=None)
    parser.add_argument("--real-fees-usd", type=float, default=242700.21)
    parser.add_argument("--fee-scale", type=float, default=None)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed0", type=int, default=30_000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    rows = json.loads(args.ohlcv.read_text())
    meta = json.loads(args.pool_data.read_text())
    path, p0, mean_volume = build_path(rows, args.sol_price, args.retail_share, args.path_mode)
    decisions = len(rows)
    minutes = decisions * MINUTES_PER_BAR
    total_sol = args.capital_usd / args.sol_price
    trading_sol = max(total_sol - args.gas_sol, 0.1)
    turnover = (mean_volume / MINUTES_PER_BAR) * 1440.0 / args.bg_tvl

    real_bins = None
    if args.real_bins is not None:
        from meteora_lp.dlmm.qmath import price_from_id
        raw_bins = json.loads(args.real_bins.read_text())
        start_bin = math.floor(math.log(p0) / math.log1p(int(meta["bin_step"]) / 1e4))
        real_bins = {}
        for key, (amount_x, amount_y, supply) in raw_bins.items():
            bin_id = int(key)
            value = int(supply) >> 64
            if value <= 0:
                continue
            price = price_from_id(bin_id, int(meta["bin_step"]))
            if bin_id < start_bin:
                real_bins[key] = (0, value, int(supply))
            elif bin_id > start_bin:
                real_bins[key] = (((value << 64) // price), 0, int(supply))
            else:
                dy = value // 2
                real_bins[key] = ((((value - dy) << 64) // price), dy, int(supply))
    def make_params(scale: float) -> PoolParams:
        return PoolParams(
            bin_step=int(meta["bin_step"]), base_factor=10000, filter_period=30, decay_period=600,
            reduction_factor=5000, variable_fee_control=20000, max_volatility_accumulator=350000,
            protocol_share=1000, collect_fee_mode=0, fee_scale=scale,
        )

    def make_cfg(fee_scale: float) -> EnvConfig:
        return EnvConfig(
            decisions=decisions, minutes_per_decision=MINUTES_PER_BAR, ctx=64,
            market_path=path, pool_params_override=make_params(fee_scale),
            tvl_sol_fixed=args.bg_tvl, turnover_fixed=turnover, bg_refresh_minutes=(args.bg_refresh,),
            capital_sol_fixed=trading_sol, p0_sol_fixed=p0,
            retail_rate_fixed=4.0, priority_micro_fixed=100_000,
            existing_bin_arrays=tuple(meta["bin_array_indexes"]), real_bins=real_bins,
            gas_sol=args.gas_sol, token_decimals=9,
        )

    real_fees_sol = args.real_fees_usd / args.sol_price
    fee_scale = args.fee_scale if args.fee_scale is not None else 1.0
    if args.fee_scale is None:
        for iteration in range(2):
            probe = LPEnv(make_cfg(fee_scale))
            probe.reset(seed=args.seed0)
            done = False
            while not done:
                _, _, done, _ = probe.step([0, 0, 0, 0])
            p_end = probe._p_ext_raw(probe.decision * MINUTES_PER_BAR)
            sim_fees = ((probe.pool.lp_fee_x + probe.pool.protocol_fee_x) * p_end
                        + probe.pool.lp_fee_y + probe.pool.protocol_fee_y) / 1_000_000_000
            if sim_fees <= 0:
                break
            fee_scale *= real_fees_sol / sim_fees
            print(f"calibration {iteration}: frais simules {sim_fees:.2f} SOL -> echelle {fee_scale:.4f}")
    cfg = make_cfg(fee_scale)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    max_len = model.max_len

    print(f"chart {len(rows)} bougies ({decisions * MINUTES_PER_BAR / 1440:.1f} jours) | debut {rows[0]['close']:.6e} fin {rows[-1]['close']:.6e}")
    print(f"capital {args.capital_usd:.0f} $ = {total_sol:.3f} SOL (trading {trading_sol:.3f} + gas {args.gas_sol:.3f}) | TVL de fond {args.bg_tvl:.0f} SOL | retail {args.retail_share:.0%} du volume reel")
    seeds = range(args.seed0, args.seed0 + args.seeds)
    env = LPEnv(cfg)
    report = {"chart": {"bars": len(rows), "days": round(decisions * MINUTES_PER_BAR / 1440, 2), "start_price": rows[0]["close"], "end_price": rows[-1]["close"]}, "assumptions": {"bg_tvl_sol": args.bg_tvl, "bg_refresh_min": args.bg_refresh, "retail_share": args.retail_share, "path_mode": args.path_mode, "capital_usd": args.capital_usd, "sol_price": args.sol_price, "fee_scale": round(fee_scale, 4), "real_fees_usd": args.real_fees_usd}}
    policies = {
        "fixed_range_20pct": baselines.FixedRange(),
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    for name, policy in policies.items():
        results = [baselines.run_episode(policy, env, seed) for seed in seeds]
        report[name] = summarize(results, args.capital_usd, args.sol_price, total_sol)
    results = [replay_model(model, env, device, seed, max_len, sample=True) for seed in seeds]
    report["transformer"] = summarize(results, args.capital_usd, args.sol_price, total_sol)
    result = replay_model(model, env, device, args.seed0, max_len, sample=False)
    report["transformer_argmax"] = summarize([result], args.capital_usd, args.sol_price, total_sol)
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
