"""Backtest "champ moyen" sur le chart reel : la part de frais de l'agent est estimee
a partir de la liquidite on-chain actuelle (valeur par bin), au lieu d'un fond simule.

Principe :
  - le prix et les positions viennent du vrai chart (5 min) ;
  - les frais de chaque bougie sont les frais reels (volume x taux reel), repartis
    au prorata de la liquidite : part = valeur_agent / (valeur_reelle_du_range + valeur_agent) ;
  - l'agent ne gagne des frais que si le prix de la bougie est dans son range ;
  - le moteur de l'environnement fournit les positions, l'IL et les couts, mais ses
    propres frais sont desactives (fee_scale ~ 0) pour eviter tout double comptage.

Usage :
    python scripts/replay_meanfield.py --checkpoint runs/lp_v4/latest.pt \
        --ohlcv runs/gta6_ohlcv_5m.json --pool-data runs/gta6_meta.json \
        --real-bins runs/gta6_bins.json --capital-usd 100 --seeds 5
"""

from __future__ import annotations

import argparse
import bisect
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
from meteora_lp.ppo import sample_actions  # noqa: E402
from replay_real_chart import build_path, max_drawdown  # noqa: E402

REAL_FEES_USD = 242_700.21
REAL_VOLUME_USD = 55_398_717.45
REAL_FEE_RATE = REAL_FEES_USD / REAL_VOLUME_USD
LP_SHARE = 0.9


class PoolLiquidity:
    """Valeur de la liquidite on-chain par bin, avec somme de prefixe pour les ranges."""

    def __init__(self, bins: dict, floor_value: int = 0) -> None:
        values = {int(k): int(v[2]) >> 64 for k, v in bins.items()}
        self.ids = sorted(values)
        self.values = [values[i] for i in self.ids]
        self.prefix = [0]
        for v in self.values:
            self.prefix.append(self.prefix[-1] + v)
        self.floor_value = int(floor_value)

    def range_value(self, lower: int, upper: int) -> int:
        if upper < lower:
            return 0
        left = bisect.bisect_left(self.ids, lower)
        right = bisect.bisect_right(self.ids, upper)
        present = self.prefix[right] - self.prefix[left]
        missing = max(0, (upper - lower + 1) - (right - left))
        return present + missing * self.floor_value


def fee_for_bar(env: LPEnv, liquidity: PoolLiquidity, close_price: float, bar_volume_usd: float, in_range: bool) -> int:
    position = env.position
    if position is None or not in_range:
        return 0
    x, y = position.amounts(env.pool)
    agent_value = x * close_price + y
    if agent_value <= 0:
        return 0
    real_value = liquidity.range_value(position.lower_bin_id, position.upper_bin_id)
    share = agent_value / (real_value + agent_value)
    fee_sol = (bar_volume_usd / 71.9) * REAL_FEE_RATE * LP_SHARE * share
    return int(fee_sol * 1_000_000_000)


def run(env: LPEnv, model, device, policy, seed: int, liquidity: PoolLiquidity, rows, max_len: int) -> dict:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed + 7919)
    window = env.reset(seed=seed)
    env.external_fee_y = 0
    history = [window[-1]]
    done = False
    decision = 0
    info = env.last_info
    fees_sol = 0.0
    equities = []
    in_range = []
    while not done:
        if policy is not None:
            action = policy.act(info, decision, rng)
        else:
            sequence = torch.from_numpy(np.stack(history[-max_len:])[None]).to(device)
            with torch.no_grad():
                logits, _ = model(sequence)
                last = [head[:, -1] for head in logits]
                action = [int(value) for value in sample_actions(last)[0].tolist()]
        window, _, done, info = env.step(action)
        history.append(window[-1])
        if not done:
            fee = fee_for_bar(env, liquidity, float(rows[decision]["close"]), float(rows[decision]["volume"]), info["in_range"])
            env.wallet_y += fee
            env.external_fee_y += fee
            fees_sol += fee / 1_000_000_000
        in_range.append(info["in_range"])
        equities.append(info["equity_sol"] + fee / 1_000_000_000)
        decision += 1
    p_final = env._p_ext_raw(env.decision * env.cfg.minutes_per_decision)
    x, y = env.position.amounts(env.pool) if env.position is not None else (0, 0)
    equity = env.wallet_x * p_final + env.wallet_y + env.gas + env.rent_locked + x * p_final + y
    hodl = env.x0 * p_final + env.y0 + env.gas0
    return {
        "final_D": (equity - hodl) / env.h0,
        "fees_sol": fees_sol,
        "repositions": env.repositions,
        "in_range_pct": float(np.mean(in_range)) if in_range else 0.0,
        "max_drawdown_pct": max_drawdown(equities),
        "equity_sol": equity / 1_000_000_000,
        "hodl_sol": hodl / 1_000_000_000,
    }


def summarize(results: list[dict], capital: float, sol_price: float, total_sol: float) -> dict:
    final = np.array([capital * (1 + r["final_D"]) for r in results])
    return {
        "final_usd_median": round(float(np.median(final)), 2),
        "final_usd_mean": round(float(final.mean()), 2),
        "final_usd_min": round(float(final.min()), 2),
        "final_usd_max": round(float(final.max()), 2),
        "fees_usd_mean": round(float(sol_price * np.mean([r["fees_sol"] for r in results])), 2),
        "repositions_mean": round(float(np.mean([r["repositions"] for r in results])), 1),
        "in_range_pct_mean": round(float(100 * np.mean([r["in_range_pct"] for r in results])), 1),
        "max_drawdown_pct_mean": round(float(np.mean([r["max_drawdown_pct"] for r in results])), 1),
        "hodl_usd": round(float(capital * np.mean([r["hodl_sol"] for r in results]) / total_sol), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--ohlcv", type=pathlib.Path, required=True)
    parser.add_argument("--pool-data", type=pathlib.Path, required=True)
    parser.add_argument("--real-bins", type=pathlib.Path, required=True)
    parser.add_argument("--capital-usd", type=float, default=100.0)
    parser.add_argument("--sol-price", type=float, default=71.9)
    parser.add_argument("--gas-sol", type=float, default=0.2)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--seed0", type=int, default=40_000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    rows = json.loads(args.ohlcv.read_text())
    meta = json.loads(args.pool_data.read_text())
    raw_bins = json.loads(args.real_bins.read_text())
    liquidity = PoolLiquidity(raw_bins)
    path, p0, _ = build_path(rows, args.sol_price, 0.0, "close")
    decisions = len(rows)
    total_sol = args.capital_usd / args.sol_price
    trading_sol = total_sol - args.gas_sol

    from meteora_lp.dlmm.qmath import price_from_id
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

    params = PoolParams(
        bin_step=int(meta["bin_step"]), base_factor=10000, filter_period=30, decay_period=600,
        reduction_factor=5000, variable_fee_control=20000, max_volatility_accumulator=350000,
        protocol_share=1000, collect_fee_mode=0, fee_scale=1e-9,
    )
    cfg = EnvConfig(
        decisions=decisions, minutes_per_decision=5, ctx=64, market_path=path,
        pool_params_override=params, tvl_sol_fixed=1215.6, turnover_fixed=1.0,
        capital_sol_fixed=trading_sol, p0_sol_fixed=p0, retail_rate_fixed=0.01,
        priority_micro_fixed=100_000, existing_bin_arrays=tuple(meta["bin_array_indexes"]),
        real_bins=real_bins, gas_sol=args.gas_sol, token_decimals=9,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_model(args.checkpoint, device)
    env = LPEnv(cfg)
    seeds = range(args.seed0, args.seed0 + args.seeds)
    report = {
        "chart": {"bars": len(rows), "days": round(decisions * 5 / 1440, 2), "start_price": rows[0]["close"], "end_price": rows[-1]["close"]},
        "model": {"kind": "mean_field", "real_fees_usd": REAL_FEES_USD, "real_volume_usd": REAL_VOLUME_USD,
                  "real_fee_rate": REAL_FEE_RATE, "lp_share": LP_SHARE, "capital_usd": args.capital_usd, "sol_price": args.sol_price},
    }
    policies = {
        "fixed_range_20pct": baselines.FixedRange(),
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    for name, policy in policies.items():
        results = [run(env, model, device, policy, seed, liquidity, rows, model.max_len) for seed in seeds]
        report[name] = summarize(results, args.capital_usd, args.sol_price, total_sol)
    results = [run(env, model, device, None, seed, liquidity, rows, model.max_len) for seed in seeds]
    report["transformer"] = summarize(results, args.capital_usd, args.sol_price, total_sol)
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
