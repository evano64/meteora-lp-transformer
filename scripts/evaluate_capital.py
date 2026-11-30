"""Evalue une politique avec un capital impose (par exemple 100 $ fictifs).

Le capital total est separe en capital de trading et reserve de gas (loyers + frais).
Les montants sont exprimes en dollars au prix SOL fourni, et en % du capital initial.

Usage :
    python scripts/evaluate_capital.py --checkpoint runs/lp_v4/latest.pt \
        --capital-usd 100 --sol-price 71.9 --gas-sol 0.2 --episodes 120
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_model, run_model  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.env import LPEnv  # noqa: E402
from meteora_lp.ppo import device_of  # noqa: E402


def summarize_dollars(results: list[dict], capital_usd: float, sol_price: float) -> dict:
    final = np.array([capital_usd * (1.0 + r["final_D"]) for r in results])
    return {
        "episodes": len(results),
        "final_usd_mean": round(float(final.mean()), 2),
        "final_usd_median": round(float(np.median(final)), 2),
        "final_usd_p05": round(float(np.percentile(final, 5)), 2),
        "final_usd_p95": round(float(np.percentile(final, 95)), 2),
        "pnl_pct_mean": round(float(100 * np.mean([r["final_D"] for r in results])), 2),
        "pnl_pct_median": round(float(100 * np.median([r["final_D"] for r in results])), 2),
        "profitable_pct": round(float(100 * np.mean(final > capital_usd)), 1),
        "fees_usd_mean": round(float(sol_price * np.mean([r["fees_sol"] for r in results])), 2),
        "repositions_mean": round(float(np.mean([r["repositions"] for r in results])), 1),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--capital-usd", type=float, default=100.0)
    parser.add_argument("--sol-price", type=float, default=71.9)
    parser.add_argument("--gas-sol", type=float, default=0.2)
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--seed0", type=int, default=10_000)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    device = device_of()
    model, env_cfg = load_model(args.checkpoint, device)
    total_sol = args.capital_usd / args.sol_price
    trading_sol = max(total_sol - args.gas_sol, 0.1)
    cfg = replace(env_cfg, capital_sol=(trading_sol, trading_sol), gas_sol=args.gas_sol)
    seeds = range(args.seed0, args.seed0 + args.episodes)

    policies = {
        "fixed_range_20pct": baselines.FixedRange(),
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    report = {}
    variants = {"": cfg}
    if args.mirror:
        variants["_mirror"] = replace(cfg, mirror=True)
    for suffix, config in variants.items():
        env = LPEnv(config)
        for name, policy in policies.items():
            results = [baselines.run_episode(policy, env, s) for s in seeds]
            report[name + suffix] = summarize_dollars(results, args.capital_usd, args.sol_price)
        results = [run_model(model, env, s, device, sample=True) for s in seeds]
        report["transformer" + suffix] = summarize_dollars(results, args.capital_usd, args.sol_price)
        results = [run_model(model, env, s, device, sample=False) for s in seeds]
        report["transformer_argmax" + suffix] = summarize_dollars(results, args.capital_usd, args.sol_price)

    print(f"Capital total {args.capital_usd:.0f} $ = {total_sol:.3f} SOL "
          f"(trading {trading_sol:.3f} SOL + gas {args.gas_sol:.3f} SOL) au prix {args.sol_price:.2f} $/SOL")
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
