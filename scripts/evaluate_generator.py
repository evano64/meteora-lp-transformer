"""Test de transfert : evalue une politique sur plusieurs familles de generateurs.

La politique est entrainee sur le generateur SVJ (volatilite stochastique, regimes,
cycle de vie, sauts). On l'evalue ici sur SVJ et sur GARCH(1,1), une famille
structurellement differente, avec des graines inedites. Si la politique reste
au-dessus des heuristiques avec une technique comparable, elle a appris une
technique de LP plutot que les specificites du generateur d'entrainement.

Usage :
    python scripts/evaluate_generator.py --checkpoint runs/lp_v4/latest.pt --episodes 40
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate import load_model, run_model, summarize  # noqa: E402
from meteora_lp import baselines  # noqa: E402
from meteora_lp.env import LPEnv  # noqa: E402
from meteora_lp.ppo import device_of  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--episodes", type=int, default=40)
    parser.add_argument("--seed0", type=int, default=20_000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    device = device_of()
    model, env_cfg = load_model(args.checkpoint, device)
    seeds = range(args.seed0, args.seed0 + args.episodes)
    policies = {
        "fixed_range_20pct": baselines.FixedRange(),
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    report = {}
    for kind in ("svj", "garch"):
        env = LPEnv(replace(env_cfg, market_kind=kind))
        for name, policy in policies.items():
            report[f"{kind}/{name}"] = summarize([baselines.run_episode(policy, env, s) for s in seeds])
        report[f"{kind}/transformer"] = summarize([run_model(model, env, s, device, sample=True) for s in seeds])
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
