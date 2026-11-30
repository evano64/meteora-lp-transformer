"""Compare le transformer entraine aux politiques de reference sur les memes marches.

Exemples :
    python scripts/evaluate.py --episodes 100                       # baselines seules
    python scripts/evaluate.py --checkpoint runs/lp_v1/latest.pt    # + transformer
    python scripts/evaluate.py --checkpoint runs/lp_v1/latest.pt --mirror
        (test de symetrie : marches retournes ; un score stable = pas de pari directionnel)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from dataclasses import replace

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp import baselines  # noqa: E402
from meteora_lp.env import EnvConfig, LPEnv, N_FEATURES  # noqa: E402
from meteora_lp.model import LPTransformer  # noqa: E402
from meteora_lp.ppo import device_of, sample_actions  # noqa: E402


def summarize(results: list[dict]) -> dict:
    returns = np.array([r["return"] for r in results])
    hedged = np.array([r["hedged_return"] for r in results])
    return {
        "episodes": len(results),
        "pnl_pct_mean": round(float(returns.mean()), 3),
        "pnl_pct_median": round(float(np.median(returns)), 3),
        "pnl_pct_p05": round(float(np.percentile(returns, 5)), 3),
        "pnl_pct_p95": round(float(np.percentile(returns, 95)), 3),
        "beats_hodl_pct": round(float(100 * np.mean(returns > 0)), 1),
        "hedged_pct_mean": round(float(hedged.mean()), 3),
        "fees_sol_mean": round(float(np.mean([r["fees_sol"] for r in results])), 4),
        "repositions_mean": round(float(np.mean([r["repositions"] for r in results])), 2),
    }


def run_model(model: LPTransformer, env: LPEnv, seed: int, device: torch.device, sample: bool = True) -> dict:
    """Joue un episode avec la politique apprise.

    sample=True : tirage dans la distribution apprise (la politique optimisee par PPO).
    sample=False : argmax par tete (variante deterministe, peut etre degeneree si les probabilites sont plates).
    """
    torch.manual_seed(seed + 17)
    window = env.reset(seed=seed)
    history = [window[-1]]
    done = False
    hedged = 0.0
    info = env.last_info
    while not done:
        sequence = torch.from_numpy(np.stack(history)[None]).to(device)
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
    return {
        "return": 100.0 * float(info["D"]),
        "hedged_return": hedged,
        "final_D": float(info["D"]),
        "fees_sol": float(info["fee_total_sol"]),
        "repositions": int(info["repositions"]),
    }


def load_model(path: pathlib.Path, device: torch.device) -> tuple[LPTransformer, EnvConfig]:
    checkpoint = torch.load(path, map_location=device)
    train = checkpoint["train"]
    env_cfg = EnvConfig(**{**checkpoint["env"], "bg_refresh_minutes": tuple(checkpoint["env"]["bg_refresh_minutes"]),
                           "capital_sol": tuple(checkpoint["env"]["capital_sol"]),
                           "tvl_sol": tuple(checkpoint["env"]["tvl_sol"]),
                           "turnover": tuple(checkpoint["env"]["turnover"]),
                           "retail_rate": tuple(checkpoint["env"]["retail_rate"]),
                           "priority_micro": tuple(checkpoint["env"]["priority_micro"])})
    model = LPTransformer(N_FEATURES, max_len=env_cfg.decisions + 1, d_model=train["d_model"],
                          n_layers=train["n_layers"], n_heads=train["n_heads"],
                          ff_dim=train.get("ff_dim", 512)).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, env_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, default=None)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed0", type=int, default=10_000)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    device = device_of()
    env_cfg = EnvConfig()
    model = None
    if args.checkpoint is not None:
        model, env_cfg = load_model(args.checkpoint, device)
    seeds = range(args.seed0, args.seed0 + args.episodes)
    variants = {"": env_cfg}
    if args.mirror:
        variants["_mirror"] = replace(env_cfg, mirror=True)

    policies = {
        "fixed_range_20pct": baselines.FixedRange(),
        "periodic_1h": baselines.Periodic(every=12),
        "out_of_range_rebalance": baselines.OutOfRange(),
        "random": baselines.RandomPolicy(),
    }
    report = {}
    for suffix, cfg in variants.items():
        env = LPEnv(cfg)
        for name, policy in policies.items():
            results = [baselines.run_episode(policy, env, s) for s in seeds]
            report[name + suffix] = summarize(results)
        if model is not None:
            results = [run_model(model, env, s, device, sample=True) for s in seeds]
            report["transformer" + suffix] = summarize(results)
            results = [run_model(model, env, s, device, sample=False) for s in seeds]
            report["transformer_argmax" + suffix] = summarize(results)
    print(json.dumps(report, indent=2))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
