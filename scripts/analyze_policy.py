"""Decrit la technique apprise par un transformer : quand il repositionne, quelle largeur, quand il se retire.

Exemple :
    python scripts/analyze_policy.py --checkpoint runs/lp_v2/latest.pt --episodes 60
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import torch

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from meteora_lp.env import ACTION_TYPES, SHAPES, SIDE_FRACTIONS, WIDTH_PCTS, LPEnv  # noqa: E402
from meteora_lp.ppo import device_of, sample_actions  # noqa: E402
from evaluate import load_model  # noqa: E402

REPOSITION = ACTION_TYPES.index("reposition")
WITHDRAW = ACTION_TYPES.index("withdraw")


def collect(model, env_cfg, seeds, device, sample: bool = True) -> list[dict]:
    records = []
    env = LPEnv(env_cfg)
    for seed in seeds:
        torch.manual_seed(seed + 17)
        window = env.reset(seed=seed)
        history = [window[-1]]
        info = env.last_info
        done = False
        while not done:
            sequence = torch.from_numpy(np.stack(history)[None]).to(device)
            with torch.no_grad():
                logits, _ = model(sequence)
                last = [head[:, -1] for head in logits]
                if sample:
                    action = [int(value) for value in sample_actions(last)[0].tolist()]
                else:
                    action = [int(head.argmax(-1).item()) for head in last]
            state = {
                "vol_slow": info["vol_slow"],
                "has_position": info["has_position"],
                "in_range": info["in_range"],
            }
            window, _, done, info = env.step(action)
            history.append(window[-1])
            records.append({**state, "action": action})
    return records


def summarize(records: list[dict]) -> dict:
    vol = np.array([r["vol_slow"] for r in records])
    action_type = np.array([r["action"][0] for r in records])
    width_idx = np.array([r["action"][1] for r in records])
    side_idx = np.array([r["action"][2] for r in records])
    shape_idx = np.array([r["action"][3] for r in records])
    has_position = np.array([r["has_position"] for r in records])
    in_range = np.array([r["in_range"] for r in records])

    def rate(mask: np.ndarray, action: int) -> float | None:
        return round(float(np.mean(action_type[mask] == action)), 4) if mask.any() else None

    states = {
        "sans_position": ~has_position,
        "position_dans_le_range": has_position & in_range,
        "position_hors_range": has_position & ~in_range,
    }
    report = {
        "decisions": len(records),
        "taux_reposition": {name: rate(mask, REPOSITION) for name, mask in states.items()},
        "taux_retrait": {name: rate(mask, WITHDRAW) for name, mask in states.items()},
    }

    repositions = action_type == REPOSITION
    if repositions.any():
        widths = np.array([WIDTH_PCTS[i] for i in width_idx[repositions]])
        quartiles = np.quantile(vol, [0.25, 0.5, 0.75])
        buckets = np.digitize(vol[repositions], quartiles)
        report["largeur_moyenne_par_quartile_de_volatilite"] = {
            f"Q{q + 1}": round(float(widths[buckets == q].mean()), 4)
            for q in range(4) if (buckets == q).any()
        }
        report["correlation_largeur_volatilite"] = round(float(np.corrcoef(widths, vol[repositions])[0, 1]), 3)
        report["repartition_cote"] = {
            f"{SIDE_FRACTIONS[i]:.2f}": round(float(np.mean(side_idx[repositions] == i)), 3)
            for i in range(len(SIDE_FRACTIONS))
        }
        report["repartition_forme"] = {
            SHAPES[i]: round(float(np.mean(shape_idx[repositions] == i)), 3) for i in range(len(SHAPES))
        }
    withdraw_mask = action_type == WITHDRAW
    if withdraw_mask.any():
        report["volatilite_moyenne_lors_des_retraits"] = round(float(vol[withdraw_mask].mean()), 5)
        report["volatilite_moyenne_globale"] = round(float(vol.mean()), 5)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--episodes", type=int, default=60)
    parser.add_argument("--seed0", type=int, default=10_000)
    parser.add_argument("--out", type=pathlib.Path, default=None)
    args = parser.parse_args()

    device = device_of()
    model, env_cfg = load_model(args.checkpoint, device)
    records = collect(model, env_cfg, range(args.seed0, args.seed0 + args.episodes), device)
    report = summarize(records)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
