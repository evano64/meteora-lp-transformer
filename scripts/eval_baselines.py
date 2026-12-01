#!/usr/bin/env python3
"""Baselines de validation sur panels synthetiques tenus a l'ecart.

Sert a donner une echelle au 'val_equity' : cash = 1.0, keep-only,
heuristique, policy BC, policy PPO. Aucun TP/SL.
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
from meteora_lp.portfolio_env import PanelDataset, PanelSubset, VecPortfolioEnv  # noqa: E402
from meteora_lp.portfolio_model import PortfolioPolicy  # noqa: E402
from scripts.train_portfolio_ppo import heuristic  # noqa: E402


def summarize(infos):
    eq = np.asarray([i["equity"] for i in infos], np.float32)
    dd = np.asarray([i["max_dd"] for i in infos], np.float32)
    ret = 100.0 * (eq - 1.0)
    return {
        "n": len(eq), "equity": float(eq.mean()), "median_equity": float(np.median(eq)),
        "ret_pct": float(ret.mean()), "median_ret_pct": float(np.median(ret)),
        "std_ret_pct": float(ret.std()), "worst5_ret_pct": float(np.percentile(ret, 5)),
        "positive_pct": float((ret > 0).mean() * 100.0), "dd_pct": float(100.0 * dd.mean()),
        "score": float(ret.mean() - 0.5 * 100.0 * dd.mean()),
        "reps": float(np.mean([i["reps"] for i in infos])),
        "switches": float(np.mean([i["switches"] for i in infos])),
        "out_steps": float(np.mean([i["out_steps"] for i in infos])),
        "fees": float(np.mean([i["fees"] for i in infos])),
    }


def run(panels, policy, horizon=288):
    env = VecPortfolioEnv(panels)
    cand, glob = env.reset()
    for t in range(horizon):
        if policy == "keep":
            b, k = cand.shape[0], cand.shape[1]
            if t == 0:
                a_type = np.ones(b, np.int64); a_cand = np.zeros(b, np.int64)
                a_w = np.full(b, 4, np.int64); a_s = np.full(b, 2, np.int64)
            else:
                a_type = np.zeros(b, np.int64); a_cand = np.zeros(b, np.int64)
                a_w = np.zeros(b, np.int64); a_s = np.zeros(b, np.int64)
        elif policy == "heuristic":
            a_type, a_cand, a_w, a_s = heuristic(cand, glob)
        else:
            raise ValueError(policy)
        cand, glob, _, done, infos = env.step(a_type, a_cand, a_w, a_s)
        if done.all():
            break
    return summarize(infos)


def run_policy(panels, model, device, horizon=288):
    env = VecPortfolioEnv(panels)
    cand, glob = env.reset()
    for t in range(horizon):
        ct = torch.from_numpy(cand).to(device); gt = torch.from_numpy(glob).to(device)
        (a_type, a_cand, a_w, a_s), _, _, _ = model.act(ct, gt, deterministic=True)
        if t == 0:
            a_type = torch.ones_like(a_type)
            a_cand = a_cand.clamp(0, cand.shape[1] - 1)
        cand, glob, _, done, infos = env.step(a_type.cpu().numpy(), a_cand.cpu().numpy(),
                                              a_w.cpu().numpy(), a_s.cpu().numpy())
        if done.all():
            break
    return summarize(infos)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path, default=pathlib.Path("/home/legrandmonarqque/meteora-data/synthetic_v2_500gb"))
    ap.add_argument("--max-panels", type=int, default=5000)
    ap.add_argument("--val-panels", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    ds = PanelDataset(args.data, max_panels=args.max_panels)
    rng = np.random.default_rng(args.seed + 9137)
    perm = rng.permutation(len(ds))
    val_idx = perm[:args.val_panels]
    panels = [ds[int(i)] for i in val_idx]
    print("validation panels", len(panels), flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = {"cash": {"n": len(panels), "equity": 1.0, "ret_pct": 0.0, "dd_pct": 0.0,
                     "score": 0.0, "positive_pct": 100.0, "reps": 0.0, "switches": 0.0,
                     "out_steps": 0.0, "fees": 0.0},
            "keep_only": run(panels, "keep"),
            "heuristic": run(panels, "heuristic")}
    for name, path in {
        "bc": ROOT / "runs" / "portfolio_ppo_1_5m" / "bc.pt",
        "ppo_1507": ROOT / "runs" / "portfolio_ppo_1_5m" / "model.pt",
    }.items():
        if not path.exists():
            continue
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = PortfolioPolicy()
        model.load_state_dict(ck["state_dict"])
        model.to(device).eval()
        rows[name] = run_policy(panels, model, device)
    out = ROOT / "runs" / "baselines_synth_val"
    out.mkdir(parents=True, exist_ok=True)
    (out / "baselines.json").write_text(json.dumps(rows, indent=1))
    for name, r in rows.items():
        print(name, json.dumps(r), flush=True)
    lines = ["# Baselines — validation synthetique tenue a l'ecart", "",
             f"{len(panels)} panels, 288 barres, sans TP/SL.", "",
             "| Politique | Equite | Ret % | DD % | Score | Positifs | Repos | Switches | Out | Fees |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in rows.items():
        lines.append(f"| {name} | {r['equity']:.4f} | {r['ret_pct']:+.2f} | {r['dd_pct']:.1f} | "
                     f"{r['score']:+.2f} | {r['positive_pct']:.0f}% | {r['reps']:.1f} | "
                     f"{r['switches']:.1f} | {r['out_steps']:.1f} | {r['fees']:.4f} |")
    (out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", out, flush=True)


if __name__ == "__main__":
    main()
