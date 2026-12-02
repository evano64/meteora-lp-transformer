#!/usr/bin/env python3
"""Pilote oracle hindsight dynamique + BC 1 epoch.

Genere les labels oracle sur un echantillon de panels synthetiques, entraine le
PortfolioPolicy par imitation (1 epoch), puis compare oracle vs BC sur des
panels held-out. Sert a valider le teacher avant de lancer les 500 Go.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from meteora_lp.portfolio_env import PanelDataset  # noqa: E402
from meteora_lp.portfolio_model import PortfolioPolicy  # noqa: E402
from meteora_lp.oracle_portfolio import run_oracle_episode  # noqa: E402
from train_portfolio_ppo import evaluate_policy  # noqa: E402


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


def collect(ds, indices, max_panels):
    states_c, states_g, types, cands, widths, sides = [], [], [], [], [], []
    infos = []
    for n, idx in enumerate(indices[:max_panels]):
        steps, info = run_oracle_episode(ds[int(idx)])
        infos.append(info)
        for s in steps:
            states_c.append(s.cand)
            states_g.append(s.glob)
            types.append(s.action[0]); cands.append(s.action[1])
            widths.append(s.action[2]); sides.append(s.action[3])
        if (n + 1) % 100 == 0:
            print("oracle panels", n + 1, "/", min(len(indices), max_panels), flush=True)
    return {
        "c": np.asarray(states_c, np.float32), "g": np.asarray(states_g, np.float32),
        "type": np.asarray(types, np.int64), "cand": np.asarray(cands, np.int64),
        "width": np.asarray(widths, np.int64), "side": np.asarray(sides, np.int64),
    }, infos


def train_bc(model, data, device, epochs=1, batch=1024, lr=1e-3):
    c = torch.from_numpy(data["c"]); g = torch.from_numpy(data["g"])
    at = torch.from_numpy(data["type"]); ac = torch.from_numpy(data["cand"])
    aw = torch.from_numpy(data["width"]); as_ = torch.from_numpy(data["side"])
    n = len(at)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    counts = np.bincount(data["type"], minlength=4).astype(int)
    print("BC samples", n, "type counts", counts.tolist(), flush=True)
    open_idx = np.where(data["type"] == 1)[0]
    other_idx = np.where(data["type"] != 1)[0]
    if len(open_idx) == 0:
        open_idx = other_idx
    for epoch in range(epochs):
        n_batches = (n + batch - 1) // batch
        tot = 0.0
        for _ in range(n_batches):
            n_open = min(len(open_idx), max(1, batch // 4))
            mb_open = np.random.choice(open_idx, n_open, replace=False)
            mb_other = np.random.choice(other_idx, batch - n_open, replace=False)
            mb = np.concatenate([mb_open, mb_other])
            np.random.shuffle(mb)
            mb = torch.from_numpy(mb)
            cb = c[mb].to(device); gb = g[mb].to(device)
            atb = at[mb].to(device); acb = ac[mb].to(device)
            awb = aw[mb].to(device); asb = as_[mb].to(device)
            out = model(cb, gb)
            loss = F.cross_entropy(out.type_logits, atb)
            use_cand = (atb == 2) | ((atb == 1) & (gb[:, 0] < 0.5))
            if use_cand.any():
                loss = loss + 0.5 * F.cross_entropy(out.cand_logits[use_cand], acb[use_cand])
            tr = (atb == 1) | (atb == 2)
            if tr.any():
                loss = loss + 0.5 * F.cross_entropy(out.width_logits[tr], awb[tr])
                loss = loss + 0.5 * F.cross_entropy(out.side_logits[tr], asb[tr])
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += float(loss.detach())
        print(f"BC epoch {epoch+1}/{epochs} loss={tot/max(1,n_batches):.4f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=pathlib.Path,
                    default=pathlib.Path("/home/legrandmonarqque/meteora-data/synthetic_v2_500gb"))
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "oracle_pilot")
    ap.add_argument("--panels", type=int, default=500)
    ap.add_argument("--val-panels", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--fee-scale", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ds = PanelDataset(args.data, fee_scale=args.fee_scale)
    rng = np.random.default_rng(args.seed + 9137)
    perm = rng.permutation(len(ds))
    n_val = args.val_panels
    val_panels = [ds[int(i)] for i in perm[:n_val]]
    train_idx = perm[n_val:n_val + args.panels]
    print("panels total", len(ds), "train", len(train_idx), "val", n_val, flush=True)

    t0 = time.time()
    data, train_infos = collect(ds, train_idx, args.panels)
    print("oracle train done", round(time.time() - t0, 1), "s", flush=True)

    val_steps = []
    val_infos = []
    for i in range(n_val):
        steps, info = run_oracle_episode(val_panels[i])
        val_infos.append(info); val_steps.extend(steps)
    oracle_val = summarize(val_infos)
    print("ORACLE VAL", json.dumps(oracle_val), flush=True)

    model = PortfolioPolicy().to(device)
    train_bc(model, data, device, epochs=args.epochs, batch=args.batch)
    bc_val = evaluate_policy(model, val_panels, device)
    print("BC VAL", json.dumps(bc_val), flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "config": {"params": model.param_count()}},
               args.out / "bc_oracle.pt")
    results = {"train_panels": len(train_idx), "val_panels": n_val,
               "train_oracle": summarize(train_infos), "oracle_val": oracle_val,
               "bc_val": bc_val, "params": model.param_count()}
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    lines = ["# Pilote oracle hindsight dynamique", "",
             f"- panels train : {len(train_idx)}",
             f"- panels val : {n_val}",
             f"- params : {model.param_count()}",
             "", "| Politique | Equite | Ret % | Median % | DD % | Positifs | Worst5 % | Repos | Switches | Fees |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in (("oracle", oracle_val), ("BC 1 epoch", bc_val)):
        lines.append(f"| {name} | {r['equity']:.4f} | {r['ret_pct']:+.2f} | {r['median_ret_pct']:+.2f} | "
                     f"{r['dd_pct']:.1f} | {r['positive_pct']:.1f}% | {r['worst5_ret_pct']:+.1f} | "
                     f"{r['reps']:.1f} | {r['switches']:.1f} | {r['fees']:.4f} |")
    (args.out / "README.md").write_text("\n".join(lines) + "\n")
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
