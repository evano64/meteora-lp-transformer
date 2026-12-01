#!/usr/bin/env python3
"""Transfer fine-tune du selecteur de production sur les features v2.

On garde les 5 membres de production, on etend la premiere couche de 18 a 53
features (les 18 premieres colonnes sont copiees, les nouvelles sont a zero),
puis on fine-tune a faible LR sur les memes labels. Le modele demarre donc
exactement au niveau de production et peut seulement apprendre des nouvelles
features s'il y a un gain.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import zlib

import numpy as np
import torch
import torch.nn.functional as F

ROOT = pathlib.Path("/home/legrandmonarqque/meteora-lp-transformer")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import selector_portfolio as sp  # noqa: E402
import finetune_selector_cost as fsc  # noqa: E402

CACHE = ROOT / "runs" / "finetune_selector_cost" / "cache"
PROD = ROOT / "runs" / "best_fee_corrected" / "selector_ensemble_5m.pt"
TP, SL = 2.0, -0.5


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "selector_v2_transfer")
    ap.add_argument("--cost", type=float, default=0.05)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--device", default="auto")
    return ap.parse_args()


def expand_member(member, new_n, Xtr):
    base = np.asarray(member["x_mean"], np.float32)
    mean_rest = Xtr[:, len(base):].mean(0).astype(np.float32)
    std_rest = (Xtr[:, len(base):].std(0) + 1e-6).astype(np.float32)
    xm = np.concatenate([base, mean_rest])
    xs = np.concatenate([np.asarray(member["x_std"], np.float32), std_rest])
    old = member["model"]
    state = {k: v.detach().clone() for k, v in old.items()}
    w = old["trunk.0.weight"]
    new_w = torch.zeros((w.shape[0], new_n), dtype=w.dtype)
    new_w[:, :w.shape[1]] = w
    state["trunk.0.weight"] = new_w
    model = sp.Selector(new_n)
    model.load_state_dict(state)
    return model, xm, xs


def train_fold(init_model, xm, xs, Xtr, y, yt, yd, tr, va, args, device, seed):
    torch.manual_seed(seed)
    model = init_model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    xm_t = torch.from_numpy(xm).to(device)
    xs_t = torch.from_numpy(xs).to(device)
    Xtr_t = torch.from_numpy(Xtr).to(device)
    y_t = torch.from_numpy(y).to(device)
    yt_t = torch.from_numpy(yt).to(device)
    yd_t = torch.from_numpy(yd).to(device)
    rng = np.random.default_rng(seed)
    tr_idx = np.nonzero(tr)[0]
    va_idx = np.nonzero(va)[0]
    best = None
    best_state = None
    bad = 0
    for epoch in range(args.epochs):
        model.train()
        order = rng.permutation(tr_idx)
        total = 0.0
        for start in range(0, len(order), args.batch):
            idx = order[start:start + args.batch]
            xb = torch.clamp((Xtr_t[idx] - xm_t) / xs_t, -10, 10)
            pn, pt, pd = model(xb)
            loss = (F.mse_loss(pn, y_t[idx])
                    + 0.5 * F.binary_cross_entropy_with_logits(pt, yt_t[idx])
                    + 0.5 * F.binary_cross_entropy_with_logits(pd, yd_t[idx]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.detach()) * len(idx)
        model.eval()
        with torch.no_grad():
            xv = torch.clamp((Xtr_t[va_idx] - xm_t) / xs_t, -10, 10)
            pn, pt, pd = model(xv)
            val = float(F.mse_loss(pn, y_t[va_idx])
                        + 0.5 * F.binary_cross_entropy_with_logits(pt, yt_t[va_idx])
                        + 0.5 * F.binary_cross_entropy_with_logits(pd, yd_t[va_idx]))
        print(f"  epoch {epoch+1:02d} train={total/len(tr_idx):.5f} val={val:.5f}", flush=True)
        if best is None or val < best - 1e-6:
            best = val
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= args.patience:
                break
    return best_state, best


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.set_num_threads(4)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print("device", device, flush=True)
    Xtr = np.load(CACHE / "X_train_v2.npy")
    Xte = np.load(CACHE / "X_test_v2.npy")
    rows_tr = json.load(open(CACHE / "rows_train_v2.json"))
    rows_te = json.load(open(CACHE / "rows_test_v2.json"))
    labels = json.load(open(ROOT / "runs" / "best_fee_corrected" / "train_labels_v2.json"))["per_episode"]["PPO no-partial"]
    actuals = {int(x["index"]): (float(x.get("net_pct") or 0.0), int(x.get("repositions") or 0))
               for x in json.load(open(ROOT / "runs" / "eval" / "autowidth5m_all_auto_width_center_if_possible_partial_total.json"))["rows"]
               if not x.get("skipped")}
    net = np.asarray([float(labels[str(r["index"])].get("net_pct") or 0.0) for r in rows_tr], np.float32)
    reps = np.asarray([int(labels[str(r["index"])].get("repositions") or 0) for r in rows_tr], np.float32)
    y = np.clip(net - args.cost * reps, SL, TP).astype(np.float32)
    yt = (y >= 1.0).astype(np.float32)
    yd = (y <= -0.5).astype(np.float32)
    pools = np.asarray([str(r["pool"]) for r in rows_tr])
    fold_id = np.asarray([zlib.crc32(p.encode()) % 5 for p in pools], np.int64)
    print("X", Xtr.shape, Xte.shape, flush=True)
    prod = torch.load(PROD, map_location="cpu", weights_only=False)
    members = []
    for fold in range(5):
        tr = fold_id != fold
        va = fold_id == fold
        print(f"fold {fold}: train={int(tr.sum())} val={int(va.sum())}", flush=True)
        init, xm, xs = expand_member(prod["members"][fold], Xtr.shape[1], Xtr[tr])
        state, val = train_fold(init, xm, xs, Xtr, y, yt, yd, tr, va, args, device, fold)
        members.append({"model": state, "x_mean": xm.astype(np.float32), "x_std": xs.astype(np.float32), "val_loss": float(val)})
    args.out.mkdir(parents=True, exist_ok=True)
    ckpt = {"members": members, "feature_names": []}
    torch.save(ckpt, args.out / "selector.pt")
    print("saved", args.out / "selector.pt", flush=True)
    for c in (0.01, 0.05, 0.10):
        print("V2", json.dumps(fsc.eval_portfolio(ckpt, Xte, rows_te, actuals, c), indent=1), flush=True)
    for c in (0.01, 0.05, 0.10):
        print("PROD", json.dumps(fsc.eval_portfolio(prod, Xte[:, :18], rows_te, actuals, c), indent=1), flush=True)


if __name__ == "__main__":
    main()
