#!/usr/bin/env python3
"""Test rapide de regles simples sur panels synthetiques held-out."""
from __future__ import annotations

import pathlib
import sys
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from meteora_lp.portfolio_env import PanelDataset, VecPortfolioEnv  # noqa: E402


def summarize(infos):
    eq = np.asarray([i["equity"] for i in infos], np.float32)
    dd = np.asarray([i["max_dd"] for i in infos], np.float32)
    ret = 100.0 * (eq - 1.0)
    return dict(eq=float(eq.mean()), ret=float(ret.mean()), med=float(np.median(ret)),
                dd=float(100.0 * dd.mean()), pos=float((ret > 0).mean() * 100),
                worst5=float(np.percentile(ret, 5)),
                reps=float(np.mean([i["reps"] for i in infos])),
                sw=float(np.mean([i["switches"] for i in infos])),
                out=float(np.mean([i["out_steps"] for i in infos])),
                fees=float(np.mean([i["fees"] for i in infos])))


def run(panels, mode, fee_thr=0.0, vol_thr=1.0, force_open=True, horizon=288):
    env = VecPortfolioEnv(panels)
    cand, glob = env.reset()
    for t in range(horizon):
        b, k = cand.shape[0], cand.shape[1]
        has = glob[:, 0] > 0.5
        inr = glob[:, 1] > 0.5
        cur = cand[:, :, 16].argmax(1)
        fees = cand[:, :, 15]
        best = fees.argmax(1)
        best_fee = fees[np.arange(b), best]
        vol4 = cand[:, :, 4]
        tax = cand[:, :, 10]
        risky_best = ((cand[np.arange(b), best, 11] > 0.5) | (cand[np.arange(b), best, 12] > 0.5)
                      | (vol4[np.arange(b), best] > vol_thr) | (tax[np.arange(b), best] > 0.3))
        risky_cur = ((cand[np.arange(b), cur, 11] > 0.5) | (cand[np.arange(b), cur, 12] > 0.5)
                     | (vol4[np.arange(b), cur] > vol_thr) | (tax[np.arange(b), cur] > 0.3))
        a_type = np.zeros(b, np.int64)
        if mode == "cash":
            a_type[:] = 3
        elif mode == "open_withdraw_out":
            if t == 0:
                a_type[:] = 1
            else:
                a_type[has & ~inr] = 3
                a_type[~has] = 3
        elif mode == "selective":
            if t == 0:
                a_type[:] = np.where((best_fee > fee_thr) & ~risky_best, 1, 3)
            else:
                a_type[~has] = 3
                a_type[has & ~inr] = 3
                a_type[has & risky_cur] = 3
        elif mode == "selective_rep":
            if t == 0:
                a_type[:] = np.where((best_fee > fee_thr) & ~risky_best, 1, 3)
            else:
                a_type[~has] = 3
                a_type[has & ~inr & (best_fee > fee_thr) & ~risky_best] = 2
                a_type[has & ~inr & ~((best_fee > fee_thr) & ~risky_best)] = 3
                a_type[has & risky_cur] = 3
        elif mode == "always_keep":
            if t == 0:
                a_type[:] = 1
        else:
            raise ValueError(mode)
        a_cand = np.where(a_type == 2, best, np.where(a_type == 1, best, 0))
        a_w = np.where((a_type == 1) | (a_type == 2), 4, 0)
        a_s = np.where((a_type == 1) | (a_type == 2), 2, 0)
        cand, glob, _, done, infos = env.step(a_type, a_cand, a_w, a_s)
        if done.all():
            break
    return summarize(infos)


def main():
    ds = PanelDataset("/home/legrandmonarqque/meteora-data/synthetic_v2_500gb", max_panels=5000)
    rng = np.random.default_rng(9137)
    perm = rng.permutation(len(ds))
    panels = [ds[int(i)] for i in perm[:64]]
    print("panels", len(panels))
    rows = {}
    rows["cash"] = run(panels, "cash")
    rows["open_withdraw_out"] = run(panels, "open_withdraw_out")
    rows["always_keep"] = run(panels, "always_keep")
    for fee_thr in (0.0, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4, 8e-4, 1e-3):
        for vol_thr in (0.08, 0.12, 1.0):
            key = f"sel fee>{fee_thr:.0e} vol<{vol_thr}"
            rows[key] = run(panels, "selective", fee_thr=fee_thr, vol_thr=vol_thr)
    for k, r in sorted(rows.items(), key=lambda kv: -kv[1]["ret"]):
        print(f"{k:32s} eq={r['eq']:.4f} ret={r['ret']:+.2f}% med={r['med']:+.2f}% dd={r['dd']:.1f}% pos={r['pos']:.0f}% worst5={r['worst5']:+.1f}% reps={r['reps']:.1f} sw={r['sw']:.1f} out={r['out']:.1f} fees={r['fees']:.4f}")


if __name__ == "__main__":
    main()
