"""Rapport propre sur les bins GTA6 a partir du snapshot on-chain actuel.

Ce script ne reconstruit pas l'historique : il nettoie et analyse le snapshot
des BinArray (supply, amounts, prix par bin). Pour l'historique exact, il faut
les evenements add/remove/swap (datastore.sh).
"""

from __future__ import annotations

import json
import math
import pathlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
BINS = ROOT / "runs" / "gta6_bins.json"
META = ROOT / "runs" / "gta6_meta.json"
OHLCV = ROOT / "runs" / "gta6_ohlcv_5m.json"
OUT_JSON = ROOT / "runs" / "gta6_bins_report.json"
OUT_MD = ROOT / "runs" / "gta6_bins_report.md"


def price_ui(bin_id: int, bin_step: int, decimals: int) -> float:
    bps = (bin_step << 64) // 10_000
    # price Q64.64 = (1 + bps/2^64)^bin_id
    raw = (1.0 + bps / (1 << 64)) ** bin_id
    return raw / (10 ** (9 - decimals))


def main() -> None:
    meta = json.loads(META.read_text())
    raw = json.loads(BINS.read_text())
    rows = json.loads(OHLCV.read_text())
    bin_step = int(meta["bin_step"])
    decimals = 9
    bins = []
    for key, (amount_x, amount_y, supply) in raw.items():
        value = int(supply) >> 64
        if value <= 0:
            continue
        bin_id = int(key)
        bins.append(
            {
                "bin_id": bin_id,
                "price": price_ui(bin_id, bin_step, decimals),
                "amount_x": int(amount_x),
                "amount_y": int(amount_y),
                "supply": int(supply),
                "value_sol": value / 1e9,
            }
        )
    bins.sort(key=lambda row: row["bin_id"])
    values = np.array([row["value_sol"] for row in bins])
    closes = np.array([float(row["close"]) for row in rows])
    highs = np.array([float(row["high"]) for row in rows])
    ath_price = float(highs.max())
    end_price = float(closes[-1])
    start_price = float(rows[0]["close"])
    ath_bin = math.floor(math.log(ath_price) / math.log1p(bin_step / 1e4))
    end_bin = math.floor(math.log(end_price) / math.log1p(bin_step / 1e4))
    start_bin = math.floor(math.log(start_price) / math.log1p(bin_step / 1e4))

    def bins_between(low: int, high: int) -> list[dict]:
        return [row for row in bins if low <= row["bin_id"] <= high]

    ath_range = bins_between(end_bin, ath_bin)
    current_pos = bins_between(end_bin - 35, end_bin + 34)
    total = float(values.sum())
    agent_value = 100.0 / 71.9 - 0.2  # trading SOL ~1.19
    share_range = agent_value / (sum(row["value_sol"] for row in ath_range) + agent_value) if ath_range else 0.0
    share_current = agent_value / (sum(row["value_sol"] for row in current_pos) + agent_value) if current_pos else 0.0

    report = {
        "source": "snapshot on-chain actuel (BinArray), pas historique",
        "bin_step": bin_step,
        "bins_nonzero": len(bins),
        "total_value_sol": round(total, 3),
        "value_sol_mean": round(float(values.mean()), 4),
        "value_sol_median": round(float(np.median(values)), 4),
        "value_sol_p25": round(float(np.percentile(values, 25)), 4),
        "value_sol_p75": round(float(np.percentile(values, 75)), 4),
        "value_sol_max": round(float(values.max()), 4),
        "bin_id_min": bins[0]["bin_id"],
        "bin_id_max": bins[-1]["bin_id"],
        "price_min": bins[0]["price"],
        "price_max": bins[-1]["price"],
        "ath_price": ath_price,
        "ath_bin": ath_bin,
        "start_price": start_price,
        "start_bin": start_bin,
        "end_price": end_price,
        "end_bin": end_bin,
        "bins_crossed_ath_to_end": ath_bin - end_bin,
        "bins_in_ath_to_end": len(ath_range),
        "value_in_ath_to_end_sol": round(sum(row["value_sol"] for row in ath_range), 3),
        "bins_current_70": len(current_pos),
        "value_current_70_sol": round(sum(row["value_sol"] for row in current_pos), 3),
        "agent_value_sol": round(agent_value, 4),
        "agent_share_range_ath": round(share_range, 6),
        "agent_share_current_70": round(share_current, 6),
        "top_bins": sorted(bins, key=lambda row: -row["value_sol"])[:10],
    }
    OUT_JSON.write_text(json.dumps(report, indent=2))
    lines = [
        "# GTA6 — rapport bins (snapshot actuel)",
        "",
        "**Ce n'est pas l'historique.** C'est le snapshot des BinArray au moment du fetch.",
        "",
        f"- Bins non nuls : **{len(bins)}**",
        f"- Valeur totale : **{total:.2f} SOL**",
        f"- Valeur par bin : médiane **{np.median(values):.3f} SOL**, moyenne **{values.mean():.3f}**, max **{values.max():.2f}**",
        f"- Plage de bins : {bins[0]['bin_id']} → {bins[-1]['bin_id']}",
        f"- Prix : {bins[0]['price']:.6e} → {bins[-1]['price']:.6e}",
        f"- ATH (high) : {ath_price:.6e} (bin {ath_bin})",
        f"- Début chart : {start_price:.6e} (bin {start_bin})",
        f"- Fin chart : {end_price:.6e} (bin {end_bin})",
        f"- Bins traversés ATH → fin : **{ath_bin - end_bin}**",
        f"- Bins avec liquidité actuelle dans cette plage : **{len(ath_range)}**, valeur **{sum(r['value_sol'] for r in ath_range):.2f} SOL**",
        f"- Position 70 bins autour du prix final : valeur réelle **{sum(r['value_sol'] for r in current_pos):.2f} SOL**",
        "",
        f"Avec 1,19 SOL d'agent, part de frais si volume uniforme sur la plage ATH→fin : **{100*share_range:.2f}%**.",
        f"Avec 1,19 SOL autour du prix final : **{100*share_current:.2f}%**.",
        "",
        "## Top 10 bins",
        "",
        "| bin | prix | valeur SOL | supply |",
        "|---|---|---|---|",
    ]
    for row in report["top_bins"]:
        lines.append(f"| {row['bin_id']} | {row['price']:.6e} | {row['value_sol']:.2f} | {row['supply']} |")
    lines += [
        "",
        "## Limite",
        "",
        "Le snapshot ne dit pas qui fournissait quoi pendant la baisse. Pour le test exact, il faut les événements add/remove/swap par bin (datastore.sh).",
    ]
    OUT_MD.write_text("\n".join(lines) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "top_bins"}, indent=2))
    print(f"ecrit {OUT_JSON} et {OUT_MD}")


if __name__ == "__main__":
    main()
