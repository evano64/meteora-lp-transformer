"""Compare deux benchmarks top tokens (v4 vs fine-tune)."""

from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

POLICIES = ("transformer", "fixed_range_20pct", "periodic_1h", "out_of_range_rebalance", "random")
TRAINED = {"TTWO-SOL", "SPCX-SOL", "DacityCoin-SOL", "cbBTC-SOL", "STONK-SOL", "ANTHROPIC-SOL"}
HOLDOUT = {"HYPE-SOL", "MET-SOL"}
CONTROL = {"GTA6-SOL", "mihao-SOL"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=pathlib.Path, default=pathlib.Path("runs/bench_top_tokens.json"))
    parser.add_argument("--new", type=pathlib.Path, required=True)
    args = parser.parse_args()
    base = json.loads(args.base.read_text())
    new = json.loads(args.new.read_text())
    new_by_name = {token["name"]: token for token in new["tokens"]}
    print("| Token | Groupe | v4 | fine-tune | Delta | HODL | Meilleure base | Meilleur fine-tune |")
    print("|---|---|---|---|---|---|---|---|")
    deltas = []
    for token in base["tokens"]:
        name = token["name"]
        if name not in new_by_name or "transformer" not in new_by_name[name]:
            continue
        other = new_by_name[name]
        old = token["transformer"]["final_usd_median"]
        fresh = other["transformer"]["final_usd_median"]
        delta = fresh - old
        deltas.append(delta)
        group = "entraîné" if name in TRAINED else ("holdout" if name in HOLDOUT else ("contrôle" if name in CONTROL else "autre"))
        best_old = max(token[key]["final_usd_median"] for key in POLICIES)
        best_new = max(other[key]["final_usd_median"] for key in POLICIES)
        print(
            f"| {name} | {group} | {old:.2f} $ | {fresh:.2f} $ | {delta:+.2f} $ | "
            f"{token['transformer']['hodl_usd_mean']:.2f} $ | {best_old:.2f} $ | {best_new:.2f} $ |"
        )
    print()
    print(f"Delta médian: {np.median(deltas):+.2f} $ | delta moyen: {np.mean(deltas):+.2f} $ | "
          f"améliorés: {sum(d > 0 for d in deltas)}/{len(deltas)}")
    for group, names in (("entraînés", TRAINED), ("holdout", HOLDOUT), ("contrôles", CONTROL)):
        values = []
        for token in base["tokens"]:
            name = token["name"]
            if name in names and name in new_by_name:
                values.append(new_by_name[name]["transformer"]["final_usd_median"] - token["transformer"]["final_usd_median"])
        if values:
            print(f"{group}: delta médian {np.median(values):+.2f} $ |delta| min {min(values):+.2f} $ max {max(values):+.2f} $")
    for label, report in (("v4", base), ("fine-tune", new)):
        row = report.get("aggregate", {}).get("transformer", {})
        print(f"{label}: médiane {row.get('median_token_final_usd')} $ | moyenne {row.get('mean_token_final_usd')} $ | "
              f"rentables {row.get('pct_tokens_profitable')} % | range médian {row.get('median_in_range_pct')} %")


if __name__ == "__main__":
    main()
