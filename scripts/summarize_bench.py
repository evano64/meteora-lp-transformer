"""Resume lisible du benchmark top tokens (runs/bench_top_tokens.json)."""

from __future__ import annotations

import argparse
import json
import pathlib

KEYS = (
    ("transformer", "transformer"),
    ("fixed_range_20pct", "range fixe"),
    ("periodic_1h", "periodique 1 h"),
    ("out_of_range_rebalance", "hors range"),
    ("random", "aleatoire"),
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--path", type=pathlib.Path, default=pathlib.Path("runs/bench_top_tokens.json"))
    args = parser.parse_args()
    report = json.loads(args.path.read_text())
    rows = []
    for token in report.get("tokens", []):
        if "transformer" not in token:
            rows.append(f"| {token.get('name','?')} | — | — | — | — | — | — | — | — | — |")
            continue
        best_name, best_value = max(
            ((label, token[key]["final_usd_median"]) for key, label in KEYS),
            key=lambda item: item[1],
        )
        rows.append(
            "| {name} | {days:.2f} | {drop:+.1f} % | {tr:.2f} $ | {hodl:.2f} $ | {best} ({bestv:.2f} $) | "
            "{fees:.2f} $ | {repos:.0f} | {ir:.1f} % | {dd:.1f} % |".format(
                name=token["name"],
                days=token["days"],
                drop=token["drop_pct"],
                tr=token["transformer"]["final_usd_median"],
                hodl=token["transformer"]["hodl_usd_mean"],
                best=best_name,
                bestv=best_value,
                fees=token["transformer"]["fees_usd_mean"],
                repos=token["transformer"]["repositions_mean"],
                ir=token["transformer"]["in_range_pct_mean"],
                dd=token["transformer"]["max_drawdown_pct_mean"],
            )
        )
    print("| Token | Jours | Variation post-ATH | Transformer | HODL | Meilleure politique | Frais | Repos | Dans le range | Drawdown |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for row in rows:
        print(row)
    print()
    aggregate = report.get("aggregate", {})
    if aggregate:
        print("| Politique | Final median par token | Moyenne | % tokens rentables | Frais medians | Repos medians | Dans le range median |")
        print("|---|---|---|---|---|---|---|")
        for key, label in KEYS:
            data = aggregate.get(key, {})
            print(
                "| {label} | {median:.2f} $ | {mean:.2f} $ | {prof:.1f} % | {fees:.2f} $ | {repos:.0f} | {ir:.1f} % |".format(
                    label=label,
                    median=data.get("median_token_final_usd", 0.0),
                    mean=data.get("mean_token_final_usd", 0.0),
                    prof=data.get("pct_tokens_profitable", 0.0),
                    fees=data.get("median_fees_usd", 0.0),
                    repos=data.get("median_repositions", 0.0),
                    ir=data.get("median_in_range_pct", 0.0),
                )
            )
        wins = aggregate.get("transformer", {})
        for key, label in KEYS[1:]:
            print(f"transformer > {label}: {wins.get(f'wins_vs_{key}', '?')} / {aggregate.get('tokens_complete', '?')}")


if __name__ == "__main__":
    main()
