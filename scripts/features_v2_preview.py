"""Apercu des features v2 sur un pool du dataset reel.

Le script charge ``runs/selected_dataset/manifest.json`` et un fichier token,
reconstruit une position synthetique (50/50, centree a l'ouverture) et affiche
les statistiques des 46 features sur la fenetre. Les bins on-chain sont un
snapshot statique : la concentration de liquidite est donc illustrative, pas un
backtest de la liquidite historique.

Les prix et volumes du dataset sont en USD ; ils sont convertis en SOL avec le
ratio implicite ``tvl_usd / tvl_sol`` du manifeste pour rester coherents avec
``tvl_sol`` et ``floor_value``.

Usage :
    python scripts/features_v2_preview.py
    python scripts/features_v2_preview.py --pool GuPbekwP9MqB23CghhiMQZTaigPdUJooovo1neCErhM8
    python scripts/features_v2_preview.py --name GATO --bars 1000 --capital-sol 20
    python scripts/features_v2_preview.py --csv runs_agent/features_v2_preview.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.features_v2 import (  # noqa: E402
    FEATURE_GROUPS,
    FEATURE_NAMES_V2,
    FeatureExtractorV2,
    MarketState,
    PositionState,
    estimate_entry_cost_sol,
    normalize_features,
)

DEFAULT_DATASET = ROOT / "runs" / "selected_dataset"
DEFAULT_SOL_PRICE = 71.9
BARS_PER_DAY = 288


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        type=pathlib.Path,
        default=DEFAULT_DATASET,
        help="repertoire contenant manifest.json et tokens/",
    )
    parser.add_argument("--pool", default=None, help="adresse du pool")
    parser.add_argument("--name", default=None, help="nom du token")
    parser.add_argument("--bars", type=int, default=500, help="nombre de bougies")
    parser.add_argument(
        "--open-bar", type=int, default=48, help="bougie d'ouverture (defaut: 48)"
    )
    parser.add_argument("--width-bins", type=int, default=20, help="largeur en bins")
    parser.add_argument(
        "--capital-sol", type=float, default=10.0, help="capital de la position en SOL"
    )
    parser.add_argument(
        "--csv", type=pathlib.Path, default=None, help="export CSV optionnel"
    )
    return parser.parse_args()


def load_manifest(path: pathlib.Path) -> tuple[dict, list[dict]]:
    manifest_path = path / "manifest.json"
    if not manifest_path.exists():
        raise SystemExit(f"manifest introuvable: {manifest_path}")
    data = json.loads(manifest_path.read_text())
    tokens = [
        token
        for token in data.get("tokens", [])
        if token.get("file") and (path / token["file"]).exists()
    ]
    if not tokens:
        raise SystemExit(f"aucun token exploitable dans {manifest_path}")
    return data.get("meta", {}), tokens


def select_token(tokens: list[dict], pool: str | None, name: str | None) -> dict:
    if pool:
        for token in tokens:
            if token.get("pool") == pool:
                return token
        raise SystemExit(f"pool absent du manifeste: {pool}")
    if name:
        lowered = name.lower()
        for token in tokens:
            if str(token.get("name", "")).lower() == lowered:
                return token
        raise SystemExit(f"token absent du manifeste: {name}")
    # Premier token avec une TVL et assez de bougies pour les lags 48.
    for token in tokens:
        if float(token.get("tvl_sol", 0.0)) > 0:
            return token
    return tokens[0]


def implied_sol_price(token: dict) -> float:
    tvl_usd = float(token.get("tvl_usd", 0.0) or 0.0)
    tvl_sol = float(token.get("tvl_sol", 0.0) or 0.0)
    if tvl_usd > 0 and tvl_sol > 0:
        return tvl_usd / tvl_sol
    return DEFAULT_SOL_PRICE


def bin_values_sol(raw_bins: dict, quote_scale: float = 1e9) -> dict[int, float]:
    """Convertit les bins bruts en liquidite valorisee SOL.

    ``supply >> 64`` est la valeur Y equivalente en unites brutes de cotation
    (convention du projet) ; ``quote_scale`` vaut 1e9 pour une cotation SOL.
    """
    output: dict[int, float] = {}
    for key, value in raw_bins.items():
        try:
            bin_id = int(key)
            supply = float(value[2]) if isinstance(value, (list, tuple)) else float(value)
        except (TypeError, ValueError, IndexError, OverflowError):
            continue
        liquid = supply / float(1 << 64) / quote_scale
        if math.isfinite(liquid) and liquid > 0:
            output[bin_id] = liquid
    return output


def active_bin(price_sol: float, decimals: int, bin_step: int) -> int | None:
    if price_sol <= 0 or bin_step <= 0:
        return None
    raw_price = price_sol * 10.0 ** (9 - decimals)
    return int(math.floor(math.log(raw_price) / math.log1p(bin_step / 10_000.0)))


def summary_rows(vectors: list[dict[str, float]]) -> list[tuple[str, float, float, float, float]]:
    rows = []
    for name in FEATURE_NAMES_V2:
        values = np.array([vector[name] for vector in vectors], dtype=np.float64)
        rows.append(
            (
                name,
                float(values.min()),
                float(values.max()),
                float(values.mean()),
                float(values[-1]),
            )
        )
    return rows


def print_summary(rows: list[tuple[str, float, float, float, float]]) -> None:
    by_name = {row[0]: row for row in rows}
    width = max(len(name) for name in FEATURE_NAMES_V2)
    print(f"{'feature':<{width}} {'min':>12} {'max':>12} {'mean':>12} {'last':>12}")
    print("-" * (width + 52))
    for group, names in FEATURE_GROUPS.items():
        print(f"[{group}]")
        for name in names:
            _, minimum, maximum, mean, last = by_name[name]
            print(
                f"{name:<{width}} {minimum:>12.6g} {maximum:>12.6g} "
                f"{mean:>12.6g} {last:>12.6g}"
            )


def write_csv(
    path: pathlib.Path,
    vectors: list[dict[str, float]],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["bar", *FEATURE_NAMES_V2])
        for index, vector in enumerate(vectors):
            writer.writerow([index, *(vector[name] for name in FEATURE_NAMES_V2)])


def main() -> None:
    args = parse_args()
    meta, tokens = load_manifest(args.dataset)
    token = select_token(tokens, args.pool, args.name)
    payload = json.loads((args.dataset / token["file"]).read_text())
    bars = payload.get("bars") or []
    if not bars:
        raise SystemExit("le fichier token ne contient pas de bougies")

    raw_bins = payload.get("raw_bins") or token.get("raw_bins") or {}
    bin_step = int(token.get("bin_step", payload.get("bin_step", 0)) or 0)
    decimals = int(token.get("decimals", payload.get("decimals", 6)) or 6)
    fee_rate = float(token.get("fee_rate", payload.get("fee_rate", 0.0)) or 0.0)
    tvl_sol = float(token.get("tvl_sol", payload.get("tvl_sol", 0.0)) or 0.0)
    sol_price = implied_sol_price(token)
    bins = bin_values_sol(raw_bins)

    n_bars = min(max(2, args.bars), len(bars))
    if n_bars <= 48:
        raise SystemExit("--bars doit etre > 48 pour les rendements 48 bougies")
    open_bar = min(max(0, args.open_bar), n_bars - 1)
    width = max(1, min(70, args.width_bins))
    capital = max(1e-9, args.capital_sol)

    extractor = FeatureExtractorV2(default_capital_sol=capital)
    vectors: list[dict[str, float]] = []
    position: PositionState | None = None
    token_amount = 0.0
    sol_amount = 0.0
    pending_fee_sol = 0.0
    entry_cost = 0.0
    lower = upper = 0
    in_range_now = False

    for index in range(n_bars):
        bar = bars[index]
        close_usd = float(bar.get("close", 0.0) or 0.0)
        high_usd = float(bar.get("high", close_usd) or close_usd)
        volume_usd = float(bar.get("volume", 0.0) or 0.0)
        price_sol = close_usd / sol_price if sol_price > 0 else 0.0
        high_sol = high_usd / sol_price if sol_price > 0 else price_sol
        volume_sol = max(0.0, volume_usd / sol_price) if sol_price > 0 else 0.0
        timestamp = float(token.get("window_start", 0) or 0) + index * 300.0
        active = active_bin(price_sol, decimals, bin_step)

        if index == open_bar and not math.isnan(price_sol) and price_sol > 0:
            lower = active - width // 2 if active is not None else 0
            upper = lower + width - 1
            token_amount = (capital / 2.0) / price_sol
            sol_amount = capital / 2.0
            entry_cost = estimate_entry_cost_sol(
                width, n_new_bin_arrays=max(1, math.ceil(width / 70))
            )
            in_range_now = active is not None and lower <= active <= upper

        if index >= open_bar and lower <= upper:
            in_range_now = active is not None and lower <= active <= upper
            # Frais estimes : part de la position dans la TVL, plafonnee a 100 %.
            position_value = token_amount * price_sol + sol_amount
            share = min(1.0, position_value / tvl_sol) if tvl_sol > 0 else 0.0
            pending_fee_sol += max(0.0, fee_rate * volume_sol * share)
            equity = position_value + pending_fee_sol
            pnl_sol = equity - capital
            position = PositionState(
                lower_bin=lower,
                upper_bin=upper,
                width=width,
                token_amount=token_amount,
                sol_amount=sol_amount,
                pending_fee_sol=pending_fee_sol,
                wallet_token=0.0,
                wallet_sol=0.0,
                equity_sol=equity,
                entry_cost_sol=entry_cost,
                capital_sol=capital,
                pnl_sol=pnl_sol,
                opened_bars=float(index - open_bar),
                in_range=in_range_now,
            )
        else:
            position = PositionState(
                capital_sol=capital,
                wallet_sol=capital,
                equity_sol=capital,
                pnl_sol=0.0,
            )

        features = extractor.update(
            MarketState(
                price=price_sol,
                volume_sol=volume_sol,
                tvl_sol=tvl_sol,
                fee_rate=fee_rate,
                bin_step=bin_step,
                active_bin=active,
                bins=bins,
                high=high_sol,
                timestamp=timestamp,
            ),
            position=position,
        )
        vectors.append(features.as_dict())

    rows = summary_rows(vectors)
    print(f"Dataset          : {args.dataset}")
    print(f"Pool             : {payload.get('pool', token.get('pool'))}")
    print(f"Token            : {token.get('name', '?')} ({token.get('split', '?')})")
    print(f"Bougies          : {n_bars} (ouverture a {open_bar})")
    print(f"Bin step         : {bin_step} | decimals: {decimals} | bins snapshot: {len(bins)}")
    print(f"Fee rate         : {fee_rate:.6g} | TVL: {tvl_sol:.2f} SOL")
    print(f"Prix SOL implicite: {sol_price:.2f} USD")
    print(f"Capital          : {capital:.4g} SOL | largeur: {width} bins")
    print(f"Meta             : {meta.get('source', 'n/a')}")
    print()
    print_summary(rows)

    regimes = {
        regime: sum(vector[f"regime_{regime}"] for vector in vectors) / len(vectors)
        for regime in ("calm", "range", "trend", "crash")
    }
    last_vector = vectors[-1]
    normalized = normalize_features(last_vector)
    print()
    print("Regime (part des bougies):")
    for regime, fraction in regimes.items():
        print(f"  {regime:<6} {fraction:6.2%}")
    print()
    print(
        "Normalisation par defaut (derniere bougie): "
        f"min={normalized.min():.3f} max={normalized.max():.3f} "
        f"nan={int((~np.isfinite(normalized)).sum())}"
    )
    non_finite = sum(
        1
        for vector in vectors
        for value in vector.values()
        if not math.isfinite(value)
    )
    print(f"Valeurs non finies dans les {len(vectors)} vecteurs: {non_finite}")
    print("Dernieres valeurs cles:")
    for name in (
        "ret_1",
        "ret_12",
        "ret_48",
        "drawdown_recent",
        "vol_fast",
        "vol_slow",
        "turnover_24h",
        "fee_yield_24h",
        "liq_near_frac",
        "pos_dist_active_bins",
        "pos_side",
        "pnl_cum",
        "pnl_drawdown",
        "time_since_open",
        "trend_strength",
    ):
        print(f"  {name:<24} {last_vector[name]: .6g}")

    if args.csv is not None:
        write_csv(args.csv, vectors)
        print(f"\nCSV ecrit: {args.csv}")


if __name__ == "__main__":
    main()
