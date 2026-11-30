"""Screener de pools Meteora DLMM adaptes a un petit capital (100 $).

Le classement par volume 24 h est trompeur pour un LP de 100 $ : sur une pool a
1,7 M$ de TVL, 100 $ representent 0,006 % de la liquidite. Ce script classe les
pools selon le rendement en frais **par dollar de capital**, puis penalise les
regimes dangereux (chute, drawdown, range excessif).

Sorties :
  - runs/pool_screen.json : toutes les metriques
  - runs/pool_screen.md   : tableau lisible + shortlist

Usage :
  python scripts/screen_pools.py --capital 100 --top 25
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from benchmark_top_tokens import API, SOL_MINT, SOL_PRICE, api_get, fetch_bins, fetch_ohlcv  # noqa: E402
from meteora_lp.chain import BIN_ARRAY_RENT, LAMPORTS_PER_SOL, FeeModel  # noqa: E402
from validate_onchain import IdlLayout  # noqa: E402


def fetch_universe(min_tvl: float, max_tvl: float, max_pools: int) -> list[dict]:
    """Toutes les pools SOL dans la fenetre de TVL, triees par volume 24 h."""
    pools: list[dict] = []
    page = 1
    while len(pools) < max_pools:
        params = {
            "page": page,
            "page_size": 100,
            "sort_by": "volume_24h:desc",
            "filter_by": (
                f"is_blacklisted=false && token_y={SOL_MINT} "
                f"&& tvl>={min_tvl:.0f} && tvl<={max_tvl:.0f}"
            ),
        }
        data = api_get(f"{API}/pools?{urllib.parse.urlencode(params)}")
        batch = data.get("data") or []
        if not batch:
            break
        pools.extend(batch)
        pages = int(data.get("pages") or 0)
        if page >= pages:
            break
        page += 1
        time.sleep(0.05)
    return pools[:max_pools]


def safe_float(value, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def window_value(mapping: dict | None, key: str = "24h") -> float:
    if not isinstance(mapping, dict):
        return 0.0
    return safe_float(mapping.get(key))


def ohlcv_metrics(pool: str, now: int, days: int) -> dict:
    """Metriques de prix a partir de bougies 1 h sur `days` jours."""
    start = now - days * 86400
    rows = fetch_ohlcv(pool, "1h", start, now, refresh=False)
    rows = [r for r in rows if int(r.get("timestamp", 0)) <= now]
    if len(rows) < 2:
        return {}
    closes = [safe_float(r.get("close")) for r in rows]
    highs = [safe_float(r.get("high")) for r in rows]
    lows = [safe_float(r.get("low")) for r in rows]
    if closes[-1] <= 0 or closes[-2] <= 0:
        return {}

    def ret(back: int) -> float:
        if len(closes) <= back or closes[-1 - back] <= 0:
            return 0.0
        return closes[-1] / closes[-1 - back] - 1.0

    def hi(back: int) -> float:
        return max(highs[-back:]) if len(highs) >= back else max(highs)

    def lo(back: int) -> float:
        return min(lows[-back:]) if len(lows) >= back else min(lows)

    def rng(back: int) -> float:
        base = lo(back)
        return hi(back) / base - 1.0 if base > 0 else 0.0

    def drawdown(back: int) -> float:
        top = hi(back)
        return closes[-1] / top - 1.0 if top > 0 else 0.0

    return {
        "ret_1h": ret(1),
        "ret_4h": ret(4),
        "ret_24h": ret(24),
        "range_1h": rng(1),
        "range_4h": rng(4),
        "range_24h": rng(24),
        "dd_1h": drawdown(1),
        "dd_4h": drawdown(4),
        "dd_24h": drawdown(24),
        "bars": len(rows),
    }


def bins_for_width(width_pct: float, bin_step: int) -> int:
    if bin_step <= 0:
        return 0
    step = math.log1p(bin_step / 10_000.0)
    return max(1, math.ceil(math.log1p(width_pct) / step))


def build_row(pool: dict, now: int, days: int, capital: float) -> dict | None:
    tvl = safe_float(pool.get("tvl"))
    vol24 = window_value(pool.get("volume"), "24h")
    fees24 = window_value(pool.get("fees"), "24h")
    config = pool.get("pool_config") or {}
    bin_step = int(config.get("bin_step") or 0)
    created_at = safe_float(pool.get("created_at"))
    age_days = (now - created_at / 1000.0) / 86400.0 if created_at else 0.0
    if tvl <= 0 or vol24 <= 0 or bin_step <= 0:
        return None
    fee_rate = fees24 / vol24 if vol24 > 0 else 0.0
    turnover = vol24 / tvl if tvl > 0 else 0.0
    fee_yield_day = fees24 * (capital / tvl)
    fee_yield_hour = fee_yield_day / 24.0
    cost_open = BIN_ARRAY_RENT / LAMPORTS_PER_SOL * SOL_PRICE
    break_even_hours = cost_open / fee_yield_hour if fee_yield_hour > 0 else float("inf")

    price = ohlcv_metrics(pool["address"], now, days)
    if not price:
        return None
    ret_1h = price["ret_1h"]
    ret_4h = price["ret_4h"]
    dd_1h = price["dd_1h"]
    dd_4h = price["dd_4h"]
    range_1h = price["range_1h"]

    # Penalite de risque : momentum negatif, drawdown, range intra-heure.
    risk = (
        1.0
        + 10.0 * max(0.0, -ret_1h)
        + 6.0 * max(0.0, -ret_4h)
        + 6.0 * max(0.0, -dd_1h)
        + 4.0 * max(0.0, -dd_4h)
        + 2.0 * max(0.0, range_1h - 0.10)
    )
    score = fee_yield_day / risk

    return {
        "name": pool.get("name") or "",
        "pool": pool["address"],
        "tvl_usd": round(tvl, 2),
        "volume_24h_usd": round(vol24, 2),
        "fees_24h_usd": round(fees24, 2),
        "fee_rate_pct": round(100.0 * fee_rate, 4),
        "turnover_24h": round(turnover, 3),
        "age_days": round(age_days, 1),
        "bin_step": bin_step,
        "decimals": int((pool.get("token_x") or {}).get("decimals") or 6),
        "base_fee_pct": safe_float(config.get("base_fee_pct")),
        "protocol_fee_pct": safe_float(config.get("protocol_fee_pct")),
        "price": safe_float(pool.get("current_price")),
        "fee_yield_day_usd": round(fee_yield_day, 4),
        "fee_yield_hour_usd": round(fee_yield_hour, 5),
        "break_even_hours": round(break_even_hours, 2) if math.isfinite(break_even_hours) else None,
        "cost_open_usd": round(cost_open, 2),
        "ret_1h_pct": round(100.0 * ret_1h, 2),
        "ret_4h_pct": round(100.0 * ret_4h, 2),
        "ret_24h_pct": round(100.0 * price["ret_24h"], 2),
        "dd_1h_pct": round(100.0 * dd_1h, 2),
        "dd_4h_pct": round(100.0 * dd_4h, 2),
        "range_1h_pct": round(100.0 * range_1h, 2),
        "range_4h_pct": round(100.0 * price["range_4h"], 2),
        "range_24h_pct": round(100.0 * price["range_24h"], 2),
        "bins_2pct": bins_for_width(0.02, bin_step),
        "bins_5pct": bins_for_width(0.05, bin_step),
        "score": round(score, 4),
    }


def add_bin_metrics(row: dict, layout: IdlLayout, capital: float) -> None:
    """Verifie les BinArrays existants et la liquidite autour du prix."""
    try:
        raw_bins = fetch_bins(row["pool"], layout, refresh=True)
    except Exception:
        row["bins_check"] = {"error": "fetch_bins"}
        return
    nonzero = {
        int(key): int(value[2]) >> 64
        for key, value in raw_bins.items()
        if (int(value[2]) >> 64) > 0
    }
    if not nonzero:
        row["bins_check"] = {"error": "no_bins"}
        return
    arrays = sorted({bin_id // 70 for bin_id in nonzero})
    bin_step = int(row["bin_step"])
    decimals = int(row["decimals"])
    price_raw = float(row["price"]) * (10 ** (9 - decimals))
    active = math.floor(math.log(price_raw) / math.log1p(bin_step / 10_000.0))
    width = max(2, bins_for_width(0.02, bin_step))
    lower = active - width // 2
    upper = lower + width - 1
    target_arrays = sorted({lower // 70, upper // 70})
    new_arrays = [index for index in target_arrays if index not in arrays]
    liquidity = sum(value for bin_id, value in nonzero.items() if lower <= bin_id <= upper) / 1e9
    capital_sol = capital / SOL_PRICE
    active_share = capital_sol / (liquidity + capital_sol) if capital_sol > 0 else 0.0
    tvl_share = (capital / row["tvl_usd"]) if row["tvl_usd"] > 0 else 0.0
    concentration = active_share / tvl_share if tvl_share > 0 else 0.0
    tx_cost = FeeModel().open_cost() / LAMPORTS_PER_SOL * SOL_PRICE
    cost_existing = tx_cost
    cost_new = tx_cost + len(new_arrays) * BIN_ARRAY_RENT / LAMPORTS_PER_SOL * SOL_PRICE
    row["bins_check"] = {
        "active_bin": active,
        "width_2pct_bins": width,
        "range_2pct": [lower, upper],
        "target_arrays": target_arrays,
        "existing_arrays": arrays,
        "arrays_exist": not new_arrays,
        "new_arrays": new_arrays,
        "liquidity_target_2pct_sol": round(liquidity, 3),
        "active_share_2pct_pct": round(100.0 * active_share, 3),
        "concentration_vs_tvl": round(concentration, 1),
        "cost_open_existing_usd": round(cost_existing, 4),
        "cost_open_new_usd": round(cost_new, 4),
        "warning": bool(new_arrays) or liquidity <= 0.0,
    }


def passes_filters(row: dict, args) -> bool:
    if row["volume_24h_usd"] < args.min_volume:
        return False
    if row["turnover_24h"] < args.min_turnover:
        return False
    if row["fee_rate_pct"] < 100.0 * args.min_fee_rate:
        return False
    if row["age_days"] < args.min_age:
        return False
    if row["ret_1h_pct"] < -100.0 * args.max_drop_1h:
        return False
    if row["ret_4h_pct"] < -100.0 * args.max_drop_4h:
        return False
    if row["dd_4h_pct"] < -100.0 * args.max_dd_4h:
        return False
    if row["ret_24h_pct"] < -100.0 * args.max_drop_24h:
        return False
    if row["range_1h_pct"] > 100.0 * args.max_range_1h:
        return False
    if row["fee_yield_day_usd"] < args.min_fee_yield:
        return False
    if row["bins_2pct"] < 2:
        return False
    return True


def fmt_money(value: float) -> str:
    if value >= 1_000_000:
        return f"{value / 1_000_000:.2f} M$"
    if value >= 1_000:
        return f"{value / 1_000:.1f} k$"
    return f"{value:.0f} $"


def markdown(rows: list[dict], selected: list[dict], args) -> str:
    lines = [
        "# Screener pools Meteora pour petit capital",
        "",
        f"Capital de reference : **{args.capital:.0f} $ par pool**.",
        f"Univers : TVL {fmt_money(args.min_tvl)}–{fmt_money(args.max_tvl)}, "
        f"volume 24 h >= {fmt_money(args.min_volume)}, turnover >= {args.min_turnover}x, "
        f"fee rate >= {100 * args.min_fee_rate:.2f} %.",
        "",
        "## Shortlist",
        "",
        "| # | Pool | TVL | Vol 24h | Fee rate | Turnover | Fee yield / jour | BE pire cas | 1h | 4h | DD 4h | Range 1h | Bin step | Bins 2%/5% | Score |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for i, r in enumerate(selected, 1):
        be = "—" if r["break_even_hours"] is None else f"{r['break_even_hours']:.1f} h"
        lines.append(
            f"| {i} | **{r['name']}**{' ⚠' if (r.get('bins_check') or {}).get('warning') else ''} | {fmt_money(r['tvl_usd'])} | {fmt_money(r['volume_24h_usd'])} | "
            f"{r['fee_rate_pct']:.2f} % | {r['turnover_24h']:.1f}x | {r['fee_yield_day_usd']:.2f} $ | "
            f"{be} | {r['ret_1h_pct']:+.1f} % | {r['ret_4h_pct']:+.1f} % | {r['dd_4h_pct']:+.1f} % | "
            f"{r['range_1h_pct']:.1f} % | {r['bin_step']} | {r['bins_2pct']}/{r['bins_5pct']} | {r['score']:.2f} |"
        )
    checked = [r for r in selected if r.get("bins_check")]
    if checked:
        lines += [
            "",
            "## Verification on-chain (range 2 % autour du prix)",
            "",
            "| Pool | Bin actif | Range 2% | Arrays existants | Liq cible | Part active | Concentration vs TVL |",
            "|---|---:|---|---:|---:|---:|---:|",
        ]
        for r in checked:
            bc = r["bins_check"]
            if "error" in bc:
                lines.append(f"| {r['name']} | — | — | — | — | — | — | — | — |")
                continue
            arrays = "oui" if bc["arrays_exist"] else f"non ({', '.join(map(str, bc['new_arrays']))})"
            lines.append(
                f"| {r['name']} | {bc['active_bin']} | {bc['range_2pct'][0]} → {bc['range_2pct'][1]} | "
                f"{arrays} | {bc['liquidity_target_2pct_sol']:.2f} SOL | {bc['active_share_2pct_pct']:.2f} % | "
                f"{bc['concentration_vs_tvl']:.1f}x |"
            )
    lines += [
        "",
        "## Lecture",
        "",
        "- **Fee yield / jour** : frais quotidiens estimes pour le capital, si ta part de liquidite "
        "est egale a `capital / TVL` (hypothese conservatrice ; un range etroit capte plus).",
        "- **BE pire cas** : duree pour rembourser le rent d'un BinArray non remboursable "
        f"({BIN_ARRAY_RENT / LAMPORTS_PER_SOL:.3f} SOL = {BIN_ARRAY_RENT / LAMPORTS_PER_SOL * SOL_PRICE:.2f} $). "
        "Si les BinArrays existent deja, le cout d'ouverture se limite aux frais de transaction "
        "(voir la table on-chain).",
        "- **Part active** : estimation de ta part de liquidite dans le range 2 % autour du prix, "
        "si tu ajoutes le capital de reference. C'est un indicateur relatif : plus il est eleve, "
        "plus ton range capte une part importante de la liquidite active. Le rendement reel depend "
        "aussi de la part du volume qui passe dans ce range.",
        "- **DD 4h** : drawdown du prix par rapport au plus haut des 4 dernieres heures.",
        "- **Range 1h** : amplitude high/low de la derniere heure.",
        "- Les pools avec momentum trop negatif, drawdown > 25 %, chute 24 h > 30 %, range 1h > 25 % "
        "ou volume insuffisant sont exclus.",
        "- Verifier ensuite les bins on-chain et la liquidite reelle autour du prix avant de trader.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--capital", type=float, default=100.0)
    parser.add_argument("--min-tvl", type=float, default=20_000.0)
    parser.add_argument("--max-tvl", type=float, default=300_000.0)
    parser.add_argument("--max-pools", type=int, default=200)
    parser.add_argument("--days", type=int, default=3, help="historique 1 h pour les metriques de prix")
    parser.add_argument("--min-volume", type=float, default=50_000.0)
    parser.add_argument("--min-turnover", type=float, default=3.0)
    parser.add_argument("--min-fee-rate", type=float, default=0.0015, help="frais/volume mini (0.0015 = 0.15 %)")
    parser.add_argument("--min-age", type=float, default=7.0)
    parser.add_argument("--min-fee-yield", type=float, default=0.30, help="$/jour pour le capital de reference")
    parser.add_argument("--max-drop-1h", type=float, default=0.10)
    parser.add_argument("--max-drop-4h", type=float, default=0.20)
    parser.add_argument("--max-dd-4h", type=float, default=0.25)
    parser.add_argument("--max-drop-24h", type=float, default=0.30)
    parser.add_argument("--max-range-1h", type=float, default=0.25)
    parser.add_argument("--top", type=int, default=25)
    parser.add_argument("--check-bins-top", type=int, default=20)
    parser.add_argument("--dedupe", action="store_true", help="un seul pool par token dans la shortlist")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "runs" / "pool_screen")
    args = parser.parse_args()

    now = int(time.time())
    print(f"univers TVL {args.min_tvl:.0f}-{args.max_tvl:.0f} $, max {args.max_pools} pools", flush=True)
    pools = fetch_universe(args.min_tvl, args.max_tvl, args.max_pools)
    print(f"{len(pools)} pools recuperees, calcul des metriques...", flush=True)

    rows: list[dict] = []
    for i, pool in enumerate(pools, 1):
        try:
            row = build_row(pool, now, args.days, args.capital)
        except Exception as exc:
            print(f"  skip {pool.get('name')}: {exc}", flush=True)
            continue
        if row is not None:
            rows.append(row)
        if i % 20 == 0:
            print(f"  {i}/{len(pools)}", flush=True)

    filtered = [row for row in rows if passes_filters(row, args)]
    filtered.sort(key=lambda row: (row["score"], row["fee_yield_day_usd"]), reverse=True)
    if args.dedupe:
        seen: set[str] = set()
        unique = []
        for row in filtered:
            if row["name"] in seen:
                continue
            seen.add(row["name"])
            unique.append(row)
        filtered = unique
    selected = filtered[: args.top]

    if args.check_bins_top > 0:
        layout = IdlLayout(json.loads((ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json").read_text()))
        for row in selected[: args.check_bins_top]:
            print(f"  bins {row['name']}...", flush=True)
            add_bin_metrics(row, layout, args.capital)

    recommended = [
        row for row in selected
        if not (row.get("bins_check") or {}).get("warning")
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": now,
        "capital_usd": args.capital,
        "filters": {
            "min_tvl": args.min_tvl,
            "max_tvl": args.max_tvl,
            "min_volume": args.min_volume,
            "min_turnover": args.min_turnover,
            "min_fee_rate": args.min_fee_rate,
            "min_age": args.min_age,
            "min_fee_yield": args.min_fee_yield,
            "max_drop_1h": args.max_drop_1h,
            "max_drop_4h": args.max_drop_4h,
            "max_dd_4h": args.max_dd_4h,
            "max_drop_24h": args.max_drop_24h,
            "max_range_1h": args.max_range_1h,
        },
        "universe": len(pools),
        "with_metrics": len(rows),
        "passed": len(filtered),
        "selected": selected,
        "recommended": recommended,
        "all": filtered,
    }
    all_rows = sorted(rows, key=lambda row: (row["score"], row["fee_yield_day_usd"]), reverse=True)
    payload["all"] = all_rows
    args.out.with_suffix(".json").write_text(json.dumps(payload, indent=2))
    args.out.with_suffix(".md").write_text(markdown(rows, selected, args))

    print(f"\n{len(filtered)} pools passent les filtres. Top {len(selected)} :\n")
    for i, r in enumerate(selected, 1):
        be = "—" if r["break_even_hours"] is None else f"{r['break_even_hours']:.1f}h"
        print(
            f"{i:2d}. {r['name']:<16}{'!' if (r.get('bins_check') or {}).get('warning') else ' '} TVL {fmt_money(r['tvl_usd']):>8} "
            f"fee {r['fee_rate_pct']:>5.2f}%  turn {r['turnover_24h']:>6.1f}x  "
            f"yield {r['fee_yield_day_usd']:>6.2f}$/j  BE {be:>6}  "
            f"1h {r['ret_1h_pct']:>6.1f}%  4h {r['ret_4h_pct']:>6.1f}%  "
            f"DD4 {r['dd_4h_pct']:>6.1f}%  bins {r['bins_2pct']}/{r['bins_5pct']}  score {r['score']:.2f}"
        )
        bc = r.get("bins_check") or {}
        if bc and "error" not in bc:
            arrays = "exist" if bc["arrays_exist"] else f"NEW {bc['new_arrays']}"
            print(
                f"    bins: active {bc['active_bin']} | range {bc['range_2pct'][0]}..{bc['range_2pct'][1]} | "
                f"arrays {arrays} | liq {bc['liquidity_target_2pct_sol']:.2f} SOL | "
                f"part active {bc['active_share_2pct_pct']:.2f}% | "
                f"concentration {bc['concentration_vs_tvl']:.1f}x"
            )
    print(f"\nRecommandes (sans warning bins) : {', '.join(r['name'] for r in recommended) or 'aucun'}")
    print(f"\nEcrit : {args.out.with_suffix('.json')} et {args.out.with_suffix('.md')}")


if __name__ == "__main__":
    main()
