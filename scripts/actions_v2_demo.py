"""Demonstration de l'espace d'action v2 sur GTA6-SOL et mihao-SOL.

Le script est autonome : il lit les metadonnees deja presentes dans ``runs/``
(GTA6) et le benchmark mihao, puis affiche :

1. la taille de l'espace d'action et sa decomposition ;
2. la traduction largeur -> bins pour les deux pools, y compris le cas "1 bin" ;
3. des actions decodees, validees et decrites (ouvertures, retraits partiels,
   retrait total, actions invalides) ;
4. l'allocation de capital sur deux positions et un exemple de retrait partiel.

Aucun acces reseau, aucune modification des fichiers coeur. Un resume JSON est
ecrit dans ``runs_agent/actions_v2_demo.json`` par defaut.

Usage :
  /home/legrandmonarqque/mg2/bin/python scripts/actions_v2_demo.py
  /home/legrandmonarqque/mg2/bin/python scripts/actions_v2_demo.py --out runs_agent/demo.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
from dataclasses import asdict, dataclass
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from meteora_lp.actions_v2 import (  # noqa: E402
    FACTORIZED_HEAD_SIZES,
    MAX_BINS,
    SIDE_FRACTIONS,
    WIDTH_LABELS,
    WIDTH_PCTS,
    Action,
    action_space_size,
    allocate_capital,
    bins_to_pct,
    decode_action,
    describe_action,
    encode_action,
    keep,
    open_reposition,
    range_bounds,
    required_bins,
    validate_action,
    width_bins,
    withdraw_partial,
    withdraw_shares,
    withdraw_total,
)


# ---------------------------------------------------------------------------
# Chargement des contextes de pool
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PoolContext:
    """Parametres minimaux d'un pool pour illustrer les actions."""

    name: str
    pool: str
    bin_step: int
    active_bin: int
    source: str
    note: str = ""


def _load_json(path: pathlib.Path) -> dict[str, Any] | None:
    """Lit un JSON sans lever d'exception (retourne None si absent/illisible)."""
    try:
        return json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return None


def _active_bin_from_price(price_sol: float, decimals: int, bin_step: int) -> int:
    """Bin active approximative a partir d'un prix SOL/token et des decimals."""
    raw_price = price_sol * 10.0 ** (9 - decimals)
    return int(math.floor(math.log(raw_price) / math.log1p(bin_step / 10_000.0)))


def load_gta6(root: pathlib.Path) -> PoolContext:
    """Charge GTA6-SOL depuis ``runs/gta6_meta.json`` (snapshot on-chain)."""
    path = root / "runs" / "gta6_meta.json"
    data = _load_json(path)
    if data is None:
        return PoolContext(
            "GTA6-SOL",
            "5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv",
            20,
            -4537,
            "fallback",
            "fichier runs/gta6_meta.json absent: valeurs de repli",
        )
    return PoolContext(
        "GTA6-SOL",
        str(data.get("pool", "?")),
        int(data.get("bin_step", 20)),
        int(data.get("active_id", -4537)),
        "runs/gta6_meta.json",
        "snapshot on-chain, bin active reelle",
    )


def load_mihao(root: pathlib.Path) -> PoolContext:
    """Charge mihao-SOL depuis le benchmark (``runs/bench_mihao_test.json``).

    Le benchmark ne stocke pas la bin active : elle est derivee du premier close
    de la fenetre, a titre illustratif.
    """
    path = root / "runs" / "bench_mihao_test.json"
    data = _load_json(path)
    if data is None:
        return PoolContext(
            "mihao-SOL",
            "92iqiEu5XADScMugFLSjaQUqS1uAKWeCsstNuJo35Cbs",
            20,
            -629,
            "fallback",
            "fichier runs/bench_mihao_test.json absent: valeurs de repli",
        )
    tokens = data.get("tokens") or []
    token = tokens[0] if tokens else {}
    bin_step = int(token.get("bin_step", 20))
    decimals = int(token.get("token_decimals", 6))
    first_close = float(token.get("first_close", 0.0))
    active = _active_bin_from_price(first_close, decimals, bin_step) if first_close > 0 else -629
    return PoolContext(
        "mihao-SOL",
        str(token.get("pool", "?")),
        bin_step,
        active,
        "runs/bench_mihao_test.json",
        "bin active approx. derivee du premier close du benchmark",
    )


# ---------------------------------------------------------------------------
# Sections d'affichage
# ---------------------------------------------------------------------------


def print_space_summary() -> dict[str, Any]:
    """Affiche la decomposition de l'espace d'action."""
    n_open = 2 * len(WIDTH_PCTS) * len(SIDE_FRACTIONS) * 3 * 4
    print("=" * 78)
    print("1. ESPACE D'ACTION V2")
    print("=" * 78)
    print(f"Taille encodee           : {action_space_size()} actions (indices 0..{action_space_size() - 1})")
    print("  keep                   : 1")
    print("  withdraw_total         : 1")
    print(f"  open/reposition        : {n_open}  (2 slots x 8 largeurs x 5 cotes x 3 formes x 4 allocations)")
    print("  withdraw_partial       : 8  (2 slots x 4 fractions 25/50/75/100 %)")
    print(f"  total                  : 1 + 1 + {n_open} + 8 = {1 + 1 + n_open + 8}")
    print(f"Tetes factorisees        : {FACTORIZED_HEAD_SIZES} (kind, slot, width, side, shape, alloc, fraction)")
    print(f"Plafond bins/position    : {MAX_BINS}")
    return {
        "size": 1 + 1 + n_open + 8,
        "open": n_open,
        "partial": 8,
        "head_sizes": FACTORIZED_HEAD_SIZES,
    }


def print_width_table(contexts: list[PoolContext]) -> dict[str, list[dict[str, Any]]]:
    """Affiche largeur demandee -> bins -> largeur reelle pour chaque pool."""
    payload: dict[str, list[dict[str, Any]]] = {}
    for context in contexts:
        print()
        print(f"--- Largeurs sur {context.name} (bin_step={context.bin_step}) ---")
        print(f"{'index':>5} {'libelle':>8} {'demande':>9} {'bins':>5} {'reel':>8} {'range centre':>22}")
        rows: list[dict[str, Any]] = []
        for index, label in enumerate(WIDTH_LABELS):
            bins = width_bins(index, context.bin_step)
            pct = WIDTH_PCTS[index]
            real_pct = 100.0 * bins_to_pct(bins, context.bin_step)
            lower, upper = range_bounds(context.active_bin, bins, 0.5)
            requested = "1 bin" if pct is None else f"{100.0 * pct:.2f} %"
            print(f"{index:>5} {label:>8} {requested:>9} {bins:>5} {real_pct:>7.2f}% [{lower}, {upper}]")
            rows.append(
                {
                    "index": index,
                    "label": label,
                    "requested_pct": pct,
                    "bins": bins,
                    "realized_pct": real_pct / 100.0,
                    "bounds_centered": [lower, upper],
                    "clipped": pct is not None and required_bins(index, context.bin_step) > MAX_BINS,
                }
            )
        payload[context.name] = rows
    return payload


SCENARIOS: tuple[tuple[str, Action, tuple[float, ...]], ...] = (
    ("keep", keep(), ()),
    ("open slot 0 : 1 bin centre, spot, 50 %", open_reposition(0, 0, 0.5, "spot", 0.5), ()),
    (
        "open slot 1 : 0.5 % au-dessus, bidask, 25 %",
        open_reposition(1, 1, 0.0, "bidask", 0.25),
        (0.5,),
    ),
    (
        "reposition slot 0 : 2 % centre, curve, 50 %",
        open_reposition(0, 3, 0.5, "curve", 0.5),
        (0.5, 0.25),
    ),
    ("withdraw partiel slot 0 : 25 %", withdraw_partial(0, 0.25), (0.5, 0.25)),
    ("withdraw partiel slot 1 : 100 %", withdraw_partial(1, 1.0), (0.375, 0.25)),
    ("withdraw total", withdraw_total(), (0.375, 0.25)),
    (
        "invalide : slot 1 a 100 % avec slot 0 a 25 %",
        open_reposition(1, 3, 0.5, "spot", 1.0),
        (0.25, 0.75),
    ),
    ("invalide : retrait d'un slot vide", withdraw_partial(1, 0.5), (0.5, 0.0)),
)


def print_scenarios(context: PoolContext) -> list[dict[str, Any]]:
    """Decode, valide et decrit chaque scenario sur un pool."""
    print()
    print(f"--- Actions decodees sur {context.name} (active={context.active_bin}) ---")
    rows: list[dict[str, Any]] = []
    for label, action, positions in SCENARIOS:
        index = encode_action(action)
        decoded = decode_action(index)
        result = validate_action(
            decoded,
            bin_step=context.bin_step,
            active_bin=context.active_bin,
            positions=positions,
        )
        status = "OK" if result else "INVALIDE"
        print(f"[{index:>3}] {label}")
        print(f"      {describe_action(decoded, bin_step=context.bin_step, active_bin=context.active_bin)}")
        print(f"      positions={positions} -> {status}", end="")
        if result.errors:
            print(f" | {'; '.join(result.errors)}", end="")
        if result.warnings:
            print(f" | warnings: {'; '.join(result.warnings)}", end="")
        print()
        rows.append(
            {
                "label": label,
                "index": index,
                "roundtrip": decoded == action,
                "description": describe_action(
                    decoded, bin_step=context.bin_step, active_bin=context.active_bin
                ),
                "positions": list(positions),
                "valid": result.valid,
                "errors": list(result.errors),
                "warnings": list(result.warnings),
                "bins": result.bins,
                "bounds": list(result.bounds) if result.bounds else None,
            }
        )
    return rows


def print_allocation_example() -> dict[str, Any]:
    """Montre l'allocation entiere de 10 SOL sur deux slots."""
    total = 10_000_000_000  # lamports
    allocations = (0.5, 0.25)
    result = allocate_capital(total, allocations)
    print()
    print("--- Allocation de capital (10 SOL, slots 50 % / 25 %) ---")
    print(f"total={result.total} lamports, alloue={result.allocated}, idle={result.idle}")
    for slot, amount in enumerate(result.amounts):
        print(f"  slot {slot}: {amount:>13} lamports = {amount / 1e9:>6.3f} SOL")
    print(f"  tresorerie: {result.idle:>11} lamports = {result.idle / 1e9:>6.3f} SOL")
    return {
        "total_lamports": result.total,
        "allocations": list(allocations),
        "amounts_lamports": list(result.amounts),
        "idle_lamports": result.idle,
    }


def print_withdraw_example() -> dict[str, Any]:
    """Montre le retrait partiel de parts sur une position de 10 bins."""
    shares = [1_000_000] * 10
    print()
    print("--- Retrait partiel d'une position de 10 bins x 1 000 000 parts ---")
    rows = []
    for fraction in (0.25, 0.5, 0.75, 1.0):
        out = withdraw_shares(shares, fraction)
        print(
            f"  {fraction:>4.0%} : retire {sum(out):>10} parts au total ; "
            f"premier bin={out[0]:>8} ; reste={sum(shares) - sum(out):>10}"
        )
        rows.append(
            {
                "fraction": fraction,
                "withdrawn_total": sum(out),
                "withdrawn_per_bin": list(out),
                "remaining_total": sum(shares) - sum(out),
            }
        )
    return {"shares_per_bin": shares[0], "bins": len(shares), "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=ROOT / "runs_agent" / "actions_v2_demo.json",
        help="chemin du resume JSON (defaut: runs_agent/actions_v2_demo.json)",
    )
    args = parser.parse_args()

    gta6 = load_gta6(ROOT)
    mihao = load_mihao(ROOT)
    contexts = [gta6, mihao]

    print("=" * 78)
    print("DEMO ACTIONS V2 - GTA6-SOL et mihao-SOL")
    print("=" * 78)
    for context in contexts:
        print(
            f"{context.name:<10} pool={context.pool} bin_step={context.bin_step} "
            f"active={context.active_bin} [{context.source}]"
        )
        if context.note:
            print(f"{'':<10} note: {context.note}")

    space = print_space_summary()
    widths = print_width_table(contexts)
    scenarios = {context.name: print_scenarios(context) for context in contexts}
    allocation = print_allocation_example()
    withdrawal = print_withdraw_example()

    # Verification exhaustive de la bijection, utile comme smoke test.
    roundtrip_ok = all(
        encode_action(decode_action(index)) == index
        for index in range(space["size"])
    )
    print()
    print(f"Bijection encode/decode sur {space['size']} actions : {'OK' if roundtrip_ok else 'ECHEC'}")
    sample = decode_action(500)
    print(
        f"Exemple de decodage brut de l'index 500 : {describe_action(sample, bin_step=gta6.bin_step, active_bin=gta6.active_bin)}"
    )

    payload = {
        "contexts": [asdict(context) for context in contexts],
        "space": space,
        "roundtrip_ok": roundtrip_ok,
        "widths": widths,
        "scenarios": scenarios,
        "allocation": allocation,
        "withdrawal": withdrawal,
        "decoded_index_500": {
            "index": 500,
            "description": describe_action(sample, bin_step=gta6.bin_step, active_bin=gta6.active_bin),
        },
    }
    out = args.out if args.out.is_absolute() else ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nResume JSON ecrit dans {out}")


if __name__ == "__main__":
    main()
