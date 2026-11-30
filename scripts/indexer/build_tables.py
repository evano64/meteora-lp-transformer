"""Construit les tables Parquet 5 minutes d'un pool DLMM reconstruit.

Usage minimal :

    python scripts/indexer/build_tables.py \
        --initial-state runs_agent/gta6_initial.json \
        --events runs_agent/gta6_events.jsonl \
        --out-dir runs_agent/gta6_tables \
        --start 2026-10-29T14:55:00Z \
        --end 2026-11-18T20:05:00Z

Format historique (snapshot ``bin_id -> [amount_x, amount_y, supply]``) :

    python scripts/indexer/build_tables.py \
        --initial-bins runs/gta6_bins.json \
        --pool 5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv \
        --bin-step 100 --active-bin -4970 \
        --snapshot-timestamp 2026-10-29T14:55:00Z \
        --events runs_agent/gta6_events.jsonl \
        --out-dir runs_agent/gta6_tables

Le fichier d'evenements doit respecter le schema normalise documente dans
``AGENT_REPORT.md`` (JSONL, JSON ou Parquet).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meteora_lp.indexer.aggregate import write_reconstruction  # noqa: E402
from meteora_lp.indexer.reconstruct import (  # noqa: E402
    DiagnosticCollector,
    IndexerStateError,
    InitialPoolState,
    StateEngine,
    load_events,
    load_initial_state,
    to_ms,
)


def build_tables(
    initial: InitialPoolState,
    events_path: str | Path,
    out_dir: str | Path,
    *,
    freq_minutes: int = 5,
    start_ts: int | str | None = None,
    end_ts: int | str | None = None,
    fill_empty: bool = True,
    dedupe: bool = True,
    compression: str = "zstd",
    row_group_size: int = 100_000,
    out_policy: str = "state",
    strict: bool = False,
    apply_limit_orders: bool = False,
    autoremove_on_close: bool = True,
    limit_events: int | None = None,
    max_warning_examples: int = 500,
) -> dict[str, Any]:
    """Charge les evenements, reconstruit et ecrit les 4 tables Parquet."""
    engine = StateEngine(
        initial,
        out_policy=out_policy,
        apply_limit_orders=apply_limit_orders,
        autoremove_on_close=autoremove_on_close,
        strict=strict,
        max_warning_examples=max_warning_examples,
    )
    load_warnings = DiagnosticCollector(max_warning_examples)
    events = load_events(
        events_path,
        pool=initial.pool,
        skip_invalid=True,
        warnings=load_warnings,
        limit=limit_events,
        default_pool=initial.pool,
    )
    engine.warnings.merge(load_warnings)
    if not events:
        engine.warnings.add("no_events", f"aucun evenement valide dans {events_path}")
    return write_reconstruction(
        engine,
        events,
        out_dir,
        freq_minutes=freq_minutes,
        start_ts=start_ts,
        end_ts=end_ts,
        fill_empty=fill_empty,
        dedupe=dedupe,
        compression=compression,
        row_group_size=row_group_size,
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Reconstruit un pool DLMM et ecrit les tables 5 min en Parquet."
    )
    initial_group = parser.add_mutually_exclusive_group(required=True)
    initial_group.add_argument(
        "--initial-state",
        help="snapshot JSON riche (pool, bin_step, active_bin, bins)",
    )
    initial_group.add_argument(
        "--initial-bins",
        help="snapshot JSON historique {bin_id: [amount_x, amount_y, supply]}",
    )
    parser.add_argument("--events", required=True, help="evenements JSONL/JSON/Parquet")
    parser.add_argument("--out-dir", required=True, help="repertoire de sortie")
    parser.add_argument("--pool", help="adresse du pool (filtre et metadonnees)")
    parser.add_argument("--bin-step", type=int, help="bin step du pool")
    parser.add_argument("--active-bin", type=int, help="bin active au snapshot")
    parser.add_argument(
        "--snapshot-timestamp",
        help="timestamp du snapshot (ISO ou millisecondes)",
    )
    parser.add_argument("--reserve-x", help="reserve X au snapshot (unites brutes)")
    parser.add_argument("--reserve-y", help="reserve Y au snapshot (unites brutes)")
    parser.add_argument(
        "--start",
        help="debut de fenetre inclus (ISO ou millisecondes)",
    )
    parser.add_argument(
        "--end",
        help="fin de fenetre exclue (ISO ou millisecondes)",
    )
    parser.add_argument(
        "--freq-minutes",
        type=int,
        default=5,
        help="taille de bougie en minutes (defaut: 5)",
    )
    parser.add_argument(
        "--no-fill-empty",
        action="store_true",
        help="ne pas emettre les bougies sans evenement",
    )
    parser.add_argument(
        "--no-dedupe",
        action="store_true",
        help="conserver les doublons exacts de signature/instruction",
    )
    parser.add_argument(
        "--out-policy",
        choices=("state", "event"),
        default="state",
        help="'state' calcule la sortie depuis les reserves ; 'event' reconcilie "
        "avec amount_out (utile si le snapshot est decale)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="lever une InvariantError a la premiere violation",
    )
    parser.add_argument(
        "--apply-limit-orders",
        action="store_true",
        help="modeliser les limit orders comme de la liquidite normale (approx.)",
    )
    parser.add_argument(
        "--no-autoremove-on-close",
        action="store_true",
        help="ne pas retirer automatiquement les parts restantes a la fermeture",
    )
    parser.add_argument(
        "--limit-events",
        type=int,
        help="limiter le nombre d'evenements lus (debug)",
    )
    parser.add_argument(
        "--compression",
        choices=("zstd", "snappy", "gzip", "none"),
        default="zstd",
        help="compression Parquet (defaut: zstd)",
    )
    parser.add_argument(
        "--row-group-size",
        type=int,
        default=100_000,
        help="lignes par row group",
    )
    parser.add_argument(
        "--max-warning-examples",
        type=int,
        default=500,
        help="nombre maximum d'exemples de warnings conserves",
    )
    parser.add_argument("--quiet", action="store_true", help="ne pas afficher le manifest")
    return parser


def _load_initial(args: argparse.Namespace) -> InitialPoolState:
    path = args.initial_state or args.initial_bins
    if path is None:  # pragma: no cover - argparse impose le groupe
        raise IndexerStateError("snapshot initial manquant")
    timestamp = to_ms(args.snapshot_timestamp) if args.snapshot_timestamp else None
    reserve_x = int(args.reserve_x) if args.reserve_x is not None else None
    reserve_y = int(args.reserve_y) if args.reserve_y is not None else None
    return load_initial_state(
        path,
        pool=args.pool,
        bin_step=args.bin_step,
        active_bin=args.active_bin,
        timestamp=timestamp,
        reserve_x=reserve_x,
        reserve_y=reserve_y,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        initial = _load_initial(args)
        manifest = build_tables(
            initial,
            args.events,
            args.out_dir,
            freq_minutes=args.freq_minutes,
            start_ts=args.start,
            end_ts=args.end,
            fill_empty=not args.no_fill_empty,
            dedupe=not args.no_dedupe,
            compression=args.compression,
            row_group_size=args.row_group_size,
            out_policy=args.out_policy,
            strict=args.strict,
            apply_limit_orders=args.apply_limit_orders,
            autoremove_on_close=not args.no_autoremove_on_close,
            limit_events=args.limit_events,
            max_warning_examples=args.max_warning_examples,
        )
    except (IndexerStateError, ValueError, OSError) as exc:
        print(f"erreur: {exc}", file=sys.stderr)
        return 2

    if not args.quiet:
        summary = {
            "out_dir": str(Path(args.out_dir)),
            "pool": manifest["pool"],
            "window": manifest["window"],
            "rows": manifest["rows"],
            "invariants": {
                "total": manifest["invariants"]["total"],
                "by_code": manifest["invariants"]["by_code"],
            },
            "warnings": {
                "total": manifest["warnings"]["total"],
                "by_code": manifest["warnings"]["by_code"],
            },
        }
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
