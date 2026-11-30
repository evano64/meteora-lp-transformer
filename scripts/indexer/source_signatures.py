"""CLI d'inventaire des signatures DLMM (SolArchive ou Parquet local).

Ce script ne decode pas les instructions. Il produit une liste de candidats
``(signature, pool)`` que les agents RPC et decodage doivent completer :

1. ``indexer_rpc`` : ``getTransaction`` par signature (versionnee ou legacy) ;
2. ``indexer_decode`` : decodage IDL DLMM, extraction des bins et evenements.

Exemples
--------
Lister sans telecharger (recommande avant tout scan massif) ::

    python scripts/indexer/source_signatures.py \
        --start 2025-12-01 --end 2025-12-01 --dry-run

Tester sur un seul shard SolArchive, 100 lignes maximum ::

    python scripts/indexer/source_signatures.py \
        --start 2025-12-01 --end 2025-12-01 \
        --max-files-per-day 1 --limit 100

Tester hors ligne sur un Parquet synthetique ::

    python scripts/indexer/source_signatures.py \
        --input tests/fixtures/solarchive_sample.parquet \
        --pools 5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv \
        --start 2025-12-01 --end 2025-12-01 \
        --output runs_agent/indexer_source/sample --format jsonl

Limite majeure : SolArchive ne contient ni instructions decodees ni bin IDs.
Une journee complete pese 100-155 Go ; ``--max-files-per-day`` et ``--limit``
sont la pour les tests, pas pour un backfill de production.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meteora_lp.indexer import source as source_mod  # noqa: E402

LOGGER = logging.getLogger("indexer.source_signatures")

DEFAULT_MANIFEST = ROOT / "runs" / "selected_dataset" / "manifest.json"
DEFAULT_OUTPUT = ROOT / "runs_agent" / "indexer_source" / "solarchive_signatures"
DEFAULT_CACHE = ROOT / "runs_agent" / "indexer_source" / "cache"


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur d'arguments."""
    parser = argparse.ArgumentParser(
        prog="source_signatures.py",
        description=(
            "Filtre SolArchive ou des Parquet locaux sur le programme DLMM et une "
            "liste de pools, puis ecrit les signatures candidates par jour. "
            "Ne decode pas les instructions et ne fournit pas les bin IDs."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Limites : le filtre sur 'accounts' est un filtre de candidats. "
            "SolArchive ne contient pas les instructions, les instructions "
            "internes ni les bin IDs : il faut getTransaction RPC + decodage IDL "
            "pour aller plus loin. Verifier la couverture de l'archive avec "
            "--dry-run avant tout scan massif."
        ),
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"manifest des pools (defaut: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--pools",
        default=None,
        help="adresses de pools separees par des virgules (remplace le manifest)",
    )
    parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="filtre le manifest sur un split",
    )
    parser.add_argument("--start", type=source_mod.parse_date, default=None, help="date UTC incluse YYYY-MM-DD")
    parser.add_argument("--end", type=source_mod.parse_date, default=None, help="date UTC incluse YYYY-MM-DD")
    parser.add_argument(
        "--input",
        type=Path,
        action="append",
        default=[],
        help="fichier ou repertoire Parquet local (repetable ; force la source locale)",
    )
    parser.add_argument(
        "--source",
        choices=("auto", "solarchive", "local"),
        default="auto",
        help="source de donnees (auto: local si --input, sinon SolArchive)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"repertoire de sortie (defaut: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE,
        help=f"cache des shards et index SolArchive (defaut: {DEFAULT_CACHE})",
    )
    parser.add_argument(
        "--format",
        choices=("parquet", "jsonl", "both"),
        default="parquet",
        help="format de sortie (defaut: parquet)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="nombre maximum de lignes (signature, pool) ; 0 = illimite",
    )
    parser.add_argument(
        "--max-files-per-day",
        type=int,
        default=0,
        help="nombre maximum de shards par jour ; 0 = tous (attention: ~500 Mo/shard)",
    )
    parser.add_argument(
        "--no-unique-index",
        action="store_true",
        help="ne pas ecrire l'index une ligne par signature",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="reecrire les fichiers journaliers deja presents",
    )
    parser.add_argument(
        "--verify-sha256",
        action="store_true",
        help="verifier le SHA256 des shards telecharges (plus lent)",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="echouer si une partition journaliere demandee est absente",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="lister les partitions et tailles sans telecharger ni ecrire",
    )
    parser.add_argument("--timeout", type=float, default=60.0, help="timeout HTTP en secondes")
    parser.add_argument("--retries", type=int, default=3, help="nombre de tentatives HTTP")
    parser.add_argument("--verbose", action="store_true", help="logs DEBUG")
    return parser


def _selected_pools(args: argparse.Namespace) -> list[source_mod.PoolRef]:
    """Charge les pools du manifest, avec override eventuel par --pools."""
    manifest_pools: list[source_mod.PoolRef] = []
    manifest_error: Exception | None = None
    try:
        manifest_pools = source_mod.load_pools(
            args.manifest,
            split=args.split,
            strict=True,
            logger=LOGGER,
        )
    except source_mod.SourceError as exc:
        manifest_error = exc

    if args.pools:
        names = {pool.address: pool.name for pool in manifest_pools if pool.name}
        addresses = [part.strip() for part in args.pools.split(",") if part.strip()]
        return source_mod.pools_from_addresses(addresses, names=names, strict=True)
    if manifest_error is not None:
        raise source_mod.SourceError(
            f"{manifest_error}. Utiliser --pools pour fournir des adresses sans manifest."
        ) from manifest_error
    if not manifest_pools:
        raise source_mod.SourceError("aucune pool selectionnee")
    return manifest_pools


def run(args: argparse.Namespace) -> int:
    """Execute la collecte et retourne un code de sortie."""
    source_kind = args.source
    if source_kind == "auto":
        source_kind = "local" if args.input else "solarchive"
    if source_kind == "local" and not args.input:
        raise source_mod.SourceError("--input est obligatoire avec --source local")
    if source_kind == "solarchive":
        if args.start is None or args.end is None:
            raise source_mod.SourceError("--start et --end sont obligatoires pour SolArchive")
    if args.start is not None and args.end is not None and args.end < args.start:
        raise source_mod.SourceError(f"plage invalide: {args.start} > {args.end}")
    if args.limit < 0 or args.max_files_per_day < 0:
        raise source_mod.SourceError("--limit et --max-files-per-day doivent etre >= 0")

    pools = _selected_pools(args)
    LOGGER.info(
        "%s pool(s) selectionnee(s), source %s, %s -> %s",
        len(pools),
        source_kind,
        args.start or "-",
        args.end or "-",
    )

    manifest = source_mod.collect_signatures(
        pools,
        start=args.start,
        end=args.end,
        output_dir=args.output,
        source=source_kind,
        inputs=args.input,
        cache_dir=args.cache_dir,
        limit=args.limit,
        max_files_per_day=args.max_files_per_day,
        output_format=args.format,
        write_unique=not args.no_unique_index,
        overwrite=args.overwrite,
        verify_sha256=args.verify_sha256,
        strict=args.strict,
        timeout=args.timeout,
        retries=args.retries,
        dry_run=args.dry_run,
        logger=LOGGER,
    )

    if args.dry_run:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return 0

    summary = {
        "output": str(args.output),
        "pool_signatures": str(args.output / "pool_signatures"),
        "signatures": str(args.output / "signatures") if not args.no_unique_index else None,
        "rows": manifest.get("totals", {}).get("rows", 0),
        "unique_signatures": manifest.get("totals", {}).get("unique_signatures", 0),
        "days": manifest.get("totals", {}).get("days", 0),
        "files_scanned": manifest.get("totals", {}).get("files_scanned", 0),
        "missing_partitions": manifest.get("missing_partitions", []),
        "truncated_by_limit": manifest.get("totals", {}).get("truncated_by_limit", False),
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entree CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    try:
        return run(args)
    except (source_mod.SourceError, ValueError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
