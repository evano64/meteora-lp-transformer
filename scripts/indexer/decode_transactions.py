#!/usr/bin/env python3
"""Decode des transactions Solana DLMM en evenements normalises.

Entrees acceptees :

- un fichier JSON contenant une transaction ``getTransaction`` (objet direct,
  reponse ``{"result": ...}``, ou liste de transactions) ;
- un fichier JSONL/NDJSON (une transaction ou une reponse RPC par ligne) ;
- un repertoire (parcours recursif des ``.json``, ``.jsonl``, ``.ndjson`` et
  versions ``.gz``) ;
- ``-`` pour lire stdin.

Sortie : JSONL (defaut), JSON ou CSV. Le schema est celui de
``meteora_lp.indexer.decode``.

Exemples ::

    python scripts/indexer/decode_transactions.py tx.jsonl -o events.jsonl
    python scripts/indexer/decode_transactions.py runs/tx/ --format csv -o events.csv
    python scripts/indexer/decode_transactions.py - --event-types swap,add_liquidity

Les statistiques et les warnings vont sur stderr ; stdout reste propre pour le
pipe JSONL.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, IO, Iterable, Iterator, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meteora_lp.indexer.decode import (  # noqa: E402
    DEFAULT_IDL_PATH,
    EVENT_COLUMNS,
    IdlDecoder,
)

JSON_SUFFIXES = (".json", ".jsonl", ".ndjson", ".json.gz", ".jsonl.gz", ".ndjson.gz")


def _open_text(path: Path) -> IO[str]:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open("r", encoding="utf-8")


def _iter_jsonl(stream: IO[str]) -> Iterator[Any]:
    for line_number, line in enumerate(stream, 1):
        line = line.strip()
        if not line:
            continue
        try:
            yield json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"JSONL invalide ligne {line_number}: {exc}") from exc


def _iter_json_file(path: Path) -> Iterator[Any]:
    with _open_text(path) as stream:
        if path.name.endswith((".jsonl", ".jsonl.gz", ".ndjson", ".ndjson.gz")):
            yield from _iter_jsonl(stream)
            return
        try:
            payload = json.load(stream)
        except json.JSONDecodeError:
            # Un fichier .json peut en fait etre du JSONL.
            stream.seek(0)
            yield from _iter_jsonl(stream)
            return
        yield payload


def _expand_payload(payload: Any) -> Iterator[Any]:
    """Developpe les listes et enveloppes RPC en transactions unitaires."""
    if isinstance(payload, list):
        for item in payload:
            yield from _expand_payload(item)
        return
    if not isinstance(payload, dict):
        return
    if "result" in payload:
        yield from _expand_payload(payload["result"])
        return
    if isinstance(payload.get("transactions"), list):
        yield from _expand_payload(payload["transactions"])
        return
    if "transaction" in payload or "message" in payload or "accountKeys" in payload:
        yield payload
        return
    # Certains exports mettent la transaction sous "tx".
    if isinstance(payload.get("tx"), dict):
        yield from _expand_payload(payload["tx"])
        return
    raise ValueError("objet JSON non reconnu comme transaction")


def _expand_payload_safe(payload: Any, source: str, warnings: list[str]) -> Iterator[Any]:
    try:
        yield from _expand_payload(payload)
    except ValueError as exc:
        warnings.append(f"{source}: {exc}")


def _iter_input_paths(inputs: Sequence[str], output: Path | None) -> Iterator[Path | str]:
    for raw in inputs:
        if raw == "-":
            yield "-"
            continue
        path = Path(raw).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"entree introuvable: {path}")
        if path.is_dir():
            for child in sorted(path.rglob("*")):
                if not child.is_file():
                    continue
                if not child.name.endswith(JSON_SUFFIXES):
                    continue
                if output is not None and child.resolve() == output.resolve():
                    continue
                yield child
        else:
            yield path


def _iter_transactions(
    inputs: Sequence[str],
    *,
    output: Path | None,
    warnings: list[str],
) -> Iterator[tuple[str, dict[str, Any]]]:
    for source in _iter_input_paths(inputs, output):
        if source == "-":
            for index, payload in enumerate(_iter_jsonl(sys.stdin), 1):
                for tx in _expand_payload_safe(payload, f"stdin:{index}", warnings):
                    yield f"stdin:{index}", tx
            continue
        assert isinstance(source, Path)
        for index, payload in enumerate(_iter_json_file(source), 1):
            for tx in _expand_payload_safe(payload, f"{source}:{index}", warnings):
                yield f"{source}:{index}", tx


def _event_to_row(event: dict[str, Any], *, include_raw: bool) -> dict[str, Any]:
    row: dict[str, Any] = {}
    for field_name in EVENT_COLUMNS:
        if field_name == "raw":
            row[field_name] = (
                json.dumps(event.get("raw"), separators=(",", ":"), ensure_ascii=False)
                if include_raw
                else ""
            )
        elif field_name in ("ix_path",):
            value = event.get(field_name)
            row[field_name] = json.dumps(value, separators=(",", ":")) if value is not None else ""
        elif field_name == "swap_for_y":
            value = event.get(field_name)
            row[field_name] = "" if value is None else ("true" if value else "false")
        else:
            row[field_name] = event.get(field_name)
    return row


def _write_jsonl(
    events: Iterable[dict[str, Any]],
    stream: IO[str],
    *,
    include_raw: bool,
) -> int:
    count = 0
    for event in events:
        if not include_raw:
            event = {key: value for key, value in event.items() if key != "raw"}
        stream.write(json.dumps(event, separators=(",", ":"), ensure_ascii=False) + "\n")
        count += 1
    return count


def _write_json(
    events: Iterable[dict[str, Any]],
    stream: IO[str],
    *,
    include_raw: bool,
) -> int:
    payload = []
    for event in events:
        if not include_raw:
            event = {key: value for key, value in event.items() if key != "raw"}
        payload.append(event)
    json.dump(payload, stream, separators=(",", ":"), ensure_ascii=False)
    stream.write("\n")
    return len(payload)


def _write_csv(
    events: Iterable[dict[str, Any]],
    stream: IO[str],
    *,
    include_raw: bool,
) -> int:
    writer = csv.DictWriter(stream, fieldnames=list(EVENT_COLUMNS), extrasaction="ignore")
    writer.writeheader()
    count = 0
    for event in events:
        writer.writerow(_event_to_row(event, include_raw=include_raw))
        count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Decode les transactions DLMM Meteora en evenements normalises.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("inputs", nargs="+", help="transactions JSON/JSONL, repertoire, ou -")
    parser.add_argument("-o", "--out", default="-", help="sortie (- pour stdout)")
    parser.add_argument(
        "--format",
        choices=("jsonl", "json", "csv"),
        default="jsonl",
        help="format de sortie",
    )
    parser.add_argument(
        "--idl",
        default=str(DEFAULT_IDL_PATH),
        help="IDL Anchor DLMM",
    )
    parser.add_argument(
        "--include-failed",
        action="store_true",
        help="decoder aussi les transactions en echec (desactive par defaut)",
    )
    parser.add_argument(
        "--no-raw",
        action="store_true",
        help="omettre le champ raw (sortie plus petite)",
    )
    parser.add_argument(
        "--event-types",
        default="",
        help="liste separee par des virgules (ex: swap,add_liquidity)",
    )
    parser.add_argument("--limit", type=int, default=0, help="nombre max de transactions (0 = toutes)")
    parser.add_argument(
        "--fail-fast",
        action="store_true",
        help="arreter a la premiere transaction illisible",
    )
    parser.add_argument("--quiet", action="store_true", help="ne pas afficher les statistiques")
    parser.add_argument(
        "--max-warnings",
        type=int,
        default=10,
        help="nombre max de warnings affiches",
    )
    return parser


def _open_output(path: str) -> tuple[IO[str], bool]:
    if path == "-":
        return sys.stdout, False
    output = Path(path).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.suffix == ".gz":
        return gzip.open(output, "wt", encoding="utf-8"), True
    return output.open("w", encoding="utf-8"), True


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        decoder = IdlDecoder(args.idl)
    except (OSError, ValueError) as exc:
        print(f"ERREUR IDL: {exc}", file=sys.stderr)
        return 1

    allowed_types = {item.strip() for item in args.event_types.split(",") if item.strip()}
    warnings: list[str] = []
    type_counts: Counter[str] = Counter()
    transactions = 0
    decoded_transactions = 0
    failed_skipped = 0
    events_count = 0

    def event_stream() -> Iterator[dict[str, Any]]:
        nonlocal transactions, decoded_transactions, failed_skipped, events_count
        for source, tx in _iter_transactions(
            args.inputs, output=None if args.out == "-" else Path(args.out), warnings=warnings
        ):
            if args.limit and transactions >= args.limit:
                return
            transactions += 1
            try:
                report = decoder.decode_transaction_detailed(
                    tx, include_failed=args.include_failed
                )
            except Exception as exc:  # noqa: BLE001 - une tx ne doit pas tuer le batch
                message = f"{source}: transaction illisible: {exc}"
                warnings.append(message)
                if args.fail_fast:
                    raise
                continue
            if report.skipped_failed:
                failed_skipped += 1
            else:
                decoded_transactions += 1
            warnings.extend(f"{source}: {warning}" for warning in report.warnings)
            for event in report.events:
                event_type = str(event.get("event_type"))
                if allowed_types and event_type not in allowed_types:
                    continue
                type_counts[event_type] += 1
                events_count += 1
                yield event

    stream, should_close = _open_output(args.out)
    try:
        if args.format == "jsonl":
            written = _write_jsonl(event_stream(), stream, include_raw=not args.no_raw)
        elif args.format == "json":
            written = _write_json(event_stream(), stream, include_raw=not args.no_raw)
        else:
            written = _write_csv(event_stream(), stream, include_raw=not args.no_raw)
    except Exception as exc:
        print(f"ERREUR: {exc}", file=sys.stderr)
        return 1
    finally:
        if should_close:
            stream.close()

    if not args.quiet:
        print(
            "transactions={} decoded={} failed_skipped={} events={} written={} warnings={}".format(
                transactions, decoded_transactions, failed_skipped, events_count, written, len(warnings)
            ),
            file=sys.stderr,
        )
        if type_counts:
            details = ", ".join(f"{key}={value}" for key, value in sorted(type_counts.items()))
            print(f"event_types: {details}", file=sys.stderr)
        for warning in warnings[: max(args.max_warnings, 0)]:
            print(f"warning: {warning}", file=sys.stderr)
        if len(warnings) > max(args.max_warnings, 0):
            print(
                f"warning: ... {len(warnings) - max(args.max_warnings, 0)} autres warnings",
                file=sys.stderr,
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
