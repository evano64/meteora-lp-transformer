"""Recupere les transactions completes Solana pour une table de signatures.

Entree : Parquet ou JSONL avec les colonnes ``signature``, ``pool``,
``block_slot``, ``block_timestamp``.

Sortie : JSONL ou Parquet avec ``signature``, ``pool``, ``block_slot``,
``tx`` (resultat brut de ``getTransaction``), ``error``, ``fetched_at``.
En Parquet, ``tx`` est serialise en chaine JSON pour garder un schema stable
(les transactions ont des champs optionnels heterogenes).

Le script est concu pour etre relance : le cache disque par signature evite de
rappeler le RPC, et les signatures deja presentes dans la sortie sont ignorees.

Exemples ::

    export SOLANA_RPC_URL='https://...'
    python scripts/indexer/fetch_transactions.py \\
        --input runs_agent/indexer/signatures.parquet \\
        --out runs_agent/indexer/transactions.jsonl \\
        --rps 5 --workers 8 --limit 10000

    python scripts/indexer/fetch_transactions.py \\
        --input signatures.jsonl --out transactions.parquet \\
        --encoding base64 --commitment finalized

L'URL RPC n'est jamais codee en dur : voir
:func:`meteora_lp.indexer.rpc.resolve_rpc_url`.
"""

from __future__ import annotations

import argparse
import dataclasses
import functools
import json
import logging
import os
import pathlib
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any, Iterator, Sequence

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from meteora_lp.indexer.rpc import (  # noqa: E402
    DEFAULT_BACKOFF_BASE_S,
    DEFAULT_BACKOFF_MAX_S,
    DEFAULT_COMMITMENT,
    DEFAULT_ENCODING,
    DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_SUPPORTED_TRANSACTION_VERSION,
    DEFAULT_NEGATIVE_CACHE_TTL_S,
    DEFAULT_RETRY_JITTER,
    DEFAULT_RPS,
    DEFAULT_TIMEOUT_S,
    ENCODINGS,
    ERROR_NOT_FOUND,
    ERROR_UNSUPPORTED_VERSION,
    COMMITMENTS,
    FetchResult,
    RPCConfigError,
    RpcConfig,
    SolanaRPCClient,
    TransactionCache,
    TransactionFetcher,
    redact_url,
    resolve_rpc_url,
)

LOGGER = logging.getLogger("meteora_lp.indexer.fetch_transactions")

REQUIRED_COLUMNS = ("signature", "pool", "block_slot", "block_timestamp")
OUTPUT_COLUMNS = (
    "signature",
    "pool",
    "block_slot",
    "block_timestamp",
    "tx",
    "error",
    "fetched_at",
)
DEFAULT_RUNS_DIR = PROJECT_ROOT / "runs_agent" / "indexer"
DEFAULT_OUTPUT = DEFAULT_RUNS_DIR / "transactions.jsonl"
DEFAULT_CACHE_DIR = DEFAULT_RUNS_DIR / "cache"


@dataclass(frozen=True)
class SignatureRow:
    """Une ligne d'entree, avant et apres recuperation."""

    signature: str
    pool: str | None
    block_slot: int | None
    block_timestamp: int | None


# ---------------------------------------------------------------------------
# Lecture de l'entree
# ---------------------------------------------------------------------------


def _require_pyarrow() -> tuple[Any, Any]:
    """Importe pyarrow a la demande (les sorties JSONL n'en ont pas besoin)."""
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - depend de l'environnement
        raise RuntimeError(
            "pyarrow est requis pour lire/ecrire du Parquet "
            "(python -m pip install pyarrow)"
        ) from exc
    return pa, pq


def _coerce_optional_int(
    value: Any,
    *,
    field: str,
    source: pathlib.Path,
    lineno: int | None,
) -> int | None:
    """Convertit une valeur en entier optionnel, avec erreur contextualisee."""
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if not value:
            return None
    try:
        coerced = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        location = f"{source}:{lineno}" if lineno is not None else str(source)
        raise ValueError(f"{location}: {field} doit etre un entier, recu {value!r}") from exc
    if isinstance(value, float) and not value.is_integer():
        location = f"{source}:{lineno}" if lineno is not None else str(source)
        raise ValueError(f"{location}: {field} doit etre un entier, recu {value!r}")
    return coerced


def _make_row(
    mapping: dict[str, Any],
    *,
    source: pathlib.Path,
    lineno: int | None,
) -> SignatureRow:
    """Valide une ligne d'entree et la convertit en :class:`SignatureRow`."""
    missing = [column for column in REQUIRED_COLUMNS if column not in mapping]
    if missing:
        location = f"{source}:{lineno}" if lineno is not None else str(source)
        raise ValueError(f"{location}: colonnes manquantes: {', '.join(missing)}")
    signature = mapping["signature"]
    if not isinstance(signature, str) or not signature.strip():
        location = f"{source}:{lineno}" if lineno is not None else str(source)
        raise ValueError(f"{location}: signature vide ou non textuelle")
    pool = mapping["pool"]
    if pool is not None and not isinstance(pool, str):
        pool = str(pool)
    return SignatureRow(
        signature=signature.strip(),
        pool=pool,
        block_slot=_coerce_optional_int(
            mapping["block_slot"],
            field="block_slot",
            source=source,
            lineno=lineno,
        ),
        block_timestamp=_coerce_optional_int(
            mapping["block_timestamp"],
            field="block_timestamp",
            source=source,
            lineno=lineno,
        ),
    )


def _iter_jsonl_rows(path: pathlib.Path) -> Iterator[SignatureRow]:
    """Lit un JSONL (une ligne = un objet). Les lignes vides sont ignorees."""
    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8", errors="replace") as probe:
            first = probe.read(4096).lstrip()
        if first.startswith("["):
            raise ValueError(
                f"{path}: tableau JSON non supporte ; utiliser un fichier JSONL "
                "(un objet JSON par ligne)"
            )
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno}: JSON invalide: {exc}") from exc
            if not isinstance(obj, dict):
                raise ValueError(f"{path}:{lineno}: un objet JSON est attendu")
            yield _make_row(obj, source=path, lineno=lineno)


def _iter_parquet_rows(path: pathlib.Path, *, batch_size: int = 100_000) -> Iterator[SignatureRow]:
    """Lit un Parquet par lots, sans charger la table complete en memoire."""
    _, pq = _require_pyarrow()
    parquet_file = pq.ParquetFile(path)
    available = set(parquet_file.schema_arrow.names)
    missing = [column for column in REQUIRED_COLUMNS if column not in available]
    if missing:
        raise ValueError(f"{path}: colonnes manquantes: {', '.join(missing)}")
    for batch in parquet_file.iter_batches(
        batch_size=batch_size,
        columns=list(REQUIRED_COLUMNS),
    ):
        columns = {
            column: batch.column(column).to_pylist() for column in REQUIRED_COLUMNS
        }
        for index in range(batch.num_rows):
            mapping = {column: columns[column][index] for column in REQUIRED_COLUMNS}
            yield _make_row(mapping, source=path, lineno=None)


def iter_input_rows(path: pathlib.Path | str) -> Iterator[SignatureRow]:
    """Itere sur une table de signatures Parquet ou JSONL.

    Raises:
        FileNotFoundError: si le fichier n'existe pas.
        ValueError: format inconnu, colonnes manquantes ou ligne invalide.
    """
    path = pathlib.Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"entree introuvable: {path}")
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        yield from _iter_parquet_rows(path)
    elif suffix in {".jsonl", ".ndjson", ".json"}:
        yield from _iter_jsonl_rows(path)
    else:
        raise ValueError(
            f"{path}: format non supporte (attendu .parquet, .jsonl ou .ndjson)"
        )


def scan_signatures(path: pathlib.Path | str) -> tuple[list[str], int]:
    """Retourne les signatures uniques (ordre d'apparition) et le nb de lignes."""
    ordered: dict[str, None] = {}
    rows = 0
    for row in iter_input_rows(path):
        rows += 1
        ordered.setdefault(row.signature, None)
    return list(ordered), rows


# ---------------------------------------------------------------------------
# Sortie
# ---------------------------------------------------------------------------


def _parquet_schema() -> Any:
    """Schema Parquet stable de la sortie (``tx`` en chaine JSON)."""
    pa, _ = _require_pyarrow()
    return pa.schema(
        [
            pa.field("signature", pa.string(), nullable=False),
            pa.field("pool", pa.string()),
            pa.field("block_slot", pa.int64()),
            pa.field("block_timestamp", pa.int64()),
            pa.field("tx", pa.string()),
            pa.field("error", pa.string()),
            pa.field("fetched_at", pa.string()),
        ]
    )


def _parquet_compression() -> str:
    """Compression disponible, zstd de preference."""
    pa, _ = _require_pyarrow()
    try:
        return "zstd" if pa.Codec.is_available("zstd") else "snappy"
    except AttributeError:  # pragma: no cover - vieilles versions de pyarrow
        return "snappy"


def _read_jsonl_signatures(path: pathlib.Path, *, done_only: bool) -> set[str]:
    """Lit les signatures deja presentes dans un JSONL.

    Les lignes incompletes (interruption en pleine ecriture) sont ignorees.
    Avec ``done_only``, seules les lignes sans erreur comptent comme faites ;
    cela permet de retenter les echecs via ``--retry-errors``.
    """
    signatures: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for lineno, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                LOGGER.warning("%s:%d: ligne de sortie illisible ignoree", path, lineno)
                continue
            if not isinstance(obj, dict):
                continue
            signature = obj.get("signature")
            if not isinstance(signature, str):
                continue
            if done_only and obj.get("error") is not None:
                continue
            signatures.add(signature)
    return signatures


def _read_parquet_signatures(path: pathlib.Path, *, done_only: bool) -> set[str]:
    """Lit les signatures d'un Parquet, eventuellement seulement les succes."""
    _, pq = _require_pyarrow()
    parquet_file = pq.ParquetFile(path)
    names = set(parquet_file.schema_arrow.names)
    if "signature" not in names:
        raise ValueError(f"{path}: colonne signature absente")
    columns = ["signature"]
    if done_only and "error" in names:
        columns.append("error")
    signatures: set[str] = set()
    has_error = "error" in columns
    for batch in parquet_file.iter_batches(batch_size=100_000, columns=columns):
        sig_values = batch.column("signature").to_pylist()
        if has_error:
            error_values = batch.column("error").to_pylist()
            for signature, error in zip(sig_values, error_values):
                if isinstance(signature, str) and error is None:
                    signatures.add(signature)
        else:
            for signature in sig_values:
                if isinstance(signature, str):
                    signatures.add(signature)
    return signatures


def _ensure_trailing_newline(path: pathlib.Path) -> None:
    """Termine une derniere ligne partielle avant un append JSONL."""
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        last = handle.read(1)
    if last != b"\n":
        with path.open("ab") as handle:
            handle.write(b"\n")


class OutputWriter:
    """Interface commune JSONL / Parquet."""

    path: pathlib.Path

    def existing_signatures(self, *, done_only: bool = False) -> set[str]:
        """Signatures deja ecrites (ou seulement les succes si ``done_only``)."""
        raise NotImplementedError

    def open(self) -> None:
        """Prepare l'ecriture."""
        raise NotImplementedError

    def write_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        """Ecrit un lot de lignes (schema de sortie)."""
        raise NotImplementedError

    def close(self) -> None:
        """Ferme le fichier courant, sans fusionner."""
        raise NotImplementedError

    def finalize(self) -> int:
        """Finalise la sortie et retourne le nombre total de lignes."""
        raise NotImplementedError


class JsonlOutput(OutputWriter):
    """Sortie JSONL append-only, compatible reprise."""

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self._handle: Any = None
        self._written = 0

    def existing_signatures(self, *, done_only: bool = False) -> set[str]:
        if not self.path.exists():
            return set()
        return _read_jsonl_signatures(self.path, done_only=done_only)

    def open(self) -> None:
        """Prepare la sortie sans creer de fichier tant qu'aucune ligne n'arrive."""
        self._written = 0

    def write_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._handle is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            _ensure_trailing_newline(self.path)
            self._handle = self.path.open("a", encoding="utf-8", newline="\n")
        for row in rows:
            self._handle.write(
                json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            self._written += 1
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.flush()
            self._handle.close()
            self._handle = None

    def finalize(self) -> int:
        self.close()
        if not self.path.exists():
            return 0
        total = 0
        with self.path.open("r", encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.strip():
                    total += 1
        return total


class ParquetOutput(OutputWriter):
    """Sortie Parquet via des parties fusionnees en fin d'execution.

    Une partie est ecrite pendant l'execution ; si le processus est tue, la
    partie reste lisible et sera fusionnee a la prochaine execution. La fusion
    finale passe par un fichier temporaire puis ``os.replace`` (atomique).
    """

    def __init__(self, path: pathlib.Path) -> None:
        self.path = path
        self.parts_dir = path.parent / f"{path.name}.parts"
        self._writer: Any = None
        self._part_path: pathlib.Path | None = None
        self._written = 0

    def existing_signatures(self, *, done_only: bool = False) -> set[str]:
        signatures: set[str] = set()
        if self.path.exists():
            signatures |= _read_parquet_signatures(self.path, done_only=done_only)
        for part in self._part_files():
            try:
                signatures |= _read_parquet_signatures(part, done_only=done_only)
            except Exception as exc:  # noqa: BLE001 - partie tronquee apres kill
                LOGGER.warning("partie Parquet illisible ignoree %s: %s", part, exc)
        return signatures

    def _part_files(self) -> list[pathlib.Path]:
        if not self.parts_dir.exists():
            return []
        return sorted(self.parts_dir.glob("*.parquet"))

    def open(self) -> None:
        """Prepare l'ecriture ; la partie Parquet est creee au premier lot."""
        self._written = 0

    def write_rows(self, rows: Sequence[dict[str, Any]]) -> None:
        if not rows:
            return
        if self._writer is None:
            _, pq = _require_pyarrow()
            self.parts_dir.mkdir(parents=True, exist_ok=True)
            self._part_path = self.parts_dir / (
                f"part-{time.time_ns()}-{os.getpid()}.parquet"
            )
            self._writer = pq.ParquetWriter(
                str(self._part_path),
                _parquet_schema(),
                compression=_parquet_compression(),
            )
        pa, _ = _require_pyarrow()
        converted = []
        for row in rows:
            tx = row.get("tx")
            converted.append(
                {
                    **row,
                    # Parquet n'aime pas les structs heterogenes (meta/instructions
                    # optionnels) : le JSON brut reste sans perte et stable.
                    "tx": None
                    if tx is None
                    else json.dumps(tx, ensure_ascii=False, separators=(",", ":")),
                }
            )
        table = pa.Table.from_pylist(converted, schema=_parquet_schema())
        self._writer.write_table(table)
        self._written += len(rows)

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def finalize(self) -> int:
        """Fusionne les parties et la sortie existante dans un fichier unique."""
        self.close()
        parts = self._part_files()
        final_exists = self.path.exists()

        if not parts:
            if final_exists:
                _, pq = _require_pyarrow()
                return int(pq.ParquetFile(self.path).metadata.num_rows)
            return 0

        _, pq = _require_pyarrow()
        readable: list[pathlib.Path] = []
        skipped = 0
        for part in parts:
            try:
                pq.ParquetFile(part).metadata.num_rows
            except Exception as exc:  # noqa: BLE001 - partie tronquee
                skipped += 1
                LOGGER.warning("partie Parquet ignoree (illisible) %s: %s", part, exc)
                continue
            readable.append(part)

        if not readable:
            if final_exists:
                return int(pq.ParquetFile(self.path).metadata.num_rows)
            return 0

        if not final_exists and len(readable) == 1:
            os.replace(readable[0], self.path)
            self._cleanup_parts(remove=readable)
            return int(pq.ParquetFile(self.path).metadata.num_rows)

        schema = _parquet_schema()
        pa, _ = _require_pyarrow()
        tmp_path = self.path.with_name(f".{self.path.name}.merge-{os.getpid()}.tmp")
        total = 0
        try:
            writer = pq.ParquetWriter(
                str(tmp_path), schema, compression=_parquet_compression()
            )
            try:
                sources = ([self.path] if final_exists else []) + readable
                for source in sources:
                    parquet_file = pq.ParquetFile(source)
                    total += int(parquet_file.metadata.num_rows)
                    for batch in parquet_file.iter_batches(batch_size=8192):
                        writer.write_table(pa.Table.from_batches([batch], schema=schema))
            finally:
                writer.close()
            # Les parties sont supprimees avant le remplacement atomique :
            # si le processus est tue entre les deux, le cache permet de
            # reconstruire les lignes et on ne fusionne jamais deux fois les
            # memes parties (pas de doublons).
            self._cleanup_parts(remove=readable)
            os.replace(tmp_path, self.path)
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

        if skipped:
            LOGGER.warning(
                "%d partie(s) illisible(s) conservee(s) dans %s (rejouer le cache)",
                skipped,
                self.parts_dir,
            )
        return total

    def _cleanup_parts(self, *, remove: Sequence[pathlib.Path]) -> None:
        """Supprime uniquement les parties effectivement fusionnees."""
        for part in remove:
            try:
                part.unlink()
            except OSError:
                pass
        try:
            self.parts_dir.rmdir()
        except OSError:
            pass


def make_output(path: pathlib.Path | str) -> OutputWriter:
    """Choisit le writer selon l'extension de sortie."""
    path = pathlib.Path(path).expanduser()
    suffix = path.suffix.lower()
    if suffix in {".parquet", ".pq"}:
        return ParquetOutput(path)
    if suffix in {".jsonl", ".ndjson", ".json"}:
        return JsonlOutput(path)
    raise ValueError(
        f"{path}: extension de sortie non supportee (attendu .jsonl ou .parquet)"
    )


def build_output_row(row: SignatureRow, result: FetchResult) -> dict[str, Any]:
    """Construit une ligne de sortie, avec fallback slot/timestamp sur le tx."""
    tx = result.tx
    block_slot = row.block_slot
    block_timestamp = row.block_timestamp
    if isinstance(tx, dict):
        if block_slot is None and isinstance(tx.get("slot"), int):
            block_slot = tx["slot"]
        if block_timestamp is None and isinstance(tx.get("blockTime"), int):
            block_timestamp = tx["blockTime"]
    return {
        "signature": row.signature,
        "pool": row.pool,
        "block_slot": block_slot,
        "block_timestamp": block_timestamp,
        "tx": tx,
        "error": result.error,
        "fetched_at": result.fetched_at,
    }


# ---------------------------------------------------------------------------
# Execution
# ---------------------------------------------------------------------------


@dataclass
class RunStats:
    """Compteurs d'une execution."""

    input_rows: int = 0
    unique_signatures: int = 0
    skipped_existing: int = 0
    cached_hits: int = 0
    pending: int = 0
    attempted: int = 0
    fetched_ok: int = 0
    fetched_error: int = 0
    not_found: int = 0
    unsupported_version: int = 0
    onchain_failed: int = 0
    written_rows: int = 0
    deferred: int = 0
    output_rows_total: int = 0
    interrupted: bool = False
    elapsed_s: float = 0.0
    http_requests: int = 0
    http_retries: int = 0
    http_errors: int = 0
    rpc_errors: int = 0
    transport_errors: int = 0
    rate_limit_waits: int = 0


def _log_progress(stats: RunStats, total: int, started: float) -> None:
    """Affiche une progression lisible sur stderr."""
    elapsed = max(time.monotonic() - started, 1e-9)
    LOGGER.info(
        "progression %d/%d | ok=%d erreurs=%d cache=%d | %.2f sig/s",
        stats.attempted,
        total,
        stats.fetched_ok,
        stats.fetched_error,
        stats.cached_hits,
        stats.attempted / elapsed,
    )


def _write_output(
    output: OutputWriter,
    input_path: pathlib.Path,
    existing: set[str],
    results: dict[str, FetchResult],
    cache: TransactionCache | None,
    stats: RunStats,
    *,
    retry_errors: set[str] | None = None,
    completed: set[str] | None = None,
    completed_only: bool = False,
) -> None:
    """Ecrit les lignes dont le resultat est disponible (cache ou run courant).

    Le parcours se fait dans l'ordre du fichier d'entree et relit le cache,
    ce qui evite de garder toutes les transactions en memoire. Les signatures
    differees par ``--limit`` et sans resultat sont simplement ignorees.

    Pour ``--retry-errors``, une signature en erreur n'est reecrite que si elle
    a effectivement ete retentee pendant cette execution (``completed``) :
    sinon l'ancienne ligne d'erreur reste seule, sans doublon.

    Avec ``completed_only`` (mode ``--refresh``), le cache n'est relu que pour
    les signatures effectivement retraitees : les entrees non rafraichies ne
    sont pas recopiees dans la nouvelle sortie.
    """
    retry_errors = retry_errors or set()
    completed = completed or set()
    loader = None
    if cache is not None:

        @functools.lru_cache(maxsize=8192)
        def loader(signature: str) -> FetchResult | None:  # type: ignore[misc]
            return cache.load(signature)

    batch: list[dict[str, Any]] = []
    for row in iter_input_rows(input_path):
        if row.signature in existing:
            continue
        if row.signature in retry_errors and row.signature not in completed:
            continue
        result = results.get(row.signature)
        if result is None and loader is not None:
            if completed_only and row.signature not in completed:
                continue
            result = loader(row.signature)
        if result is None:
            continue
        batch.append(build_output_row(row, result))
        if len(batch) >= 500:
            output.write_rows(batch)
            stats.written_rows += len(batch)
            batch.clear()
    if batch:
        output.write_rows(batch)
        stats.written_rows += len(batch)


def run(args: argparse.Namespace) -> int:
    """Execute le backfill. Retourne un code de sortie Unix."""
    started = time.monotonic()
    stats = RunStats()

    input_path = pathlib.Path(args.input).expanduser()
    output_path = pathlib.Path(args.out).expanduser()
    cache_dir = pathlib.Path(args.cache_dir).expanduser()

    url = resolve_rpc_url(args.rpc_url)
    rps = None if args.rps is not None and args.rps <= 0 else args.rps
    config = RpcConfig(
        url=url,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        backoff_base_s=args.backoff_base,
        backoff_max_s=args.backoff_max,
        retry_jitter=args.retry_jitter,
        rps=rps,
        commitment=args.commitment,
        max_supported_transaction_version=args.max_version,
        encoding=args.encoding,
    )
    LOGGER.info(
        "RPC %s | encoding=%s commitment=%s max_version=%s | rps=%s workers=%d",
        redact_url(config.url),
        config.encoding,
        config.commitment,
        config.max_supported_transaction_version,
        config.rps,
        args.workers,
    )

    cache: TransactionCache | None = None
    if not args.no_cache:
        cache = TransactionCache(
            cache_dir,
            config=config,
            negative_ttl_s=args.cache_negative_ttl,
        )
    client = SolanaRPCClient(config)
    fetcher = TransactionFetcher(
        client,
        cache,
        workers=args.workers,
        cache_negative=args.cache_negative_ttl > 0,
    )
    output = make_output(output_path)

    try:
        existing_all = output.existing_signatures(done_only=False)
        if args.retry_errors:
            existing = output.existing_signatures(done_only=True)
            retry_errors = existing_all - existing
        else:
            existing = existing_all
            retry_errors = set()
        unique_signatures, input_rows = scan_signatures(input_path)
        stats.input_rows = input_rows
        stats.unique_signatures = len(unique_signatures)

        pending: list[str] = []
        for signature in unique_signatures:
            if signature in existing:
                stats.skipped_existing += 1
                continue
            if signature in retry_errors:
                # On force un nouvel appel RPC pour les lignes en erreur,
                # meme si une entree de cache (not_found) existe.
                pending.append(signature)
                continue
            if not args.refresh and cache is not None:
                if cache.load(signature) is not None:
                    stats.cached_hits += 1
                    continue
            pending.append(signature)

        selected = pending if args.limit is None else pending[: args.limit]
        stats.pending = len(pending)
        stats.deferred = len(pending) - len(selected)
        LOGGER.info(
            "%d lignes | %d signatures uniques | %d deja en sortie | "
            "%d en cache | %d a recuperer | %d differees",
            stats.input_rows,
            stats.unique_signatures,
            stats.skipped_existing,
            stats.cached_hits,
            len(selected),
            stats.deferred,
        )

        results: dict[str, FetchResult] = {}
        completed: set[str] = set()

        def use_cache_for(signature: str) -> bool:
            return not args.refresh and signature not in retry_errors

        stop_event = threading.Event()
        try:
            for result in fetcher.fetch_many(
                selected,
                stop_event=stop_event,
                use_cache=use_cache_for,
            ):
                stats.attempted += 1
                completed.add(result.signature)
                if result.cached:
                    stats.cached_hits += 1
                elif result.ok:
                    stats.fetched_ok += 1
                else:
                    stats.fetched_error += 1
                    if result.error == ERROR_NOT_FOUND:
                        stats.not_found += 1
                    elif result.error == ERROR_UNSUPPORTED_VERSION:
                        stats.unsupported_version += 1
                if result.onchain_error is not None:
                    stats.onchain_failed += 1
                # Les succes sont normalement dans le cache ; on ne les garde
                # en memoire que si le cache est desactive ou rate l'ecriture.
                if cache is None or (not result.cached and not result.cache_saved):
                    results[result.signature] = result
                if args.progress_every and stats.attempted % args.progress_every == 0:
                    _log_progress(stats, len(selected), started)
        except KeyboardInterrupt:
            stats.interrupted = True
            stop_event.set()
            LOGGER.warning("interruption demandee ; ecriture de ce qui est deja recupere")

        output.open()
        try:
            _write_output(
                output,
                input_path,
                existing,
                results,
                cache,
                stats,
                retry_errors=retry_errors,
                completed=completed,
                completed_only=args.refresh,
            )
        except KeyboardInterrupt:
            stats.interrupted = True
            LOGGER.warning("interruption pendant l'ecriture de la sortie")
        finally:
            output.close()
        stats.output_rows_total = output.finalize()
    finally:
        output.close()

    client_stats = client.stats()
    stats.http_requests = client_stats["requests"]
    stats.http_retries = client_stats["retries"]
    stats.http_errors = client_stats["http_errors"]
    stats.rpc_errors = client_stats["rpc_errors"]
    stats.transport_errors = client_stats["transport_errors"]
    stats.rate_limit_waits = client_stats["rate_limit_waits"]
    stats.elapsed_s = round(time.monotonic() - started, 3)

    summary = dataclasses.asdict(stats)
    summary.update(
        {
            "rpc_endpoint": redact_url(config.url),
            "encoding": config.encoding,
            "commitment": config.commitment,
            "max_supported_transaction_version": config.max_supported_transaction_version,
            "output": str(output_path),
            "cache": None if cache is None else str(cache.root),
        }
    )
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if args.stats_out:
        stats_path = pathlib.Path(args.stats_out).expanduser()
        stats_path.parent.mkdir(parents=True, exist_ok=True)
        stats_path.write_text(
            json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2) + "\n",
            encoding="utf-8",
        )

    if stats.interrupted:
        return 130
    if args.fail_on_error and stats.fetched_error > 0:
        return 2
    return 0


def _positive_int(value: str) -> int:
    """Argparse : entier strictement positif."""
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("valeur > 0 attendue")
    return parsed


def _non_negative_int(value: str) -> int:
    """Argparse : entier positif ou nul."""
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("valeur >= 0 attendue")
    return parsed


def _non_negative_float(value: str) -> float:
    """Argparse : flottant positif ou nul."""
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("valeur >= 0 attendue")
    return parsed


def _max_version(value: str) -> int | None:
    """Argparse : version maximale de transaction (``none`` pour legacy seul)."""
    if value.strip().lower() in {"none", "legacy", "null"}:
        return None
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("version >= 0, ou 'none'")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    """Construit le parseur de la ligne de commande."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--input",
        type=pathlib.Path,
        required=True,
        help="table de signatures (.parquet, .jsonl, .ndjson)",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=DEFAULT_OUTPUT,
        help=f"sortie .jsonl ou .parquet (defaut: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--cache-dir",
        type=pathlib.Path,
        default=DEFAULT_CACHE_DIR,
        help=f"cache disque par signature (defaut: {DEFAULT_CACHE_DIR})",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="desactive le cache (garde les resultats en memoire ; deconseille a grande echelle)",
    )
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="ignore la lecture du cache pour les signatures a recuperer",
    )
    parser.add_argument(
        "--cache-negative-ttl",
        type=_non_negative_float,
        default=float(DEFAULT_NEGATIVE_CACHE_TTL_S),
        help="duree de cache des not_found en secondes (0 desactive, defaut: 86400)",
    )
    parser.add_argument(
        "--retry-errors",
        action="store_true",
        help="retente les signatures dont la sortie existante porte une erreur",
    )
    parser.add_argument(
        "--limit",
        type=_non_negative_int,
        default=None,
        help="nb max de nouvelles signatures reseau pour cette execution (0 = cache seul)",
    )
    parser.add_argument(
        "--rps",
        type=_non_negative_float,
        default=DEFAULT_RPS,
        help=f"requetes/seconde globales, retries inclus (0 = illimite, defaut: {DEFAULT_RPS})",
    )
    parser.add_argument(
        "--workers",
        type=_positive_int,
        default=8,
        help="threads de recuperation (defaut: 8, ne depasse pas --rps)",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_int,
        default=int(DEFAULT_TIMEOUT_S),
        help=f"timeout HTTP en secondes (defaut: {int(DEFAULT_TIMEOUT_S)})",
    )
    parser.add_argument(
        "--max-retries",
        type=_non_negative_int,
        default=DEFAULT_MAX_RETRIES,
        help=f"tentatives supplementaires par requete (defaut: {DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument(
        "--backoff-base",
        type=_non_negative_float,
        default=DEFAULT_BACKOFF_BASE_S,
        help=f"backoff initial en secondes (defaut: {DEFAULT_BACKOFF_BASE_S})",
    )
    parser.add_argument(
        "--backoff-max",
        type=_non_negative_float,
        default=DEFAULT_BACKOFF_MAX_S,
        help=f"backoff maximal en secondes (defaut: {DEFAULT_BACKOFF_MAX_S})",
    )
    parser.add_argument(
        "--retry-jitter",
        type=_non_negative_float,
        default=DEFAULT_RETRY_JITTER,
        help=f"jitter relatif du backoff, 0-1 (defaut: {DEFAULT_RETRY_JITTER})",
    )
    parser.add_argument(
        "--encoding",
        choices=ENCODINGS,
        default=DEFAULT_ENCODING,
        help=f"encodage getTransaction (defaut: {DEFAULT_ENCODING})",
    )
    parser.add_argument(
        "--commitment",
        choices=COMMITMENTS,
        default=DEFAULT_COMMITMENT,
        help=f"commitment RPC (defaut: {DEFAULT_COMMITMENT})",
    )
    parser.add_argument(
        "--max-version",
        type=_max_version,
        default=DEFAULT_MAX_SUPPORTED_TRANSACTION_VERSION,
        help="version max supportee ; 'none' pour legacy seul (defaut: 0)",
    )
    parser.add_argument(
        "--progress-every",
        type=_non_negative_int,
        default=100,
        help="progression toutes les N signatures (0 desactive, defaut: 100)",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="code de sortie 2 si au moins une signature a echoue",
    )
    parser.add_argument(
        "--stats-out",
        type=pathlib.Path,
        default=None,
        help="ecrit le resume JSON dans ce fichier",
    )
    parser.add_argument(
        "--rpc-url",
        default=None,
        help="URL RPC explicite (deconseille : preferer SOLANA_RPC_URL)",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="journalisation en erreur uniquement",
    )
    return parser


def _configure_logging(quiet: bool) -> None:
    """Configure un logging lisible sur stderr."""
    logging.basicConfig(
        level=logging.ERROR if quiet else logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Point d'entree CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)
    _configure_logging(args.quiet)
    try:
        return run(args)
    except (RPCConfigError, ValueError, FileNotFoundError, RuntimeError, OSError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
