"""Agregation 5 minutes et ecriture Parquet des etats reconstruits.

Regles d'agregation (identiques pour toutes les fenetres) :

- une bougie ``[start, start + freq)`` ; un evenement exactement a
  ``start + freq`` appartient a la bougie suivante ;
- ``open`` = prix de la bin active au debut de la bougie, avant tout evenement ;
- ``high`` / ``low`` = min/max des prix des bins actives visitees par les swaps
  pendant la bougie (le prix DLMM est constant dans une bin), plus open/close ;
- ``close`` = prix de la bin active a la fin de la bougie ;
- ``volume`` = volume en unites brutes de Y (quote). Pour un swap X -> Y,
  chaque montant brut de X est converti au prix de sa bin ; pour Y -> X, le
  montant est deja en Y. Le volume d'un swap inclut les frais ; la somme des
  ``volume_in_bin`` est exactement ``pool_state_5m.volume`` ;
- ``fees`` = part LP uniquement (hors protocole, hote et limit order), convertie
  en Y au prix de la bin ; la somme des ``fees_in_bin`` est exactement
  ``pool_state_5m.fees`` ;
- ``reserve_x`` / ``reserve_y`` = coffre equivalent en fin de bougie :
  principal des bins + frais LP non reclames + frais protocole non retires
  + offset initial eventuel ;
- ``tvl`` = ``reserve_x * close_price + reserve_y`` en unites brutes de Y ;
- ``active_bin`` = bin active en fin de bougie ;
- ``is_active`` = bin active en fin de bougie (une seule bin par pool/bougie).

Les bougies sans evenement sont emises avec volume/frais nuls et l'etat porte.
Elles peuvent etre desactivees avec ``fill_empty=False``.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import pyarrow as pa
import pyarrow.parquet as pq

from meteora_lp.indexer.reconstruct import (
    AppliedEvent,
    Event,
    LiquidityEventRecord,
    SerializationError,
    StateEngine,
    bucket_start,
    prepare_events,
    timestamp_to_iso,
    to_ms,
    validate_epoch_ms,
)

UINT64 = pa.uint64()
INT32 = pa.int32()
UINT32 = pa.uint32()
FLOAT64 = pa.float64()
STRING = pa.string()
BOOL = pa.bool_()
TIMESTAMP_MS = pa.timestamp("ms", tz="UTC")
DECIMAL256 = pa.decimal256(76, 0)


POOL_STATE_SCHEMA = pa.schema(
    [
        pa.field("timestamp", TIMESTAMP_MS, nullable=False),
        pa.field("pool", STRING, nullable=False),
        pa.field("open", FLOAT64, nullable=False),
        pa.field("high", FLOAT64, nullable=False),
        pa.field("low", FLOAT64, nullable=False),
        pa.field("close", FLOAT64, nullable=False),
        pa.field("volume", UINT64, nullable=False),
        pa.field("fees", UINT64, nullable=False),
        pa.field("active_bin", INT32, nullable=False),
        pa.field("reserve_x", UINT64, nullable=False),
        pa.field("reserve_y", UINT64, nullable=False),
        pa.field("tvl", FLOAT64, nullable=False),
        pa.field("price", FLOAT64, nullable=False),
        # Extensions d'audit.
        pa.field("bucket_end", TIMESTAMP_MS, nullable=False),
        pa.field("swap_count", UINT32, nullable=False),
        pa.field("protocol_fees", UINT64, nullable=False),
    ]
)

BIN_STATE_SCHEMA = pa.schema(
    [
        pa.field("timestamp", TIMESTAMP_MS, nullable=False),
        pa.field("pool", STRING, nullable=False),
        pa.field("bin_id", INT32, nullable=False),
        pa.field("amount_x", UINT64, nullable=False),
        pa.field("amount_y", UINT64, nullable=False),
        pa.field("supply", DECIMAL256, nullable=False),
        pa.field("volume_in_bin", UINT64, nullable=False),
        pa.field("fees_in_bin", UINT64, nullable=False),
        pa.field("is_active", BOOL, nullable=False),
    ]
)

LIQUIDITY_EVENT_SCHEMA = pa.schema(
    [
        pa.field("timestamp", TIMESTAMP_MS, nullable=False),
        pa.field("pool", STRING, nullable=False),
        pa.field("position", STRING, nullable=True),
        pa.field("owner", STRING, nullable=True),
        pa.field("type", STRING, nullable=False),
        pa.field("lower_bin", INT32, nullable=True),
        pa.field("upper_bin", INT32, nullable=True),
        pa.field("amount_x", UINT64, nullable=False),
        pa.field("amount_y", UINT64, nullable=False),
        pa.field("shares", DECIMAL256, nullable=False),
        pa.field("fees", UINT64, nullable=False),
        # Extensions d'audit.
        pa.field("fee_x", UINT64, nullable=False),
        pa.field("fee_y", UINT64, nullable=False),
        pa.field("signature", STRING, nullable=False),
        pa.field("slot", UINT64, nullable=False),
        pa.field("active_bin", INT32, nullable=True),
    ]
)

POSITION_SCHEMA = pa.schema(
    [
        pa.field("position", STRING, nullable=False),
        pa.field("pool", STRING, nullable=False),
        pa.field("owner", STRING, nullable=True),
        pa.field("lower_bin", INT32, nullable=True),
        pa.field("upper_bin", INT32, nullable=True),
        pa.field("liquidity", DECIMAL256, nullable=False),
        pa.field("opened_at", TIMESTAMP_MS, nullable=False),
        pa.field("closed_at", TIMESTAMP_MS, nullable=True),
        # Extensions d'audit.
        pa.field("n_bins", UINT32, nullable=False),
        pa.field("last_update", TIMESTAMP_MS, nullable=False),
        pa.field("status", STRING, nullable=False),
        pa.field("opened_at_estimated", BOOL, nullable=False),
    ]
)

TABLE_SCHEMAS: dict[str, pa.Schema] = {
    "pool_state_5m": POOL_STATE_SCHEMA,
    "bin_state_5m": BIN_STATE_SCHEMA,
    "liquidity_events": LIQUIDITY_EVENT_SCHEMA,
    "positions": POSITION_SCHEMA,
}

TABLE_FILENAMES = {name: f"{name}.parquet" for name in TABLE_SCHEMAS}


# ---------------------------------------------------------------------------
# Serialisation
# ---------------------------------------------------------------------------


def rows_to_table(rows: Sequence[Mapping[str, Any]], schema: pa.Schema) -> pa.Table:
    """Construit une table Arrow en validant les types et les bornes u64."""
    columns = []
    for field in schema:
        values = [row.get(field.name) for row in rows]
        try:
            array = pa.array(values, type=field.type)
        except (pa.ArrowInvalid, pa.ArrowTypeError, OverflowError, ValueError, TypeError) as exc:
            sample = values[:3]
            raise SerializationError(
                f"colonne {field.name} ({field.type}): {exc}; exemples={sample!r}"
            ) from exc
        columns.append(array)
    return pa.Table.from_arrays(columns, schema=schema)


def empty_table(schema: pa.Schema) -> pa.Table:
    """Table Arrow vide avec un schema explicite (pour un Parquet sans lignes)."""
    return rows_to_table([], schema)


def _liquidity_row(record: LiquidityEventRecord) -> dict[str, Any]:
    return {
        "timestamp": record.timestamp,
        "pool": record.pool,
        "position": record.position,
        "owner": record.owner,
        "type": record.type,
        "lower_bin": record.lower_bin,
        "upper_bin": record.upper_bin,
        "amount_x": record.amount_x,
        "amount_y": record.amount_y,
        "shares": record.shares,
        "fees": record.fees,
        "fee_x": record.fee_x,
        "fee_y": record.fee_y,
        "signature": record.signature,
        "slot": record.slot,
        "active_bin": record.active_bin,
    }


# ---------------------------------------------------------------------------
# Accumulation par bougie
# ---------------------------------------------------------------------------


@dataclass
class _BucketAccumulator:
    start: int
    open_price: float
    open_active: int
    high: float
    low: float
    volume_by_bin: dict[int, int] = field(default_factory=dict)
    fees_by_bin: dict[int, int] = field(default_factory=dict)
    volume: int = 0
    fees: int = 0
    protocol_fees: int = 0
    swap_count: int = 0
    event_count: int = 0
    touched: set[int] = field(default_factory=set)
    liquidity_rows: list[dict[str, Any]] = field(default_factory=list)

    def add(self, applied: AppliedEvent) -> None:
        for bin_id, volume in applied.bin_volumes.items():
            self.volume_by_bin[bin_id] = self.volume_by_bin.get(bin_id, 0) + volume
            self.touched.add(bin_id)
        for bin_id, fee in applied.bin_fees.items():
            self.fees_by_bin[bin_id] = self.fees_by_bin.get(bin_id, 0) + fee
            self.touched.add(bin_id)
        for bin_id in applied.affected_bins:
            self.touched.add(bin_id)
        self.volume += applied.volume
        self.fees += applied.fees
        self.protocol_fees += applied.protocol_fees
        self.event_count += 1
        if applied.event.type == "swap":
            self.swap_count += 1
        for price in applied.price_path:
            if math.isfinite(price) and price > 0:
                self.high = max(self.high, price)
                self.low = min(self.low, price)
        for record in applied.liquidity_events:
            self.liquidity_rows.append(_liquidity_row(record))


@dataclass
class TableBatch:
    """Lignes produites pour une bougie (et positions en fin de flux)."""

    pool_rows: list[dict[str, Any]] = field(default_factory=list)
    bin_rows: list[dict[str, Any]] = field(default_factory=list)
    liquidity_rows: list[dict[str, Any]] = field(default_factory=list)
    position_rows: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TableBundle:
    """Tables collectees en memoire (tests, petits volumes)."""

    pool_state_5m: list[dict[str, Any]]
    bin_state_5m: list[dict[str, Any]]
    liquidity_events: list[dict[str, Any]]
    positions: list[dict[str, Any]]
    engine: StateEngine
    window_start: int | None
    window_end: int | None
    freq_minutes: int

    @property
    def rows(self) -> dict[str, int]:
        return {
            "pool_state_5m": len(self.pool_state_5m),
            "bin_state_5m": len(self.bin_state_5m),
            "liquidity_events": len(self.liquidity_events),
            "positions": len(self.positions),
        }


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------


class ReconstructionRunner:
    """Deroule les evenements et produit des :class:`TableBatch` par bougie."""

    def __init__(
        self,
        engine: StateEngine,
        events: Iterable[Event],
        *,
        freq_minutes: int = 5,
        start_ts: int | str | None = None,
        end_ts: int | str | None = None,
        fill_empty: bool = True,
        dedupe: bool = True,
    ) -> None:
        if freq_minutes <= 0:
            raise ValueError("freq_minutes doit etre > 0")
        self.engine = engine
        self.freq_minutes = freq_minutes
        self.width = freq_minutes * 60_000
        self.fill_empty = fill_empty
        prepared = prepare_events(
            events,
            pool=engine.pool,
            dedupe=dedupe,
            warnings=engine.warnings,
        )
        initial_ts = engine.initial.timestamp
        if initial_ts > 0:
            kept: list[Event] = []
            for event in prepared:
                if event.timestamp < initial_ts:
                    engine.warnings.add(
                        "event_before_initial_state",
                        f"{event.type} ts={event.timestamp} < snapshot={initial_ts}",
                        timestamp=event.timestamp,
                    )
                    continue
                kept.append(event)
            prepared = kept
        self.events = prepared

        start_value = to_ms(start_ts) if start_ts is not None else None
        end_value = to_ms(end_ts) if end_ts is not None else None
        if start_value is not None:
            validate_epoch_ms(start_value, name="start")
        if end_value is not None:
            validate_epoch_ms(end_value, name="end")

        initial_bucket = bucket_start(initial_ts, freq_minutes) if initial_ts > 0 else None
        if start_value is not None:
            first = bucket_start(start_value, freq_minutes)
            if initial_bucket is not None and first < initial_bucket:
                engine.warnings.add(
                    "start_before_initial_state",
                    f"start={timestamp_to_iso(first)} borne a {timestamp_to_iso(initial_bucket)}",
                )
                first = initial_bucket
        elif initial_bucket is not None:
            first = initial_bucket
        elif self.events:
            first = bucket_start(self.events[0].timestamp, freq_minutes)
        else:
            first = None

        if first is None:
            self.window_start = None
            self.window_end = None
            self.last_bucket = None
            self.stop_ts = None
            return

        if end_value is not None:
            if end_value <= first:
                raise ValueError(
                    f"end ({timestamp_to_iso(end_value)}) doit etre > start "
                    f"({timestamp_to_iso(first)})"
                )
            last = bucket_start(end_value - 1, freq_minutes)
            stop_ts = end_value
        else:
            if self.events:
                last = bucket_start(self.events[-1].timestamp, freq_minutes)
            else:
                last = first
            stop_ts = last + self.width
        if last < first:
            last = first
        self.window_start = first
        self.window_end = stop_ts
        self.last_bucket = last
        self.stop_ts = stop_ts

    def _new_accumulator(self, start: int) -> _BucketAccumulator:
        price = self.engine.active_price_float()
        return _BucketAccumulator(
            start=start,
            open_price=price,
            open_active=self.engine.active_bin,
            high=price,
            low=price,
        )

    def _build_batch(
        self, accumulator: _BucketAccumulator, bucket_end: int
    ) -> TableBatch:
        engine = self.engine
        close_price = engine.active_price_float()
        high = max(accumulator.high, close_price)
        low = min(accumulator.low, close_price)
        bin_ids = set(engine.live_bin_ids())
        bin_ids.update(accumulator.touched)
        bin_ids.add(engine.active_bin)

        bin_rows: list[dict[str, Any]] = []
        volume_sum = 0
        fee_sum = 0
        for bin_id in sorted(bin_ids):
            bin_state = engine.bins.get(bin_id)
            volume = accumulator.volume_by_bin.get(bin_id, 0)
            fees = accumulator.fees_by_bin.get(bin_id, 0)
            volume_sum += volume
            fee_sum += fees
            bin_rows.append(
                {
                    "timestamp": accumulator.start,
                    "pool": engine.pool,
                    "bin_id": bin_id,
                    "amount_x": bin_state.amount_x if bin_state else 0,
                    "amount_y": bin_state.amount_y if bin_state else 0,
                    "supply": bin_state.supply if bin_state else 0,
                    "volume_in_bin": volume,
                    "fees_in_bin": fees,
                    "is_active": bin_id == engine.active_bin,
                }
            )
        if volume_sum != accumulator.volume:
            engine.violations.add(
                "volume_sum_mismatch",
                f"bins={volume_sum} pool={accumulator.volume}",
                timestamp=accumulator.start,
            )
        if fee_sum != accumulator.fees:
            engine.violations.add(
                "fee_sum_mismatch",
                f"bins={fee_sum} pool={accumulator.fees}",
                timestamp=accumulator.start,
            )
        if engine.strict and engine.violations.total > 0:
            engine.check_invariants(timestamp=accumulator.start, full=False)

        pool_row = {
            "timestamp": accumulator.start,
            "pool": engine.pool,
            "open": accumulator.open_price,
            "high": high,
            "low": low,
            "close": close_price,
            "volume": accumulator.volume,
            "fees": accumulator.fees,
            "active_bin": engine.active_bin,
            "reserve_x": engine.reserve_x,
            "reserve_y": engine.reserve_y,
            "tvl": engine.tvl(),
            "price": close_price,
            "bucket_end": bucket_end,
            "swap_count": accumulator.swap_count,
            "protocol_fees": accumulator.protocol_fees,
        }
        return TableBatch(
            pool_rows=[pool_row],
            bin_rows=bin_rows,
            liquidity_rows=accumulator.liquidity_rows,
        )

    def iter_batches(self) -> Iterator[TableBatch]:
        engine = self.engine
        if self.window_start is None or self.last_bucket is None:
            engine.check_invariants(timestamp=engine.timestamp, full=True)
            position_rows = engine.position_rows()
            if position_rows:
                yield TableBatch(position_rows=position_rows)
            return

        cursor = 0
        event_count = len(self.events)
        first = self.window_start
        # Evenements entre le snapshot et le debut de la fenetre : appliques
        # silencieusement pour obtenir le bon etat d'ouverture.
        while cursor < event_count and self.events[cursor].timestamp < first:
            engine.apply(self.events[cursor])
            cursor += 1

        bucket = first
        accumulator = self._new_accumulator(bucket)
        while bucket <= self.last_bucket:
            apply_until = min(bucket + self.width, self.stop_ts or bucket + self.width)
            while cursor < event_count and self.events[cursor].timestamp < apply_until:
                applied = engine.apply(self.events[cursor])
                accumulator.add(applied)
                cursor += 1
            engine.check_invariants(timestamp=bucket, full=True)
            emit = (
                self.fill_empty
                or accumulator.event_count > 0
                or bucket == first
                or bucket == self.last_bucket
            )
            if emit:
                yield self._build_batch(accumulator, apply_until)
            bucket += self.width
            if bucket > self.last_bucket:
                break
            accumulator = self._new_accumulator(bucket)

        engine.check_invariants(timestamp=self.stop_ts, full=True)
        position_rows = engine.position_rows()
        yield TableBatch(position_rows=position_rows)


def collect_tables(
    engine: StateEngine,
    events: Iterable[Event],
    *,
    freq_minutes: int = 5,
    start_ts: int | str | None = None,
    end_ts: int | str | None = None,
    fill_empty: bool = True,
    dedupe: bool = True,
) -> TableBundle:
    """Version en memoire (tests, petits pools). Voir ``write_reconstruction``."""
    runner = ReconstructionRunner(
        engine,
        events,
        freq_minutes=freq_minutes,
        start_ts=start_ts,
        end_ts=end_ts,
        fill_empty=fill_empty,
        dedupe=dedupe,
    )
    pool_rows: list[dict[str, Any]] = []
    bin_rows: list[dict[str, Any]] = []
    liquidity_rows: list[dict[str, Any]] = []
    position_rows: list[dict[str, Any]] = []
    for batch in runner.iter_batches():
        pool_rows.extend(batch.pool_rows)
        bin_rows.extend(batch.bin_rows)
        liquidity_rows.extend(batch.liquidity_rows)
        position_rows.extend(batch.position_rows)
    return TableBundle(
        pool_state_5m=pool_rows,
        bin_state_5m=bin_rows,
        liquidity_events=liquidity_rows,
        positions=position_rows,
        engine=engine,
        window_start=runner.window_start,
        window_end=runner.window_end,
        freq_minutes=freq_minutes,
    )


# ---------------------------------------------------------------------------
# Ecriture Parquet
# ---------------------------------------------------------------------------


class _ParquetSink:
    """Ecriture incrementale dans un fichier temporaire, renomme en fin de run."""

    def __init__(
        self,
        final_path: Path,
        schema: pa.Schema,
        *,
        compression: str = "zstd",
        row_group_size: int = 100_000,
    ) -> None:
        self.final_path = final_path
        self.tmp_path = final_path.with_name(final_path.name + ".tmp")
        self.schema = schema
        self.row_group_size = row_group_size
        self.buffer: list[dict[str, Any]] = []
        self.rows_written = 0
        self._writer: pq.ParquetWriter | None = pq.ParquetWriter(
            str(self.tmp_path), schema, compression=compression
        )
        self._closed = False

    def write_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        if not rows:
            return
        self.buffer.extend(rows)
        self.rows_written += len(rows)
        if len(self.buffer) >= self.row_group_size:
            self._flush()

    def _flush(self) -> None:
        if not self.buffer:
            return
        table = rows_to_table(self.buffer, self.schema)
        assert self._writer is not None
        self._writer.write_table(table)
        self.buffer.clear()

    def commit(self) -> None:
        if self._closed:
            return
        self._flush()
        assert self._writer is not None
        if self.rows_written == 0:
            self._writer.write_table(empty_table(self.schema))
        self._writer.close()
        self._writer = None
        self._closed = True
        self.tmp_path.replace(self.final_path)

    def abort(self) -> None:
        if self._closed:
            return
        self.buffer.clear()
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception:  # pragma: no cover - fermeture best effort
                pass
            self._writer = None
        self._closed = True
        try:
            self.tmp_path.unlink(missing_ok=True)
        except OSError:  # pragma: no cover
            pass


def make_manifest(
    engine: StateEngine,
    rows: Mapping[str, int],
    *,
    window_start: int | None,
    window_end: int | None,
    freq_minutes: int,
    files: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Construit le manifeste JSON d'un run (compteurs, diagnostics, schemas)."""
    diagnostics = engine.diagnostics()
    row_counts = {name: int(rows.get(name, 0)) for name in TABLE_SCHEMAS}
    manifest: dict[str, Any] = {
        "pool": engine.pool,
        "bin_step": engine.bin_step,
        "freq_minutes": freq_minutes,
        "window": {
            "start_ms": window_start,
            "end_ms": window_end,
            "start": timestamp_to_iso(window_start),
            "end": timestamp_to_iso(window_end),
            "end_exclusive": True,
        },
        "rows": row_counts,
        "stats": diagnostics["stats"],
        "warnings": diagnostics["warnings"],
        "invariants": diagnostics["invariants"],
        "state": {
            "active_bin": diagnostics["active_bin"],
            "reserve_x": diagnostics["reserve_x"],
            "reserve_y": diagnostics["reserve_y"],
            "unclaimed_lp_fee_x": diagnostics["unclaimed_lp_fee_x"],
            "unclaimed_lp_fee_y": diagnostics["unclaimed_lp_fee_y"],
            "protocol_fee_x": diagnostics["protocol_fee_x"],
            "protocol_fee_y": diagnostics["protocol_fee_y"],
            "tracked_bins": diagnostics["tracked_bins"],
            "positions": diagnostics["positions"],
        },
        "files": dict(files or {}),
        "schemas": {
            name: [
                {"name": field.name, "type": str(field.type), "nullable": field.nullable}
                for field in schema
            ]
            for name, schema in TABLE_SCHEMAS.items()
        },
    }
    return manifest


def _write_manifest(out_dir: Path, manifest: Mapping[str, Any]) -> Path:
    path = out_dir / "manifest.json"
    with path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, ensure_ascii=False, allow_nan=False)
        handle.write("\n")
    return path


def write_tables(
    bundle: TableBundle,
    out_dir: str | Path,
    *,
    compression: str = "zstd",
    row_group_size: int = 100_000,
) -> dict[str, Any]:
    """Ecrit un :class:`TableBundle` deja collecte (tests, petits volumes)."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    payload = {
        "pool_state_5m": bundle.pool_state_5m,
        "bin_state_5m": bundle.bin_state_5m,
        "liquidity_events": bundle.liquidity_events,
        "positions": bundle.positions,
    }
    sinks: dict[str, _ParquetSink] = {}
    try:
        for name, rows in payload.items():
            sink = _ParquetSink(
                directory / TABLE_FILENAMES[name],
                TABLE_SCHEMAS[name],
                compression=compression,
                row_group_size=row_group_size,
            )
            sinks[name] = sink
            sink.write_rows(rows)
        for sink in sinks.values():
            sink.commit()
    except Exception:
        for sink in sinks.values():
            sink.abort()
        raise
    files = {name: TABLE_FILENAMES[name] for name in TABLE_SCHEMAS}
    manifest = make_manifest(
        bundle.engine,
        bundle.rows,
        window_start=bundle.window_start,
        window_end=bundle.window_end,
        freq_minutes=bundle.freq_minutes,
        files=files,
    )
    _write_manifest(directory, manifest)
    return manifest


def write_reconstruction(
    engine: StateEngine,
    events: Iterable[Event],
    out_dir: str | Path,
    *,
    freq_minutes: int = 5,
    start_ts: int | str | None = None,
    end_ts: int | str | None = None,
    fill_empty: bool = True,
    dedupe: bool = True,
    compression: str = "zstd",
    row_group_size: int = 100_000,
) -> dict[str, Any]:
    """Version streaming : ecrit les 4 tables sans tout garder en memoire."""
    directory = Path(out_dir)
    directory.mkdir(parents=True, exist_ok=True)
    runner = ReconstructionRunner(
        engine,
        events,
        freq_minutes=freq_minutes,
        start_ts=start_ts,
        end_ts=end_ts,
        fill_empty=fill_empty,
        dedupe=dedupe,
    )
    sinks: dict[str, _ParquetSink] = {}
    counts: Counter[str] = Counter()
    try:
        for name, schema in TABLE_SCHEMAS.items():
            sinks[name] = _ParquetSink(
                directory / TABLE_FILENAMES[name],
                schema,
                compression=compression,
                row_group_size=row_group_size,
            )
        for batch in runner.iter_batches():
            sinks["pool_state_5m"].write_rows(batch.pool_rows)
            sinks["bin_state_5m"].write_rows(batch.bin_rows)
            sinks["liquidity_events"].write_rows(batch.liquidity_rows)
            sinks["positions"].write_rows(batch.position_rows)
            counts["pool_state_5m"] += len(batch.pool_rows)
            counts["bin_state_5m"] += len(batch.bin_rows)
            counts["liquidity_events"] += len(batch.liquidity_rows)
            counts["positions"] += len(batch.position_rows)
        for sink in sinks.values():
            sink.commit()
    except Exception:
        for sink in sinks.values():
            sink.abort()
        raise
    files = {name: TABLE_FILENAMES[name] for name in TABLE_SCHEMAS}
    manifest = make_manifest(
        engine,
        counts,
        window_start=runner.window_start,
        window_end=runner.window_end,
        freq_minutes=freq_minutes,
        files=files,
    )
    _write_manifest(directory, manifest)
    return manifest
