"""SQLite progress store for the Meteora dataset pipeline.

The dashboard reads this database. Pipeline workers update it at pool/day
granularity so a long backfill can be followed without parsing logs.

Stages (in order):
    pending -> signatures -> fetch -> decode -> aggregate -> validate -> done
A pool is complete when all of its days are validated.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS pools (
    pool TEXT PRIMARY KEY,
    name TEXT,
    token_symbol TEXT,
    quote TEXT,
    created_utc TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    stage TEXT NOT NULL DEFAULT 'pending',
    days_total INTEGER NOT NULL DEFAULT 0,
    days_done INTEGER NOT NULL DEFAULT 0,
    signatures_total INTEGER,
    signatures_done INTEGER NOT NULL DEFAULT 0,
    txs_total INTEGER,
    txs_done INTEGER NOT NULL DEFAULT 0,
    events_done INTEGER NOT NULL DEFAULT 0,
    slots_total INTEGER NOT NULL DEFAULT 0,
    slots_done INTEGER NOT NULL DEFAULT 0,
    partial_coverage_seconds INTEGER NOT NULL DEFAULT 0,
    bytes_raw INTEGER NOT NULL DEFAULT 0,
    bytes_final INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    updated_at TEXT,
    finished_at TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS pool_days (
    pool TEXT NOT NULL,
    day TEXT NOT NULL,
    stage TEXT NOT NULL DEFAULT 'pending',
    status TEXT NOT NULL DEFAULT 'pending',
    signatures INTEGER NOT NULL DEFAULT 0,
    txs INTEGER NOT NULL DEFAULT 0,
    events INTEGER NOT NULL DEFAULT 0,
    slots_total INTEGER NOT NULL DEFAULT 0,
    slots_done INTEGER NOT NULL DEFAULT 0,
    blocks_done INTEGER NOT NULL DEFAULT 0,
    coverage_seconds INTEGER NOT NULL DEFAULT 0,
    bytes_raw INTEGER NOT NULL DEFAULT 0,
    bytes_final INTEGER NOT NULL DEFAULT 0,
    started_at TEXT,
    finished_at TEXT,
    updated_at TEXT,
    error TEXT,
    PRIMARY KEY (pool, day)
);

CREATE TABLE IF NOT EXISTS workers (
    worker_id TEXT PRIMARY KEY,
    pool TEXT,
    day TEXT,
    slot INTEGER,
    stage TEXT,
    targets INTEGER NOT NULL DEFAULT 0,
    matched INTEGER NOT NULL DEFAULT 0,
    events INTEGER NOT NULL DEFAULT 0,
    bytes INTEGER NOT NULL DEFAULT 0,
    tx_per_s REAL NOT NULL DEFAULT 0,
    slots_per_s REAL NOT NULL DEFAULT 0,
    status TEXT,
    last_event TEXT,
    updated_at TEXT
);

CREATE TABLE IF NOT EXISTS recent_batches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    pool TEXT,
    day TEXT,
    slot INTEGER,
    stage TEXT,
    targets INTEGER NOT NULL DEFAULT 0,
    matched INTEGER NOT NULL DEFAULT 0,
    events INTEGER NOT NULL DEFAULT 0,
    bytes INTEGER NOT NULL DEFAULT 0,
    elapsed_s REAL NOT NULL DEFAULT 0,
    status TEXT,
    error TEXT,
    last_event TEXT,
    created_at TEXT
);

CREATE TABLE IF NOT EXISTS global_state (
    key TEXT PRIMARY KEY,
    value TEXT
);

CREATE INDEX IF NOT EXISTS idx_pools_status ON pools(status);
CREATE INDEX IF NOT EXISTS idx_pools_stage ON pools(stage);
CREATE INDEX IF NOT EXISTS idx_pools_updated ON pools(updated_at);
CREATE INDEX IF NOT EXISTS idx_days_status ON pool_days(status);
CREATE INDEX IF NOT EXISTS idx_workers_status ON workers(status);
CREATE INDEX IF NOT EXISTS idx_batches_id ON recent_batches(id);
"""


def _ensure_columns(conn: sqlite3.Connection) -> None:
    """Add newer columns to an existing SQLite database."""
    additions = {
        "pools": [
            ("events_done", "INTEGER NOT NULL DEFAULT 0"),
            ("slots_total", "INTEGER NOT NULL DEFAULT 0"),
            ("slots_done", "INTEGER NOT NULL DEFAULT 0"),
            ("partial_coverage_seconds", "INTEGER NOT NULL DEFAULT 0"),
        ],
        "pool_days": [
            ("events", "INTEGER NOT NULL DEFAULT 0"),
            ("slots_total", "INTEGER NOT NULL DEFAULT 0"),
            ("slots_done", "INTEGER NOT NULL DEFAULT 0"),
            ("blocks_done", "INTEGER NOT NULL DEFAULT 0"),
            ("coverage_seconds", "INTEGER NOT NULL DEFAULT 0"),
            ("started_at", "TEXT"),
            ("finished_at", "TEXT"),
        ],
    }
    for table, columns in additions.items():
        existing = {str(row[1]) for row in conn.execute(f"PRAGMA table_info({table})")}
        for name, decl in columns:
            if name not in existing:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {decl}")

STAGE_ORDER = [
    "pending",
    "signatures",
    "fetch",
    "decode",
    "aggregate",
    "validate",
    "done",
    "error",
]


def utc_now() -> str:
    return dt.datetime.now(tz=dt.timezone.utc).isoformat()


def connect(path: str | Path) -> sqlite3.Connection:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.executescript(SCHEMA)
    _ensure_columns(conn)
    return conn


def _parse_day(value: str) -> dt.date:
    return dt.date.fromisoformat(value[:10])


def init_from_manifest(
    conn: sqlite3.Connection,
    manifest_path: str | Path,
    *,
    start: str = "2024-11-01",
    end: str = "2025-03-31",
) -> dict[str, Any]:
    data = json.loads(Path(manifest_path).read_text())
    rows = data.get("pools") or []
    start_day = _parse_day(start)
    end_day = _parse_day(end)
    now = utc_now()
    inserted = 0
    for row in rows:
        pool = row.get("pool")
        if not pool:
            continue
        created = (row.get("created_utc") or start)[:10]
        try:
            created_day = _parse_day(created)
        except ValueError:
            created_day = start_day
        pool_start = max(start_day, created_day)
        if pool_start > end_day:
            days_total = 0
        else:
            days_total = (end_day - pool_start).days + 1
        cursor = conn.execute(
            """
            INSERT INTO pools (
                pool, name, token_symbol, quote, created_utc,
                status, stage, days_total, updated_at
            ) VALUES (?, ?, ?, ?, ?, 'pending', 'pending', ?, ?)
            ON CONFLICT(pool) DO UPDATE SET
                name=excluded.name,
                token_symbol=excluded.token_symbol,
                quote=excluded.quote,
                created_utc=excluded.created_utc,
                days_total=excluded.days_total
            """,
            (
                pool,
                row.get("name"),
                row.get("token_key_symbol"),
                row.get("quote"),
                row.get("created_utc"),
                days_total,
                now,
            ),
        )
        if cursor.rowcount:
            inserted += 1
    conn.execute(
        "INSERT OR REPLACE INTO global_state(key, value) VALUES ('manifest', ?)",
        (str(manifest_path),),
    )
    conn.execute(
        "INSERT OR REPLACE INTO global_state(key, value) VALUES ('window', ?)",
        (json.dumps({"start": start, "end": end}),),
    )
    conn.execute(
        "INSERT OR REPLACE INTO global_state(key, value) VALUES ('initialized_at', ?)",
        (now,),
    )
    conn.commit()
    return {"pools": len(rows), "inserted_or_updated": inserted, "days_total": sum(
        int(r["days_total"]) for r in conn.execute("SELECT days_total FROM pools")
    )}


def start_pool(conn: sqlite3.Connection, pool: str, stage: str) -> None:
    now = utc_now()
    conn.execute(
        """
        UPDATE pools SET
            status='running',
            stage=?,
            started_at=COALESCE(started_at, ?),
            updated_at=?,
            error=NULL
        WHERE pool=?
        """,
        (stage, now, now, pool),
    )
    conn.commit()


def update_signatures(
    conn: sqlite3.Connection,
    pool: str,
    *,
    signatures_done: int,
    signatures_total: int | None = None,
    status: str = "running",
) -> None:
    now = utc_now()
    if signatures_total is not None:
        conn.execute(
            """
            UPDATE pools SET signatures_done=?, signatures_total=?,
                status=?, stage='signatures', updated_at=?
            WHERE pool=?
            """,
            (signatures_done, signatures_total, status, now, pool),
        )
    else:
        conn.execute(
            """
            UPDATE pools SET signatures_done=?,
                status=?, stage='signatures', updated_at=?
            WHERE pool=?
            """,
            (signatures_done, status, now, pool),
        )
    conn.commit()


def mark_day(
    conn: sqlite3.Connection,
    pool: str,
    day: str,
    *,
    stage: str,
    status: str,
    signatures: int = 0,
    txs: int = 0,
    events: int = 0,
    slots_total: int | None = None,
    slots_done: int | None = None,
    blocks_done: int | None = None,
    coverage_seconds: int | None = None,
    bytes_raw: int = 0,
    bytes_final: int = 0,
    error: str | None = None,
) -> None:
    now = utc_now()
    existing = conn.execute(
        "SELECT slots_total, slots_done, blocks_done, coverage_seconds, started_at FROM pool_days WHERE pool=? AND day=?",
        (pool, day),
    ).fetchone()
    if slots_total is None:
        slots_total = int(existing["slots_total"]) if existing else 0
    if slots_done is None:
        slots_done = int(existing["slots_done"]) if existing else 0
    if blocks_done is None:
        blocks_done = int(existing["blocks_done"]) if existing else 0
    if coverage_seconds is None:
        coverage_seconds = int(existing["coverage_seconds"]) if existing else 0
    started_at = (existing["started_at"] if existing else None) or now
    finished_at = now if status == "complete" else None
    conn.execute(
        """
        INSERT INTO pool_days (
            pool, day, stage, status, signatures, txs, events,
            slots_total, slots_done, blocks_done, coverage_seconds,
            bytes_raw, bytes_final, started_at, finished_at, updated_at, error
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(pool, day) DO UPDATE SET
            stage=excluded.stage,
            status=excluded.status,
            signatures=excluded.signatures,
            txs=excluded.txs,
            events=excluded.events,
            slots_total=excluded.slots_total,
            slots_done=excluded.slots_done,
            blocks_done=excluded.blocks_done,
            coverage_seconds=excluded.coverage_seconds,
            bytes_raw=excluded.bytes_raw,
            bytes_final=excluded.bytes_final,
            started_at=COALESCE(pool_days.started_at, excluded.started_at),
            finished_at=COALESCE(excluded.finished_at, pool_days.finished_at),
            updated_at=excluded.updated_at,
            error=excluded.error
        """,
        (
            pool, day, stage, status, signatures, txs, events,
            slots_total, slots_done, blocks_done, coverage_seconds,
            bytes_raw, bytes_final, started_at, finished_at, now, error,
        ),
    )
    _refresh_pool(conn, pool)
    conn.commit()


def _refresh_pool(conn: sqlite3.Connection, pool: str) -> None:
    row = conn.execute(
        "SELECT days_total FROM pools WHERE pool=?", (pool,)
    ).fetchone()
    if row is None:
        return
    days_total = int(row["days_total"])
    days_done = int(
        conn.execute(
            "SELECT COUNT(*) FROM pool_days WHERE pool=? AND status='complete'",
            (pool,),
        ).fetchone()[0]
    )
    sums = conn.execute(
        """
        SELECT COALESCE(SUM(signatures),0) AS signatures,
               COALESCE(SUM(txs),0) AS txs,
               COALESCE(SUM(events),0) AS events,
               COALESCE(SUM(slots_total),0) AS slots_total,
               COALESCE(SUM(slots_done),0) AS slots_done,
               COALESCE(SUM(CASE WHEN status!='complete'
                   THEN coverage_seconds * (CAST(slots_done AS REAL) / CASE WHEN slots_total>0 THEN slots_total ELSE 1 END)
                   ELSE 0 END),0) AS partial_coverage_seconds,
               COALESCE(SUM(bytes_raw),0) AS bytes_raw,
               COALESCE(SUM(bytes_final),0) AS bytes_final
        FROM pool_days WHERE pool=?
        """,
        (pool,),
    ).fetchone()
    error = conn.execute(
        "SELECT error FROM pool_days WHERE pool=? AND status='error' ORDER BY day DESC LIMIT 1",
        (pool,),
    ).fetchone()
    now = utc_now()
    if error and error["error"]:
        status = "error"
        stage = "error"
    elif days_total > 0 and days_done >= days_total:
        status = "complete"
        stage = "done"
    else:
        status = "running"
        stage = conn.execute(
            "SELECT stage FROM pool_days WHERE pool=? ORDER BY day DESC LIMIT 1",
            (pool,),
        ).fetchone()
        stage = str(stage["stage"]) if stage else "signatures"
    conn.execute(
        """
        UPDATE pools SET
            days_done=?, signatures_done=?, txs_done=?, events_done=?,
            slots_total=?, slots_done=?, partial_coverage_seconds=?,
            bytes_raw=?, bytes_final=?,
            status=?, stage=?, updated_at=?,
            finished_at=CASE WHEN ?='complete' THEN COALESCE(finished_at, ?) ELSE finished_at END,
            error=?
        WHERE pool=?
        """,
        (
            days_done,
            int(sums["signatures"]),
            int(sums["txs"]),
            int(sums["events"]),
            int(sums["slots_total"]),
            int(sums["slots_done"]),
            int(sums["partial_coverage_seconds"]),
            int(sums["bytes_raw"]),
            int(sums["bytes_final"]),
            status,
            stage,
            now,
            status,
            now,
            (error["error"] if error else None),
            pool,
        ),
    )


def update_worker(
    conn: sqlite3.Connection,
    worker_id: str,
    *,
    pool: str | None = None,
    day: str | None = None,
    slot: int | None = None,
    stage: str | None = None,
    targets: int = 0,
    matched: int = 0,
    events: int = 0,
    bytes_: int = 0,
    tx_per_s: float = 0.0,
    slots_per_s: float = 0.0,
    status: str = "running",
    last_event: str | None = None,
) -> None:
    now = utc_now()
    cutoff = (
        dt.datetime.now(tz=dt.timezone.utc) - dt.timedelta(minutes=10)
    ).isoformat()
    conn.execute("DELETE FROM workers WHERE updated_at < ?", (cutoff,))
    conn.execute(
        """
        INSERT INTO workers (
            worker_id, pool, day, slot, stage, targets, matched, events,
            bytes, tx_per_s, slots_per_s, status, last_event, updated_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(worker_id) DO UPDATE SET
            pool=excluded.pool, day=excluded.day, slot=excluded.slot,
            stage=excluded.stage, targets=excluded.targets,
            matched=excluded.matched, events=excluded.events,
            bytes=excluded.bytes, tx_per_s=excluded.tx_per_s,
            slots_per_s=excluded.slots_per_s, status=excluded.status,
            last_event=excluded.last_event, updated_at=excluded.updated_at
        """,
        (
            worker_id, pool, day, slot, stage, targets, matched, events,
            bytes_, tx_per_s, slots_per_s, status, last_event, now,
        ),
    )
    conn.commit()


def add_batch(
    conn: sqlite3.Connection,
    *,
    pool: str,
    day: str,
    slot: int,
    stage: str,
    targets: int,
    matched: int,
    events: int,
    bytes_: int,
    elapsed_s: float,
    status: str,
    error: str | None = None,
    last_event: str | None = None,
) -> None:
    now = utc_now()
    conn.execute(
        """
        INSERT INTO recent_batches (
            pool, day, slot, stage, targets, matched, events, bytes,
            elapsed_s, status, error, last_event, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            pool, day, slot, stage, targets, matched, events, bytes_,
            elapsed_s, status, error, last_event, now,
        ),
    )
    conn.execute(
        "DELETE FROM recent_batches WHERE id NOT IN "
        "(SELECT id FROM recent_batches ORDER BY id DESC LIMIT 500)"
    )
    conn.commit()


def latest_day(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute(
        """
        SELECT d.*, p.name, p.token_symbol
        FROM pool_days d
        LEFT JOIN pools p ON p.pool=d.pool
        WHERE d.status IN ('running','pending')
        ORDER BY d.updated_at DESC
        LIMIT 1
        """
    ).fetchone()
    return dict(row) if row else None


def current_workers(conn: sqlite3.Connection, limit: int = 32) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM workers "
        "ORDER BY CASE status WHEN 'running' THEN 0 ELSE 1 END, updated_at DESC "
        "LIMIT ?",
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def recent_batches(conn: sqlite3.Connection, limit: int = 50) -> list[dict[str, Any]]:
    rows = conn.execute(
        "SELECT * FROM recent_batches ORDER BY id DESC LIMIT ?", (limit,)
    ).fetchall()
    return [dict(r) for r in rows]


def fail_pool(conn: sqlite3.Connection, pool: str, error: str) -> None:
    now = utc_now()
    conn.execute(
        "UPDATE pools SET status='error', stage='error', error=?, updated_at=? WHERE pool=?",
        (error, now, pool),
    )
    conn.commit()


def totals(conn: sqlite3.Connection) -> dict[str, Any]:
    row = conn.execute(
        """
        SELECT
            COUNT(*) AS total_pools,
            SUM(CASE WHEN status='complete' THEN 1 ELSE 0 END) AS completed_pools,
            SUM(CASE WHEN status='running' THEN 1 ELSE 0 END) AS running_pools,
            SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS error_pools,
            SUM(CASE WHEN status='pending' THEN 1 ELSE 0 END) AS pending_pools,
            SUM(days_total) AS days_total,
            SUM(days_done) AS days_done,
            SUM(signatures_done) AS signatures_done,
            SUM(txs_done) AS txs_done,
            SUM(events_done) AS events_done,
            SUM(slots_total) AS slots_total,
            SUM(slots_done) AS slots_done,
            SUM(bytes_raw) AS bytes_raw,
            SUM(bytes_final) AS bytes_final
        FROM pools
        """
    ).fetchone()
    data = dict(row) if row else {}
    total_pools = int(data.get("total_pools") or 0)
    completed = int(data.get("completed_pools") or 0)
    days_total = int(data.get("days_total") or 0)
    days_done = int(data.get("days_done") or 0)
    data["pools_pct"] = round(completed / total_pools * 100, 3) if total_pools else 0.0
    data["days_pct"] = round(days_done / days_total * 100, 3) if days_total else 0.0
    # The main global bar follows completed pools; days_pct is shown separately.
    data["progress_pct"] = data["pools_pct"]
    data["generated_at"] = utc_now()
    return data


def current_pools(conn: sqlite3.Connection, limit: int = 10) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT pool, name, token_symbol, quote, status, stage,
               days_total, days_done, signatures_total, signatures_done,
               txs_total, txs_done, events_done, slots_total, slots_done,
               partial_coverage_seconds, bytes_raw, bytes_final,
               started_at, updated_at, error
        FROM pools
        WHERE status='running'
        ORDER BY updated_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def recent_pools(conn: sqlite3.Connection, limit: int = 100) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT pool, name, token_symbol, quote, status, stage,
               days_total, days_done, signatures_total, signatures_done,
               txs_done, events_done, slots_total, slots_done,
               partial_coverage_seconds, updated_at, error
        FROM pools
        ORDER BY updated_at DESC
        LIMIT ?
        """,
        (limit,),
    ).fetchall()
    return [dict(r) for r in rows]


def search_pools(
    conn: sqlite3.Connection,
    *,
    query: str = "",
    status: str = "",
    limit: int = 200,
) -> list[dict[str, Any]]:
    sql = """
        SELECT pool, name, token_symbol, quote, status, stage,
               days_total, days_done, signatures_total, signatures_done,
               txs_done, events_done, slots_total, slots_done,
               partial_coverage_seconds, updated_at, error
        FROM pools
        WHERE 1=1
    """
    params: list[Any] = []
    if query:
        sql += " AND (pool LIKE ? OR name LIKE ? OR token_symbol LIKE ?)"
        like = f"%{query}%"
        params.extend([like, like, like])
    if status:
        sql += " AND status=?"
        params.append(status)
    sql += " ORDER BY updated_at DESC LIMIT ?"
    params.append(max(1, min(limit, 2000)))
    rows = conn.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


def pool_detail(conn: sqlite3.Connection, pool: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM pools WHERE pool=?", (pool,)).fetchone()
    if row is None:
        return None
    days = conn.execute(
        "SELECT * FROM pool_days WHERE pool=? ORDER BY day", (pool,)
    ).fetchall()
    data = dict(row)
    data["days"] = [dict(d) for d in days]
    return data


def stage_counts(conn: sqlite3.Connection) -> dict[str, int]:
    rows = conn.execute(
        "SELECT stage, COUNT(*) AS n FROM pools GROUP BY stage ORDER BY stage"
    ).fetchall()
    return {str(r["stage"]): int(r["n"]) for r in rows}
