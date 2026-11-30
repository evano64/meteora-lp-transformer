from __future__ import annotations

import datetime as dt
import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

from meteora_lp.indexer import source as src

PROGRAM = src.PROGRAM_ID
POOL_A = "DnmL7vYnNTACb8e6a4EpbeeeNDW8hwp1EvQZ4BWKCgjK"  # GATO (manifest)
POOL_B = "EDaiLFduGDWR3VJuCBxGxJZiYnFbz5QAXTRnMVttBSP1"  # DacityCoin
POOL_C = "5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv"  # GTA6 (non selectionnee)
USER = "9xQeWvG816bUx9EPf7fMZ9Z9Z9Z9Z9Z9Z9Z9Z9Z9Z9Z9"

ROOT = Path(__file__).resolve().parents[1]


def accounts(*pubkeys: str) -> list[dict[str, object]]:
    return [
        {"pubkey": pubkey, "signer": index == 0, "writable": index != 1}
        for index, pubkey in enumerate(pubkeys)
    ]


def synthetic_schema() -> pa.Schema:
    account_struct = pa.struct(
        [
            ("pubkey", pa.string()),
            ("signer", pa.bool_()),
            ("writable", pa.bool_()),
        ]
    )
    return pa.schema(
        [
            ("signature", pa.string()),
            ("block_slot", pa.int64()),
            ("block_timestamp", pa.timestamp("us")),
            ("index", pa.int64()),
            ("status", pa.string()),
            ("err", pa.string()),
            ("accounts", pa.list_(account_struct)),
            ("log_messages", pa.list_(pa.string())),
        ]
    )


SYNTHETIC_ROWS: list[dict[str, object]] = [
    {
        "signature": "sig-a",
        "block_slot": 100,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 0, 0),
        "index": 0,
        "status": "Success",
        "err": None,
        "accounts": accounts(USER, PROGRAM, POOL_A),
        "log_messages": ["Program log: Instruction: Swap"],
    },
    {
        "signature": "sig-no-program",
        "block_slot": 101,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 1, 0),
        "index": 1,
        "status": "Success",
        "err": None,
        "accounts": accounts(USER, POOL_A),
        "log_messages": [],
    },
    {
        "signature": "sig-b",
        "block_slot": 102,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 2, 0),
        "index": 2,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_B, USER),
        "log_messages": [],
    },
    {
        "signature": "sig-program-only",
        "block_slot": 103,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 3, 0),
        "index": 3,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, USER),
        "log_messages": [],
    },
    {
        "signature": "sig-multi",
        "block_slot": 104,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 4, 0),
        "index": 4,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_A, POOL_B),
        "log_messages": [],
    },
    {
        # Doublon exact : la deduplication doit le supprimer.
        "signature": "sig-a",
        "block_slot": 100,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 0, 0),
        "index": 0,
        "status": "Success",
        "err": None,
        "accounts": accounts(USER, PROGRAM, POOL_A),
        "log_messages": [],
    },
    {
        "signature": "sig-fail",
        "block_slot": 105,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 5, 0),
        "index": 5,
        "status": "Fail",
        "err": "custom program error: 0x1",
        "accounts": accounts(PROGRAM, POOL_A),
        "log_messages": [],
    },
    {
        "signature": "sig-next-day",
        "block_slot": 106,
        "block_timestamp": dt.datetime(2025, 12, 2, 1, 0, 0),
        "index": 6,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_A),
        "log_messages": [],
    },
    {
        "signature": "sig-null-ts",
        "block_slot": 107,
        "block_timestamp": None,
        "index": 7,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_A),
        "log_messages": [],
    },
    {
        # Le programme apparait dans les logs mais pas dans les comptes : exclu
        # par le contrat du filtre.
        "signature": "sig-log-only",
        "block_slot": 108,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 8, 0),
        "index": 8,
        "status": "Success",
        "err": None,
        "accounts": accounts(POOL_A, USER),
        "log_messages": [f"Program {PROGRAM} invoke [1]"],
    },
    {
        "signature": "sig-other-pool",
        "block_slot": 109,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 9, 0),
        "index": 9,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_C),
        "log_messages": [],
    },
    {
        "signature": "sig-dup-account",
        "block_slot": 110,
        "block_timestamp": dt.datetime(2025, 12, 1, 10, 10, 0),
        "index": 10,
        "status": "Success",
        "err": None,
        "accounts": accounts(PROGRAM, POOL_A, POOL_A),
        "log_messages": [],
    },
]


def write_synthetic_parquet(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pylist(SYNTHETIC_ROWS, schema=synthetic_schema())
    pq.write_table(table, path)


def write_string_timestamp_parquet(path: Path) -> None:
    """Variante avec block_timestamp en string ISO (comme le schema JSON)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = synthetic_schema()
    index = schema.get_field_index("block_timestamp")
    schema = schema.set(index, pa.field("block_timestamp", pa.string()))
    rows = []
    for row in SYNTHETIC_ROWS:
        record = dict(row)
        value = record["block_timestamp"]
        record["block_timestamp"] = value.isoformat() if value is not None else None
        rows.append(record)
    pq.write_table(pa.Table.from_pylist(rows, schema=schema), path)


def write_minimal_parquet(path: Path) -> None:
    """Parquet minimal sans index/status/err, pour tester le schema adaptatif."""
    path.parent.mkdir(parents=True, exist_ok=True)
    account_struct = pa.struct(
        [
            ("pubkey", pa.string()),
            ("signer", pa.bool_()),
            ("writable", pa.bool_()),
        ]
    )
    schema = pa.schema(
        [
            ("signature", pa.string()),
            ("block_slot", pa.int64()),
            ("block_timestamp", pa.timestamp("us")),
            ("accounts", pa.list_(account_struct)),
        ]
    )
    row = {
        "signature": "sig-minimal",
        "block_slot": 200,
        "block_timestamp": dt.datetime(2025, 12, 1, 12, 0, 0),
        "accounts": accounts(PROGRAM, POOL_A),
    }
    pq.write_table(pa.Table.from_pylist([row], schema=schema), path)


class SourceTestCase(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self.sample = self.tmp / "txs" / "2025-12-01" / "000000000000.parquet"
        write_synthetic_parquet(self.sample)
        self.pools = [
            src.PoolRef(POOL_A, "GATO"),
            src.PoolRef(POOL_B, "DacityCoin"),
        ]

    def scan(self, **overrides):
        params = {
            "files": [self.sample],
            "pools": self.pools,
            "source": "local",
        }
        params.update(overrides)
        return list(src.scan_parquet_files(**params))

    def test_filter_program_pool_dedup_and_status(self):
        rows = self.scan()
        signatures = sorted(row.signature for row in rows)
        self.assertEqual(
            signatures,
            ["sig-a", "sig-b", "sig-dup-account", "sig-fail", "sig-multi", "sig-multi", "sig-next-day"],
        )
        self.assertNotIn("sig-no-program", signatures)
        self.assertNotIn("sig-program-only", signatures)
        self.assertNotIn("sig-null-ts", signatures)
        self.assertNotIn("sig-log-only", signatures)
        self.assertNotIn("sig-other-pool", signatures)

        by_key = {(row.signature, row.pool): row for row in rows}
        self.assertEqual(len(by_key), 7)
        self.assertEqual(by_key[("sig-multi", POOL_A)].pools, (POOL_A, POOL_B))
        self.assertEqual(by_key[("sig-multi", POOL_A)].n_pools, 2)
        self.assertEqual(by_key[("sig-multi", POOL_B)].pool_name, "DacityCoin")
        self.assertEqual(by_key[("sig-fail", POOL_A)].status, "failed")
        self.assertFalse(by_key[("sig-fail", POOL_A)].success)
        self.assertEqual(by_key[("sig-fail", POOL_A)].raw_status, "Fail")
        self.assertIn("custom program error", by_key[("sig-fail", POOL_A)].error or "")
        self.assertEqual(by_key[("sig-a", POOL_A)].status, "success")
        self.assertTrue(by_key[("sig-a", POOL_A)].success)
        self.assertEqual(by_key[("sig-a", POOL_A)].source, "local")
        self.assertEqual(by_key[("sig-a", POOL_A)].source_file, self.sample.name)
        self.assertEqual(by_key[("sig-a", POOL_A)].day, "2025-12-01")
        self.assertIsInstance(by_key[("sig-a", POOL_A)].block_timestamp, int)

    def test_unique_index_uses_manifest_primary_pool(self):
        rows = src.sort_rows(self.scan())
        unique = src.unique_signature_rows(rows)
        self.assertEqual(len(unique), 6)
        multi = next(row for row in unique if row.signature == "sig-multi")
        self.assertEqual(multi.pool, POOL_A)
        self.assertEqual(multi.pools[0], POOL_A)
        self.assertEqual(multi.n_pools, 2)

    def test_minimal_parquet_without_optional_columns(self):
        path = self.tmp / "minimal" / "sample.parquet"
        write_minimal_parquet(path)
        rows = list(src.scan_parquet_files([path], self.pools, source="local"))
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.signature, "sig-minimal")
        self.assertIsNone(row.tx_index)
        self.assertEqual(row.status, "unknown")
        self.assertIsNone(row.success)
        self.assertIsNone(row.error)

    def test_string_iso_timestamps_are_supported(self):
        path = self.tmp / "string_ts" / "sample.parquet"
        write_string_timestamp_parquet(path)
        rows = list(src.scan_parquet_files([path], self.pools, source="local"))
        self.assertEqual(len(rows), 7)
        self.assertEqual({row.day for row in rows}, {"2025-12-01", "2025-12-02"})
        self.assertTrue(all(isinstance(row.block_timestamp, int) for row in rows))

    def test_date_bounds_are_utc_and_exclusive_end(self):
        start_ts, end_ts = src.epoch_bounds(dt.date(2025, 12, 1), dt.date(2025, 12, 1))
        rows = self.scan(start_ts=start_ts, end_ts=end_ts)
        self.assertNotIn("sig-next-day", {row.signature for row in rows})
        self.assertEqual(len(rows), 6)

    def test_limit_limits_output_rows(self):
        rows = self.scan(limit=2)
        self.assertEqual(len(rows), 2)

    def test_shared_seen_deduplicates_across_scans(self):
        seen: set[tuple[str, str]] = set()
        first = self.scan(seen=seen)
        second = self.scan(seen=seen)
        self.assertEqual(len(first), 7)
        self.assertEqual(second, [])

    def test_empty_files_returns_empty(self):
        self.assertEqual(list(src.scan_parquet_files([], self.pools)), [])

    def test_load_pools_split_and_validation(self):
        manifest = self.tmp / "manifest.json"
        manifest.write_text(
            json.dumps(
                {
                    "tokens": [
                        {"name": "A", "pool": POOL_A, "split": "train", "window_start": 1},
                        {"name": "B", "pool": POOL_B, "split": "test", "window_end": 2},
                        {"name": "A duplicate", "pool": POOL_A, "split": "train"},
                        {
                            "name": "Echec",
                            "pool": POOL_C,
                            "split": "train",
                            "error": "ATH nul",
                        },
                    ]
                }
            ),
            encoding="utf-8",
        )
        pools = src.load_pools(manifest)
        self.assertEqual([pool.address for pool in pools], [POOL_A, POOL_B])
        self.assertEqual(pools[0].window_start, 1)
        self.assertEqual(pools[1].window_end, 2)
        test_pools = src.load_pools(manifest, split="test")
        self.assertEqual([pool.address for pool in test_pools], [POOL_B])

        bad = self.tmp / "bad.json"
        bad.write_text(json.dumps({"tokens": [{"pool": "not-base58"}]}), encoding="utf-8")
        with self.assertRaises(src.SourceError):
            src.load_pools(bad)
        self.assertEqual(src.load_pools(bad, strict=False), [])

    def test_dates_and_status_helpers(self):
        self.assertEqual(src.epoch_to_day(1764547200), "2025-12-01")
        self.assertEqual(
            [day.isoformat() for day in src.daterange(dt.date(2025, 12, 1), dt.date(2025, 12, 2))],
            ["2025-12-01", "2025-12-02"],
        )
        self.assertEqual(src.normalize_status("Success"), ("success", True))
        self.assertEqual(src.normalize_status("Failed"), ("failed", False))
        self.assertEqual(src.normalize_status("Fail"), ("failed", False))
        self.assertEqual(src.normalize_status(None), ("unknown", None))

    def test_collect_local_parquet_outputs_manifest_and_schema(self):
        output = self.tmp / "out"
        manifest = src.collect_signatures(
            self.pools,
            start=dt.date(2025, 12, 1),
            end=dt.date(2025, 12, 2),
            output_dir=output,
            source="local",
            inputs=[self.sample],
            output_format="parquet",
        )
        self.assertEqual(manifest["totals"]["rows"], 7)
        self.assertEqual(manifest["totals"]["unique_signatures"], 6)
        self.assertEqual(manifest["totals"]["days"], 2)
        self.assertTrue((output / "pool_signatures" / "part-2025-12-01.parquet").exists())
        self.assertTrue((output / "pool_signatures" / "part-2025-12-02.parquet").exists())
        self.assertTrue((output / "signatures" / "part-2025-12-01.parquet").exists())
        self.assertTrue((output / "manifest.json").exists())

        table = pq.read_table(output / "pool_signatures")
        self.assertEqual(table.schema.names, [field["name"] for field in src.OUTPUT_FIELDS])
        self.assertEqual(table.num_rows, 7)
        rows = src.read_output_rows(output / "pool_signatures")
        self.assertEqual(len(rows), 7)
        unique = src.read_output_rows(output / "signatures")
        self.assertEqual(len(unique), 6)
        self.assertEqual(len({row.signature for row in unique}), 6)

        manifest_read = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest_read["totals"]["rows"], 7)
        self.assertEqual(manifest_read["schema_version"], src.OUTPUT_SCHEMA_VERSION)
        self.assertEqual(manifest_read["outputs"]["pool_signatures"]["unique_key"], ["signature", "pool"])
        self.assertTrue(manifest_read["limitations"])

        # Resume : les fichiers existent, on ne les reecrit pas.
        again = src.collect_signatures(
            self.pools,
            start=dt.date(2025, 12, 1),
            end=dt.date(2025, 12, 2),
            output_dir=output,
            source="local",
            inputs=[self.sample],
        )
        self.assertEqual(again["totals"]["rows"], 7)
        self.assertEqual([day["written"] for day in again["days"]], [0, 0])

    def test_collect_local_jsonl_limit_and_no_unique(self):
        output = self.tmp / "jsonl"
        manifest = src.collect_signatures(
            self.pools,
            start=dt.date(2025, 12, 1),
            end=dt.date(2025, 12, 1),
            output_dir=output,
            source="local",
            inputs=[self.sample],
            output_format="jsonl",
            limit=3,
            write_unique=False,
        )
        self.assertTrue(manifest["totals"]["truncated_by_limit"])
        self.assertEqual(manifest["totals"]["rows"], 3)
        jsonl = output / "pool_signatures" / "part-2025-12-01.jsonl"
        self.assertTrue(jsonl.exists())
        lines = [json.loads(line) for line in jsonl.read_text(encoding="utf-8").splitlines() if line]
        self.assertEqual(len(lines), 3)
        self.assertIn("pools", lines[0])
        self.assertIsInstance(lines[0]["pools"], list)
        self.assertFalse((output / "signatures").exists())

    def test_limit_does_not_create_empty_future_days(self):
        output = self.tmp / "truncated"
        manifest = src.collect_signatures(
            self.pools,
            start=dt.date(2025, 12, 1),
            end=dt.date(2025, 12, 2),
            output_dir=output,
            source="local",
            inputs=[self.sample],
            limit=1,
        )
        self.assertTrue(manifest["totals"]["truncated_by_limit"])
        self.assertEqual(manifest["totals"]["rows"], 1)
        self.assertEqual([entry["day"] for entry in manifest["days"]], ["2025-12-01"])
        self.assertFalse((output / "pool_signatures" / "part-2025-12-02.parquet").exists())

    def test_fetch_day_partition_parses_index_and_caches(self):
        payload = {
            "partition": "2025-12-01",
            "files": [
                {
                    "name": "000000000000.parquet",
                    "size_bytes": 123,
                    "sha256": "abc",
                    "url": "https://data.solarchive.org/txs/2025-12-01/000000000000.parquet",
                },
                {"name": "not-a-parquet.txt", "size_bytes": 10},
            ],
        }
        cache = self.tmp / "cache"
        with mock.patch.object(src, "_http_json", return_value=payload) as fake:
            partition = src.fetch_day_partition(dt.date(2025, 12, 1), cache_dir=cache)
        self.assertEqual(fake.call_count, 1)
        self.assertEqual(len(partition.files), 1)
        file = partition.files[0]
        self.assertEqual(file.name, "000000000000.parquet")
        self.assertEqual(file.size_bytes, 123)
        self.assertTrue(file.uri.startswith(src.SOLARCHIVE_FILE_BASE))
        self.assertTrue(file.uri.endswith("/txs/2025-12-01/000000000000.parquet"))
        self.assertTrue((cache / "indexes" / "2025-12-01.json").exists())

        # Deuxieme appel : l'index doit venir du cache, sans reseau.
        with mock.patch.object(
            src, "_http_json", side_effect=AssertionError("reseau inattendu")
        ):
            cached = src.fetch_day_partition(dt.date(2025, 12, 1), cache_dir=cache)
        self.assertEqual(cached.files, partition.files)

    def test_discover_local_files_filters_obvious_dates(self):
        other = self.tmp / "txs" / "2025-12-05" / "000000000001.parquet"
        write_synthetic_parquet(other)
        files = src.discover_local_files(
            [self.tmp / "txs"],
            start=dt.date(2025, 12, 1),
            end=dt.date(2025, 12, 1),
        )
        self.assertEqual([file.local_path for file in files], [self.sample.resolve()])

    def test_cli_local_end_to_end(self):
        script = ROOT / "scripts" / "indexer" / "source_signatures.py"
        spec = importlib.util.spec_from_file_location("source_signatures_cli", script)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)

        output = self.tmp / "cli"
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            code = module.main(
                [
                    "--input",
                    str(self.sample),
                    "--pools",
                    f"{POOL_A},{POOL_B}",
                    "--start",
                    "2025-12-01",
                    "--end",
                    "2025-12-01",
                    "--output",
                    str(output),
                    "--format",
                    "jsonl",
                    "--limit",
                    "3",
                ]
            )
        self.assertEqual(code, 0)
        summary = json.loads(buffer.getvalue())
        self.assertEqual(summary["rows"], 3)
        self.assertTrue((output / "pool_signatures" / "part-2025-12-01.jsonl").exists())


if __name__ == "__main__":
    unittest.main()
