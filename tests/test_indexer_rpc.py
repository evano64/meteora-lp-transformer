"""Tests du fetcher RPC Solana (client, cache, script, formats).

Aucun appel reseau externe : un serveur HTTP local simule les reponses
JSON-RPC et les fixtures sont generees dans ``tmp_path``.
"""

from __future__ import annotations

import base64
import json
import pathlib
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "indexer"))

from meteora_lp.indexer.rpc import (  # noqa: E402
    ERROR_NOT_FOUND,
    ERROR_UNSUPPORTED_VERSION,
    FetchResult,
    RateLimiter,
    RPCConfigError,
    RPCError,
    RpcConfig,
    SolanaRPCClient,
    TransactionCache,
    TransactionFetcher,
    redact_url,
    resolve_rpc_url,
    utc_now_iso,
)
import fetch_transactions as ft  # noqa: E402

SIG_A = "5" + "j" * 87
SIG_B = "4" + "k" * 87
SIG_C = "3" + "m" * 87
SIG_D = "2" + "n" * 87
SIG_E = "6" + "p" * 87


# ---------------------------------------------------------------------------
# Fixtures et serveur JSON-RPC mocke
# ---------------------------------------------------------------------------


def make_tx(
    signature: str,
    *,
    slot: int = 250_000_000,
    block_time: int = 1_766_000_000,
    version: int | None = 0,
    err: Any = None,
) -> dict[str, Any]:
    """Transaction JSON-RPC minimale mais realiste (v0 par defaut)."""
    tx: dict[str, Any] = {
        "slot": slot,
        "blockTime": block_time,
        "transaction": {
            "signatures": [signature],
            "message": {
                "header": {
                    "numRequiredSignatures": 1,
                    "numReadonlySignedAccounts": 0,
                    "numReadonlyUnsignedAccounts": 2,
                },
                "accountKeys": [
                    "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo",
                    signature,
                ],
                "recentBlockhash": "11111111111111111111111111111111",
                "instructions": [
                    {"programIdIndex": 0, "accounts": [1], "data": "3Bxs4h2"}
                ],
            },
        },
        "meta": {
            "err": err,
            "fee": 5_000,
            "preBalances": [10_000_000, 0],
            "postBalances": [9_995_000, 0],
            "logMessages": ["Program log: Instruction: Swap"],
            "preTokenBalances": [],
            "postTokenBalances": [],
            "innerInstructions": [],
            "loadedAddresses": {"writable": [], "readonly": []},
            "computeUnitsConsumed": 12_345,
        },
    }
    if version is not None:
        tx["version"] = version
    return tx


def response(request: dict[str, Any], result: Any) -> dict[str, Any]:
    """Enveloppe JSON-RPC standard."""
    return {"jsonrpc": "2.0", "id": request.get("id"), "result": result}


Responder = Callable[[dict[str, Any]], tuple[int, Any, dict[str, str]]]


class MockRPCServer:
    """Serveur HTTP local qui repond aux POST JSON-RPC."""

    def __init__(self, responder: Responder, *, delay_s: float = 0.0) -> None:
        self.responder = responder
        self.delay_s = delay_s
        self.requests: list[dict[str, Any]] = []
        self._lock = threading.Lock()
        self._active = 0
        self.max_active = 0
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.0"

            def do_POST(self) -> None:  # noqa: N802 - API http.server
                with outer._lock:
                    outer._active += 1
                    outer.max_active = max(outer.max_active, outer._active)
                try:
                    length = int(self.headers.get("Content-Length", "0"))
                    raw = self.rfile.read(length)
                    try:
                        request = json.loads(raw)
                    except json.JSONDecodeError:
                        self.send_response(400)
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    with outer._lock:
                        outer.requests.append(request)
                    if outer.delay_s:
                        time.sleep(outer.delay_s)
                    status, payload, extra_headers = outer.responder(request)
                    body = (
                        bytes(payload)
                        if isinstance(payload, (bytes, bytearray))
                        else json.dumps(payload).encode("utf-8")
                    )
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    for name, value in extra_headers.items():
                        self.send_header(name, value)
                    self.end_headers()
                    try:
                        self.wfile.write(body)
                    except BrokenPipeError:
                        pass
                finally:
                    with outer._lock:
                        outer._active -= 1

            def log_message(self, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> "MockRPCServer":
        self._thread.start()
        return self

    def __exit__(self, *exc_info: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=5)

    @property
    def url(self) -> str:
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    @property
    def request_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def reset_requests(self) -> None:
        with self._lock:
            self.requests.clear()


def plain_responder(txs: dict[str, dict[str, Any] | None]) -> Responder:
    """Repond le tx fourni, ou ``null`` si absent du mapping."""

    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        signature = request["params"][0]
        return 200, response(request, txs.get(signature)), {}

    return responder


def make_config(url: str, **overrides: Any) -> RpcConfig:
    """Config de test rapide (pas de sommeil, pas de jitter)."""
    values: dict[str, Any] = {
        "url": url,
        "timeout_s": 5.0,
        "max_retries": 0,
        "backoff_base_s": 0.0,
        "backoff_max_s": 0.0,
        "retry_jitter": 0.0,
        "rps": None,
    }
    values.update(overrides)
    return RpcConfig(**values)


class FakeClock:
    """Horloge virtuelle pour tester le rate-limiter sans dormir."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def clock(self) -> float:
        return self.now

    def sleep(self, delay: float) -> None:
        self.sleeps.append(delay)
        self.now += delay


# ---------------------------------------------------------------------------
# Resolution de l'URL et redaction
# ---------------------------------------------------------------------------


def test_redact_url_hides_query_and_path_secret() -> None:
    redacted = redact_url("https://mainnet.helius-rpc.com/?api-key=SUPER_SECRET")
    assert "SUPER_SECRET" not in redacted
    assert "mainnet.helius-rpc.com" in redacted
    assert redacted.endswith("/...")

    redacted = redact_url("https://rpc.example.com/v2/SUPER_SECRET")
    assert "SUPER_SECRET" not in redacted
    assert redacted == "https://rpc.example.com/..."


def test_resolve_rpc_url_precedence_and_fallbacks(tmp_path: pathlib.Path) -> None:
    env = {"SOLANA_RPC_URL": "https://env.example.com/?key=1"}
    assert (
        resolve_rpc_url(
            "https://explicit.example.com",
            env=env,
            home=tmp_path,
            project_root=tmp_path,
        )
        == "https://explicit.example.com"
    )
    assert (
        resolve_rpc_url(None, env=env, home=tmp_path, project_root=tmp_path)
        == "https://env.example.com/?key=1"
    )

    env_file = tmp_path / "rpc_url.txt"
    env_file.write_text("SOLANA_RPC_URL='https://file.example.com/?key=2'\n", encoding="utf-8")
    assert (
        resolve_rpc_url(
            None,
            env={"SOLANA_RPC_URL_FILE": str(env_file)},
            home=tmp_path,
            project_root=tmp_path,
        )
        == "https://file.example.com/?key=2"
    )

    solana_config = tmp_path / ".config" / "solana" / "cli" / "config.yml"
    solana_config.parent.mkdir(parents=True)
    solana_config.write_text(
        'json_rpc_url: "https://solana-config.example.com"\n', encoding="utf-8"
    )
    assert (
        resolve_rpc_url(None, env={}, home=tmp_path, project_root=tmp_path / "proj")
        == "https://solana-config.example.com"
    )

    project = tmp_path / "project"
    project.mkdir()
    (project / ".env").write_text(
        "OTHER=1\nSOLANA_RPC_URL=https://project.example.com/?k=3\n", encoding="utf-8"
    )
    assert (
        resolve_rpc_url(None, env={}, home=tmp_path / "home", project_root=project)
        == "https://project.example.com/?k=3"
    )

    # Un fichier projet est plus specifique qu'une config Solana globale.
    home_with_solana = tmp_path / "home-solana"
    solana_config = home_with_solana / ".config" / "solana" / "cli" / "config.yml"
    solana_config.parent.mkdir(parents=True)
    solana_config.write_text(
        'json_rpc_url: "https://global.example.com"\n', encoding="utf-8"
    )
    assert (
        resolve_rpc_url(None, env={}, home=home_with_solana, project_root=project)
        == "https://project.example.com/?k=3"
    )


def test_resolve_rpc_url_errors(tmp_path: pathlib.Path) -> None:
    with pytest.raises(RPCConfigError):
        resolve_rpc_url(None, env={}, home=tmp_path, project_root=tmp_path)
    with pytest.raises(RPCConfigError):
        resolve_rpc_url(
            None,
            env={"SOLANA_RPC_URL": "ftp://invalid.example"},
            home=tmp_path,
            project_root=tmp_path,
        )
    with pytest.raises(RPCConfigError):
        resolve_rpc_url(
            None,
            env={"SOLANA_RPC_URL_FILE": str(tmp_path / "missing.txt")},
            home=tmp_path,
            project_root=tmp_path,
        )


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


def test_rate_limiter_spaces_requests_without_burst() -> None:
    clock = FakeClock()
    limiter = RateLimiter(2.0, clock=clock.clock, sleep=clock.sleep)
    limiter.acquire()
    limiter.acquire()
    limiter.acquire()
    assert clock.sleeps == pytest.approx([0.5, 0.5])
    assert limiter.waits == 2
    assert clock.now == pytest.approx(1.0)


def test_rate_limiter_disabled() -> None:
    limiter = RateLimiter(None)
    limiter.acquire()
    assert limiter.waits == 0
    with pytest.raises(ValueError):
        RateLimiter(0.0)


# ---------------------------------------------------------------------------
# Client JSON-RPC : succes, versionnement, retries, erreurs
# ---------------------------------------------------------------------------


def test_get_transaction_json_sends_version_option() -> None:
    tx = make_tx(SIG_A)
    with MockRPCServer(plain_responder({SIG_A: tx})) as server:
        client = SolanaRPCClient(make_config(server.url))
        result = client.get_transaction(SIG_A)
    assert result == tx
    assert result["version"] == 0
    assert server.request_count == 1
    request = server.requests[0]
    assert request["method"] == "getTransaction"
    assert request["params"][0] == SIG_A
    options = request["params"][1]
    assert options["encoding"] == "json"
    assert options["commitment"] == "confirmed"
    assert options["maxSupportedTransactionVersion"] == 0


def test_get_transaction_base64_and_legacy_option_omitted() -> None:
    signature = SIG_B
    encoded = base64.b64encode(b"\x01\x02\x03").decode("ascii")
    tx = {
        "slot": 10,
        "blockTime": 11,
        "version": 0,
        "transaction": [encoded, "base64"],
        "meta": None,
    }
    with MockRPCServer(plain_responder({signature: tx})) as server:
        client = SolanaRPCClient(
            make_config(
                server.url,
                encoding="base64",
                max_supported_transaction_version=None,
            )
        )
        result = client.get_transaction(signature)
    assert result == tx
    options = server.requests[0]["params"][1]
    assert options["encoding"] == "base64"
    assert "maxSupportedTransactionVersion" not in options


def test_get_transaction_null_is_not_an_error() -> None:
    with MockRPCServer(plain_responder({})) as server:
        client = SolanaRPCClient(make_config(server.url))
        assert client.get_transaction(SIG_C) is None


def test_retry_on_http_429_then_success() -> None:
    tx = make_tx(SIG_A)
    calls = {"n": 0}

    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                429,
                {"jsonrpc": "2.0", "id": request.get("id"), "error": {"code": -32429, "message": "Too many requests"}},
                {"Retry-After": "0"},
            )
        return 200, response(request, tx), {}

    with MockRPCServer(responder) as server:
        client = SolanaRPCClient(
            make_config(server.url, max_retries=2, backoff_base_s=0.001, backoff_max_s=0.01)
        )
        assert client.get_transaction(SIG_A) == tx
    assert server.request_count == 2
    stats = client.stats()
    assert stats["requests"] == 2
    assert stats["retries"] == 1
    assert stats["http_errors"] == 1


def test_retry_on_rpc_node_behind_then_success() -> None:
    tx = make_tx(SIG_A)
    calls = {"n": 0}

    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return (
                200,
                {
                    "jsonrpc": "2.0",
                    "id": request.get("id"),
                    "error": {"code": -32005, "message": "Node is behind"},
                },
                {},
            )
        return 200, response(request, tx), {}

    with MockRPCServer(responder) as server:
        client = SolanaRPCClient(
            make_config(server.url, max_retries=2, backoff_base_s=0.001, backoff_max_s=0.01)
        )
        assert client.get_transaction(SIG_A) == tx
    assert server.request_count == 2
    assert client.stats()["rpc_errors"] == 1


def test_non_retryable_rpc_error_is_not_retried() -> None:
    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        return (
            200,
            {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {"code": -32600, "message": "Invalid request"},
            },
            {},
        )

    with MockRPCServer(responder) as server:
        client = SolanaRPCClient(
            make_config(server.url, max_retries=5, backoff_base_s=0.001, backoff_max_s=0.01)
        )
        with pytest.raises(RPCError) as excinfo:
            client.get_transaction(SIG_A)
    assert excinfo.value.retryable is False
    assert excinfo.value.code == -32600
    assert server.request_count == 1


def test_retries_exhausted_raise_retryable_error() -> None:
    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        return 503, {"error": "unavailable"}, {}

    with MockRPCServer(responder) as server:
        client = SolanaRPCClient(
            make_config(server.url, max_retries=2, backoff_base_s=0.001, backoff_max_s=0.01)
        )
        with pytest.raises(RPCError) as excinfo:
            client.get_transaction(SIG_A)
    assert excinfo.value.retryable is True
    assert excinfo.value.http_status == 503
    assert server.request_count == 3


def test_http_401_is_not_retried() -> None:
    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        return 401, {"error": "bad key"}, {}

    with MockRPCServer(responder) as server:
        client = SolanaRPCClient(
            make_config(server.url, max_retries=3, backoff_base_s=0.001, backoff_max_s=0.01)
        )
        with pytest.raises(RPCError) as excinfo:
            client.get_transaction(SIG_A)
    assert excinfo.value.retryable is False
    assert server.request_count == 1


# ---------------------------------------------------------------------------
# Cache disque
# ---------------------------------------------------------------------------


def test_cache_roundtrip_and_hit_avoids_network(tmp_path: pathlib.Path) -> None:
    tx = make_tx(SIG_A)
    cache_dir = tmp_path / "cache"
    with MockRPCServer(plain_responder({SIG_A: tx})) as server:
        config = make_config(server.url)
        cache = TransactionCache(cache_dir, config=config)
        fetcher = TransactionFetcher(SolanaRPCClient(config), cache, workers=1)
        first = fetcher.fetch_one(SIG_A)
        assert first.ok
        assert first.cache_saved is True
        assert not first.cached
        assert server.request_count == 1

        server.reset_requests()
        second = fetcher.fetch_one(SIG_A)
        assert second.cached is True
        assert second.tx == tx
        assert second.fetched_at == first.fetched_at
        assert server.request_count == 0
    assert not list(cache_dir.rglob("*.tmp"))


def test_corrupted_cache_entry_is_ignored(tmp_path: pathlib.Path) -> None:
    tx = make_tx(SIG_A)
    cache_dir = tmp_path / "cache"
    with MockRPCServer(plain_responder({SIG_A: tx})) as server:
        config = make_config(server.url)
        cache = TransactionCache(cache_dir, config=config)
        path = cache.path_for(SIG_A)
        path.parent.mkdir(parents=True)
        path.write_text("{ceci n'est pas du json", encoding="utf-8")
        fetcher = TransactionFetcher(SolanaRPCClient(config), cache, workers=1)
        result = fetcher.fetch_one(SIG_A)
    assert result.ok
    assert server.request_count == 1


def test_cache_fingerprint_depends_on_encoding(tmp_path: pathlib.Path) -> None:
    tx = make_tx(SIG_A)
    with MockRPCServer(plain_responder({SIG_A: tx})) as server:
        json_config = make_config(server.url)
        cache = TransactionCache(tmp_path / "cache", config=json_config)
        fetcher = TransactionFetcher(SolanaRPCClient(json_config), cache, workers=1)
        assert fetcher.fetch_one(SIG_A).ok

        base64_config = make_config(server.url, encoding="base64")
        other_cache = TransactionCache(tmp_path / "cache", config=base64_config)
        assert other_cache.load(SIG_A) is None
        assert other_cache.path_for(SIG_A) == cache.path_for(SIG_A)


def test_negative_cache_ttl(tmp_path: pathlib.Path) -> None:
    config = make_config("https://example.com")
    cache_dir = tmp_path / "cache"
    cache = TransactionCache(cache_dir, config=config, negative_ttl_s=60.0)
    result = FetchResult(
        signature=SIG_A,
        tx=None,
        error=ERROR_NOT_FOUND,
        fetched_at=utc_now_iso(),
    )
    cache.save(result)
    assert cache.load(SIG_A) is not None

    expired = TransactionCache(
        cache_dir,
        config=config,
        negative_ttl_s=60.0,
        clock=lambda: time.time() + 3600,
    )
    assert expired.load(SIG_A) is None


def test_not_found_is_cached_and_counted(tmp_path: pathlib.Path) -> None:
    with MockRPCServer(plain_responder({})) as server:
        config = make_config(server.url)
        cache = TransactionCache(tmp_path / "cache", config=config)
        fetcher = TransactionFetcher(SolanaRPCClient(config), cache, workers=1)
        result = fetcher.fetch_one(SIG_C)
        assert result.error == ERROR_NOT_FOUND
        assert result.tx is None
        assert result.cache_saved is True
        server.reset_requests()
        again = fetcher.fetch_one(SIG_C)
        assert again.cached is True
        assert again.error == ERROR_NOT_FOUND
        assert server.request_count == 0


def test_network_error_is_not_cached(tmp_path: pathlib.Path) -> None:
    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        return 503, {"error": "unavailable"}, {}

    with MockRPCServer(responder) as server:
        config = make_config(
            server.url,
            max_retries=0,
            backoff_base_s=0.0,
            backoff_max_s=0.0,
        )
        cache = TransactionCache(tmp_path / "cache", config=config)
        fetcher = TransactionFetcher(SolanaRPCClient(config), cache, workers=1)
        first = fetcher.fetch_one(SIG_A)
        assert first.error is not None
        assert first.error.startswith("rpc_error:")
        assert first.cache_saved is False
        assert cache.load(SIG_A) is None

        server.reset_requests()
        second = fetcher.fetch_one(SIG_A)
        assert second.cached is False
        assert server.request_count == 1


def test_fetch_many_is_concurrent_and_complete() -> None:
    signatures = [f"{(index % 8) + 2}" + f"{index:02d}" + "z" * 85 for index in range(12)]
    txs = {signature: make_tx(signature) for signature in signatures}
    with MockRPCServer(plain_responder(txs), delay_s=0.02) as server:
        config = make_config(server.url)
        fetcher = TransactionFetcher(SolanaRPCClient(config), None, workers=4)
        results = list(fetcher.fetch_many(signatures))
    assert len(results) == len(signatures)
    assert all(result.ok for result in results)
    assert {result.signature for result in results} == set(signatures)
    assert server.request_count == len(signatures)
    assert server.max_active >= 2


def test_fetch_many_honors_stop_event() -> None:
    with MockRPCServer(plain_responder({SIG_A: make_tx(SIG_A)})) as server:
        config = make_config(server.url)
        fetcher = TransactionFetcher(SolanaRPCClient(config), None, workers=2)
        stop_event = threading.Event()
        stop_event.set()
        results = list(fetcher.fetch_many([SIG_A], stop_event=stop_event))
    assert results == []
    assert server.request_count == 0


def test_unsupported_transaction_version_is_mapped(tmp_path: pathlib.Path) -> None:
    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        return (
            200,
            {
                "jsonrpc": "2.0",
                "id": request.get("id"),
                "error": {
                    "code": -32015,
                    "message": "Transaction version (0) is not supported",
                },
            },
            {},
        )

    with MockRPCServer(responder) as server:
        config = make_config(server.url, max_retries=3)
        cache = TransactionCache(tmp_path / "cache", config=config)
        fetcher = TransactionFetcher(SolanaRPCClient(config), cache, workers=1)
        result = fetcher.fetch_one(SIG_A)
    assert result.error == ERROR_UNSUPPORTED_VERSION
    assert result.cache_saved is False
    assert cache.load(SIG_A) is None
    assert server.request_count == 1


# ---------------------------------------------------------------------------
# Lecture / ecriture : helpers du script
# ---------------------------------------------------------------------------


def write_jsonl(path: pathlib.Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows),
        encoding="utf-8",
    )


def input_row(signature: str, pool: str = "pool-A", slot: int = 100, timestamp: int = 1_700_000_000) -> dict[str, Any]:
    return {
        "signature": signature,
        "pool": pool,
        "block_slot": slot,
        "block_timestamp": timestamp,
    }


# ---------------------------------------------------------------------------
# Tests bout-en-bout du script (JSONL)
# ---------------------------------------------------------------------------


def test_script_end_to_end_jsonl(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    global _LAST_STDOUT
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(
        input_path,
        [
            input_row(SIG_A, "pool-1", 111, 1_700_000_111),
            input_row(SIG_B, "pool-2", 222, 1_700_000_222),
            input_row(SIG_C, "pool-3", 333, 1_700_000_333),
        ],
    )
    txs = {
        SIG_A: make_tx(SIG_A, slot=111, block_time=1_700_000_111),
        SIG_B: make_tx(SIG_B, slot=222, block_time=1_700_000_222, err={"InstructionError": [0, "Custom"]}),
    }
    out_path = tmp_path / "transactions.jsonl"
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        code = ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "2",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
            ]
        )
        captured = capsys.readouterr()
        summary = json.loads(captured.out.strip().splitlines()[-1])
    assert code == 0
    assert summary["fetched_ok"] == 2
    assert summary["fetched_error"] == 1
    assert summary["not_found"] == 1
    assert summary["onchain_failed"] == 1
    assert summary["written_rows"] == 3
    assert summary["output_rows_total"] == 3
    assert server.request_count == 3

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert all(set(row) == set(ft.OUTPUT_COLUMNS) for row in rows)
    by_signature = {row["signature"]: row for row in rows}
    assert by_signature[SIG_A]["pool"] == "pool-1"
    assert by_signature[SIG_A]["block_slot"] == 111
    assert by_signature[SIG_A]["tx"]["slot"] == 111
    assert by_signature[SIG_A]["error"] is None
    assert by_signature[SIG_A]["fetched_at"].endswith("Z")
    assert by_signature[SIG_B]["tx"]["meta"]["err"] is not None
    assert by_signature[SIG_B]["error"] is None
    assert by_signature[SIG_C]["tx"] is None
    assert by_signature[SIG_C]["error"] == ERROR_NOT_FOUND


def test_script_resume_and_limit(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    signatures = [SIG_A, SIG_B, SIG_C, SIG_D, SIG_E]
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(signature) for signature in signatures])
    txs = {signature: make_tx(signature) for signature in signatures}
    out_path = tmp_path / "transactions.jsonl"
    cache_dir = tmp_path / "cache"

    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        base_args = [
            "--input",
            str(input_path),
            "--out",
            str(out_path),
            "--cache-dir",
            str(cache_dir),
            "--rps",
            "0",
            "--workers",
            "2",
            "--max-retries",
            "0",
            "--backoff-base",
            "0",
            "--backoff-max",
            "0",
            "--retry-jitter",
            "0",
            "--progress-every",
            "0",
            "--quiet",
        ]
        assert ft.main([*base_args, "--limit", "2"]) == 0
        first_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert first_summary["pending"] == 5
        assert first_summary["deferred"] == 3
        assert first_summary["output_rows_total"] == 2
        assert server.request_count == 2

        assert ft.main([*base_args, "--limit", "2"]) == 0
        second_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert second_summary["skipped_existing"] == 2
        assert second_summary["deferred"] == 1
        assert second_summary["output_rows_total"] == 4
        assert server.request_count == 4

        assert ft.main(base_args) == 0
        third_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert third_summary["deferred"] == 0
        assert third_summary["output_rows_total"] == 5
        assert server.request_count == 5

        assert ft.main(base_args) == 0
        fourth_summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert fourth_summary["skipped_existing"] == 5
        assert fourth_summary["written_rows"] == 0
        assert server.request_count == 5

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 5
    assert {row["signature"] for row in rows} == set(signatures)


def test_script_deduplicates_rpc_calls_but_keeps_pool_rows(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(
        input_path,
        [
            input_row(SIG_A, "pool-1"),
            input_row(SIG_A, "pool-2"),
            input_row(SIG_B, "pool-2"),
        ],
    )
    txs = {SIG_A: make_tx(SIG_A), SIG_B: make_tx(SIG_B)}
    out_path = tmp_path / "transactions.jsonl"
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        code = ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "2",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
            ]
        )
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0
    assert summary["unique_signatures"] == 2
    assert summary["written_rows"] == 3
    assert server.request_count == 2
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 3
    assert sorted(row["pool"] for row in rows) == ["pool-1", "pool-2", "pool-2"]


def test_script_retry_errors_rewrites_failed_signature(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A)])
    out_path = tmp_path / "transactions.jsonl"
    cache_dir = tmp_path / "cache"
    calls = {"n": 0}

    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        calls["n"] += 1
        if calls["n"] == 1:
            return 503, {"error": "temporarily unavailable"}, {}
        return 200, response(request, make_tx(SIG_A)), {}

    with MockRPCServer(responder) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        base_args = [
            "--input",
            str(input_path),
            "--out",
            str(out_path),
            "--cache-dir",
            str(cache_dir),
            "--rps",
            "0",
            "--workers",
            "1",
            "--max-retries",
            "0",
            "--backoff-base",
            "0",
            "--backoff-max",
            "0",
            "--retry-jitter",
            "0",
            "--progress-every",
            "0",
            "--quiet",
        ]
        assert ft.main(base_args) == 0
        first = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert first["fetched_error"] == 1
        assert server.request_count == 1

        # Sans --retry-errors, la ligne d'erreur est consideree comme faite.
        assert ft.main(base_args) == 0
        second = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert second["skipped_existing"] == 1
        assert server.request_count == 1

        assert ft.main([*base_args, "--retry-errors"]) == 0
        third = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert third["fetched_ok"] == 1
        assert server.request_count == 2

    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 2  # l'ancienne erreur reste, la reprise ajoute le succes
    assert rows[-1]["error"] is None
    assert rows[-1]["tx"] is not None


def test_script_rebuilds_output_from_cache_without_network(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A), input_row(SIG_B)])
    txs = {SIG_A: make_tx(SIG_A), SIG_B: make_tx(SIG_B)}
    out_path = tmp_path / "transactions.jsonl"
    cache_dir = tmp_path / "cache"
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        args = [
            "--input",
            str(input_path),
            "--out",
            str(out_path),
            "--cache-dir",
            str(cache_dir),
            "--rps",
            "0",
            "--workers",
            "1",
            "--max-retries",
            "0",
            "--backoff-base",
            "0",
            "--backoff-max",
            "0",
            "--retry-jitter",
            "0",
            "--progress-every",
            "0",
            "--quiet",
        ]
        assert ft.main([*args, "--limit", "1"]) == 0
        capsys.readouterr()
        assert server.request_count == 1
        out_path.unlink()

        assert ft.main([*args, "--limit", "0"]) == 0
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert summary["cached_hits"] == 1
        assert summary["deferred"] == 1
        assert summary["written_rows"] == 1
        assert server.request_count == 1
    rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
    assert [row["signature"] for row in rows] == [SIG_A]


def test_script_fail_on_error_exit_code(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A)])
    with MockRPCServer(plain_responder({})) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        code = ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(tmp_path / "transactions.jsonl"),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "1",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
                "--fail-on-error",
            ]
        )
        capsys.readouterr()
    assert code == 2


def test_script_retry_errors_respects_limit_without_duplicate(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A), input_row(SIG_B)])
    out_path = tmp_path / "transactions.jsonl"
    cache_dir = tmp_path / "cache"
    failed: set[str] = set()

    def responder(request: dict[str, Any]) -> tuple[int, Any, dict[str, str]]:
        signature = request["params"][0]
        if signature not in failed:
            failed.add(signature)
            return 503, {"error": "temporarily unavailable"}, {}
        return 200, response(request, make_tx(signature)), {}

    with MockRPCServer(responder) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        base_args = [
            "--input",
            str(input_path),
            "--out",
            str(out_path),
            "--cache-dir",
            str(cache_dir),
            "--rps",
            "0",
            "--workers",
            "1",
            "--max-retries",
            "0",
            "--backoff-base",
            "0",
            "--backoff-max",
            "0",
            "--retry-jitter",
            "0",
            "--progress-every",
            "0",
            "--quiet",
        ]
        assert ft.main([*base_args, "--limit", "2"]) == 0
        capsys.readouterr()
        assert server.request_count == 2
        assert len(out_path.read_text(encoding="utf-8").splitlines()) == 2

        assert ft.main([*base_args, "--retry-errors", "--limit", "1"]) == 0
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert summary["fetched_ok"] == 1
        assert server.request_count == 3
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 3  # 2 erreurs initiales + 1 succes, pas de doublon pour la differee

        assert ft.main([*base_args, "--retry-errors"]) == 0
        capsys.readouterr()
        assert server.request_count == 4
        rows = [json.loads(line) for line in out_path.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 4
        assert sum(row["error"] is None for row in rows) == 2


def test_script_no_cache_and_refresh(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A)])
    txs = {SIG_A: make_tx(SIG_A)}
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        out_no_cache = tmp_path / "no_cache.jsonl"
        args = [
            "--input",
            str(input_path),
            "--rps",
            "0",
            "--workers",
            "1",
            "--max-retries",
            "0",
            "--backoff-base",
            "0",
            "--backoff-max",
            "0",
            "--retry-jitter",
            "0",
            "--progress-every",
            "0",
            "--quiet",
        ]
        assert ft.main([*args, "--out", str(out_no_cache), "--no-cache"]) == 0
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
        assert summary["fetched_ok"] == 1
        assert out_no_cache.exists()

        cache_dir = tmp_path / "cache"
        out_first = tmp_path / "first.jsonl"
        assert ft.main([*args, "--out", str(out_first), "--cache-dir", str(cache_dir)]) == 0
        capsys.readouterr()
        assert server.request_count == 2

        # --refresh ignore le cache, mais il faut une sortie differente pour
        # que la signature ne soit pas consideree comme deja faite.
        out_refresh = tmp_path / "refresh.jsonl"
        assert ft.main(
            [*args, "--out", str(out_refresh), "--cache-dir", str(cache_dir), "--refresh"]
        ) == 0
        capsys.readouterr()
        assert server.request_count == 3


# ---------------------------------------------------------------------------
# Parquet
# ---------------------------------------------------------------------------


def test_script_end_to_end_parquet(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    input_path = tmp_path / "signatures.parquet"
    table = pa.Table.from_pylist(
        [
            input_row(SIG_A, "pool-1", 10, 1_700_000_010),
            input_row(SIG_B, "pool-2", 20, 1_700_000_020),
        ]
    )
    pq.write_table(table, input_path)

    txs = {SIG_A: make_tx(SIG_A, slot=10), SIG_B: make_tx(SIG_B, slot=20)}
    out_path = tmp_path / "transactions.parquet"
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        code = ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "2",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
                "--stats-out",
                str(tmp_path / "stats.json"),
            ]
        )
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0
    assert summary["written_rows"] == 2
    stats_file = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert stats_file["fetched_ok"] == 2

    result = pq.read_table(out_path)
    assert result.column_names == list(ft.OUTPUT_COLUMNS)
    assert result.num_rows == 2
    rows = result.to_pylist()
    by_signature = {row["signature"]: row for row in rows}
    assert isinstance(by_signature[SIG_A]["tx"], str)
    tx = json.loads(by_signature[SIG_A]["tx"])
    assert tx["slot"] == 10
    assert by_signature[SIG_A]["error"] is None
    assert by_signature[SIG_A]["pool"] == "pool-1"
    assert not (tmp_path / "transactions.parquet.parts").exists()


def test_parquet_resume_from_interrupted_part(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    pa = pytest.importorskip("pyarrow")
    import pyarrow.parquet as pq

    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A), input_row(SIG_B)])
    txs = {SIG_A: make_tx(SIG_A), SIG_B: make_tx(SIG_B)}
    out_path = tmp_path / "transactions.parquet"
    parts_dir = tmp_path / "transactions.parquet.parts"
    parts_dir.mkdir()
    old_row = {
        "signature": SIG_A,
        "pool": "pool-A",
        "block_slot": 100,
        "block_timestamp": 1_700_000_000,
        "tx": json.dumps(make_tx(SIG_A)),
        "error": None,
        "fetched_at": utc_now_iso(),
    }
    pq.write_table(
        pa.Table.from_pylist([old_row], schema=ft._parquet_schema()),
        parts_dir / "part-old.parquet",
    )

    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        code = ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "1",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
            ]
        )
        summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert code == 0
    assert summary["skipped_existing"] == 1
    assert server.request_count == 1
    assert out_path.exists()
    assert not parts_dir.exists()
    assert pq.read_table(out_path).num_rows == 2


def test_existing_jsonl_partial_line_is_tolerated(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    input_path = tmp_path / "signatures.jsonl"
    write_jsonl(input_path, [input_row(SIG_A), input_row(SIG_B)])
    out_path = tmp_path / "transactions.jsonl"
    out_path.write_text(
        json.dumps(
            {
                "signature": SIG_A,
                "pool": "pool-A",
                "block_slot": 100,
                "block_timestamp": 1_700_000_000,
                "tx": make_tx(SIG_A),
                "error": None,
                "fetched_at": utc_now_iso(),
            }
        )
        + "\n"
        + '{"signature":"tronque", "tx":',
        encoding="utf-8",
    )
    txs = {SIG_B: make_tx(SIG_B)}
    with MockRPCServer(plain_responder(txs)) as server:
        monkeypatch.setenv("SOLANA_RPC_URL", server.url)
        assert ft.main(
            [
                "--input",
                str(input_path),
                "--out",
                str(out_path),
                "--cache-dir",
                str(tmp_path / "cache"),
                "--rps",
                "0",
                "--workers",
                "1",
                "--max-retries",
                "0",
                "--backoff-base",
                "0",
                "--backoff-max",
                "0",
                "--retry-jitter",
                "0",
                "--progress-every",
                "0",
                "--quiet",
            ]
        ) == 0
        capsys.readouterr()
    lines = out_path.read_text(encoding="utf-8").splitlines()
    valid = []
    for line in lines:
        try:
            valid.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    assert {row["signature"] for row in valid} == {SIG_A, SIG_B}
    assert server.request_count == 1


# ---------------------------------------------------------------------------
# Validation des entrees / sorties
# ---------------------------------------------------------------------------


def test_input_validation_errors(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "bad.jsonl"
    write_jsonl(path, [{"signature": SIG_A, "pool": "p", "block_slot": 1}])
    with pytest.raises(ValueError, match="colonnes manquantes"):
        list(ft.iter_input_rows(path))

    path2 = tmp_path / "empty_sig.jsonl"
    write_jsonl(path2, [input_row("")])
    with pytest.raises(ValueError, match="signature vide"):
        list(ft.iter_input_rows(path2))

    path3 = tmp_path / "bad_int.jsonl"
    write_jsonl(path3, [input_row(SIG_A, slot=1.5)])  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="block_slot"):
        list(ft.iter_input_rows(path3))

    with pytest.raises(ValueError):
        ft.make_output(tmp_path / "transactions.csv")


def test_scan_signatures_preserves_order_and_counts_duplicates(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "signatures.jsonl"
    write_jsonl(
        path,
        [input_row(SIG_B), input_row(SIG_A), input_row(SIG_B)],
    )
    signatures, rows = ft.scan_signatures(path)
    assert signatures == [SIG_B, SIG_A]
    assert rows == 3


def test_fetch_result_onchain_error_property() -> None:
    result = FetchResult(
        signature=SIG_A,
        tx=make_tx(SIG_A, err={"InstructionError": [0, "Custom"]}),
        error=None,
        fetched_at=utc_now_iso(),
    )
    assert result.ok
    assert result.onchain_error is not None
    assert result.onchain_error == {"InstructionError": [0, "Custom"]}


def test_rpc_config_validation() -> None:
    with pytest.raises(RPCConfigError):
        RpcConfig(url="ftp://example.com")
    with pytest.raises(ValueError):
        RpcConfig(url="https://example.com", encoding="xml")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RpcConfig(url="https://example.com", max_retries=-1)
    config = RpcConfig(url="https://example.com", max_supported_transaction_version=None)
    assert "maxSupportedTransactionVersion" not in config.transaction_options()
