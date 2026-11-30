#!/usr/bin/env python3
"""Multi-endpoint Solana JSON-RPC pool with per-endpoint rate limits.

Goals:
  - aggregate several independent free endpoints (official Solana, public
    providers, local Old Faithful, Helius/Alchemy fallback)
  - respect each endpoint's own request rate
  - fail over automatically on 429/5xx/EOF/RPC errors
  - return full `getBlock` responses (all transactions)

This is not a way to create multiple keys for one provider. Each entry is a
distinct service and keeps its published/fair-use limit.
"""

from __future__ import annotations

import json
import os
import pathlib
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Any


class RpcPoolError(RuntimeError):
    pass


@dataclass
class Endpoint:
    name: str
    url: str
    rps: float = 1.0
    priority: int = 0
    fallback_only: bool = False
    archive: bool = True
    next_at: float = 0.0
    cooldown_until: float = 0.0
    failures: int = 0
    requests: int = 0
    successes: int = 0
    failures_total: int = 0
    disabled: bool = False
    last_error: str = ""


class RpcPool:
    def __init__(
        self,
        endpoints: list[Endpoint],
        *,
        timeout: float = 300.0,
        max_attempts: int | None = None,
    ):
        if not endpoints:
            raise ValueError("pool RPC vide")
        self.endpoints = endpoints
        self.timeout = timeout
        self.max_attempts = max_attempts or max(4, len(endpoints) * 2)
        self._cond = threading.Condition()

    @classmethod
    def from_file(
        cls,
        path: pathlib.Path,
        *,
        timeout: float = 300.0,
        env: dict[str, str] | None = None,
    ) -> "RpcPool":
        payload = json.loads(path.read_text())
        source = env if env is not None else os.environ
        endpoints: list[Endpoint] = []
        for item in payload.get("endpoints", []):
            url = str(item.get("url", ""))
            if url.startswith("${") and url.endswith("}"):
                key = url[2:-1]
                url = source.get(key, "")
                if not url:
                    continue
            if not url:
                continue
            endpoints.append(
                Endpoint(
                    name=str(item.get("name") or url),
                    url=url,
                    rps=max(0.1, float(item.get("rps", 1))),
                    priority=int(item.get("priority", 0)),
                    fallback_only=bool(item.get("fallback_only", False)),
                    archive=bool(item.get("archive", True)),
                )
            )
        return cls(
            endpoints,
            timeout=timeout,
            max_attempts=int(payload.get("max_attempts") or 0) or None,
        )

    def _pick_locked(self) -> Endpoint | None:
        now = time.monotonic()
        healthy = [
            endpoint
            for endpoint in self.endpoints
            if not endpoint.disabled and endpoint.cooldown_until <= now
        ]
        primary = [endpoint for endpoint in healthy if not endpoint.fallback_only]
        candidates = primary or healthy
        if not candidates:
            waits = [
                endpoint.cooldown_until - now
                for endpoint in self.endpoints
                if not endpoint.disabled
            ]
            wait = min(waits) if waits else 1.0
            self._cond.wait(timeout=max(0.1, min(wait, 1.0)))
            return None
        endpoint = min(
            candidates,
            key=lambda item: (max(item.next_at, now), item.priority),
        )
        wait = endpoint.next_at - now
        if wait > 0:
            self._cond.wait(timeout=min(wait, 0.5))
            return None
        endpoint.next_at = now + 1.0 / endpoint.rps
        endpoint.requests += 1
        return endpoint

    def _acquire(self) -> Endpoint:
        with self._cond:
            while True:
                endpoint = self._pick_locked()
                if endpoint is not None:
                    self._cond.notify_all()
                    return endpoint

    def _success(self, endpoint: Endpoint) -> None:
        with self._cond:
            endpoint.successes += 1
            endpoint.failures = 0
            endpoint.cooldown_until = 0.0
            endpoint.last_error = ""
            self._cond.notify_all()

    def _failure(self, endpoint: Endpoint, error: str, cooldown: float) -> None:
        with self._cond:
            endpoint.failures += 1
            endpoint.failures_total += 1
            endpoint.last_error = error
            base = min(60.0, 2.0 ** min(endpoint.failures, 6))
            endpoint.cooldown_until = time.monotonic() + max(cooldown, base)
            self._cond.notify_all()

    def call(
        self,
        method: str,
        params: list[Any],
        *,
        timeout: float | None = None,
    ) -> tuple[Any, int]:
        body = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode()
        errors: list[str] = []
        for _ in range(self.max_attempts):
            endpoint = self._acquire()
            try:
                request = urllib.request.Request(
                    endpoint.url,
                    data=body,
                    headers={
                        "Content-Type": "application/json",
                        "User-Agent": "meteora-lp-rpc-pool/1.0",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(
                    request, timeout=timeout or self.timeout
                ) as response:
                    raw = response.read()
                data = json.loads(raw)
                if data.get("error"):
                    message = str(data["error"])
                    raise RpcPoolError(message)
                self._success(endpoint)
                return data, len(raw)
            except urllib.error.HTTPError as exc:
                retry_after = exc.headers.get("Retry-After") if exc.headers else None
                cooldown = 10.0
                if retry_after:
                    try:
                        cooldown = max(cooldown, float(retry_after))
                    except ValueError:
                        pass
                self._failure(endpoint, f"HTTP {exc.code}", cooldown)
                errors.append(f"{endpoint.name}: HTTP {exc.code}")
            except Exception as exc:  # noqa: BLE001
                self._failure(endpoint, f"{type(exc).__name__}: {exc}", 0.0)
                errors.append(f"{endpoint.name}: {type(exc).__name__}: {exc}")
        raise RpcPoolError("; ".join(errors[-8:]) or "pool RPC failed")

    def stats(self) -> list[dict[str, Any]]:
        with self._cond:
            return [
                {
                    "name": endpoint.name,
                    "url": endpoint.url.split("?")[0],
                    "rps": endpoint.rps,
                    "priority": endpoint.priority,
                    "fallback_only": endpoint.fallback_only,
                    "archive": endpoint.archive,
                    "requests": endpoint.requests,
                    "successes": endpoint.successes,
                    "failures": endpoint.failures_total,
                    "failures_streak": endpoint.failures,
                    "last_error": endpoint.last_error,
                    "disabled": endpoint.disabled,
                }
                for endpoint in self.endpoints
            ]
