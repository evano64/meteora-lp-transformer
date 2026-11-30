"""Recuperation robuste des transactions Solana via JSON-RPC.

Le module ne depend que de la bibliotheque standard (hors pyarrow pour les
formats Parquet, qui restent dans le script). Il fournit :

- la resolution de l'URL RPC : argument explicite, variable d'environnement
  ``SOLANA_RPC_URL``, fichier pointe par ``SOLANA_RPC_URL_FILE``, config du CLI
  Solana, puis fichiers de configuration du projet ;
- un client JSON-RPC avec timeout, retry, backoff exponentiel avec jitter et
  rate-limit global (token bucket) ;
- un cache disque atomique par signature, pour reprendre un backfill apres une
  interruption sans rappeler le RPC pour les transactions deja recuperees ;
- une recuperation concurrente bornee de ``getTransaction``.

Les transactions versionnees (v0) sont demandees avec
``maxSupportedTransactionVersion`` (0 par defaut). L'encodage ``json`` renvoie
une transaction directement exploitable ; l'encodage ``base64`` reduit la
bande passante mais laisse le champ ``transaction`` sous la forme
``[data, "base64"]``.

Aucun secret n'est code en dur et l'URL n'est jamais journalisee en clair :
utiliser :func:`redact_url` pour les logs.
"""

from __future__ import annotations

import email.utils
import hashlib
import http.client
import json
import logging
import os
import pathlib
import random
import re
import socket
import ssl
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

LOGGER = logging.getLogger(__name__)

PROJECT_ROOT = pathlib.Path(__file__).resolve().parents[2]

DEFAULT_COMMITMENT = "confirmed"
DEFAULT_ENCODING = "json"
DEFAULT_MAX_SUPPORTED_TRANSACTION_VERSION = 0
DEFAULT_TIMEOUT_S = 30.0
DEFAULT_MAX_RETRIES = 5
DEFAULT_BACKOFF_BASE_S = 0.5
DEFAULT_BACKOFF_MAX_S = 30.0
DEFAULT_RETRY_JITTER = 0.25
DEFAULT_RPS = 5.0
DEFAULT_NEGATIVE_CACHE_TTL_S = 24 * 60 * 60
CACHE_VERSION = 1

ENCODINGS = ("json", "base64")
COMMITMENTS = ("processed", "confirmed", "finalized")

ERROR_NOT_FOUND = "not_found"
ERROR_UNSUPPORTED_VERSION = "unsupported_transaction_version"

RETRYABLE_HTTP_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
# Codes JSON-RPC rencontres chez Solana / fournisseurs : noeud en retard,
# rate-limit explicite, erreur interne, indisponibilite temporaire.
RETRYABLE_RPC_CODES = frozenset({-32429, -32603, -32005})
RETRYABLE_RPC_MESSAGE = re.compile(
    r"rate.?limit|too many request|429|timed?\s*out|timeout|temporar|"
    r"try again|unavailable|overload|node is (?:behind|unhealthy)|"
    r"internal error|connection reset|service unavailable|"
    r"bad gateway|gateway timeout|50[0234]",
    re.IGNORECASE,
)

_BASE58_SIGNATURE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,120}$")
_ENV_URL_KEY = re.compile(r"^(?:SOLANA_RPC_URL|RPC_URL|JSON_RPC_URL|URL)\s*=\s*(.+)$", re.IGNORECASE)
_YAML_URL_KEY = re.compile(r"^(?:json_rpc_url|rpc_url|url)\s*:\s*(.+)$", re.IGNORECASE)


class RPCError(RuntimeError):
    """Erreur JSON-RPC ou transport, apres epuisement des tentatives.

    Attributes:
        code: code d'erreur JSON-RPC (``-32005`` par exemple), si disponible.
        data: champ ``data`` de la reponse JSON-RPC, si present.
        retryable: indique si l'erreur etait consideree comme transitoire.
        http_status: statut HTTP associe, si l'echec vient du transport.
    """

    def __init__(
        self,
        message: str,
        *,
        code: int | None = None,
        data: Any = None,
        retryable: bool = False,
        http_status: int | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.data = data
        self.retryable = retryable
        self.http_status = http_status


class RPCConfigError(ValueError):
    """Configuration RPC absente ou invalide."""


@dataclass(frozen=True)
class FetchResult:
    """Resultat de la recuperation d'une signature.

    ``tx`` est le resultat brut de ``getTransaction`` (objet JSON), ou ``None``
    en cas d'echec. ``error`` vaut ``None`` si la transaction a ete recuperee,
    meme si elle a echoue on-chain (voir :attr:`onchain_error`).
    """

    signature: str
    tx: dict[str, Any] | None
    error: str | None
    fetched_at: str
    cached: bool = False
    latency_ms: float | None = None
    cache_saved: bool = False

    @property
    def ok(self) -> bool:
        """Vrai si une transaction a ete recuperee (erreur RPC nulle)."""
        return self.error is None and self.tx is not None

    @property
    def onchain_error(self) -> Any:
        """Contenu de ``meta.err`` si la transaction a echoue on-chain."""
        if not isinstance(self.tx, dict):
            return None
        meta = self.tx.get("meta")
        if isinstance(meta, dict):
            return meta.get("err")
        return None


def utc_now_iso() -> str:
    """Retourne l'instant courant en ISO-8601 UTC (suffixe ``Z``)."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def redact_url(url: str) -> str:
    """Masque la cle API et le chemin d'une URL RPC pour les logs.

    Seuls le schema, l'hote et le port sont conserves. Le chemin et la query
    (qui contiennent souvent la cle du fournisseur) sont remplaces par ``/...``.
    """
    try:
        parts = urllib.parse.urlsplit(url)
        port = parts.port
    except ValueError:
        return "<url-invalide>"
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return "<url-invalide>"
    host = parts.hostname
    if port is not None:
        host = f"{host}:{port}"
    suffix = "/..." if (parts.path and parts.path != "/") or parts.query else ""
    return f"{parts.scheme}://{host}{suffix}"


def _clean_url(value: str) -> str | None:
    """Nettoie une valeur de fichier de config et valide le schema HTTP(S)."""
    value = value.strip().strip('"').strip("'").strip()
    if " #" in value:
        value = value.split(" #", 1)[0].strip()
    if not value or value.startswith("$") or "<" in value or ">" in value:
        return None
    try:
        parts = urllib.parse.urlsplit(value)
        _ = parts.port  # peut lever ValueError sur un port invalide
    except ValueError:
        return None
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        return None
    return value


def _read_url_from_file(path: pathlib.Path) -> str | None:
    """Lit une URL dans un fichier brut, ``KEY=VALUE``, YAML ou ``.env``."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _YAML_URL_KEY.match(line)
        if match:
            url = _clean_url(match.group(1))
            if url:
                return url
        match = _ENV_URL_KEY.match(line)
        if match:
            url = _clean_url(match.group(1))
            if url:
                return url
        if line.startswith(("http://", "https://")):
            url = _clean_url(line)
            if url:
                return url
    return None


def resolve_rpc_url(
    explicit: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
    home: pathlib.Path | None = None,
    project_root: pathlib.Path | None = None,
) -> str:
    """Resout l'URL RPC sans jamais coder de secret.

    Ordre de priorite :

    1. argument ``explicit`` (``--rpc-url``) ;
    2. variable d'environnement ``SOLANA_RPC_URL`` ;
    3. fichier pointe par ``SOLANA_RPC_URL_FILE`` ;
    4. fichiers du projet : ``.rpc_url``, ``rpc_url.txt``, ``.solana_rpc_url``,
       ``config/rpc_url.txt``, ``.env``, ``rpc.env`` ;
    5. ``~/.config/solana/cli/config.yml`` (``json_rpc_url``).

    Les fichiers 4 et 5 sont optionnels ; une variable d'environnement invalide
    leve une :class:`RPCConfigError` au lieu d'etre ignoree silencieusement.

    Args:
        explicit: URL fournie sur la ligne de commande.
        env: mapping d'environnement (par defaut ``os.environ``).
        home: repertoire utilisateur (par defaut ``Path.home()``).
        project_root: racine du projet (par defaut la racine de ce fichier).

    Raises:
        RPCConfigError: si aucune source valide n'est trouvee.
    """
    environment = os.environ if env is None else env
    if explicit and explicit.strip():
        url = _clean_url(explicit)
        if url is None:
            raise RPCConfigError("URL RPC explicite invalide (http:// ou https:// attendu)")
        return url

    env_url = environment.get("SOLANA_RPC_URL")
    if env_url and env_url.strip():
        url = _clean_url(env_url)
        if url is None:
            raise RPCConfigError("SOLANA_RPC_URL est definie mais invalide")
        return url

    env_file = environment.get("SOLANA_RPC_URL_FILE")
    if env_file and env_file.strip():
        path = pathlib.Path(env_file).expanduser()
        if not path.is_file():
            raise RPCConfigError(f"SOLANA_RPC_URL_FILE introuvable : {path}")
        url = _read_url_from_file(path)
        if url is None:
            raise RPCConfigError(f"aucune URL RPC valide dans {path}")
        return url

    home_dir = pathlib.Path.home() if home is None else home
    root = PROJECT_ROOT if project_root is None else project_root
    candidates = (
        root / ".rpc_url",
        root / "rpc_url.txt",
        root / ".solana_rpc_url",
        root / "config" / "rpc_url.txt",
        root / ".env",
        root / "rpc.env",
        home_dir / ".config" / "solana" / "cli" / "config.yml",
    )
    for candidate in candidates:
        if not candidate.is_file():
            continue
        url = _read_url_from_file(candidate)
        if url is not None:
            LOGGER.debug("URL RPC lue depuis %s", candidate)
            return url

    raise RPCConfigError(
        "aucune URL RPC configuree : definir SOLANA_RPC_URL, SOLANA_RPC_URL_FILE, "
        "ou renseigner ~/.config/solana/cli/config.yml"
    )


class RateLimiter:
    """Limiteur global de debit (intervalle minimal entre deux requetes).

    Le limiteur est partage par tous les workers : ``--workers`` augmente la
    concurrence mais ne permet jamais de depasser ``rate`` requetes/seconde.
    L'intervalle est applique au *depart* de chaque tentative, retries inclus.
    """

    def __init__(
        self,
        rate: float | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if rate is not None and rate <= 0:
            raise ValueError("rate doit etre > 0, ou None pour desactiver")
        self.rate = rate
        self._interval = 0.0 if rate is None else 1.0 / rate
        self._clock = clock
        self._sleep = sleep
        self._lock = threading.Lock()
        self._next_at: float | None = None
        self.waits = 0

    def acquire(self) -> None:
        """Bloque jusqu'a ce qu'une nouvelle requete soit autorisee."""
        if self._interval <= 0:
            return
        with self._lock:
            now = self._clock()
            if self._next_at is None:
                self._next_at = now
            delay = self._next_at - now
            if delay > 0:
                self.waits += 1
                self._sleep(delay)
                now = self._clock()
            self._next_at = max(now, self._next_at) + self._interval


@dataclass(frozen=True)
class RpcConfig:
    """Configuration d'un client JSON-RPC Solana.

    Les parametres de performance (timeout, retries, rps) n'entrent pas dans
    l'empreinte du cache : les modifier ne doit pas invalider les transactions
    deja telechargees. L'URL, l'encodage, le commitment et la version maximale
    en font partie.
    """

    url: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    max_retries: int = DEFAULT_MAX_RETRIES
    backoff_base_s: float = DEFAULT_BACKOFF_BASE_S
    backoff_max_s: float = DEFAULT_BACKOFF_MAX_S
    retry_jitter: float = DEFAULT_RETRY_JITTER
    rps: float | None = DEFAULT_RPS
    commitment: str = DEFAULT_COMMITMENT
    max_supported_transaction_version: int | None = DEFAULT_MAX_SUPPORTED_TRANSACTION_VERSION
    encoding: str = DEFAULT_ENCODING
    user_agent: str = "meteora-lp-indexer/0.1"

    def __post_init__(self) -> None:
        url = _clean_url(self.url)
        if url is None:
            raise RPCConfigError("URL RPC invalide (http:// ou https:// attendu)")
        object.__setattr__(self, "url", url)
        if self.timeout_s <= 0:
            raise ValueError("timeout_s doit etre > 0")
        if self.max_retries < 0:
            raise ValueError("max_retries doit etre >= 0")
        if self.backoff_base_s < 0 or self.backoff_max_s < 0:
            raise ValueError("les backoffs doivent etre >= 0")
        if self.backoff_max_s < self.backoff_base_s:
            raise ValueError("backoff_max_s doit etre >= backoff_base_s")
        if self.retry_jitter < 0:
            raise ValueError("retry_jitter doit etre >= 0")
        if self.rps is not None and self.rps <= 0:
            raise ValueError("rps doit etre > 0, ou None pour desactiver")
        if self.encoding not in ENCODINGS:
            raise ValueError(f"encoding doit etre dans {ENCODINGS}")
        if self.commitment not in COMMITMENTS:
            raise ValueError(f"commitment doit etre dans {COMMITMENTS}")
        if (
            self.max_supported_transaction_version is not None
            and self.max_supported_transaction_version < 0
        ):
            raise ValueError("max_supported_transaction_version doit etre >= 0 ou None")

    def transaction_options(self) -> dict[str, Any]:
        """Options passees a ``getTransaction``."""
        options: dict[str, Any] = {
            "encoding": self.encoding,
            "commitment": self.commitment,
        }
        if self.max_supported_transaction_version is not None:
            options["maxSupportedTransactionVersion"] = self.max_supported_transaction_version
        return options

    def cache_fingerprint(self) -> str:
        """Empreinte des parametres qui changent le contenu d'une transaction."""
        payload = {
            "url": self.url,
            "commitment": self.commitment,
            "encoding": self.encoding,
            "max_supported_transaction_version": self.max_supported_transaction_version,
        }
        raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()


def _header(headers: Any, name: str) -> str | None:
    """Lit un header de facon tolerante (HTTPMessage ou dict)."""
    if headers is None:
        return None
    try:
        value = headers.get(name)
    except AttributeError:
        return None
    return str(value) if value is not None else None


def _parse_retry_after(value: str | None) -> float | None:
    """Convertit ``Retry-After`` (secondes ou date HTTP) en secondes."""
    if value is None:
        return None
    value = value.strip()
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        parsed = email.utils.parsedate_to_datetime(value)
    except (TypeError, ValueError):
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return max(0.0, (parsed - datetime.now(timezone.utc)).total_seconds())


def _is_retryable_rpc_error(code: int | None, message: str) -> bool:
    """Classe une erreur JSON-RPC en transitoire ou definitive."""
    if code in RETRYABLE_RPC_CODES:
        return True
    if code == -32015:  # version de transaction non supportee
        return False
    lowered = message.lower()
    if "unsupported" in lowered and "version" in lowered:
        return False
    if "not found" in lowered or "invalid param" in lowered:
        return False
    return bool(RETRYABLE_RPC_MESSAGE.search(message))


def _body_excerpt(raw: bytes, limit: int = 300) -> str:
    """Extrait un debut de corps de reponse lisible et non vide."""
    text = raw.decode("utf-8", errors="replace").strip().replace("\n", " ")
    return text[:limit] if text else "<corps vide>"


class SolanaRPCClient:
    """Client JSON-RPC minimal, thread-safe et limite en debit.

    Chaque requete HTTP est independante (pas de ``requests.Session``), ce qui
    evite les problemes de partage de session entre threads. Le rate-limiter
    est partage et les compteurs sont proteges par un verrou.
    """

    def __init__(
        self,
        config: RpcConfig,
        *,
        rate_limiter: RateLimiter | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        random_source: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.rate_limiter = rate_limiter or RateLimiter(config.rps, clock=clock, sleep=sleep)
        self._sleep = sleep
        self._random = random.random if random_source is None else random_source
        self._stats_lock = threading.Lock()
        self._requests = 0
        self._retries = 0
        self._http_errors = 0
        self._rpc_errors = 0
        self._transport_errors = 0
        self._id_lock = threading.Lock()
        self._next_id = 0

    @property
    def endpoint(self) -> str:
        """URL redactee, utilisable dans les logs."""
        return redact_url(self.config.url)

    def stats(self) -> dict[str, int]:
        """Copie coherente des compteurs du client."""
        with self._stats_lock:
            stats = {
                "requests": self._requests,
                "retries": self._retries,
                "http_errors": self._http_errors,
                "rpc_errors": self._rpc_errors,
                "transport_errors": self._transport_errors,
                "rate_limit_waits": self.rate_limiter.waits,
            }
        return stats

    def _bump(self, field: str) -> None:
        with self._stats_lock:
            setattr(self, f"_{field}", getattr(self, f"_{field}") + 1)

    def _request_id(self) -> int:
        with self._id_lock:
            self._next_id += 1
            return self._next_id

    def _sleep_backoff(self, attempt: int, retry_after: float | None, reason: str) -> None:
        """Attend avant une nouvelle tentative (backoff exponentiel + jitter)."""
        delay = min(
            self.config.backoff_max_s,
            self.config.backoff_base_s * (2 ** (attempt - 1)),
        )
        if retry_after is not None:
            delay = min(self.config.backoff_max_s, max(delay, retry_after))
        if delay > 0 and self.config.retry_jitter > 0:
            delay += delay * self.config.retry_jitter * self._random()
        LOGGER.warning(
            "RPC %s : nouvelle tentative %s dans %.2fs (%s)",
            self.endpoint,
            attempt,
            delay,
            reason,
        )
        self._bump("retries")
        if delay > 0:
            self._sleep(delay)

    def call(self, method: str, params: Sequence[Any]) -> Any:
        """Execute un appel JSON-RPC avec retry et retourne ``result``.

        Leve :class:`RPCError` si l'erreur est definitive ou si le nombre de
        tentatives est epuise. Un ``result`` nul (signature inconnue) est
        retourne tel quel, ce n'est pas une exception.
        """
        payload = {
            "jsonrpc": "2.0",
            "id": self._request_id(),
            "method": method,
            "params": list(params),
        }
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        headers = {
            "Content-Type": "application/json",
            "Accept": "application/json",
            "User-Agent": self.config.user_agent,
        }
        max_attempts = self.config.max_retries + 1
        last_error = "echec inconnu"

        for attempt in range(1, max_attempts + 1):
            self.rate_limiter.acquire()
            self._bump("requests")
            request = urllib.request.Request(
                self.config.url,
                data=data,
                headers=headers,
                method="POST",
            )
            status: int
            response_headers: Any
            raw: bytes
            try:
                with urllib.request.urlopen(request, timeout=self.config.timeout_s) as response:
                    status = int(response.status)
                    response_headers = response.headers
                    raw = response.read()
            except urllib.error.HTTPError as exc:
                status = int(exc.code)
                response_headers = exc.headers
                try:
                    raw = exc.read()
                except (OSError, http.client.HTTPException):
                    raw = b""
            except ssl.SSLCertVerificationError as exc:
                raise RPCError(
                    f"{method}: verification TLS echouee: {exc}",
                    retryable=False,
                ) from exc
            except (
                urllib.error.URLError,
                TimeoutError,
                socket.timeout,
                ConnectionError,
                http.client.HTTPException,
                OSError,
            ) as exc:
                self._bump("transport_errors")
                last_error = f"{method}: transport: {exc}"
                if attempt >= max_attempts:
                    raise RPCError(last_error, retryable=True) from exc
                self._sleep_backoff(attempt, None, f"transport: {exc}")
                continue

            if status >= 400:
                self._bump("http_errors")
                excerpt = _body_excerpt(raw)
                retryable = status in RETRYABLE_HTTP_STATUSES
                last_error = f"{method}: HTTP {status}: {excerpt}"
                if not retryable or attempt >= max_attempts:
                    raise RPCError(
                        last_error,
                        retryable=retryable,
                        http_status=status,
                    )
                retry_after = _parse_retry_after(_header(response_headers, "Retry-After"))
                self._sleep_backoff(attempt, retry_after, f"HTTP {status}")
                continue

            try:
                body = json.loads(raw.decode("utf-8", errors="replace"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                last_error = f"{method}: reponse JSON invalide: {exc}"
                if attempt >= max_attempts:
                    raise RPCError(last_error, retryable=True) from exc
                self._sleep_backoff(attempt, None, "reponse JSON invalide")
                continue

            if not isinstance(body, dict):
                raise RPCError(f"{method}: reponse JSON-RPC inattendue (pas un objet)")

            error = body.get("error")
            if error is not None:
                self._bump("rpc_errors")
                if isinstance(error, dict):
                    code = error.get("code")
                    code = int(code) if isinstance(code, int) else None
                    message = str(error.get("message", "erreur RPC"))
                    error_data = error.get("data")
                else:
                    code = None
                    message = str(error)
                    error_data = None
                retryable = _is_retryable_rpc_error(code, message)
                details = f" (code {code})" if code is not None else ""
                last_error = f"{method}: {message}{details}"
                if not retryable or attempt >= max_attempts:
                    raise RPCError(
                        last_error,
                        code=code,
                        data=error_data,
                        retryable=retryable,
                    )
                self._sleep_backoff(attempt, None, f"erreur RPC {code}: {message}")
                continue

            if "result" not in body:
                raise RPCError(f"{method}: reponse JSON-RPC sans champ result")
            return body["result"]

        raise RPCError(last_error, retryable=True)

    def get_transaction(self, signature: str) -> dict[str, Any] | None:
        """Recupere une transaction complete, ou ``None`` si introuvable.

        ``maxSupportedTransactionVersion`` est transmis pour accepter les
        transactions versionnees v0 ; sans cette option, le noeud refuse les
        transactions v0 avec une erreur de deserialisation.
        """
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("signature vide")
        signature = signature.strip()
        result = self.call("getTransaction", [signature, self.config.transaction_options()])
        if result is None:
            return None
        if not isinstance(result, dict):
            raise RPCError("getTransaction: resultat inattendu (objet JSON attendu)")
        return result


def _safe_cache_name(signature: str) -> str:
    """Nom de fichier sur pour une signature (base58 ou hash)."""
    if _BASE58_SIGNATURE.fullmatch(signature):
        return signature
    digest = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    return f"sha256-{digest}"


class TransactionCache:
    """Cache disque JSON, un fichier atomique par signature.

    Le cache est versionne et lie a une empreinte de configuration (URL,
    encodage, commitment, version maximale). Un changement de fournisseur ou
    d'encodage n'utilise donc pas des transactions incompatibles.

    Les signatures valides sont stockees dans un sous-repertoire de deux
    caracteres pour eviter un unique repertoire geant. Les ecritures passent
    par un fichier temporaire puis ``os.replace`` : un fichier present est
    toujours complet (sauf disque plein, signale par ``OSError``).
    """

    def __init__(
        self,
        root: pathlib.Path | str,
        *,
        config: RpcConfig,
        negative_ttl_s: float | None = DEFAULT_NEGATIVE_CACHE_TTL_S,
        clock: Callable[[], float] = time.time,
    ) -> None:
        if negative_ttl_s is not None and negative_ttl_s < 0:
            raise ValueError("negative_ttl_s doit etre >= 0 ou None")
        self.root = pathlib.Path(root).expanduser()
        self.root.mkdir(parents=True, exist_ok=True)
        self.fingerprint = config.cache_fingerprint()
        self.negative_ttl_s = negative_ttl_s
        self._clock = clock

    def path_for(self, signature: str) -> pathlib.Path:
        """Chemin du fichier de cache d'une signature."""
        name = _safe_cache_name(signature)
        return self.root / name[:2] / f"{name}.json"

    def load(self, signature: str) -> FetchResult | None:
        """Charge une entree valide, ou ``None`` si absente/expiree/corrompue."""
        path = self.path_for(signature)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        if not isinstance(data, dict):
            return None
        if data.get("cache_version") != CACHE_VERSION:
            return None
        if data.get("fingerprint") != self.fingerprint:
            return None
        if data.get("signature") != signature:
            return None
        tx = data.get("tx")
        error = data.get("error")
        if tx is not None and not isinstance(tx, dict):
            return None
        if error is not None and not isinstance(error, str):
            return None
        if tx is None and error is None:
            return None
        fetched_at = data.get("fetched_at")
        if not isinstance(fetched_at, str):
            return None
        if error is not None and tx is None:
            if self.negative_ttl_s is not None:
                if self.negative_ttl_s <= 0:
                    return None
                fetched_epoch = _iso_to_epoch(fetched_at)
                if fetched_epoch is None:
                    return None
                if self._clock() - fetched_epoch > self.negative_ttl_s:
                    return None
        return FetchResult(
            signature=signature,
            tx=tx,
            error=error,
            fetched_at=fetched_at,
            cached=True,
            latency_ms=None,
        )

    def save(self, result: FetchResult) -> None:
        """Ecrit une entree de facon atomique."""
        path = self.path_for(result.signature)
        path.parent.mkdir(parents=True, exist_ok=True)
        envelope = {
            "cache_version": CACHE_VERSION,
            "fingerprint": self.fingerprint,
            "signature": result.signature,
            "fetched_at": result.fetched_at,
            "tx": result.tx,
            "error": result.error,
        }
        data = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        tmp_path = path.with_name(
            f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)


def _iso_to_epoch(value: str) -> float | None:
    """Convertit un timestamp ISO-8601 en epoch secondes, ou ``None``."""
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def _format_rpc_error(exc: RPCError) -> str:
    """Formate une erreur RPC pour la colonne ``error`` de sortie."""
    message = str(exc)
    lowered = message.lower()
    if exc.code == -32015 or (
        "version" in lowered
        and ("unsupported" in lowered or "not supported" in lowered)
    ) or "failed to deserialize transaction" in lowered:
        return ERROR_UNSUPPORTED_VERSION
    return f"rpc_error: {message}"


class TransactionFetcher:
    """Orchestre cache + client + concurrence bornee.

    Les resultats sont yielded dans l'ordre d'arrivee (pas l'ordre d'entree).
    Seuls les succes et, si ``cache_negative`` est vrai, les ``not_found``
    deterministes sont ecrits dans le cache : une erreur reseau transitoire
    n'est jamais figee et sera retentee a la prochaine execution.
    """

    def __init__(
        self,
        client: SolanaRPCClient,
        cache: TransactionCache | None = None,
        *,
        workers: int = 8,
        cache_negative: bool = True,
        now: Callable[[], str] = utc_now_iso,
    ) -> None:
        if workers < 1:
            raise ValueError("workers doit etre >= 1")
        self.client = client
        self.cache = cache
        self.workers = workers
        self.cache_negative = cache_negative
        self._now = now

    def fetch_one(self, signature: str, *, use_cache: bool = True) -> FetchResult:
        """Recupere une signature, avec cache-first.

        Args:
            signature: signature base58 de la transaction.
            use_cache: si faux, ignore la lecture du cache (mais l'ecrit
                toujours). Utile pour ``--refresh``.
        """
        if not isinstance(signature, str) or not signature.strip():
            raise ValueError("signature vide")
        signature = signature.strip()
        if use_cache and self.cache is not None:
            cached = self.cache.load(signature)
            if cached is not None:
                return cached

        started = time.perf_counter()
        tx: dict[str, Any] | None = None
        error: str | None = None
        try:
            tx = self.client.get_transaction(signature)
        except RPCError as exc:
            error = _format_rpc_error(exc)
        except Exception as exc:  # noqa: BLE001 - une signature ne doit pas tuer le batch
            error = f"unexpected: {type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - started) * 1000.0

        if error is None and tx is None:
            error = ERROR_NOT_FOUND

        result = FetchResult(
            signature=signature,
            tx=tx,
            error=error,
            fetched_at=self._now(),
            cached=False,
            latency_ms=latency_ms,
        )
        if self.cache is not None:
            should_cache = result.error is None or (
                self.cache_negative and result.error == ERROR_NOT_FOUND
            )
            if should_cache:
                try:
                    self.cache.save(result)
                except (OSError, TypeError, ValueError) as exc:
                    LOGGER.warning("cache non ecrit pour %s : %s", signature, exc)
                else:
                    result = replace(result, cache_saved=True)
        return result

    def fetch_many(
        self,
        signatures: Iterable[str],
        *,
        stop_event: threading.Event | None = None,
        max_pending: int | None = None,
        use_cache: bool | Callable[[str], bool] = True,
    ) -> Iterator[FetchResult]:
        """Recupere des signatures en concurrence, avec file bornee.

        La file est plafonnee a ``max_pending`` (par defaut ``workers * 4``)
        pour ne pas creer des millions de futures en memoire. Si ``stop_event``
        est arme, aucune nouvelle tache n'est soumise ; les taches en cours sont
        drainees proprement.
        """
        pending_limit = max_pending if max_pending is not None else max(self.workers * 4, 1)
        if pending_limit < 1:
            raise ValueError("max_pending doit etre >= 1")
        pending: dict[Future[FetchResult], str] = {}
        iterator = iter(signatures)
        exhausted = False

        with ThreadPoolExecutor(max_workers=self.workers, thread_name_prefix="solana-rpc") as pool:
            try:
                while True:
                    while (
                        not exhausted
                        and len(pending) < pending_limit
                        and not (stop_event is not None and stop_event.is_set())
                    ):
                        try:
                            signature = next(iterator)
                        except StopIteration:
                            exhausted = True
                            break
                        read_cache = use_cache(signature) if callable(use_cache) else use_cache
                        pending[
                            pool.submit(self.fetch_one, signature, use_cache=read_cache)
                        ] = signature

                    if not pending:
                        break

                    done, _ = wait(pending, return_when=FIRST_COMPLETED)
                    for future in done:
                        signature = pending.pop(future)
                        try:
                            yield future.result()
                        except Exception as exc:  # noqa: BLE001 - filet de securite
                            yield FetchResult(
                                signature=signature,
                                tx=None,
                                error=f"unexpected: {type(exc).__name__}: {exc}",
                                fetched_at=self._now(),
                            )

                    if exhausted and not pending:
                        break
            finally:
                for future in pending:
                    future.cancel()
