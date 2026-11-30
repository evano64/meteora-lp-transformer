"""Chargement borne et indexation des datasets de tokens (JSON ou shards NumPy).

Le dataset ``hard_env`` d'origine garde chaque payload JSON decode dans un cache
non borne (ou borne uniquement en nombre d'entrees), ce qui est inadapte a un
dataset de 24 820 fichiers / ~30 Go : la memoire par worker devient difficile a
gerer et le parsing JSON recommence a chaque episode.

Ce module fournit :

- :class:`LRUCache` : cache LRU borne en nombre d'entrees **et** en octets
  estimes, avec statistiques hit/miss/eviction ;
- :class:`TokenRecord` / :func:`load_json_index` : index compact des fichiers
  (metadonnees uniquement), mis en cache sur disque pour eviter de reparser le
  manifest de 22 Mo et de rescanner les 24 820 fichiers a chaque worker ;
- :class:`JsonPayloadSource` : lecture JSON classique (format actuel inchange) ;
- :func:`convert_to_shards` / :class:`ShardPayloadSource` : conversion
  optionnelle en colonnes NumPy binaires, pour un chargement aleatoire rapide
  sans modifier ni le format JSON ni le comportement d'echantillonnage.

Les variables d'environnement suivantes permettent de regler le loader sans
toucher au coeur (``ppo.py``, ``train_general.py``) :

- ``METEORA_LP_CACHE_ENTRIES`` : nombre maximal de payloads en cache
  (defaut 8, ``0`` desactive, ``-1`` = pas de limite en nombre) ;
- ``METEORA_LP_CACHE_BYTES`` : octets estimes maximaux (defaut 64 Mio,
  ``0`` desactive, ``-1`` = pas de limite en octets) ;
- ``METEORA_LP_INDEX_DIR`` : repertoire du cache d'index (``0``/``off`` pour
  desactiver, defaut ``$XDG_CACHE_HOME/meteora_lp/loader_index``) ;
- ``METEORA_LP_VERIFY_FILES`` : ``1`` pour revalider l'existence des fichiers
  a chaque chargement d'index (defaut : non, l'index est fait pour cela).

Conversions et inspection en ligne de commande ::

    python -m meteora_lp.loader convert --dataset runs/synthetic_30gb \\
        --out runs_agent/shards/synthetic_30gb
    python -m meteora_lp.loader index --dataset runs/synthetic_30gb \\
        --index-dir runs_agent/loader_index
    python -m meteora_lp.loader info --dataset runs/synthetic_30gb
    python -m meteora_lp.loader info --dataset runs_agent/shards/synthetic_30gb
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import pathlib
import shutil
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any, Callable, Iterable, Mapping

import numpy as np

INDEX_VERSION = 1
SHARD_VERSION = 1

DEFAULT_CACHE_ENTRIES = 8
DEFAULT_CACHE_BYTES = 64 * 1024 * 1024

ENV_CACHE_ENTRIES = "METEORA_LP_CACHE_ENTRIES"
ENV_CACHE_BYTES = "METEORA_LP_CACHE_BYTES"
ENV_INDEX_DIR = "METEORA_LP_INDEX_DIR"
ENV_VERIFY_FILES = "METEORA_LP_VERIFY_FILES"

_FALSE_ENV = {"", "0", "false", "no", "none", "off"}
AUTO_INDEX_DIR = object()
_AUTO = AUTO_INDEX_DIR
_RECORD_KEYS = (
    "name",
    "pool",
    "file",
    "split",
    "bytes",
    "ath_close",
    "bin_step",
    "decimals",
    "fee_rate",
    "lp_share",
    "tvl_sol",
    "floor_value",
    "existing_arrays",
    "tvl_usd",
    "volume_24h_usd",
)


def rss_mb() -> float:
    """RSS courant du processus en Mio (Linux ; 0.0 si indisponible)."""
    try:
        with open("/proc/self/statm", "r", encoding="ascii") as handle:
            pages = int(handle.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024.0 * 1024.0)
    except (OSError, ValueError, IndexError, AttributeError):
        try:
            import resource

            return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        except Exception:
            return 0.0


def peak_rss_mb() -> float:
    """Pic de RSS du processus en Mio (``ru_maxrss`` est en Kio sous Linux)."""
    try:
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
    except Exception:
        return rss_mb()


def _env_int(name: str) -> int | None:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    try:
        return int(raw)
    except ValueError:
        return None


def _env_flag(name: str) -> bool | None:
    raw = os.environ.get(name)
    if raw is None:
        return None
    return raw.strip().lower() not in _FALSE_ENV


def default_index_dir() -> pathlib.Path | None:
    """Repertoire de cache d'index par defaut, ou ``None`` si desactive."""
    raw = os.environ.get(ENV_INDEX_DIR)
    if raw is not None:
        if raw.strip().lower() in _FALSE_ENV:
            return None
        return pathlib.Path(raw).expanduser()
    base = os.environ.get("XDG_CACHE_HOME")
    root = pathlib.Path(base).expanduser() if base else pathlib.Path.home() / ".cache"
    return root / "meteora_lp" / "loader_index"


def resolve_cache_limits(
    cache_entries: int | None,
    cache_bytes: int | None,
) -> tuple[int | None, int | None]:
    """Resout les bornes du cache (arguments > variables d'environnement > defauts).

    ``None`` signifie "pas de limite sur cet axe" ; au moins un des deux axes
    reste borne. Une valeur negative desactive la limite correspondante, ``0``
    desactive tout stockage.
    """
    if cache_entries is None:
        cache_entries = _env_int(ENV_CACHE_ENTRIES)
    if cache_bytes is None:
        cache_bytes = _env_int(ENV_CACHE_BYTES)
    if cache_entries is None:
        cache_entries = DEFAULT_CACHE_ENTRIES
    if cache_bytes is None:
        cache_bytes = DEFAULT_CACHE_BYTES
    entries = None if cache_entries < 0 else int(cache_entries)
    octets = None if cache_bytes < 0 else int(cache_bytes)
    if entries is None and octets is None:
        raise ValueError("cache non borne : cache_entries et cache_bytes ne peuvent pas etre infinis tous les deux")
    return entries, octets


def estimate_deep_size(obj: Any, _seen: set[int] | None = None) -> int:
    """Estimation recursive de la memoire d'un objet Python (fallback generique)."""
    if _seen is None:
        _seen = set()
    ident = id(obj)
    if ident in _seen:
        return 0
    _seen.add(ident)
    size = sys.getsizeof(obj)
    if isinstance(obj, Mapping):
        for value in obj.values():
            size += estimate_deep_size(value, _seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for value in obj:
            size += estimate_deep_size(value, _seen)
    return size


def estimate_payload_bytes(payload: Mapping[str, Any]) -> int:
    """Estimation rapide (~30 us) de la taille memoire d'un payload bars/raw_bins.

    On extrapole a partir de la premiere bougie et du premier bin : les dicts
    produits par ``json.loads`` ont tous la meme forme. Le resultat sert de
    poids au cache LRU ; il n'a pas besoin d'etre exact a l'octet.
    """
    try:
        size = int(sys.getsizeof(payload))
        bars = payload.get("bars")
        if isinstance(bars, list) and bars:
            first = bars[0]
            if isinstance(first, Mapping):
                per_bar = int(sys.getsizeof(first)) + sum(int(sys.getsizeof(value)) for value in first.values())
                size += int(sys.getsizeof(bars)) + len(bars) * per_bar
        bins = payload.get("raw_bins")
        if isinstance(bins, Mapping) and bins:
            first_bin = next(iter(bins.values()))
            per_bin = int(sys.getsizeof(first_bin)) + sum(int(sys.getsizeof(value)) for value in first_bin) + 64
            size += int(sys.getsizeof(bins)) + len(bins) * per_bin
        return max(size, 1)
    except Exception:
        return estimate_deep_size(payload)


class LRUCache:
    """Cache LRU borne en entrees et en octets, sur de threads.

    Les valeurs sont supprimees de la file LRU lors d'un ``get`` reussi
    (recence d'acces). Une entree plus grosse que ``max_bytes`` n'est pas mise
    en cache (compteur ``rejected``), ce qui evite qu'une seule serie ne vide
    tout le cache.
    """

    def __init__(
        self,
        max_entries: int | None = None,
        max_bytes: int | None = None,
        weight: Callable[[Any], int] = estimate_deep_size,
        name: str = "cache",
    ) -> None:
        if max_entries is None and max_bytes is None:
            raise ValueError("au moins une borne (entrees ou octets) est requise")
        if max_entries is not None and max_entries < 0:
            raise ValueError("max_entries doit etre >= 0")
        if max_bytes is not None and max_bytes < 0:
            raise ValueError("max_bytes doit etre >= 0")
        self.max_entries = max_entries
        self.max_bytes = max_bytes
        self.name = name
        self._weight = weight
        self._data: OrderedDict[str, tuple[Any, int]] = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.rejected = 0
        self.loads = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._data)

    def __contains__(self, key: str) -> bool:
        with self._lock:
            return key in self._data

    @property
    def size_bytes(self) -> int:
        with self._lock:
            return self._bytes

    def get(self, key: str) -> Any | None:
        """Retourne la valeur et la marque comme recemment utilisee."""
        with self._lock:
            item = self._data.get(key)
            if item is None:
                self.misses += 1
                return None
            self.hits += 1
            self._data.move_to_end(key)
            return item[0]

    def put(self, key: str, value: Any, weight: int | None = None) -> bool:
        """Insere une valeur ; retourne ``True`` si elle reste en cache."""
        if weight is None:
            try:
                weight = int(self._weight(value))
            except Exception:
                weight = 0
        weight = max(int(weight), 0)
        with self._lock:
            if self.max_entries == 0 or (self.max_bytes is not None and weight > self.max_bytes):
                self.rejected += 1
                return False
            previous = self._data.pop(key, None)
            if previous is not None:
                self._bytes -= previous[1]
            self._data[key] = (value, weight)
            self._bytes += weight
            self.loads += 1
            while self._data:
                too_many = self.max_entries is not None and len(self._data) > self.max_entries
                too_big = self.max_bytes is not None and self._bytes > self.max_bytes
                if not (too_many or too_big):
                    break
                _, (_, evicted_weight) = self._data.popitem(last=False)
                self._bytes -= evicted_weight
                self.evictions += 1
            return key in self._data

    def clear(self, reset_stats: bool = False) -> None:
        with self._lock:
            self._data.clear()
            self._bytes = 0
            if reset_stats:
                self._reset_counters()

    def reset_stats(self) -> None:
        with self._lock:
            self._reset_counters()

    def _reset_counters(self) -> None:
        self.hits = 0
        self.misses = 0
        self.evictions = 0
        self.rejected = 0
        self.loads = 0

    def stats(self) -> dict[str, Any]:
        with self._lock:
            lookups = self.hits + self.misses
            return {
                "name": self.name,
                "entries": len(self._data),
                "bytes": self._bytes,
                "max_entries": self.max_entries,
                "max_bytes": self.max_bytes,
                "hits": self.hits,
                "misses": self.misses,
                "hit_rate": self.hits / lookups if lookups else 0.0,
                "evictions": self.evictions,
                "rejected": self.rejected,
                "puts": self.loads,
            }


@dataclass(frozen=True, slots=True)
class TokenRecord:
    """Metadonnees compactes d'un token, sans les bougies ni les bins."""

    name: str
    pool: str
    file: str
    split: str
    bytes: int
    ath_close: float
    bin_step: int
    decimals: int
    fee_rate: float
    lp_share: float
    tvl_sol: float
    floor_value: int
    existing_arrays: tuple[int, ...]
    tvl_usd: float
    volume_24h_usd: float
    inline: bool = False
    row: int = -1

    @classmethod
    def from_token(cls, token: Mapping[str, Any], file_bytes: int = 0) -> "TokenRecord":
        """Construit un enregistrement depuis une entree de manifest."""
        fee_rate = token.get("fee_rate")
        if fee_rate is None:
            fee_rate = token.get("fee_rate_hint", 0.0)
        ath = token.get("ath_close")
        return cls(
            name=str(token.get("name", "")),
            pool=str(token.get("pool", "")),
            file=str(token.get("file", "")),
            split=str(token.get("split", "train")),
            bytes=int(file_bytes),
            ath_close=float(ath) if ath is not None else 0.0,
            bin_step=int(token.get("bin_step", 0) or 0),
            decimals=int(token.get("decimals", 0) or 0),
            fee_rate=float(fee_rate or 0.0),
            lp_share=float(token.get("lp_share", 1.0) or 0.0),
            tvl_sol=float(token.get("tvl_sol", 0.0) or 0.0),
            floor_value=int(token.get("floor_value", 0) or 0),
            existing_arrays=tuple(int(value) for value in token.get("existing_arrays") or ()),
            tvl_usd=float(token.get("tvl_usd", 0.0) or 0.0),
            volume_24h_usd=float(token.get("volume_24h_usd", 0.0) or 0.0),
            inline="bars" in token,
        )

    def to_dict(self) -> dict[str, Any]:
        """Vue dict compatible avec l'ancien format ``tokens`` du manifest."""
        return {key: getattr(self, key) for key in _RECORD_KEYS}

    def __getitem__(self, key: str) -> Any:
        if key not in _RECORD_KEYS:
            raise KeyError(key)
        return getattr(self, key)

    def get(self, key: str, default: Any = None) -> Any:
        return getattr(self, key) if key in _RECORD_KEYS else default


@dataclass(slots=True)
class DatasetIndex:
    """Index de fichiers d'un dataset (manifest ou cache compact)."""

    records: list[TokenRecord]
    meta: dict[str, Any]
    holdout: set[str]
    source: str
    seconds: float
    path: pathlib.Path
    inline_payloads: dict[str, dict[str, Any]]


def _dataset_key(root: pathlib.Path) -> str:
    digest = hashlib.sha1(str(root.resolve()).encode("utf-8")).hexdigest()
    return digest[:16]


def _index_cache_path(root: pathlib.Path, index_dir: pathlib.Path) -> pathlib.Path:
    return index_dir / f"{root.resolve().name}-{_dataset_key(root)}.npz"


def _manifest_signature(manifest: pathlib.Path) -> tuple[int, int]:
    stat = manifest.stat()
    return int(stat.st_mtime_ns), int(stat.st_size)


def _save_index(path: pathlib.Path, index: DatasetIndex, signature: tuple[int, int] | None) -> None:
    """Ecrit l'index compact en NPZ atomiquement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    records = index.records
    existing_offsets = [0]
    existing_values: list[int] = []
    for record in records:
        existing_values.extend(record.existing_arrays)
        existing_offsets.append(len(existing_values))
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.npz")
    try:
        np.savez(
            tmp,
            version=np.array([INDEX_VERSION], dtype=np.int64),
            manifest_mtime_ns=np.array([signature[0] if signature else 0], dtype=np.int64),
            manifest_size=np.array([signature[1] if signature else 0], dtype=np.int64),
            names=np.asarray([record.name for record in records], dtype=str),
            pools=np.asarray([record.pool for record in records], dtype=str),
            files=np.asarray([record.file for record in records], dtype=str),
            splits=np.asarray([record.split for record in records], dtype=str),
            nbytes=np.asarray([record.bytes for record in records], dtype=np.int64),
            ath_close=np.asarray([record.ath_close for record in records], dtype=np.float64),
            bin_step=np.asarray([record.bin_step for record in records], dtype=np.int64),
            decimals=np.asarray([record.decimals for record in records], dtype=np.int64),
            fee_rate=np.asarray([record.fee_rate for record in records], dtype=np.float64),
            lp_share=np.asarray([record.lp_share for record in records], dtype=np.float64),
            tvl_sol=np.asarray([record.tvl_sol for record in records], dtype=np.float64),
            floor_value=np.asarray([record.floor_value for record in records], dtype=np.int64),
            tvl_usd=np.asarray([record.tvl_usd for record in records], dtype=np.float64),
            volume_24h_usd=np.asarray([record.volume_24h_usd for record in records], dtype=np.float64),
            inline=np.asarray([record.inline for record in records], dtype=bool),
            existing_offsets=np.asarray(existing_offsets, dtype=np.int64),
            existing_values=np.asarray(existing_values, dtype=np.int64),
            meta=np.frombuffer(json.dumps(index.meta).encode("utf-8"), dtype=np.uint8),
            holdout=np.asarray(sorted(index.holdout), dtype=str),
        )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def _records_from_npz(path: pathlib.Path) -> tuple[list[TokenRecord], dict[str, Any], set[str], int, int]:
    """Lit un index NPZ ; retourne records, meta, holdout et signature."""
    with np.load(path, allow_pickle=False) as data:
        version = int(data["version"][0])
        if version != INDEX_VERSION:
            raise ValueError(f"version d'index {version} inconnue (attendu {INDEX_VERSION})")
        signature = (int(data["manifest_mtime_ns"][0]), int(data["manifest_size"][0]))
        names = data["names"].tolist()
        pools = data["pools"].tolist()
        files = data["files"].tolist()
        splits = data["splits"].tolist()
        nbytes = data["nbytes"].tolist()
        ath_close = data["ath_close"].tolist()
        bin_step = data["bin_step"].tolist()
        decimals = data["decimals"].tolist()
        fee_rate = data["fee_rate"].tolist()
        lp_share = data["lp_share"].tolist()
        tvl_sol = data["tvl_sol"].tolist()
        floor_value = data["floor_value"].tolist()
        tvl_usd = data["tvl_usd"].tolist()
        volume_24h_usd = data["volume_24h_usd"].tolist()
        inline = data["inline"].tolist()
        existing_offsets = data["existing_offsets"].tolist()
        existing_values = data["existing_values"].tolist()
        meta = json.loads(data["meta"].tobytes().decode("utf-8")) if data["meta"].size else {}
        holdout = set(data["holdout"].tolist())
    n = len(files)
    if not (len(names) == len(pools) == len(splits) == len(existing_offsets) - 1 == n):
        raise ValueError("index NPZ incoherent")
    records = [
        TokenRecord(
            name=str(names[i]),
            pool=str(pools[i]),
            file=str(files[i]),
            split=str(splits[i]),
            bytes=int(nbytes[i]),
            ath_close=float(ath_close[i]),
            bin_step=int(bin_step[i]),
            decimals=int(decimals[i]),
            fee_rate=float(fee_rate[i]),
            lp_share=float(lp_share[i]),
            tvl_sol=float(tvl_sol[i]),
            floor_value=int(floor_value[i]),
            existing_arrays=tuple(int(value) for value in existing_values[existing_offsets[i]:existing_offsets[i + 1]]),
            tvl_usd=float(tvl_usd[i]),
            volume_24h_usd=float(volume_24h_usd[i]),
            inline=bool(inline[i]),
            row=i,
        )
        for i in range(n)
    ]
    return records, dict(meta), holdout, signature[0], signature[1]


def load_json_index(
    root: str | pathlib.Path,
    index_dir: str | pathlib.Path | None | object = _AUTO,
    verify_files: bool | None = None,
) -> DatasetIndex:
    """Charge (ou construit) l'index compact d'un dataset JSON.

    Le manifest est parse une seule fois ; l'index resultant ne contient que les
    metadonnees utiles (pas de bougies), ce qui reduit fortement le RSS et le
    temps de demarrage des workers. Le cache disque est invalide par le
    ``mtime``/``size`` du manifest.

    ``index_dir`` : ``_AUTO`` (defaut) utilise le repertoire de cache standard,
    ``None`` desactive le cache disque, un chemin l'impose.
    """
    root = pathlib.Path(root)
    manifest = root / "manifest.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest introuvable : {manifest}")
    if verify_files is None:
        verify_files = bool(_env_flag(ENV_VERIFY_FILES) or False)
    if index_dir is _AUTO:
        index_dir = default_index_dir()
    index_dir_path = pathlib.Path(index_dir).expanduser() if index_dir is not None else None
    signature = _manifest_signature(manifest)
    started = time.perf_counter()

    if index_dir_path is not None:
        cache_path = _index_cache_path(root, index_dir_path)
        if cache_path.is_file():
            try:
                records, meta, holdout, mtime_ns, size = _records_from_npz(cache_path)
                if (mtime_ns, size) == signature:
                    if verify_files:
                        records = _verify_records(records, root)
                    return DatasetIndex(
                        records=records,
                        meta=meta,
                        holdout=holdout,
                        source="index",
                        seconds=time.perf_counter() - started,
                        path=root,
                        inline_payloads={},
                    )
            except Exception:
                try:
                    cache_path.unlink()
                except OSError:
                    pass

    data = json.loads(manifest.read_text(encoding="utf-8"))
    meta = dict(data.get("meta", {}))
    holdout = set(data.get("holdout", []))
    tokens = data.get("tokens", [])
    records = []
    inline_payloads: dict[str, dict[str, Any]] = {}
    for token in tokens:
        file = token.get("file")
        if not file:
            continue
        path = root / file
        try:
            file_bytes = path.stat().st_size
        except OSError:
            continue
        record = TokenRecord.from_token(token, file_bytes=file_bytes)
        records.append(record)
        if record.inline:
            inline_payloads[record.file] = {
                key: token[key] for key in ("bars", "raw_bins") if key in token
            }
    del data, tokens
    index = DatasetIndex(
        records=records,
        meta=meta,
        holdout=holdout,
        source="manifest",
        seconds=time.perf_counter() - started,
        path=root,
        inline_payloads=inline_payloads,
    )
    if index_dir_path is not None and not inline_payloads:
        try:
            _save_index(_index_cache_path(root, index_dir_path), index, signature)
        except OSError:
            pass
    gc.collect()
    return index


def _verify_records(records: Iterable[TokenRecord], root: pathlib.Path) -> list[TokenRecord]:
    verified = []
    for record in records:
        try:
            size = (root / record.file).stat().st_size
        except OSError:
            continue
        verified.append(record if size == record.bytes else replace(record, bytes=size))
    return verified


class JsonPayloadSource:
    """Source de payloads au format JSON actuel (``tokens/*.json``)."""

    format = "json"

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        self.loads = 0
        self.load_seconds = 0.0
        self.bytes_read = 0

    def load(self, record: TokenRecord) -> dict[str, Any]:
        started = time.perf_counter()
        raw = (self.root / record.file).read_bytes()
        payload = json.loads(raw)
        self.loads += 1
        self.load_seconds += time.perf_counter() - started
        self.bytes_read += len(raw)
        return payload

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Shards NumPy : colonnes binaires, acces aleatoire par offset.
# ---------------------------------------------------------------------------

BAR_KEYS = ("open", "high", "low", "close", "volume")
_DATA_ARRAYS = (
    ("bar_offsets.i64", "<i8"),
    ("bars.f64", "<f8"),
    ("bin_offsets.i64", "<i8"),
    ("bin_id.i32", "<i4"),
    ("bin_x_hi.u64", "<u8"),
    ("bin_x_lo.u64", "<u8"),
    ("bin_y_hi.u64", "<u8"),
    ("bin_y_lo.u64", "<u8"),
    ("bin_supply_hi.u64", "<u8"),
    ("bin_supply_lo.u64", "<u8"),
)
_U64_MASK = (1 << 64) - 1
_U128_LIMIT = 1 << 128


def _split_u128(value: int) -> tuple[int, int]:
    if value < 0:
        raise ValueError("valeur negative impossible a convertir en u128")
    if value >= _U128_LIMIT:
        raise ValueError("valeur >= 2**128 : format de shard insuffisant")
    return value >> 64, value & _U64_MASK


def _join_u128(high: int, low: int) -> int:
    return (int(high) << 64) | int(low)


def _validate_payload(payload: Mapping[str, Any], record: TokenRecord) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    name = record.name
    bars = payload.get("bars")
    bins = payload.get("raw_bins")
    if not isinstance(bars, list) or not bars:
        raise ValueError(f"{name}: 'bars' absent ou vide")
    if not isinstance(bins, dict):
        raise ValueError(f"{name}: 'raw_bins' absent")
    if "name" in payload and str(payload["name"]) != record.name:
        raise ValueError(f"{name}: nom du payload different du manifest ({payload['name']!r})")
    if "pool" in payload and str(payload["pool"]) != record.pool:
        raise ValueError(f"{name}: pool du payload different du manifest ({payload['pool']!r})")
    for index in (0, len(bars) - 1):
        if set(bars[index]) != set(BAR_KEYS):
            raise ValueError(f"{name}: cles de bougie inattendues {sorted(bars[index])}")
    for key, value in bins.items():
        if len(value) != 3:
            raise ValueError(f"{name}: bin {key!r} n'a pas 3 valeurs")
        for component in value:
            if not isinstance(component, int):
                raise ValueError(f"{name}: bin {key!r} contient une valeur non entiere")
    return bars, bins


def convert_to_shards(
    dataset: str | pathlib.Path,
    out: str | pathlib.Path,
    limit: int | None = None,
    overwrite: bool = False,
    progress_every: int = 500,
) -> dict[str, Any]:
    """Convertit un dataset JSON en colonnes NumPy (format additionnel).

    Le format JSON d'origine n'est ni modifie ni supprime. Les entiers 128 bits
    (liquidite brute x/y/supply) sont stockes en deux mots de 64 bits, donc la
    conversion est exacte. Les bougies sont stockees en float64, ce qui conserve
    exactement les valeurs JSON.
    """
    root = pathlib.Path(dataset)
    out_path = pathlib.Path(out)
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(f"manifest introuvable : {root / 'manifest.json'}")
    if out_path.exists() and not overwrite:
        raise FileExistsError(f"{out_path} existe deja (utiliser --overwrite)")
    index = load_json_index(root, index_dir=None, verify_files=True)
    records = index.records[:limit] if limit else index.records
    if not records:
        raise RuntimeError("aucun token a convertir")

    tmp = out_path.with_name(f"{out_path.name}.tmp-{os.getpid()}")
    if tmp.exists():
        shutil.rmtree(tmp)
    data_dir = tmp / "data"
    data_dir.mkdir(parents=True)
    handles = {name: (data_dir / name).open("wb") for name, _ in _DATA_ARRAYS}
    bar_offsets = [0]
    bin_offsets = [0]
    started = time.perf_counter()
    total_json = 0
    try:
        for position, record in enumerate(records):
            raw = (root / record.file).read_bytes()
            total_json += len(raw)
            payload = json.loads(raw)
            bars, bins = _validate_payload(payload, record)
            bars_array = np.asarray(
                [[float(bar[key]) for key in BAR_KEYS] for bar in bars],
                dtype="<f8",
            )
            bars_array.tofile(handles["bars.f64"])
            bar_offsets.append(bar_offsets[-1] + len(bars))
            bin_ids = np.empty(len(bins), dtype="<i4")
            x_hi = np.empty(len(bins), dtype="<u8")
            x_lo = np.empty(len(bins), dtype="<u8")
            y_hi = np.empty(len(bins), dtype="<u8")
            y_lo = np.empty(len(bins), dtype="<u8")
            s_hi = np.empty(len(bins), dtype="<u8")
            s_lo = np.empty(len(bins), dtype="<u8")
            for offset, (key, value) in enumerate(bins.items()):
                bin_id = int(key)
                if str(key) != str(bin_id):
                    raise ValueError(f"{record.name}: cle de bin non canonique {key!r}")
                if not -(2**31) <= bin_id < 2**31:
                    raise ValueError(f"{record.name}: bin id hors int32")
                bin_ids[offset] = bin_id
                x_hi[offset], x_lo[offset] = _split_u128(int(value[0]))
                y_hi[offset], y_lo[offset] = _split_u128(int(value[1]))
                s_hi[offset], s_lo[offset] = _split_u128(int(value[2]))
            bin_ids.tofile(handles["bin_id.i32"])
            x_hi.tofile(handles["bin_x_hi.u64"])
            x_lo.tofile(handles["bin_x_lo.u64"])
            y_hi.tofile(handles["bin_y_hi.u64"])
            y_lo.tofile(handles["bin_y_lo.u64"])
            s_hi.tofile(handles["bin_supply_hi.u64"])
            s_lo.tofile(handles["bin_supply_lo.u64"])
            bin_offsets.append(bin_offsets[-1] + len(bins))
            if progress_every and (position + 1) % progress_every == 0:
                elapsed = time.perf_counter() - started
                rate = (position + 1) / max(elapsed, 1e-9)
                print(
                    f"[convert] {position + 1}/{len(records)} tokens "
                    f"({elapsed:.1f}s, {rate:.1f} tok/s, {total_json / 1e9:.2f} Go JSON lus)",
                    flush=True,
                )
        np.asarray(bar_offsets, dtype="<i8").tofile(handles["bar_offsets.i64"])
        np.asarray(bin_offsets, dtype="<i8").tofile(handles["bin_offsets.i64"])
    finally:
        for handle in handles.values():
            handle.close()
        if sys.exc_info()[0] is not None and tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)

    shard_index = DatasetIndex(
        records=records,
        meta=index.meta,
        holdout=index.holdout,
        source="shards",
        seconds=0.0,
        path=tmp,
        inline_payloads={},
    )
    try:
        _save_index(tmp / "index.npz", shard_index, None)
        arrays: dict[str, dict[str, Any]] = {}
        for name, dtype in _DATA_ARRAYS:
            path = data_dir / name
            count = path.stat().st_size // np.dtype(dtype).itemsize
            arrays[name] = {"dtype": dtype, "count": int(count), "bytes": int(path.stat().st_size)}
        loader = {
            "format": "numpy-columnar",
            "version": SHARD_VERSION,
            "created_at": time.time(),
            "source": str(root.resolve()),
            "source_manifest_mtime_ns": _manifest_signature(root / "manifest.json")[0],
            "source_manifest_size": _manifest_signature(root / "manifest.json")[1],
            "token_count": len(records),
            "bars_total": int(bar_offsets[-1]),
            "bins_total": int(bin_offsets[-1]),
            "json_bytes": int(total_json),
            "meta": index.meta,
            "holdout": sorted(index.holdout),
            "arrays": arrays,
            "elapsed_s": time.perf_counter() - started,
        }
        (tmp / "loader.json").write_text(json.dumps(loader, indent=2), encoding="utf-8")
        if out_path.exists():
            shutil.rmtree(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        os.replace(tmp, out_path)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    output_bytes = sum(
        path.stat().st_size for path in out_path.rglob("*") if path.is_file()
    )
    return {
        "tokens": len(records),
        "bars": int(bar_offsets[-1]),
        "bins": int(bin_offsets[-1]),
        "json_bytes": int(total_json),
        "shard_bytes": int(output_bytes),
        "seconds": float(loader["elapsed_s"]),
        "out": str(out_path),
    }


def load_shard_index(root: str | pathlib.Path) -> DatasetIndex:
    """Charge l'index d'un dataset converti en shards NumPy."""
    root = pathlib.Path(root)
    loader_path = root / "loader.json"
    if not loader_path.is_file():
        raise FileNotFoundError(f"loader.json introuvable : {loader_path}")
    started = time.perf_counter()
    loader = json.loads(loader_path.read_text(encoding="utf-8"))
    version = int(loader.get("version", 0))
    if version != SHARD_VERSION:
        raise RuntimeError(f"shards version {version} inconnue (attendu {SHARD_VERSION})")
    index_path = root / "index.npz"
    if not index_path.is_file():
        raise FileNotFoundError(f"index.npz introuvable : {index_path}")
    records, meta, holdout, _, _ = _records_from_npz(index_path)
    if len(records) != int(loader.get("token_count", len(records))):
        raise RuntimeError("index de shards incoherent avec loader.json")
    return DatasetIndex(
        records=records,
        meta=meta if meta else dict(loader.get("meta", {})),
        holdout=holdout if holdout else set(loader.get("holdout", [])),
        source="shards",
        seconds=time.perf_counter() - started,
        path=root,
        inline_payloads={},
    )


class ShardPayloadSource:
    """Source de payloads NumPy ; lecture par offset, sans tout mapper en RAM."""

    format = "shards"

    def __init__(self, root: str | pathlib.Path) -> None:
        self.root = pathlib.Path(root)
        loader_path = self.root / "loader.json"
        self.loader = json.loads(loader_path.read_text(encoding="utf-8"))
        if int(self.loader.get("version", 0)) != SHARD_VERSION:
            raise RuntimeError("version de shards incompatible ; relancer la conversion")
        self.arrays: dict[str, dict[str, Any]] = dict(self.loader.get("arrays", {}))
        for name, _ in _DATA_ARRAYS:
            if name not in self.arrays:
                raise RuntimeError(f"shard incomplet : {name} manquant")
            path = self.root / "data" / name
            if not path.is_file() or path.stat().st_size != int(self.arrays[name]["bytes"]):
                raise RuntimeError(f"shard corrompu ou tronque : {path} ; relancer la conversion")
        self.loads = 0
        self.load_seconds = 0.0
        self.bytes_read = 0
        self._lock = threading.Lock()

    def _read(self, name: str, dtype: str, count: int, offset: int) -> np.ndarray:
        path = self.root / "data" / name
        if count <= 0:
            return np.empty(0, dtype=dtype)
        values = np.fromfile(str(path), dtype=dtype, count=count, offset=offset * np.dtype(dtype).itemsize)
        if values.size != count:
            raise RuntimeError(f"lecture courte dans {path} ({values.size}/{count})")
        return values

    def load(self, record: TokenRecord) -> dict[str, Any]:
        started = time.perf_counter()
        row = record.row
        if row < 0:
            raise ValueError("TokenRecord sans position de shard")
        with self._lock:
            bar_bounds = self._read("bar_offsets.i64", "<i8", 2, row)
            bar_start, bar_end = int(bar_bounds[0]), int(bar_bounds[1])
            bin_bounds = self._read("bin_offsets.i64", "<i8", 2, row)
            bin_start, bin_end = int(bin_bounds[0]), int(bin_bounds[1])
            n_bars = bar_end - bar_start
            n_bins = bin_end - bin_start
            bars_values = self._read("bars.f64", "<f8", n_bars * 5, bar_start * 5).reshape(n_bars, 5)
            bin_ids = self._read("bin_id.i32", "<i4", n_bins, bin_start)
            x_hi = self._read("bin_x_hi.u64", "<u8", n_bins, bin_start)
            x_lo = self._read("bin_x_lo.u64", "<u8", n_bins, bin_start)
            y_hi = self._read("bin_y_hi.u64", "<u8", n_bins, bin_start)
            y_lo = self._read("bin_y_lo.u64", "<u8", n_bins, bin_start)
            s_hi = self._read("bin_supply_hi.u64", "<u8", n_bins, bin_start)
            s_lo = self._read("bin_supply_lo.u64", "<u8", n_bins, bin_start)
            self.loads += 1
            self.bytes_read += (
                n_bars * 5 * 8 + n_bins * (4 + 6 * 8) + 4 * 8
            )
            self.load_seconds += time.perf_counter() - started
        bars = [
            {
                "open": float(value[0]),
                "high": float(value[1]),
                "low": float(value[2]),
                "close": float(value[3]),
                "volume": float(value[4]),
            }
            for value in bars_values
        ]
        raw_bins = {
            str(int(bin_ids[i])): (
                _join_u128(x_hi[i], x_lo[i]),
                _join_u128(y_hi[i], y_lo[i]),
                _join_u128(s_hi[i], s_lo[i]),
            )
            for i in range(n_bins)
        }
        return {"name": record.name, "pool": record.pool, "bars": bars, "raw_bins": raw_bins}

    def close(self) -> None:
        return None


def _int_like(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float_like(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def format_bytes(value: float | int) -> str:
    """Formatte un nombre d'octets pour les rapports/CLI."""
    number = float(value)
    for unit in ("o", "Kio", "Mio", "Gio", "Tio"):
        if abs(number) < 1024.0 or unit == "Tio":
            return f"{number:.1f} {unit}" if unit != "o" else f"{int(number)} o"
        number /= 1024.0
    return f"{number:.1f} Tio"


def _cli_info(args: argparse.Namespace) -> int:
    path = pathlib.Path(args.dataset)
    if (path / "loader.json").is_file():
        index = load_shard_index(path)
        source = ShardPayloadSource(path)
    else:
        index = load_json_index(
            path,
            index_dir=AUTO_INDEX_DIR if args.index_dir is None else args.index_dir,
        )
        source = JsonPayloadSource(path)
    records = index.records
    print(f"dataset       : {path}")
    print(f"format        : {'shards' if (path / 'loader.json').is_file() else 'json'}")
    print(f"tokens        : {len(records)}")
    print(f"index         : {index.seconds * 1000:.1f} ms, source={index.source}")
    print(f"splits        : " + ", ".join(
        f"{split}={sum(1 for r in records if r.split == split)}"
        for split in sorted({r.split for r in records})
    ))
    print(f"taille JSON   : {format_bytes(sum(r.bytes for r in records))}")
    if source.format == "shards":
        loader = json.loads((path / "loader.json").read_text(encoding="utf-8"))
        print(f"taille shards : {format_bytes(sum(array['bytes'] for array in loader['arrays'].values()))}")
        print(f"bougies       : {loader['bars_total']}")
        print(f"bins          : {loader['bins_total']}")
    print(f"cache defaut  : {DEFAULT_CACHE_ENTRIES} entrees / {format_bytes(DEFAULT_CACHE_BYTES)}")
    source.close()
    return 0


def _cli_index(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    index_dir = pathlib.Path(args.index_dir).expanduser() if args.index_dir else default_index_dir()
    if index_dir is None:
        print("index desactive (METEORA_LP_INDEX_DIR=0)")
        return 1
    index = load_json_index(args.dataset, index_dir=index_dir, verify_files=not args.no_verify)
    path = _index_cache_path(pathlib.Path(args.dataset), index_dir)
    print(
        f"index {len(index.records)} tokens en {time.perf_counter() - started:.2f}s "
        f"-> {path} ({format_bytes(path.stat().st_size) if path.exists() else 'non ecrit'})"
    )
    return 0


def _cli_convert(args: argparse.Namespace) -> int:
    result = convert_to_shards(
        args.dataset,
        args.out,
        limit=args.limit,
        overwrite=args.overwrite,
        progress_every=args.progress_every,
    )
    print(
        f"shards {result['tokens']} tokens, {result['bars']} bougies, {result['bins']} bins "
        f"en {result['seconds']:.1f}s ; {format_bytes(result['json_bytes'])} JSON -> "
        f"{format_bytes(result['shard_bytes'])} ({result['shard_bytes'] / max(result['json_bytes'], 1):.2%})"
    )
    print(f"sortie : {result['out']}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    subparsers = parser.add_subparsers(dest="command", required=True)

    info = subparsers.add_parser("info", help="affiche les metadonnees d'un dataset JSON ou shards")
    info.add_argument("--dataset", type=pathlib.Path, required=True)
    info.add_argument("--index-dir", type=pathlib.Path, default=None)
    info.set_defaults(func=_cli_info)

    index = subparsers.add_parser("index", help="construit l'index compact d'un dataset JSON")
    index.add_argument("--dataset", type=pathlib.Path, required=True)
    index.add_argument("--index-dir", type=pathlib.Path, default=None)
    index.add_argument("--no-verify", action="store_true", help="ne pas revalider l'existence des fichiers")
    index.set_defaults(func=_cli_index)

    convert = subparsers.add_parser("convert", help="convertit un dataset JSON en shards NumPy")
    convert.add_argument("--dataset", type=pathlib.Path, required=True)
    convert.add_argument("--out", type=pathlib.Path, required=True)
    convert.add_argument("--limit", type=int, default=None, help="ne convertir que les N premiers tokens")
    convert.add_argument("--overwrite", action="store_true")
    convert.add_argument("--progress-every", type=int, default=500)
    convert.set_defaults(func=_cli_convert)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
