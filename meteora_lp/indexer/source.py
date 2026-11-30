"""Inventaire des signatures DLMM depuis SolArchive ou des Parquet locaux.

Objectif
--------
Etant donne une plage de dates et une liste de pools Meteora DLMM, produire la
liste des transactions qui touchent a la fois :

1. le programme DLMM ``LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo``
   (present dans les comptes de la transaction) ;
2. au moins une des pools demandees (presente dans les comptes) ;
3. la plage de dates, en UTC.

Le resultat est une table de signatures, partitionnee par jour, avec une ligne
par couple ``(signature, pool)`` et un index deduplique par signature. Le
decodage des instructions, l'extraction des bin IDs et la reconstruction d'etat
ne sont **pas** faits ici.

Sortie
------
Deux jeux de fichiers, au format Parquet ou JSONL :

``<output>/pool_signatures/part-YYYY-MM-DD.parquet``
    Une ligne par couple ``(signature, pool)``. C'est l'interface principale
    pour les agents RPC et decodage.

``<output>/signatures/part-YYYY-MM-DD.parquet``
    Une ligne par signature unique (le champ ``pool`` est la pool primaire et
    ``pools`` contient toutes les pools touchees). Utile pour ne pas fetcher
    deux fois la meme transaction via RPC.

Un ``manifest.json`` decrit le schema, les compteurs, les partitions scannees
et les limites.

Limites de SolArchive (important)
---------------------------------
Le schema ``transactions`` de SolArchive contient la signature, le slot, le
timestamp, les comptes de la transaction, les logs, les variations de balances
SOL et les balances de tokens avant/apres. Il **ne contient pas** :

- les donnees d'instruction completes (discriminator, comptes d'instruction,
  arguments) ;
- les instructions internes (CPI) avec leur chemin et leurs comptes exacts ;
- les evenements Anchor types ;
- les bin IDs, bin arrays, positions, ou toute donnee de liquidite par bin.

Le filtre sur ``accounts`` est donc un filtre de **candidats** : une transaction
qui reference le programme DLMM et une pool est presque certainement une
transaction DLMM, mais la pool exacte d'une instruction, le sens du swap et les
bins ne peuvent etre obtenus qu'en recuperant la transaction complete par RPC
(``getTransaction``) puis en decodant les instructions avec l'IDL
``vendor/dlmm-sdk/idls/dlmm.json``. Les agents RPC et decodage sont
responsables de cette etape.

Couverture verifiee de SolArchive
---------------------------------
Le 2026-11-19, les partitions journalieres de ``solarchive/solarchive`` sont
disponibles jusqu'au **2025-12-05** (verifie par HTTP ; ``2025-12-06`` renvoie
404). L'index global du dataset est incomplet (il s'arrete en 2022) et ne doit
pas servir de source de verite : il faut interroger
``txs/YYYY-MM-DD/index.json``. Les fenetres du manifest
``runs/selected_dataset/manifest.json`` vont de mars 2025 a novembre 2026 :
seules 2 fenetres sont integralement couvertes et 1 partiellement. Pour les
autres, SolArchive ne peut pas fournir les signatures ; il faut le RPC
(forward ou backfill cible) ou un fournisseur de donnees decodees.

Taille
------
Une journee SolArchive represente 100 a 155 Go compresses, decoupes en
250-300 fichiers Parquet de ~500 Mo. Le filtre sur ``accounts`` oblige a lire
la colonne des comptes : une analyse complete de 30 jours est de l'ordre du
To. Utiliser ``--max-files-per-day``, ``--limit`` et le cache local pour les
tests. Le cache ne supprime jamais les fichiers tout seul.

Les lignes filtrees sont accumulees en memoire avant l'ecriture des partitions
journalieres. Pour un backfill massif, lancer le script par fenetres d'un jour
(ou ajouter un writer incremental) afin de borner la RAM.

Dependances
-----------
``pyarrow`` pour les sorties et ``duckdb>=2.0`` pour le filtre (syntaxe lambda
``lambda a: a.pubkey``). Elles ne sont pas declarees dans ``pyproject.toml``
pour ne pas modifier un fichier hors perimetre ; les ajouter en extra
``indexer`` lors de l'integration.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import logging
import re
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

LOGGER = logging.getLogger(__name__)

PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"

SOLARCHIVE_REPO_ID = "solarchive/solarchive"
SOLARCHIVE_REVISION = "main"
SOLARCHIVE_INDEX_BASE = (
    f"https://huggingface.co/datasets/{SOLARCHIVE_REPO_ID}/raw/{SOLARCHIVE_REVISION}"
)
SOLARCHIVE_FILE_BASE = (
    f"https://huggingface.co/datasets/{SOLARCHIVE_REPO_ID}/resolve/{SOLARCHIVE_REVISION}"
)

# Derniere partition journaliere verifiee disponible (HTTP 200) le 2026-11-19.
SOLARCHIVE_LAST_VERIFIED_DAY = dt.date(2025, 12, 5)
SOLARCHIVE_VERIFIED_AT = "2026-11-19"

OUTPUT_SCHEMA_VERSION = "1"

BASE58_RE = re.compile(r"^[1-9A-HJ-NP-Za-km-z]{32,44}$")
DAY_RE = re.compile(r"^(\d{4}-\d{2}-\d{2})$")

OutputFormat = Literal["parquet", "jsonl", "both"]
SourceKind = Literal["solarchive", "local"]

LIMITATIONS: tuple[str, ...] = (
    "SolArchive ne contient pas les instructions decodees : ni discriminator, "
    "ni comptes d'instruction, ni arguments, ni instructions internes.",
    "SolArchive ne contient aucun bin ID, bin array, position ou liquidite par bin. "
    "Les bin IDs exigent un getTransaction RPC puis un decodage IDL.",
    "Le filtre sur accounts est un filtre de candidats : une pool peut apparaitre "
    "comme compte read-only sans qu'une instruction DLMM la touche. Le decodage "
    "RPC doit confirmer la pool et l'instruction.",
    "Les logs peuvent etre tronques et ne permettent pas de reconstruire les "
    "arguments d'instruction ; ils ne remplacent pas getTransaction.",
    "SolArchive s'arrete au 2025-12-05 (verifie le 2026-11-19). La majorite des "
    "fenetres du manifest selected_dataset (2026) n'est pas couverte.",
    "Une journee SolArchive pese 100-155 Go ; le scan complet d'une fenetre de "
    "30 jours est de l'ordre du To. Ce module ne remplace pas un fournisseur "
    "d'evenements decodes pour le backfill massif.",
)

OUTPUT_FIELDS: tuple[dict[str, str], ...] = (
    {
        "name": "signature",
        "type": "string",
        "description": "Signature base58 de la transaction Solana.",
    },
    {
        "name": "pool",
        "type": "string",
        "description": "Adresse de la pool DLMM (pool primaire si plusieurs).",
    },
    {
        "name": "pool_name",
        "type": "string",
        "description": "Nom du token/pool issu du manifest (vide si inconnu).",
    },
    {
        "name": "pools",
        "type": "list<string>",
        "description": "Toutes les pools selectionnees presentes dans la transaction.",
    },
    {
        "name": "n_pools",
        "type": "int32",
        "description": "Nombre d'elements de pools.",
    },
    {
        "name": "block_slot",
        "type": "int64",
        "description": "Slot du bloc contenant la transaction.",
    },
    {
        "name": "block_timestamp",
        "type": "int64",
        "description": "Timestamp du bloc en secondes Unix UTC.",
    },
    {
        "name": "tx_index",
        "type": "int64",
        "description": "Index de la transaction dans le bloc (colonne index).",
    },
    {
        "name": "status",
        "type": "string",
        "description": "Statut normalise : success, failed ou unknown.",
    },
    {
        "name": "raw_status",
        "type": "string",
        "description": "Statut brut de la source (Success, Fail, Failed, ...).",
    },
    {
        "name": "success",
        "type": "bool",
        "description": "True si succes, False si echec, null si statut inconnu.",
    },
    {
        "name": "error",
        "type": "string",
        "description": "Message d'erreur brut si la transaction a echoue.",
    },
    {
        "name": "source",
        "type": "string",
        "description": "Source logique : solarchive ou local.",
    },
    {
        "name": "source_file",
        "type": "string",
        "description": "Nom du fichier Parquet source (shard SolArchive).",
    },
    {
        "name": "day",
        "type": "string",
        "description": "Jour UTC YYYY-MM-DD derive de block_timestamp.",
    },
)


class SourceError(RuntimeError):
    """Erreur d'acquisition ou de configuration de la source."""


class PartitionNotFound(SourceError):
    """Partition journaliere absente de l'archive distante."""


@dataclass(frozen=True, slots=True)
class PoolRef:
    """Pool DLMM selectionnee et metadonnees utiles au manifest."""

    address: str
    name: str = ""
    split: str = ""
    window_start: int | None = None
    window_end: int | None = None


@dataclass(frozen=True, slots=True)
class PartitionFile:
    """Fichier Parquet d'une partition journaliere (distant ou local)."""

    day: dt.date | None
    name: str
    uri: str
    size_bytes: int | None = None
    sha256: str | None = None
    local_path: Path | None = None


@dataclass(frozen=True, slots=True)
class DayPartition:
    """Contenu d'une partition journaliere SolArchive."""

    day: dt.date
    files: tuple[PartitionFile, ...]
    total_size_bytes: int


@dataclass(frozen=True, slots=True)
class SignatureRow:
    """Une ligne de la table de signatures (couple signature/pool)."""

    signature: str
    pool: str
    pool_name: str
    pools: tuple[str, ...]
    n_pools: int
    block_slot: int
    block_timestamp: int
    tx_index: int | None
    status: str
    raw_status: str
    success: bool | None
    error: str | None
    source: str
    source_file: str
    day: str

    def as_dict(self) -> dict[str, Any]:
        """Representation JSON/Parquet serialisable."""
        return {
            "signature": self.signature,
            "pool": self.pool,
            "pool_name": self.pool_name,
            "pools": list(self.pools),
            "n_pools": self.n_pools,
            "block_slot": self.block_slot,
            "block_timestamp": self.block_timestamp,
            "tx_index": self.tx_index,
            "status": self.status,
            "raw_status": self.raw_status,
            "success": self.success,
            "error": self.error,
            "source": self.source,
            "source_file": self.source_file,
            "day": self.day,
        }


def signature_row_from_dict(record: Mapping[str, Any]) -> SignatureRow:
    """Reconstruit une ligne depuis un dict Parquet/JSONL."""
    pools = tuple(str(p) for p in (record.get("pools") or ()))
    return SignatureRow(
        signature=str(record["signature"]),
        pool=str(record["pool"]),
        pool_name=str(record.get("pool_name") or ""),
        pools=pools,
        n_pools=int(record.get("n_pools") or len(pools)),
        block_slot=int(record["block_slot"]),
        block_timestamp=int(record["block_timestamp"]),
        tx_index=None if record.get("tx_index") is None else int(record["tx_index"]),
        status=str(record.get("status") or "unknown"),
        raw_status=str(record.get("raw_status") or ""),
        success=record.get("success"),
        error=None if record.get("error") is None else str(record["error"]),
        source=str(record.get("source") or ""),
        source_file=str(record.get("source_file") or ""),
        day=str(record.get("day") or ""),
    )


def is_valid_pubkey(value: str) -> bool:
    """Verifie grossierement une adresse base58 Solana (32-44 caracteres)."""
    return bool(BASE58_RE.match(value))


def normalize_status(raw: Any) -> tuple[str, bool | None]:
    """Normalise ``Success``/``Fail``/``Failed`` en ``success``/``failed``.

    Le schema annonce par SolArchive utilise ``Failed``, mais les fichiers
    reels contiennent ``Fail``. On garde le statut brut dans ``raw_status``.
    """
    if raw is None:
        return "unknown", None
    value = str(raw).strip().lower()
    if value in {"success", "succeeded", "ok"}:
        return "success", True
    if value in {"fail", "failed", "failure", "error"}:
        return "failed", False
    return "unknown", None


def parse_date(value: str) -> dt.date:
    """Parse une date ISO ``YYYY-MM-DD``."""
    try:
        return dt.date.fromisoformat(value)
    except ValueError as exc:
        raise ValueError(f"date ISO attendue (YYYY-MM-DD), recu: {value!r}") from exc


def daterange(start: dt.date, end: dt.date) -> Iterator[dt.date]:
    """Itere de ``start`` a ``end`` inclus, en UTC."""
    if end < start:
        raise ValueError(f"plage invalide: {start} > {end}")
    current = start
    while current <= end:
        yield current
        current += dt.timedelta(days=1)


def epoch_to_day(timestamp: int) -> str:
    """Convertit un timestamp Unix en jour UTC ``YYYY-MM-DD``."""
    return dt.datetime.fromtimestamp(int(timestamp), tz=dt.timezone.utc).date().isoformat()


def epoch_bounds(
    start: dt.date | None,
    end: dt.date | None,
) -> tuple[int | None, int | None]:
    """Bornes epoch [start 00:00, end+1 00:00) en UTC."""
    start_ts = None
    end_ts = None
    if start is not None:
        start_ts = int(dt.datetime.combine(start, dt.time.min, tzinfo=dt.timezone.utc).timestamp())
    if end is not None:
        end_ts = int(
            dt.datetime.combine(
                end + dt.timedelta(days=1), dt.time.min, tzinfo=dt.timezone.utc
            ).timestamp()
        )
    return start_ts, end_ts


def infer_day_from_path(path: Path) -> dt.date | None:
    """Cherche un composant ``YYYY-MM-DD`` dans un chemin local."""
    for part in reversed(path.parts):
        match = DAY_RE.match(part)
        if match:
            try:
                return dt.date.fromisoformat(match.group(1))
            except ValueError:
                continue
    match = re.search(r"(\d{4}-\d{2}-\d{2})", path.name)
    if match:
        try:
            return dt.date.fromisoformat(match.group(1))
        except ValueError:
            return None
    return None


def _entry_list(raw: Any) -> list[Any]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for key in ("tokens", "pools", "data", "items"):
            value = raw.get(key)
            if isinstance(value, list):
                return value
        if "pool" in raw or "address" in raw:
            return [raw]
    raise SourceError("manifest de pools invalide : liste ou cle 'tokens' attendue")


def load_pools(
    manifest_path: str | Path,
    *,
    split: str | None = None,
    strict: bool = True,
    logger: logging.Logger | None = None,
) -> list[PoolRef]:
    """Charge les pools depuis un manifest JSON.

    Accepte le manifest ``runs/selected_dataset/manifest.json`` (cle ``tokens``)
    ou une simple liste d'objets ``{"pool": ..., "name": ...}``.

    Args:
        manifest_path: chemin du manifest.
        split: filtre optionnel ``train``/``val``/``test``.
        strict: leve une erreur sur une adresse invalide ou une liste vide.
        logger: logger optionnel.

    Returns:
        Pools dedupliquees, dans l'ordre du manifest.
    """
    log = logger or LOGGER
    path = Path(manifest_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise SourceError(f"manifest introuvable: {path}") from exc
    except json.JSONDecodeError as exc:
        raise SourceError(f"manifest JSON invalide: {path}: {exc}") from exc

    entries = _entry_list(raw)
    pools: list[PoolRef] = []
    seen: dict[str, PoolRef] = {}
    for entry in entries:
        if isinstance(entry, str):
            entry = {"pool": entry}
        if not isinstance(entry, dict):
            if strict:
                raise SourceError(f"entree de pool invalide: {entry!r}")
            continue
        address = entry.get("pool") or entry.get("address")
        if not isinstance(address, str) or not address:
            if strict:
                raise SourceError(f"adresse de pool manquante: {entry!r}")
            continue
        if not is_valid_pubkey(address):
            message = f"adresse base58 invalide: {address!r}"
            if strict:
                raise SourceError(message)
            log.warning(message)
            continue
        # Le manifest selected_dataset contient aussi les pools dont la
        # collecte a echoue (pas de fichier, pas de fenetre). Elles ne peuvent
        # pas produire de signatures : on les ignore par defaut.
        if entry.get("error") and not entry.get("file"):
            log.debug("pool ignoree (collecte echouee): %s (%s)", address, entry.get("error"))
            continue
        pool_split = str(entry.get("split") or "")
        if split is not None and pool_split != split:
            continue
        ref = PoolRef(
            address=address,
            name=str(entry.get("name") or ""),
            split=pool_split,
            window_start=_optional_int(entry.get("window_start")),
            window_end=_optional_int(entry.get("window_end")),
        )
        previous = seen.get(address)
        if previous is not None:
            if previous.name and ref.name and previous.name != ref.name:
                log.warning("pool %s presente avec deux noms: %s / %s", address, previous.name, ref.name)
            continue
        seen[address] = ref
        pools.append(ref)

    if not pools and strict:
        raise SourceError(f"aucune pool exploitable dans {path}")
    return pools


def _optional_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def pools_from_addresses(
    addresses: Sequence[str],
    *,
    names: Mapping[str, str] | None = None,
    strict: bool = True,
) -> list[PoolRef]:
    """Construit des ``PoolRef`` depuis une liste d'adresses (override CLI)."""
    name_map = names or {}
    result: list[PoolRef] = []
    seen: set[str] = set()
    for raw in addresses:
        address = raw.strip()
        if not address or address in seen:
            continue
        if not is_valid_pubkey(address):
            if strict:
                raise SourceError(f"adresse base58 invalide: {address!r}")
            continue
        seen.add(address)
        result.append(PoolRef(address=address, name=name_map.get(address, "")))
    if not result and strict:
        raise SourceError("aucune adresse de pool valide")
    return result


def _http_json(
    url: str,
    *,
    timeout: float = 60.0,
    retries: int = 3,
    logger: logging.Logger | None = None,
) -> Any:
    """GET JSON avec retries sur erreurs transitoires."""
    log = logger or LOGGER
    headers = {"User-Agent": "meteora-lp-transformer/indexer-source (research)"}
    last_error: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            return json.loads(payload.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise PartitionNotFound(f"partition absente: {url}") from exc
            last_error = exc
            retryable = exc.code == 429 or 500 <= exc.code < 600
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_error = exc
            retryable = True
        if not retryable or attempt >= retries:
            break
        delay = min(2 ** (attempt - 1), 8.0)
        log.debug("retry %s dans %.1fs (%s)", url, delay, last_error)
        time.sleep(delay)
    raise SourceError(f"echec HTTP {url}: {last_error}") from last_error


def _index_cache_path(cache_dir: Path | None, day: dt.date) -> Path | None:
    if cache_dir is None:
        return None
    return cache_dir / "indexes" / f"{day.isoformat()}.json"


def fetch_day_partition(
    day: dt.date,
    *,
    cache_dir: Path | None = None,
    timeout: float = 60.0,
    retries: int = 3,
    refresh: bool = False,
    index_base: str = SOLARCHIVE_INDEX_BASE,
    file_base: str = SOLARCHIVE_FILE_BASE,
    logger: logging.Logger | None = None,
) -> DayPartition:
    """Recupere l'index d'une journee SolArchive et ses fichiers Parquet.

    L'index global du dataset est incomplet ; on interroge donc l'index
    journalier ``txs/YYYY-MM-DD/index.json``. Les URLs de fichiers fournies par
    l'index pointent vers ``data.solarchive.org`` et renvoient 404 : on construit
    les URLs Hugging Face ``resolve`` a partir du nom de fichier.

    Raises:
        PartitionNotFound: si la journee n'existe pas dans l'archive.
    """
    log = logger or LOGGER
    cache_path = _index_cache_path(cache_dir, day)
    payload: Any | None = None
    if cache_path is not None and cache_path.exists() and not refresh:
        try:
            payload = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            payload = None
    if payload is None:
        url = f"{index_base.rstrip('/')}/txs/{day.isoformat()}/index.json"
        payload = _http_json(url, timeout=timeout, retries=retries, logger=log)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(cache_path, json.dumps(payload, indent=2))

    raw_files = payload.get("files") if isinstance(payload, dict) else None
    if not isinstance(raw_files, list):
        raise SourceError(f"index journalier invalide pour {day}: cle 'files' absente")

    files: list[PartitionFile] = []
    total = 0
    for item in raw_files:
        if not isinstance(item, dict):
            continue
        name = Path(str(item.get("name") or "")).name
        if not name.endswith(".parquet"):
            continue
        size = _optional_int(item.get("size_bytes"))
        sha = item.get("sha256")
        files.append(
            PartitionFile(
                day=day,
                name=name,
                uri=f"{file_base.rstrip('/')}/txs/{day.isoformat()}/{name}",
                size_bytes=size,
                sha256=str(sha) if sha else None,
            )
        )
        if size:
            total += size
    return DayPartition(day=day, files=tuple(files), total_size_bytes=total)


def discover_local_files(
    inputs: Sequence[str | Path],
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
) -> list[PartitionFile]:
    """Liste les fichiers Parquet locaux, avec filtre grossier par chemin.

    Le filtre par date sur le chemin evite de scanner les partitions
    manifestement hors plage. Le filtre exact se fait sur ``block_timestamp``
    dans la requete DuckDB.
    """
    if not inputs:
        raise SourceError("aucun fichier local fourni")
    paths: list[Path] = []
    seen: set[Path] = set()
    for raw in inputs:
        path = Path(raw).expanduser()
        if not path.exists():
            raise SourceError(f"chemin local introuvable: {path}")
        if path.is_dir():
            candidates = sorted(path.rglob("*.parquet"))
        elif path.is_file():
            if path.suffix != ".parquet":
                raise SourceError(f"fichier Parquet attendu: {path}")
            candidates = [path]
        else:
            raise SourceError(f"chemin local invalide: {path}")
        for candidate in candidates:
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            paths.append(resolved)

    result: list[PartitionFile] = []
    for path in paths:
        day = infer_day_from_path(path)
        if day is not None:
            if start is not None and day < start:
                continue
            if end is not None and day > end:
                continue
        result.append(
            PartitionFile(
                day=day,
                name=path.name,
                uri=str(path),
                size_bytes=path.stat().st_size,
                local_path=path,
            )
        )
    if not result:
        raise SourceError("aucun fichier Parquet dans la plage demandee")
    return result


def cache_path_for(partition_file: PartitionFile, cache_dir: str | Path) -> Path:
    """Chemin de cache canonique d'un fichier SolArchive."""
    day = partition_file.day.isoformat() if partition_file.day else "unknown"
    return Path(cache_dir) / "txs" / day / Path(partition_file.name).name


def download_partition_file(
    partition_file: PartitionFile,
    cache_dir: str | Path,
    *,
    timeout: float = 60.0,
    retries: int = 3,
    verify_sha256: bool = False,
    force: bool = False,
    logger: logging.Logger | None = None,
) -> Path:
    """Telecharge un shard dans le cache, avec reprise par taille.

    Le telechargement est atomique (``.part`` puis ``replace``). Si le fichier
    existe deja avec la bonne taille, il est reutilise sans reseau. Le SHA256
    n'est verifie que si ``verify_sha256=True`` (cout de lecture du fichier).
    """
    if partition_file.local_path is not None:
        if not partition_file.local_path.exists():
            raise SourceError(f"fichier local absent: {partition_file.local_path}")
        return partition_file.local_path

    log = logger or LOGGER
    target = cache_path_for(partition_file, cache_dir)
    target.parent.mkdir(parents=True, exist_ok=True)
    expected_size = partition_file.size_bytes
    if target.exists() and not force:
        actual = target.stat().st_size
        if expected_size is None or actual == expected_size:
            return target
        log.warning("cache corrompu (taille %s != %s), retelechargement: %s", actual, expected_size, target)
        target.unlink()

    temp = target.with_suffix(target.suffix + ".part")
    last_error: Exception | None = None
    for attempt in range(1, max(1, retries) + 1):
        started = time.monotonic()
        digest = hashlib.sha256()
        try:
            request = urllib.request.Request(
                partition_file.uri,
                headers={"User-Agent": "meteora-lp-transformer/indexer-source (research)"},
            )
            with urllib.request.urlopen(request, timeout=timeout) as response, temp.open("wb") as handle:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                    if verify_sha256:
                        digest.update(chunk)
            actual = temp.stat().st_size
            if expected_size is not None and actual != expected_size:
                raise SourceError(f"taille telechargee {actual} != attendue {expected_size}")
            if verify_sha256 and partition_file.sha256:
                actual_sha = digest.hexdigest()
                if actual_sha != partition_file.sha256:
                    raise SourceError(f"sha256 {actual_sha} != attendu {partition_file.sha256}")
            temp.replace(target)
            elapsed = max(time.monotonic() - started, 1e-9)
            log.info(
                "telecharge %s (%.1f Mo en %.1fs, %.1f Mo/s)",
                partition_file.name,
                actual / 1e6,
                elapsed,
                actual / 1e6 / elapsed,
            )
            return target
        except PartitionNotFound:
            raise
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError, SourceError) as exc:
            last_error = exc
            if temp.exists():
                temp.unlink()
            if isinstance(exc, urllib.error.HTTPError) and exc.code == 404:
                raise PartitionNotFound(f"shard absent: {partition_file.uri}") from exc
            if attempt < retries:
                delay = min(2 ** (attempt - 1), 8.0)
                log.warning("retry %s dans %.1fs (%s)", partition_file.name, delay, exc)
                time.sleep(delay)
    raise SourceError(f"echec du telechargement de {partition_file.uri}: {last_error}") from last_error


def _scan_sql(
    *,
    has_start: bool,
    has_end: bool,
    ordered: bool = False,
    index_column: str | None = None,
    error_column: str | None = None,
    status_column: str | None = None,
) -> str:
    clauses = [
        "signature IS NOT NULL",
        "block_slot IS NOT NULL",
        "block_timestamp IS NOT NULL",
        "keys IS NOT NULL",
        "list_contains(keys, $program)",
        "list_has_any(keys, $pools)",
    ]
    if has_start:
        clauses.append("block_timestamp >= $start_ts")
    if has_end:
        clauses.append("block_timestamp < $end_ts")
    where = "\n  AND ".join(clauses)
    order = (
        "\nORDER BY block_timestamp, block_slot, tx_index, signature, source_file"
        if ordered
        else ""
    )
    index_expr = (
        f'"{index_column}"::BIGINT AS tx_index'
        if index_column
        else "NULL::BIGINT AS tx_index"
    )
    error_expr = f'"{error_column}" AS error' if error_column else "NULL::VARCHAR AS error"
    status_expr = (
        f'"{status_column}" AS raw_status' if status_column else "NULL::VARCHAR AS raw_status"
    )
    return f"""
WITH src AS (
    SELECT
        signature,
        TRY_CAST(block_slot AS BIGINT) AS block_slot,
        epoch(TRY_CAST(block_timestamp AS TIMESTAMP))::BIGINT AS block_timestamp,
        {index_expr},
        {status_expr},
        {error_expr},
        filename AS source_file,
        list_transform(accounts, lambda a: a.pubkey) AS keys
    FROM read_parquet($files, filename = true, union_by_name = true)
)
SELECT
    signature,
    block_slot,
    block_timestamp,
    tx_index,
    raw_status,
    error,
    source_file,
    keys
FROM src
WHERE {where}{order}
"""


def _describe_columns(connection: Any, files: Sequence[str]) -> set[str]:
    rows = connection.execute(
        "DESCRIBE SELECT * FROM read_parquet($files, union_by_name = true)",
        {"files": list(files)},
    ).fetchall()
    return {str(row[0]) for row in rows}


def scan_parquet_files(
    files: Sequence[str | Path],
    pools: Sequence[PoolRef],
    *,
    program_id: str = PROGRAM_ID,
    start_ts: int | None = None,
    end_ts: int | None = None,
    limit: int = 0,
    source: str = "local",
    seen: set[tuple[str, str]] | None = None,
    logger: logging.Logger | None = None,
) -> Iterator[SignatureRow]:
    """Filtre des Parquet de transactions et produit des lignes signature/pool.

    La requete DuckDB lit uniquement les colonnes necessaires (signature, slot,
    timestamp, index, statut, erreur, accounts, nom de fichier) et applique :

    - presence du programme DLMM dans ``accounts[].pubkey`` ;
    - presence d'au moins une pool selectionnee dans ``accounts[].pubkey`` ;
    - bornes de dates sur ``block_timestamp`` (epoch UTC) ;
    - deduplication ``(signature, pool)`` via l'ensemble ``seen``.

    Une transaction qui touche deux pools produit deux lignes, une par pool.
    Le champ ``pools`` de chaque ligne contient toutes les pools touchees.

    Args:
        files: shards Parquet a scanner.
        pools: pools selectionnees.
        program_id: programme DLMM.
        start_ts: borne inferieure epoch incluse.
        end_ts: borne superieure epoch exclue.
        limit: nombre maximum de lignes produites (0 = illimite).
        source: etiquette ``solarchive`` ou ``local``.
        seen: ensemble partage pour dedupliquer entre plusieurs shards.
        logger: logger optionnel.
    """
    if not files:
        return
    if not pools:
        raise SourceError("aucune pool a filtrer")
    if limit < 0:
        raise ValueError("limit doit etre >= 0")

    try:
        import duckdb
    except ImportError as exc:  # pragma: no cover - depend de l'environnement
        raise SourceError("duckdb est requis pour scanner les Parquet (pip install duckdb)") from exc

    addresses = [pool.address for pool in pools]
    dedupe = seen if seen is not None else set()
    log = logger or LOGGER
    params: dict[str, Any] = {
        "files": [str(Path(path)) for path in files],
        "program": program_id,
        "pools": addresses,
    }
    if start_ts is not None:
        params["start_ts"] = int(start_ts)
    if end_ts is not None:
        params["end_ts"] = int(end_ts)

    connection = duckdb.connect()
    try:
        connection.execute("SET preserve_insertion_order = false")
        connection.execute("SET enable_progress_bar = false")
        connection.execute("SET TimeZone = 'UTC'")
        columns = _describe_columns(connection, params["files"])
        required = {"signature", "block_slot", "block_timestamp", "accounts"}
        missing = sorted(required - columns)
        if missing:
            raise SourceError(
                "colonnes obligatoires absentes des Parquet: " + ", ".join(missing)
            )
        index_column = "index" if "index" in columns else ("tx_index" if "tx_index" in columns else None)
        error_column = "err" if "err" in columns else ("error" if "error" in columns else None)
        status_column = "status" if "status" in columns else None
        cursor = connection.execute(
            _scan_sql(
                has_start=start_ts is not None,
                has_end=end_ts is not None,
                ordered=bool(limit),
                index_column=index_column,
                error_column=error_column,
                status_column=status_column,
            ),
            params,
        )
        emitted = 0
        while True:
            batch = cursor.fetchmany(2048)
            if not batch:
                break
            for record in batch:
                signature, block_slot, block_ts, tx_index, raw_status, error, source_file, keys = record
                if signature is None or block_slot is None or block_ts is None or not keys:
                    continue
                key_set = {str(key) for key in keys if key}
                matched = tuple(pool for pool in pools if pool.address in key_set)
                if not matched:
                    continue
                pools_tuple = tuple(pool.address for pool in matched)
                primary = matched[0]
                status, success = normalize_status(raw_status)
                day = epoch_to_day(int(block_ts))
                for matched_pool in matched:
                    key = (str(signature), matched_pool.address)
                    if key in dedupe:
                        continue
                    dedupe.add(key)
                    if limit and emitted >= limit:
                        return
                    yield SignatureRow(
                        signature=str(signature),
                        pool=matched_pool.address,
                        pool_name=matched_pool.name,
                        pools=pools_tuple,
                        n_pools=len(pools_tuple),
                        block_slot=int(block_slot),
                        block_timestamp=int(block_ts),
                        tx_index=None if tx_index is None else int(tx_index),
                        status=status,
                        raw_status="" if raw_status is None else str(raw_status),
                        success=success,
                        error=None if error is None else str(error),
                        source=source,
                        source_file=Path(str(source_file)).name if source_file else "",
                        day=day,
                    )
                    emitted += 1
                    if limit and emitted >= limit:
                        return
    except duckdb.Error as exc:
        raise SourceError(f"erreur DuckDB pendant le scan: {exc}") from exc
    finally:
        connection.close()
        log.debug("scan termine: %s fichier(s)", len(files))


def sort_rows(rows: Sequence[SignatureRow]) -> list[SignatureRow]:
    """Tri deterministe des lignes."""
    return sorted(
        rows,
        key=lambda row: (
            row.day,
            row.block_timestamp,
            row.block_slot,
            row.tx_index if row.tx_index is not None else -1,
            row.signature,
            row.pool,
        ),
    )


def unique_signature_rows(rows: Sequence[SignatureRow]) -> list[SignatureRow]:
    """Garde une ligne par signature, avec ``pool`` = pool primaire.

    La pool primaire est ``pools[0]``, c'est-a-dire la premiere pool dans
    l'ordre du manifest. Les lignes doivent deja etre triees de facon
    deterministe ; l'ordre de premiere apparition est conserve.
    """
    selected: dict[str, SignatureRow] = {}
    order: list[str] = []
    for row in rows:
        current = selected.get(row.signature)
        if current is None:
            selected[row.signature] = row
            order.append(row.signature)
            continue
        primary = row.pools[0] if row.pools else ""
        if row.pool == primary and current.pool != primary:
            selected[row.signature] = row
    return [selected[signature] for signature in order]


def output_schema() -> Any:
    """Schema PyArrow de la table de sortie."""
    try:
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover
        raise SourceError("pyarrow est requis pour ecrire les sorties") from exc
    return pa.schema(
        [
            ("signature", pa.string()),
            ("pool", pa.string()),
            ("pool_name", pa.string()),
            ("pools", pa.list_(pa.string())),
            ("n_pools", pa.int32()),
            ("block_slot", pa.int64()),
            ("block_timestamp", pa.int64()),
            ("tx_index", pa.int64()),
            ("status", pa.string()),
            ("raw_status", pa.string()),
            ("success", pa.bool_()),
            ("error", pa.string()),
            ("source", pa.string()),
            ("source_file", pa.string()),
            ("day", pa.string()),
        ]
    )


def rows_to_arrow(rows: Sequence[SignatureRow]) -> Any:
    """Convertit des ``SignatureRow`` en ``pyarrow.Table`` typee."""
    try:
        import pyarrow as pa
    except ImportError as exc:  # pragma: no cover
        raise SourceError("pyarrow est requis pour ecrire les sorties") from exc
    schema = output_schema()
    return pa.Table.from_arrays(
        [
            pa.array([row.signature for row in rows], type=pa.string()),
            pa.array([row.pool for row in rows], type=pa.string()),
            pa.array([row.pool_name for row in rows], type=pa.string()),
            pa.array([list(row.pools) for row in rows], type=pa.list_(pa.string())),
            pa.array([row.n_pools for row in rows], type=pa.int32()),
            pa.array([row.block_slot for row in rows], type=pa.int64()),
            pa.array([row.block_timestamp for row in rows], type=pa.int64()),
            pa.array([row.tx_index for row in rows], type=pa.int64()),
            pa.array([row.status for row in rows], type=pa.string()),
            pa.array([row.raw_status for row in rows], type=pa.string()),
            pa.array([row.success for row in rows], type=pa.bool_()),
            pa.array([row.error for row in rows], type=pa.string()),
            pa.array([row.source for row in rows], type=pa.string()),
            pa.array([row.source_file for row in rows], type=pa.string()),
            pa.array([row.day for row in rows], type=pa.string()),
        ],
        schema=schema,
    )


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8")
    temp.replace(path)


def _write_parquet(rows: Sequence[SignatureRow], path: Path) -> None:
    import pyarrow.parquet as pq

    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(rows_to_arrow(rows), temp, compression="zstd")
    temp.replace(path)


def _write_jsonl(rows: Sequence[SignatureRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    with temp.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row.as_dict(), ensure_ascii=False, sort_keys=True))
            handle.write("\n")
    temp.replace(path)


def output_paths(
    output_dir: str | Path,
    kind: str,
    day: str,
    output_format: OutputFormat,
) -> list[Path]:
    """Chemins de sortie pour un type de table et un jour."""
    if kind not in {"pool_signatures", "signatures"}:
        raise ValueError(f"type de table inconnu: {kind}")
    base = Path(output_dir) / kind / f"part-{day}"
    suffixes: list[str] = []
    if output_format in {"parquet", "both"}:
        suffixes.append(".parquet")
    if output_format in {"jsonl", "both"}:
        suffixes.append(".jsonl")
    return [base.with_suffix(suffix) for suffix in suffixes]


def write_day_outputs(
    rows: Sequence[SignatureRow],
    output_dir: str | Path,
    *,
    days: Sequence[str],
    output_format: OutputFormat = "parquet",
    write_unique: bool = True,
    overwrite: bool = False,
) -> dict[str, dict[str, int]]:
    """Ecrit les tables journalieres (pool_signatures et signatures).

    Returns:
        Statistiques par jour : ``rows``, ``unique_signatures``, ``pools``,
        ``written`` (1 si les fichiers ont ete ecrits, 0 si deja presents).
    """
    allowed: set[OutputFormat] = {"parquet", "jsonl", "both"}
    if output_format not in allowed:
        raise ValueError(f"format inconnu: {output_format}")

    grouped: dict[str, list[SignatureRow]] = {day: [] for day in days}
    for row in rows:
        grouped.setdefault(row.day, []).append(row)

    stats: dict[str, dict[str, int]] = {}
    for day in sorted(grouped):
        day_rows = sort_rows(grouped[day])
        unique_rows = unique_signature_rows(day_rows)
        target_paths = output_paths(output_dir, "pool_signatures", day, output_format)
        unique_paths = (
            output_paths(output_dir, "signatures", day, output_format) if write_unique else []
        )
        all_paths = target_paths + unique_paths
        already_present = all(path.exists() for path in all_paths)
        written = 0
        if overwrite or not already_present:
            if output_format in {"parquet", "both"}:
                _write_parquet(day_rows, Path(output_dir) / "pool_signatures" / f"part-{day}.parquet")
                if write_unique:
                    _write_parquet(
                        unique_rows,
                        Path(output_dir) / "signatures" / f"part-{day}.parquet",
                    )
            if output_format in {"jsonl", "both"}:
                _write_jsonl(day_rows, Path(output_dir) / "pool_signatures" / f"part-{day}.jsonl")
                if write_unique:
                    _write_jsonl(
                        unique_rows,
                        Path(output_dir) / "signatures" / f"part-{day}.jsonl",
                    )
            written = 1
        stats[day] = {
            "rows": len(day_rows),
            "unique_signatures": len(unique_rows),
            "pools": len({row.pool for row in day_rows}),
            "written": written,
        }
    return stats


def read_output_rows(path: str | Path) -> list[SignatureRow]:
    """Lit une sortie Parquet/JSONL (fichier ou repertoire) pour verification."""
    target = Path(path)
    if target.is_dir():
        parquet_files = sorted(target.rglob("*.parquet"))
        files = parquet_files if parquet_files else sorted(target.rglob("*.jsonl"))
    else:
        files = [target]
    rows: list[SignatureRow] = []
    for file in files:
        if file.suffix == ".jsonl":
            with file.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if line:
                        rows.append(signature_row_from_dict(json.loads(line)))
        elif file.suffix == ".parquet":
            import pyarrow.parquet as pq

            for record in pq.read_table(file).to_pylist():
                rows.append(signature_row_from_dict(record))
    return rows


def _manifest_path(output_dir: str | Path) -> Path:
    return Path(output_dir) / "manifest.json"


def _read_manifest(output_dir: str | Path) -> dict[str, Any] | None:
    path = _manifest_path(output_dir)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def _summarize_output(output_dir: str | Path, day: str, output_format: OutputFormat) -> dict[str, int] | None:
    """Compte les lignes d'une sortie existante (resume sans manifest)."""
    paths = output_paths(output_dir, "pool_signatures", day, output_format)
    existing = [path for path in paths if path.exists()]
    if not existing:
        return None
    rows = read_output_rows(existing[0])
    return {
        "rows": len(rows),
        "unique_signatures": len({row.signature for row in rows}),
        "pools": len({row.pool for row in rows}),
        "written": 0,
    }


def _coverage_warning(start: dt.date | None, end: dt.date | None, log: logging.Logger) -> str | None:
    if start is None or end is None:
        return None
    if end <= SOLARCHIVE_LAST_VERIFIED_DAY:
        return None
    message = (
        f"SolArchive verifie jusqu'au {SOLARCHIVE_LAST_VERIFIED_DAY} "
        f"(le {SOLARCHIVE_VERIFIED_AT}) : la plage demandee va jusqu'au {end}. "
        "Les jours suivants risquent d'etre absents (404) et les pools creees "
        "apres cette date n'auront aucune signature."
    )
    log.warning(message)
    return message


def _dry_run_plan(
    *,
    pools: Sequence[PoolRef],
    days: Sequence[dt.date],
    source: SourceKind,
    inputs: Sequence[str | Path],
    cache_dir: Path | None,
    max_files_per_day: int,
    timeout: float,
    retries: int,
    start: dt.date | None = None,
    end: dt.date | None = None,
    logger: logging.Logger,
) -> dict[str, Any]:
    plan: dict[str, Any] = {
        "dry_run": True,
        "source": source,
        "pool_count": len(pools),
        "days": [],
    }
    if source == "local":
        files = discover_local_files(inputs, start=start, end=end)
        plan["days"] = [
            {
                "day": file.day.isoformat() if file.day else None,
                "files": [file.name],
                "files_count": 1,
                "size_bytes": file.size_bytes,
            }
            for file in files
        ]
        plan["total_size_bytes"] = sum(file.size_bytes or 0 for file in files)
        return plan

    total = 0
    for day in days:
        try:
            partition = fetch_day_partition(
                day,
                cache_dir=cache_dir,
                timeout=timeout,
                retries=retries,
                logger=logger,
            )
        except PartitionNotFound:
            plan["days"].append(
                {"day": day.isoformat(), "missing": True, "files_count": 0, "size_bytes": 0}
            )
            continue
        selected = partition.files[: max_files_per_day or None]
        size = sum(file.size_bytes or 0 for file in selected)
        total += size
        plan["days"].append(
            {
                "day": day.isoformat(),
                "files": [file.name for file in selected],
                "files_count": len(selected),
                "partition_files_count": len(partition.files),
                "size_bytes": size,
            }
        )
    plan["total_size_bytes"] = total
    return plan


def collect_signatures(
    pools: Sequence[PoolRef],
    *,
    start: dt.date | None = None,
    end: dt.date | None = None,
    output_dir: str | Path,
    source: SourceKind = "solarchive",
    inputs: Sequence[str | Path] = (),
    cache_dir: str | Path | None = None,
    limit: int = 0,
    max_files_per_day: int = 0,
    output_format: OutputFormat = "parquet",
    write_unique: bool = True,
    overwrite: bool = False,
    verify_sha256: bool = False,
    strict: bool = False,
    timeout: float = 60.0,
    retries: int = 3,
    dry_run: bool = False,
    logger: logging.Logger | None = None,
    program_id: str = PROGRAM_ID,
) -> dict[str, Any]:
    """Collecte les signatures DLMM sur une plage de dates.

    Cette fonction est le point d'entree principal. Elle :

    1. enumere les partitions journalieres (SolArchive) ou les fichiers locaux ;
    2. telecharge les shards dans ``cache_dir`` (SolArchive uniquement) ;
    3. filtre avec DuckDB sur le programme DLMM, les pools et les dates ;
    4. deduplique ``(signature, pool)`` et les signatures ;
    5. ecrit les tables journalieres et ``manifest.json``.

    Args:
        pools: pools selectionnees.
        start/end: plage UTC inclusive. Obligatoire pour SolArchive.
        output_dir: repertoire de sortie.
        source: ``solarchive`` ou ``local``.
        inputs: fichiers/repertoires locaux pour ``source='local'``.
        cache_dir: cache des shards et index (recommande pour SolArchive).
        limit: nombre max de lignes ``(signature, pool)`` (0 = illimite).
        max_files_per_day: nombre max de shards par jour (0 = tous).
        output_format: ``parquet``, ``jsonl`` ou ``both``.
        write_unique: ecrit aussi l'index une ligne par signature.
        overwrite: reecrit les fichiers journaliers deja presents.
        verify_sha256: verifie le SHA256 des shards (cout disque).
        strict: echoue si une partition demandee est absente.
        timeout/retries: parametres HTTP.
        dry_run: liste les fichiers sans telecharger ni ecrire.
        logger: logger optionnel.
        program_id: programme DLMM.

    Returns:
        Le manifest (dict) ou le plan pour ``dry_run``.
    """
    log = logger or LOGGER
    if not pools:
        raise SourceError("aucune pool fournie")
    if source not in {"solarchive", "local"}:
        raise ValueError(f"source inconnue: {source}")
    if output_format not in {"parquet", "jsonl", "both"}:
        raise ValueError(f"format inconnu: {output_format}")
    if limit < 0 or max_files_per_day < 0:
        raise ValueError("limit et max_files_per_day doivent etre >= 0")
    if timeout <= 0:
        raise ValueError("timeout doit etre > 0")
    if retries < 1:
        raise ValueError("retries doit etre >= 1")
    if start is not None and end is not None and end < start:
        raise ValueError(f"plage invalide: {start} > {end}")
    if source == "solarchive":
        if start is None or end is None:
            raise SourceError("--start et --end sont obligatoires pour SolArchive")
    if source == "local" and not inputs:
        raise SourceError("--input est obligatoire pour la source locale")

    days = list(daterange(start, end)) if start is not None and end is not None else []
    output_path = Path(output_dir)
    cache_path = None if cache_dir is None else Path(cache_dir)
    start_ts, end_ts = epoch_bounds(start, end)

    if dry_run:
        return _dry_run_plan(
            pools=pools,
            days=days,
            source=source,
            inputs=inputs,
            cache_dir=cache_path,
            max_files_per_day=max_files_per_day,
            timeout=timeout,
            retries=retries,
            start=start,
            end=end,
            logger=log,
        )
    if source == "solarchive" and cache_path is None:
        raise SourceError("cache_dir est obligatoire pour SolArchive")

    output_path.mkdir(parents=True, exist_ok=True)
    coverage_warning = _coverage_warning(start, end, log) if source == "solarchive" else None

    rows: list[SignatureRow] = []
    seen: set[tuple[str, str]] = set()
    produced = 0
    missing_partitions: list[str] = []
    scanned_partitions: list[dict[str, Any]] = []
    total_files = 0
    total_bytes = 0
    cache_hits = 0
    scanned_days: set[str] = set()

    def remaining() -> int:
        return 0 if limit == 0 else max(0, limit - produced)

    if source == "solarchive":
        for day in days:
            if limit and produced >= limit:
                break
            try:
                partition = fetch_day_partition(
                    day,
                    cache_dir=cache_path,
                    timeout=timeout,
                    retries=retries,
                    logger=log,
                )
            except PartitionNotFound:
                missing_partitions.append(day.isoformat())
                log.warning("partition absente: %s", day)
                if strict:
                    raise
                continue
            files = partition.files[: max_files_per_day or None]
            scanned_days.add(day.isoformat())
            day_files = 0
            day_bytes = 0
            day_hits = 0
            for partition_file in files:
                if limit and produced >= limit:
                    break
                target = cache_path_for(partition_file, cache_path) if cache_path else None
                was_cached = bool(target and target.exists())
                path = download_partition_file(
                    partition_file,
                    cache_path,
                    timeout=timeout,
                    retries=retries,
                    verify_sha256=verify_sha256,
                    logger=log,
                )
                day_files += 1
                day_bytes += partition_file.size_bytes or path.stat().st_size
                day_hits += int(was_cached)
                for row in scan_parquet_files(
                    [path],
                    pools,
                    program_id=program_id,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    limit=remaining(),
                    source="solarchive",
                    seen=seen,
                    logger=log,
                ):
                    rows.append(row)
                    produced += 1
            total_files += day_files
            total_bytes += day_bytes
            cache_hits += day_hits
            scanned_partitions.append(
                {
                    "day": day.isoformat(),
                    "files_scanned": day_files,
                    "bytes_scanned": day_bytes,
                    "cache_hits": day_hits,
                }
            )
            log.info(
                "jour %s: %s fichier(s), %.1f Mo, %s ligne(s) cumulees",
                day,
                day_files,
                day_bytes / 1e6,
                produced,
            )
    else:
        local_files = discover_local_files(inputs, start=start, end=end)
        for partition_file in local_files:
            if limit and produced >= limit:
                break
            assert partition_file.local_path is not None
            if partition_file.day is not None:
                scanned_days.add(partition_file.day.isoformat())
            file_rows = 0
            for row in scan_parquet_files(
                [partition_file.local_path],
                pools,
                program_id=program_id,
                start_ts=start_ts,
                end_ts=end_ts,
                limit=remaining(),
                source="local",
                seen=seen,
                logger=log,
            ):
                rows.append(row)
                produced += 1
                file_rows += 1
            total_files += 1
            total_bytes += partition_file.size_bytes or partition_file.local_path.stat().st_size
            scanned_partitions.append(
                {
                    "day": partition_file.day.isoformat() if partition_file.day else None,
                    "files_scanned": 1,
                    "bytes_scanned": partition_file.size_bytes or 0,
                    "cache_hits": 0,
                    "file": partition_file.name,
                    "rows": file_rows,
                }
            )
            log.info("fichier %s: %s ligne(s) cumulees", partition_file.name, produced)

    rows = sort_rows(rows)
    unique_rows = unique_signature_rows(rows)
    truncated = bool(limit and produced >= limit)
    output_days = {row.day for row in rows} | scanned_days
    output_days_list = sorted(output_days)

    stats = write_day_outputs(
        rows,
        output_path,
        days=output_days_list,
        output_format=output_format,
        write_unique=write_unique,
        overwrite=overwrite,
    )

    now = dt.datetime.now(tz=dt.timezone.utc).isoformat()
    existing = _read_manifest(output_path)
    manifest: dict[str, Any] = {
        "schema_version": OUTPUT_SCHEMA_VERSION,
        "created_at": (existing or {}).get("created_at", now),
        "updated_at": now,
        "program": program_id,
        "source": source,
        "source_dataset": SOLARCHIVE_REPO_ID if source == "solarchive" else None,
        "date_start": start.isoformat() if start else None,
        "date_end": end.isoformat() if end else None,
        "pool_count": len(pools),
        "pool_split_count": {
            split: sum(1 for pool in pools if pool.split == split)
            for split in sorted({pool.split for pool in pools})
        },
        "config": {
            "limit": limit,
            "max_files_per_day": max_files_per_day,
            "output_format": output_format,
            "write_unique": write_unique,
            "overwrite": overwrite,
            "verify_sha256": verify_sha256,
            "strict": strict,
        },
        "outputs": {
            "pool_signatures": {
                "path": "pool_signatures",
                "format": output_format,
                "unique_key": ["signature", "pool"],
                "description": "Une ligne par couple signature/pool.",
            },
            "signatures": (
                {
                    "path": "signatures",
                    "format": output_format,
                    "unique_key": ["signature"],
                    "description": "Une ligne par signature unique, pool primaire dans pool.",
                }
                if write_unique
                else None
            ),
        },
        "schema": list(OUTPUT_FIELDS),
        "partitions": scanned_partitions,
        "missing_partitions": missing_partitions,
        "coverage_warning": coverage_warning,
        "days": [],
        "totals": {},
        "limitations": list(LIMITATIONS),
    }

    previous_days = {
        entry.get("day"): entry
        for entry in (existing or {}).get("days", [])
        if isinstance(entry, dict) and entry.get("day")
    }
    merged_days: dict[str, dict[str, Any]] = {
        day: dict(entry) for day, entry in previous_days.items()
    }
    for day, day_stats in stats.items():
        if day_stats["written"] == 0 and day in previous_days:
            entry = dict(previous_days[day])
            entry["written"] = 0
        elif day_stats["written"] == 0:
            summary = _summarize_output(output_path, day, output_format)
            entry = {"day": day, **(summary or day_stats), "written": 0}
        else:
            entry = {"day": day, **day_stats}
        merged_days[day] = entry
    manifest["days"] = [merged_days[day] for day in sorted(merged_days)]

    manifest["totals"] = {
        "rows": sum(int(entry.get("rows", 0)) for entry in manifest["days"]),
        "unique_signatures": sum(int(entry.get("unique_signatures", 0)) for entry in manifest["days"]),
        "days": len(manifest["days"]),
        "pools_seen": len({row.pool for row in rows}),
        "files_scanned": total_files,
        "bytes_scanned": total_bytes,
        "cache_hits": cache_hits,
        "missing_partitions": len(missing_partitions),
        "truncated_by_limit": truncated,
    }
    _atomic_write_text(_manifest_path(output_path), json.dumps(manifest, indent=2, ensure_ascii=False))
    log.info(
        "termine: %s ligne(s), %s signature(s) unique(s), sortie %s",
        manifest["totals"]["rows"],
        manifest["totals"]["unique_signatures"],
        output_path,
    )
    return manifest
