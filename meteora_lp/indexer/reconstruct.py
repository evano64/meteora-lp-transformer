"""Reconstruction de l'etat des bins DLMM a partir d'un snapshot et d'evenements.

Le module est volontairement independant du modele d'apprentissage. Il prend :

- un :class:`InitialPoolState` (snapshot des bins a un instant donne) ;
- une sequence d'evenements normalises (:class:`Event`) produits par
  ``meteora_lp.indexer.decode``.

Il produit un :class:`StateEngine` qui maintient :

- les montants ``amount_x`` / ``amount_y`` et la supply de chaque bin ;
- les frais LP par part (``fee_x_per_share`` / ``fee_y_per_share``) ;
- les parts de chaque position ;
- les reserves du pool, les frais non reclames et les frais protocole.

Hypotheses principales (detaillees dans ``AGENT_REPORT.md``) :

- les montants sont des unites brutes des tokens (pas des decimales) ;
- les frais d'un swap sont connus au niveau agrege (``Event.fee``). Leur
  repartition par bin est proportionnelle au montant net traite dans le bin,
  avec le reste sur le dernier bin traverse. Le programme applique un taux
  dynamique par bin : sans ``bin_fees`` explicite, la somme est exacte mais la
  repartition par bin est une approximation documentee ;
- ``fee`` inclut ``protocol_fee`` et ``host_fee``. Les frais LP valent
  ``fee - protocol_fee - host_fee - limit_order_fee`` ;
- les frais hote / limit order quittent le coffre : ils ne font pas partie des
  reserves reconstruites ;
- une position dont la supply initiale n'est pas connue est suivie via la
  supply non attribuee (``unattributed``) de chaque bin. Les retraits sur une
  position inconnue consomment d'abord cette supply non attribuee.

Le module ne modifie jamais les fichiers coeur ``meteora_lp/dlmm/*``. Il reutilise
``qmath``, ``LbPool`` / ``Position`` pour la formule de mint des parts et pour la
repartition Spot/Curve/BidAsk des ajouts de liquidite sans distribution explicite.
"""

from __future__ import annotations

import bisect
import gzip
import json
import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from meteora_lp.dlmm.pool import LbPool, PoolParams, compute_fee_from_amount
from meteora_lp.dlmm.position import Position
from meteora_lp.dlmm.qmath import (
    BASIS_POINT_MAX,
    MAX_BIN_ID,
    MIN_BIN_ID,
    SCALE_OFFSET,
    ceil_div,
    get_amount_in,
    get_amount_out,
    mul_shr,
    price_from_id,
)
from meteora_lp.dlmm.strategy import SHAPES

U64_MAX = (1 << 64) - 1
U128_MAX = (1 << 128) - 1
MAX_BIN_WIDTH = 70
DEFAULT_WARNING_EXAMPLES = 500

EVENT_TYPES = frozenset(
    {
        "swap",
        "add_liquidity",
        "remove_liquidity",
        "claim_fee",
        "position_create",
        "position_close",
        "rebalance",
        "initialize_bin_array",
        "limit_order_place",
        "limit_order_cancel",
        "fee_parameter_update",
        "pool_create",
        "unknown",
    }
)

_TYPE_ALIASES = {
    "swap": "swap",
    "swap_event": "swap",
    "swap2": "swap",
    "swap2_event": "swap",
    "swap2_evt": "swap",
    "swapevent": "swap",
    "swap_exact_in": "swap",
    "swap_exact_out": "swap",
    "add": "add_liquidity",
    "add_liquidity": "add_liquidity",
    "addliquidity": "add_liquidity",
    "add_liquidity_event": "add_liquidity",
    "addliquidityevent": "add_liquidity",
    "add_liquidity_by_weight": "add_liquidity",
    "add_liquidity_by_weight2": "add_liquidity",
    "add_liquidity_one_side": "add_liquidity",
    "add_liquidity_by_strategy": "add_liquidity",
    "add_liquidity_by_strategy_one_side": "add_liquidity",
    "remove": "remove_liquidity",
    "remove_liquidity": "remove_liquidity",
    "removeliquidity": "remove_liquidity",
    "remove_liquidity_event": "remove_liquidity",
    "removeliquidityevent": "remove_liquidity",
    "remove_liquidity_by_range": "remove_liquidity",
    "claim": "claim_fee",
    "claim_fee": "claim_fee",
    "claimfee": "claim_fee",
    "claim_fee_event": "claim_fee",
    "claimfeeevent": "claim_fee",
    "claim_fees": "claim_fee",
    "position_create": "position_create",
    "positioncreate": "position_create",
    "position_create_event": "position_create",
    "positioncreateevent": "position_create",
    "initialize_position": "position_create",
    "initialize_position_by_operator": "position_create",
    "position_close": "position_close",
    "positionclose": "position_close",
    "positioncloseevent": "position_close",
    "close_position": "position_close",
    "close_position_event": "position_close",
    "rebalance": "rebalance",
    "rebalance_liquidity": "rebalance",
    "rebalanceliquidity": "rebalance",
    "initialize_bin_array": "initialize_bin_array",
    "initializebinarray": "initialize_bin_array",
    "limit_order_place": "limit_order_place",
    "limitorderplace": "limit_order_place",
    "place_limit_order": "limit_order_place",
    "placelimitorder": "limit_order_place",
    "limit_order_cancel": "limit_order_cancel",
    "limitordercancel": "limit_order_cancel",
    "cancel_limit_order": "limit_order_cancel",
    "cancellimitorder": "limit_order_cancel",
    "close_limit_order": "limit_order_cancel",
    "closelimitorder": "limit_order_cancel",
    "close_limit_order_if_empty": "limit_order_cancel",
    "fee_parameter_update": "fee_parameter_update",
    "feeparameterupdate": "fee_parameter_update",
    "fee_parameter_update_event": "fee_parameter_update",
    "pool_create": "pool_create",
    "poolcreate": "pool_create",
    "lb_pair_create": "pool_create",
    "lb_pair_create_event": "pool_create",
    "lbpaircreate": "pool_create",
    "lbpaircreateevent": "pool_create",
}


class IndexerStateError(Exception):
    """Erreur de base du reconstructeur."""


class EventParseError(IndexerStateError):
    """Un evenement normalise est invalide."""


class InitialStateError(IndexerStateError):
    """Le snapshot initial est invalide ou incomplet."""


class ReconstructionError(IndexerStateError):
    """L'etat ne peut pas etre reconstruit pour cet evenement."""


class InvariantError(IndexerStateError):
    """Un invariant dur est viole (mode strict)."""


class SerializationError(IndexerStateError):
    """Une valeur ne rentre pas dans le schema Parquet."""


# ---------------------------------------------------------------------------
# Conversions et utilitaires
# ---------------------------------------------------------------------------


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, Decimal)) and not isinstance(value, bool)


def coerce_int(
    value: Any,
    *,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Convertit une valeur en entier, en refusant les pertes de precision.

    Les montants u64 sont souvent serialises en chaines de caracteres pour
    eviter la perte de precision JSON au-dela de 2**53.
    """
    if isinstance(value, bool):
        raise EventParseError(f"{name}: booleen refuse")
    if isinstance(value, int):
        number = value
    elif isinstance(value, Decimal):
        if value != value.to_integral_value():
            raise EventParseError(f"{name}: decimal non entier ({value})")
        number = int(value)
    elif isinstance(value, float):
        if not math.isfinite(value) or value != int(value):
            raise EventParseError(f"{name}: flottant non entier ({value})")
        number = int(value)
    elif isinstance(value, str):
        text = value.strip()
        if not text:
            raise EventParseError(f"{name}: chaine vide")
        try:
            number = int(text, 10)
        except ValueError:
            try:
                as_float = float(text)
            except ValueError as exc:
                raise EventParseError(f"{name}: entier invalide ({value!r})") from exc
            if not math.isfinite(as_float) or as_float != int(as_float):
                raise EventParseError(f"{name}: entier invalide ({value!r})")
            number = int(as_float)
    else:
        raise EventParseError(f"{name}: type non supporte ({type(value).__name__})")
    if minimum is not None and number < minimum:
        raise EventParseError(f"{name}: {number} < minimum {minimum}")
    if maximum is not None and number > maximum:
        raise EventParseError(f"{name}: {number} > maximum {maximum}")
    return number


def coerce_optional_int(
    value: Any,
    *,
    name: str,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    if value is None or value == "":
        return None
    return coerce_int(value, name=name, minimum=minimum, maximum=maximum)


def coerce_bool(value: Any, *, name: str) -> bool | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        if int(value) == value and int(value) in (0, 1):
            return bool(int(value))
        raise EventParseError(f"{name}: booleen invalide ({value})")
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"1", "true", "t", "yes", "y", "x_to_y", "sell", "buy_x"}:
            return True
        if text in {"0", "false", "f", "no", "n", "y_to_x", "buy", "sell_x"}:
            return False
    raise EventParseError(f"{name}: booleen invalide ({value!r})")


def coerce_float(value: Any, *, name: str) -> float:
    if isinstance(value, bool):
        raise EventParseError(f"{name}: booleen refuse")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise EventParseError(f"{name}: flottant invalide ({value!r})") from exc
    if not math.isfinite(number):
        raise EventParseError(f"{name}: flottant non fini ({value!r})")
    return number


def coerce_str(value: Any, *, name: str, allow_empty: bool = False) -> str:
    if value is None:
        text = ""
    else:
        text = str(value).strip()
    if not text and not allow_empty:
        raise EventParseError(f"{name}: chaine vide")
    return text


def to_ms(value: Any, *, name: str = "timestamp") -> int:
    """Convertit un timestamp en millisecondes UTC.

    Formats acceptes : datetime, date ISO, chaine ISO, millisecondes,
    microsecondes ou nanosecondes. **Un entier est toujours interprete comme
    des millisecondes** : c'est le contrat canonique des evenements. Les
    sources qui exposent des secondes doivent les convertir en amont (ou
    fournir une chaine ISO). Les grandes valeurs (>= 1e14) sont traitees comme
    des microsecondes, et >= 1e17 comme des nanosecondes.
    """
    if value is None:
        raise EventParseError(f"{name}: timestamp manquant")
    if isinstance(value, datetime):
        dt = value
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise EventParseError(f"{name}: timestamp vide")
        try:
            return to_ms(coerce_int(text, name=name), name=name)
        except EventParseError:
            pass
        normalized = text.replace("Z", "+00:00")
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise EventParseError(f"{name}: timestamp ISO invalide ({value!r})") from exc
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return int(dt.timestamp() * 1000)
    if isinstance(value, (int, float, Decimal)) and not isinstance(value, bool):
        if isinstance(value, float) and not math.isfinite(value):
            raise EventParseError(f"{name}: timestamp non fini")
        number = int(value)
    else:
        raise EventParseError(f"{name}: timestamp non supporte ({type(value).__name__})")
    magnitude = abs(number)
    if magnitude >= 10**17:  # nanosecondes
        return number // 1_000_000
    if magnitude >= 10**14:  # microsecondes
        return number // 1_000
    return number


def timestamp_to_iso(value: int | None) -> str | None:
    if value is None:
        return None
    return datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat().replace("+00:00", "Z")


def bucket_start(timestamp_ms: int, freq_minutes: int = 5) -> int:
    if freq_minutes <= 0:
        raise ValueError("freq_minutes doit etre > 0")
    width = freq_minutes * 60_000
    return (timestamp_ms // width) * width


def validate_epoch_ms(value: int, *, name: str = "timestamp") -> int:
    """Refuse les timestamps qui ressemblent a des secondes Unix.

    Le contrat canonique est la milliseconde. Une valeur entre 1e9 et 1e11
    correspond a une date 2001-1973 en millisecondes, mais a 2001-5138 en
    secondes : c'est presque toujours une erreur d'unite.
    """
    if value != 0 and 10**9 <= abs(value) < 10**11:
        raise EventParseError(
            f"{name}={value} ressemble a des secondes Unix; le contrat attend des "
            "millisecondes (ou une chaine ISO)"
        )
    return value


def _json_loads(value: str) -> Any:
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        try:
            return json.loads(value.replace("'", '"'))
        except json.JSONDecodeError as exc:
            raise EventParseError(f"JSON invalide: {value!r}") from exc


def _as_sequence(value: Any) -> Sequence[Any]:
    if isinstance(value, str):
        parsed = _json_loads(value)
        if isinstance(parsed, (list, tuple)):
            return parsed
        raise EventParseError(f"liste attendue, recu {type(parsed).__name__}")
    if isinstance(value, (list, tuple)):
        return value
    raise EventParseError(f"liste attendue, recu {type(value).__name__}")


def _first_present(row: Mapping[str, Any], names: Sequence[str]) -> Any:
    for name in names:
        if name in row and row[name] is not None:
            return row[name]
    return None


# ---------------------------------------------------------------------------
# Evenements normalises
# ---------------------------------------------------------------------------


def normalize_event_type(value: Any) -> str:
    """Normalise le nom de type (``swap-event`` -> ``swap``)."""
    text = str(value or "").strip().lower().replace("-", "_").replace(" ", "_")
    if not text:
        return "unknown"
    if text in _TYPE_ALIASES:
        return _TYPE_ALIASES[text]
    if text.endswith("_event") and text[:-6] in _TYPE_ALIASES:
        return _TYPE_ALIASES[text[:-6]]
    return text if text in EVENT_TYPES else "unknown"


@dataclass(frozen=True, slots=True)
class Event:
    """Evenement DLMM normalise.

    Les montants sont en unites brutes et toujours positifs. Le sens est donne
    par ``type`` (add/remove) ou ``swap_for_y`` (swap). ``bin_amounts`` et
    ``bin_shares`` sont les deltas exacts par bin fournis par le decodeur.
    """

    timestamp: int
    type: str
    pool: str
    signature: str = ""
    slot: int = 0
    tx_index: int = 0
    ix_path: tuple[int, ...] = ()
    position: str | None = None
    owner: str | None = None
    lower_bin: int | None = None
    upper_bin: int | None = None
    active_bin: int | None = None
    amount_x: int = 0
    amount_y: int = 0
    shares: int = 0
    amount_in: int = 0
    amount_out: int = 0
    swap_for_y: bool | None = None
    fee: int = 0
    protocol_fee: int = 0
    host_fee: int = 0
    limit_order_fee: int = 0
    fee_x: int = 0
    fee_y: int = 0
    fee_rate: int = 0
    fee_on_input: bool | None = None
    start_bin: int | None = None
    end_bin: int | None = None
    bin_amounts: tuple[tuple[int, int, int], ...] = ()
    bin_shares: tuple[tuple[int, int], ...] = ()
    bin_remove_bps: tuple[tuple[int, int], ...] = ()
    remove_bps: int = 0
    shape: str = "spot"
    source: str = ""
    raw: Mapping[str, Any] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        if self.type not in EVENT_TYPES:
            raise EventParseError(f"type d'evenement inconnu: {self.type!r}")
        if not isinstance(self.timestamp, int) or isinstance(self.timestamp, bool):
            raise EventParseError("timestamp doit etre un entier en millisecondes")
        for name in (
            "amount_x",
            "amount_y",
            "shares",
            "amount_in",
            "amount_out",
            "fee",
            "protocol_fee",
            "host_fee",
            "limit_order_fee",
            "fee_x",
            "fee_y",
            "fee_rate",
            "remove_bps",
        ):
            if getattr(self, name) < 0:
                raise EventParseError(f"{name} negatif")
        for name in (
            "amount_x",
            "amount_y",
            "amount_in",
            "amount_out",
            "fee",
            "protocol_fee",
            "host_fee",
            "limit_order_fee",
            "fee_x",
            "fee_y",
        ):
            if getattr(self, name) > U64_MAX:
                raise EventParseError(f"{name} > u64")
        if self.shares > U128_MAX:
            raise EventParseError("shares > u128")
        if self.lower_bin is not None and self.upper_bin is not None:
            if self.lower_bin > self.upper_bin:
                raise EventParseError("lower_bin > upper_bin")
            if self.upper_bin - self.lower_bin + 1 > MAX_BIN_WIDTH:
                raise EventParseError(
                    f"largeur {self.upper_bin - self.lower_bin + 1} > {MAX_BIN_WIDTH}"
                )
        if self.remove_bps > BASIS_POINT_MAX:
            raise EventParseError("remove_bps > 10000")
        if self.shape not in SHAPES:
            raise EventParseError(f"forme inconnue: {self.shape!r}")
        for bin_id, dx, dy in self.bin_amounts:
            if dx < 0 or dy < 0:
                raise EventParseError("bin_amounts negatif")
            if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
                raise EventParseError(f"bin_id hors bornes: {bin_id}")
        for bin_id, shares in self.bin_shares:
            if shares < 0:
                raise EventParseError("bin_shares negatif")
            if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
                raise EventParseError(f"bin_id hors bornes: {bin_id}")
        for bin_id, bps in self.bin_remove_bps:
            if bps < 0 or bps > BASIS_POINT_MAX:
                raise EventParseError("bin_remove_bps hors [0, 10000]")
            if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
                raise EventParseError(f"bin_id hors bornes: {bin_id}")


@dataclass(frozen=True, slots=True)
class LiquidityEventRecord:
    """Ligne de la table ``liquidity_events`` (montants positifs)."""

    timestamp: int
    pool: str
    position: str | None
    owner: str | None
    type: str
    lower_bin: int | None
    upper_bin: int | None
    amount_x: int
    amount_y: int
    shares: int
    fees: int
    fee_x: int = 0
    fee_y: int = 0
    signature: str = ""
    slot: int = 0
    active_bin: int | None = None


@dataclass(frozen=True, slots=True)
class WarningRecord:
    code: str
    detail: str
    timestamp: int | None = None
    event_index: int | None = None


class DiagnosticCollector:
    """Compteur de diagnostics avec un nombre borne d'exemples."""

    def __init__(self, max_examples: int = DEFAULT_WARNING_EXAMPLES) -> None:
        self.counts: Counter[str] = Counter()
        self.examples: list[WarningRecord] = []
        self.max_examples = max_examples

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def add(
        self,
        code: str,
        detail: str = "",
        *,
        timestamp: int | None = None,
        event_index: int | None = None,
    ) -> None:
        self.counts[code] += 1
        if len(self.examples) < self.max_examples:
            self.examples.append(WarningRecord(code, detail, timestamp, event_index))

    def summary(self) -> dict[str, Any]:
        return {
            "total": self.total,
            "by_code": dict(sorted(self.counts.items())),
            "examples": [
                {
                    "code": item.code,
                    "detail": item.detail,
                    "timestamp": item.timestamp,
                    "event_index": item.event_index,
                }
                for item in self.examples
            ],
        }

    def merge(self, other: "DiagnosticCollector") -> None:
        """Fusionne un autre collecteur (chargement, preprocessing)."""
        for code, count in other.counts.items():
            self.counts[code] += count
        for example in other.examples:
            if len(self.examples) >= self.max_examples:
                break
            self.examples.append(example)


def parse_event(row: Mapping[str, Any], *, default_pool: str | None = None) -> Event:
    """Convertit une ligne normalisee (JSON/Parquet) en :class:`Event`.

    Les alias des tables brutes datastore.sh sont acceptes, mais le contrat
    canonique reste celui documente dans ``AGENT_REPORT.md``.
    """
    if not isinstance(row, Mapping):
        raise EventParseError(f"evenement non mapping: {type(row).__name__}")

    pool = _first_present(row, ("pool", "lb_pair", "pool_address", "pair", "address"))
    if pool is None:
        pool = default_pool
    if pool is None:
        raise EventParseError("pool manquant")
    pool = coerce_str(pool, name="pool")

    timestamp_value = _first_present(
        row, ("timestamp", "ts", "block_time", "blockTime", "time", "snapshot_ts")
    )
    timestamp = to_ms(timestamp_value, name="timestamp")
    validate_epoch_ms(timestamp, name="timestamp")

    event_type = normalize_event_type(
        _first_present(row, ("type", "event_type", "kind", "event", "name"))
    )
    if event_type == "unknown":
        raw_type = _first_present(row, ("type", "event_type", "kind", "event", "name"))
        raise EventParseError(f"type d'evenement non supporte: {raw_type!r}")

    signature = coerce_str(
        _first_present(row, ("signature", "sig", "tx_signature", "tx_hash", "transaction")),
        name="signature",
        allow_empty=True,
    )
    slot = coerce_int(
        _first_present(row, ("slot", "block_slot", "slot_number")) or 0, name="slot", minimum=0
    )
    tx_index = coerce_int(
        _first_present(row, ("tx_index", "transaction_index", "txIndex", "index")) or 0,
        name="tx_index",
        minimum=0,
    )
    ix_path_value = _first_present(row, ("ix_path", "ixPath", "instruction_path", "path"))
    if ix_path_value in (None, ""):
        ix_path: tuple[int, ...] = ()
    else:
        ix_path = tuple(
            coerce_int(item, name="ix_path", minimum=0) for item in _as_sequence(ix_path_value)
        )

    position = _first_present(
        row, ("position", "position_address", "position_pubkey", "positionAccount", "position_id")
    )
    position = coerce_str(position, name="position", allow_empty=True) or None
    owner = _first_present(row, ("owner", "wallet", "user", "authority"))
    if owner is None and event_type in {"add_liquidity", "remove_liquidity", "claim_fee"}:
        owner = _first_present(row, ("from", "sender", "signer"))
    owner = coerce_str(owner, name="owner", allow_empty=True) or None

    lower_bin = coerce_optional_int(
        _first_present(row, ("lower_bin", "lower_bin_id", "lowerBinId", "min_bin", "bin_lower")),
        name="lower_bin",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    upper_bin = coerce_optional_int(
        _first_present(row, ("upper_bin", "upper_bin_id", "upperBinId", "max_bin", "bin_upper")),
        name="upper_bin",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    width = coerce_optional_int(
        _first_present(row, ("width", "bin_width", "position_width")),
        name="width",
        minimum=1,
        maximum=MAX_BIN_WIDTH,
    )
    if lower_bin is not None and upper_bin is None and width is not None:
        upper_bin = lower_bin + width - 1

    active_bin = coerce_optional_int(
        _first_present(row, ("active_bin", "active_bin_id", "active_id", "activeId")),
        name="active_bin",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    start_bin = coerce_optional_int(
        _first_present(row, ("start_bin", "start_bin_id", "startBinId")),
        name="start_bin",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    end_bin = coerce_optional_int(
        _first_present(row, ("end_bin", "end_bin_id", "endBinId")),
        name="end_bin",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )

    amount_x = coerce_int(_first_present(row, ("amount_x", "amountX", "x_amount")) or 0, name="amount_x", minimum=0)
    amount_y = coerce_int(_first_present(row, ("amount_y", "amountY", "y_amount")) or 0, name="amount_y", minimum=0)

    amounts_value = _first_present(row, ("amounts", "amounts_x_y", "token_amounts"))
    if amounts_value is not None and amount_x == 0 and amount_y == 0:
        if isinstance(amounts_value, Mapping):
            amount_x = coerce_int(
                amounts_value.get("x", amounts_value.get("amount_x", 0)) or 0,
                name="amount_x",
                minimum=0,
            )
            amount_y = coerce_int(
                amounts_value.get("y", amounts_value.get("amount_y", 0)) or 0,
                name="amount_y",
                minimum=0,
            )
        else:
            pair = _as_sequence(amounts_value)
            if len(pair) < 2:
                raise EventParseError("amounts doit contenir [x, y]")
            amount_x = coerce_int(pair[0], name="amount_x", minimum=0)
            amount_y = coerce_int(pair[1], name="amount_y", minimum=0)

    amount_in = coerce_int(
        _first_present(row, ("amount_in", "amountIn", "in_amount", "input_amount")) or 0,
        name="amount_in",
        minimum=0,
    )
    amount_left = coerce_int(
        _first_present(row, ("amount_left", "amountLeft", "left_amount")) or 0,
        name="amount_left",
        minimum=0,
    )
    if event_type == "swap" and amount_left > 0 and amount_in > amount_left:
        amount_in -= amount_left
    amount_out = coerce_int(
        _first_present(row, ("amount_out", "amountOut", "out_amount", "output_amount")) or 0,
        name="amount_out",
        minimum=0,
    )
    swap_for_y = coerce_bool(
        _first_present(row, ("swap_for_y", "swapForY", "for_y", "direction")),
        name="swap_for_y",
    )
    if event_type == "swap" and swap_for_y is None:
        raise EventParseError("swap_for_y manquant pour un swap")
    if event_type == "swap" and amount_in == 0:
        if amount_x or amount_y:
            if swap_for_y is True:
                amount_in, amount_out = amount_x or amount_in, amount_y or amount_out
            elif swap_for_y is False:
                amount_in, amount_out = amount_y or amount_in, amount_x or amount_out

    protocol_fee = coerce_int(
        _first_present(row, ("protocol_fee", "protocolFee", "protocol_fee_amount")) or 0,
        name="protocol_fee",
        minimum=0,
    )
    host_fee = coerce_int(
        _first_present(row, ("host_fee", "hostFee", "host_fee_amount")) or 0,
        name="host_fee",
        minimum=0,
    )
    limit_order_fee = coerce_int(
        _first_present(row, ("limit_order_fee", "limitOrderFee", "limit_order_fee_amount")) or 0,
        name="limit_order_fee",
        minimum=0,
    )
    fee_value = _first_present(row, ("fee", "total_fee", "swap_fee", "fee_amount"))
    if fee_value is None:
        mm_fee = coerce_int(_first_present(row, ("mm_fee", "lp_fee")) or 0, name="mm_fee", minimum=0)
        fee = mm_fee + protocol_fee + host_fee + limit_order_fee
    else:
        fee = coerce_int(fee_value, name="fee", minimum=0)

    fee_x = coerce_int(
        _first_present(row, ("fee_x", "feeX", "fee_x_amount")) or 0, name="fee_x", minimum=0
    )
    fee_y = coerce_int(
        _first_present(row, ("fee_y", "feeY", "fee_y_amount")) or 0, name="fee_y", minimum=0
    )
    if event_type == "claim_fee" and fee_x == 0 and fee_y == 0:
        fee_x, fee_y = amount_x, amount_y

    fee_rate_value = _first_present(row, ("fee_rate", "fee_rate_1e9", "feeRate"))
    fee_rate = (
        coerce_int(fee_rate_value, name="fee_rate", minimum=0) if fee_rate_value is not None else 0
    )
    if fee_rate == 0:
        bps_value = _first_present(row, ("fee_rate_bps", "fee_bps"))
        if bps_value is not None and not isinstance(bps_value, (bytes, bytearray)):
            bps = coerce_int(bps_value, name="fee_rate_bps", minimum=0)
            if 0 < bps <= BASIS_POINT_MAX:
                fee_rate = bps * (1_000_000_000 // BASIS_POINT_MAX)

    fee_on_input = coerce_bool(
        _first_present(row, ("fee_on_input", "fees_on_input", "feeOnInput")),
        name="fee_on_input",
    )
    if fee_on_input is None:
        collect_mode = _first_present(row, ("collect_fee_mode", "collectFeeMode"))
        if collect_mode is not None:
            fee_on_input = coerce_int(collect_mode, name="collect_fee_mode", minimum=0) == 0

    shares = coerce_int(
        _first_present(row, ("shares", "liquidity", "share_amount", "liquidity_delta", "liquidity_supply"))
        or 0,
        name="shares",
        minimum=0,
    )

    bin_amounts_value = _first_present(
        row, ("bin_amounts", "binAmounts", "bin_deltas", "bin_liquidity_dist", "liquidity_dist")
    )
    bin_amounts = _parse_bin_amounts(bin_amounts_value, lower_bin=lower_bin, upper_bin=upper_bin)

    bin_shares_value = _first_present(
        row, ("bin_shares", "binShares", "shares_per_bin")
    )
    bin_shares = _parse_bin_shares(
        bin_shares_value, lower_bin=lower_bin, upper_bin=upper_bin
    )
    removal_value = _first_present(
        row, ("bin_liquidity_removal", "bin_liquidity_removal_bps")
    )
    if removal_value is not None:
        removal_shares, removal_bps = _parse_bin_removal(
            removal_value, lower_bin=lower_bin, upper_bin=upper_bin
        )
        if removal_shares:
            bin_shares = tuple(sorted({**dict(bin_shares), **dict(removal_shares)}.items()))
        bin_remove_bps = removal_bps
    else:
        bin_remove_bps = _parse_bin_remove_bps(
            _first_present(row, ("bin_remove_bps", "remove_bps_per_bin")),
            lower_bin=lower_bin,
            upper_bin=upper_bin,
        )

    remove_bps = coerce_int(
        _first_present(row, ("remove_bps", "bps")) or 0,
        name="remove_bps",
        minimum=0,
        maximum=BASIS_POINT_MAX,
    )
    range_from = coerce_optional_int(
        _first_present(row, ("from_bin_id", "fromBinId", "from_bin")),
        name="from_bin_id",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    range_to = coerce_optional_int(
        _first_present(row, ("to_bin_id", "toBinId", "to_bin")),
        name="to_bin_id",
        minimum=MIN_BIN_ID,
        maximum=MAX_BIN_ID,
    )
    range_bps = coerce_int(
        _first_present(row, ("bps_to_remove", "range_bps_to_remove")) or 0,
        name="bps_to_remove",
        minimum=0,
        maximum=BASIS_POINT_MAX,
    )
    if range_from is not None and range_to is not None and range_bps > 0:
        if range_from > range_to:
            raise EventParseError("from_bin_id > to_bin_id")
        bin_remove_bps = tuple(
            (bin_id, range_bps) for bin_id in range(range_from, range_to + 1)
        )
        remove_bps = 0

    shape = str(
        _first_present(row, ("shape", "strategy", "distribution", "liquidity_shape")) or "spot"
    ).lower()
    if shape not in SHAPES:
        raise EventParseError(f"forme inconnue: {shape!r}")

    return Event(
        timestamp=timestamp,
        type=event_type,
        pool=pool,
        signature=signature,
        slot=slot,
        tx_index=tx_index,
        ix_path=ix_path,
        position=position,
        owner=owner,
        lower_bin=lower_bin,
        upper_bin=upper_bin,
        active_bin=active_bin,
        amount_x=amount_x,
        amount_y=amount_y,
        shares=shares,
        amount_in=amount_in,
        amount_out=amount_out,
        swap_for_y=swap_for_y,
        fee=fee,
        protocol_fee=protocol_fee,
        host_fee=host_fee,
        limit_order_fee=limit_order_fee,
        fee_x=fee_x,
        fee_y=fee_y,
        fee_rate=fee_rate,
        fee_on_input=fee_on_input,
        start_bin=start_bin,
        end_bin=end_bin,
        bin_amounts=bin_amounts,
        bin_shares=bin_shares,
        bin_remove_bps=bin_remove_bps,
        remove_bps=remove_bps,
        shape=shape,
        source=str(row.get("source", "") or ""),
        raw=dict(row),
    )


def _parse_bin_amounts(
    value: Any, *, lower_bin: int | None, upper_bin: int | None
) -> tuple[tuple[int, int, int], ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        value = _json_loads(value)
    merged: dict[int, list[int]] = {}

    def add(bin_id: Any, dx: Any, dy: Any) -> None:
        bid = coerce_int(bin_id, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        x = coerce_int(dx, name="bin_amount_x", minimum=0)
        y = coerce_int(dy, name="bin_amount_y", minimum=0)
        slot = merged.setdefault(bid, [0, 0])
        slot[0] += x
        slot[1] += y

    if isinstance(value, Mapping):
        for key, entry in value.items():
            if isinstance(entry, Mapping):
                if "weight" in entry and not any(
                    name in entry for name in ("amount_x", "amount_y", "x", "y", "dx", "dy")
                ):
                    raise EventParseError(
                        "bin_liquidity_dist contient des poids (weight): le decodeur doit "
                        "les convertir en montants absolus bin_amounts"
                    )
                add(
                    key,
                    entry.get("amount_x", entry.get("x", entry.get("dx", 0))) or 0,
                    entry.get("amount_y", entry.get("y", entry.get("dy", 0))) or 0,
                )
            elif isinstance(entry, (list, tuple)):
                if len(entry) < 2:
                    raise EventParseError("bin_amounts: paire [x, y] attendue")
                add(key, entry[0], entry[1])
            else:
                raise EventParseError("bin_amounts: valeur de bin invalide")
    else:
        items = _as_sequence(value)
        for item in items:
            if isinstance(item, Mapping):
                if "weight" in item and not any(
                    name in item for name in ("amount_x", "amount_y", "x", "y", "dx", "dy")
                ):
                    raise EventParseError(
                        "bin_liquidity_dist contient des poids (weight): le decodeur doit "
                        "les convertir en montants absolus bin_amounts"
                    )
                bin_id = _first_present(item, ("bin_id", "binId", "bin", "id"))
                add(
                    bin_id,
                    _first_present(item, ("amount_x", "x", "dx")) or 0,
                    _first_present(item, ("amount_y", "y", "dy")) or 0,
                )
            elif isinstance(item, (list, tuple)):
                if len(item) >= 3:
                    add(item[0], item[1], item[2])
                elif len(item) == 2 and isinstance(item[1], (list, tuple)) and len(item[1]) >= 2:
                    add(item[0], item[1][0], item[1][1])
                else:
                    raise EventParseError("bin_amounts: entree invalide")
            else:
                raise EventParseError("bin_amounts: entree invalide")
    return tuple((bid, merged[bid][0], merged[bid][1]) for bid in sorted(merged))


def _parse_bin_shares(
    value: Any, *, lower_bin: int | None, upper_bin: int | None
) -> tuple[tuple[int, int], ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        value = _json_loads(value)
    merged: dict[int, int] = {}

    def add(bin_id: Any, shares: Any) -> None:
        bid = coerce_int(bin_id, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        amount = coerce_int(shares, name="bin_shares", minimum=0)
        merged[bid] = merged.get(bid, 0) + amount

    if isinstance(value, Mapping):
        for key, entry in value.items():
            if isinstance(entry, Mapping):
                add(key, _first_present(entry, ("shares", "liquidity", "amount", "value")) or 0)
            else:
                add(key, entry)
    else:
        items = _as_sequence(value)
        if (
            lower_bin is not None
            and upper_bin is not None
            and len(items) == upper_bin - lower_bin + 1
            and all(not isinstance(item, (Mapping, list, tuple)) for item in items)
        ):
            for offset, item in enumerate(items):
                add(lower_bin + offset, item)
        else:
            for item in items:
                if isinstance(item, Mapping):
                    bin_id = _first_present(item, ("bin_id", "binId", "bin", "id"))
                    add(
                        bin_id,
                        _first_present(item, ("shares", "liquidity", "amount", "value")) or 0,
                    )
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    add(item[0], item[1])
                else:
                    raise EventParseError("bin_shares: entree invalide")
    return tuple((bid, merged[bid]) for bid in sorted(merged))


def _parse_bin_removal(
    value: Any, *, lower_bin: int | None, upper_bin: int | None
) -> tuple[tuple[tuple[int, int], ...], tuple[tuple[int, int], ...]]:
    """Separe ``{bin_id, bps_to_remove}`` des parts absolues."""
    if value is None or value == "":
        return (), ()
    if isinstance(value, str):
        value = _json_loads(value)
    shares: dict[int, int] = {}
    bps: dict[int, int] = {}

    def add_share(bin_id: Any, amount: Any) -> None:
        bid = coerce_int(bin_id, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        shares[bid] = shares.get(bid, 0) + coerce_int(amount, name="bin_shares", minimum=0)

    def add_bps(bin_id: Any, amount: Any) -> None:
        bid = coerce_int(bin_id, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        bps[bid] = bps.get(bid, 0) + coerce_int(
            amount, name="bps_to_remove", minimum=0, maximum=BASIS_POINT_MAX
        )

    if isinstance(value, Mapping):
        for key, entry in value.items():
            if isinstance(entry, Mapping):
                bps_value = _first_present(entry, ("bps_to_remove", "bps", "remove_bps"))
                if bps_value is not None:
                    add_bps(key, bps_value)
                else:
                    add_share(key, _first_present(entry, ("shares", "liquidity", "amount")) or 0)
            else:
                add_share(key, entry)
    else:
        items = _as_sequence(value)
        if (
            lower_bin is not None
            and upper_bin is not None
            and len(items) == upper_bin - lower_bin + 1
            and all(not isinstance(item, (Mapping, list, tuple)) for item in items)
        ):
            for offset, item in enumerate(items):
                add_share(lower_bin + offset, item)
        else:
            for item in items:
                if isinstance(item, Mapping):
                    bin_id = _first_present(item, ("bin_id", "binId", "bin", "id"))
                    bps_value = _first_present(item, ("bps_to_remove", "bps", "remove_bps"))
                    if bps_value is not None:
                        add_bps(bin_id, bps_value)
                    else:
                        add_share(
                            bin_id,
                            _first_present(item, ("shares", "liquidity", "amount")) or 0,
                        )
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    add_share(item[0], item[1])
                else:
                    raise EventParseError("bin_liquidity_removal: entree invalide")
    return (
        tuple((bid, shares[bid]) for bid in sorted(shares)),
        tuple((bid, bps[bid]) for bid in sorted(bps)),
    )


def _parse_bin_remove_bps(
    value: Any, *, lower_bin: int | None, upper_bin: int | None
) -> tuple[tuple[int, int], ...]:
    if value is None or value == "":
        return ()
    if isinstance(value, str):
        value = _json_loads(value)
    result: dict[int, int] = {}

    def add(bin_id: Any, bps: Any) -> None:
        bid = coerce_int(bin_id, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        result[bid] = result.get(bid, 0) + coerce_int(
            bps, name="bps_to_remove", minimum=0, maximum=BASIS_POINT_MAX
        )

    if isinstance(value, Mapping):
        for key, entry in value.items():
            add(key, entry.get("bps", entry.get("bps_to_remove", 0)) if isinstance(entry, Mapping) else entry)
    else:
        items = _as_sequence(value)
        if (
            lower_bin is not None
            and upper_bin is not None
            and len(items) == upper_bin - lower_bin + 1
            and all(not isinstance(item, (Mapping, list, tuple)) for item in items)
        ):
            for offset, item in enumerate(items):
                add(lower_bin + offset, item)
        else:
            for item in items:
                if isinstance(item, Mapping):
                    bin_id = _first_present(item, ("bin_id", "binId", "bin", "id"))
                    add(bin_id, _first_present(item, ("bps", "bps_to_remove", "remove_bps")) or 0)
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    add(item[0], item[1])
                else:
                    raise EventParseError("bin_remove_bps: entree invalide")
    return tuple((bid, result[bid]) for bid in sorted(result))


def event_dedup_key(event: Event) -> tuple[Any, ...]:
    return (
        event.signature,
        event.ix_path,
        event.type,
        event.timestamp,
        event.position,
        event.amount_in,
        event.amount_out,
        event.amount_x,
        event.amount_y,
        event.fee,
        event.protocol_fee,
        event.host_fee,
        event.fee_x,
        event.fee_y,
        event.lower_bin,
        event.upper_bin,
        event.start_bin,
        event.end_bin,
        event.bin_amounts,
        event.bin_shares,
        event.bin_remove_bps,
    )


def dedupe_events(
    events: Iterable[Event], *, warnings: DiagnosticCollector | None = None
) -> list[Event]:
    """Supprime les doublons exacts (meme signature et meme instruction)."""
    seen: set[tuple[Any, ...]] = set()
    result: list[Event] = []
    for event in events:
        if not event.signature:
            result.append(event)
            continue
        key = event_dedup_key(event)
        if key in seen:
            if warnings is not None:
                warnings.add(
                    "duplicate_event",
                    f"{event.type} {event.signature} ix_path={event.ix_path}",
                    timestamp=event.timestamp,
                )
            continue
        seen.add(key)
        result.append(event)
    return result


def sort_events(events: Iterable[Event]) -> list[Event]:
    """Tri exact : timestamp, slot, tx_index, ix_path, signature."""
    return sorted(
        events,
        key=lambda e: (
            e.timestamp,
            e.slot,
            e.tx_index,
            e.ix_path,
            e.signature,
            e.type,
        ),
    )


def prepare_events(
    events: Iterable[Event],
    *,
    pool: str | None = None,
    dedupe: bool = True,
    warnings: DiagnosticCollector | None = None,
) -> list[Event]:
    selected: list[Event] = []
    for event in events:
        if pool is not None and event.pool != pool:
            if warnings is not None:
                warnings.add(
                    "other_pool_event",
                    f"{event.type} pool={event.pool}",
                    timestamp=event.timestamp,
                )
            continue
        selected.append(event)
    if dedupe:
        selected = dedupe_events(selected, warnings=warnings)
    return sort_events(selected)


# ---------------------------------------------------------------------------
# Snapshot initial
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class BinSnapshot:
    """Etat d'un bin dans le snapshot initial (unites brutes, supply Q64.64)."""

    amount_x: int = 0
    amount_y: int = 0
    supply: int = 0

    def __post_init__(self) -> None:
        if self.amount_x < 0 or self.amount_y < 0 or self.supply < 0:
            raise InitialStateError("montants/supply negatifs dans le snapshot")
        if self.amount_x > U64_MAX or self.amount_y > U64_MAX:
            raise InitialStateError("montant de bin > u64")
        if self.supply > U128_MAX:
            raise InitialStateError("supply de bin > u128")


@dataclass(frozen=True, slots=True)
class InitialPoolState:
    """Snapshot d'un pool DLMM avant application des evenements."""

    pool: str
    bin_step: int
    active_bin: int
    bins: Mapping[int, BinSnapshot]
    timestamp: int = 0
    reserve_x: int | None = None
    reserve_y: int | None = None
    token_x_decimals: int = 9
    token_y_decimals: int = 9
    token_x_mint: str | None = None
    token_y_mint: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.pool:
            raise InitialStateError("pool manquant")
        if not isinstance(self.timestamp, int) or isinstance(self.timestamp, bool):
            raise InitialStateError("timestamp doit etre un entier en millisecondes")
        if not 0 < self.bin_step <= 400:
            raise InitialStateError(f"bin_step hors bornes: {self.bin_step}")
        if not MIN_BIN_ID <= self.active_bin <= MAX_BIN_ID:
            raise InitialStateError(f"active_bin hors bornes: {self.active_bin}")
        if self.reserve_x is not None and self.reserve_x < 0:
            raise InitialStateError("reserve_x negatif")
        if self.reserve_y is not None and self.reserve_y < 0:
            raise InitialStateError("reserve_y negatif")
        if self.reserve_x is not None and self.reserve_x > U64_MAX:
            raise InitialStateError("reserve_x > u64")
        if self.reserve_y is not None and self.reserve_y > U64_MAX:
            raise InitialStateError("reserve_y > u64")
        for bin_id, snapshot in self.bins.items():
            if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
                raise InitialStateError(f"bin_id hors bornes: {bin_id}")
            if not isinstance(snapshot, BinSnapshot):
                raise InitialStateError(f"snapshot de bin invalide pour {bin_id}")


def _parse_bin_snapshot(value: Any) -> BinSnapshot:
    if isinstance(value, BinSnapshot):
        return value
    if isinstance(value, Mapping):
        amount_x = value.get("amount_x", value.get("amountX", value.get("x", 0))) or 0
        amount_y = value.get("amount_y", value.get("amountY", value.get("y", 0))) or 0
        supply = (
            value.get("supply", value.get("liquidity_supply", value.get("liquidity", 0))) or 0
        )
        return BinSnapshot(
            coerce_int(amount_x, name="amount_x", minimum=0),
            coerce_int(amount_y, name="amount_y", minimum=0),
            coerce_int(supply, name="supply", minimum=0),
        )
    if isinstance(value, (list, tuple)):
        if len(value) < 2:
            raise InitialStateError("un bin doit etre [amount_x, amount_y, supply]")
        return BinSnapshot(
            coerce_int(value[0], name="amount_x", minimum=0),
            coerce_int(value[1], name="amount_y", minimum=0),
            coerce_int(value[2], name="supply", minimum=0) if len(value) > 2 else 0,
        )
    raise InitialStateError(f"snapshot de bin invalide: {value!r}")


def load_initial_state(
    source: str | Path | Mapping[str, Any],
    *,
    pool: str | None = None,
    bin_step: int | None = None,
    active_bin: int | None = None,
    timestamp: int | str | datetime | None = None,
    reserve_x: int | None = None,
    reserve_y: int | None = None,
) -> InitialPoolState:
    """Charge un snapshot initial JSON.

    Deux formats sont acceptes :

    1. riche : ``{"pool": ..., "bin_step": ..., "active_bin": ..., "bins": {...}}`` ;
    2. historique : ``{"-4970": [amount_x, amount_y, supply], ...}`` (comme
       ``runs/gta6_bins.json``). Les metadonnees doivent alors etre fournies
       explicitement via les arguments.
    """
    if isinstance(source, Mapping):
        data = dict(source)
    else:
        path = Path(source)
        if not path.exists():
            raise InitialStateError(f"snapshot introuvable: {path}")
        try:
            if path.suffix == ".gz":
                with gzip.open(path, "rt", encoding="utf-8") as handle:
                    data = json.load(handle)
            else:
                with path.open("r", encoding="utf-8") as handle:
                    data = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            raise InitialStateError(f"snapshot illisible: {path}: {exc}") from exc
        if not isinstance(data, Mapping):
            raise InitialStateError("le snapshot doit etre un objet JSON")

    if "bins" in data:
        raw_bins = data.get("bins")
        metadata = data
    else:
        raw_bins = data
        metadata = {}

    pool_value = pool or metadata.get("pool") or metadata.get("lb_pair")
    if not pool_value:
        raise InitialStateError("pool manquant: fournir --pool ou le champ 'pool'")
    bin_step_value = bin_step if bin_step is not None else metadata.get("bin_step")
    if bin_step_value is None:
        raise InitialStateError("bin_step manquant: fournir --bin-step ou le champ 'bin_step'")
    active_value = (
        active_bin
        if active_bin is not None
        else metadata.get("active_bin", metadata.get("active_bin_id", metadata.get("active_id")))
    )
    if active_value is None:
        raise InitialStateError(
            "active_bin manquant: fournir --active-bin ou le champ 'active_bin'"
        )

    timestamp_value = timestamp if timestamp is not None else metadata.get("timestamp", 0)
    if timestamp_value is None:
        timestamp_value = 0
    timestamp_ms = to_ms(timestamp_value, name="timestamp") if timestamp_value != 0 else 0
    validate_epoch_ms(timestamp_ms, name="timestamp")

    reserve_x_value = reserve_x if reserve_x is not None else metadata.get("reserve_x")
    reserve_y_value = reserve_y if reserve_y is not None else metadata.get("reserve_y")

    bins: dict[int, BinSnapshot] = {}
    if isinstance(raw_bins, Mapping):
        items = raw_bins.items()
    elif isinstance(raw_bins, list):
        converted: list[tuple[Any, Any]] = []
        for item in raw_bins:
            if not isinstance(item, Mapping):
                raise InitialStateError("un element de 'bins' doit etre un objet")
            bin_id = _first_present(item, ("bin_id", "binId", "bin", "id"))
            converted.append((bin_id, item))
        items = converted
    else:
        raise InitialStateError("'bins' doit etre un objet ou une liste")

    for key, value in items:
        bin_id = coerce_int(key, name="bin_id", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID)
        bins[bin_id] = _parse_bin_snapshot(value)

    known = {
        "pool",
        "lb_pair",
        "bin_step",
        "active_bin",
        "active_bin_id",
        "active_id",
        "timestamp",
        "reserve_x",
        "reserve_y",
        "bins",
        "token_x_decimals",
        "token_y_decimals",
        "token_x_mint",
        "token_y_mint",
    }
    extra = {key: value for key, value in metadata.items() if key not in known}

    return InitialPoolState(
        pool=coerce_str(pool_value, name="pool"),
        bin_step=coerce_int(bin_step_value, name="bin_step", minimum=1, maximum=400),
        active_bin=coerce_int(
            active_value, name="active_bin", minimum=MIN_BIN_ID, maximum=MAX_BIN_ID
        ),
        bins=bins,
        timestamp=timestamp_ms,
        reserve_x=(
            coerce_int(reserve_x_value, name="reserve_x", minimum=0)
            if reserve_x_value is not None
            else None
        ),
        reserve_y=(
            coerce_int(reserve_y_value, name="reserve_y", minimum=0)
            if reserve_y_value is not None
            else None
        ),
        token_x_decimals=coerce_int(
            metadata.get("token_x_decimals", 9), name="token_x_decimals", minimum=0, maximum=18
        ),
        token_y_decimals=coerce_int(
            metadata.get("token_y_decimals", 9), name="token_y_decimals", minimum=0, maximum=18
        ),
        token_x_mint=(
            str(metadata["token_x_mint"]) if metadata.get("token_x_mint") is not None else None
        ),
        token_y_mint=(
            str(metadata["token_y_mint"]) if metadata.get("token_y_mint") is not None else None
        ),
        extra=extra,
    )


# ---------------------------------------------------------------------------
# Chargement des evenements
# ---------------------------------------------------------------------------


def _iter_jsonl(
    path: Path,
    *,
    limit: int | None = None,
    skip_invalid: bool = False,
    warnings: DiagnosticCollector | None = None,
) -> Iterable[Mapping[str, Any]]:
    opener = gzip.open if path.suffix == ".gz" else open
    produced = 0
    with opener(path, "rt", encoding="utf-8") as handle:  # type: ignore[operator]
        for line_number, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                if skip_invalid:
                    if warnings is not None:
                        warnings.add(
                            "invalid_json_line",
                            f"{path}:{line_number}: {exc}",
                        )
                    continue
                raise EventParseError(f"{path}:{line_number}: JSON invalide: {exc}") from exc
            if not isinstance(row, Mapping):
                if skip_invalid:
                    if warnings is not None:
                        warnings.add(
                            "invalid_json_line",
                            f"{path}:{line_number}: objet JSON attendu",
                        )
                    continue
                raise EventParseError(f"{path}:{line_number}: objet JSON attendu")
            yield row
            produced += 1
            if limit is not None and produced >= limit:
                break


def _iter_parquet(path: Path, *, limit: int | None = None) -> Iterable[Mapping[str, Any]]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - pyarrow est une dependance du projet
        raise IndexerStateError("pyarrow requis pour lire les evenements Parquet") from exc
    table = pq.read_table(path)
    for index, row in enumerate(table.to_pylist()):
        if limit is not None and index >= limit:
            break
        yield row


def load_events(
    path: str | Path,
    *,
    pool: str | None = None,
    skip_invalid: bool = True,
    warnings: DiagnosticCollector | None = None,
    limit: int | None = None,
    default_pool: str | None = None,
) -> list[Event]:
    """Charge des evenements JSONL/JSON/Parquet en :class:`Event`.

    ``skip_invalid`` conserve les lignes valides et journalise les erreurs dans
    ``warnings``. Mettre a ``False`` pour lever a la premiere ligne invalide.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise IndexerStateError(f"fichier d'evenements introuvable: {file_path}")
    lower_suffix = file_path.suffix.lower()
    if lower_suffix in {".parquet", ".pq"}:
        rows = _iter_parquet(file_path, limit=limit)
    elif lower_suffix == ".gz" and file_path.name.lower().endswith(".json.gz"):
        with gzip.open(file_path, "rt", encoding="utf-8") as handle:
            try:
                data = json.load(handle)
            except json.JSONDecodeError as exc:
                raise IndexerStateError(f"JSON illisible: {file_path}: {exc}") from exc
        if isinstance(data, Mapping) and "events" in data:
            data = data["events"]
        if not isinstance(data, list):
            raise IndexerStateError("le fichier JSON doit contenir une liste ou {'events': [...]}")
        if limit is not None:
            data = data[:limit]
        rows = data
    elif lower_suffix in {".jsonl", ".ndjson", ".gz"}:
        rows = _iter_jsonl(
            file_path,
            limit=limit,
            skip_invalid=skip_invalid,
            warnings=warnings,
        )
    elif lower_suffix == ".json":
        with file_path.open("r", encoding="utf-8") as handle:
            try:
                data = json.load(handle)
            except json.JSONDecodeError as exc:
                if skip_invalid:
                    if warnings is not None:
                        warnings.add("invalid_json_file", f"{file_path}: {exc}")
                    return []
                raise IndexerStateError(f"JSON illisible: {file_path}: {exc}") from exc
        if isinstance(data, Mapping) and "events" in data:
            data = data["events"]
        if not isinstance(data, list):
            raise IndexerStateError("le fichier JSON doit contenir une liste ou {'events': [...]}")
        if limit is not None:
            data = data[:limit]
        rows = data
    else:
        raise IndexerStateError(f"extension d'evenements non supportee: {file_path.suffix}")

    events: list[Event] = []
    for row in rows:
        try:
            event = parse_event(row, default_pool=default_pool or pool)
        except EventParseError as exc:
            if not skip_invalid:
                raise
            if warnings is not None:
                warnings.add("invalid_event", str(exc))
            continue
        if pool is not None and event.pool != pool:
            if warnings is not None:
                warnings.add(
                    "other_pool_event",
                    f"{event.type} pool={event.pool}",
                    timestamp=event.timestamp,
                )
            continue
        events.append(event)
    return events


# ---------------------------------------------------------------------------
# Etat interne
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _BinState:
    amount_x: int = 0
    amount_y: int = 0
    supply: int = 0
    tracked: int = 0
    unattributed: int = 0
    fee_x_per_share: int = 0
    fee_y_per_share: int = 0


@dataclass(slots=True)
class _PositionState:
    position: str
    pool: str
    owner: str | None
    lower_bin: int | None
    upper_bin: int | None
    opened_at: int
    shares: dict[int, int] = field(default_factory=dict)
    fee_ckpt_x: dict[int, int] = field(default_factory=dict)
    fee_ckpt_y: dict[int, int] = field(default_factory=dict)
    pending_x: int = 0
    pending_y: int = 0
    closed_at: int | None = None
    last_update: int = 0
    opened_at_estimated: bool = True


@dataclass(frozen=True, slots=True)
class AppliedEvent:
    """Resultat d'un evenement : volumes/frais par bin et lignes d'audit."""

    event: Event
    bin_volumes: Mapping[int, int]
    bin_fees: Mapping[int, int]
    volume: int
    fees: int
    protocol_fees: int
    visited_bins: tuple[int, ...]
    price_path: tuple[float, ...]
    liquidity_events: tuple[LiquidityEventRecord, ...] = ()
    affected_bins: tuple[int, ...] = ()


def mint_shares(
    bin_amount_x: int,
    bin_amount_y: int,
    bin_supply: int,
    price_q64: int,
    deposit_x: int,
    deposit_y: int,
) -> int:
    """Parts emises pour un depot, formule identique a ``dlmm/position.py``.

    ``depot_q64 = dx * prix + dy * 2**64`` ; les parts valent
    ``depot_q64 * supply / valeur_du_bin``. Un bin vide recoit ``depot_q64``
    parts (unites Q64.64 de valeur).
    """
    if deposit_x < 0 or deposit_y < 0:
        raise ReconstructionError("depot negatif")
    deposit_q64 = deposit_x * price_q64 + (deposit_y << SCALE_OFFSET)
    if deposit_q64 <= 0:
        return 0
    bin_q64 = bin_amount_x * price_q64 + (bin_amount_y << SCALE_OFFSET)
    if bin_supply <= 0 or bin_q64 == 0:
        return deposit_q64
    return deposit_q64 * bin_supply // bin_q64


def _allocate_proportional(total: int, weights: Sequence[int]) -> list[int]:
    """Repartit ``total`` proportionnellement, sommes exactes (plus fort reste)."""
    count = len(weights)
    if count == 0:
        return []
    if total <= 0:
        return [0] * count
    cleaned = [max(0, int(weight)) for weight in weights]
    weight_sum = sum(cleaned)
    if weight_sum <= 0:
        base = [total // count] * count
        for index in range(total - sum(base)):
            base[index] += 1
        return base
    allocated = [total * weight // weight_sum for weight in cleaned]
    remainder = total - sum(allocated)
    if remainder:
        order = sorted(
            range(count),
            key=lambda index: (-((total * cleaned[index]) % weight_sum), index),
        )
        for index in order[:remainder]:
            allocated[index] += 1
    return allocated


def _allocate_capped(total: int, weights: Sequence[int], caps: Sequence[int]) -> list[int]:
    """Comme :func:`_allocate_proportional`, avec un plafond par poste."""
    count = len(weights)
    if count == 0 or total <= 0:
        return [0] * count
    allocated = [0] * count
    remaining = total
    active = [index for index in range(count) if caps[index] > 0]
    iterations = 0
    while remaining > 0 and active:
        iterations += 1
        if iterations > 10_000:  # pragma: no cover - garde-fou
            raise ReconstructionError("allocation de frais non convergente")
        masked_weights = [max(0, weights[index]) if index in active else 0 for index in range(count)]
        proposal = _allocate_proportional(remaining, masked_weights)
        progressed = False
        for index in active:
            room = caps[index] - allocated[index]
            addition = min(proposal[index], room)
            if addition > 0:
                allocated[index] += addition
                remaining -= addition
                progressed = True
        active = [index for index in active if allocated[index] < caps[index]]
        if not progressed:
            for index in active:
                addition = min(remaining, caps[index] - allocated[index])
                allocated[index] += addition
                remaining -= addition
                if remaining <= 0:
                    break
            break
    if remaining > 0:  # pragma: no cover - les plafonds sont dimensionnes par l'appelant
        raise ReconstructionError(f"allocation impossible: reste {remaining}")
    return allocated


# ---------------------------------------------------------------------------
# Moteur de reconstruction
# ---------------------------------------------------------------------------


class StateEngine:
    """Maintient l'etat d'un pool DLMM a partir des evenements.

    Le moteur est concu pour un seul pool. Les methodes ``apply_*`` sont
    deterministes et ne dependent que de l'etat courant et de l'evenement.
    Les evenements doivent etre appliques dans l'ordre
    ``(timestamp, slot, tx_index, ix_path)`` ; ``ReconstructionRunner`` le fait.
    """

    def __init__(
        self,
        initial: InitialPoolState,
        *,
        out_policy: str = "state",
        apply_limit_orders: bool = False,
        autoremove_on_close: bool = True,
        strict: bool = False,
        max_warning_examples: int = DEFAULT_WARNING_EXAMPLES,
    ) -> None:
        if out_policy not in {"state", "event"}:
            raise ValueError("out_policy doit valoir 'state' ou 'event'")
        self.initial = initial
        self.pool = initial.pool
        self.bin_step = initial.bin_step
        self.active_bin = initial.active_bin
        self.out_policy = out_policy
        self.apply_limit_orders = apply_limit_orders
        self.autoremove_on_close = autoremove_on_close
        self.strict = strict

        self.bins: dict[int, _BinState] = {}
        self._ids: list[int] = []
        self._prices: dict[int, int] = {}
        self._bins_x_total = 0
        self._bins_y_total = 0

        for bin_id, snapshot in sorted(initial.bins.items()):
            if snapshot.amount_x == 0 and snapshot.amount_y == 0 and snapshot.supply == 0:
                continue
            bin_state = _BinState(
                amount_x=snapshot.amount_x,
                amount_y=snapshot.amount_y,
                supply=snapshot.supply,
                unattributed=snapshot.supply,
            )
            self.bins[bin_id] = bin_state
            self._ids.append(bin_id)
            self._bins_x_total += snapshot.amount_x
            self._bins_y_total += snapshot.amount_y

        try:
            self.price_q64(initial.active_bin)
        except ReconstructionError as exc:
            raise InitialStateError(
                f"active_bin={initial.active_bin} non representable pour bin_step="
                f"{initial.bin_step}"
            ) from exc
        for bin_id in self._ids:
            try:
                self.price_q64(bin_id)
            except ReconstructionError as exc:
                raise InitialStateError(
                    f"bin {bin_id} non representable pour bin_step={initial.bin_step}"
                ) from exc

        self.positions: dict[str, _PositionState] = {}
        self.unclaimed_lp_fee_x = 0
        self.unclaimed_lp_fee_y = 0
        self.protocol_fee_x = 0
        self.protocol_fee_y = 0
        self.claimed_lp_fee_x = 0
        self.claimed_lp_fee_y = 0
        self.host_fee_x = 0
        self.host_fee_y = 0

        self.stats: Counter[str] = Counter()
        self.warnings = DiagnosticCollector(max_warning_examples)
        self.violations = DiagnosticCollector(max_warning_examples)

        derived_x = self._bins_x_total
        derived_y = self._bins_y_total
        self.reserve_offset_x = 0
        self.reserve_offset_y = 0
        if initial.reserve_x is not None:
            if initial.reserve_x < derived_x:
                self.warnings.add(
                    "initial_reserve_below_bins",
                    f"reserve_x={initial.reserve_x} < bins_x={derived_x}; bins prioritaires",
                )
            else:
                self.reserve_offset_x = initial.reserve_x - derived_x
        if initial.reserve_y is not None:
            if initial.reserve_y < derived_y:
                self.warnings.add(
                    "initial_reserve_below_bins",
                    f"reserve_y={initial.reserve_y} < bins_y={derived_y}; bins prioritaires",
                )
            else:
                self.reserve_offset_y = initial.reserve_y - derived_y

        self._event_index = 0
        self.timestamp = initial.timestamp
        self._dust_warned: set[int] = set()
        if not self.bins:
            self.warnings.add("empty_initial_state", "aucun bin dans le snapshot initial")
        if any(bin_state.supply == 0 and (bin_state.amount_x or bin_state.amount_y)
               for bin_state in self.bins.values()):
            self.warnings.add(
                "initial_amounts_without_supply",
                "des bins ont des montants mais supply=0; frais non attribuables",
            )
        if any(0 < bin_state.supply < (1 << SCALE_OFFSET)
               for bin_state in self.bins.values()):
            self.warnings.add(
                "supply_below_q64",
                "au moins un bin a 0 < supply < 2**64 : les frais de swap seront "
                "rediriges vers le protocole (supply>>64 == 0)",
            )

    # -- lectures ---------------------------------------------------------

    @property
    def reserve_x(self) -> int:
        return (
            self._bins_x_total
            + self.unclaimed_lp_fee_x
            + self.protocol_fee_x
            + self.reserve_offset_x
        )

    @property
    def reserve_y(self) -> int:
        return (
            self._bins_y_total
            + self.unclaimed_lp_fee_y
            + self.protocol_fee_y
            + self.reserve_offset_y
        )

    def price_q64(self, bin_id: int) -> int:
        cached = self._prices.get(bin_id)
        if cached is None:
            try:
                cached = price_from_id(bin_id, self.bin_step)
            except ArithmeticError as exc:
                raise ReconstructionError(
                    f"prix non representable pour bin {bin_id} (bin_step={self.bin_step})"
                ) from exc
            self._prices[bin_id] = cached
        return cached

    def _price_is_valid(self, bin_id: int) -> bool:
        if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
            return False
        if bin_id in self._prices:
            return True
        try:
            self._prices[bin_id] = price_from_id(bin_id, self.bin_step)
        except ArithmeticError:
            return False
        return True

    def _clamp_to_price_range(self, bin_id: int) -> int:
        """Borne la bin active a une plage ou le prix Q64.64 est representable."""
        if self._price_is_valid(bin_id):
            return bin_id
        if bin_id > 0:
            low, high = 0, min(bin_id, MAX_BIN_ID)
            while low < high:
                middle = (low + high + 1) // 2
                if self._price_is_valid(middle):
                    low = middle
                else:
                    high = middle - 1
            return low
        low, high = max(bin_id, MIN_BIN_ID), 0
        while low < high:
            middle = (low + high) // 2
            if self._price_is_valid(middle):
                high = middle
            else:
                low = middle + 1
        return low

    def price_float(self, bin_id: int) -> float:
        return self.price_q64(bin_id) / float(1 << SCALE_OFFSET)

    def active_price_q64(self) -> int:
        return self.price_q64(self.active_bin)

    def active_price_float(self) -> float:
        return self.price_float(self.active_bin)

    def tvl(self) -> float:
        """TVL en unites brutes de Y (prix de la bin active)."""
        return float(
            ((self.reserve_x * self.active_price_q64()) >> SCALE_OFFSET) + self.reserve_y
        )

    def live_bin_ids(self) -> list[int]:
        return [
            bin_id
            for bin_id in self._ids
            if self.bins[bin_id].amount_x
            or self.bins[bin_id].amount_y
            or self.bins[bin_id].supply
        ]

    def _to_y(self, amount: int, *, token_is_x: bool, price_q64: int) -> int:
        return mul_shr(amount, price_q64, SCALE_OFFSET, round_up=False) if token_is_x else amount

    # -- mutations --------------------------------------------------------

    def _get_bin(self, bin_id: int, *, create: bool = False) -> _BinState | None:
        existing = self.bins.get(bin_id)
        if existing is not None:
            return existing
        if not create:
            return None
        if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
            raise ReconstructionError(f"bin_id hors bornes: {bin_id}")
        bin_state = _BinState()
        self.bins[bin_id] = bin_state
        bisect.insort(self._ids, bin_id)
        return bin_state

    def _bin_delta(self, bin_state: _BinState, dx: int, dy: int) -> None:
        new_x = bin_state.amount_x + dx
        new_y = bin_state.amount_y + dy
        if new_x < 0 or new_y < 0:
            self._violate(
                "negative_bin_amount",
                f"bin amount negatif: ({new_x}, {new_y})",
                self.timestamp,
            )
            raise ReconstructionError(
                f"mise a jour negative d'un bin: ({bin_state.amount_x}+{dx}, "
                f"{bin_state.amount_y}+{dy})"
            )
        bin_state.amount_x = new_x
        bin_state.amount_y = new_y
        self._bins_x_total += dx
        self._bins_y_total += dy

    def _set_active(self, bin_id: int) -> None:
        original = bin_id
        if not MIN_BIN_ID <= bin_id <= MAX_BIN_ID:
            bin_id = min(max(bin_id, MIN_BIN_ID), MAX_BIN_ID)
            self._violate(
                "active_bin_out_of_bounds",
                f"active_bin={original} hors [{MIN_BIN_ID}, {MAX_BIN_ID}], borne a {bin_id}",
                self.timestamp,
            )
            self.stats["active_clamped"] += 1
        if not self._price_is_valid(bin_id):
            clamped = self._clamp_to_price_range(bin_id)
            self._violate(
                "active_bin_price_unrepresentable",
                f"active_bin={bin_id} non representable en Q64.64, borne a {clamped}",
                self.timestamp,
            )
            self.stats["active_price_clamped"] += 1
            bin_id = clamped
        self.active_bin = bin_id

    def _warn(self, code: str, detail: str, timestamp: int | None = None) -> None:
        self.warnings.add(code, detail, timestamp=timestamp or self.timestamp)

    def _violate(self, code: str, detail: str, timestamp: int | None = None) -> None:
        self.violations.add(code, detail, timestamp=timestamp or self.timestamp)

    def _ensure_position(
        self,
        event: Event,
        *,
        position_id: str | None = None,
        create: bool = True,
        lower_bin: int | None = None,
        upper_bin: int | None = None,
    ) -> _PositionState | None:
        pid = position_id or event.position
        if not pid:
            pid = (
                f"unknown:{event.signature or 'nosig'}:{event.timestamp}:"
                f"{event.tx_index}:{'-'.join(str(item) for item in event.ix_path)}"
            )
            self._warn("synthetic_position", f"position absente, id synthetique {pid}", event.timestamp)
            self.stats["synthetic_positions"] += 1
        existing = self.positions.get(pid)
        if existing is not None:
            if event.owner and not existing.owner:
                existing.owner = event.owner
            if lower_bin is not None:
                if existing.lower_bin is None:
                    existing.lower_bin = lower_bin
                elif existing.lower_bin != lower_bin:
                    self._warn(
                        "position_range_mismatch",
                        f"{pid}: lower {existing.lower_bin} != {lower_bin}",
                        event.timestamp,
                    )
            if upper_bin is not None:
                if existing.upper_bin is None:
                    existing.upper_bin = upper_bin
                elif existing.upper_bin != upper_bin:
                    self._warn(
                        "position_range_mismatch",
                        f"{pid}: upper {existing.upper_bin} != {upper_bin}",
                        event.timestamp,
                    )
            existing.last_update = max(existing.last_update, event.timestamp)
            return existing
        if not create:
            return None
        position = _PositionState(
            position=pid,
            pool=self.pool,
            owner=event.owner,
            lower_bin=lower_bin if lower_bin is not None else event.lower_bin,
            upper_bin=upper_bin if upper_bin is not None else event.upper_bin,
            opened_at=event.timestamp,
            last_update=event.timestamp,
            opened_at_estimated=True,
        )
        self.positions[pid] = position
        self.stats["positions_observed"] += 1
        return position

    @staticmethod
    def _position_total_shares(position: _PositionState) -> int:
        return sum(shares for shares in position.shares.values() if shares > 0)

    def _accrue_position(self, position: _PositionState) -> None:
        """Met a jour les frais en attente aux checkpoints courants."""
        for bin_id, shares in list(position.shares.items()):
            if shares <= 0:
                continue
            bin_state = self.bins.get(bin_id)
            if bin_state is None:
                continue
            scaled_share = shares >> SCALE_OFFSET
            checkpoint_x = position.fee_ckpt_x.get(bin_id, 0)
            checkpoint_y = position.fee_ckpt_y.get(bin_id, 0)
            delta_x = bin_state.fee_x_per_share - checkpoint_x
            delta_y = bin_state.fee_y_per_share - checkpoint_y
            if delta_x > 0:
                position.pending_x += (scaled_share * delta_x) >> SCALE_OFFSET
            if delta_y > 0:
                position.pending_y += (scaled_share * delta_y) >> SCALE_OFFSET
            if checkpoint_x != bin_state.fee_x_per_share:
                position.fee_ckpt_x[bin_id] = bin_state.fee_x_per_share
            if checkpoint_y != bin_state.fee_y_per_share:
                position.fee_ckpt_y[bin_id] = bin_state.fee_y_per_share

    def _retire_bin(self, bin_id: int) -> None:
        """Retire un bin sans supply ; la poussiere part au protocole."""
        bin_state = self.bins.get(bin_id)
        if bin_state is None or bin_state.supply != 0:
            return
        if bin_state.tracked != 0 or bin_state.unattributed != 0:
            self._violate(
                "supply_mismatch_on_retire",
                f"bin {bin_id}: tracked={bin_state.tracked} unattributed={bin_state.unattributed}",
                self.timestamp,
            )
            bin_state.tracked = 0
            bin_state.unattributed = 0
        if bin_state.amount_x or bin_state.amount_y:
            dust_x, dust_y = bin_state.amount_x, bin_state.amount_y
            self._bin_delta(bin_state, -dust_x, -dust_y)
            self.protocol_fee_x += dust_x
            self.protocol_fee_y += dust_y
            self.stats["dust_to_protocol_events"] += 1
            self._warn(
                "dust_to_protocol",
                f"bin {bin_id}: poussiere ({dust_x}, {dust_y}) au protocole",
                self.timestamp,
            )
        self.bins.pop(bin_id, None)
        index = bisect.bisect_left(self._ids, bin_id)
        if index < len(self._ids) and self._ids[index] == bin_id:
            del self._ids[index]

    def _burn_from_bin(
        self, position: _PositionState, bin_id: int, requested_shares: int
    ) -> tuple[int, int, int, int]:
        """Brule des parts et retourne (out_x, out_y, parts_position, non_attribue)."""
        bin_state = self.bins.get(bin_id)
        if bin_state is None or bin_state.supply <= 0 or requested_shares <= 0:
            return 0, 0, 0, 0
        max_burn = min(
            bin_state.supply,
            position.shares.get(bin_id, 0) + bin_state.unattributed,
        )
        burn = min(requested_shares, max_burn)
        if burn < requested_shares:
            self.stats["remove_burn_clamped"] += 1
            self._warn(
                "remove_burn_clamped",
                f"bin {bin_id}: demande {requested_shares}, borne a {burn} "
                f"(position + non attribue)",
                self.timestamp,
            )
        if burn <= 0:
            return 0, 0, 0, 0
        out_x = burn * bin_state.amount_x // bin_state.supply
        out_y = burn * bin_state.amount_y // bin_state.supply
        self._bin_delta(bin_state, -out_x, -out_y)
        bin_state.supply -= burn
        position_share = min(burn, position.shares.get(bin_id, 0))
        bin_state.tracked -= position_share
        position.shares[bin_id] = position.shares.get(bin_id, 0) - position_share
        if position.shares[bin_id] <= 0:
            position.shares.pop(bin_id, None)
        from_unattributed = burn - position_share
        if from_unattributed > bin_state.unattributed:
            self._violate(
                "supply_mismatch",
                f"bin {bin_id}: burn non attribue {from_unattributed} > "
                f"unattributed {bin_state.unattributed}",
                self.timestamp,
            )
            from_unattributed = bin_state.unattributed
        bin_state.unattributed -= from_unattributed
        if bin_state.tracked < 0 or bin_state.unattributed < 0:  # pragma: no cover
            self._violate(
                "negative_tracked_supply",
                f"bin {bin_id}: tracked={bin_state.tracked} unattributed={bin_state.unattributed}",
                self.timestamp,
            )
        if bin_state.supply == 0:
            self._retire_bin(bin_id)
        return out_x, out_y, position_share, from_unattributed

    def _take_fees(self, token: str, requested: int) -> int:
        """Paie des frais depuis les frais non reclames puis l'offset initial."""
        if requested <= 0:
            return 0
        if token == "x":
            available = self.unclaimed_lp_fee_x + self.reserve_offset_x
            paid = min(requested, available)
            from_tracked = min(paid, self.unclaimed_lp_fee_x)
            self.unclaimed_lp_fee_x -= from_tracked
            self.reserve_offset_x -= paid - from_tracked
            self.claimed_lp_fee_x += paid
        else:
            available = self.unclaimed_lp_fee_y + self.reserve_offset_y
            paid = min(requested, available)
            from_tracked = min(paid, self.unclaimed_lp_fee_y)
            self.unclaimed_lp_fee_y -= from_tracked
            self.reserve_offset_y -= paid - from_tracked
            self.claimed_lp_fee_y += paid
        if paid < requested:
            self.stats["claim_over_tracked"] += 1
            self._warn(
                "claim_exceeds_tracked_fees",
                f"token {token}: demande {requested}, paye {paid}",
                self.timestamp,
            )
        return paid

    # -- invariants -------------------------------------------------------

    def check_invariants(self, *, timestamp: int | None = None, full: bool = True) -> int:
        """Verifie les invariants durs et retourne le nombre de violations."""
        moment = timestamp if timestamp is not None else self.timestamp
        if self.reserve_x < 0:
            self._violate("negative_reserve_x", f"reserve_x={self.reserve_x}", moment)
        if self.reserve_y < 0:
            self._violate("negative_reserve_y", f"reserve_y={self.reserve_y}", moment)
        if self.unclaimed_lp_fee_x < 0 or self.unclaimed_lp_fee_y < 0:
            self._violate("negative_unclaimed_fees", "frais non reclames negatifs", moment)
        if self.protocol_fee_x < 0 or self.protocol_fee_y < 0:
            self._violate("negative_protocol_fees", "frais protocole negatifs", moment)
        if self.reserve_offset_x < 0 or self.reserve_offset_y < 0:
            self._violate("negative_reserve_offset", "offset initial negatif", moment)
        if not MIN_BIN_ID <= self.active_bin <= MAX_BIN_ID:
            self._violate(
                "active_bin_out_of_bounds",
                f"active_bin={self.active_bin}",
                moment,
            )
        if full:
            identity_x = (
                self._bins_x_total
                + self.unclaimed_lp_fee_x
                + self.protocol_fee_x
                + self.reserve_offset_x
            )
            identity_y = (
                self._bins_y_total
                + self.unclaimed_lp_fee_y
                + self.protocol_fee_y
                + self.reserve_offset_y
            )
            if identity_x != self.reserve_x:
                self._violate("reserve_identity", f"x: {identity_x} != {self.reserve_x}", moment)
            if identity_y != self.reserve_y:
                self._violate("reserve_identity", f"y: {identity_y} != {self.reserve_y}", moment)
            bins_x = 0
            bins_y = 0
            for bin_id, bin_state in self.bins.items():
                bins_x += bin_state.amount_x
                bins_y += bin_state.amount_y
                if bin_state.amount_x < 0 or bin_state.amount_y < 0:
                    self._violate(
                        "negative_bin_amount",
                        f"bin {bin_id}: ({bin_state.amount_x}, {bin_state.amount_y})",
                        moment,
                    )
                if bin_state.supply < 0:
                    self._violate("negative_supply", f"bin {bin_id}: {bin_state.supply}", moment)
                if bin_state.tracked + bin_state.unattributed != bin_state.supply:
                    self._violate(
                        "supply_mismatch",
                        f"bin {bin_id}: tracked={bin_state.tracked} + "
                        f"unattributed={bin_state.unattributed} != supply={bin_state.supply}",
                        moment,
                    )
                if bin_state.supply == 0 and (bin_state.amount_x or bin_state.amount_y):
                    if bin_id not in self._dust_warned:
                        self._dust_warned.add(bin_id)
                        self._warn(
                            "dust_bin_without_supply",
                            f"bin {bin_id}: montants sans supply",
                            moment,
                        )
            if bins_x != self._bins_x_total:
                self._violate(
                    "bins_total_mismatch",
                    f"somme bins x={bins_x} != total={self._bins_x_total}",
                    moment,
                )
            if bins_y != self._bins_y_total:
                self._violate(
                    "bins_total_mismatch",
                    f"somme bins y={bins_y} != total={self._bins_y_total}",
                    moment,
                )
        if self.strict and self.violations.total > 0:
            summary = ", ".join(
                f"{code}={count}" for code, count in sorted(self.violations.counts.items())
            )
            raise InvariantError(f"invariants violes: {summary}")
        return self.violations.total

    # -- application ------------------------------------------------------

    def apply(self, event: Event) -> AppliedEvent:
        if event.pool != self.pool:
            raise ReconstructionError(
                f"evenement du pool {event.pool} sur le moteur {self.pool}"
            )
        self._event_index += 1
        self.timestamp = max(self.timestamp, event.timestamp)
        self.stats["events_total"] += 1
        self.stats[f"events_{event.type}"] += 1
        handler = getattr(self, f"_apply_{event.type}", None)
        if handler is None:
            self._warn("unsupported_event", f"type {event.type}", event.timestamp)
            return self._empty_applied(event)
        return handler(event)  # type: ignore[no-any-return]

    def _empty_applied(self, event: Event) -> AppliedEvent:
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
        )

    def _apply_swap(self, event: Event) -> AppliedEvent:
        self.stats["swaps"] += 1
        gross_in = event.amount_in
        if gross_in <= 0:
            if event.amount_out > 0:
                self._warn(
                    "exact_out_unsupported",
                    "swap exact-out sans amount_in: ignore",
                    event.timestamp,
                )
                self.stats["swap_exact_out_unsupported"] += 1
            else:
                self._warn("swap_without_amount", "amount_in=0", event.timestamp)
            return self._empty_applied(event)
        if event.swap_for_y is None:
            raise ReconstructionError("swap_for_y manquant pour un swap")
        swap_for_y = bool(event.swap_for_y)
        fee_on_input = True if event.fee_on_input is None else bool(event.fee_on_input)
        fee = event.fee
        protocol_requested = max(0, event.protocol_fee)
        host_requested = max(0, event.host_fee + event.limit_order_fee)
        if fee <= 0 and event.fee_rate > 0:
            if fee_on_input:
                fee = compute_fee_from_amount(gross_in, event.fee_rate)
            # en sortie, le taux s'applique au montant brut de sortie : calcule plus bas
        if fee_on_input:
            if fee >= gross_in:
                self._warn(
                    "swap_fee_ge_input",
                    f"fee={fee} >= amount_in={gross_in}",
                    event.timestamp,
                )
                self.stats["swap_fee_ge_input"] += 1
                fee = max(0, gross_in - 1)
            net_left = gross_in - fee
        else:
            net_left = gross_in
        protocol_total = min(protocol_requested, fee)
        host_total = min(host_requested, fee - protocol_total)

        start = event.start_bin if event.start_bin is not None else self.active_bin
        if not MIN_BIN_ID <= start <= MAX_BIN_ID:
            self._warn(
                "swap_start_bin_out_of_bounds",
                f"start_bin={start} borne",
                event.timestamp,
            )
            self.stats["swap_start_bin_out_of_bounds"] += 1
            start = min(max(start, MIN_BIN_ID), MAX_BIN_ID)
        if event.start_bin is not None and event.start_bin != self.active_bin:
            self._warn(
                "swap_start_bin_mismatch",
                f"start_bin={event.start_bin} != active={self.active_bin}",
                event.timestamp,
            )
            self.stats["swap_start_bin_mismatch"] += 1
        direction = -1 if swap_for_y else 1
        end = event.end_bin
        end_valid = end is not None and (end - start) * direction >= 0
        if end is not None and not end_valid:
            self._warn(
                "swap_end_bin_wrong_direction",
                f"start={start} end={end} direction={direction}",
                event.timestamp,
            )

        entries: list[tuple[int, int, int, int]] = []  # bin, net_in, gross_out, price
        visited: list[int] = [start]
        path: list[float] = [self.price_float(start)]
        current = start
        steps = 0
        while net_left > 0 and MIN_BIN_ID <= current <= MAX_BIN_ID:
            if end_valid and (current - end) * direction > 0:  # type: ignore[operator]
                break
            bin_state = self.bins.get(current)
            capacity = 0
            if bin_state is not None:
                capacity = bin_state.amount_y if swap_for_y else bin_state.amount_x
            if capacity > 0:
                price = self.price_q64(current)
                max_in = get_amount_in(capacity, price, swap_for_y, round_up=True)
                if net_left >= max_in:
                    net_in = max_in
                    gross_out = capacity
                else:
                    net_in = net_left
                    gross_out = get_amount_out(net_in, price, swap_for_y, round_up=False)
                if gross_out <= 0 and net_in > 0:
                    # arrondi defavorable : on ne peut pas consommer ce bin
                    self._warn(
                        "swap_zero_output",
                        f"bin {current}: in={net_in} out=0",
                        event.timestamp,
                    )
                    break
                if swap_for_y:
                    self._bin_delta(bin_state, net_in, -gross_out)
                else:
                    self._bin_delta(bin_state, -gross_out, net_in)
                entries.append((current, net_in, gross_out, price))
                net_left -= net_in
            if net_left <= 0:
                break
            next_bin = self._next_liquid_bin(current, swap_for_y)
            if end_valid and next_bin is not None:
                if (next_bin - end) * direction > 0:  # type: ignore[operator]
                    next_bin = None
            if next_bin is None:
                break
            current = next_bin
            visited.append(current)
            path.append(self.price_float(current))
            steps += 1
            if steps > 100_000:  # pragma: no cover - garde-fou
                raise ReconstructionError("swap: trop de bins traverses")

        gross_out_total = sum(entry[2] for entry in entries)
        if not fee_on_input:
            if fee <= 0 and event.fee_rate > 0:
                fee = compute_fee_from_amount(gross_out_total, event.fee_rate)
            if fee > gross_out_total:
                self._warn(
                    "swap_fee_gt_output",
                    f"fee={fee} > gross_out={gross_out_total}",
                    event.timestamp,
                )
                self.stats["swap_fee_gt_output"] += 1
                fee = gross_out_total
            protocol_total = min(protocol_requested, fee)
            host_total = min(host_requested, fee - protocol_total)
            user_out = gross_out_total - fee
        else:
            user_out = gross_out_total
        if fee <= 0:
            self.stats["swap_missing_fee"] += 1
            if self.stats["swap_missing_fee"] <= 3:
                self._warn("swap_missing_fee", "fee=0 (evenement sans frais)", event.timestamp)

        if event.amount_out > 0 and user_out != event.amount_out:
            delta = event.amount_out - user_out
            self.stats["swap_out_mismatch"] += 1
            self.stats["swap_out_mismatch_abs"] += abs(delta)
            if self.stats["swap_out_mismatch"] <= 10:
                self._warn(
                    "swap_out_mismatch",
                    f"calcule={user_out} evenement={event.amount_out} delta={delta}",
                    event.timestamp,
                )
            if self.out_policy == "event" and entries:
                last_bin, net_in, old_out, price = entries[-1]
                bin_state = self.bins[last_bin]
                max_extra = bin_state.amount_y if swap_for_y else bin_state.amount_x
                lower_bound = -old_out
                if not fee_on_input:
                    lower_bound = max(lower_bound, fee - gross_out_total)
                if lower_bound > max_extra:
                    self._warn(
                        "swap_out_adjust_impossible",
                        f"delta {delta} impossible: borne basse {lower_bound} > "
                        f"capacite {max_extra}",
                        event.timestamp,
                    )
                    self.stats["swap_out_adjust_impossible"] += 1
                    applied_delta = 0
                else:
                    applied_delta = min(max(delta, lower_bound), max_extra)
                if applied_delta != delta:
                    self._warn(
                        "swap_out_adjust_clamped",
                        f"delta {delta} borne a {applied_delta} sur bin {last_bin}",
                        event.timestamp,
                    )
                    self.stats["swap_out_adjust_clamped"] += 1
                if applied_delta:
                    if swap_for_y:
                        self._bin_delta(bin_state, 0, -applied_delta)
                    else:
                        self._bin_delta(bin_state, -applied_delta, 0)
                new_out = old_out + applied_delta
                entries[-1] = (last_bin, net_in, new_out, price)
                gross_out_total += applied_delta
                user_out += applied_delta

        if net_left > 0:
            self.stats["swap_unconsumed_input"] += 1
            if self.stats["swap_unconsumed_input"] <= 10:
                self._warn(
                    "swap_unconsumed_input",
                    f"reste {net_left} apres traversal (start={start} end={end})",
                    event.timestamp,
                )

        # Active bin : le champ end_bin du decodeur fait foi.
        if entries:
            computed_active = entries[-1][0]
        else:
            computed_active = start
        if net_left > 0:
            if end_valid:
                computed_active = int(end)  # type: ignore[arg-type]
            elif entries:
                computed_active = min(
                    max(entries[-1][0] + direction, MIN_BIN_ID), MAX_BIN_ID
                )
            else:
                computed_active = start
                self.stats["swap_no_liquidity"] += 1
                self._warn(
                    "swap_no_liquidity",
                    f"aucune liquidite traversee (start={start})",
                    event.timestamp,
                )
        if end_valid:
            if entries and net_left == 0 and computed_active != end:
                self.stats["swap_end_bin_mismatch"] += 1
                if self.stats["swap_end_bin_mismatch"] <= 10:
                    self._warn(
                        "swap_end_bin_mismatch",
                        f"calcule={computed_active} evenement={end}",
                        event.timestamp,
                    )
            computed_active = int(end)  # type: ignore[arg-type]
        self._set_active(computed_active)
        if path[-1] != self.price_float(self.active_bin):
            path.append(self.price_float(self.active_bin))

        # Repartition des frais par bin.
        weights = [entry[1] if fee_on_input else entry[2] for entry in entries]
        fee_bins = _allocate_proportional(fee, weights)
        lp_total = max(0, fee - protocol_total - host_total)
        lp_bins = _allocate_capped(lp_total, weights, fee_bins)
        protocol_bins = _allocate_capped(
            protocol_total, weights, [max(0, fee_bins[i] - lp_bins[i]) for i in range(len(entries))]
        )
        host_bins = _allocate_capped(
            host_total,
            weights,
            [max(0, fee_bins[i] - lp_bins[i] - protocol_bins[i]) for i in range(len(entries))],
        )
        fee_token_is_x = swap_for_y if fee_on_input else not swap_for_y
        bin_volumes: dict[int, int] = {}
        bin_fees: dict[int, int] = {}
        protocol_fees_y = 0
        for index, (bin_id, net_in, bin_out, price) in enumerate(entries):
            bin_state = self.bins.get(bin_id)
            if bin_state is None:  # pragma: no cover - le bin vient d'etre modifie
                continue
            gross_bin = net_in + fee_bins[index] if fee_on_input else net_in
            volume_y = self._to_y(
                gross_bin, token_is_x=swap_for_y, price_q64=price
            )
            bin_volumes[bin_id] = bin_volumes.get(bin_id, 0) + volume_y
            lp_fee = lp_bins[index]
            protocol_fee = protocol_bins[index]
            host_fee = host_bins[index]
            if lp_fee > 0:
                supply = bin_state.supply >> SCALE_OFFSET
                if supply <= 0:
                    # personne ne peut reclamer : le LP fee va au protocole
                    protocol_fee += lp_fee
                    self.stats["swap_fee_to_protocol_no_supply"] += 1
                    lp_fee = 0
                else:
                    delta = (lp_fee << SCALE_OFFSET) // supply
                    if fee_token_is_x:
                        bin_state.fee_x_per_share += delta
                        self.unclaimed_lp_fee_x += lp_fee
                    else:
                        bin_state.fee_y_per_share += delta
                        self.unclaimed_lp_fee_y += lp_fee
            if protocol_fee > 0:
                if fee_token_is_x:
                    self.protocol_fee_x += protocol_fee
                else:
                    self.protocol_fee_y += protocol_fee
            if host_fee > 0:
                if fee_token_is_x:
                    self.host_fee_x += host_fee
                else:
                    self.host_fee_y += host_fee
            protocol_fees_y += self._to_y(
                protocol_fee, token_is_x=fee_token_is_x, price_q64=price
            )
            fee_y = self._to_y(lp_fee, token_is_x=fee_token_is_x, price_q64=price)
            if fee_y:
                bin_fees[bin_id] = bin_fees.get(bin_id, 0) + fee_y
            self.stats["swap_bins_crossed"] += 1
            self.stats["swap_volume_y"] += volume_y
            self.stats["swap_lp_fees_y"] += fee_y
            self.stats["swap_protocol_fees_y"] += self._to_y(
                protocol_fee, token_is_x=fee_token_is_x, price_q64=price
            )
            self.stats["swap_host_fees_y"] += self._to_y(
                host_fee, token_is_x=fee_token_is_x, price_q64=price
            )

        volume_total = sum(bin_volumes.values())
        fees_total = sum(bin_fees.values())
        if entries:
            self.stats["swap_amount_in"] += gross_in
            self.stats["swap_amount_out"] += user_out
        return AppliedEvent(
            event=event,
            bin_volumes=bin_volumes,
            bin_fees=bin_fees,
            volume=volume_total,
            fees=fees_total,
            protocol_fees=protocol_fees_y,
            visited_bins=tuple(visited),
            price_path=tuple(path),
            liquidity_events=(),
        )

    def _next_liquid_bin(self, active: int, swap_for_y: bool) -> int | None:
        ids = self._ids
        if swap_for_y:
            index = bisect.bisect_left(ids, active) - 1
            step = -1
        else:
            index = bisect.bisect_right(ids, active)
            step = 1
        while 0 <= index < len(ids):
            bin_id = ids[index]
            bin_state = self.bins[bin_id]
            if (bin_state.amount_y if swap_for_y else bin_state.amount_x) > 0:
                return bin_id
            index += step
        return None

    def _core_add_distribution(
        self,
        lower: int,
        upper: int,
        amount_x: int,
        amount_y: int,
        shape: str,
    ) -> tuple[int, int, list[tuple[int, int, int, int]]]:
        """Repartition Spot/Curve/BidAsk via le moteur coeur (ajout sans deltas)."""
        width = upper - lower + 1
        if not 1 <= width <= MAX_BIN_WIDTH:
            raise ReconstructionError(f"largeur {width} hors [1, {MAX_BIN_WIDTH}]")
        params = PoolParams(bin_step=self.bin_step, base_factor=0)
        temp = LbPool(params, active_id=self.active_bin, now=0)
        original: dict[int, tuple[int, int]] = {}
        for bin_id in range(lower, upper + 1):
            source = self.bins.get(bin_id)
            target = temp.bin(bin_id)
            if source is not None:
                target.amount_x = source.amount_x
                target.amount_y = source.amount_y
                target.liquidity_supply = source.supply
                target.fee_x_per_share = source.fee_x_per_share
                target.fee_y_per_share = source.fee_y_per_share
                original[bin_id] = (source.amount_x, source.amount_y)
            else:
                original[bin_id] = (0, 0)
        position = Position.open(lower, width)
        used_x, used_y = position.deposit(temp, amount_x, amount_y, shape)
        deltas: list[tuple[int, int, int, int]] = []
        for index, bin_id in enumerate(range(lower, upper + 1)):
            target = temp.bins[bin_id]
            dx = target.amount_x - original[bin_id][0]
            dy = target.amount_y - original[bin_id][1]
            shares = position.shares[index]
            if dx or dy or shares:
                deltas.append((bin_id, dx, dy, shares))
        return used_x, used_y, deltas

    def _apply_add_liquidity(self, event: Event) -> AppliedEvent:
        return self._add_liquidity(event, record_type="add_liquidity", synthetic_id=None)

    def _add_liquidity(
        self,
        event: Event,
        *,
        record_type: str,
        synthetic_id: str | None,
    ) -> AppliedEvent:
        self.stats["add_events"] += 1
        position = self._ensure_position(
            event,
            position_id=synthetic_id,
            create=True,
            lower_bin=event.lower_bin,
            upper_bin=event.upper_bin,
        )
        if position is None:  # pragma: no cover - create=True
            return self._empty_applied(event)
        self._accrue_position(position)
        lower = event.lower_bin if event.lower_bin is not None else position.lower_bin
        upper = event.upper_bin if event.upper_bin is not None else position.upper_bin
        if event.bin_amounts:
            if lower is None:
                lower = min(entry[0] for entry in event.bin_amounts)
            if upper is None:
                upper = max(entry[0] for entry in event.bin_amounts)
            if position.lower_bin is None:
                position.lower_bin = lower
            if position.upper_bin is None:
                position.upper_bin = upper
            shares_map = dict(event.bin_shares)
            total_x = total_y = total_shares = 0
            affected: set[int] = set()
            for bin_id, dx, dy in event.bin_amounts:
                affected.add(bin_id)
                bin_state = self._get_bin(bin_id, create=True)
                if bin_state is None:  # pragma: no cover
                    continue
                minted = mint_shares(
                    bin_state.amount_x,
                    bin_state.amount_y,
                    bin_state.supply,
                    self.price_q64(bin_id),
                    dx,
                    dy,
                )
                shares = shares_map.get(bin_id, minted)
                if shares <= 0 and (dx or dy):
                    self.stats["add_zero_shares"] += 1
                    self._warn(
                        "add_zero_shares",
                        f"bin {bin_id}: depot ({dx}, {dy}) sans part",
                        event.timestamp,
                    )
                self._bin_delta(bin_state, dx, dy)
                if shares > 0:
                    bin_state.supply += shares
                    bin_state.tracked += shares
                    position.shares[bin_id] = position.shares.get(bin_id, 0) + shares
                    total_shares += shares
                position.fee_ckpt_x[bin_id] = bin_state.fee_x_per_share
                position.fee_ckpt_y[bin_id] = bin_state.fee_y_per_share
                total_x += dx
                total_y += dy
                self.stats["add_bin_entries"] += 1
            if event.bin_shares:
                missing = set(shares_map) - {entry[0] for entry in event.bin_amounts}
                if missing:
                    self._warn(
                        "bin_shares_without_amounts",
                        f"parts sans montants pour bins {sorted(missing)}",
                        event.timestamp,
                    )
            self._check_total_shares(event, total_shares)
            if event.active_bin is not None:
                self._set_active(event.active_bin)
            record = LiquidityEventRecord(
                timestamp=event.timestamp,
                pool=self.pool,
                position=position.position,
                owner=position.owner,
                type=record_type,
                lower_bin=position.lower_bin,
                upper_bin=position.upper_bin,
                amount_x=total_x,
                amount_y=total_y,
                shares=total_shares,
                fees=0,
                signature=event.signature,
                slot=event.slot,
                active_bin=self.active_bin,
            )
            return AppliedEvent(
                event=event,
                bin_volumes={},
                bin_fees={},
                volume=0,
                fees=0,
                protocol_fees=0,
                visited_bins=(),
                price_path=(self.active_price_float(),),
                liquidity_events=(record,),
                affected_bins=tuple(sorted(affected)),
            )

        if event.amount_x == 0 and event.amount_y == 0:
            self._warn("add_without_amounts", "aucun montant ni distribution", event.timestamp)
            return self._empty_applied(event)
        if lower is None or upper is None:
            self._warn(
                "add_without_range",
                "range inconnu et pas de bin_amounts: ajout ignore",
                event.timestamp,
            )
            self.stats["add_skipped_no_range"] += 1
            return self._empty_applied(event)
        if upper - lower + 1 > MAX_BIN_WIDTH:
            self._warn(
                "add_range_too_wide",
                f"largeur {upper - lower + 1} > {MAX_BIN_WIDTH}",
                event.timestamp,
            )
            self.stats["add_skipped_range"] += 1
            return self._empty_applied(event)
        try:
            used_x, used_y, deltas = self._core_add_distribution(
                lower, upper, event.amount_x, event.amount_y, event.shape
            )
        except (ValueError, ArithmeticError) as exc:
            self._warn("add_distribution_failed", str(exc), event.timestamp)
            self.stats["add_distribution_failed"] += 1
            return self._empty_applied(event)
        if not deltas:
            self._warn(
                "add_zero_used",
                f"aucun montant utilise ({event.amount_x}, {event.amount_y})",
                event.timestamp,
            )
            return self._empty_applied(event)
        self.stats["add_approx"] += 1
        total_x = total_y = total_shares = 0
        affected: set[int] = set()
        for bin_id, dx, dy, shares in deltas:
            affected.add(bin_id)
            bin_state = self._get_bin(bin_id, create=True)
            if bin_state is None:  # pragma: no cover
                continue
            self._bin_delta(bin_state, dx, dy)
            if shares > 0:
                bin_state.supply += shares
                bin_state.tracked += shares
                position.shares[bin_id] = position.shares.get(bin_id, 0) + shares
                total_shares += shares
            position.fee_ckpt_x[bin_id] = bin_state.fee_x_per_share
            position.fee_ckpt_y[bin_id] = bin_state.fee_y_per_share
            total_x += dx
            total_y += dy
            self.stats["add_bin_entries"] += 1
        if position.lower_bin is None:
            position.lower_bin = lower
        if position.upper_bin is None:
            position.upper_bin = upper
        if (used_x, used_y) != (event.amount_x, event.amount_y):
            self._warn(
                "add_underused",
                f"utilise ({used_x}, {used_y}) sur ({event.amount_x}, {event.amount_y})",
                event.timestamp,
            )
        self._check_total_shares(event, total_shares)
        if event.active_bin is not None:
            self._set_active(event.active_bin)
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=position.position,
            owner=position.owner,
            type=record_type,
            lower_bin=position.lower_bin,
            upper_bin=position.upper_bin,
            amount_x=total_x,
            amount_y=total_y,
            shares=total_shares,
            fees=0,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
            affected_bins=tuple(sorted(affected)),
        )

    def _check_total_shares(self, event: Event, total_shares: int) -> None:
        if event.shares > 0 and total_shares != event.shares:
            self.stats["shares_mismatch"] += 1
            self._warn(
                "shares_mismatch",
                f"parts calculees={total_shares} evenement={event.shares}",
                event.timestamp,
            )

    def _apply_remove_liquidity(self, event: Event) -> AppliedEvent:
        return self._remove_liquidity(event, record_type="remove_liquidity", synthetic_id=None)

    def _remove_liquidity(
        self,
        event: Event,
        *,
        record_type: str,
        synthetic_id: str | None,
    ) -> AppliedEvent:
        self.stats["remove_events"] += 1
        position = self._ensure_position(
            event,
            position_id=synthetic_id,
            create=True,
            lower_bin=event.lower_bin,
            upper_bin=event.upper_bin,
        )
        if position is None:  # pragma: no cover
            return self._empty_applied(event)
        self._accrue_position(position)
        if position.lower_bin is None and event.lower_bin is not None:
            position.lower_bin = event.lower_bin
        if position.upper_bin is None and event.upper_bin is not None:
            position.upper_bin = event.upper_bin

        burns: dict[int, int] = {}
        if event.bin_shares:
            for bin_id, shares in event.bin_shares:
                burns[bin_id] = burns.get(bin_id, 0) + shares
        elif event.bin_remove_bps:
            for bin_id, bps in event.bin_remove_bps:
                shares = position.shares.get(bin_id, 0)
                burn = shares * bps // BASIS_POINT_MAX
                if burn > 0:
                    burns[bin_id] = burns.get(bin_id, 0) + burn
        elif event.bin_amounts:
            for bin_id, dx, dy in event.bin_amounts:
                bin_state = self.bins.get(bin_id)
                if bin_state is None or bin_state.supply <= 0:
                    continue
                burn = self._infer_burn(bin_state, dx, dy)
                if burn > 0:
                    burns[bin_id] = burns.get(bin_id, 0) + burn
            self.stats["remove_inferred"] += 1
        elif event.remove_bps > 0:
            for bin_id, shares in position.shares.items():
                burn = shares * event.remove_bps // BASIS_POINT_MAX
                if burn > 0:
                    burns[bin_id] = burn
        elif event.shares > 0:
            total_available = self._position_total_shares(position)
            target = min(event.shares, total_available)
            if target < event.shares:
                self._warn(
                    "remove_shares_exceed_position",
                    f"demande {event.shares}, position {total_available}",
                    event.timestamp,
                )
            remaining = target
            items = sorted(position.shares.items())
            for index, (bin_id, shares) in enumerate(items):
                if index == len(items) - 1:
                    burn = remaining
                else:
                    burn = target * shares // total_available if total_available else 0
                burn = min(burn, shares)
                if burn > 0:
                    burns[bin_id] = burn
                    remaining -= burn
        elif event.amount_x > 0 or event.amount_y > 0:
            self._infer_total_remove(event, position, burns)
        else:
            self._warn("remove_without_amounts", "aucun montant ni parts", event.timestamp)
            return self._empty_applied(event)

        total_x = total_y = total_shares = 0
        affected: set[int] = set()
        for bin_id in sorted(burns):
            burn = burns[bin_id]
            if burn <= 0:
                continue
            affected.add(bin_id)
            out_x, out_y, from_position, from_unattributed = self._burn_from_bin(
                position, bin_id, burn
            )
            total_x += out_x
            total_y += out_y
            total_shares += from_position + from_unattributed
            self.stats["remove_bin_entries"] += 1
        if event.bin_amounts and (total_x != event.amount_x or total_y != event.amount_y):
            if event.amount_x or event.amount_y:
                self.stats["remove_amount_mismatch"] += 1
                if self.stats["remove_amount_mismatch"] <= 10:
                    self._warn(
                        "remove_amount_mismatch",
                        f"calcule=({total_x}, {total_y}) evenement="
                        f"({event.amount_x}, {event.amount_y})",
                        event.timestamp,
                    )
        if total_shares == 0:
            self._warn("remove_zero_shares", "aucune part brulee", event.timestamp)
        if event.active_bin is not None:
            self._set_active(event.active_bin)
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=position.position,
            owner=position.owner,
            type=record_type,
            lower_bin=position.lower_bin,
            upper_bin=position.upper_bin,
            amount_x=total_x,
            amount_y=total_y,
            shares=total_shares,
            fees=0,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
            affected_bins=tuple(sorted(affected)),
        )

    @staticmethod
    def _infer_burn(bin_state: _BinState, dx: int, dy: int) -> int:
        candidates: list[int] = []
        if dx > 0 and bin_state.amount_x > 0:
            candidates.append(ceil_div(dx * bin_state.supply, bin_state.amount_x))
        if dy > 0 and bin_state.amount_y > 0:
            candidates.append(ceil_div(dy * bin_state.supply, bin_state.amount_y))
        if not candidates:
            return 0
        return min(max(candidates), bin_state.supply)

    def _infer_total_remove(
        self, event: Event, position: _PositionState, burns: dict[int, int]
    ) -> None:
        position_x = position_y = 0
        for bin_id, shares in position.shares.items():
            bin_state = self.bins.get(bin_id)
            if bin_state is None or bin_state.supply <= 0 or shares <= 0:
                continue
            position_x += shares * bin_state.amount_x // bin_state.supply
            position_y += shares * bin_state.amount_y // bin_state.supply
        fractions: list[tuple[int, int]] = []
        if event.amount_x > 0 and position_x > 0:
            fractions.append((event.amount_x, position_x))
        if event.amount_y > 0 and position_y > 0:
            fractions.append((event.amount_y, position_y))
        if not fractions:
            self._warn(
                "remove_amounts_unmatched",
                "montants demandes sans valeur de position correspondante",
                event.timestamp,
            )
            return
        # fraction = min(amount / position_value) pour ne pas depasser les deux tokens
        numerator, denominator = min(fractions, key=lambda item: item[0] / item[1])
        if numerator >= denominator:
            numerator = denominator
        for bin_id, shares in position.shares.items():
            burn = shares * numerator // denominator
            if burn > 0:
                burns[bin_id] = burn
        self.stats["remove_inferred_total"] += 1

    def _apply_claim_fee(self, event: Event) -> AppliedEvent:
        self.stats["claims"] += 1
        position = self._ensure_position(event, create=True)
        if position is None:  # pragma: no cover
            return self._empty_applied(event)
        self._accrue_position(position)
        requested_x = event.fee_x if event.fee_x > 0 else event.amount_x
        requested_y = event.fee_y if event.fee_y > 0 else event.amount_y
        paid_x = self._take_fees("x", requested_x)
        paid_y = self._take_fees("y", requested_y)
        if requested_x > 0 and paid_x > position.pending_x:
            self.stats["claim_exceeds_position_pending"] += 1
        if requested_y > 0 and paid_y > position.pending_y:
            self.stats["claim_exceeds_position_pending"] += 1
        position.pending_x = max(0, position.pending_x - paid_x)
        position.pending_y = max(0, position.pending_y - paid_y)
        price = self.active_price_q64()
        fees_y = self._to_y(paid_x, token_is_x=True, price_q64=price) + paid_y
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=position.position,
            owner=position.owner,
            type="claim_fee",
            lower_bin=position.lower_bin,
            upper_bin=position.upper_bin,
            amount_x=0,
            amount_y=0,
            shares=0,
            fees=fees_y,
            fee_x=paid_x,
            fee_y=paid_y,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
        )

    def _apply_position_create(self, event: Event) -> AppliedEvent:
        self.stats["position_create_events"] += 1
        existing = self.positions.get(event.position or "")
        if existing is not None and (existing.shares or existing.opened_at != event.timestamp):
            self._warn(
                "duplicate_position_create",
                f"{event.position} deja observe",
                event.timestamp,
            )
        position = self._ensure_position(
            event,
            create=True,
            lower_bin=event.lower_bin,
            upper_bin=event.upper_bin,
        )
        if position is None:  # pragma: no cover
            return self._empty_applied(event)
        position.opened_at = event.timestamp
        position.opened_at_estimated = False
        if event.lower_bin is not None:
            position.lower_bin = event.lower_bin
        if event.upper_bin is not None:
            position.upper_bin = event.upper_bin
        position.last_update = max(position.last_update, event.timestamp)
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=position.position,
            owner=position.owner,
            type="position_create",
            lower_bin=position.lower_bin,
            upper_bin=position.upper_bin,
            amount_x=0,
            amount_y=0,
            shares=0,
            fees=0,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
        )

    def _apply_position_close(self, event: Event) -> AppliedEvent:
        self.stats["position_close_events"] += 1
        position = self._ensure_position(event, create=True)
        if position is None:  # pragma: no cover
            return self._empty_applied(event)
        self._accrue_position(position)
        total_x = total_y = total_shares = 0
        affected: set[int] = set()
        if position.shares and self.autoremove_on_close:
            self.stats["positions_autoremoved"] += 1
            self._warn(
                "close_autoremove",
                f"{position.position}: parts restantes retirees automatiquement",
                event.timestamp,
            )
            for bin_id in sorted(position.shares):
                shares = position.shares.get(bin_id, 0)
                if shares <= 0:
                    continue
                affected.add(bin_id)
                out_x, out_y, from_position, from_unattributed = self._burn_from_bin(
                    position, bin_id, shares
                )
                total_x += out_x
                total_y += out_y
                total_shares += from_position + from_unattributed
        elif position.shares:
            self._warn(
                "close_with_liquidity",
                f"{position.position}: fermeture avec parts restantes",
                event.timestamp,
            )
            self.stats["close_with_liquidity"] += 1
        if position.closed_at is None:
            position.closed_at = event.timestamp
        position.last_update = max(position.last_update, event.timestamp)
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=position.position,
            owner=position.owner,
            type="position_close",
            lower_bin=position.lower_bin,
            upper_bin=position.upper_bin,
            amount_x=total_x,
            amount_y=total_y,
            shares=total_shares,
            fees=0,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
            affected_bins=tuple(sorted(affected)),
        )

    def _apply_rebalance(self, event: Event) -> AppliedEvent:
        self.stats["rebalance_skipped"] += 1
        self._warn(
            "rebalance_unsupported",
            "rebalance_liquidity doit etre decompose en remove+add par le decodeur",
            event.timestamp,
        )
        record = LiquidityEventRecord(
            timestamp=event.timestamp,
            pool=self.pool,
            position=event.position,
            owner=event.owner,
            type="rebalance",
            lower_bin=event.lower_bin,
            upper_bin=event.upper_bin,
            amount_x=0,
            amount_y=0,
            shares=0,
            fees=0,
            signature=event.signature,
            slot=event.slot,
            active_bin=self.active_bin,
        )
        return AppliedEvent(
            event=event,
            bin_volumes={},
            bin_fees={},
            volume=0,
            fees=0,
            protocol_fees=0,
            visited_bins=(),
            price_path=(self.active_price_float(),),
            liquidity_events=(record,),
        )

    def _apply_limit_order_place(self, event: Event) -> AppliedEvent:
        self.stats["limit_order_place_events"] += 1
        if not self.apply_limit_orders:
            self.stats["limit_orders_ignored"] += 1
            self._warn(
                "limit_order_ignored",
                f"place limit order ignore ({event.amount_x}, {event.amount_y})",
                event.timestamp,
            )
            return self._empty_applied(event)
        synthetic = f"limit:{event.position or event.owner or event.signature or 'unknown'}"
        return self._add_liquidity(
            event, record_type="limit_order_place", synthetic_id=synthetic
        )

    def _apply_limit_order_cancel(self, event: Event) -> AppliedEvent:
        self.stats["limit_order_cancel_events"] += 1
        if not self.apply_limit_orders:
            self.stats["limit_orders_ignored"] += 1
            self._warn(
                "limit_order_ignored",
                "cancel limit order ignore",
                event.timestamp,
            )
            return self._empty_applied(event)
        synthetic = f"limit:{event.position or event.owner or event.signature or 'unknown'}"
        return self._remove_liquidity(
            event, record_type="limit_order_cancel", synthetic_id=synthetic
        )

    def _apply_initialize_bin_array(self, event: Event) -> AppliedEvent:
        return self._empty_applied(event)

    def _apply_pool_create(self, event: Event) -> AppliedEvent:
        return self._empty_applied(event)

    def _apply_fee_parameter_update(self, event: Event) -> AppliedEvent:
        return self._empty_applied(event)

    def _apply_unknown(self, event: Event) -> AppliedEvent:
        self.stats["unknown_events"] += 1
        self._warn("unknown_event", f"type {event.type}", event.timestamp)
        return self._empty_applied(event)

    # -- sorties ----------------------------------------------------------

    def position_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for position in sorted(
            self.positions.values(), key=lambda item: (item.opened_at, item.position)
        ):
            liquidity = self._position_total_shares(position)
            bin_ids = [bin_id for bin_id, shares in position.shares.items() if shares > 0]
            lower = position.lower_bin
            upper = position.upper_bin
            if lower is None and bin_ids:
                lower = min(bin_ids)
            if upper is None and bin_ids:
                upper = max(bin_ids)
            rows.append(
                {
                    "position": position.position,
                    "pool": self.pool,
                    "owner": position.owner,
                    "lower_bin": lower,
                    "upper_bin": upper,
                    "liquidity": liquidity,
                    "opened_at": position.opened_at,
                    "closed_at": position.closed_at,
                    "n_bins": len(bin_ids),
                    "last_update": position.last_update or position.opened_at,
                    "status": "closed" if position.closed_at is not None else "open",
                    "opened_at_estimated": position.opened_at_estimated,
                }
            )
        return rows

    def diagnostics(self) -> dict[str, Any]:
        return {
            "pool": self.pool,
            "bin_step": self.bin_step,
            "active_bin": self.active_bin,
            "reserve_x": self.reserve_x,
            "reserve_y": self.reserve_y,
            "unclaimed_lp_fee_x": self.unclaimed_lp_fee_x,
            "unclaimed_lp_fee_y": self.unclaimed_lp_fee_y,
            "protocol_fee_x": self.protocol_fee_x,
            "protocol_fee_y": self.protocol_fee_y,
            "host_fee_x": self.host_fee_x,
            "host_fee_y": self.host_fee_y,
            "claimed_lp_fee_x": self.claimed_lp_fee_x,
            "claimed_lp_fee_y": self.claimed_lp_fee_y,
            "reserve_offset_x": self.reserve_offset_x,
            "reserve_offset_y": self.reserve_offset_y,
            "tracked_bins": len(self.bins),
            "positions": len(self.positions),
            "stats": dict(sorted(self.stats.items())),
            "warnings": self.warnings.summary(),
            "invariants": {
                "total": self.violations.total,
                "by_code": dict(sorted(self.violations.counts.items())),
                "examples": self.violations.summary()["examples"],
            },
        }
