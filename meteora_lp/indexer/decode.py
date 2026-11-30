"""Decodeur d'evenements Meteora DLMM pilote par l'IDL Anchor.

Le module decode les transactions Solana brutes (JSON RPC ``getTransaction`` ou
JSONL deja collecte) et produit un schema d'evenements stable, independant de la
version des instructions (``swap`` / ``swap2``, ``claim_fee`` / ``claim_fee2``,
etc.).

Sources de donnees utilisees, par ordre de precision :

1. **Instructions DLMM** top-level et internes (CPI), decodees avec les
   discriminators et les types Borsh de l'IDL.
2. **Events Anchor emis par CPI** : le programme DLMM s'appelle lui-meme avec
   un compte ``event_authority`` et les donnees ``tag emit_cpi!`` + event.
3. **Logs Anchor** ``Program data: <base64>``, utilises seulement si le log est
   emis par le programme DLMM (suivi de la pile d'invocation).
4. **Instructions de log** ``Program log: Instruction: <Nom>`` : non utilisees
   pour reconstruire des montants, mais utiles au diagnostic.

Le decodeur fusionne l'event (montants reels) avec l'instruction (range de
bins, args, comptes) quand les deux decrivent la meme operation. Les events
legacy et recents sont dedupliques (``Swap`` + ``Swap2Evt`` pour un meme swap).

Hypotheses principales (documentees dans ``AGENT_REPORT.md``) :

- ``active_bin_after`` d'un swap vaut ``end_bin_id`` de l'event : la derniere
  bin traversee est la bin active apres le swap.
- ``fee`` est le frais total de trading (part LP/ordre + part protocole) :
  ``Swap.fee`` directement, ou ``Swap2Evt.mm_fee + limit_order_fee +
  protocol_fee``. ``protocol_fee`` est un sous-ensemble de ``fee`` et
  ``host_fee`` un sous-ensemble de ``protocol_fee``.
- Les comptes optionnels absents sont representes par l'adresse du programme
  (convention Anchor), ou omis en fin de liste. Les deux sont geres.
- Les transactions en echec sont ignorees par defaut (aucun effet d'etat).
- Les ecritures d'etat (BinArray, PositionV2) ne sont pas dans la transaction :
  ``decode_account_data`` permet de les decoder separement si l'appelant
  fournit les octets de compte.

Exemple d'utilisation ::

    from meteora_lp.indexer.decode import IdlDecoder

    decoder = IdlDecoder()  # vendor/dlmm-sdk/idls/dlmm.json
    events = decoder.decode_transaction(tx_json)
    report = decoder.decode_transaction_detailed(tx_json)
"""

from __future__ import annotations

import base64
import binascii
import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

DLMM_PROGRAM_ID = "LBUZKhRxPF3XUpBCjp4YzTKgLccjZhTSDM9YuVaPwxo"

#: Tag utilise par ``anchor_lang::emit_cpi!`` avant les donnees de l'event.
ANCHOR_EVENT_CPI_TAG = bytes((228, 69, 165, 46, 81, 203, 154, 29))

#: Nombre de bins couverts par un compte ``BinArray`` DLMM.
BINS_PER_BIN_ARRAY = 70

DEFAULT_IDL_PATH = (
    Path(__file__).resolve().parents[2] / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json"
)

#: Champs du schema stable, dans l'ordre de sortie.
EVENT_SCHEMA_FIELDS: tuple[str, ...] = (
    "event_type",
    "signature",
    "slot",
    "block_time",
    "pool",
    "position",
    "owner",
    "bin_id",
    "bin_start",
    "bin_end",
    "amount_x",
    "amount_y",
    "amount_in",
    "amount_out",
    "fee",
    "protocol_fee",
    "active_bin_after",
    "lower_bin",
    "upper_bin",
    "liquidity_delta",
    "raw",
)

#: Champs additionnels normalises (toujours presents, ``None`` si inconnu).
EVENT_EXTRA_FIELDS: tuple[str, ...] = (
    "swap_for_y",
    "fee_bps",
    "host_fee",
    "reward_index",
    "reward_amount",
    "width",
    "amount_left",
    "bin_array",
    "bin_array_index",
    "limit_order",
    "amount_x_withdrawn",
    "amount_y_withdrawn",
    "amount_x_added",
    "amount_y_added",
    "fee_x",
    "fee_y",
    "protocol_fee_x",
    "protocol_fee_y",
    "old_lower_bin",
    "old_upper_bin",
    "new_lower_bin",
    "new_upper_bin",
    "instruction_name",
    "event_name",
    "source",
    "ix_path",
    "log_index",
)

EVENT_COLUMNS: tuple[str, ...] = EVENT_SCHEMA_FIELDS[:-1] + EVENT_EXTRA_FIELDS + ("raw",)

__all__ = (
    "DLMM_PROGRAM_ID",
    "ANCHOR_EVENT_CPI_TAG",
    "BINS_PER_BIN_ARRAY",
    "DEFAULT_IDL_PATH",
    "EVENT_SCHEMA_FIELDS",
    "EVENT_EXTRA_FIELDS",
    "EVENT_COLUMNS",
    "DecodeError",
    "UnknownDiscriminatorError",
    "BorshReader",
    "DecodedInstruction",
    "DecodedEvent",
    "NormalizedEvent",
    "DecodeReport",
    "IdlDecoder",
    "base58_decode",
    "base58_encode",
    "decode_data_field",
)


# ---------------------------------------------------------------------------
# Encodages Solana
# ---------------------------------------------------------------------------

_B58_ALPHABET = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz"
_B58_INDEX = {char: index for index, char in enumerate(_B58_ALPHABET)}


def base58_decode(value: str | bytes) -> bytes:
    """Decode une chaine base58 Solana (adresse ou data d'instruction)."""
    if isinstance(value, bytes):
        value = value.decode("ascii")
    if not isinstance(value, str):
        raise TypeError("base58_decode attend str ou bytes")
    number = 0
    for char in value:
        try:
            digit = _B58_INDEX[char]
        except KeyError as exc:
            raise ValueError(f"caractere base58 invalide: {char!r}") from exc
        number = number * 58 + digit
    body = number.to_bytes((number.bit_length() + 7) // 8, "big") if number else b""
    padding = len(value) - len(value.lstrip("1"))
    return b"\x00" * padding + body


def base58_encode(value: bytes) -> str:
    """Encode des octets en base58 Solana."""
    if not isinstance(value, (bytes, bytearray, memoryview)):
        raise TypeError("base58_encode attend bytes")
    raw = bytes(value)
    number = int.from_bytes(raw, "big")
    chars: list[str] = []
    while number:
        number, remainder = divmod(number, 58)
        chars.append(_B58_ALPHABET[remainder])
    padding = len(raw) - len(raw.lstrip(b"\x00"))
    return "1" * padding + "".join(reversed(chars))


def decode_data_field(value: Any) -> bytes:
    """Decode le champ ``data`` d'une instruction RPC.

    Accepte les representations courantes :

    - ``"<base58>"`` (encoding ``json`` de Solana) ;
    - ``["<base64>", "base64"]`` (encoding ``base64``) ;
    - ``["<base58>", "base58"]`` ;
    - une liste d'octets ou ``bytes`` (fixtures de test).
    """
    if isinstance(value, (bytes, bytearray, memoryview)):
        return bytes(value)
    if isinstance(value, (list, tuple)) and value:
        first = value[0]
        encoding = str(value[1]).lower() if len(value) > 1 else ""
        if isinstance(first, (int, float)):
            return bytes(int(item) for item in value)  # type: ignore[arg-type]
        if encoding in ("base64", "base64+zstd"):
            try:
                return base64.b64decode(str(first), validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("data base64 invalide") from exc
        if encoding == "base58":
            return base58_decode(str(first))
        # RPC [data, encoding] sans encoding reconnu : on tente les deux.
        try:
            return base58_decode(str(first))
        except ValueError:
            return base64.b64decode(str(first))
    if isinstance(value, str):
        # Solana getTransaction(encoding=json) renvoie du base58. On garde ce
        # choix par defaut ; decode_transaction tente base64 en secours si le
        # discriminator ne correspond a rien.
        try:
            return base58_decode(value)
        except ValueError:
            return base64.b64decode(value)
    raise TypeError(f"champ data non supporte: {type(value)!r}")


# ---------------------------------------------------------------------------
# Exceptions et structures de resultat
# ---------------------------------------------------------------------------


class DecodeError(ValueError):
    """Erreur de decodage Borsh/IDL avec contexte de champ."""

    def __init__(
        self,
        message: str,
        *,
        offset: int | None = None,
        type_name: str | None = None,
        field_path: str | None = None,
    ) -> None:
        parts = [message]
        if type_name:
            parts.append(f"type={type_name}")
        if field_path:
            parts.append(f"champ={field_path}")
        if offset is not None:
            parts.append(f"offset={offset}")
        super().__init__(" | ".join(parts))
        self.offset = offset
        self.type_name = type_name
        self.field_path = field_path


class UnknownDiscriminatorError(DecodeError):
    """Discriminator Anchor inconnu dans l'IDL."""

    def __init__(self, discriminator: bytes, kind: str = "instruction") -> None:
        super().__init__(
            f"discriminator {kind} inconnu: {discriminator.hex()}",
            offset=0,
        )
        self.discriminator = discriminator
        self.kind = kind


class BorshReader:
    """Lecteur binaire little-endian avec suivi d'offset."""

    __slots__ = ("data", "offset")

    def __init__(self, data: bytes, offset: int = 0) -> None:
        self.data = data
        self.offset = offset

    @property
    def remaining(self) -> int:
        return len(self.data) - self.offset

    def read(self, size: int) -> bytes:
        if size < 0:
            raise DecodeError("taille negative", offset=self.offset)
        end = self.offset + size
        if end > len(self.data):
            raise DecodeError(
                f"donnees tronquees: {size} octets demandes, {self.remaining} restants",
                offset=self.offset,
            )
        chunk = self.data[self.offset : end]
        self.offset = end
        return chunk

    def read_uint(self, size: int, *, signed: bool = False) -> int:
        return int.from_bytes(self.read(size), "little", signed=signed)

    def align(self, alignment: int, *, base: int | None = None) -> None:
        """Avance jusqu'au prochain multiple de ``alignment`` (padding C).

        ``base`` permet d'aligner relativement au debut d'une structure (les
        offsets ``repr(C)`` sont relatifs au debut du struct, pas au debut du
        buffer qui contient le discriminator Anchor de 8 octets).
        """
        if alignment <= 1:
            return
        if base is None:
            base = 0
        padding = (-(self.offset - base)) % alignment
        if padding:
            self.read(padding)


@dataclass(slots=True)
class DecodedInstruction:
    """Instruction DLMM decodee."""

    name: str
    discriminator: bytes
    args: dict[str, Any]
    trailing_bytes: int = 0


@dataclass(slots=True)
class DecodedEvent:
    """Event Anchor DLMM decode."""

    name: str
    discriminator: bytes
    fields: dict[str, Any]
    trailing_bytes: int = 0


@dataclass(slots=True)
class NormalizedEvent:
    """Evenement normalise, schema stable.

    Les 20 premiers champs sont le contrat principal. Les champs additionnels
    sont documentes et valent ``None`` quand l'information n'existe pas.
    """

    event_type: str
    signature: str | None
    slot: int | None
    block_time: int | None
    pool: str | None = None
    position: str | None = None
    owner: str | None = None
    bin_id: int | None = None
    bin_start: int | None = None
    bin_end: int | None = None
    amount_x: int | None = None
    amount_y: int | None = None
    amount_in: int | None = None
    amount_out: int | None = None
    fee: int | None = None
    protocol_fee: int | None = None
    active_bin_after: int | None = None
    lower_bin: int | None = None
    upper_bin: int | None = None
    liquidity_delta: int | None = None
    # Champs additionnels.
    swap_for_y: bool | None = None
    fee_bps: int | None = None
    host_fee: int | None = None
    reward_index: int | None = None
    reward_amount: int | None = None
    width: int | None = None
    amount_left: int | None = None
    bin_array: str | None = None
    bin_array_index: int | None = None
    limit_order: str | None = None
    amount_x_withdrawn: int | None = None
    amount_y_withdrawn: int | None = None
    amount_x_added: int | None = None
    amount_y_added: int | None = None
    fee_x: int | None = None
    fee_y: int | None = None
    protocol_fee_x: int | None = None
    protocol_fee_y: int | None = None
    old_lower_bin: int | None = None
    old_upper_bin: int | None = None
    new_lower_bin: int | None = None
    new_upper_bin: int | None = None
    instruction_name: str | None = None
    event_name: str | None = None
    source: str | None = None
    ix_path: list[int] | None = None
    log_index: int | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_raw: bool = True) -> dict[str, Any]:
        """Convertit en dictionnaire JSON-serialisable."""
        result: dict[str, Any] = {}
        for name in EVENT_SCHEMA_FIELDS + EVENT_EXTRA_FIELDS:
            result[name] = getattr(self, name)
        if include_raw:
            result["raw"] = self.raw
        return result


@dataclass(slots=True)
class DecodeReport:
    """Resultat detaille d'une transaction."""

    events: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    decoded_instructions: int = 0
    decoded_events: int = 0
    skipped_failed: bool = False
    signature: str | None = None
    slot: int | None = None
    block_time: int | None = None


@dataclass(slots=True)
class _RawInstruction:
    """Instruction brute extraite d'une transaction."""

    path: tuple[int, ...]
    parent_path: tuple[int, ...] | None
    top_index: int
    inner_index: int | None
    stack_height: int | None
    program_id: str
    account_indices: list[int | str]
    data: bytes


@dataclass(slots=True)
class _LogEvent:
    """Event decode depuis un log ``Program data:``."""

    top_index: int
    log_index: int
    event: DecodedEvent


@dataclass
class _Draft:
    """Evenement candidat avant fusion et tri."""

    event: NormalizedEvent
    top_index: int
    path: tuple[int, ...]
    parent_path: tuple[int, ...] | None
    order: tuple[int, int, int]
    kind: str  # instruction | event_cpi | log
    family: str | None
    event_names: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Mappings IDL -> types d'evenements normalises
# ---------------------------------------------------------------------------

INSTRUCTION_EVENT_TYPES: dict[str, str] = {
    # Swaps.
    "swap": "swap",
    "swap2": "swap",
    "swap_exact_out": "swap",
    "swap_exact_out2": "swap",
    "swap_with_price_impact": "swap",
    "swap_with_price_impact2": "swap",
    # Liquidite.
    "add_liquidity": "add_liquidity",
    "add_liquidity2": "add_liquidity",
    "add_liquidity_by_strategy": "add_liquidity",
    "add_liquidity_by_strategy2": "add_liquidity",
    "add_liquidity_by_strategy_one_side": "add_liquidity",
    "add_liquidity_by_weight": "add_liquidity",
    "add_liquidity_by_weight2": "add_liquidity",
    "add_liquidity_one_side": "add_liquidity",
    "add_liquidity_one_side_precise": "add_liquidity",
    "add_liquidity_one_side_precise2": "add_liquidity",
    "remove_liquidity": "remove_liquidity",
    "remove_liquidity2": "remove_liquidity",
    "remove_all_liquidity": "remove_liquidity",
    "remove_liquidity_by_range": "remove_liquidity",
    "remove_liquidity_by_range2": "remove_liquidity",
    "rebalance_liquidity": "rebalance",
    # Frais et rewards.
    "claim_fee": "claim_fee",
    "claim_fee2": "claim_fee",
    "claim_reward": "claim_reward",
    "claim_reward2": "claim_reward",
    "fund_reward": "reward_fund",
    "initialize_reward": "reward_init",
    "withdraw_ineligible_reward": "reward_withdraw",
    "update_reward_duration": "reward_update",
    "update_reward_funder": "reward_update",
    # Positions.
    "initialize_position": "position_create",
    "initialize_position2": "position_create",
    "initialize_position_by_operator": "position_create",
    "initialize_position_pda": "position_create",
    "close_position": "position_close",
    "close_position2": "position_close",
    "close_position_if_empty": "position_close",
    "increase_position_length": "position_resize",
    "increase_position_length2": "position_resize",
    "decrease_position_length": "position_resize",
    "update_position_operator": "position_operator_update",
    "set_permissionless_operation_bits": "position_permission_update",
    # Bins et oracle.
    "initialize_bin_array": "bin_array_init",
    "close_bin_array": "bin_array_close",
    "initialize_bin_array_bitmap_extension": "bin_array_bitmap_init",
    "go_to_a_bin": "go_to_bin",
    "increase_oracle_length": "oracle_update",
    # Pools.
    "initialize_lb_pair": "pool_create",
    "initialize_lb_pair2": "pool_create",
    "initialize_customizable_permissionless_lb_pair": "pool_create",
    "initialize_customizable_permissionless_lb_pair2": "pool_create",
    "initialize_permission_lb_pair": "pool_create",
    "set_pair_status": "pool_status_update",
    "set_pair_status_permissionless": "pool_status_update",
    "set_activation_point": "pool_config_update",
    "set_pre_activation_duration": "pool_config_update",
    "set_pre_activation_swap_address": "pool_config_update",
    "update_base_fee_parameters": "fee_parameter_update",
    "update_dynamic_fee_parameters": "fee_parameter_update",
    # Limit orders.
    "place_limit_order": "place_limit_order",
    "cancel_limit_order": "cancel_limit_order",
    "close_limit_order_if_empty": "close_limit_order",
    # Protocole.
    "withdraw_protocol_fee": "withdraw_protocol_fee",
    "zap_protocol_fee": "zap_protocol_fee",
    "update_fees_and_rewards": "fee_update",
    "update_fees_and_reward2": "fee_update",
}

EVENT_EVENT_TYPES: dict[str, str] = {
    "Swap": "swap",
    "Swap2Evt": "swap",
    "AddLiquidity": "add_liquidity",
    "RemoveLiquidity": "remove_liquidity",
    "ClaimFee": "claim_fee",
    "ClaimFee2": "claim_fee",
    "ClaimReward": "claim_reward",
    "ClaimReward2": "claim_reward",
    "PositionCreate": "position_create",
    "PositionClose": "position_close",
    "IncreasePositionLength": "position_resize",
    "DecreasePositionLength": "position_resize",
    "Rebalancing": "rebalance",
    "GoToABin": "go_to_bin",
    "CompositionFee": "composition_fee",
    "LbPairCreate": "pool_create",
    "PlaceLimitOrderEvt": "place_limit_order",
    "CancelLimitOrderEvt": "cancel_limit_order",
    "CloseLimitOrderEvt": "close_limit_order",
    "FundReward": "reward_fund",
    "InitializeReward": "reward_init",
    "WithdrawIneligibleReward": "reward_withdraw",
    "UpdateRewardDuration": "reward_update",
    "UpdateRewardFunder": "reward_update",
    "UpdatePositionOperator": "position_operator_update",
    "UpdatePositionLockReleasePoint": "position_lock_update",
    "SetPositionPermissionlessOperationBitsEvt": "position_permission_update",
    "FeeParameterUpdate": "fee_parameter_update",
    "DynamicFeeParameterUpdate": "fee_parameter_update",
    "IncreaseObservation": "oracle_update",
}

#: Familles d'events legacy/recent qui peuvent etre emis deux fois pour la
#: meme instruction (deduplication par payload).
EVENT_FAMILIES: dict[str, set[str]] = {
    "swap": {"Swap", "Swap2Evt"},
    "claim_fee": {"ClaimFee", "ClaimFee2"},
    "claim_reward": {"ClaimReward", "ClaimReward2"},
}


def _family_for_event_name(name: str) -> str | None:
    for family, names in EVENT_FAMILIES.items():
        if name in names:
            return family
    return None


def _as_definition_name(value: Any) -> str:
    """Normalise ``{"defined": "X"}`` et ``{"defined": {"name": "X"}}``."""
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping) and "name" in value:
        return str(value["name"])
    raise DecodeError(f"definition de type invalide: {value!r}")


# ---------------------------------------------------------------------------
# Decodeur IDL
# ---------------------------------------------------------------------------


class IdlDecoder:
    """Decodeur generique Borsh + layout C pilote par l'IDL Anchor DLMM."""

    def __init__(
        self,
        idl: Mapping[str, Any] | str | Path | None = None,
        *,
        program_id: str | None = None,
    ) -> None:
        if idl is None:
            idl = DEFAULT_IDL_PATH
        if isinstance(idl, Mapping):
            self.idl: dict[str, Any] = dict(idl)
        else:
            path = Path(idl).expanduser()
            if not path.exists():
                raise FileNotFoundError(f"IDL DLMM introuvable: {path}")
            self.idl = json.loads(path.read_text(encoding="utf-8"))
        self.program_id = program_id or str(self.idl.get("address") or DLMM_PROGRAM_ID)

        self.types: dict[str, dict[str, Any]] = {
            str(entry["name"]): entry for entry in self.idl.get("types", [])
        }
        self.instructions: dict[str, dict[str, Any]] = {}
        self.instructions_by_discriminator: dict[bytes, dict[str, Any]] = {}
        self.events: dict[str, dict[str, Any]] = {}
        self.events_by_discriminator: dict[bytes, dict[str, Any]] = {}
        self.accounts: dict[str, dict[str, Any]] = {}
        self.accounts_by_discriminator: dict[bytes, dict[str, Any]] = {}

        for raw in self.idl.get("instructions", []):
            entry = dict(raw)
            disc = self._discriminator_for(entry, "instruction")
            entry["_discriminator"] = disc
            self.instructions[str(entry["name"])] = entry
            self.instructions_by_discriminator[disc] = entry
        for raw in self.idl.get("events", []):
            entry = dict(raw)
            disc = self._discriminator_for(entry, "event")
            entry["_discriminator"] = disc
            self.events[str(entry["name"])] = entry
            self.events_by_discriminator[disc] = entry
        for raw in self.idl.get("accounts", []):
            entry = dict(raw)
            try:
                disc = self._discriminator_for(entry, "account")
            except DecodeError:
                continue
            entry["_discriminator"] = disc
            self.accounts[str(entry["name"])] = entry
            self.accounts_by_discriminator[disc] = entry

    # -- Chargement ---------------------------------------------------------

    @classmethod
    def from_path(cls, path: str | Path, **kwargs: Any) -> "IdlDecoder":
        """Charge l'IDL depuis un fichier JSON."""
        return cls(Path(path), **kwargs)

    @staticmethod
    def anchor_discriminator(prefix: str, name: str) -> bytes:
        """Discriminator Anchor ``sha256("<prefix>:<name>")[:8]``."""
        import hashlib

        return hashlib.sha256(f"{prefix}:{name}".encode("utf-8")).digest()[:8]

    def _discriminator_for(self, entry: Mapping[str, Any], kind: str) -> bytes:
        raw = entry.get("discriminator") or entry.get("disc")
        if raw is not None:
            try:
                data = bytes(int(item) for item in raw)
            except (TypeError, ValueError) as exc:
                raise DecodeError(f"discriminator invalide pour {entry.get('name')!r}") from exc
            if len(data) != 8:
                raise DecodeError(
                    f"discriminator de taille {len(data)} pour {entry.get('name')!r}"
                )
            return data
        name = str(entry.get("name") or "")
        prefix = {"instruction": "global", "event": "event", "account": "account"}[kind]
        return self.anchor_discriminator(prefix, name)

    # -- Primitives ---------------------------------------------------------

    @staticmethod
    def _primitive_alignment(name: str) -> int:
        return {
            "bool": 1,
            "u8": 1,
            "i8": 1,
            "u16": 2,
            "i16": 2,
            "u32": 4,
            "i32": 4,
            "f32": 4,
            "u64": 8,
            "i64": 8,
            "f64": 8,
            "u128": 16,
            "i128": 16,
            "pubkey": 1,
            "publicKey": 1,
            "string": 1,
            "bytes": 1,
        }.get(name, 1)

    def _alignment(self, spec: Any, _seen: set[str] | None = None) -> int:
        """Alignement naturel d'un type (layout C/bytemuck)."""
        if isinstance(spec, str):
            return self._primitive_alignment(spec)
        if not isinstance(spec, Mapping):
            return 1
        if "defined" in spec:
            name = _as_definition_name(spec["defined"])
            entry = self.types.get(name)
            if entry is None:
                return 1
            kind = entry.get("type", {}).get("kind")
            if kind == "enum":
                return 1
            seen = set(_seen or ())
            if name in seen:
                return 1
            seen.add(name)
            return max(
                (
                    self._alignment(field["type"], set(seen))
                    for field in entry.get("type", {}).get("fields", [])
                ),
                default=1,
            )
        if "array" in spec:
            inner, _count = spec["array"]
            return self._alignment(inner, set(_seen or ()))
        if "vec" in spec:
            return 1
        if "option" in spec:
            return 1
        if "coption" in spec:
            return 1
        return 1

    def _read_primitive(self, name: str, reader: BorshReader, *, c_layout: bool = False) -> Any:
        # L'alignement est gere par _read_struct (relatif au debut du struct).
        if name in ("pubkey", "publicKey"):
            return base58_encode(reader.read(32))
        if name == "bool":
            value = reader.read_uint(1)
            if value not in (0, 1):
                raise DecodeError(f"bool invalide: {value}", offset=reader.offset - 1)
            return bool(value)
        if name == "u8":
            return reader.read_uint(1)
        if name == "u16":
            return reader.read_uint(2)
        if name == "u32":
            return reader.read_uint(4)
        if name == "u64":
            return reader.read_uint(8)
        if name == "u128":
            return reader.read_uint(16)
        if name == "i8":
            return reader.read_uint(1, signed=True)
        if name == "i16":
            return reader.read_uint(2, signed=True)
        if name == "i32":
            return reader.read_uint(4, signed=True)
        if name == "i64":
            return reader.read_uint(8, signed=True)
        if name == "i128":
            return reader.read_uint(16, signed=True)
        if name == "f32":
            return struct.unpack("<f", reader.read(4))[0]
        if name == "f64":
            return struct.unpack("<d", reader.read(8))[0]
        if name == "string":
            length = reader.read_uint(4)
            try:
                return reader.read(length).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise DecodeError("chaine UTF-8 invalide", offset=reader.offset - length) from exc
        if name == "bytes":
            length = reader.read_uint(4)
            return reader.read(length).hex()
        raise DecodeError(f"type primitif inconnu: {name!r}", offset=reader.offset)

    def read_value(
        self,
        spec: Any,
        reader: BorshReader,
        *,
        c_layout: bool = False,
        type_name: str | None = None,
        field_path: str = "$",
    ) -> Any:
        """Lit une valeur decrite par un type IDL."""
        try:
            if isinstance(spec, str):
                return self._read_primitive(spec, reader, c_layout=c_layout)
            if not isinstance(spec, Mapping):
                raise DecodeError(f"type IDL invalide: {spec!r}", field_path=field_path)
            if "defined" in spec:
                name = _as_definition_name(spec["defined"])
                entry = self.types.get(name)
                if entry is None:
                    raise DecodeError(f"type defini introuvable: {name}", field_path=field_path)
                type_info = entry.get("type", {})
                kind = type_info.get("kind")
                if kind == "enum":
                    variant_index = reader.read_uint(1)
                    variants = type_info.get("variants", [])
                    if variant_index >= len(variants):
                        raise DecodeError(
                            f"variante enum {name} inconnue: {variant_index}",
                            offset=reader.offset - 1,
                            field_path=field_path,
                        )
                    return str(variants[variant_index]["name"])
                if kind != "struct":
                    raise DecodeError(
                        f"type {name} non supporte (kind={kind!r})", field_path=field_path
                    )
                return self._read_struct(
                    name,
                    type_info.get("fields", []),
                    reader,
                    c_layout=c_layout,
                    field_path=field_path,
                )
            if "option" in spec or "coption" in spec:
                if c_layout:
                    raise DecodeError("option interdite dans un layout C", field_path=field_path)
                tag = reader.read_uint(1)
                if tag == 0:
                    return None
                if tag != 1:
                    raise DecodeError(
                        f"tag option invalide: {tag}", offset=reader.offset - 1, field_path=field_path
                    )
                inner = spec.get("option", spec.get("coption"))
                return self.read_value(
                    inner, reader, c_layout=False, type_name=type_name, field_path=field_path
                )
            if "vec" in spec:
                if c_layout:
                    raise DecodeError("vec interdite dans un layout C", field_path=field_path)
                length = reader.read_uint(4)
                # Garde-fou : chaque element Borsh courant fait au moins 1
                # octet. Evite une boucle de plusieurs milliards d'iterations
                # sur une donnee tronquee/malveillante.
                if length > reader.remaining:
                    raise DecodeError(
                        f"longueur vec {length} > {reader.remaining} octets restants",
                        offset=reader.offset - 4,
                        type_name=type_name,
                        field_path=field_path,
                    )
                return [
                    self.read_value(
                        spec["vec"],
                        reader,
                        c_layout=False,
                        type_name=type_name,
                        field_path=f"{field_path}[{index}]",
                    )
                    for index in range(length)
                ]
            if "array" in spec:
                inner, count = spec["array"]
                count = int(count)
                return [
                    self.read_value(
                        inner,
                        reader,
                        c_layout=c_layout,
                        type_name=type_name,
                        field_path=f"{field_path}[{index}]",
                    )
                    for index in range(count)
                ]
            if "tuple" in spec:
                return [
                    self.read_value(item, reader, c_layout=c_layout, field_path=f"{field_path}[{i}]")
                    for i, item in enumerate(spec["tuple"])
                ]
            raise DecodeError(f"spec de type non supportee: {spec!r}", field_path=field_path)
        except DecodeError:
            raise
        except (KeyError, TypeError, ValueError) as exc:
            raise DecodeError(
                str(exc), offset=reader.offset, type_name=type_name, field_path=field_path
            ) from exc

    def _read_struct(
        self,
        name: str,
        fields: Sequence[Mapping[str, Any]],
        reader: BorshReader,
        *,
        c_layout: bool,
        field_path: str,
    ) -> dict[str, Any]:
        start = reader.offset
        if c_layout:
            alignment = self._alignment({"defined": {"name": name}})
            reader.align(alignment, base=start)
        result: dict[str, Any] = {}
        for field_spec in fields:
            field_name = str(field_spec["name"])
            child_path = f"{field_path}.{field_name}"
            if c_layout:
                reader.align(self._alignment(field_spec["type"]), base=start)
            result[field_name] = self.read_value(
                field_spec["type"],
                reader,
                c_layout=c_layout,
                type_name=name,
                field_path=child_path,
            )
        if c_layout:
            reader.align(alignment, base=start)
        return result

    # -- Instructions -------------------------------------------------------

    def try_decode_instruction_data(self, data: bytes) -> DecodedInstruction | None:
        """Decode une instruction, ou ``None`` si le discriminator est inconnu."""
        if len(data) < 8:
            return None
        entry = self.instructions_by_discriminator.get(data[:8])
        if entry is None:
            return None
        reader = BorshReader(data, 8)
        args: dict[str, Any] = {}
        name = str(entry["name"])
        for arg_spec in entry.get("args", []):
            arg_name = str(arg_spec["name"])
            args[arg_name] = self.read_value(
                arg_spec["type"],
                reader,
                type_name=name,
                field_path=f"args.{arg_name}",
            )
        return DecodedInstruction(
            name=name,
            discriminator=data[:8],
            args=args,
            trailing_bytes=reader.remaining,
        )

    def decode_instruction_data(self, data: bytes) -> DecodedInstruction:
        """Decode une instruction DLMM ; leve si inconnue."""
        decoded = self.try_decode_instruction_data(data)
        if decoded is None:
            raise UnknownDiscriminatorError(data[:8], kind="instruction")
        return decoded

    # -- Events -------------------------------------------------------------

    def try_decode_event_data(self, data: bytes) -> DecodedEvent | None:
        """Decode un event Anchor (avec ou sans tag ``emit_cpi!``)."""
        offset = 0
        if data.startswith(ANCHOR_EVENT_CPI_TAG):
            offset = 8
        if len(data) < offset + 8:
            return None
        entry = self.events_by_discriminator.get(data[offset : offset + 8])
        if entry is None:
            return None
        name = str(entry["name"])
        fields_spec = entry.get("fields")
        if not fields_spec:
            type_entry = self.types.get(name)
            if type_entry is None:
                raise DecodeError(f"type d'event introuvable: {name}", type_name=name)
            fields_spec = type_entry.get("type", {}).get("fields", [])
        reader = BorshReader(data, offset + 8)
        fields: dict[str, Any] = {}
        for field_spec in fields_spec:
            field_name = str(field_spec["name"])
            fields[field_name] = self.read_value(
                field_spec["type"],
                reader,
                type_name=name,
                field_path=f"event.{field_name}",
            )
        return DecodedEvent(
            name=name,
            discriminator=data[offset : offset + 8],
            fields=fields,
            trailing_bytes=reader.remaining,
        )

    def decode_event_data(self, data: bytes) -> DecodedEvent:
        """Decode un event DLMM ; leve si inconnu."""
        decoded = self.try_decode_event_data(data)
        if decoded is None:
            offset = 8 if data.startswith(ANCHOR_EVENT_CPI_TAG) else 0
            raise UnknownDiscriminatorError(data[offset : offset + 8], kind="event")
        return decoded

    def decode_log_events(self, log_messages: Sequence[str]) -> list[_LogEvent]:
        """Extrait les events ``Program data:`` emis par le programme DLMM.

        La pile d'invocation est suivie pour ne pas confondre les ``Program
        data:`` d'autres programmes (par exemple Orca ou un routeur).
        """
        frames: list[str] = []
        top_index = -1
        result: list[_LogEvent] = []
        for log_index, line in enumerate(log_messages):
            text = str(line)
            # Les lignes "Program log:"/"Program data:" peuvent contenir
            # n'importe quel texte, y compris "invoke [" ou "success" ; il faut
            # les traiter avant les lignes de cycle de vie du programme.
            if text.startswith("Program data: "):
                if not frames or frames[-1] != self.program_id:
                    continue
                payload = text[len("Program data: ") :].strip()
                try:
                    data = base64.b64decode(payload, validate=True)
                except (binascii.Error, ValueError):
                    continue
                try:
                    decoded = self.try_decode_event_data(data)
                except DecodeError:
                    continue
                if decoded is not None:
                    result.append(
                        _LogEvent(
                            top_index=max(top_index, 0),
                            log_index=log_index,
                            event=decoded,
                        )
                    )
                continue
            if text.startswith(("Program log:", "Program return:")):
                continue
            if text.startswith("Program ") and " invoke [" in text:
                head = text[len("Program ") :]
                program_id, _, depth_text = head.partition(" invoke [")
                depth_text = depth_text.rstrip("]")
                try:
                    depth = int(depth_text)
                except ValueError:
                    depth = len(frames) + 1
                if depth == 1:
                    top_index += 1
                frames.append(program_id)
                continue
            if text.startswith("Program ") and (
                text.endswith(" success") or " failed:" in text or text.endswith(" failed")
            ):
                head = text[len("Program ") :]
                if " success" in head:
                    program_id = head.split(" success", 1)[0]
                else:
                    program_id = head.split(" failed", 1)[0]
                if frames and frames[-1] == program_id:
                    frames.pop()
                else:
                    for index in range(len(frames) - 1, -1, -1):
                        if frames[index] == program_id:
                            del frames[index:]
                            break
                continue
        return result

    # -- Comptes ------------------------------------------------------------

    def decode_account_data(
        self,
        account_name: str,
        data: bytes,
        *,
        has_discriminator: bool = True,
    ) -> dict[str, Any]:
        """Decode les octets d'un compte Anchor (layout C/bytemuck).

        Utile pour ``PositionV2``, ``BinArray`` ou ``LbPair`` quand l'appelant
        dispose du compte complet. Pour un ``BinArray`` RPC, ``data`` inclut
        normalement le discriminator Anchor de 8 octets.
        """
        entry = self.accounts.get(account_name)
        type_entry = self.types.get(account_name)
        if entry is None or type_entry is None:
            raise DecodeError(f"compte IDL inconnu: {account_name}", type_name=account_name)
        expected = entry["_discriminator"]
        if has_discriminator:
            if len(data) < 8:
                raise DecodeError("compte trop court pour le discriminator", offset=0)
            if data[:8] != expected:
                raise DecodeError(
                    f"discriminator de compte inattendu pour {account_name}: {data[:8].hex()}",
                    offset=0,
                    type_name=account_name,
                )
            offset = 8
        else:
            offset = 0
        reader = BorshReader(data, offset)
        fields = type_entry.get("type", {}).get("fields", [])
        decoded = self._read_struct(
            account_name,
            fields,
            reader,
            c_layout=True,
            field_path=f"account.{account_name}",
        )
        if reader.remaining > 0:
            decoded["_trailing_bytes"] = reader.remaining
        return decoded

    # -- Decodage des transactions -----------------------------------------

    def decode_transaction(
        self,
        transaction: Mapping[str, Any],
        *,
        include_failed: bool = False,
    ) -> list[dict[str, Any]]:
        """Decode une transaction et renvoie les evenements normalises."""
        return self.decode_transaction_detailed(
            transaction, include_failed=include_failed
        ).events

    def decode_transaction_detailed(
        self,
        transaction: Mapping[str, Any],
        *,
        include_failed: bool = False,
    ) -> DecodeReport:
        """Decode une transaction avec diagnostics et compteurs."""
        tx = _unwrap_transaction(transaction)
        report = DecodeReport()
        report.signature = _transaction_signature(tx)
        report.slot = _optional_int(tx.get("slot"))
        report.block_time = _optional_int(tx.get("blockTime", tx.get("block_time")))
        meta = _transaction_meta(tx)
        if meta.get("err") is not None and not include_failed:
            report.skipped_failed = True
            report.warnings.append("transaction en echec ignoree (meta.err != null)")
            return report

        message = _transaction_message(tx)
        account_keys = _all_account_keys(tx)
        if message is None:
            report.warnings.append("transaction sans message")
            return report
        # accountKeys peut etre vide dans certains exports d'archive qui
        # fournissent directement programId + pubkeys dans l'instruction.

        raws = _extract_instructions(tx, account_keys, report.warnings)
        drafts: list[_Draft] = []

        for raw in raws:
            if raw.program_id != self.program_id:
                continue
            data = raw.data
            if not data:
                continue
            event_decoded: DecodedEvent | None = None
            instruction_decoded: DecodedInstruction | None = None
            if data.startswith(ANCHOR_EVENT_CPI_TAG):
                try:
                    event_decoded = self.try_decode_event_data(data)
                except DecodeError as exc:
                    report.warnings.append(
                        f"event CPI illisible ix={_path_text(raw.path)}: {exc}"
                    )
                    continue
                if event_decoded is None:
                    report.warnings.append(
                        f"event CPI inconnu ix={_path_text(raw.path)}: "
                        f"{data[len(ANCHOR_EVENT_CPI_TAG):len(ANCHOR_EVENT_CPI_TAG) + 8].hex()}"
                    )
                    continue
            else:
                try:
                    instruction_decoded = self.try_decode_instruction_data(data)
                except DecodeError as exc:
                    report.warnings.append(
                        f"instruction illisible ix={_path_text(raw.path)}: {exc}"
                    )
                    continue
                if instruction_decoded is None:
                    # Peut etre un event sans tag (ancien emit!) ou un
                    # discriminator inconnu.
                    try:
                        event_decoded = self.try_decode_event_data(data)
                    except DecodeError as exc:
                        report.warnings.append(
                            f"event illisible ix={_path_text(raw.path)}: {exc}"
                        )
                        continue

            if event_decoded is not None:
                report.decoded_events += 1
                draft = self._event_draft(
                    event_decoded,
                    raw=raw,
                    kind="event_cpi",
                    account_keys=account_keys,
                )
                if draft is not None:
                    drafts.append(draft)
                else:
                    report.warnings.append(
                        f"event DLMM non normalise ix={_path_text(raw.path)}: "
                        f"{event_decoded.name}"
                    )
                continue

            if instruction_decoded is None:
                report.warnings.append(
                    f"discriminator DLMM inconnu ix={_path_text(raw.path)}: "
                    f"{data[:8].hex()}"
                )
                continue

            report.decoded_instructions += 1
            expected_remaining = _expected_remaining_accounts(instruction_decoded.args)
            resolved_accounts = [
                _resolve_account_slot(value, account_keys) for value in raw.account_indices
            ]
            accounts, remaining = _map_instruction_accounts(
                self.instructions[instruction_decoded.name].get("accounts", []),
                resolved_accounts,
                self.program_id,
                expected_remaining=expected_remaining,
            )
            event_type = INSTRUCTION_EVENT_TYPES.get(instruction_decoded.name)
            if event_type is None:
                continue
            event = self._normalize_instruction(
                instruction_decoded,
                accounts,
                event_type=event_type,
                report=report,
            )
            if event is None:
                continue
            draft = _Draft(
                event=event,
                top_index=raw.top_index,
                path=raw.path,
                parent_path=raw.parent_path,
                order=_order_for(raw, log_index=None),
                kind="instruction",
                family=event_type,
                event_names=[],
            )
            draft.event.instruction_name = instruction_decoded.name
            draft.event.event_name = None
            draft.event.source = "instruction"
            draft.event.ix_path = list(raw.path)
            details = draft.event.raw
            instruction_raw: dict[str, Any] = {
                "source": "instruction",
                "name": instruction_decoded.name,
                "ix_path": list(raw.path),
                "parent_path": list(raw.parent_path) if raw.parent_path else None,
                "stack_height": raw.stack_height,
                "args": instruction_decoded.args,
                "accounts": accounts,
                "remaining_accounts": remaining,
                "trailing_bytes": instruction_decoded.trailing_bytes,
            }
            if details:
                instruction_raw["details"] = details
            draft.event.raw = {"instruction": instruction_raw}
            drafts.append(draft)

        # Events ecrits dans les logs Anchor.
        logs = meta.get("logMessages") or meta.get("log_messages") or []
        if logs:
            try:
                log_events = self.decode_log_events(logs)
            except Exception as exc:  # noqa: BLE001 - les logs ne doivent jamais bloquer
                report.warnings.append(f"logs illisibles: {exc}")
                log_events = []
            for log_event in log_events:
                report.decoded_events += 1
                draft = self._event_draft(
                    log_event.event,
                    raw=None,
                    kind="log",
                    top_index=log_event.top_index,
                    log_index=log_event.log_index,
                    account_keys=account_keys,
                )
                if draft is not None:
                    drafts.append(draft)
                else:
                    report.warnings.append(
                        f"event DLMM non normalise (log {log_event.log_index}): "
                        f"{log_event.event.name}"
                    )

        drafts = _deduplicate_events(drafts)
        # Le contexte est complete avant la fusion : les instructions
        # consommees par un event ne sont plus presentes ensuite.
        _fill_context_from_instructions(drafts)
        merged = _merge_events_and_instructions(drafts)
        for draft in merged:
            draft.event.signature = report.signature
            draft.event.slot = report.slot
            draft.event.block_time = report.block_time
        report.events = _finalize_events(merged)
        return report

    # -- Normalisation: events ---------------------------------------------

    def _event_draft(
        self,
        decoded: DecodedEvent,
        *,
        raw: _RawInstruction | None,
        kind: str,
        account_keys: Sequence[str],
        top_index: int | None = None,
        log_index: int | None = None,
    ) -> _Draft | None:
        event_type = EVENT_EVENT_TYPES.get(decoded.name)
        if event_type is None:
            return None
        if raw is not None:
            top = raw.top_index
            path = raw.path
            parent = raw.parent_path
            raw_accounts = [
                _resolve_account_slot(index, account_keys) for index in raw.account_indices
            ]
            event_raw = {
                "source": "event_cpi",
                "name": decoded.name,
                "ix_path": list(path),
                "parent_path": list(parent) if parent else None,
                "fields": decoded.fields,
                "accounts": raw_accounts,
                "trailing_bytes": decoded.trailing_bytes,
            }
            order = _order_for(raw, log_index=None)
        else:
            assert top_index is not None
            top = top_index
            path = (top,)
            parent = (top,)
            event_raw = {
                "source": "log",
                "name": decoded.name,
                "ix_path": [top],
                "parent_path": [top],
                "log_index": log_index,
                "fields": decoded.fields,
                "trailing_bytes": decoded.trailing_bytes,
            }
            order = (top, 1, 10**9 + (log_index or 0))
        event = self._normalize_event(decoded.name, decoded.fields, event_type=event_type)
        event.signature = None
        event.slot = None
        event.block_time = None
        draft = _Draft(
            event=event,
            top_index=top,
            path=path,
            parent_path=parent,
            order=order,
            kind=kind,
            family=_family_for_event_name(decoded.name),
            event_names=[decoded.name],
        )
        event.event_name = decoded.name
        event.source = "event" if kind == "event_cpi" else "log"
        event.ix_path = list(path)
        event.log_index = log_index
        details = event.raw
        event.raw = {"event": event_raw}
        if details:
            event.raw["details"] = details
        return draft

    def _normalize_event(
        self, name: str, fields: Mapping[str, Any], *, event_type: str
    ) -> NormalizedEvent:
        event = _empty_event(event_type)
        f = fields

        if name in ("Swap", "Swap2Evt"):
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "from")
            event.bin_start = _get_int(f, "start_bin_id")
            event.bin_end = _get_int(f, "end_bin_id")
            event.amount_in = _get_int(f, "amount_in")
            event.amount_out = _get_int(f, "amount_out")
            event.active_bin_after = _get_int(f, "end_bin_id")
            event.swap_for_y = _get_bool(f, "swap_for_y")
            event.fee_bps = _get_int(f, "fee_bps")
            event.protocol_fee = _get_int(f, "protocol_fee")
            event.host_fee = _get_int(f, "host_fee")
            if name == "Swap":
                event.fee = _get_int(f, "fee")
            else:
                event.fee = _sum_optional(
                    _get_int(f, "mm_fee"),
                    _get_int(f, "limit_order_fee"),
                    _get_int(f, "protocol_fee"),
                )
                event.amount_left = _get_int(f, "amount_left")
            return event

        if name == "AddLiquidity":
            amounts = f.get("amounts") or []
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "from")
            event.position = _get_str(f, "position")
            event.amount_x = _first_int(amounts, 0)
            event.amount_y = _first_int(amounts, 1)
            event.active_bin_after = _get_int(f, "active_bin_id")
            return event

        if name == "RemoveLiquidity":
            amounts = f.get("amounts") or []
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "from")
            event.position = _get_str(f, "position")
            event.amount_x = _first_int(amounts, 0)
            event.amount_y = _first_int(amounts, 1)
            event.active_bin_after = _get_int(f, "active_bin_id")
            return event

        if name in ("ClaimFee", "ClaimFee2"):
            event.pool = _get_str(f, "lb_pair")
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            event.amount_x = _get_int(f, "fee_x")
            event.amount_y = _get_int(f, "fee_y")
            event.active_bin_after = _get_int(f, "active_bin_id")
            return event

        if name in ("ClaimReward", "ClaimReward2"):
            event.pool = _get_str(f, "lb_pair")
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            event.reward_index = _get_int(f, "reward_index")
            event.reward_amount = _get_int(f, "total_reward")
            event.active_bin_after = _get_int(f, "active_bin_id")
            return event

        if name == "PositionCreate":
            event.pool = _get_str(f, "lb_pair")
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            return event

        if name == "PositionClose":
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            return event

        if name in ("IncreasePositionLength", "DecreasePositionLength"):
            event.pool = _get_str(f, "lb_pair")
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            length = _get_int(f, "length_to_add", "length_to_remove")
            event.width = length
            return event

        if name == "Rebalancing":
            event.pool = _get_str(f, "lb_pair")
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            event.active_bin_after = _get_int(f, "active_bin_id")
            event.old_lower_bin = _get_int(f, "old_min_id")
            event.old_upper_bin = _get_int(f, "old_max_id")
            event.new_lower_bin = _get_int(f, "new_min_id")
            event.new_upper_bin = _get_int(f, "new_max_id")
            event.lower_bin = event.new_lower_bin
            event.upper_bin = event.new_upper_bin
            event.bin_start = event.old_lower_bin
            event.bin_end = event.old_upper_bin
            event.amount_x_withdrawn = _get_int(f, "x_withdrawn_amount")
            event.amount_y_withdrawn = _get_int(f, "y_withdrawn_amount")
            event.amount_x_added = _get_int(f, "x_added_amount")
            event.amount_y_added = _get_int(f, "y_added_amount")
            event.amount_x = event.amount_x_added
            event.amount_y = event.amount_y_added
            event.fee_x = _get_int(f, "x_fee_amount")
            event.fee_y = _get_int(f, "y_fee_amount")
            return event

        if name == "GoToABin":
            event.pool = _get_str(f, "lb_pair")
            event.bin_start = _get_int(f, "from_bin_id")
            event.bin_end = _get_int(f, "to_bin_id")
            event.bin_id = _get_int(f, "to_bin_id")
            event.active_bin_after = _get_int(f, "to_bin_id")
            return event

        if name == "CompositionFee":
            event.owner = _get_str(f, "from")
            event.bin_id = _get_int(f, "bin_id")
            event.amount_x = _get_int(f, "token_x_fee_amount")
            event.amount_y = _get_int(f, "token_y_fee_amount")
            event.protocol_fee_x = _get_int(f, "protocol_token_x_fee_amount")
            event.protocol_fee_y = _get_int(f, "protocol_token_y_fee_amount")
            return event

        if name == "LbPairCreate":
            event.pool = _get_str(f, "lb_pair")
            event.raw["token_x"] = _get_str(f, "token_x")
            event.raw["token_y"] = _get_str(f, "token_y")
            event.raw["bin_step"] = _get_int(f, "bin_step")
            return event

        if name == "PlaceLimitOrderEvt":
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "owner")
            event.limit_order = _get_str(f, "limit_order")
            event.active_bin_after = _get_int(f, "active_id")
            params = f.get("params") or {}
            bins = params.get("bins") or []
            bin_ids = [_get_int(item, "id") for item in bins if isinstance(item, Mapping)]
            bin_ids = [item for item in bin_ids if item is not None]
            if bin_ids:
                event.bin_start = min(bin_ids)
                event.bin_end = max(bin_ids)
                event.lower_bin = event.bin_start
                event.upper_bin = event.bin_end
            amount = sum(
                _get_int(item, "amount") or 0
                for item in bins
                if isinstance(item, Mapping)
            )
            if params.get("is_ask_side") is True:
                event.amount_x = amount
            elif params.get("is_ask_side") is False:
                event.amount_y = amount
            return event

        if name == "CancelLimitOrderEvt":
            amounts = f.get("amounts") or []
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "from")
            event.limit_order = _get_str(f, "limit_order")
            event.amount_x = _first_int(amounts, 0)
            event.amount_y = _first_int(amounts, 1)
            event.active_bin_after = _get_int(f, "active_id")
            bins = [item for item in (f.get("bins") or []) if isinstance(item, int)]
            if bins:
                event.bin_start = min(bins)
                event.bin_end = max(bins)
                event.lower_bin = event.bin_start
                event.upper_bin = event.bin_end
            return event

        if name == "CloseLimitOrderEvt":
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "owner")
            event.limit_order = _get_str(f, "limit_order")
            return event

        if name == "FundReward":
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "funder")
            event.reward_index = _get_int(f, "reward_index")
            event.reward_amount = _get_int(f, "amount")
            return event

        if name == "InitializeReward":
            event.pool = _get_str(f, "lb_pair")
            event.owner = _get_str(f, "funder")
            event.reward_index = _get_int(f, "reward_index")
            event.raw["reward_mint"] = _get_str(f, "reward_mint")
            event.raw["reward_duration"] = _get_int(f, "reward_duration")
            return event

        if name == "WithdrawIneligibleReward":
            event.pool = _get_str(f, "lb_pair")
            event.reward_amount = _get_int(f, "amount")
            event.raw["reward_mint"] = _get_str(f, "reward_mint")
            return event

        if name == "UpdateRewardDuration":
            event.pool = _get_str(f, "lb_pair")
            event.reward_index = _get_int(f, "reward_index")
            event.raw["old_reward_duration"] = _get_int(f, "old_reward_duration")
            event.raw["new_reward_duration"] = _get_int(f, "new_reward_duration")
            return event

        if name == "UpdateRewardFunder":
            event.pool = _get_str(f, "lb_pair")
            event.reward_index = _get_int(f, "reward_index")
            event.owner = _get_str(f, "new_funder")
            return event

        if name == "UpdatePositionOperator":
            event.position = _get_str(f, "position")
            event.raw["old_operator"] = _get_str(f, "old_operator")
            event.raw["new_operator"] = _get_str(f, "new_operator")
            return event

        if name == "UpdatePositionLockReleasePoint":
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "sender")
            event.raw["new_lock_release_point"] = _get_int(f, "new_lock_release_point")
            return event

        if name == "SetPositionPermissionlessOperationBitsEvt":
            event.position = _get_str(f, "position")
            event.owner = _get_str(f, "owner")
            event.raw["old_bits"] = _get_int(f, "old_bits")
            event.raw["new_bits"] = _get_int(f, "new_bits")
            return event

        if name in ("FeeParameterUpdate", "DynamicFeeParameterUpdate"):
            event.pool = _get_str(f, "lb_pair")
            return event

        if name == "IncreaseObservation":
            event.raw["oracle"] = _get_str(f, "oracle")
            event.raw["new_observation_length"] = _get_int(f, "new_observation_length")
            return event

        # Fallback generique : conserve les champs utiles sans inventer.
        event.pool = _get_str(f, "lb_pair")
        event.position = _get_str(f, "position")
        event.owner = _first_str(f.get("owner"), f.get("from"), f.get("funder"), f.get("sender"))
        event.amount_x = _get_int(f, "amount_x", "fee_x")
        event.amount_y = _get_int(f, "amount_y", "fee_y")
        event.amount_in = _get_int(f, "amount_in")
        event.amount_out = _get_int(f, "amount_out")
        return event

    # -- Normalisation: instructions ---------------------------------------

    def _normalize_instruction(
        self,
        decoded: DecodedInstruction,
        accounts: Mapping[str, str | None],
        *,
        event_type: str,
        report: DecodeReport,
    ) -> NormalizedEvent | None:
        args = decoded.args
        event = _empty_event(event_type)
        accounts = accounts or {}
        pool = accounts.get("lb_pair") or accounts.get("pool")
        position = accounts.get("position")
        owner = _first_str(
            accounts.get("owner"),
            accounts.get("sender"),
            accounts.get("user"),
            accounts.get("payer"),
            accounts.get("funder"),
        )
        event.pool = pool
        event.position = position
        event.owner = owner

        if event_type == "swap":
            event.amount_in = _get_int(args, "amount_in")
            event.amount_out = _get_int(args, "out_amount")
            event.owner = _first_str(accounts.get("user"), accounts.get("sender"), owner)
            return event

        if event_type == "add_liquidity":
            params = args.get("liquidity_parameter") or args.get("parameter") or {}
            if isinstance(params, Mapping):
                event.amount_x = _get_int(params, "amount_x")
                event.amount_y = _get_int(params, "amount_y")
                _apply_add_liquidity_range(event, params)
            return event

        if event_type == "remove_liquidity":
            if "from_bin_id" in args or "to_bin_id" in args:
                event.lower_bin = _get_int(args, "from_bin_id")
                event.upper_bin = _get_int(args, "to_bin_id")
                event.bin_start = event.lower_bin
                event.bin_end = event.upper_bin
                event.raw["bps_to_remove"] = _get_int(args, "bps_to_remove")
            else:
                removals = args.get("bin_liquidity_removal") or []
                bin_ids = [
                    _get_int(item, "bin_id")
                    for item in removals
                    if isinstance(item, Mapping)
                ]
                bin_ids = [item for item in bin_ids if item is not None]
                if bin_ids:
                    event.lower_bin = min(bin_ids)
                    event.upper_bin = max(bin_ids)
                    event.bin_start = event.lower_bin
                    event.bin_end = event.upper_bin
            return event

        if event_type == "claim_fee":
            event.raw["min_bin_id"] = _get_int(args, "min_bin_id")
            event.raw["max_bin_id"] = _get_int(args, "max_bin_id")
            return event

        if event_type == "claim_reward":
            event.reward_index = _get_int(args, "reward_index")
            event.raw["min_bin_id"] = _get_int(args, "min_bin_id")
            event.raw["max_bin_id"] = _get_int(args, "max_bin_id")
            return event

        if event_type == "position_create":
            lower = _get_int(args, "lower_bin_id")
            width = _get_int(args, "width")
            event.lower_bin = lower
            event.width = width
            if lower is not None and width is not None:
                event.upper_bin = lower + width - 1
            event.raw["fee_owner"] = accounts.get("fee_owner")
            return event

        if event_type == "position_close":
            return event

        if event_type == "position_resize":
            event.width = _get_int(args, "length_to_add", "length_to_remove")
            event.raw["side"] = _get_int(args, "side")
            return event

        if event_type == "bin_array_init":
            index = _get_int(args, "index")
            event.bin_array = accounts.get("bin_array")
            event.bin_array_index = index
            if index is not None:
                event.bin_start = index * BINS_PER_BIN_ARRAY
                event.bin_end = event.bin_start + BINS_PER_BIN_ARRAY - 1
            return event

        if event_type == "bin_array_close":
            event.bin_array = accounts.get("bin_array")
            return event

        if event_type == "bin_array_bitmap_init":
            return event

        if event_type == "go_to_bin":
            bin_id = _get_int(args, "bin_id")
            event.bin_id = bin_id
            event.active_bin_after = bin_id
            return event

        if event_type == "rebalance":
            params = args.get("params") or {}
            if isinstance(params, Mapping):
                active_id = _get_int(params, "active_id")
                event.active_bin_after = active_id
                removes = params.get("removes") or []
                adds = params.get("adds") or []
                remove_bins = [
                    _get_int(item, "min_bin_id")
                    for item in removes
                    if isinstance(item, Mapping)
                ] + [
                    _get_int(item, "max_bin_id")
                    for item in removes
                    if isinstance(item, Mapping)
                ]
                remove_bins = [item for item in remove_bins if item is not None]
                if remove_bins:
                    event.old_lower_bin = min(remove_bins)
                    event.old_upper_bin = max(remove_bins)
                    event.bin_start = event.old_lower_bin
                    event.bin_end = event.old_upper_bin
                if active_id is not None:
                    add_ids: list[int] = []
                    for item in adds:
                        if not isinstance(item, Mapping):
                            continue
                        min_delta = _get_int(item, "min_delta_id")
                        max_delta = _get_int(item, "max_delta_id")
                        if min_delta is not None:
                            add_ids.append(active_id + min_delta)
                        if max_delta is not None:
                            add_ids.append(active_id + max_delta)
                    if add_ids:
                        event.new_lower_bin = min(add_ids)
                        event.new_upper_bin = max(add_ids)
                        event.lower_bin = event.new_lower_bin
                        event.upper_bin = event.new_upper_bin
            return event

        if event_type == "pool_create":
            event.raw["active_id"] = _get_int(args, "active_id")
            event.raw["bin_step"] = _get_int(args, "bin_step")
            return event

        if event_type == "pool_status_update":
            event.raw["status"] = _get_int(args, "status")
            return event

        if event_type in ("pool_config_update",):
            event.raw["args"] = dict(args)
            return event

        if event_type == "fee_parameter_update":
            event.raw["args"] = dict(args)
            return event

        if event_type == "fee_update":
            event.raw["args"] = dict(args)
            return event

        if event_type == "reward_fund":
            event.reward_index = _get_int(args, "reward_index")
            event.reward_amount = _get_int(args, "amount")
            event.owner = accounts.get("funder") or event.owner
            return event

        if event_type == "reward_init":
            event.reward_index = _get_int(args, "reward_index")
            event.owner = accounts.get("funder") or event.owner
            event.raw["args"] = dict(args)
            return event

        if event_type == "reward_withdraw":
            event.reward_index = _get_int(args, "reward_index")
            return event

        if event_type == "reward_update":
            event.reward_index = _get_int(args, "reward_index")
            event.raw["args"] = dict(args)
            return event

        if event_type == "place_limit_order":
            event.limit_order = accounts.get("limit_order")
            params = args.get("params") or {}
            if isinstance(params, Mapping):
                bins = params.get("bins") or []
                bin_ids = [
                    _get_int(item, "id") for item in bins if isinstance(item, Mapping)
                ]
                bin_ids = [item for item in bin_ids if item is not None]
                if bin_ids:
                    event.bin_start = min(bin_ids)
                    event.bin_end = max(bin_ids)
                    event.lower_bin = event.bin_start
                    event.upper_bin = event.bin_end
                amount = sum(
                    _get_int(item, "amount") or 0
                    for item in bins
                    if isinstance(item, Mapping)
                )
                if params.get("is_ask_side") is True:
                    event.amount_x = amount
                elif params.get("is_ask_side") is False:
                    event.amount_y = amount
            return event

        if event_type == "cancel_limit_order":
            event.limit_order = accounts.get("limit_order")
            bins = [item for item in (args.get("bins") or []) if isinstance(item, int)]
            if bins:
                event.bin_start = min(bins)
                event.bin_end = max(bins)
                event.lower_bin = event.bin_start
                event.upper_bin = event.bin_end
            return event

        if event_type == "close_limit_order":
            event.limit_order = accounts.get("limit_order")
            return event

        if event_type in ("withdraw_protocol_fee", "zap_protocol_fee"):
            event.raw["args"] = dict(args)
            return event

        if event_type == "position_operator_update":
            event.owner = _first_str(accounts.get("owner"), accounts.get("operator"), owner)
            return event

        if event_type == "position_lock_update":
            return event

        if event_type == "position_permission_update":
            event.raw["new_bits"] = _get_int(args, "bits")
            return event

        if event_type == "oracle_update":
            event.raw["oracle"] = accounts.get("oracle")
            event.raw["args"] = dict(args)
            return event

        # Type normalise mais instruction non detaillee.
        report.warnings.append(
            f"normalisation d'instruction non implementee: {decoded.name} -> {event_type}"
        )
        return event

    def decode_account(self, account_name: str, data: bytes) -> dict[str, Any]:
        """Alias court de :meth:`decode_account_data`."""
        return self.decode_account_data(account_name, data)


# ---------------------------------------------------------------------------
# Helpers de normalisation
# ---------------------------------------------------------------------------


def _empty_event(event_type: str) -> NormalizedEvent:
    return NormalizedEvent(
        event_type=event_type,
        signature=None,
        slot=None,
        block_time=None,
    )


def _get_int(mapping: Mapping[str, Any] | None, *names: str) -> int | None:
    if not isinstance(mapping, Mapping):
        return None
    for name in names:
        value = mapping.get(name)
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            return int(value)
        if isinstance(value, str):
            try:
                return int(value, 0)
            except ValueError:
                continue
    return None


def _first_int(values: Any, index: int) -> int | None:
    if isinstance(values, Sequence) and not isinstance(values, (str, bytes)):
        if 0 <= index < len(values):
            value = values[index]
            if isinstance(value, int) and not isinstance(value, bool):
                return int(value)
    return None


def _get_str(mapping: Mapping[str, Any] | None, *names: str) -> str | None:
    if not isinstance(mapping, Mapping):
        return None
    for name in names:
        value = mapping.get(name)
        if isinstance(value, str):
            return value
    return None


def _first_str(*values: Any) -> str | None:
    for value in values:
        if isinstance(value, str):
            return value
    return None


def _get_bool(mapping: Mapping[str, Any] | None, *names: str) -> bool | None:
    if not isinstance(mapping, Mapping):
        return None
    for name in names:
        value = mapping.get(name)
        if isinstance(value, bool):
            return value
    return None


def _sum_optional(*values: int | None) -> int | None:
    if all(value is None for value in values):
        return None
    return sum(value or 0 for value in values)


def _apply_add_liquidity_range(event: NormalizedEvent, params: Mapping[str, Any]) -> None:
    """Remplit lower/upper depuis les distributions d'un add_liquidity."""
    bin_ids: list[int] = []
    distribution = params.get("bin_liquidity_dist")
    if isinstance(distribution, Sequence) and not isinstance(distribution, (str, bytes)):
        for item in distribution:
            if isinstance(item, Mapping):
                bin_id = _get_int(item, "bin_id")
                if bin_id is not None:
                    bin_ids.append(bin_id)
    strategy = params.get("strategy_parameters")
    if isinstance(strategy, Mapping):
        min_bin = _get_int(strategy, "min_bin_id")
        max_bin = _get_int(strategy, "max_bin_id")
        if min_bin is not None:
            bin_ids.append(min_bin)
        if max_bin is not None:
            bin_ids.append(max_bin)
    bins = params.get("bins")
    if isinstance(bins, Sequence) and not isinstance(bins, (str, bytes)):
        for item in bins:
            if isinstance(item, Mapping):
                bin_id = _get_int(item, "bin_id")
                if bin_id is not None:
                    bin_ids.append(bin_id)
    if bin_ids:
        event.lower_bin = min(bin_ids)
        event.upper_bin = max(bin_ids)
        event.bin_start = event.lower_bin
        event.bin_end = event.upper_bin


# ---------------------------------------------------------------------------
# Extraction de la transaction
# ---------------------------------------------------------------------------


def _unwrap_transaction(transaction: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(transaction, Mapping):
        raise TypeError("decode_transaction attend un objet JSON de transaction")
    if "result" in transaction:
        result = transaction["result"]
        if isinstance(result, Mapping):
            return result
        raise TypeError("la reponse RPC ne contient pas de transaction unique")
    return transaction


def _transaction_meta(tx: Mapping[str, Any]) -> Mapping[str, Any]:
    meta = tx.get("meta")
    return meta if isinstance(meta, Mapping) else {}


def _transaction_message(tx: Mapping[str, Any]) -> Mapping[str, Any] | None:
    inner = tx.get("transaction")
    if isinstance(inner, Mapping):
        message = inner.get("message")
        if isinstance(message, Mapping):
            return message
    message = tx.get("message")
    if isinstance(message, Mapping):
        return message
    if "accountKeys" in tx or "staticAccountKeys" in tx:
        return tx
    return None


def _transaction_signature(tx: Mapping[str, Any]) -> str | None:
    signature = tx.get("signature")
    if isinstance(signature, str):
        return signature
    inner = tx.get("transaction")
    if isinstance(inner, Mapping):
        signatures = inner.get("signatures")
        if isinstance(signatures, Sequence) and signatures:
            first = signatures[0]
            if isinstance(first, str):
                return first
    signatures = tx.get("signatures")
    if isinstance(signatures, Sequence) and signatures:
        first = signatures[0]
        if isinstance(first, str):
            return first
    return None


def _all_account_keys(tx: Mapping[str, Any]) -> list[str]:
    """Concatene les comptes statiques et les adresses chargees (v0)."""
    message = _transaction_message(tx) or {}
    raw_keys = (
        message.get("accountKeys")
        or message.get("staticAccountKeys")
        or message.get("account_keys")
        or message.get("static_account_keys")
        or []
    )
    keys: list[str] = []
    for entry in raw_keys:
        if isinstance(entry, str):
            keys.append(entry)
        elif isinstance(entry, Mapping):
            pubkey = entry.get("pubkey")
            if isinstance(pubkey, str):
                keys.append(pubkey)
        else:
            keys.append(str(entry))
    meta = _transaction_meta(tx)
    loaded = meta.get("loadedAddresses") or meta.get("loaded_addresses") or {}
    if isinstance(loaded, Mapping):
        for field_name in ("writable", "readonly"):
            values = loaded.get(field_name) or []
            if isinstance(values, Sequence):
                keys.extend(str(value) for value in values)
    return keys


def _resolve_account_index(value: Any, account_keys: Sequence[str]) -> str | None:
    if isinstance(value, int):
        if 0 <= value < len(account_keys):
            return account_keys[value]
        return None
    if isinstance(value, str):
        return value
    if isinstance(value, Mapping):
        pubkey = value.get("pubkey")
        if isinstance(pubkey, str):
            return pubkey
    return None


def _resolve_account_slot(value: Any, account_keys: Sequence[str]) -> str:
    """Resout un index/objet/pubkey d'instruction en adresse."""
    resolved = _resolve_account_index(value, account_keys)
    if resolved is not None:
        return resolved
    return str(value)


def _extract_instructions(
    tx: Mapping[str, Any],
    account_keys: Sequence[str],
    warnings: list[str],
) -> list[_RawInstruction]:
    message = _transaction_message(tx) or {}
    top_instructions = message.get("instructions") or []
    result: list[_RawInstruction] = []

    for index, raw_ix in enumerate(top_instructions):
        if not isinstance(raw_ix, Mapping):
            continue
        direct_program = raw_ix.get("programId")
        program_id = (
            direct_program
            if isinstance(direct_program, str)
            else _resolve_account_index(raw_ix.get("programIdIndex"), account_keys)
        )
        if program_id is None:
            warnings.append(f"programIdIndex non resolu pour l'instruction top {index}")
            continue
        accounts = [
            item
            for item in (raw_ix.get("accounts") or [])
            if isinstance(item, (int, str, Mapping))
        ]
        try:
            data = decode_data_field(raw_ix.get("data", b""))
        except (TypeError, ValueError) as exc:
            warnings.append(f"data illisible pour l'instruction top {index}: {exc}")
            data = b""
        result.append(
            _RawInstruction(
                path=(index,),
                parent_path=None,
                top_index=index,
                inner_index=None,
                stack_height=1,
                program_id=program_id,
                account_indices=accounts,
                data=data,
            )
        )

    meta = _transaction_meta(tx)
    inner_groups = meta.get("innerInstructions") or meta.get("inner_instructions") or []
    groups: list[tuple[int, Sequence[Any]]] = []
    for group in inner_groups:
        if not isinstance(group, Mapping):
            continue
        top_index = _optional_int(group.get("index"))
        instructions = group.get("instructions") or []
        if top_index is None or not isinstance(instructions, Sequence):
            continue
        groups.append((top_index, instructions))
    groups.sort(key=lambda item: item[0])

    for top_index, instructions in groups:
        stack: list[tuple[int, tuple[int, ...]]] = []
        for inner_index, raw_ix in enumerate(instructions):
            if not isinstance(raw_ix, Mapping):
                continue
            direct_program = raw_ix.get("programId")
            program_id = (
                direct_program
                if isinstance(direct_program, str)
                else _resolve_account_index(raw_ix.get("programIdIndex"), account_keys)
            )
            if program_id is None:
                warnings.append(
                    f"programIdIndex non resolu pour ix interne ({top_index},{inner_index})"
                )
                continue
            path = (top_index, inner_index)
            stack_height = _optional_int(raw_ix.get("stackHeight"))
            height = stack_height if stack_height is not None else 2
            while stack and stack[-1][0] >= height:
                stack.pop()
            parent_path = stack[-1][1] if stack else (top_index,)
            accounts = [
                item
                for item in (raw_ix.get("accounts") or [])
                if isinstance(item, (int, str, Mapping))
            ]
            try:
                data = decode_data_field(raw_ix.get("data", b""))
            except (TypeError, ValueError) as exc:
                warnings.append(f"data illisible pour ix interne {_path_text(path)}: {exc}")
                data = b""
            result.append(
                _RawInstruction(
                    path=path,
                    parent_path=parent_path,
                    top_index=top_index,
                    inner_index=inner_index,
                    stack_height=height,
                    program_id=program_id,
                    account_indices=accounts,
                    data=data,
                )
            )
            stack.append((height, path))
    return result


def _path_text(path: Sequence[int]) -> str:
    return ".".join(str(item) for item in path)


def _order_for(raw: _RawInstruction, *, log_index: int | None) -> tuple[int, int, int]:
    if log_index is not None:
        return (raw.top_index, 1, 10**9 + log_index)
    return (raw.top_index, 0, raw.inner_index if raw.inner_index is not None else -1)


def _optional_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value, 0)
        except ValueError:
            return None
    return None


# ---------------------------------------------------------------------------
# Mapping des comptes d'instruction
# ---------------------------------------------------------------------------


def _expected_remaining_accounts(args: Mapping[str, Any]) -> int | None:
    info = args.get("remaining_accounts_info")
    if not isinstance(info, Mapping):
        return None
    slices = info.get("slices")
    if not isinstance(slices, Sequence):
        return None
    total = 0
    for item in slices:
        if isinstance(item, Mapping):
            length = item.get("length")
            if isinstance(length, int):
                total += length
    return total


def _map_instruction_accounts(
    declared: Sequence[Mapping[str, Any]],
    actual: Sequence[str],
    program_id: str,
    *,
    expected_remaining: int | None = None,
) -> tuple[dict[str, str | None], list[str]]:
    """Mappe les comptes declares aux comptes reels.

    Gere les comptes optionnels absents (placeholder = adresse du programme,
    ou omission) et les ``remaining accounts`` ajoutes apres la liste declaree.
    """
    if not declared:
        return {}, list(actual)
    if not actual:
        return {str(slot.get("name")): None for slot in declared}, []

    declared_list = list(declared)
    n_declared = len(declared_list)
    n_actual = len(actual)

    candidates: list[tuple[int, list[str | None], int]] = []

    def is_optional(slot: Mapping[str, Any]) -> bool:
        return bool(slot.get("optional") or slot.get("isOptional"))

    def consider(mapping: list[str | None], skipped: int) -> None:
        extras = n_actual - len(mapping) + skipped
        if extras < 0:
            return
        if expected_remaining is not None and extras < expected_remaining:
            return
        score = 0
        for slot, key in zip(declared_list, mapping):
            name = str(slot.get("name"))
            if name == "program":
                if key != program_id:
                    return
                score += 10_000
            elif name in ("event_authority", "eventAuthority"):
                if key == program_id:
                    return
                score += 1_000
            elif key == program_id:
                score -= 500
            if is_optional(slot) and key is not None:
                score += 1
        score -= skipped * 3
        if expected_remaining is not None:
            score += 1_000 if extras == expected_remaining else 0
        score -= extras
        candidates.append((score, list(mapping), extras))

    def recurse(slot_index: int, account_index: int, mapping: list[str | None], skipped: int) -> None:
        if slot_index == n_declared:
            consider(mapping, skipped)
            return
        slot = declared_list[slot_index]
        if is_optional(slot):
            # Option 1: compte absent.
            mapping.append(None)
            recurse(slot_index + 1, account_index, mapping, skipped + 1)
            mapping.pop()
            # Option 2: compte present (ou placeholder programme).
            if account_index < n_actual:
                key = actual[account_index]
                mapping.append(None if key == program_id else key)
                recurse(slot_index + 1, account_index + 1, mapping, skipped)
                mapping.pop()
        else:
            if account_index >= n_actual:
                return
            key = actual[account_index]
            name = str(slot.get("name"))
            if name == "program" and key != program_id:
                return
            if name in ("event_authority", "eventAuthority") and key == program_id:
                return
            mapping.append(key)
            recurse(slot_index + 1, account_index + 1, mapping, skipped)
            mapping.pop()

    recurse(0, 0, [], 0)
    if not candidates:
        # Repli : mapping positionnel direct, en marquant les placeholders.
        mapping = [
            None if key == program_id and is_optional(declared_list[index]) else key
            for index, key in enumerate(actual[:n_declared])
        ]
        result = {
            str(slot.get("name")): mapping[index] if index < len(mapping) else None
            for index, slot in enumerate(declared_list)
        }
        return result, list(actual[n_declared:])

    candidates.sort(key=lambda item: item[0], reverse=True)
    _, best, extras = candidates[0]
    result = {
        str(slot.get("name")): best[index] if index < len(best) else None
        for index, slot in enumerate(declared_list)
    }
    return result, list(actual[n_actual - extras :])


# ---------------------------------------------------------------------------
# Deduplication, fusion et tri
# ---------------------------------------------------------------------------


def _core_fingerprint(event: NormalizedEvent) -> tuple[Any, ...]:
    return (
        event.pool,
        event.position,
        event.owner,
        event.amount_in,
        event.amount_out,
        event.amount_x,
        event.amount_y,
        event.reward_index,
        event.reward_amount,
    )


def _event_payload_signature(draft: _Draft) -> tuple[Any, ...]:
    return (draft.event.event_name, _core_fingerprint(draft.event))


def _merge_event_values(target: NormalizedEvent, source: NormalizedEvent) -> None:
    """Complete ``target`` avec les champs non nuls de ``source``."""
    for field_name in EVENT_SCHEMA_FIELDS + EVENT_EXTRA_FIELDS:
        if field_name in ("raw", "signature", "slot", "block_time", "event_type"):
            continue
        if getattr(target, field_name) is None:
            value = getattr(source, field_name)
            if value is not None:
                setattr(target, field_name, value)


def _deduplicate_events(drafts: list[_Draft]) -> list[_Draft]:
    """Dedup events legacy/recents et logs/CPI pour une meme operation."""
    # 1) Dedup intra-famille (Swap + Swap2Evt, ClaimFee + ClaimFee2, ...).
    kept: list[_Draft] = []
    family_index: dict[tuple[Any, ...], int] = {}
    for draft in drafts:
        if draft.kind not in ("event_cpi", "log"):
            kept.append(draft)
            continue
        family = draft.family
        if family is None:
            kept.append(draft)
            continue
        key = (
            draft.top_index,
            draft.parent_path,
            family,
            _core_fingerprint(draft.event),
        )
        if key in family_index:
            existing = kept[family_index[key]]
            existing_names = set(existing.event_names)
            new_names = [name for name in draft.event_names if name not in existing_names]
            if new_names:
                _merge_event_values(existing.event, draft.event)
                existing.event_names.extend(new_names)
                existing.event.event_name = "+".join(dict.fromkeys(existing.event_names))
                related = existing.event.raw.setdefault("related_events", [])
                related.append(draft.event.raw.get("event", {}))
                continue
        family_index[key] = len(kept)
        kept.append(draft)

    # 2) Dedup log vs event CPI (meme payload, meme top-level). On teste
    # d'abord le nom exact, puis la famille (Swap/Swap2Evt, ClaimFee/...),
    # car un log peut avoir ete fusionne avec un nom compose.
    cpi_index: dict[tuple[Any, ...], list[int]] = {}
    cpi_family_index: dict[tuple[Any, ...], list[int]] = {}
    for index, draft in enumerate(kept):
        if draft.kind != "event_cpi":
            continue
        key = (draft.top_index, _event_payload_signature(draft))
        cpi_index.setdefault(key, []).append(index)
        if draft.family is not None:
            family_key = (draft.top_index, draft.family, _core_fingerprint(draft.event))
            cpi_family_index.setdefault(family_key, []).append(index)
    drop: set[int] = set()
    used_cpi: set[int] = set()
    for index, draft in enumerate(kept):
        if draft.kind != "log":
            continue
        key = (draft.top_index, _event_payload_signature(draft))
        matches = cpi_index.get(key) or []
        if not matches and draft.family is not None:
            family_key = (draft.top_index, draft.family, _core_fingerprint(draft.event))
            matches = cpi_family_index.get(family_key) or []
        while matches:
            candidate = matches.pop(0)
            if candidate not in used_cpi and candidate not in drop:
                drop.add(index)
                used_cpi.add(candidate)
                break
    return [draft for index, draft in enumerate(kept) if index not in drop]


def _merge_events_and_instructions(drafts: list[_Draft]) -> list[_Draft]:
    """Fusionne chaque event avec l'instruction DLMM qui l'a emis."""
    instructions = [draft for draft in drafts if draft.kind == "instruction"]
    events = [draft for draft in drafts if draft.kind != "instruction"]

    by_path: dict[tuple[int, ...], list[int]] = {}
    by_top_type: dict[tuple[int, str], list[int]] = {}
    for index, draft in enumerate(instructions):
        by_path.setdefault(draft.path, []).append(index)
        by_top_type.setdefault((draft.top_index, draft.event.event_type), []).append(index)

    used: set[int] = set()
    result: list[_Draft] = []
    for event_draft in events:
        instruction_index: int | None = None
        if event_draft.parent_path is not None:
            for candidate in by_path.get(event_draft.parent_path, []):
                if candidate in used:
                    continue
                if instructions[candidate].event.event_type == event_draft.event.event_type:
                    instruction_index = candidate
                    break
        if instruction_index is None:
            key = (event_draft.top_index, event_draft.event.event_type)
            for candidate in by_top_type.get(key, []):
                if candidate not in used:
                    instruction_index = candidate
                    break
        if instruction_index is None:
            result.append(event_draft)
            continue

        instruction_draft = instructions[instruction_index]
        used.add(instruction_index)
        merged_event = event_draft.event
        _merge_event_values(merged_event, instruction_draft.event)
        merged_event.event_type = event_draft.event.event_type
        merged_event.signature = None
        merged_event.slot = None
        merged_event.block_time = None
        merged_event.instruction_name = instruction_draft.event.instruction_name
        merged_event.event_name = "+".join(dict.fromkeys(event_draft.event_names))
        merged_event.source = "event+instruction"
        merged_event.ix_path = list(instruction_draft.path)
        merged_event.log_index = event_draft.event.log_index
        event_raw = event_draft.event.raw.get("event", {})
        instruction_raw = instruction_draft.event.raw.get(
            "instruction", instruction_draft.event.raw
        )
        raw: dict[str, Any] = {"event": event_raw, "instruction": instruction_raw}
        related = event_draft.event.raw.get("related_events")
        if related:
            raw["related_events"] = related
        for key in ("details", "context_filled"):
            if event_draft.event.raw.get(key):
                raw[f"event_{key}"] = event_draft.event.raw[key]
        merged_event.raw = raw
        merged_draft = _Draft(
            event=merged_event,
            top_index=instruction_draft.top_index,
            path=instruction_draft.path,
            parent_path=instruction_draft.parent_path,
            order=instruction_draft.order,
            kind="merged",
            family=event_draft.family,
            event_names=event_draft.event_names,
        )
        result.append(merged_draft)

    for index, draft in enumerate(instructions):
        if index not in used:
            result.append(draft)
    return result


def _fill_context_from_instructions(drafts: list[_Draft]) -> None:
    """Complete pool/position/owner uniques depuis les instructions du top-level."""
    contexts: dict[int, dict[str, set[str]]] = {}
    for draft in drafts:
        if draft.kind != "instruction":
            continue
        context = contexts.setdefault(draft.top_index, {"pool": set(), "position": set(), "owner": set()})
        for field_name in ("pool", "position", "owner"):
            value = getattr(draft.event, field_name)
            if value:
                context[field_name].add(value)
    for draft in drafts:
        if draft.kind == "instruction":
            continue
        context = contexts.get(draft.top_index)
        if not context:
            continue
        filled: list[str] = []
        for field_name in ("pool", "position", "owner"):
            if getattr(draft.event, field_name) is None and len(context[field_name]) == 1:
                setattr(draft.event, field_name, next(iter(context[field_name])))
                filled.append(field_name)
        if filled:
            draft.event.raw.setdefault("context_filled", []).extend(filled)


def _finalize_events(drafts: list[_Draft]) -> list[dict[str, Any]]:
    ordered = sorted(drafts, key=lambda item: (item.order, item.path))
    return [draft.event.to_dict() for draft in ordered]
