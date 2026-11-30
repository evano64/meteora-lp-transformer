"""Tests du decodeur DLMM pilote par l'IDL.

Les transactions sont synthetisees a partir de l'IDL (meme encodeur Borsh que
celui utilise par le programme), puis completees par deux fixtures mainnet
reelles (swap et rebalance/add) quand elles sont presentes dans
``runs_agent/fixtures``.

Les tests couvrent :

- primitives Borsh : u16/u32/u64/u128/i32, bool, option, vec, array, enum ;
- instructions top-level et inner (CPI) ;
- events Anchor emis par CPI (tag ``emit_cpi!``) et via ``Program data:`` ;
- deduplication ``Swap`` + ``Swap2Evt`` et fusion event/instruction ;
- comptes optionnels absents (placeholder programme ou omission) ;
- decode de comptes bytemuck (BinArray) ;
- erreurs : discriminator inconnu, donnees tronquees, transaction echouee.
"""

from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meteora_lp.indexer.decode import (  # noqa: E402
    ANCHOR_EVENT_CPI_TAG,
    BINS_PER_BIN_ARRAY,
    DLMM_PROGRAM_ID,
    EVENT_EXTRA_FIELDS,
    EVENT_SCHEMA_FIELDS,
    DecodeError,
    IdlDecoder,
    UnknownDiscriminatorError,
    base58_decode,
    base58_encode,
)

IDL_PATH = ROOT / "vendor" / "dlmm-sdk" / "idls" / "dlmm.json"
DECODER = IdlDecoder(IDL_PATH)
TYPES = DECODER.types
REAL_SWAP = ROOT / "runs_agent" / "fixtures" / "real_swap_tx.json"
REAL_REBALANCE = ROOT / "runs_agent" / "fixtures" / "real_rebalance_add_tx.json"

SYSTEM_PROGRAM = "11111111111111111111111111111111"
TOKEN_PROGRAM = "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"
MEMO_PROGRAM = "MemoSq4gqABAXKb96qnH8TysNcWxMyWCqXgDLGmfcHr"
SYSVAR_RENT = "SysvarRent111111111111111111111111111111111"


# ---------------------------------------------------------------------------
# Encodeur IDL (miroir du decodeur, pour construire des fixtures synthetiques)
# ---------------------------------------------------------------------------


def make_pubkey(label: str) -> str:
    """Pubkey deterministe (32 octets) pour les fixtures."""
    import hashlib

    return base58_encode(hashlib.sha256(label.encode("utf-8")).digest())


def encode_type(spec: Any, value: Any) -> bytes:
    if isinstance(spec, str):
        if spec in ("pubkey", "publicKey"):
            return base58_decode(str(value))
        if spec == "bool":
            return bytes((1 if value else 0,))
        if spec in ("u8", "u16", "u32", "u64", "u128"):
            size = {"u8": 1, "u16": 2, "u32": 4, "u64": 8, "u128": 16}[spec]
            return int(value).to_bytes(size, "little")
        if spec in ("i8", "i16", "i32", "i64", "i128"):
            size = {"i8": 1, "i16": 2, "i32": 4, "i64": 8, "i128": 16}[spec]
            return int(value).to_bytes(size, "little", signed=True)
        if spec == "f32":
            return struct.pack("<f", float(value))
        if spec == "f64":
            return struct.pack("<d", float(value))
        if spec == "string":
            raw = str(value).encode("utf-8")
            return len(raw).to_bytes(4, "little") + raw
        if spec == "bytes":
            raw = bytes(value)
            return len(raw).to_bytes(4, "little") + raw
        raise AssertionError(f"primitive non geree par le test: {spec}")
    if "defined" in spec:
        name = spec["defined"]["name"] if isinstance(spec["defined"], dict) else spec["defined"]
        entry = TYPES[name]
        if entry["type"]["kind"] == "enum":
            variants = [variant["name"] for variant in entry["type"]["variants"]]
            if isinstance(value, str):
                return bytes((variants.index(value),))
            return bytes((int(value),))
        return encode_struct(name, value)
    if "option" in spec:
        if value is None:
            return b"\x00"
        return b"\x01" + encode_type(spec["option"], value)
    if "coption" in spec:
        if value is None:
            return b"\x00"
        return b"\x01" + encode_type(spec["coption"], value)
    if "vec" in spec:
        items = list(value or [])
        return len(items).to_bytes(4, "little") + b"".join(
            encode_type(spec["vec"], item) for item in items
        )
    if "array" in spec:
        inner, count = spec["array"]
        items = list(value or [])
        assert len(items) == count, (count, len(items))
        return b"".join(encode_type(inner, item) for item in items)
    raise AssertionError(f"type non gere par le test: {spec!r}")


def encode_struct(name: str, value: Mapping[str, Any]) -> bytes:
    fields = TYPES[name]["type"]["fields"]
    return b"".join(encode_type(field["type"], value[field["name"]]) for field in fields)


def instruction_bytes(name: str, args: Mapping[str, Any] | None = None) -> bytes:
    entry = DECODER.instructions[name]
    payload = b"".join(
        encode_type(arg["type"], (args or {})[arg["name"]]) for arg in entry.get("args", [])
    )
    return entry["_discriminator"] + payload


def event_bytes(name: str, fields: Mapping[str, Any]) -> bytes:
    return DECODER.events[name]["_discriminator"] + encode_struct(name, fields)


# ---------------------------------------------------------------------------
# Constructeur de transaction synthétique
# ---------------------------------------------------------------------------


class TxFactory:
    """Construit une transaction Solana JSON avec indices de comptes coherents."""

    def __init__(self) -> None:
        self.keys: list[str] = []
        self.labels: dict[str, str] = {}
        self.add(DLMM_PROGRAM_ID)

    def add(self, pubkey: str) -> int:
        if pubkey in self.keys:
            return self.keys.index(pubkey)
        self.keys.append(pubkey)
        return len(self.keys) - 1

    def pub(self, label: str) -> str:
        if label not in self.labels:
            self.labels[label] = make_pubkey(label)
        return self.labels[label]

    def index(self, pubkey: str) -> int:
        return self.add(pubkey)

    def account_for(self, slot_name: str) -> str:
        fixed = {
            "program": DLMM_PROGRAM_ID,
            "system_program": SYSTEM_PROGRAM,
            "token_program": TOKEN_PROGRAM,
            "token_program_x": TOKEN_PROGRAM,
            "token_program_y": TOKEN_PROGRAM,
            "token_x_program": TOKEN_PROGRAM,
            "token_y_program": TOKEN_PROGRAM,
            "memo_program": MEMO_PROGRAM,
            "rent": SYSVAR_RENT,
            "event_authority": self.pub("event_authority"),
        }
        return fixed.get(slot_name, self.pub(slot_name))

    def ix(
        self,
        name: str,
        *,
        args: Mapping[str, Any] | None = None,
        omit_optional: Sequence[str] = (),
        extra_accounts: Sequence[str] = (),
        override_accounts: Mapping[str, str] | None = None,
    ) -> dict[str, Any]:
        entry = DECODER.instructions[name]
        declared = entry.get("accounts", [])
        omitted = set(omit_optional)
        indices: list[int] = []
        for slot in declared:
            slot_name = str(slot["name"])
            optional = bool(slot.get("optional") or slot.get("isOptional"))
            if override_accounts and slot_name in override_accounts:
                indices.append(self.index(override_accounts[slot_name]))
                continue
            if optional and slot_name in omitted:
                indices.append(self.index(DLMM_PROGRAM_ID))
                continue
            indices.append(self.index(self.account_for(slot_name)))
        for pubkey in extra_accounts:
            indices.append(self.index(pubkey))
        return {
            "programIdIndex": self.index(DLMM_PROGRAM_ID),
            "accounts": indices,
            "data": base58_encode(instruction_bytes(name, args)),
        }

    def event_ix(self, name: str, fields: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "programIdIndex": self.index(DLMM_PROGRAM_ID),
            "accounts": [self.index(self.pub("event_authority"))],
            "data": base58_encode(ANCHOR_EVENT_CPI_TAG + event_bytes(name, fields)),
        }

    def router_ix(self, data: bytes = b"\x01\x02\x03") -> dict[str, Any]:
        return {
            "programIdIndex": self.index(self.pub("router")),
            "accounts": [],
            "data": base58_encode(data),
        }

    def tx(
        self,
        instructions: Sequence[dict[str, Any]],
        *,
        inner: Mapping[int, Sequence[dict[str, Any]]] | None = None,
        logs: Sequence[str] | None = None,
        signature: str = "5" * 88,
        slot: int = 123_456_789,
        block_time: int = 1_700_000_000,
        err: Any = None,
        version: int = 0,
    ) -> dict[str, Any]:
        inner_instructions = []
        for top_index, group in sorted((inner or {}).items()):
            inner_instructions.append({"index": top_index, "instructions": list(group)})
        return {
            "slot": slot,
            "blockTime": block_time,
            "version": version,
            "transaction": {
                "signatures": [signature],
                "message": {
                    "accountKeys": list(self.keys),
                    "instructions": list(instructions),
                    "recentBlockhash": "11111111111111111111111111111111",
                },
            },
            "meta": {
                "err": err,
                "innerInstructions": inner_instructions,
                "logMessages": list(logs or []),
                "loadedAddresses": {"writable": [], "readonly": []},
            },
        }


def with_stack(ix: Mapping[str, Any], stack_height: int) -> dict[str, Any]:
    return {**ix, "stackHeight": stack_height}


def swap_fields(pool: str, owner: str) -> dict[str, Any]:
    return {
        "lb_pair": pool,
        "from": owner,
        "start_bin_id": -10,
        "end_bin_id": -9,
        "amount_in": 1_000_000,
        "amount_out": 5_000,
        "swap_for_y": True,
        "fee": 1_000,
        "protocol_fee": 100,
        "fee_bps": 1_000_000,
        "host_fee": 0,
    }


def swap2_fields(pool: str, owner: str) -> dict[str, Any]:
    return {
        "lb_pair": pool,
        "from": owner,
        "start_bin_id": -10,
        "end_bin_id": -9,
        "swap_for_y": True,
        "fee_bps": 1_000_000,
        "amount_in": 1_000_000,
        "amount_left": 0,
        "amount_out": 5_000,
        "mm_fee": 900,
        "protocol_fee": 100,
        "limit_order_fee": 0,
        "host_fee": 0,
        "fees_on_input": True,
        "fees_on_token_x": True,
    }


# ---------------------------------------------------------------------------
# Encodeur/decodeur generique
# ---------------------------------------------------------------------------


def test_base58_roundtrip() -> None:
    payload = bytes(range(64))
    assert base58_decode(base58_encode(payload)) == payload
    assert base58_decode("111") == b"\x00\x00\x00"


def test_decode_add_liquidity_and_rebalance_options() -> None:
    args = {
        "liquidity_parameter": {
            "amount_x": 123,
            "amount_y": 456,
            "bin_liquidity_dist": [
                {"bin_id": -5, "distribution_x": 0, "distribution_y": 10_000},
                {"bin_id": -4, "distribution_x": 10_000, "distribution_y": 0},
            ],
        },
        "remaining_accounts_info": {
            "slices": [{"accounts_type": "TransferHookX", "length": 2}]
        },
    }
    decoded = DECODER.decode_instruction_data(instruction_bytes("add_liquidity2", args))
    assert decoded.name == "add_liquidity2"
    assert decoded.args["liquidity_parameter"]["bin_liquidity_dist"][0]["bin_id"] == -5
    assert decoded.args["remaining_accounts_info"]["slices"][0]["accounts_type"] == "TransferHookX"
    assert decoded.args["remaining_accounts_info"]["slices"][0]["length"] == 2
    assert decoded.trailing_bytes == 0

    rebalance = {
        "params": {
            "active_id": 42,
            "max_active_bin_slippage": 3,
            "should_claim_fee": True,
            "should_claim_reward": False,
            "min_withdraw_x_amount": 0,
            "max_deposit_x_amount": 0,
            "min_withdraw_y_amount": 0,
            "max_deposit_y_amount": 0,
            "shrink_mode": 0,
            "padding": [0] * 31,
            "removes": [
                {
                    "min_bin_id": None,
                    "max_bin_id": -3,
                    "bps": 5_000,
                    "padding": [0] * 16,
                }
            ],
            "adds": [],
        },
        "remaining_accounts_info": {"slices": []},
    }
    decoded_rebalance = DECODER.decode_instruction_data(
        instruction_bytes("rebalance_liquidity", rebalance)
    )
    remove = decoded_rebalance.args["params"]["removes"][0]
    assert remove["min_bin_id"] is None
    assert remove["max_bin_id"] == -3
    assert remove["bps"] == 5_000

    strategy_args = {
        "liquidity_parameter": {
            "amount_x": 1,
            "amount_y": 2,
            "active_id": 0,
            "max_active_bin_slippage": 1,
            "strategy_parameters": {
                "min_bin_id": -10,
                "max_bin_id": 10,
                "strategy_type": "SpotBalanced",
                "parameteres": [0] * 64,
            },
        }
    }
    decoded_strategy = DECODER.decode_instruction_data(
        instruction_bytes("add_liquidity_by_strategy", strategy_args)
    )
    assert (
        decoded_strategy.args["liquidity_parameter"]["strategy_parameters"]["strategy_type"]
        == "SpotBalanced"
    )

    decoded_remove = DECODER.decode_instruction_data(
        instruction_bytes(
            "remove_liquidity",
            {
                "bin_liquidity_removal": [
                    {"bin_id": -2, "bps_to_remove": 10_000},
                    {"bin_id": 3, "bps_to_remove": 2_500},
                ]
            },
        )
    )
    assert [item["bin_id"] for item in decoded_remove.args["bin_liquidity_removal"]] == [-2, 3]
    assert decoded_remove.args["bin_liquidity_removal"][1]["bps_to_remove"] == 2_500


def test_unknown_and_truncated_data() -> None:
    assert DECODER.try_decode_instruction_data(b"\x00" * 8) is None
    with pytest.raises(UnknownDiscriminatorError):
        DECODER.decode_instruction_data(b"\x00" * 8)
    with pytest.raises(DecodeError):
        DECODER.decode_instruction_data(instruction_bytes("swap2", {
            "amount_in": 1,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        })[:12])


# ---------------------------------------------------------------------------
# Swaps
# ---------------------------------------------------------------------------


def test_swap_event_dedup_and_instruction_merge() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    extra = factory.pub("transfer_hook_extra")
    swap_ix = factory.ix(
        "swap2",
        args={
            "amount_in": 1_000_000,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
        extra_accounts=(extra,),
    )
    events = [
        with_stack(factory.event_ix("Swap", swap_fields(pool, owner)), 2),
        with_stack(factory.event_ix("Swap2Evt", swap2_fields(pool, owner)), 2),
    ]
    report = DECODER.decode_transaction_detailed(factory.tx([swap_ix], inner={0: events}))

    assert report.warnings == []
    assert report.decoded_instructions == 1
    assert report.decoded_events == 2
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["event_name"] == "Swap+Swap2Evt"
    assert event["source"] == "event+instruction"
    assert event["signature"] == "5" * 88
    assert event["slot"] == 123_456_789
    assert event["block_time"] == 1_700_000_000
    assert event["pool"] == pool
    assert event["owner"] == owner
    assert event["amount_in"] == 1_000_000
    assert event["amount_out"] == 5_000
    assert event["fee"] == 1_000
    assert event["protocol_fee"] == 100
    assert event["bin_start"] == -10
    assert event["bin_end"] == -9
    assert event["active_bin_after"] == -9
    assert event["swap_for_y"] is True
    assert event["instruction_name"] == "swap2"
    assert event["ix_path"] == [0]
    assert event["raw"]["instruction"]["accounts"]["lb_pair"] == pool
    assert event["raw"]["instruction"]["accounts"]["bin_array_bitmap_extension"] is None
    assert event["raw"]["instruction"]["accounts"]["host_fee_in"] is None
    assert event["raw"]["instruction"]["remaining_accounts"] == [extra]
    assert event["raw"]["related_events"][0]["name"] == "Swap2Evt"
    for field_name in EVENT_SCHEMA_FIELDS + EVENT_EXTRA_FIELDS:
        assert field_name in event


def test_inner_swap_without_event() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    router = factory.router_ix()
    swap_ix = with_stack(
        factory.ix(
            "swap2",
            args={
                "amount_in": 321,
                "min_amount_out": 0,
                "remaining_accounts_info": {"slices": []},
            },
            omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(factory.tx([router], inner={0: [swap_ix]}))

    assert report.warnings == []
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["source"] == "instruction"
    assert event["event_name"] is None
    assert event["instruction_name"] == "swap2"
    assert event["pool"] == pool
    assert event["owner"] == owner
    assert event["amount_in"] == 321
    assert event["ix_path"] == [0, 0]
    assert event["active_bin_after"] is None


# ---------------------------------------------------------------------------
# Liquidite
# ---------------------------------------------------------------------------


def test_add_liquidity_omitted_optional_and_event_merge() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    add_ix = factory.ix(
        "add_liquidity2",
        args={
            "liquidity_parameter": {
                "amount_x": 4_000,
                "amount_y": 7_000,
                "bin_liquidity_dist": [
                    {"bin_id": -10, "distribution_x": 0, "distribution_y": 10_000},
                    {"bin_id": -8, "distribution_x": 10_000, "distribution_y": 0},
                ],
            },
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension",),
    )
    event_ix = with_stack(
        factory.event_ix(
            "AddLiquidity",
            {
                "lb_pair": pool,
                "from": owner,
                "position": position,
                "amounts": [5_000, 6_000],
                "active_bin_id": -9,
            },
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(factory.tx([add_ix], inner={0: [event_ix]}))

    assert report.warnings == []
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "add_liquidity"
    assert event["source"] == "event+instruction"
    assert event["pool"] == pool
    assert event["position"] == position
    assert event["owner"] == owner
    assert event["amount_x"] == 5_000
    assert event["amount_y"] == 6_000
    assert event["lower_bin"] == -10
    assert event["upper_bin"] == -8
    assert event["bin_start"] == -10
    assert event["bin_end"] == -8
    assert event["active_bin_after"] == -9
    assert event["raw"]["instruction"]["accounts"]["bin_array_bitmap_extension"] is None
    # Les comptes suivants ne sont pas decales par l'optionnel omis.
    assert event["raw"]["instruction"]["accounts"]["user_token_x"] == factory.pub("user_token_x")
    assert event["raw"]["instruction"]["accounts"]["program"] == DLMM_PROGRAM_ID


def test_remove_liquidity_by_range_and_claim_events() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    remove_ix = factory.ix(
        "remove_liquidity_by_range",
        args={"from_bin_id": -20, "to_bin_id": -5, "bps_to_remove": 5_000},
    )
    remove_event = with_stack(
        factory.event_ix(
            "RemoveLiquidity",
            {
                "lb_pair": pool,
                "from": owner,
                "position": position,
                "amounts": [11, 22],
                "active_bin_id": -7,
            },
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(
        factory.tx([remove_ix], inner={0: [remove_event]})
    )
    event = report.events[0]
    assert event["event_type"] == "remove_liquidity"
    assert event["amount_x"] == 11
    assert event["amount_y"] == 22
    assert event["lower_bin"] == -20
    assert event["upper_bin"] == -5
    assert event["bin_start"] == -20
    assert event["bin_end"] == -5
    assert event["active_bin_after"] == -7
    assert event["raw"]["instruction"]["args"]["bps_to_remove"] == 5_000

    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    claim_ix = factory.ix(
        "claim_fee2",
        args={
            "min_bin_id": -30,
            "max_bin_id": 0,
            "remaining_accounts_info": {"slices": []},
        },
    )
    claim_event = with_stack(
        factory.event_ix(
            "ClaimFee2",
            {
                "lb_pair": pool,
                "position": position,
                "owner": owner,
                "fee_x": 100,
                "fee_y": 200,
                "active_bin_id": -8,
            },
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(
        factory.tx([claim_ix], inner={0: [claim_event]})
    )
    event = report.events[0]
    assert event["event_type"] == "claim_fee"
    assert event["amount_x"] == 100
    assert event["amount_y"] == 200
    assert event["active_bin_after"] == -8
    assert event["raw"]["instruction"]["args"]["min_bin_id"] == -30

    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    reward_ix = factory.ix(
        "claim_reward2",
        args={
            "reward_index": 1,
            "min_bin_id": -30,
            "max_bin_id": 0,
            "remaining_accounts_info": {"slices": []},
        },
    )
    reward_event = with_stack(
        factory.event_ix(
            "ClaimReward2",
            {
                "lb_pair": pool,
                "position": position,
                "owner": owner,
                "reward_index": 1,
                "total_reward": 777,
                "active_bin_id": -8,
            },
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(
        factory.tx([reward_ix], inner={0: [reward_event]})
    )
    event = report.events[0]
    assert event["event_type"] == "claim_reward"
    assert event["reward_index"] == 1
    assert event["reward_amount"] == 777
    assert event["amount_x"] is None
    assert event["active_bin_after"] == -8


# ---------------------------------------------------------------------------
# Positions, bin arrays
# ---------------------------------------------------------------------------


def test_position_lifecycle_and_bin_array_init() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    init_ix = factory.ix("initialize_position2", args={"lower_bin_id": -100, "width": 5})
    create_event = with_stack(
        factory.event_ix(
            "PositionCreate",
            {"lb_pair": pool, "position": position, "owner": owner},
        ),
        2,
    )
    report = DECODER.decode_transaction_detailed(
        factory.tx([init_ix], inner={0: [create_event]})
    )
    event = report.events[0]
    assert event["event_type"] == "position_create"
    assert event["pool"] == pool
    assert event["position"] == position
    assert event["owner"] == owner
    assert event["lower_bin"] == -100
    assert event["upper_bin"] == -96
    assert event["width"] == 5

    factory = TxFactory()
    pool = factory.pub("lb_pair")
    position = factory.pub("position")
    owner = factory.pub("owner")
    close_ix = factory.ix("close_position")
    close_event = with_stack(
        factory.event_ix("PositionClose", {"position": position, "owner": owner}),
        2,
    )
    report = DECODER.decode_transaction_detailed(
        factory.tx([close_ix], inner={0: [close_event]})
    )
    event = report.events[0]
    assert event["event_type"] == "position_close"
    assert event["position"] == position
    assert event["owner"] == owner
    assert event["pool"] == pool  # close_position declare lb_pair

    factory = TxFactory()
    pool = factory.pub("lb_pair")
    go_ix = factory.ix(
        "go_to_a_bin",
        args={"bin_id": 42},
        omit_optional=("bin_array_bitmap_extension", "from_bin_array", "to_bin_array"),
    )
    report = DECODER.decode_transaction_detailed(factory.tx([go_ix]))
    assert report.warnings == []
    event = report.events[0]
    assert event["event_type"] == "go_to_bin"
    assert event["pool"] == pool
    assert event["bin_id"] == 42
    assert event["active_bin_after"] == 42
    assert event["raw"]["instruction"]["accounts"]["from_bin_array"] is None

    factory = TxFactory()
    pool = factory.pub("lb_pair")
    bin_array = factory.pub("bin_array")
    init_bin_ix = factory.ix("initialize_bin_array", args={"index": 7})
    report = DECODER.decode_transaction_detailed(factory.tx([init_bin_ix]))
    assert report.warnings == []
    event = report.events[0]
    assert event["event_type"] == "bin_array_init"
    assert event["pool"] == pool
    assert event["bin_array"] == bin_array
    assert event["bin_array_index"] == 7
    assert event["bin_start"] == 7 * BINS_PER_BIN_ARRAY
    assert event["bin_end"] == 7 * BINS_PER_BIN_ARRAY + BINS_PER_BIN_ARRAY - 1


# ---------------------------------------------------------------------------
# Logs Anchor
# ---------------------------------------------------------------------------


def test_plain_event_cpi_without_emit_tag() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    swap_ix = factory.ix(
        "swap2",
        args={
            "amount_in": 1_000_000,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
    )
    plain_event = {
        "programIdIndex": factory.index(DLMM_PROGRAM_ID),
        "accounts": [factory.index(factory.pub("event_authority"))],
        "data": base58_encode(event_bytes("Swap2Evt", swap2_fields(pool, owner))),
        "stackHeight": 2,
    }
    report = DECODER.decode_transaction_detailed(
        factory.tx([swap_ix], inner={0: [plain_event]})
    )
    assert report.warnings == []
    assert len(report.events) == 1
    assert report.events[0]["event_type"] == "swap"
    assert report.events[0]["event_name"] == "Swap2Evt"
    assert report.events[0]["source"] == "event+instruction"
    assert report.events[0]["amount_in"] == 1_000_000
    assert report.events[0]["fee"] == 1_000
    assert report.events[0]["protocol_fee"] == 100


def test_log_only_transaction_without_dlmm_instruction() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    router = factory.pub("router")
    payload = base64.b64encode(event_bytes("Swap", swap_fields(pool, owner))).decode()
    logs = [
        f"Program {router} invoke [1]",
        f"Program {DLMM_PROGRAM_ID} invoke [2]",
        # Cas piege : un message de log qui ressemble a une invocation ou a
        # un succes de programme ne doit pas modifier la pile.
        "Program log: fake invoke [1]",
        "Program log: fake success",
        f"Program data: {payload}",
        f"Program {DLMM_PROGRAM_ID} success",
        f"Program {router} success",
    ]
    report = DECODER.decode_transaction_detailed(
        factory.tx([factory.router_ix()], logs=logs)
    )
    assert report.decoded_instructions == 0
    assert report.decoded_events == 1
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["source"] == "log"
    assert event["event_name"] == "Swap"
    assert event["pool"] == pool
    assert event["owner"] == owner
    assert event["amount_in"] == 1_000_000
    assert event["fee"] == 1_000
    assert event["active_bin_after"] == -9
    assert event["ix_path"] == [0]
    assert event["log_index"] == 4


def test_log_only_swap_and_swap2_are_deduplicated() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    router = factory.pub("router")
    payload_swap = base64.b64encode(event_bytes("Swap", swap_fields(pool, owner))).decode()
    payload_swap2 = base64.b64encode(event_bytes("Swap2Evt", swap2_fields(pool, owner))).decode()
    logs = [
        f"Program {router} invoke [1]",
        f"Program {DLMM_PROGRAM_ID} invoke [2]",
        f"Program data: {payload_swap}",
        f"Program data: {payload_swap2}",
        f"Program {DLMM_PROGRAM_ID} success",
        f"Program {router} success",
    ]
    report = DECODER.decode_transaction_detailed(
        factory.tx([factory.router_ix()], logs=logs)
    )
    assert report.decoded_events == 2
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["event_name"] == "Swap+Swap2Evt"
    assert event["source"] == "log"
    assert event["amount_in"] == 1_000_000
    assert event["fee"] == 1_000


def test_program_data_log_fallback_and_program_attribution() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    router = factory.pub("router")
    swap_ix = with_stack(
        factory.ix(
            "swap2",
            args={
                "amount_in": 1_000_000,
                "min_amount_out": 0,
                "remaining_accounts_info": {"slices": []},
            },
            omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
        ),
        2,
    )
    log_payload = base64.b64encode(event_bytes("Swap2Evt", swap2_fields(pool, owner))).decode()
    # Le dernier Program data est emis par le routeur (pas DLMM) : il doit etre
    # ignore meme si son payload est un event DLMM valide.
    logs = [
        f"Program {router} invoke [1]",
        f"Program {DLMM_PROGRAM_ID} invoke [2]",
        "Program log: Instruction: Swap2",
        f"Program data: {log_payload}",
        f"Program {DLMM_PROGRAM_ID} success",
        f"Program data: {log_payload}",
        f"Program {router} success",
    ]
    report = DECODER.decode_transaction_detailed(
        factory.tx([factory.router_ix()], inner={0: [swap_ix]}, logs=logs)
    )
    assert report.warnings == []
    assert report.decoded_events == 1  # un seul log DLMM
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["source"] == "event+instruction"
    assert event["event_name"] == "Swap2Evt"
    assert event["amount_in"] == 1_000_000
    assert event["amount_out"] == 5_000
    assert event["log_index"] == 3
    assert event["raw"]["event"]["source"] == "log"


# ---------------------------------------------------------------------------
# Erreurs et transactions echouees
# ---------------------------------------------------------------------------


def test_instruction_with_direct_program_id_and_pubkey_accounts() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    raw_ix = factory.ix(
        "swap2",
        args={
            "amount_in": 7,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
    )
    # Format d'archive : pas d'accountKeys, programId et comptes directs.
    archive_ix = {
        "programId": DLMM_PROGRAM_ID,
        "accounts": [factory.keys[index] for index in raw_ix["accounts"]],
        "data": raw_ix["data"],
    }
    tx = {
        "slot": 1,
        "blockTime": 2,
        "transaction": {"message": {"accountKeys": [], "instructions": [archive_ix]}},
        "meta": {"err": None, "innerInstructions": [], "logMessages": []},
    }
    report = DECODER.decode_transaction_detailed(tx)
    assert report.warnings == []
    assert len(report.events) == 1
    assert report.events[0]["pool"] == pool
    assert report.events[0]["owner"] == owner
    assert report.events[0]["amount_in"] == 7


def test_versioned_loaded_addresses_and_dict_account_keys() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    swap_ix = factory.ix(
        "swap2",
        args={
            "amount_in": 10,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
    )
    event_ix = with_stack(factory.event_ix("Swap2Evt", swap2_fields(pool, owner)), 2)
    tx = factory.tx([swap_ix], inner={0: [event_ix]}, version=0)
    message = tx["transaction"]["message"]
    # Les events CPI utilisent event_authority ; on la deplace dans les
    # adresses chargees (format transaction versionnee), sans changer l'index.
    loaded_key = message["accountKeys"].pop()
    tx["meta"]["loadedAddresses"] = {"writable": [loaded_key], "readonly": []}
    message["accountKeys"] = [
        {"pubkey": key, "signer": index == 0, "writable": True}
        for index, key in enumerate(message["accountKeys"])
    ]
    report = DECODER.decode_transaction_detailed(tx)
    assert report.warnings == []
    assert len(report.events) == 1
    assert report.events[0]["pool"] == pool
    assert report.events[0]["owner"] == owner


def test_failed_transaction_and_unknown_instruction() -> None:
    factory = TxFactory()
    pool = factory.pub("lb_pair")
    owner = factory.pub("user")
    swap_ix = factory.ix(
        "swap2",
        args={
            "amount_in": 1,
            "min_amount_out": 0,
            "remaining_accounts_info": {"slices": []},
        },
        omit_optional=("bin_array_bitmap_extension", "host_fee_in"),
    )
    swap_event = with_stack(factory.event_ix("Swap2Evt", swap2_fields(pool, owner)), 2)
    tx = factory.tx(
        [swap_ix],
        inner={0: [swap_event]},
        err={"InstructionError": [0, {"Custom": 1}]},
    )
    report = DECODER.decode_transaction_detailed(tx)
    assert report.skipped_failed is True
    assert report.events == []
    report_included = DECODER.decode_transaction_detailed(tx, include_failed=True)
    assert len(report_included.events) == 1

    factory = TxFactory()
    unknown_ix = {
        "programIdIndex": factory.index(DLMM_PROGRAM_ID),
        "accounts": [],
        "data": base58_encode(b"\x11" * 8 + b"\x00" * 16),
    }
    report = DECODER.decode_transaction_detailed(factory.tx([unknown_ix]))
    assert report.events == []
    assert any("discriminator DLMM inconnu" in warning for warning in report.warnings)

    factory = TxFactory()
    truncated_ix = {
        "programIdIndex": factory.index(DLMM_PROGRAM_ID),
        "accounts": [],
        "data": base58_encode(
            instruction_bytes(
                "swap2",
                {
                    "amount_in": 1,
                    "min_amount_out": 0,
                    "remaining_accounts_info": {"slices": []},
                },
            )[:12]
        ),
    }
    report = DECODER.decode_transaction_detailed(factory.tx([truncated_ix]))
    assert report.events == []
    assert any("instruction illisible" in warning for warning in report.warnings)


# ---------------------------------------------------------------------------
# Comptes bytemuck
# ---------------------------------------------------------------------------


def test_decode_bin_array_account_layout() -> None:
    pool = make_pubkey("pool-bin-array")
    index = -76
    data = bytearray(8 + 48 + BINS_PER_BIN_ARRAY * 144)
    data[0:8] = DECODER.accounts["BinArray"]["_discriminator"]
    data[8:16] = index.to_bytes(8, "little", signed=True)
    data[16] = 1
    data[24:56] = base58_decode(pool)
    first_bin = 8 + 48
    data[first_bin : first_bin + 8] = (111).to_bytes(8, "little")
    data[first_bin + 8 : first_bin + 16] = (222).to_bytes(8, "little")
    data[first_bin + 16 : first_bin + 32] = (2**64).to_bytes(16, "little")
    data[first_bin + 32 : first_bin + 48] = (333).to_bytes(16, "little")
    decoded = DECODER.decode_account_data("BinArray", bytes(data))
    assert len(data) == 10_136
    assert decoded["index"] == index
    assert decoded["version"] == 1
    assert decoded["lb_pair"] == pool
    assert decoded["bins"][0]["amount_x"] == 111
    assert decoded["bins"][0]["amount_y"] == 222
    assert decoded["bins"][0]["price"] == 2**64
    assert decoded["bins"][0]["liquidity_supply"] == 333
    assert decoded["bins"][1]["amount_x"] == 0
    assert "_trailing_bytes" not in decoded

    broken = bytearray(data)
    broken[0] ^= 0xFF
    with pytest.raises(DecodeError):
        DECODER.decode_account_data("BinArray", bytes(broken))


# ---------------------------------------------------------------------------
# Fixtures mainnet reelles
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_SWAP.exists(), reason="fixture mainnet absente")
def test_real_swap_transaction() -> None:
    payload = json.loads(REAL_SWAP.read_text(encoding="utf-8"))
    report = DECODER.decode_transaction_detailed(payload)
    assert report.warnings == []
    assert len(report.events) == 1
    event = report.events[0]
    assert event["event_type"] == "swap"
    assert event["signature"] == "56SATrFYnjZPYw82qQnQHo6npbr69NSCock5y5rpxQQY7eZzX4FpwSspqaCGwxJS8jnMw8AkVgnmbtmx8AtRsu8w"
    assert event["slot"] == 471_420_661
    assert event["pool"] == "5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv"
    assert event["amount_in"] == 922_184_418
    assert event["amount_out"] == 24_263
    assert event["fee"] == 3_737_680
    assert event["protocol_fee"] == 373_768
    assert event["bin_start"] == -5_276
    assert event["bin_end"] == -5_276
    assert event["active_bin_after"] == -5_276
    assert event["swap_for_y"] is True
    assert event["event_name"] == "Swap+Swap2Evt"
    assert event["source"] == "event+instruction"
    assert event["ix_path"] == [0, 4]


@pytest.mark.skipif(not REAL_REBALANCE.exists(), reason="fixture mainnet absente")
def test_real_rebalance_add_close_transaction() -> None:
    payload = json.loads(REAL_REBALANCE.read_text(encoding="utf-8"))
    report = DECODER.decode_transaction_detailed(payload)
    assert report.warnings == []
    types = {event["event_type"] for event in report.events}
    assert types == {
        "rebalance",
        "position_close",
        "position_create",
        "add_liquidity",
        "composition_fee",
    }
    events = {event["event_type"]: event for event in report.events}
    assert events["rebalance"]["amount_y_withdrawn"] == 419_629_105
    assert events["rebalance"]["fee_x"] == 1_392_443_152
    assert events["rebalance"]["active_bin_after"] == -5_265
    add = events["add_liquidity"]
    assert add["amount_x"] == 1_392_443_152
    assert add["amount_y"] == 420_436_703
    assert add["lower_bin"] == -5_266
    assert add["upper_bin"] == -5_265
    assert add["active_bin_after"] == -5_265
    create = events["position_create"]
    assert create["lower_bin"] == -5_266
    assert create["upper_bin"] == -5_265
    assert create["width"] == 2
    composition = events["composition_fee"]
    assert composition["owner"] == "Eyn637kA98z9aP9mDKCLAUDfczzLFYvbnP35TfCtMNRx"
    assert composition["pool"] == "5AFbwVSQPJf4cgEjq4TajZYyPYUvYktrRN3SahNrPnmv"
    assert composition["position"] == "2TLdr1jqrmXUVx2wLGR1LW3Zet973DjXmMuDiqZPHodL"


# ---------------------------------------------------------------------------
# Script CLI
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not REAL_SWAP.exists(), reason="fixture mainnet absente")
def test_cli_jsonl_output(tmp_path: Path) -> None:
    output = tmp_path / "events.jsonl"
    command = [
        sys.executable,
        str(ROOT / "scripts" / "indexer" / "decode_transactions.py"),
        str(REAL_SWAP),
        "-o",
        str(output),
        "--no-raw",
    ]
    completed = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    event = json.loads(lines[0])
    assert event["event_type"] == "swap"
    assert "raw" not in event
    assert event["amount_in"] == 922_184_418
    assert "transactions=1" in completed.stderr
