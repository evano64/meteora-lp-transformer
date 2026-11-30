"""Tests du reconstructeur d'etat DLMM et de l'agregation 5 minutes.

Les tests sont ecrits en ``unittest`` pour rester executables sans plugin.
Ils couvrent les swaps multi-bins, les frais, les ajouts/retraits, les claims,
les invariants, l'agregation et l'ecriture Parquet.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from meteora_lp.dlmm.pool import Bin, LbPool, PoolParams
from meteora_lp.dlmm.position import Position, _mint_shares
from meteora_lp.dlmm.qmath import MAX_BIN_ID, ONE, price_from_id
from meteora_lp.indexer.aggregate import (
    BIN_STATE_SCHEMA,
    LIQUIDITY_EVENT_SCHEMA,
    POOL_STATE_SCHEMA,
    POSITION_SCHEMA,
    TABLE_SCHEMAS,
    collect_tables,
    rows_to_table,
    write_reconstruction,
    write_tables,
)
from meteora_lp.indexer.reconstruct import (
    BinSnapshot,
    DiagnosticCollector,
    Event,
    EventParseError,
    IndexerStateError,
    InitialPoolState,
    InvariantError,
    StateEngine,
    _allocate_capped,
    _allocate_proportional,
    bucket_start,
    load_events,
    load_initial_state,
    mint_shares,
    parse_event,
    prepare_events,
    timestamp_to_iso,
    to_ms,
)

ROOT = Path(__file__).resolve().parents[1]
SUPPLY = 10**20


def make_engine(
    bins: dict[int, tuple[int, int, int]] | None = None,
    *,
    active_bin: int = 0,
    timestamp: int = 0,
    reserve_x: int | None = None,
    reserve_y: int | None = None,
    **kwargs,
) -> StateEngine:
    if bins is None:
        bins = {0: (0, 1_000_000, SUPPLY)}
    initial = InitialPoolState(
        pool="POOL",
        bin_step=100,
        active_bin=active_bin,
        bins={bin_id: BinSnapshot(*values) for bin_id, values in bins.items()},
        timestamp=timestamp,
        reserve_x=reserve_x,
        reserve_y=reserve_y,
    )
    return StateEngine(initial, **kwargs)


def swap(
    *,
    amount_in: int,
    swap_for_y: bool = True,
    start_bin: int = 0,
    end_bin: int | None = 0,
    fee: int = 0,
    protocol_fee: int = 0,
    amount_out: int = 0,
    fee_on_input: bool | None = True,
    timestamp: int = 1_000,
) -> Event:
    return Event(
        timestamp=timestamp,
        type="swap",
        pool="POOL",
        signature=f"sig-{timestamp}",
        amount_in=amount_in,
        amount_out=amount_out,
        swap_for_y=swap_for_y,
        start_bin=start_bin,
        end_bin=end_bin,
        fee=fee,
        protocol_fee=protocol_fee,
        fee_on_input=fee_on_input,
    )


def add_event(
    *,
    amount_x: int,
    amount_y: int,
    lower: int = 0,
    upper: int = 0,
    position: str = "POS",
    bin_amounts: tuple[tuple[int, int, int], ...] = (),
    timestamp: int = 1_000,
    shares: int = 0,
) -> Event:
    return Event(
        timestamp=timestamp,
        type="add_liquidity",
        pool="POOL",
        signature=f"add-{timestamp}",
        position=position,
        lower_bin=lower,
        upper_bin=upper,
        amount_x=amount_x,
        amount_y=amount_y,
        bin_amounts=bin_amounts,
        shares=shares,
    )


class TimestampAndParsingTests(unittest.TestCase):
    def test_to_ms_canonical_milliseconds(self):
        self.assertEqual(to_ms(0), 0)
        self.assertEqual(to_ms(1_700_000_000_000), 1_700_000_000_000)
        self.assertEqual(to_ms(1_700_000_000_000_000), 1_700_000_000_000)
        self.assertEqual(to_ms(1_700_000_000_000_000_000), 1_700_000_000_000)
        self.assertEqual(
            to_ms(datetime(2026, 10, 29, 14, 55, tzinfo=timezone.utc)),
            1793285700000,
        )
        self.assertEqual(to_ms("2026-10-29T14:55:00Z"), 1793285700000)
        self.assertEqual(timestamp_to_iso(0), "1970-01-01T00:00:00Z")

    def test_to_ms_rejects_seconds_like_values(self):
        from meteora_lp.indexer.reconstruct import validate_epoch_ms

        with self.assertRaises(EventParseError):
            validate_epoch_ms(1_793_285_700, name="timestamp")
        self.assertEqual(validate_epoch_ms(1_793_285_700_000), 1_793_285_700_000)
        self.assertEqual(validate_epoch_ms(0), 0)

    def test_bucket_start(self):
        self.assertEqual(bucket_start(0), 0)
        self.assertEqual(bucket_start(299_999), 0)
        self.assertEqual(bucket_start(300_000), 300_000)
        self.assertEqual(bucket_start(-1), -300_000)

    def test_legal_allocations_are_exact(self):
        for total in range(0, 50):
            weights = [1, 2, 3, 0, 5]
            allocated = _allocate_proportional(total, weights)
            self.assertEqual(sum(allocated), total)
            self.assertTrue(all(value >= 0 for value in allocated))
        caps = [10, 0, 5, 3]
        for total in range(0, 18):
            allocated = _allocate_capped(total, [1, 1, 1, 1], caps)
            self.assertEqual(sum(allocated), total)
            self.assertTrue(all(0 <= allocated[i] <= caps[i] for i in range(4)))

    def test_parse_event_datastore_aliases(self):
        row = {
            "ts": "2026-10-29T14:55:00Z",
            "slot": 123,
            "tx_index": 4,
            "ix_path": [2, 1],
            "sig": "SIG",
            "lb_pair": "POOL",
            "type": "swap_event",
            "from": "OWNER",
            "start_bin_id": -10,
            "end_bin_id": -12,
            "amount_in": "1000000000000000000",
            "amount_out": 990,
            "swap_for_y": 1,
            "fee": 3000,
            "protocol_fee": 300,
            "host_fee": 0,
            "fee_rate": 3_000_000,
        }
        event = parse_event(row)
        self.assertEqual(event.type, "swap")
        self.assertEqual(event.pool, "POOL")
        self.assertEqual(event.signature, "SIG")
        self.assertEqual(event.amount_in, 10**18)
        self.assertTrue(event.swap_for_y)
        self.assertEqual(event.start_bin, -10)
        self.assertEqual(event.end_bin, -12)
        self.assertEqual(event.fee, 3000)

    def test_parse_claim_and_remove_bps(self):
        claim = parse_event(
            {
                "timestamp": 1000,
                "type": "claim_fee_event",
                "lb_pair": "POOL",
                "position": "POS",
                "owner": "OWNER",
                "fee_x": 12,
                "fee_y": 34,
            }
        )
        self.assertEqual((claim.fee_x, claim.fee_y), (12, 34))

        remove = parse_event(
            {
                "timestamp": 1000,
                "type": "remove_liquidity",
                "lb_pair": "POOL",
                "position": "POS",
                "lower_bin_id": 0,
                "upper_bin_id": 2,
                "bin_liquidity_removal": json.dumps(
                    [
                        {"bin_id": 0, "bps_to_remove": 5000},
                        {"bin_id": 1, "bps_to_remove": 2500},
                    ]
                ),
            }
        )
        self.assertEqual(remove.bin_remove_bps, ((0, 5000), (1, 2500)))
        self.assertEqual(remove.bin_shares, ())

        range_remove = parse_event(
            {
                "timestamp": 1000,
                "type": "remove_liquidity",
                "lb_pair": "POOL",
                "position": "POS",
                "from_bin_id": 0,
                "to_bin_id": 2,
                "bps_to_remove": 5000,
            }
        )
        self.assertEqual(
            range_remove.bin_remove_bps,
            ((0, 5000), (1, 5000), (2, 5000)),
        )
        self.assertEqual(range_remove.remove_bps, 0)

    def test_add_weights_are_rejected_with_clear_error(self):
        with self.assertRaises(EventParseError):
            parse_event(
                {
                    "timestamp": 1000,
                    "type": "add_liquidity",
                    "lb_pair": "POOL",
                    "position": "POS",
                    "lower_bin_id": 0,
                    "upper_bin_id": 1,
                    "amount_x": 100,
                    "amount_y": 100,
                    "bin_liquidity_dist": [
                        {"bin_id": 0, "weight": 1},
                        {"bin_id": 1, "weight": 1},
                    ],
                }
            )

    def test_parse_event_requires_known_type(self):
        with self.assertRaises(EventParseError):
            parse_event({"timestamp": 1000, "lb_pair": "POOL", "type": "not_a_dlmm_event"})

    def test_load_initial_state_bare_and_rich(self):
        bare = {"-1": [0, 10, 20], "0": [1, 2, 3]}
        state = load_initial_state(bare, pool="POOL", bin_step=100, active_bin=0)
        self.assertEqual(state.bins[-1].supply, 20)
        self.assertEqual(state.bins[0].amount_x, 1)

        rich = {
            "pool": "POOL",
            "bin_step": 25,
            "active_bin": 3,
            "timestamp": "2026-10-29T14:55:00Z",
            "reserve_x": 100,
            "reserve_y": 200,
            "bins": [{"bin_id": 3, "amount_x": 5, "amount_y": 6, "supply": 7}],
        }
        state = load_initial_state(rich)
        self.assertEqual(state.bin_step, 25)
        self.assertEqual(state.active_bin, 3)
        self.assertEqual(state.timestamp, 1793285700000)
        self.assertEqual(state.reserve_x, 100)

    def test_load_initial_state_requires_metadata(self):
        with self.assertRaises(IndexerStateError):
            load_initial_state({"0": [1, 2, 3]}, pool="POOL", bin_step=100)


class ShareMathTests(unittest.TestCase):
    def test_mint_shares_matches_core(self):
        random.seed(7)
        cases = [
            (0, 0, 0, ONE, 1000, 2000),
            (1000, 2000, 10**20, ONE, 500, 0),
            (1000, 2000, 10**20, price_from_id(-10, 100), 0, 500),
        ]
        for _ in range(50):
            amount_x = random.randrange(0, 10**12)
            amount_y = random.randrange(0, 10**12)
            supply = random.randrange(0, 10**24)
            bin_id = random.randrange(-100, 100)
            dx = random.randrange(0, 10**9)
            dy = random.randrange(0, 10**9)
            cases.append((amount_x, amount_y, supply, price_from_id(bin_id, 100), dx, dy))
        for amount_x, amount_y, supply, price, dx, dy in cases:
            core_bin = Bin(amount_x=amount_x, amount_y=amount_y, liquidity_supply=supply)
            expected, _, _ = _mint_shares(core_bin, price, dx, dy)
            self.assertEqual(
                mint_shares(amount_x, amount_y, supply, price, dx, dy),
                expected,
            )


class SwapTests(unittest.TestCase):
    def test_swap_matches_core_exactly(self):
        """A frais agrege egal, les deltas de bins doivent etre identiques au coeur."""
        for amount in (500, 1000, 1500, 2500, 5000):
            with self.subTest(amount=amount):
                params = PoolParams(bin_step=100, base_factor=2500)
                core = LbPool(params, active_id=0, now=0)
                for bin_id in (0, -1, -2, -3):
                    bin_state = core.bin(bin_id)
                    bin_state.amount_x = 0
                    bin_state.amount_y = 1000
                    bin_state.liquidity_supply = SUPPLY
                result = core.swap(amount, True, now=1)
                fee = result.lp_fee + result.protocol_fee
                engine = make_engine(
                    {
                        0: (0, 1000, SUPPLY),
                        -1: (0, 1000, SUPPLY),
                        -2: (0, 1000, SUPPLY),
                        -3: (0, 1000, SUPPLY),
                    }
                )
                engine.apply(
                    swap(
                        amount_in=amount,
                        end_bin=result.active_id,
                        fee=fee,
                        protocol_fee=result.protocol_fee,
                    )
                )
                for bin_id in (0, -1, -2, -3):
                    expected = core.bins.get(bin_id)
                    actual = engine.bins.get(bin_id)
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        self.assertIsNotNone(actual)
                        self.assertEqual(actual.amount_x, expected.amount_x)
                        self.assertEqual(actual.amount_y, expected.amount_y)
                self.assertEqual(engine.active_bin, result.active_id)

    def test_swap_single_bin_fee_on_input(self):
        engine = make_engine()
        applied = engine.apply(swap(amount_in=1000, fee=3, protocol_fee=1))
        bin_state = engine.bins[0]
        self.assertEqual(bin_state.amount_x, 997)
        self.assertEqual(bin_state.amount_y, 1_000_000 - 997)
        self.assertEqual(engine.reserve_x, 1000)
        self.assertEqual(engine.unclaimed_lp_fee_x, 2)
        self.assertEqual(engine.protocol_fee_x, 1)
        self.assertEqual(applied.volume, 1000)
        self.assertEqual(applied.fees, 2)
        self.assertEqual(sum(applied.bin_volumes.values()), applied.volume)
        self.assertEqual(sum(applied.bin_fees.values()), applied.fees)
        self.assertEqual(engine.active_bin, 0)
        self.assertEqual(engine.check_invariants(), 0)
        self.assertEqual(engine.reserve_x, engine._bins_x_total + 2 + 1)

    def test_swap_crosses_multiple_bins(self):
        engine = make_engine(
            {0: (0, 1000, SUPPLY), -1: (0, 1000, SUPPLY), -2: (0, 1000, SUPPLY)}
        )
        applied = engine.apply(swap(amount_in=2500, fee=20, protocol_fee=1, end_bin=-2))
        self.assertEqual(engine.bins[0].amount_y, 0)
        self.assertEqual(engine.bins[-1].amount_y, 0)
        self.assertGreater(engine.bins[-2].amount_y, 0)
        self.assertEqual(engine.active_bin, -2)
        self.assertEqual(sum(applied.bin_volumes.values()), applied.volume)
        self.assertEqual(sum(applied.bin_fees.values()), applied.fees)
        self.assertEqual(engine.check_invariants(), 0)
        self.assertIn(-1, applied.visited_bins)
        self.assertLess(applied.price_path[-1], applied.price_path[0])

    def test_swap_fee_on_output(self):
        engine = make_engine({0: (1_000_000, 0, SUPPLY)})
        applied = engine.apply(
            swap(
                amount_in=1000,
                swap_for_y=False,
                start_bin=0,
                end_bin=0,
                fee=3,
                fee_on_input=False,
            )
        )
        self.assertEqual(engine.bins[0].amount_x, 1_000_000 - 1000)
        self.assertEqual(engine.reserve_x, 1_000_000 - 997)
        self.assertEqual(engine.unclaimed_lp_fee_x, 3)
        self.assertEqual(applied.volume, 1000)
        self.assertEqual(applied.fees, 3)
        self.assertEqual(engine.check_invariants(), 0)

    def test_swap_out_mismatch_state_and_event_policies(self):
        state_engine = make_engine({0: (0, 1000, SUPPLY)})
        state_engine.apply(swap(amount_in=500, amount_out=400, fee=0))
        self.assertEqual(state_engine.bins[0].amount_y, 500)
        self.assertEqual(state_engine.stats["swap_out_mismatch"], 1)

        event_engine = make_engine({0: (0, 1000, SUPPLY)}, out_policy="event")
        event_engine.apply(swap(amount_in=500, amount_out=400, fee=0))
        self.assertEqual(event_engine.bins[0].amount_y, 600)
        self.assertEqual(event_engine.stats["swap_out_mismatch"], 1)
        self.assertEqual(event_engine.check_invariants(), 0)

        output_fee_engine = make_engine({0: (1000, 0, SUPPLY)}, out_policy="event")
        output_fee_engine.apply(
            Event(
                timestamp=1,
                type="swap",
                pool="POOL",
                amount_in=100,
                amount_out=90,
                swap_for_y=False,
                start_bin=0,
                end_bin=0,
                fee=5,
                fee_on_input=False,
            )
        )
        self.assertEqual(output_fee_engine.bins[0].amount_x, 905)
        self.assertEqual(output_fee_engine.reserve_x, 910)
        self.assertEqual(output_fee_engine.unclaimed_lp_fee_x, 5)
        self.assertEqual(output_fee_engine.check_invariants(), 0)

    def test_swap_missing_liquidity_warns(self):
        engine = make_engine({0: (0, 10, SUPPLY), -1: (0, 10, SUPPLY)})
        applied = engine.apply(swap(amount_in=1000, fee=0, end_bin=-1))
        self.assertEqual(engine.stats["swap_unconsumed_input"], 1)
        self.assertTrue(any(item.code == "swap_unconsumed_input" for item in engine.warnings.examples))
        self.assertEqual(applied.volume, 20)
        self.assertEqual(engine.check_invariants(), 0)

    def test_swap_no_liquidity_keeps_active(self):
        engine = make_engine({0: (0, 0, 0)})
        engine.apply(swap(amount_in=1000, fee=0, start_bin=0, end_bin=None))
        self.assertEqual(engine.active_bin, 0)
        self.assertEqual(engine.stats["swap_no_liquidity"], 1)
        self.assertEqual(engine.check_invariants(), 0)

    def test_swap_active_bin_end_authoritative(self):
        engine = make_engine({0: (0, 1_000_000, SUPPLY), -1: (0, 1_000_000, SUPPLY)})
        engine.apply(swap(amount_in=10, start_bin=0, end_bin=-1))
        self.assertEqual(engine.active_bin, -1)
        self.assertEqual(engine.stats["swap_end_bin_mismatch"], 1)


class CoreParityTests(unittest.TestCase):
    """Comparaisons randomisees avec le moteur coeur (lecture seule)."""

    def test_random_swaps_match_core(self):
        import random

        rng = random.Random(11)
        for _ in range(15):
            bin_step = rng.choice((25, 50, 100, 200))
            core = LbPool(PoolParams(bin_step=bin_step, base_factor=2500), active_id=0, now=0)
            initial: dict[int, tuple[int, int, int]] = {}
            for bin_id in range(-8, 9):
                amount_x = rng.randrange(0, 10**6)
                amount_y = rng.randrange(0, 10**6)
                supply = SUPPLY if (amount_x or amount_y) else 0
                state = core.bin(bin_id)
                state.amount_x = amount_x
                state.amount_y = amount_y
                state.liquidity_supply = supply
                initial[bin_id] = (amount_x, amount_y, supply)
            amount = rng.randrange(1, 10**6)
            result = core.swap(amount, True, now=1)
            fee = result.lp_fee + result.protocol_fee
            engine = StateEngine(
                InitialPoolState(
                    pool="POOL",
                    bin_step=bin_step,
                    active_bin=0,
                    bins={k: BinSnapshot(*v) for k, v in initial.items()},
                )
            )
            engine.apply(
                swap(
                    amount_in=amount,
                    end_bin=result.active_id,
                    fee=fee,
                    protocol_fee=result.protocol_fee,
                )
            )
            for bin_id, (_, _, _) in initial.items():
                expected = core.bins.get(bin_id)
                actual = engine.bins.get(bin_id)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual.amount_x, expected.amount_x)
                    self.assertEqual(actual.amount_y, expected.amount_y)
            self.assertEqual(engine.active_bin, result.active_id)

    def test_random_adds_and_full_removals_match_core(self):
        import random

        rng = random.Random(12)
        for _ in range(10):
            bin_step = rng.choice((25, 50, 100))
            core = LbPool(PoolParams(bin_step=bin_step, base_factor=2500), active_id=0, now=0)
            initial: dict[int, tuple[int, int, int]] = {}
            for bin_id in range(-6, 7):
                amount_x = rng.randrange(0, 10**7)
                amount_y = rng.randrange(0, 10**7)
                supply = SUPPLY if (amount_x or amount_y) else 0
                state = core.bin(bin_id)
                state.amount_x = amount_x
                state.amount_y = amount_y
                state.liquidity_supply = supply
                initial[bin_id] = (amount_x, amount_y, supply)
            lower = rng.randrange(-4, 0)
            width = rng.randrange(1, 5)
            upper = lower + width - 1
            core_position = Position.open(lower, width)
            used_x, used_y = core_position.deposit(
                core,
                rng.randrange(0, 10**8),
                rng.randrange(0, 10**8),
                rng.choice(("spot", "curve", "bidask")),
            )
            deltas: list[tuple[int, int, int]] = []
            for bin_id in range(lower, upper + 1):
                state = core.bins.get(bin_id)
                original_x, original_y, _ = initial.get(bin_id, (0, 0, 0))
                if state is not None:
                    deltas.append(
                        (bin_id, state.amount_x - original_x, state.amount_y - original_y)
                    )
            engine = StateEngine(
                InitialPoolState(
                    pool="POOL",
                    bin_step=bin_step,
                    active_bin=0,
                    bins={k: BinSnapshot(*v) for k, v in initial.items()},
                )
            )
            engine.apply(
                Event(
                    timestamp=1,
                    type="add_liquidity",
                    pool="POOL",
                    position="POS",
                    lower_bin=lower,
                    upper_bin=upper,
                    amount_x=used_x,
                    amount_y=used_y,
                    bin_amounts=tuple(deltas),
                )
            )
            for bin_id in range(lower, upper + 1):
                expected = core.bins.get(bin_id)
                actual = engine.bins.get(bin_id)
                if expected is not None:
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual.supply, expected.liquidity_supply)
                    self.assertEqual(actual.amount_x, expected.amount_x)
                    self.assertEqual(actual.amount_y, expected.amount_y)
            shares = tuple(
                (bin_id, engine.positions["POS"].shares.get(bin_id, 0))
                for bin_id in range(lower, upper + 1)
            )
            core_position.withdraw_all(core)
            engine.apply(
                Event(
                    timestamp=2,
                    type="remove_liquidity",
                    pool="POOL",
                    position="POS",
                    bin_shares=shares,
                )
            )
            for bin_id in range(lower, upper + 1):
                expected = core.bins.get(bin_id)
                actual = engine.bins.get(bin_id)
                if expected is None:
                    self.assertIsNone(actual)
                else:
                    self.assertIsNotNone(actual)
                    self.assertEqual(actual.amount_x, expected.amount_x)
                    self.assertEqual(actual.amount_y, expected.amount_y)
                    self.assertEqual(actual.supply, expected.liquidity_supply)
            self.assertEqual(engine.check_invariants(), 0)


class LiquidityTests(unittest.TestCase):
    def test_add_exact_and_remove_half(self):
        engine = make_engine({0: (0, 0, 0)})
        applied = engine.apply(
            add_event(amount_x=1000, amount_y=2000, bin_amounts=((0, 1000, 2000),))
        )
        record = applied.liquidity_events[0]
        self.assertEqual(record.type, "add_liquidity")
        self.assertEqual((record.amount_x, record.amount_y), (1000, 2000))
        self.assertEqual(record.shares, 1000 * ONE + 2000 * (1 << 64))
        self.assertEqual(engine.bins[0].supply, record.shares)
        self.assertEqual(engine.positions["POS"].shares[0], record.shares)
        self.assertEqual(engine.reserve_x, 1000)
        self.assertEqual(engine.reserve_y, 2000)
        self.assertEqual(engine.check_invariants(), 0)

        half = record.shares // 2
        removed = engine.apply(
            Event(
                timestamp=2000,
                type="remove_liquidity",
                pool="POOL",
                position="POS",
                bin_shares=((0, half),),
            )
        )
        self.assertEqual(engine.bins[0].supply, record.shares - half)
        self.assertEqual(engine.positions["POS"].shares[0], record.shares - half)
        self.assertEqual(removed.liquidity_events[0].shares, half)
        self.assertAlmostEqual(
            removed.liquidity_events[0].amount_x / 1000,
            0.5,
            delta=0.01,
        )
        self.assertEqual(engine.check_invariants(), 0)

    def test_add_fallback_spot_distribution(self):
        engine = make_engine({i: (0, 0, 0) for i in range(-2, 3)})
        applied = engine.apply(
            add_event(amount_x=1000, amount_y=1000, lower=-2, upper=2)
        )
        record = applied.liquidity_events[0]
        self.assertEqual(engine.stats["add_approx"], 1)
        self.assertLessEqual(record.amount_x, 1000)
        self.assertLessEqual(record.amount_y, 1000)
        self.assertEqual(engine.reserve_x, record.amount_x)
        self.assertEqual(engine.reserve_y, record.amount_y)
        self.assertTrue(any(engine.bins[bin_id].supply > 0 for bin_id in range(-2, 3)))
        self.assertEqual(engine.check_invariants(), 0)

    def test_remove_with_bin_amounts_infers_shares(self):
        engine = make_engine({0: (0, 0, 0)})
        engine.apply(add_event(amount_x=1000, amount_y=1000, bin_amounts=((0, 1000, 1000),)))
        applied = engine.apply(
            Event(
                timestamp=2000,
                type="remove_liquidity",
                pool="POOL",
                position="POS",
                bin_amounts=((0, 500, 500),),
            )
        )
        self.assertEqual(engine.stats["remove_inferred"], 1)
        self.assertGreater(applied.liquidity_events[0].shares, 0)
        self.assertEqual(engine.check_invariants(), 0)

    def test_remove_with_bin_bps(self):
        engine = make_engine({0: (0, 0, 0)})
        engine.apply(add_event(amount_x=1000, amount_y=1000, bin_amounts=((0, 1000, 1000),)))
        shares_before = engine.positions["POS"].shares[0]
        engine.apply(
            Event(
                timestamp=2000,
                type="remove_liquidity",
                pool="POOL",
                position="POS",
                lower_bin=0,
                upper_bin=0,
                bin_remove_bps=((0, 5000),),
            )
        )
        self.assertEqual(engine.positions["POS"].shares[0], shares_before // 2)
        self.assertEqual(engine.check_invariants(), 0)

    def test_remove_unknown_position_uses_unattributed_supply(self):
        engine = make_engine({0: (1000, 1000, SUPPLY)})
        applied = engine.apply(
            Event(
                timestamp=2000,
                type="remove_liquidity",
                pool="POOL",
                position="UNKNOWN",
                bin_amounts=((0, 100, 100),),
            )
        )
        self.assertGreater(applied.liquidity_events[0].shares, 0)
        self.assertEqual(engine.positions["UNKNOWN"].shares, {})
        self.assertEqual(engine.check_invariants(), 0)

    def test_remove_unknown_position_cannot_burn_tracked_supply(self):
        engine = make_engine({0: (1000, 1000, SUPPLY)})
        engine.apply(
            add_event(
                amount_x=1000,
                amount_y=1000,
                bin_amounts=((0, 1000, 1000),),
            )
        )
        # Toute la supply initiale et ajoutee est maintenant suivie par POS.
        engine.bins[0].tracked += engine.bins[0].unattributed
        engine.bins[0].unattributed = 0
        applied = engine.apply(
            Event(
                timestamp=2000,
                type="remove_liquidity",
                pool="POOL",
                position="UNKNOWN",
                bin_shares=((0, 10**19),),
            )
        )
        self.assertEqual(applied.liquidity_events[0].shares, 0)
        self.assertEqual(engine.stats["remove_burn_clamped"], 1)
        self.assertEqual(engine.check_invariants(), 0)

    def test_position_create_add_close_lifecycle(self):
        engine = make_engine({0: (0, 0, 0)})
        engine.apply(
            Event(
                timestamp=1000,
                type="position_create",
                pool="POOL",
                position="POS",
                owner="OWNER",
                lower_bin=0,
                upper_bin=0,
            )
        )
        engine.apply(add_event(amount_x=1000, amount_y=1000, bin_amounts=((0, 1000, 1000),)))
        engine.apply(
            Event(
                timestamp=3000,
                type="position_close",
                pool="POOL",
                position="POS",
            )
        )
        position = engine.positions["POS"]
        self.assertEqual(position.closed_at, 3000)
        self.assertFalse(position.opened_at_estimated)
        self.assertEqual(engine.positions["POS"].shares, {})
        self.assertNotIn(0, engine.bins)
        self.assertEqual(engine._bins_x_total, 0)
        self.assertEqual(engine._bins_y_total, 0)
        self.assertEqual(engine.check_invariants(), 0)
        rows = engine.position_rows()
        self.assertEqual(rows[0]["status"], "closed")
        self.assertEqual(rows[0]["liquidity"], 0)

    def test_claim_pays_only_tracked_fees(self):
        engine = make_engine({0: (0, 1_000_000, SUPPLY)})
        engine.apply(add_event(amount_x=0, amount_y=10_000, bin_amounts=((0, 0, 10_000),)))
        engine.apply(swap(amount_in=1000, fee=3, timestamp=2000))
        applied = engine.apply(
            Event(
                timestamp=3000,
                type="claim_fee",
                pool="POOL",
                position="POS",
                fee_x=10,
            )
        )
        self.assertEqual(applied.liquidity_events[0].fees, 3)
        self.assertEqual(engine.stats["claim_over_tracked"], 1)
        self.assertEqual(engine.unclaimed_lp_fee_x, 0)
        self.assertEqual(engine.check_invariants(), 0)

    def test_initial_reserve_offset_can_pay_claims(self):
        engine = make_engine(
            {0: (0, 1000, SUPPLY)},
            reserve_x=100,
            reserve_y=1000,
        )
        self.assertEqual(engine.reserve_offset_x, 100)
        applied = engine.apply(
            Event(
                timestamp=2000,
                type="claim_fee",
                pool="POOL",
                position="UNKNOWN",
                fee_x=40,
            )
        )
        self.assertEqual(applied.liquidity_events[0].fees, 40)
        self.assertEqual(engine.reserve_x, 60)
        self.assertEqual(engine.check_invariants(), 0)

    def test_limit_order_ignored_and_applied(self):
        event = Event(
            timestamp=1000,
            type="limit_order_place",
            pool="POOL",
            position="LIMIT",
            owner="OWNER",
            lower_bin=1,
            upper_bin=1,
            amount_x=1000,
            amount_y=0,
            bin_amounts=((1, 1000, 0),),
        )
        ignored = make_engine({0: (0, 1000, SUPPLY)})
        ignored.apply(event)
        self.assertEqual(ignored.stats["limit_orders_ignored"], 1)
        self.assertNotIn(1, ignored.bins)

        applied_engine = make_engine({0: (0, 1000, SUPPLY)}, apply_limit_orders=True)
        applied = applied_engine.apply(event)
        self.assertEqual(applied.liquidity_events[0].type, "limit_order_place")
        self.assertIn("limit:LIMIT", applied_engine.positions)
        self.assertEqual(applied_engine.bins[1].amount_x, 1000)

    def test_rebalance_is_skipped(self):
        engine = make_engine()
        before = engine.reserve_x
        applied = engine.apply(
            Event(timestamp=1000, type="rebalance", pool="POOL", position="POS")
        )
        self.assertEqual(engine.stats["rebalance_skipped"], 1)
        self.assertEqual(applied.liquidity_events[0].type, "rebalance")
        self.assertEqual(engine.reserve_x, before)
        self.assertIn("rebalance_unsupported", engine.warnings.counts)


class InvariantTests(unittest.TestCase):
    def test_initial_state_rejects_unrepresentable_price(self):
        with self.assertRaises(IndexerStateError):
            make_engine({10000: (1, 0, SUPPLY)}, active_bin=0)
        with self.assertRaises(IndexerStateError):
            make_engine({0: (1, 0, SUPPLY)}, active_bin=10000)

    def test_active_bin_out_of_bounds_is_clamped_and_reported(self):
        engine = make_engine()
        engine.apply(
            swap(
                amount_in=10,
                swap_for_y=False,
                start_bin=0,
                end_bin=MAX_BIN_ID + 50,
            )
        )
        self.assertLess(engine.active_bin, MAX_BIN_ID)
        self.assertGreaterEqual(engine.active_bin, 0)
        self.assertEqual(engine.violations.counts["active_bin_out_of_bounds"], 1)

    def test_strict_mode_raises(self):
        engine = make_engine(strict=True)
        engine.apply(
            swap(
                amount_in=10,
                swap_for_y=False,
                start_bin=0,
                end_bin=MAX_BIN_ID + 50,
            )
        )
        with self.assertRaises(InvariantError):
            engine.check_invariants()

    def test_manual_negative_bin_and_supply_are_detected(self):
        engine = make_engine()
        engine.bins[0].amount_x = -1
        engine.bins[0].supply = 0
        engine.bins[0].tracked = 0
        engine.bins[0].unattributed = 5
        engine.check_invariants()
        self.assertGreater(engine.violations.counts["negative_bin_amount"], 0)
        self.assertGreater(engine.violations.counts["supply_mismatch"], 0)

    def test_volume_and_fee_sums_are_invariant(self):
        engine = make_engine(
            {0: (0, 1000, SUPPLY), -1: (0, 1000, SUPPLY), 1: (1000, 0, SUPPLY)}
        )
        applied = engine.apply(swap(amount_in=1500, fee=10, end_bin=-1))
        self.assertEqual(applied.volume, sum(applied.bin_volumes.values()))
        self.assertEqual(applied.fees, sum(applied.bin_fees.values()))
        applied2 = engine.apply(
            swap(
                amount_in=500,
                swap_for_y=False,
                start_bin=-1,
                end_bin=1,
                fee=5,
                timestamp=2000,
            )
        )
        self.assertEqual(applied2.volume, sum(applied2.bin_volumes.values()))
        self.assertEqual(applied2.fees, sum(applied2.bin_fees.values()))
        self.assertEqual(engine.check_invariants(), 0)


class AggregationTests(unittest.TestCase):
    def test_bucket_boundary_and_ohlc(self):
        engine = make_engine(
            {0: (0, 1000, SUPPLY), -1: (0, 1000, SUPPLY)}
        )
        events = [
            swap(amount_in=1500, fee=10, end_bin=-1, timestamp=60_000),
            add_event(
                amount_x=100,
                amount_y=100,
                bin_amounts=((0, 100, 100),),
                timestamp=5 * 60_000,
            ),
            Event(
                timestamp=360_000,
                type="claim_fee",
                pool="POOL",
                position="POS",
                fee_x=1,
            ),
            Event(
                timestamp=11 * 60_000,
                type="remove_liquidity",
                pool="POOL",
                position="POS",
                bin_shares=((0, 10**19),),
            ),
        ]
        bundle = collect_tables(engine, events, start_ts=0, end_ts=15 * 60_000)
        self.assertEqual(bundle.rows["pool_state_5m"], 3)
        self.assertEqual(bundle.rows["liquidity_events"], 3)
        self.assertEqual([row["timestamp"] for row in bundle.pool_state_5m], [0, 300_000, 600_000])
        first = bundle.pool_state_5m[0]
        self.assertAlmostEqual(first["volume"], 1500, delta=10)
        self.assertGreater(first["volume"], 0)
        self.assertEqual(first["swap_count"], 1)
        self.assertLess(first["close"], first["open"])
        self.assertEqual(first["high"], first["open"])
        self.assertEqual(first["low"], first["close"])
        self.assertEqual(first["bucket_end"], 300_000)
        second = bundle.pool_state_5m[1]
        self.assertEqual(second["volume"], 0)
        self.assertEqual(second["swap_count"], 0)
        third = bundle.pool_state_5m[2]
        self.assertEqual(third["volume"], 0)
        self.assertEqual(third["open"], second["close"])

        for pool_row in bundle.pool_state_5m:
            bins = [
                row
                for row in bundle.bin_state_5m
                if row["timestamp"] == pool_row["timestamp"]
            ]
            self.assertEqual(sum(row["volume_in_bin"] for row in bins), pool_row["volume"])
            self.assertEqual(sum(row["fees_in_bin"] for row in bins), pool_row["fees"])
            self.assertTrue(any(row["is_active"] for row in bins))

    def test_empty_buckets_are_carried_forward(self):
        engine = make_engine()
        events = [
            swap(amount_in=100, fee=1, timestamp=0),
            swap(amount_in=100, fee=1, timestamp=20 * 60_000),
        ]
        bundle = collect_tables(engine, events, start_ts=0, end_ts=25 * 60_000)
        self.assertEqual(bundle.rows["pool_state_5m"], 5)
        for row in bundle.pool_state_5m[1:4]:
            self.assertEqual(row["volume"], 0)
            self.assertEqual(row["open"], row["close"])
            self.assertEqual(row["high"], row["low"])

    def test_no_fill_empty(self):
        engine = make_engine()
        events = [
            swap(amount_in=100, fee=1, timestamp=0),
            swap(amount_in=100, fee=1, timestamp=10 * 60_000),
        ]
        bundle = collect_tables(
            engine, events, start_ts=0, end_ts=15 * 60_000, fill_empty=False
        )
        self.assertEqual(
            [row["timestamp"] for row in bundle.pool_state_5m],
            [0, 600_000],
        )

    def test_warmup_events_before_window_are_applied(self):
        engine = make_engine()
        events = [
            swap(amount_in=500, fee=5, timestamp=60_000),
            swap(amount_in=100, fee=1, timestamp=10 * 60_000),
        ]
        bundle = collect_tables(engine, events, start_ts=5 * 60_000, end_ts=15 * 60_000)
        self.assertEqual(bundle.pool_state_5m[0]["timestamp"], 300_000)
        self.assertEqual(bundle.pool_state_5m[0]["open"], 1.0)
        self.assertEqual(bundle.liquidity_events, [])
        self.assertEqual(engine.stats["swaps"], 2)

    def test_other_pool_events_are_filtered(self):
        engine = make_engine()
        other = Event(
            timestamp=1000,
            type="swap",
            pool="OTHER",
            amount_in=10,
            swap_for_y=True,
            fee=1,
        )
        bundle = collect_tables(engine, [other], start_ts=0, end_ts=300_000)
        self.assertEqual(bundle.rows["pool_state_5m"], 1)
        self.assertIn("other_pool_event", engine.warnings.counts)
        self.assertEqual(engine.stats["swaps"], 0)

    def test_dedupe_exact_events(self):
        engine = make_engine()
        event = swap(amount_in=100, fee=1, timestamp=0)
        event2 = swap(amount_in=100, fee=1, timestamp=0)
        bundle = collect_tables(engine, [event, event2], start_ts=0, end_ts=300_000)
        self.assertEqual(engine.stats["swaps"], 1)
        self.assertEqual(bundle.pool_state_5m[0]["volume"], 100)
        self.assertIn("duplicate_event", engine.warnings.counts)


class ParquetTests(unittest.TestCase):
    def test_required_columns_are_present(self):
        expected = {
            "pool_state_5m": [
                "timestamp",
                "pool",
                "open",
                "high",
                "low",
                "close",
                "volume",
                "fees",
                "active_bin",
                "reserve_x",
                "reserve_y",
                "tvl",
                "price",
            ],
            "bin_state_5m": [
                "timestamp",
                "pool",
                "bin_id",
                "amount_x",
                "amount_y",
                "supply",
                "volume_in_bin",
                "fees_in_bin",
                "is_active",
            ],
            "liquidity_events": [
                "timestamp",
                "pool",
                "position",
                "owner",
                "type",
                "lower_bin",
                "upper_bin",
                "amount_x",
                "amount_y",
                "shares",
                "fees",
            ],
            "positions": [
                "position",
                "pool",
                "owner",
                "lower_bin",
                "upper_bin",
                "liquidity",
                "opened_at",
                "closed_at",
            ],
        }
        for name, columns in expected.items():
            self.assertEqual(TABLE_SCHEMAS[name].names[: len(columns)], columns)

    def _bundle(self):
        engine = make_engine({0: (0, 1000, SUPPLY), -1: (0, 1000, SUPPLY)})
        events = [
            swap(amount_in=500, fee=5, end_bin=-1, timestamp=60_000),
            add_event(
                amount_x=100,
                amount_y=100,
                bin_amounts=((0, 100, 100),),
                timestamp=5 * 60_000,
            ),
        ]
        return collect_tables(engine, events, start_ts=0, end_ts=10 * 60_000)

    def test_rows_to_table_types(self):
        bundle = self._bundle()
        pool_table = rows_to_table(bundle.pool_state_5m, POOL_STATE_SCHEMA)
        self.assertEqual(pool_table.schema, POOL_STATE_SCHEMA)
        self.assertGreater(pool_table.num_rows, 0)
        bin_table = rows_to_table(bundle.bin_state_5m, BIN_STATE_SCHEMA)
        self.assertEqual(bin_table.schema, BIN_STATE_SCHEMA)
        for schema, rows in [
            (LIQUIDITY_EVENT_SCHEMA, bundle.liquidity_events),
            (POSITION_SCHEMA, bundle.positions),
        ]:
            table = rows_to_table(rows, schema)
            self.assertEqual(table.schema, schema)

    def test_write_tables_roundtrip(self):
        bundle = self._bundle()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_tables(bundle, tmp)
            self.assertEqual(manifest["rows"]["pool_state_5m"], bundle.rows["pool_state_5m"])
            for name in (
                "pool_state_5m",
                "bin_state_5m",
                "liquidity_events",
                "positions",
            ):
                table = pq.read_table(Path(tmp) / f"{name}.parquet")
                self.assertEqual(table.num_rows, manifest["rows"][name])
                self.assertGreaterEqual(table.num_columns, 9 if name == "bin_state_5m" else 11)
            pool = pq.read_table(Path(tmp) / "pool_state_5m.parquet").to_pylist()
            self.assertEqual(pool[0]["pool"], "POOL")
            self.assertEqual(pool[0]["timestamp"].tzinfo is not None, True)
            bins = pq.read_table(Path(tmp) / "bin_state_5m.parquet").to_pylist()
            self.assertTrue(all(int(row["supply"]) >= 0 for row in bins))
            manifest_disk = json.loads((Path(tmp) / "manifest.json").read_text())
            self.assertEqual(manifest_disk["pool"], "POOL")
            self.assertEqual(manifest_disk["freq_minutes"], 5)

    def test_write_reconstruction_streaming(self):
        engine = make_engine({0: (0, 1000, SUPPLY)})
        events = [swap(amount_in=100, fee=1, timestamp=60_000)]
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_reconstruction(
                engine, events, tmp, start_ts=0, end_ts=10 * 60_000
            )
            self.assertEqual(manifest["rows"]["pool_state_5m"], 2)
            self.assertTrue((Path(tmp) / "pool_state_5m.parquet").exists())
            self.assertTrue((Path(tmp) / "manifest.json").exists())

    def test_empty_tables_are_valid_parquet(self):
        engine = make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_reconstruction(
                engine, [], tmp, start_ts=0, end_ts=5 * 60_000
            )
            self.assertEqual(manifest["rows"]["pool_state_5m"], 1)
            positions = pq.read_table(Path(tmp) / "positions.parquet")
            self.assertEqual(positions.num_rows, 0)
            self.assertEqual(positions.schema, POSITION_SCHEMA)

    def test_no_window_writes_empty_dataset(self):
        engine = make_engine()
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_reconstruction(engine, [], tmp)
            self.assertEqual(manifest["rows"]["pool_state_5m"], 0)
            for name in ("pool_state_5m", "bin_state_5m", "liquidity_events", "positions"):
                table = pq.read_table(Path(tmp) / f"{name}.parquet")
                self.assertEqual(table.num_rows, 0)

    def test_cli_build_tables(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            bins_path = tmp_path / "bins.json"
            events_path = tmp_path / "events.jsonl"
            out_dir = tmp_path / "tables"
            bins_path.write_text(
                json.dumps({str(i): [0, 1000, str(SUPPLY)] for i in range(-2, 3)})
            )
            rows = [
                {
                    "timestamp": 60_000,
                    "slot": 1,
                    "tx_index": 1,
                    "ix_path": [2],
                    "signature": "sig1",
                    "pool": "POOL",
                    "type": "swap",
                    "amount_in": 2000,
                    "swap_for_y": True,
                    "start_bin": 0,
                    "end_bin": -1,
                    "fee": 10,
                },
                {
                    "timestamp": 5 * 60_000,
                    "slot": 2,
                    "tx_index": 1,
                    "ix_path": [2],
                    "signature": "sig2",
                    "pool": "POOL",
                    "type": "add_liquidity",
                    "position": "POS",
                    "lower_bin": 0,
                    "upper_bin": 0,
                    "bin_amounts": [[0, 100, 100]],
                },
            ]
            events_path.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
            result = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "indexer" / "build_tables.py"),
                    "--initial-bins",
                    str(bins_path),
                    "--pool",
                    "POOL",
                    "--bin-step",
                    "100",
                    "--active-bin",
                    "0",
                    "--snapshot-timestamp",
                    "0",
                    "--events",
                    str(events_path),
                    "--out-dir",
                    str(out_dir),
                    "--start",
                    "0",
                    "--end",
                    str(10 * 60_000),
                    "--quiet",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue((out_dir / "pool_state_5m.parquet").exists())
            self.assertTrue((out_dir / "manifest.json").exists())
            manifest = json.loads((out_dir / "manifest.json").read_text())
            self.assertEqual(manifest["rows"]["pool_state_5m"], 2)
            self.assertEqual(manifest["invariants"]["total"], 0)


class EventLoadingTests(unittest.TestCase):
    def test_load_events_jsonl_and_parquet(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text(
                json.dumps(
                    {
                        "timestamp": 1000,
                        "pool": "POOL",
                        "type": "swap",
                        "amount_in": 100,
                        "swap_for_y": True,
                        "fee": 1,
                    }
                )
                + "\n"
            )
            events = load_events(path)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].amount_in, 100)

            table = pa.table(
                {
                    "timestamp": pa.array([2000], type=pa.int64()),
                    "pool": ["POOL"],
                    "type": ["swap"],
                    "amount_in": pa.array([200], type=pa.uint64()),
                    "swap_for_y": [True],
                    "fee": pa.array([2], type=pa.uint64()),
                }
            )
            parquet_path = Path(tmp) / "events.parquet"
            pq.write_table(table, parquet_path)
            events = load_events(parquet_path)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0].amount_in, 200)

    def test_load_events_skips_invalid(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "events.jsonl"
            path.write_text(
                '{"timestamp": 1, "pool": "POOL", "type": "bad"}\n'
                "not-json\n"
                '{"timestamp": 2, "pool": "POOL", "type": "swap", "amount_in": 1, '
                '"swap_for_y": true, "fee": 0}\n'
            )
            warnings = DiagnosticCollector()
            events = load_events(path, warnings=warnings)
            self.assertEqual(len(events), 1)
            self.assertEqual(warnings.counts["invalid_event"], 1)
            self.assertEqual(warnings.counts["invalid_json_line"], 1)

    def test_prepare_events_sorts_and_filters(self):
        events = [
            swap(amount_in=1, fee=0, timestamp=3000),
            swap(amount_in=2, fee=0, timestamp=1000),
            Event(timestamp=2000, type="swap", pool="OTHER", amount_in=3, fee=0, swap_for_y=True),
        ]
        prepared = prepare_events(events, pool="POOL")
        self.assertEqual([event.timestamp for event in prepared], [1000, 3000])


if __name__ == "__main__":
    unittest.main()
