"""Tests unitaires de l'espace d'action v2 (fonctions pures uniquement)."""

from __future__ import annotations

import math
import unittest

from meteora_lp.actions_v2 import (
    ACTION_KINDS,
    ALLOCATION_FRACTIONS,
    FACTORIZED_HEAD_SIZES,
    MAX_BINS,
    MAX_POSITIONS,
    SIDE_FRACTIONS,
    WIDTH_LABELS,
    WIDTH_PCTS,
    Action,
    ActionKind,
    PositionPlan,
    action_from_heads,
    action_space_size,
    allocate_capital,
    bins_to_pct,
    decode_action,
    describe_action,
    encode_action,
    head_indices,
    iter_actions,
    keep,
    open_reposition,
    range_bounds,
    required_bins,
    validate_action,
    validate_portfolio,
    width_bins,
    withdraw_partial,
    withdraw_shares,
    withdraw_total,
)


class WidthTests(unittest.TestCase):
    """Bornes, plafonnement et arrondis de la traduction largeur -> bins."""

    def test_expected_bins_for_gta6_and_mihao(self) -> None:
        # GTA6 et mihao-SOL (benchmark) ont un bin step de 20 bps (0.2 %).
        step = 20
        expected = [1, 3, 5, 10, 25, 48, 70, 70]
        self.assertEqual([width_bins(index, step) for index in range(8)], expected)
        self.assertEqual(required_bins(3, step), 10)  # 2 % = 10 bins sur GTA6
        self.assertEqual(required_bins(6, step), 92)  # 20 % = 92 bins, plafonne a 70

    def test_expected_bins_for_other_steps(self) -> None:
        self.assertEqual(
            [width_bins(index, 100) for index in range(8)],
            [1, 1, 1, 2, 5, 10, 19, 31],
        )
        self.assertEqual(
            [width_bins(index, 1) for index in range(8)],
            [1, 50, 70, 70, 70, 70, 70, 70],
        )

    def test_bins_are_monotonic_and_bounded(self) -> None:
        for step in (1, 5, 10, 20, 25, 100, 400):
            bins = [width_bins(index, step) for index in range(len(WIDTH_PCTS))]
            self.assertEqual(bins, sorted(bins), f"step={step}")
            self.assertTrue(all(1 <= value <= MAX_BINS for value in bins), f"step={step}")
            self.assertEqual(bins[0], 1, "1 bin doit toujours valoir 1 bin")

    def test_percentage_width_is_covered_exactly_by_ceil(self) -> None:
        step = 20
        for index, pct in enumerate(WIDTH_PCTS):
            if pct is None or required_bins(index, step) > MAX_BINS:
                continue
            bins = width_bins(index, step)
            self.assertGreaterEqual(bins_to_pct(bins, step), pct)
            self.assertLess(bins_to_pct(bins - 1, step), pct)

    def test_custom_max_bins_and_invalid_inputs(self) -> None:
        self.assertEqual([width_bins(index, 20, max_bins=5) for index in range(8)],
                         [1, 3, 5, 5, 5, 5, 5, 5])
        with self.assertRaises(ValueError):
            width_bins(0, 0)
        with self.assertRaises(TypeError):
            width_bins(0, 20.0)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            width_bins(8, 20)
        with self.assertRaises(ValueError):
            width_bins(0, 20, max_bins=0)
        with self.assertRaises(ValueError):
            bins_to_pct(-1, 20)


class RangeTests(unittest.TestCase):
    """Bornes de range, cote et largeur exacte en bins."""

    def test_edge_sides_are_exact(self) -> None:
        active = -4537
        self.assertEqual(range_bounds(active, 10, 0.0), (active + 1, active + 10))
        self.assertEqual(range_bounds(active, 10, 1.0), (active - 10, active - 1))

    def test_range_always_has_requested_width(self) -> None:
        for width in range(1, MAX_BINS + 1):
            for side in SIDE_FRACTIONS:
                lower, upper = range_bounds(-4537, width, side)
                self.assertEqual(upper - lower + 1, width, f"width={width} side={side}")

    def test_intermediate_side_includes_active_bin(self) -> None:
        active = -4537
        for width in range(1, 21):
            for side in (0.25, 0.5, 0.75):
                lower, upper = range_bounds(active, width, side)
                self.assertLessEqual(lower, active)
                self.assertGreaterEqual(upper, active)

    def test_one_bin_range(self) -> None:
        active = -4537
        self.assertEqual(range_bounds(active, 1, 0.5), (active, active))
        self.assertEqual(range_bounds(active, 1, 0.25), (active, active))
        self.assertEqual(range_bounds(active, 1, 0.75), (active, active))
        self.assertEqual(range_bounds(active, 1, 0.0), (active + 1, active + 1))
        self.assertEqual(range_bounds(active, 1, 1.0), (active - 1, active - 1))

    def test_center_is_symmetric_for_odd_widths(self) -> None:
        active = 100
        for width in (1, 3, 5, 7, 9):
            lower, upper = range_bounds(active, width, 0.5)
            self.assertEqual(active - lower, upper - active)

    def test_small_width_sides_stay_distinct(self) -> None:
        active = 100
        self.assertEqual(range_bounds(active, 2, 0.25), (active, active + 1))
        self.assertEqual(range_bounds(active, 2, 0.75), (active - 1, active))

    def test_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            range_bounds(0, 0, 0.5)
        with self.assertRaises(ValueError):
            range_bounds(0, 1, -0.1)
        with self.assertRaises(ValueError):
            range_bounds(0, 1, 1.1)
        with self.assertRaises(TypeError):
            range_bounds(0.5, 1, 0.5)  # type: ignore[arg-type]


class EncodingTests(unittest.TestCase):
    """Bijection entier <-> action et encodage factorise."""

    def test_space_size_consistency(self) -> None:
        expected = (
            1
            + 1
            + MAX_POSITIONS * len(WIDTH_PCTS) * len(SIDE_FRACTIONS)
            * len(("spot", "curve", "bidask")) * len(ALLOCATION_FRACTIONS)
            + MAX_POSITIONS * 4
        )
        self.assertEqual(action_space_size(), expected)
        self.assertEqual(action_space_size(), 970)
        self.assertEqual(FACTORIZED_HEAD_SIZES, (4, 2, 8, 5, 3, 4, 4))

    def test_full_roundtrip_is_bijective(self) -> None:
        seen = set()
        for index in range(action_space_size()):
            action = decode_action(index)
            self.assertEqual(encode_action(action), index)
            self.assertTrue(validate_action(action).valid, f"index={index}")
            # Encodage factorise : aller-retour sur les 7 tetes.
            self.assertEqual(action_from_heads(head_indices(action)), action)
            seen.add(encode_action(action))
        self.assertEqual(seen, set(range(action_space_size())))

    def test_iter_actions_covers_space(self) -> None:
        self.assertEqual([encode_action(action) for action in iter_actions()],
                         list(range(action_space_size())))

    def test_special_actions(self) -> None:
        self.assertEqual(encode_action(keep()), 0)
        self.assertEqual(encode_action(withdraw_total()), 1)
        self.assertEqual(decode_action(0).kind, ActionKind.KEEP)
        self.assertEqual(decode_action(1).kind, ActionKind.WITHDRAW_TOTAL)

    def test_open_index_layout(self) -> None:
        action = open_reposition(1, 3, side=0.25, shape="curve", allocation=0.5)
        # 2 + slot*480 + width*60 + side*12 + shape*4 + allocation
        expected = 2 + 1 * 480 + 3 * 60 + 1 * 12 + 1 * 4 + 1
        self.assertEqual(encode_action(action), expected)
        self.assertEqual(decode_action(expected), action)

    def test_partial_index_layout(self) -> None:
        action = withdraw_partial(1, 0.75)
        self.assertEqual(encode_action(action), 962 + 1 * 4 + 2)
        self.assertEqual(decode_action(encode_action(action)), action)

    def test_decode_rejects_bad_indices(self) -> None:
        for bad in (-1, action_space_size(), action_space_size() + 10):
            with self.assertRaises(ValueError):
                decode_action(bad)
        with self.assertRaises(TypeError):
            decode_action(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            decode_action("12")  # type: ignore[arg-type]

    def test_constructors_validate_fields(self) -> None:
        with self.assertRaises(ValueError):
            PositionPlan(width=8)
        with self.assertRaises(ValueError):
            PositionPlan(side=0.33)
        with self.assertRaises(ValueError):
            PositionPlan(shape="gaussian")
        with self.assertRaises(ValueError):
            PositionPlan(allocation=0.1)
        with self.assertRaises(TypeError):
            Action(ActionKind.OPEN_REPOSITION)  # plan manquant
        with self.assertRaises(TypeError):
            Action(ActionKind.OPEN_REPOSITION, plan={"width": 0})  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            Action(ActionKind.KEEP, plan=PositionPlan())
        with self.assertRaises(ValueError):
            withdraw_partial(0, 0.3)
        with self.assertRaises(ValueError):
            withdraw_partial(2, 0.5)
        with self.assertRaises(ValueError):
            open_reposition(0, 0, side=0.5, shape="spot", allocation=0.1)
        # Les bornes hautes sont acceptees.
        self.assertEqual(withdraw_partial(1, 1.0).fraction, 1.0)
        self.assertEqual(open_reposition(1, 7, side=1.0, shape="bidask", allocation=1.0).slot, 1)

    def test_factorized_heads_ignore_inactive_fields(self) -> None:
        self.assertEqual(head_indices(keep()), (0, 0, 0, 0, 0, 0, 0))
        self.assertEqual(head_indices(withdraw_total()), (3, 0, 0, 0, 0, 0, 0))
        partial = withdraw_partial(1, 0.25)
        self.assertEqual(head_indices(partial), (2, 1, 0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            action_from_heads((0, 0, 0, 0, 0, 0))
        with self.assertRaises(ValueError):
            action_from_heads((2, 0, 0, 0, 0, 0, 4))
        with self.assertRaises(ValueError):
            action_from_heads((0, 2, 0, 0, 0, 0, 0))
        with self.assertRaises(TypeError):
            action_from_heads((0.0, 0, 0, 0, 0, 0, 0))  # type: ignore[arg-type]


class AllocationTests(unittest.TestCase):
    """Coherence des allocations de capital et des retraits partiels."""

    def test_validate_portfolio_accepts_consistent_allocations(self) -> None:
        for positions in (
            (),
            (0.0,),
            (0.5,),
            (1.0,),
            (0.0, 0.0),
            (0.0, 0.5),
            (0.5, 0.0),
            (0.5, 0.5),
            (0.25, 0.75),
        ):
            self.assertTrue(validate_portfolio(positions).valid, positions)

    def test_validate_portfolio_rejects_inconsistent_allocations(self) -> None:
        cases = {
            (0.6, 0.6): "somme",
            (-0.1,): "hors",
            (1.2,): "hors",
            (0.2, 0.3, 0.5): "trop",
            (float("nan"),): "non finie",
        }
        for positions, needle in cases.items():
            result = validate_portfolio(positions)
            self.assertFalse(result, positions)
            self.assertTrue(any(needle in error for error in result.errors), result.errors)

    def test_partial_withdraw_creates_valid_intermediate_allocations(self) -> None:
        # 25 % de 0.5 = 0.125 retire ; il reste 0.375 dans le slot 0.
        positions = (0.375, 0.25)
        self.assertTrue(validate_portfolio(positions).valid)
        self.assertTrue(validate_action(open_reposition(0, 0, allocation=0.75), positions=positions).valid)
        self.assertFalse(validate_action(open_reposition(0, 0, allocation=1.0), positions=positions).valid)

    def test_open_allocation_respects_other_slots(self) -> None:
        positions = (0.25, 0.25)
        # Le slot 0 est remplace : les autres slots consomment 25 %, il reste 75 %.
        self.assertTrue(validate_action(open_reposition(0, 3, allocation=0.75), positions=positions).valid)
        self.assertFalse(validate_action(open_reposition(0, 3, allocation=1.0), positions=positions).valid)
        # Slot 1 cible : 75 % disponible (le slot 0 consomme 25 %), 100 % refuse.
        self.assertTrue(validate_action(open_reposition(1, 3, allocation=0.75), positions=positions).valid)
        self.assertFalse(validate_action(open_reposition(1, 3, allocation=1.0), positions=positions).valid)

    def test_open_allocation_with_single_existing_slot(self) -> None:
        positions = (0.5,)
        self.assertTrue(validate_action(open_reposition(1, 0, allocation=0.5), positions=positions).valid)
        self.assertFalse(validate_action(open_reposition(1, 0, allocation=0.75), positions=positions).valid)

    def test_slots_are_independent(self) -> None:
        action = open_reposition(1, 0, allocation=0.5)
        for positions in ((), (0.0,), (0.0, 0.0)):
            self.assertTrue(validate_action(action, positions=positions).valid, positions)
        # Fermer le slot 0 ne renumerote pas le slot 1.
        self.assertTrue(validate_portfolio((0.0, 0.5)).valid)
        self.assertTrue(validate_action(withdraw_partial(1, 0.25), positions=(0.0, 0.5)).valid)
        self.assertTrue(validate_action(open_reposition(0, 0, allocation=0.5), positions=(0.0, 0.5)).valid)
        self.assertFalse(validate_action(open_reposition(0, 0, allocation=0.75), positions=(0.0, 0.5)).valid)

    def test_allocate_capital_exact_rounding(self) -> None:
        result = allocate_capital(1_000, (0.25, 0.25))
        self.assertEqual(result.amounts, (250, 250))
        self.assertEqual(result.allocated, 500)
        self.assertEqual(result.idle, 500)
        self.assertEqual(result.fractions, (0.25, 0.25))

        result = allocate_capital(101, (0.1, 0.2))
        self.assertEqual(sum(result.amounts), 30)
        self.assertLessEqual(result.allocated, 101)
        self.assertEqual(result.idle, 71)

        result = allocate_capital(7, (0.25, 0.25))
        self.assertEqual(sum(result.amounts), 3)
        self.assertEqual(result.amounts, (2, 1))

        result = allocate_capital(1_000, (1.0,))
        self.assertEqual(result.amounts, (1_000,))
        self.assertEqual(result.idle, 0)

        # Grand total : le plafonnement evite un idle negatif du a un arrondi flottant.
        huge = 10**18
        for allocations in ((0.5, 0.5), (0.1, 0.9), (0.25, 0.75)):
            result = allocate_capital(huge, allocations)
            self.assertLessEqual(result.allocated, huge)
            self.assertGreaterEqual(result.idle, 0)

    def test_allocate_capital_largest_remainder_is_deterministic(self) -> None:
        result = allocate_capital(5, (0.1, 0.1))
        # floor(5 * 0.2) = 1 ; les deux restes sont egaux, le slot 0 gagne.
        self.assertEqual(result.amounts, (1, 0))
        self.assertEqual(result.idle, 4)

    def test_allocate_capital_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            allocate_capital(-1, (0.5,))
        with self.assertRaises(ValueError):
            allocate_capital(100, (0.75, 0.75))
        with self.assertRaises(ValueError):
            allocate_capital(100, (-0.1,))
        with self.assertRaises(TypeError):
            allocate_capital(100.0, (0.5,))  # type: ignore[arg-type]
        self.assertEqual(allocate_capital(0, (0.5,)).amounts, (0,))
        self.assertEqual(allocate_capital(100, ()).amounts, ())

    def test_withdraw_shares_sums_and_bounds(self) -> None:
        shares = (3, 5, 7, 0)
        for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
            out = withdraw_shares(shares, fraction)
            self.assertEqual(len(out), len(shares))
            self.assertEqual(sum(out), math.floor(sum(shares) * fraction + 1e-9))
            self.assertTrue(all(0 <= value <= held for value, held in zip(out, shares)))
        self.assertEqual(withdraw_shares(shares, 0.25), (1, 1, 1, 0))
        self.assertEqual(withdraw_shares(shares, 1.0), shares)
        self.assertEqual(withdraw_shares((1_000_000,) * 5, 0.25), (250_000,) * 5)

    def test_withdraw_shares_invalid_inputs(self) -> None:
        with self.assertRaises(ValueError):
            withdraw_shares((1, 2), -0.1)
        with self.assertRaises(ValueError):
            withdraw_shares((1, 2), 1.1)
        with self.assertRaises(ValueError):
            withdraw_shares((1, -2), 0.5)
        self.assertEqual(withdraw_shares((), 0.5), ())


class ValidationTests(unittest.TestCase):
    """Validation contextuelle et descriptions."""

    def test_keep_and_total_are_always_valid(self) -> None:
        for action in (keep(), withdraw_total()):
            result = validate_action(action)
            self.assertTrue(result, result.errors)
            self.assertIs(result.action, action)
            self.assertTrue(validate_action(encode_action(action)).valid)

    def test_withdraw_partial_requires_target_slot(self) -> None:
        positions = (0.5, 0.0)
        self.assertTrue(validate_action(withdraw_partial(0, 0.25), positions=positions).valid)
        self.assertFalse(validate_action(withdraw_partial(1, 0.25), positions=positions).valid)
        self.assertFalse(validate_action(withdraw_partial(1, 1.0), positions=positions).valid)
        result = validate_action(withdraw_partial(0, 1.0), positions=positions)
        self.assertTrue(result.valid)
        self.assertTrue(any("100 %" in warning for warning in result.warnings))

    def test_withdraw_total_ignores_slot_but_warns(self) -> None:
        action = Action(ActionKind.WITHDRAW_TOTAL, slot=1)
        result = validate_action(action, positions=(0.5, 0.5))
        self.assertTrue(result.valid)
        self.assertTrue(result.warnings)

    def test_bin_translation_and_bounds_are_reported(self) -> None:
        action = open_reposition(0, 3, side=0.0, shape="spot", allocation=0.5)
        result = validate_action(action, bin_step=20, active_bin=-4537)
        self.assertTrue(result.valid)
        self.assertEqual(result.bins, 10)
        self.assertEqual(result.bounds, (-4536, -4527))

    def test_clipping_produces_warning_not_error(self) -> None:
        action = open_reposition(0, 7)
        result = validate_action(action, bin_step=20)
        self.assertTrue(result.valid)
        self.assertEqual(result.bins, 70)
        self.assertTrue(any("plafonnee" in warning for warning in result.warnings))

    def test_bad_context_is_reported(self) -> None:
        action = open_reposition(0, 0)
        self.assertFalse(validate_action(action, bin_step=0).valid)
        result = validate_action(action, active_bin=10)
        self.assertTrue(result.valid)
        self.assertTrue(any("active_bin" in warning for warning in result.warnings))
        self.assertFalse(validate_action(970).valid)
        self.assertFalse(validate_action("keep").valid)  # type: ignore[arg-type]
        self.assertFalse(validate_action(True).valid)  # type: ignore[arg-type]
        self.assertFalse(
            validate_action(action, bin_step=20, active_bin=1.5).valid  # type: ignore[arg-type]
        )

    def test_describe_actions(self) -> None:
        self.assertIn("keep", describe_action(0))
        self.assertIn("fermer tous les slots", describe_action(1))
        self.assertIn("slot 1", describe_action(withdraw_partial(1, 0.25)))
        one_bin = open_reposition(0, 0)
        text = describe_action(one_bin, bin_step=20, active_bin=-4537)
        self.assertIn("largeur 1 bin", text)
        self.assertIn("1 bin(s)", text)
        self.assertIn("0.20 %", text)
        self.assertIn("[-4537, -4537]", text)
        text = describe_action(open_reposition(1, 3), bin_step=20, active_bin=-4537)
        self.assertIn("largeur 2 %", text)
        self.assertIn("10 bin(s)", text)
        self.assertIn("bins [-4541, -4532]", text)
        # Un entier est decode avant description.
        self.assertEqual(describe_action(0), "keep : ne rien faire")


class EndToEndTests(unittest.TestCase):
    """Scenarios complets proches de l'integration dans env.py."""

    def test_two_position_scenario(self) -> None:
        # Etape 1 : ouvrir 50 % dans un range de 1 bin centre.
        positions: list[float] = []
        first = open_reposition(0, 0, side=0.5, shape="spot", allocation=0.5)
        self.assertTrue(validate_action(first, bin_step=20, active_bin=-4537, positions=positions))
        positions = [0.5]

        # Etape 2 : ouvrir 25 % dans un range de 0.5 % cote vente (au-dessus).
        second = open_reposition(1, 1, side=0.0, shape="bidask", allocation=0.25)
        result = validate_action(second, bin_step=20, active_bin=-4537, positions=positions)
        self.assertTrue(result, result.errors)
        self.assertEqual(result.bins, 3)
        self.assertEqual(result.bounds, (-4536, -4534))
        positions = [0.5, 0.25]

        # Etape 3 : retirer 50 % du premier slot.
        third = withdraw_partial(0, 0.5)
        self.assertTrue(validate_action(third, positions=positions))
        positions = [0.25, 0.25]

        # Etape 4 : reallouer le slot 1 a 75 % du capital (25 % deja dans slot 0).
        fourth = open_reposition(1, 4, side=0.25, shape="curve", allocation=0.75)
        self.assertTrue(validate_action(fourth, bin_step=20, active_bin=-4537, positions=positions))
        positions = [0.25, 0.75]

        # Etape 5 : une allocation de 100 % ne passe plus.
        invalid = open_reposition(0, 2, allocation=1.0)
        self.assertFalse(validate_action(invalid, positions=positions))

        # Etape 6 : tout fermer.
        self.assertTrue(validate_action(withdraw_total(), positions=positions))

    def test_constant_tables_are_consistent(self) -> None:
        self.assertEqual(len(WIDTH_LABELS), len(WIDTH_PCTS))
        self.assertEqual([kind.value for kind in ACTION_KINDS],
                         ["keep", "open_reposition", "withdraw_partial", "withdraw_total"])


if __name__ == "__main__":
    unittest.main()
