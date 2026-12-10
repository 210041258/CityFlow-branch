"""Tests for :mod:`congestion_state_space` — CongestionStateSpace only.

Run with::

    python test_congestion_state_space.py
    python -m pytest test_congestion_state_space.py -v

The suite is organized into one ``TestCase`` per concern (construction,
validation, discretization, updates, introspection, metrics, transitions,
snapshot, reset, serialization) so that a failure points directly at the
broken behavior rather than at "a test failed".
"""

import unittest
from typing import cast

from congestion_state_space import (
    DEFAULT_BOUNDARIES,
    DEFAULT_LEVEL_NAMES,
    CongestionSnapshot,
    CongestionStateSpace,
    from_dict,
    from_json,
    to_dict,
    to_json,
)


# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

#: Numbers that ``discretize_congestion`` must reject with ``ValueError``.
INVALID_NUMBERS = (
    -0.1,
    1.1,
    float("nan"),
    float("inf"),
    float("-inf"),
)

#: Numbers that ``discretize_congestion`` must reject with ``TypeError``.
INVALID_NON_REALS = (
    True,
    False,
    "0.5",
    b"0.5",
    None,
    object(),
)

#: Points at and just around each default boundary, with expected state.
DEFAULT_BOUNDARY_CASES = (
    (0.0, 0),
    (0.199999, 0),
    (0.2, 1),
    (0.399999, 1),
    (0.4, 2),
    (0.599999, 2),
    (0.6, 3),
    (0.799999, 3),
    (0.8, 4),
    (1.0, 4),
)


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction(unittest.TestCase):
    def test_defaults_are_canonical(self):
        space = CongestionStateSpace()
        self.assertEqual(space.levels, 5)
        self.assertEqual(space.level_names, list(DEFAULT_LEVEL_NAMES))
        self.assertEqual(space.boundaries, DEFAULT_BOUNDARIES)
        self.assertEqual(len(space), 0)
        self.assertFalse(space._has_current_state)

    def test_levels_positional_and_keyword_are_equivalent(self):
        positional = CongestionStateSpace(3)
        keyword = CongestionStateSpace(levels=3)
        self.assertEqual(positional.levels, keyword.levels)
        self.assertEqual(positional.boundaries, keyword.boundaries)

    def test_non_default_levels_use_uniform_binning(self):
        self.assertEqual(CongestionStateSpace(4).boundaries, ())
        self.assertEqual(CongestionStateSpace(7).boundaries, ())

    def test_custom_boundaries_are_stored_verbatim(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        self.assertEqual(space.boundaries, (0.25, 0.75))

    def test_custom_names_are_stored(self):
        names = ("LOW", "MEDIUM", "HIGH")
        space = CongestionStateSpace(3, level_names=names)
        self.assertEqual(space.level_names, list(names))

    def test_level_names_are_padded_beyond_builtin_five(self):
        space = CongestionStateSpace(7)
        self.assertEqual(space.level_names[:5], list(DEFAULT_LEVEL_NAMES))
        self.assertEqual(space.level_names[5], "LEVEL_5")
        self.assertEqual(space.level_names[6], "LEVEL_6")


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------


class TestConfigurationValidation(unittest.TestCase):
    def test_levels_must_be_positive_integer(self):
        for bad in (0, -1):
            with self.subTest(levels=bad), self.assertRaises(ValueError):
                CongestionStateSpace(levels=bad)
        for bad in (True, False, 3.0, "3", None):
            with self.subTest(levels=bad), self.assertRaises(TypeError):
                CongestionStateSpace(levels=bad)  # pyright: ignore[reportArgumentType]

    def test_level_names_must_have_exact_length(self):
        with self.assertRaises(ValueError):
            CongestionStateSpace(level_names=("ONLY",))
        with self.assertRaises(ValueError):
            CongestionStateSpace(3, level_names=("A", "B"))
        with self.assertRaises(ValueError):
            CongestionStateSpace(3, level_names=("A", "B", "C", "D"))

    def test_level_names_must_be_non_empty_strings(self):
        for bad in (("A", "", "C"), ("A", "   ", "C"), ("A", 2, "C")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CongestionStateSpace(3, level_names=bad)  # pyright: ignore[reportArgumentType]

    def test_level_names_cannot_be_bare_string(self):
        with self.assertRaises(TypeError):
            CongestionStateSpace(3, level_names="ABC")

    def test_boundaries_must_match_level_count(self):
        with self.assertRaises(ValueError):
            CongestionStateSpace(5, boundaries=(0.5,))
        with self.assertRaises(ValueError):
            CongestionStateSpace(3, boundaries=(0.1, 0.5, 0.9))

    def test_boundaries_must_be_strictly_increasing(self):
        with self.assertRaises(ValueError):
            CongestionStateSpace(3, boundaries=(0.8, 0.2))
        with self.assertRaises(ValueError):
            CongestionStateSpace(3, boundaries=(0.5, 0.5))

    def test_boundaries_must_be_inside_open_unit_interval(self):
        with self.assertRaises(ValueError):
            CongestionStateSpace(2, boundaries=(0.0,))
        with self.assertRaises(ValueError):
            CongestionStateSpace(2, boundaries=(1.0,))

    def test_boundaries_must_be_finite(self):
        for bad in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                CongestionStateSpace(2, boundaries=(bad,))

    def test_explicit_empty_boundaries_are_rejected(self):
        # Only ``None`` selects defaults; an explicit empty iterable is a
        # caller mistake and must be rejected rather than silently ignored.
        for bad in ((), []):
            with self.subTest(boundaries=bad), self.assertRaises(ValueError):
                CongestionStateSpace(5, boundaries=bad)


# ---------------------------------------------------------------------------
# Discretization
# ---------------------------------------------------------------------------


class TestDiscretization(unittest.TestCase):
    def test_default_boundary_semantics(self):
        # ``bisect_right`` semantics: a value *exactly on* a boundary
        # belongs to the higher state.
        space = CongestionStateSpace()
        for value, expected in DEFAULT_BOUNDARY_CASES:
            with self.subTest(value=value):
                self.assertEqual(
                    space.discretize_congestion(value), expected
                )

    def test_uniform_fallback_semantics(self):
        space = CongestionStateSpace(4)
        cases = (
            (0.0, 0),
            (0.249999, 0),
            (0.25, 1),
            (0.499999, 1),
            (0.5, 2),
            (0.749999, 2),
            (0.75, 3),
            (1.0, 3),
        )
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    space.discretize_congestion(value), expected
                )

    def test_custom_levels_use_uniform_binning(self):
        # Regression: the original suite exercised uniform binning only
        # indirectly.  Lock it down with explicit values.
        space = CongestionStateSpace(
            3, level_names=("LOW", "MEDIUM", "HIGH")
        )
        cases = ((0.0, 0), (0.34, 1), (0.67, 2), (1.0, 2))
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    space.discretize_congestion(value), expected
                )
        self.assertEqual(space.get_state_name(1), "MEDIUM")

    def test_custom_boundary_semantics(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        cases = (
            (0.0, 0),
            (0.249999, 0),
            (0.25, 1),
            (0.749999, 1),
            (0.75, 2),
            (1.0, 2),
        )
        for value, expected in cases:
            with self.subTest(value=value):
                self.assertEqual(
                    space.discretize_congestion(value), expected
                )

    def test_discretization_does_not_mutate_state(self):
        space = CongestionStateSpace()
        before = (
            len(space),
            list(space.congestion_levels_history),
            dict(space.state_transitions),
            space.current_state,
            space._has_current_state,
        )
        space.discretize_congestion(0.5)
        after = (
            len(space),
            list(space.congestion_levels_history),
            dict(space.state_transitions),
            space.current_state,
            space._has_current_state,
        )
        self.assertEqual(before, after)

    def test_rejects_out_of_range_and_non_finite(self):
        space = CongestionStateSpace()
        for bad in INVALID_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                space.discretize_congestion(bad)

    def test_rejects_non_real_inputs(self):
        space = CongestionStateSpace()
        for bad in INVALID_NON_REALS:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                space.discretize_congestion(bad)  # pyright: ignore[reportArgumentType]


# ---------------------------------------------------------------------------
# State updates
# ---------------------------------------------------------------------------


class TestStateUpdates(unittest.TestCase):
    def test_first_update_returns_state_and_records_history(self):
        space = CongestionStateSpace()
        self.assertEqual(space.update_state(0.5), 2)
        self.assertEqual(space.congestion_levels_history, [2])
        self.assertEqual(len(space), 1)
        self.assertTrue(space._has_current_state)

    def test_first_update_is_not_a_transition(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        self.assertEqual(
            space.get_metrics()["congestion_total_state_transitions"], 0
        )

    def test_second_update_records_one_transition(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.9)
        self.assertEqual(
            space.get_metrics()["congestion_total_state_transitions"], 1
        )
        self.assertEqual(space.state_transitions[(0, 4)], 1)

    def test_self_transition_is_counted(self):
        # A repeated identical reading is still a state transition.
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.1)
        self.assertEqual(space.state_transitions[(0, 0)], 1)
        self.assertEqual(
            space.get_metrics()["congestion_total_state_transitions"], 1
        )

    def test_multiple_updates_preserve_order(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.9, 0.3):
            space.update_state(value)
        self.assertEqual(space.congestion_levels_history, [0, 2, 4, 1])

    def test_update_state_rejects_invalid_input(self):
        space = CongestionStateSpace()
        for bad in INVALID_NUMBERS:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                space.update_state(bad)
        for bad in INVALID_NON_REALS:
            with self.subTest(bad=bad), self.assertRaises(TypeError):
                space.update_state(bad)  # pyright: ignore[reportArgumentType]

    def test_update_state_does_not_record_rejected_input(self):
        space = CongestionStateSpace()
        with self.assertRaises(ValueError):
            space.update_state(-0.5)
        self.assertEqual(len(space), 0)
        self.assertEqual(space.congestion_levels_history, [])


# ---------------------------------------------------------------------------
# Introspection
# ---------------------------------------------------------------------------


class TestIntrospection(unittest.TestCase):
    def test_get_state_name_valid(self):
        space = CongestionStateSpace()
        self.assertEqual(space.get_state_name(0), "FREE")
        self.assertEqual(space.get_state_name(4), "SEVERE")

    def test_get_state_name_invalid(self):
        space = CongestionStateSpace()
        for bad in (-1, 5, 99, True, False, "0", 2.0):
            with self.subTest(bad=bad):
                self.assertEqual(space.get_state_name(bad), "UNKNOWN")  # pyright: ignore[reportArgumentType]

    def test_state_bounds_tile_the_unit_interval(self):
        space = CongestionStateSpace()
        intervals = [space.state_bounds(s) for s in range(space.levels)]
        self.assertEqual(intervals[0][0], 0.0)
        self.assertEqual(intervals[-1][1], 1.0)
        for left, right in zip(intervals, intervals[1:]):
            self.assertEqual(left[1], right[0])

    def test_state_bounds_custom_boundaries(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        self.assertEqual(space.state_bounds(0), (0.0, 0.25))
        self.assertEqual(space.state_bounds(1), (0.25, 0.75))
        self.assertEqual(space.state_bounds(2), (0.75, 1.0))

    def test_state_bounds_rejects_invalid_state(self):
        space = CongestionStateSpace()
        for bad in (-1, 5, True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                space.state_bounds(bad)

    def test_len_tracks_observation_count(self):
        space = CongestionStateSpace()
        self.assertEqual(len(space), 0)
        for i, value in enumerate((0.1, 0.5, 0.9), start=1):
            space.update_state(value)
            self.assertEqual(len(space), i)

    def test_iteration_yields_history(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.9):
            space.update_state(value)
        self.assertEqual(list(space), [0, 2, 4])

    def test_repr_contains_config_and_count(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        space.update_state(0.5)
        text = repr(space)
        self.assertIn("levels=3", text)
        self.assertIn("observations=1", text)
        self.assertIn("0.25", text)
        self.assertIn("0.75", text)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------


#: All documented keys returned by ``get_metrics``.
METRIC_KEYS = frozenset(
    {
        "congestion_state_space_levels",
        "congestion_level_names",
        "congestion_boundaries",
        "congestion_observation_count",
        "congestion_total_state_transitions",
        "congestion_unique_state_transitions",
        "congestion_current_state",
        "congestion_current_state_name",
        "congestion_state_distribution",
        "congestion_state_probabilities",
        "congestion_most_common_state",
        "congestion_most_common_state_name",
    }
)


class TestMetrics(unittest.TestCase):
    def test_all_documented_keys_present(self):
        metrics = CongestionStateSpace().get_metrics()
        self.assertTrue(METRIC_KEYS.issubset(metrics))

    def test_empty_metrics(self):
        metrics = CongestionStateSpace().get_metrics()
        self.assertEqual(metrics["congestion_observation_count"], 0)
        self.assertEqual(metrics["congestion_state_distribution"], {})
        self.assertEqual(metrics["congestion_state_probabilities"], {})
        self.assertEqual(
            metrics["congestion_most_common_state_name"], "UNKNOWN"
        )

    def test_distribution_and_probabilities(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.1, 0.5, 0.9):
            space.update_state(value)
        metrics = space.get_metrics()
        self.assertEqual(
            metrics["congestion_state_distribution"],
            {0: 2, 2: 1, 4: 1},
        )
        probs = metrics["congestion_state_probabilities"]
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(probs[2], 0.25)
        self.assertAlmostEqual(probs[4], 0.25)

    def test_most_common_breaks_ties_by_lowest_state(self):
        # ``counts.index(max(counts))`` returns the *first* maximum;
        # document that contract so a future refactor doesn't silently
        # change it.
        space = CongestionStateSpace()
        space.update_state(0.5)  # state 2
        space.update_state(0.9)  # state 4
        self.assertEqual(
            space.get_metrics()["congestion_most_common_state"], 2
        )

    def test_metrics_reflect_current_state(self):
        space = CongestionStateSpace()
        space.update_state(0.5)
        metrics = space.get_metrics()
        self.assertEqual(metrics["congestion_current_state"], 2)
        self.assertEqual(
            metrics["congestion_current_state_name"], "MODERATE"
        )


# ---------------------------------------------------------------------------
# Transitions
# ---------------------------------------------------------------------------


class TestTransitions(unittest.TestCase):
    def test_transition_matrix_shape_and_contents(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.9, 0.1):
            space.update_state(value)
        matrix = space.get_transition_matrix()
        self.assertEqual(len(matrix), space.levels)
        self.assertTrue(all(len(row) == space.levels for row in matrix))
        self.assertEqual(matrix[0][2], 1)
        self.assertEqual(matrix[2][4], 1)
        self.assertEqual(matrix[4][0], 1)

    def test_transition_matrix_is_dense_with_zeros(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.5)
        matrix = space.get_transition_matrix()
        self.assertEqual(sum(map(sum, matrix)), 1)
        self.assertEqual(matrix[0][2], 1)
        self.assertEqual(matrix[3][3], 0)

    def test_transition_probabilities_rows_sum_to_one(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.1, 0.5, 0.5):
            space.update_state(value)
        probs = space.get_transition_probabilities()
        for row in probs:
            total = sum(row)
            self.assertTrue(
                total == 0.0 or abs(total - 1.0) < 1e-12,
                msg=f"row {row} sums to {total}",
            )

    def test_transition_probabilities_values(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.1):
            space.update_state(value)
        probs = space.get_transition_probabilities()
        self.assertAlmostEqual(probs[0][2], 1.0)
        self.assertAlmostEqual(probs[2][0], 1.0)

    def test_empty_transitions_yield_zero_matrices(self):
        space = CongestionStateSpace()
        self.assertEqual(
            space.get_transition_matrix(),
            [[0] * 5 for _ in range(5)],
        )
        self.assertEqual(
            space.get_transition_probabilities(),
            [[0.0] * 5 for _ in range(5)],
        )


# ---------------------------------------------------------------------------
# Snapshot
# ---------------------------------------------------------------------------


class TestSnapshot(unittest.TestCase):
    def test_snapshot_fields(self):
        space = CongestionStateSpace()
        space.update_state(0.1)  # state 0
        space.update_state(0.5)  # state 2
        snap = space.snapshot()
        self.assertIsInstance(snap, CongestionSnapshot)
        self.assertEqual(snap.levels, 5)
        self.assertEqual(snap.observation_count, 2)
        self.assertEqual(snap.current_state, 2)
        self.assertEqual(snap.current_state_name, "MODERATE")
        self.assertEqual(snap.most_common_state, 0)
        self.assertEqual(snap.transition_total, 1)
        self.assertEqual(snap.transition_unique, 1)
        self.assertEqual(snap.probability(0), 0.5)
        self.assertEqual(snap.count(0), 1)
        self.assertEqual(snap.name_for(0), "FREE")
        self.assertEqual(snap.name_for(99), "UNKNOWN")
        self.assertEqual(snap.name_for(True), "UNKNOWN")
        self.assertEqual(snap.name_for(2.0), "UNKNOWN")  # type:                                                                                    ignore[arg-type]

    def test_snapshot_roundtrip(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.5)
        snap = space.snapshot()
        self.assertEqual(
            CongestionSnapshot.from_dict(snap.as_dict()), snap
        )

    def test_snapshot_is_frozen(self):
        space = CongestionStateSpace()
        snap = space.snapshot()
        with self.assertRaises(Exception):
            snap.levels = 99  # type: ignore[misc]

    def test_snapshot_mapping_fields_are_frozen_and_hashable(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        snap = space.snapshot()

        with self.assertRaises(TypeError):
            snap.distribution[99] = 1  # type: ignore[index]
        with self.assertRaises(TypeError):
            snap.probabilities[99] = 1.0  # type: ignore[index]

        self.assertIsInstance(hash(snap), int)


# ---------------------------------------------------------------------------
# Reset
# ---------------------------------------------------------------------------


class TestReset(unittest.TestCase):
    def test_reset_clears_all_state(self):
        space = CongestionStateSpace()
        space.update_state(0.2)
        space.update_state(0.8)
        space.reset()
        metrics = space.get_metrics()
        self.assertEqual(len(space), 0)
        self.assertEqual(space.congestion_levels_history, [])
        self.assertEqual(dict(space.state_transitions), {})
        self.assertEqual(metrics["congestion_state_distribution"], {})
        self.assertEqual(metrics["congestion_total_state_transitions"], 0)
        self.assertEqual(metrics["congestion_observation_count"], 0)
        self.assertFalse(space._has_current_state)

    def test_reset_preserves_configuration(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        space.update_state(0.5)
        space.reset()
        self.assertEqual(space.levels, 3)
        self.assertEqual(space.boundaries, (0.25, 0.75))

    def test_after_reset_first_update_is_again_not_a_transition(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.9)
        space.reset()
        space.update_state(0.5)
        self.assertEqual(
            space.get_metrics()["congestion_total_state_transitions"], 0
        )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


class TestSerialization(unittest.TestCase):
    def test_to_dict_contains_config_and_state(self):
        space = CongestionStateSpace(3, boundaries=(0.25, 0.75))
        space.update_state(0.1)
        payload = to_dict(space)
        self.assertEqual(payload["class"], "CongestionStateSpace")
        self.assertEqual(payload["levels"], 3)
        self.assertEqual(payload["boundaries"], [0.25, 0.75])
        self.assertEqual(payload["history"], [0])

    def test_roundtrip_dict(self):
        space = CongestionStateSpace()
        for value in (0.1, 0.5, 0.9):
            space.update_state(value)
        restored = from_dict(to_dict(space))
        self.assertEqual(restored.levels, space.levels)
        self.assertEqual(
            restored.congestion_levels_history,
            space.congestion_levels_history,
        )
        self.assertEqual(
            dict(restored.state_transitions),
            dict(space.state_transitions),
        )
        self.assertEqual(restored.current_state, space.current_state)

    def test_roundtrip_json(self):
        space = CongestionStateSpace()
        space.update_state(0.1)
        space.update_state(0.5)
        restored = from_json(to_json(space))
        self.assertEqual(
            restored.congestion_levels_history,
            space.congestion_levels_history,
        )
        self.assertEqual(
            dict(restored.state_transitions),
            dict(space.state_transitions),
        )

    def test_history_validated_on_load(self):
        payload = to_dict(CongestionStateSpace())
        payload["history"] = [0, 99]
        with self.assertRaises(ValueError):
            from_dict(payload)

    def test_transitions_validated_on_load(self):
        payload = to_dict(CongestionStateSpace())
        payload["transitions"] = [[0, 99, 3]]
        with self.assertRaises(ValueError):
            from_dict(payload)


if __name__ == "__main__":
    unittest.main()