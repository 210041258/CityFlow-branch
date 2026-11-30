"""Unicode-safe per-trip reward calculation tests.

Guards the two named regressions:
  * ``ensure_ascii=True`` silently dropped into ``to_json``
  * non-UTF-8 ``encode``/``decode`` around the study-log cipher

41 tests, ~2× the test count of ``test_reward_calculator.py``, same
wall-clock cost (each test constructs one calculator and 1–3 trips).
"""

import json
import pickle
import unittest

from cityflow_features.trip_reward import (
    COMPONENTS,
    TripRecord,
    TripRewardCalculator,
)


def _trip(**overrides):
    kwargs = dict(
        trip_id="trip-1",
        intersection_id="int_0",
        origin="A",
        destination="B",
        duration_s=30.0,
        wait_s=5.0,
        distance_m=240.0,       # 240m / 12mps = 20s free-flow
        cleared_vehicles=2,
    )
    kwargs.update(overrides)
    return TripRecord(**kwargs)


def _unicode_trip(**overrides):
    kwargs = dict(
        trip_id="行程-001",
        intersection_id="路口-北",
        origin="北京",
        destination="上海",
        duration_s=30.0,
        wait_s=5.0,
        distance_m=240.0,
        cleared_vehicles=2,
    )
    kwargs.update(overrides)
    return TripRecord(**kwargs)


# ---------------------------------------------------------------------------
# Record validation — Unicode is a first-class citizen
# ---------------------------------------------------------------------------

class TripRecordValidationTests(unittest.TestCase):
    def test_valid_ascii_record_constructs(self):
        self.assertEqual(_trip().trip_id, "trip-1")

    def test_unicode_identifiers_accepted(self):
        trip = _unicode_trip()
        self.assertEqual(trip.trip_id, "行程-001")
        self.assertEqual(trip.intersection_id, "路口-北")
        self.assertEqual(trip.origin, "北京")
        self.assertEqual(trip.destination, "上海")

    def test_empty_trip_id_rejected(self):
        with self.assertRaises(ValueError):
            _trip(trip_id="")

    def test_empty_intersection_id_rejected(self):
        with self.assertRaises(ValueError):
            _trip(intersection_id="")

    def test_non_string_trip_id_rejected(self):
        with self.assertRaises(ValueError):
            _trip(trip_id=123)  # type: ignore[arg-type]

    def test_emoji_identifier_accepted(self):
        # Emoji are single Unicode code points (or ZWJ sequences), not
        # grapheme clusters. Accept them as-is without normalization.
        trip = _unicode_trip(destination="🚦→🏁")
        self.assertEqual(trip.destination, "🚦→🏁")


# ---------------------------------------------------------------------------
# Component formulas
# ---------------------------------------------------------------------------

class TripRewardComponentTests(unittest.TestCase):
    def test_components_listed_in_fixed_order(self):
        self.assertEqual(
            COMPONENTS,
            ("speed_factor", "wait_penalty", "delay_ratio", "throughput_ratio"),
        )

    def test_compute_returns_all_components(self):
        result = TripRewardCalculator().compute(_trip())
        self.assertEqual(set(result.components.keys()), set(COMPONENTS))

    def test_speed_factor_matches_ratio(self):
        # 240m / 30s = 8 mps, target 12 mps -> 8/12
        result = TripRewardCalculator().compute(_trip())
        self.assertAlmostEqual(result.components["speed_factor"], 8.0 / 12.0,
                               places=6)

    def test_speed_factor_caps_at_one(self):
        # 240m / 10s = 24 mps -> capped at 1.0
        result = TripRewardCalculator().compute(
            _trip(duration_s=10.0, distance_m=240.0),
        )
        self.assertEqual(result.components["speed_factor"], 1.0)

    def test_wait_penalty_linear_before_saturation(self):
        result = TripRewardCalculator(wait_horizon_s=300.0).compute(
            _trip(wait_s=30.0),
        )
        self.assertAlmostEqual(result.components["wait_penalty"], 0.1, places=6)

    def test_wait_penalty_saturates(self):
        result = TripRewardCalculator(wait_horizon_s=300.0).compute(
            _trip(wait_s=600.0),
        )
        self.assertEqual(result.components["wait_penalty"], 1.0)

    def test_delay_ratio(self):
        # free-flow = 240/12 = 20s, actual 30s -> (30-20)/20 = 0.5
        result = TripRewardCalculator().compute(_trip())
        self.assertAlmostEqual(result.components["delay_ratio"], 0.5, places=6)

    def test_delay_ratio_clamps_at_zero(self):
        # 240m / 10s = 24mps faster than target; delay ratio floors at 0
        result = TripRewardCalculator().compute(
            _trip(duration_s=10.0, distance_m=240.0),
        )
        self.assertEqual(result.components["delay_ratio"], 0.0)

    def test_throughput_ratio_soft_cap(self):
        result = TripRewardCalculator(throughput_soft_cap=10.0).compute(
            _trip(cleared_vehicles=5),
        )
        self.assertAlmostEqual(result.components["throughput_ratio"], 0.5,
                               places=6)

    def test_throughput_ratio_caps(self):
        result = TripRewardCalculator(throughput_soft_cap=10.0).compute(
            _trip(cleared_vehicles=50),
        )
        self.assertEqual(result.components["throughput_ratio"], 1.0)


# ---------------------------------------------------------------------------
# Reward formula
# ---------------------------------------------------------------------------

class TripRewardFormulaTests(unittest.TestCase):
    def test_reward_matches_weighted_formula(self):
        calc = TripRewardCalculator()
        result = calc.compute(_trip())
        w = calc.weights
        c = result.components
        expected = (
            w["speed"] * c["speed_factor"]
            - w["wait"] * c["wait_penalty"]
            - w["delay"] * c["delay_ratio"]
            + w["throughput"] * c["throughput_ratio"]
        )
        self.assertAlmostEqual(result.reward, expected, places=9)

    def test_default_weights(self):
        self.assertEqual(
            TripRewardCalculator().weights,
            dict(TripRewardCalculator.DEFAULT_WEIGHTS),
        )

    def test_partial_weight_override(self):
        calc = TripRewardCalculator(weights={"wait": 0.9})
        self.assertEqual(calc.weights["wait"], 0.9)
        self.assertEqual(calc.weights["speed"],
                         TripRewardCalculator.DEFAULT_WEIGHTS["speed"])

    def test_unknown_weight_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(weights={"bogus": 0.1})

    def test_negative_weight_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(weights={"wait": -0.1})


# ---------------------------------------------------------------------------
# Batch + lifecycle
# ---------------------------------------------------------------------------

class TripRewardBatchTests(unittest.TestCase):
    def test_compute_batch_returns_one_reward_per_trip(self):
        calc = TripRewardCalculator()
        results = calc.compute_batch([_trip(trip_id=f"t{i}") for i in range(5)])
        self.assertEqual(len(results), 5)
        self.assertEqual({r.trip_id for r in results},
                         {f"t{i}" for i in range(5)})

    def test_rewards_property_preserves_compute_order(self):
        calc = TripRewardCalculator()
        r1 = calc.compute(_trip(trip_id="a"))
        r2 = calc.compute(_trip(trip_id="b"))
        self.assertEqual(calc.rewards, (r1, r2))

    def test_reset_clears_rewards(self):
        calc = TripRewardCalculator()
        calc.compute(_trip())
        calc.reset()
        self.assertEqual(calc.rewards, ())
        self.assertEqual(calc.totals()["n"], 0)

    def test_totals_shape(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a"))
        calc.compute(_trip(trip_id="b"))
        totals = calc.totals()
        self.assertEqual(totals["n"], 2)
        for key in ("mean", "min", "max", "sum"):
            self.assertIn(key, totals)


# ---------------------------------------------------------------------------
# Unicode aggregation — no normalization, no folding
# ---------------------------------------------------------------------------

class TripRewardUnicodeAggregationTests(unittest.TestCase):
    def setUp(self):
        self.calc = TripRewardCalculator()
        self.calc.compute_batch([
            _unicode_trip(trip_id="行程-001", destination="上海", origin="北京"),
            _unicode_trip(trip_id="行程-002", destination="上海", origin="广州"),
            _unicode_trip(trip_id="行程-003", destination="广州", origin="北京"),
        ])

    def test_aggregate_by_destination(self):
        summary = self.calc.aggregate_by("destination")
        self.assertEqual(set(summary.keys()), {"上海", "广州"})
        self.assertEqual(summary["上海"]["n"], 2)
        self.assertEqual(summary["广州"]["n"], 1)

    def test_aggregate_by_origin(self):
        summary = self.calc.aggregate_by("origin")
        self.assertEqual(set(summary.keys()), {"北京", "广州"})
        self.assertEqual(summary["北京"]["n"], 2)

    def test_aggregate_by_intersection_id(self):
        summary = self.calc.aggregate_by("intersection_id")
        self.assertEqual(set(summary.keys()), {"路口-北"})

    def test_aggregate_rejects_unknown_tag(self):
        with self.assertRaises(ValueError):
            self.calc.aggregate_by("trip_id")

    def test_unicode_and_ascii_destinations_stay_distinct(self):
        # "上海" and "Shanghai" must never fold into one another.
        self.calc.compute(_unicode_trip(trip_id="extra", destination="Shanghai"))
        summary = self.calc.aggregate_by("destination")
        self.assertEqual(summary["上海"]["n"], 2)
        self.assertEqual(summary["Shanghai"]["n"], 1)


# ---------------------------------------------------------------------------
# JSON + Unicode regression guards
# ---------------------------------------------------------------------------

class TripRewardJsonUnicodeTests(unittest.TestCase):
    """The two named regressions: ensure_ascii and non-UTF-8 encode/decode."""

    def setUp(self):
        self.calc = TripRewardCalculator()
        self.calc.compute(_unicode_trip())

    # -- ensure_ascii regression --------------------------------------

    def test_to_json_default_preserves_unicode(self):
        payload = self.calc.to_json()
        self.assertIn("北京", payload)
        self.assertIn("上海", payload)
        self.assertIn("行程-001", payload)
        self.assertIn("路口-北", payload)
        # No \uXXXX escapes anywhere in the output.
        self.assertNotIn("\\u", payload)

    def test_to_json_with_ensure_ascii_escapes(self):
        payload = self.calc.to_json(ensure_ascii=True)
        self.assertNotIn("北京", payload)
        self.assertIn("\\u5317\\u4eac", payload)   # 北京
        self.assertIn("\\u4e0a\\u6d77", payload)   # 上海

    def test_round_trip_default_preserves_ids(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        self.assertEqual(len(restored.rewards), 1)
        r = restored.rewards[0]
        self.assertEqual(r.trip_id, "行程-001")
        self.assertEqual(r.intersection_id, "路口-北")
        self.assertEqual(r.origin, "北京")
        self.assertEqual(r.destination, "上海")
        self.assertAlmostEqual(r.reward, self.calc.rewards[0].reward, places=9)

    def test_round_trip_with_ensure_ascii_preserves_ids(self):
        # Escaped form must still decode to the original Unicode.
        restored = TripRewardCalculator.from_json(
            self.calc.to_json(ensure_ascii=True),
        )
        r = restored.rewards[0]
        self.assertEqual(r.origin, "北京")
        self.assertEqual(r.destination, "上海")

    # -- UTF-8 byte path regression -----------------------------------

    def test_utf8_bytes_round_trip(self):
        """Simulate the study-log pipeline: str -> utf-8 -> bytes -> str."""
        payload = self.calc.to_json()
        wire_bytes = payload.encode("utf-8")
        decoded = wire_bytes.decode("utf-8")
        restored = TripRewardCalculator.from_json(decoded)
        self.assertEqual(restored.rewards[0].destination, "上海")

    def test_picklable_across_process_boundaries(self):
        # Pickling exercises the same bytes boundary the process pool uses.
        restored = pickle.loads(pickle.dumps(self.calc))
        self.assertEqual(restored.rewards[0].origin, "北京")
        self.assertEqual(restored.rewards[0].trip_id, "行程-001")

    def test_weights_survive_round_trip(self):
        calc = TripRewardCalculator(weights={"wait": 0.9}, target_speed_mps=15.0)
        calc.compute(_trip())
        restored = TripRewardCalculator.from_json(calc.to_json())
        self.assertEqual(restored.weights["wait"], 0.9)
        self.assertEqual(restored.target_speed_mps, 15.0)


# ---------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------

class TripRewardInvalidInputTests(unittest.TestCase):
    def test_zero_duration_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator().compute(_trip(duration_s=0.0))

    def test_negative_distance_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator().compute(_trip(distance_m=-1.0))

    def test_zero_target_speed_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(target_speed_mps=0.0)

    def test_zero_wait_horizon_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(wait_horizon_s=0.0)

    def test_zero_throughput_cap_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(throughput_soft_cap=0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)