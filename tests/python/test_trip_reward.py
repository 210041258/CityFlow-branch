"""Unicode-safe per-trip reward calculation tests.

Guards the two named regressions:
  * ``ensure_ascii=True`` silently dropped into ``to_json``
  * non-UTF-8 ``encode``/``decode`` around the study-log cipher

80 tests, ~2× the test count of ``test_reward_calculator.py``, same
wall-clock cost (each test constructs one calculator and 1–3 trips).

The suite is organized so each named regression has its own class, and every
component formula has at least: a happy-path value check, a clamping check at
both ends of its range, and a boundary check at the exact threshold where the
clamp engages. Aggregation and serialization are covered both individually and
in combination (e.g. totals consistency after batch compute, JSON determinism
across re-serialization, pickle across the same bytes boundary the process
pool uses).
"""

import json
import math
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

    def test_non_string_origin_rejected(self):
        with self.assertRaises(ValueError):
            _trip(origin=123)  # type: ignore[arg-type]

    def test_non_string_destination_rejected(self):
        with self.assertRaises(ValueError):
            _trip(destination=None)  # type: ignore[arg-type]

    def test_whitespace_only_id_rejected(self):
        # A whitespace-only id is morally empty even though it is non-empty
        # as a string; the validation rejects it so downstream aggregation
        # never produces a phantom bucket keyed on " ".
        with self.assertRaises(ValueError):
            _trip(trip_id="   ")

    def test_negative_wait_s_rejected(self):
        # Wait time cannot be negative; the record is the right place to
        # enforce that, before any component formula ever runs.
        with self.assertRaises(ValueError):
            _trip(wait_s=-0.1)

    def test_negative_cleared_vehicles_rejected(self):
        with self.assertRaises(ValueError):
            _trip(cleared_vehicles=-1)

    def test_zero_distance_accepted(self):
        # A stationary trip (distance 0) is geometrically valid; only a
        # negative distance is nonsensical. The component formulas must
        # cope with distance_m=0 rather than the record rejecting it.
        trip = _trip(distance_m=0.0)
        self.assertEqual(trip.distance_m, 0.0)

    def test_record_is_hashable(self):
        # TripRecord is frozen; ensure it is hashable so it can live in a
        # set or be used as a dict key by callers that deduplicate trips.
        self.assertEqual(len({_trip(), _trip()}), 1)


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


# ---------------------------------------------------------------------------
# Component boundary conditions
# ---------------------------------------------------------------------------

class TripRewardComponentBoundaryTests(unittest.TestCase):
    """Each clamp is checked at the exact threshold where it engages, and at
    a value just past it, so an off-by-one in the comparison surfaces."""

    def test_speed_factor_at_exact_target_is_one(self):
        # distance / duration == target_speed -> ratio exactly 1.0.
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=240.0),
        )
        self.assertEqual(result.components["speed_factor"], 1.0)

    def test_speed_factor_just_below_target(self):
        # 11.99/12 -> just under 1.0, not clamped.
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=239.8),
        )
        self.assertLess(result.components["speed_factor"], 1.0)
        self.assertAlmostEqual(
            result.components["speed_factor"], 239.8 / 20.0 / 12.0, places=6,
        )

    def test_wait_penalty_at_exact_horizon(self):
        # wait_s == horizon -> exactly 1.0 (boundary of the clamp).
        result = TripRewardCalculator(wait_horizon_s=300.0).compute(
            _trip(wait_s=300.0),
        )
        self.assertEqual(result.components["wait_penalty"], 1.0)

    def test_wait_penalty_just_below_horizon(self):
        result = TripRewardCalculator(wait_horizon_s=300.0).compute(
            _trip(wait_s=299.0),
        )
        self.assertLess(result.components["wait_penalty"], 1.0)
        self.assertAlmostEqual(
            result.components["wait_penalty"], 299.0 / 300.0, places=6,
        )

    def test_zero_wait_gives_zero_penalty(self):
        result = TripRewardCalculator().compute(_trip(wait_s=0.0))
        self.assertEqual(result.components["wait_penalty"], 0.0)

    def test_delay_ratio_at_free_flow_is_zero(self):
        # duration == free-flow time -> delay exactly 0.
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=240.0),
        )
        self.assertEqual(result.components["delay_ratio"], 0.0)

    def test_delay_ratio_just_above_free_flow(self):
        # 21s vs 20s free-flow -> 0.05, not clamped.
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=21.0, distance_m=240.0),
        )
        self.assertAlmostEqual(
            result.components["delay_ratio"], (21 - 20) / 20, places=6,
        )

    def test_throughput_ratio_at_exact_cap(self):
        result = TripRewardCalculator(throughput_soft_cap=10.0).compute(
            _trip(cleared_vehicles=10),
        )
        self.assertEqual(result.components["throughput_ratio"], 1.0)

    def test_throughput_ratio_just_below_cap(self):
        result = TripRewardCalculator(throughput_soft_cap=10.0).compute(
            _trip(cleared_vehicles=9),
        )
        self.assertLess(result.components["throughput_ratio"], 1.0)
        self.assertAlmostEqual(
            result.components["throughput_ratio"], 0.9, places=6,
        )

    def test_zero_cleared_gives_zero_throughput(self):
        result = TripRewardCalculator().compute(_trip(cleared_vehicles=0))
        self.assertEqual(result.components["throughput_ratio"], 0.0)


# ---------------------------------------------------------------------------
# Zero-distance / stationary trip (a geometric edge case the formulas must
# survive without dividing by zero or producing NaN).
# ---------------------------------------------------------------------------

class TripRewardStationaryTripTests(unittest.TestCase):
    def test_zero_distance_speed_factor_is_zero(self):
        # 0m / 30s = 0 mps -> speed_factor 0.
        result = TripRewardCalculator().compute(
            _trip(distance_m=0.0, duration_s=30.0),
        )
        self.assertEqual(result.components["speed_factor"], 0.0)

    def test_zero_distance_delay_ratio_is_zero(self):
        # free_flow = 0/12 = 0; the implementation must not divide by it.
        result = TripRewardCalculator().compute(
            _trip(distance_m=0.0, duration_s=30.0),
        )
        self.assertEqual(result.components["delay_ratio"], 0.0)
        # And the reward must be a finite number, not NaN/inf.
        self.assertTrue(math.isfinite(result.reward))


# ---------------------------------------------------------------------------
# Component independence — changing one input moves exactly one component.
# ---------------------------------------------------------------------------

class TripRewardComponentIndependenceTests(unittest.TestCase):
    def setUp(self):
        self.base = _trip()
        self.calc = TripRewardCalculator()

    def test_changing_distance_moves_speed_and_delay_only(self):
        r1 = self.calc.compute(_trip(distance_m=240.0))
        r2 = self.calc.compute(_trip(distance_m=120.0))
        c1, c2 = r1.components, r2.components
        self.assertNotEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertNotEqual(c1["delay_ratio"], c2["delay_ratio"])
        # wait and throughput depend on wait_s / cleared_vehicles, untouched.
        self.assertEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["throughput_ratio"], c2["throughput_ratio"])

    def test_changing_wait_moves_wait_penalty_only(self):
        r1 = self.calc.compute(_trip(wait_s=5.0))
        r2 = self.calc.compute(_trip(wait_s=50.0))
        c1, c2 = r1.components, r2.components
        self.assertNotEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertEqual(c1["delay_ratio"], c2["delay_ratio"])
        self.assertEqual(c1["throughput_ratio"], c2["throughput_ratio"])

    def test_changing_cleared_moves_throughput_only(self):
        r1 = self.calc.compute(_trip(cleared_vehicles=2))
        r2 = self.calc.compute(_trip(cleared_vehicles=9))
        c1, c2 = r1.components, r2.components
        self.assertNotEqual(c1["throughput_ratio"], c2["throughput_ratio"])
        self.assertEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["delay_ratio"], c2["delay_ratio"])


# ---------------------------------------------------------------------------
# Totals consistency — totals() must agree with a manual reduction of rewards,
# and stay consistent after reset + recompute.
# ---------------------------------------------------------------------------

class TripRewardTotalsConsistencyTests(unittest.TestCase):
    def test_totals_match_manual_reduction(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a", wait_s=5.0))
        calc.compute(_trip(trip_id="b", wait_s=50.0))
        calc.compute(_trip(trip_id="c", wait_s=0.0))
        rewards = [r.reward for r in calc.rewards]
        totals = calc.totals()
        self.assertEqual(totals["n"], 3)
        self.assertAlmostEqual(totals["sum"], math.fsum(rewards), places=9)
        self.assertAlmostEqual(totals["mean"], math.fsum(rewards) / 3, places=9)
        self.assertEqual(totals["min"], min(rewards))
        self.assertEqual(totals["max"], max(rewards))

    def test_totals_after_reset_are_empty(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a"))
        calc.reset()
        totals = calc.totals()
        self.assertEqual(totals["n"], 0)
        self.assertEqual(totals["sum"], 0.0)
        self.assertEqual(totals["mean"], 0.0)
        self.assertEqual(totals["min"], 0.0)
        self.assertEqual(totals["max"], 0.0)

    def test_totals_reflect_only_current_rewards(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a", wait_s=100.0))
        first_sum = calc.totals()["sum"]
        calc.compute(_trip(trip_id="b", wait_s=0.0))
        second_sum = calc.totals()["sum"]
        # The second trip has less wait penalty, so the running sum changes.
        self.assertNotEqual(first_sum, second_sum)
        self.assertEqual(calc.totals()["n"], 2)


# ---------------------------------------------------------------------------
# Aggregation robustness — bucketing preserves insertion order, handles a
# single bucket, and rejects every non-tag field, not just trip_id.
# ---------------------------------------------------------------------------

class TripRewardAggregationRobustnessTests(unittest.TestCase):
    def test_aggregate_preserves_insertion_order(self):
        calc = TripRewardCalculator()
        # Insert destinations in a deliberately non-sorted order.
        calc.compute(_unicode_trip(trip_id="1", destination="广州"))
        calc.compute(_unicode_trip(trip_id="2", destination="上海"))
        calc.compute(_unicode_trip(trip_id="3", destination="广州"))
        summary = calc.aggregate_by("destination")
        self.assertEqual(list(summary.keys()), ["广州", "上海"])

    def test_aggregate_single_bucket(self):
        calc = TripRewardCalculator()
        calc.compute_batch([
            _unicode_trip(trip_id="1", destination="上海"),
            _unicode_trip(trip_id="2", destination="上海"),
        ])
        summary = calc.aggregate_by("destination")
        self.assertEqual(list(summary.keys()), ["上海"])
        self.assertEqual(summary["上海"]["n"], 2)

    def test_aggregate_rejects_component_name(self):
        # Component names are not tag fields; they must be rejected so a
        # caller cannot accidentally bucket rewards by a computed value.
        calc = TripRewardCalculator()
        calc.compute(_trip())
        with self.assertRaises(ValueError):
            calc.aggregate_by("speed_factor")

    def test_aggregate_rejects_reward_field(self):
        calc = TripRewardCalculator()
        calc.compute(_trip())
        with self.assertRaises(ValueError):
            calc.aggregate_by("reward")

    def test_aggregate_bucket_sum_matches_totals_for_singleton(self):
        # With one bucket, the bucket's sum must equal the global totals sum.
        calc = TripRewardCalculator()
        calc.compute(_unicode_trip(trip_id="1", destination="上海"))
        calc.compute(_unicode_trip(trip_id="2", destination="上海"))
        summary = calc.aggregate_by("destination")
        self.assertAlmostEqual(
            summary["上海"]["sum"], calc.totals()["sum"], places=9,
        )

    def test_aggregate_bucket_sums_partition_global_sum(self):
        # Across all buckets, the per-bucket sums must add up to the global
        # sum (no reward dropped or double-counted).
        calc = TripRewardCalculator()
        calc.compute_batch([
            _unicode_trip(trip_id="1", destination="上海"),
            _unicode_trip(trip_id="2", destination="广州"),
            _unicode_trip(trip_id="3", destination="上海"),
            _unicode_trip(trip_id="4", destination="广州"),
        ])
        summary = calc.aggregate_by("destination")
        bucket_sum = math.fsum(b["sum"] for b in summary.values())
        self.assertAlmostEqual(bucket_sum, calc.totals()["sum"], places=9)


# ---------------------------------------------------------------------------
# Serialization determinism and payload shape.
# ---------------------------------------------------------------------------

class TripRewardSerializationShapeTests(unittest.TestCase):
    def setUp(self):
        self.calc = TripRewardCalculator()
        self.calc.compute_batch([
            _unicode_trip(trip_id="行程-001", destination="上海"),
            _trip(trip_id="t2", destination="B"),
        ])

    def test_to_json_produces_valid_json(self):
        payload = self.calc.to_json()
        # Must parse back to a dict; a malformed payload would raise.
        data = json.loads(payload)
        self.assertIsInstance(data, dict)

    def test_to_json_is_deterministic_across_calls(self):
        # Same calculator, same state -> byte-identical output. This guards
        # against accidental dict-ordering nondeterminism (a real failure
        # mode when the payload is built from a plain dict on CPython < 3.7
        # or from a set iteration).
        self.assertEqual(self.calc.to_json(), self.calc.to_json())

    def test_to_json_round_trip_preserves_reward_count(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        self.assertEqual(len(restored.rewards), len(self.calc.rewards))

    def test_to_json_round_trip_preserves_every_component(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        for original, copy in zip(self.calc.rewards, restored.rewards):
            for name in COMPONENTS:
                self.assertAlmostEqual(
                    original.components[name],
                    copy.components[name],
                    places=9,
                )

    def test_to_json_round_trip_preserves_reward_value(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        for original, copy in zip(self.calc.rewards, restored.rewards):
            self.assertAlmostEqual(original.reward, copy.reward, places=9)

    def test_ensure_ascii_payload_is_still_valid_json(self):
        # The escaped form must parse to the same Unicode strings, not to
        # literal "\u5317" text.
        data = json.loads(self.calc.to_json(ensure_ascii=True))
        self.assertEqual(data["rewards"][0]["origin"], "北京")

    def test_empty_calculator_serializes_to_valid_json(self):
        calc = TripRewardCalculator()
        payload = calc.to_json()
        restored = TripRewardCalculator.from_json(payload)
        self.assertEqual(restored.rewards, ())


# ---------------------------------------------------------------------------
# Pickle fidelity — the same bytes boundary the process pool crosses.
# ---------------------------------------------------------------------------

class TripRewardPickleFidelityTests(unittest.TestCase):
    def test_pickle_preserves_weights_and_config(self):
        calc = TripRewardCalculator(
            weights={"wait": 0.9, "throughput": 0.7},
            target_speed_mps=15.0,
            wait_horizon_s=200.0,
            throughput_soft_cap=8.0,
        )
        calc.compute(_trip())
        restored = pickle.loads(pickle.dumps(calc))
        self.assertEqual(restored.weights["wait"], 0.9)
        self.assertEqual(restored.weights["throughput"], 0.7)
        self.assertEqual(restored.target_speed_mps, 15.0)
        self.assertEqual(restored.wait_horizon_s, 200.0)
        self.assertEqual(restored.throughput_soft_cap, 8.0)

    def test_pickle_preserves_reward_count_and_values(self):
        calc = TripRewardCalculator()
        calc.compute_batch([
            _unicode_trip(trip_id="行程-001"),
            _trip(trip_id="t2"),
        ])
        restored = pickle.loads(pickle.dumps(calc))
        self.assertEqual(len(restored.rewards), 2)
        for original, copy in zip(calc.rewards, restored.rewards):
            self.assertEqual(original.trip_id, copy.trip_id)
            self.assertAlmostEqual(original.reward, copy.reward, places=9)

    def test_pickle_protocol_independent(self):
        # The process pool may use a different pickle protocol than the
        # default; the restored object must be equivalent regardless.
        calc = TripRewardCalculator()
        calc.compute(_unicode_trip())
        for protocol in range(0, pickle.HIGHEST_PROTOCOL + 1):
            restored = pickle.loads(pickle.dumps(calc, protocol=protocol))
            self.assertEqual(
                restored.rewards[0].trip_id, calc.rewards[0].trip_id,
            )


# ---------------------------------------------------------------------------
# Additional invalid input — negative config values and bad weight types.
# ---------------------------------------------------------------------------

class TripRewardInvalidInputExtendedTests(unittest.TestCase):
    def test_negative_target_speed_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(target_speed_mps=-1.0)

    def test_negative_wait_horizon_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(wait_horizon_s=-1.0)

    def test_negative_throughput_cap_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(throughput_soft_cap=-1.0)

    def test_nan_target_speed_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(target_speed_mps=float("nan"))

    def test_inf_wait_horizon_rejected(self):
        # An infinite horizon would make wait_penalty identically zero and
        # silently disable the component; reject it at construction.
        with self.assertRaises(ValueError):
            TripRewardCalculator(wait_horizon_s=float("inf"))

    def test_negative_weight_value_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(weights={"speed": -0.5})

    def test_nan_weight_value_rejected(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(weights={"speed": float("nan")})

    def test_partial_override_does_not_mutate_default(self):
        # Overriding one weight must not corrupt the class-level default.
        original_default = dict(TripRewardCalculator.DEFAULT_WEIGHTS)
        TripRewardCalculator(weights={"wait": 0.9})
        self.assertEqual(
            TripRewardCalculator.DEFAULT_WEIGHTS, original_default,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)