"""Unicode-safe per-trip reward calculation tests.


The suite is organised by *concern*, not by chronology:

  * ``ComputeInputValidationTests``   — per-trip compute-time inputs
  * ``ComponentValueTests``           — happy-path values
  * ``ComponentBoundaryTests``        — clamp thresholds, exact and ±1 ulp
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


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------

def _trip(**overrides):
    kwargs = dict(
        trip_id="trip-1",
        intersection_id="int_0",
        origin="A",
        destination="B",
        duration_s=30.0,
        wait_s=5.0,
        distance_m=240.0,       # 240 m / 12 mps = 20 s free-flow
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


NUMERIC_FIELDS = ("target_speed_mps", "wait_horizon_s", "throughput_soft_cap")

INVALID_NUMBERS = (
    0.0,
    -0.0001,
    -1.0,
    float("inf"),
    float("-inf"),
    float("nan"),
)


# ---------------------------------------------------------------------------
# Record validation
# ---------------------------------------------------------------------------

class RecordValidationTests(unittest.TestCase):
    def test_valid_ascii_record_constructs(self):
        self.assertEqual(_trip().trip_id, "trip-1")

    def test_unicode_identifiers_accepted(self):
        trip = _unicode_trip()
        self.assertEqual(trip.trip_id, "行程-001")
        self.assertEqual(trip.intersection_id, "路口-北")
        self.assertEqual(trip.origin, "北京")
        self.assertEqual(trip.destination, "上海")

    def test_emoji_identifier_accepted(self):
        trip = _unicode_trip(destination="🚦→🏁")
        self.assertEqual(trip.destination, "🚦→🏁")

    def test_whitespace_only_id_rejected(self):
        with self.assertRaises(ValueError):
            _trip(trip_id="   ")

    def test_empty_string_identifiers_rejected(self):
        for field in ("trip_id", "intersection_id"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    _trip(**{field: ""})

    def test_non_string_identifiers_rejected(self):
        for field in ("trip_id", "intersection_id", "origin", "destination"):
            for value in (123, None, ["x"]):
                with self.subTest(field=field, value=type(value).__name__):
                    with self.assertRaises(ValueError):
                        _trip(**{field: value})

    def test_negative_wait_s_rejected(self):
        with self.assertRaises(ValueError):
            _trip(wait_s=-0.1)

    def test_negative_cleared_vehicles_rejected(self):
        with self.assertRaises(ValueError):
            _trip(cleared_vehicles=-1)

    def test_zero_distance_accepted(self):
        self.assertEqual(_trip(distance_m=0.0).distance_m, 0.0)

    def test_record_is_hashable(self):
        self.assertEqual(len({_trip(), _trip()}), 1)


# ---------------------------------------------------------------------------
# Constructor config validation
# ---------------------------------------------------------------------------

class ConfigValidationTests(unittest.TestCase):
    def test_rejects_non_positive_and_non_finite(self):
        for field in NUMERIC_FIELDS:
            for value in INVALID_NUMBERS:
                with self.subTest(field=field, value=value):
                    with self.assertRaises(ValueError):
                        TripRewardCalculator(**{field: value})

    def test_rejects_wrong_type(self):
        for field in NUMERIC_FIELDS:
            for value in ("1.0", None, [1.0], {"v": 1.0}):
                with self.subTest(field=field, value=type(value).__name__):
                    with self.assertRaises((TypeError, ValueError)):
                        TripRewardCalculator(**{field: value})

    def test_accepts_positive_finite(self):
        calc = TripRewardCalculator(
            target_speed_mps=15.0,
            wait_horizon_s=200.0,
            throughput_soft_cap=8.0,
        )
        self.assertEqual(calc.target_speed_mps, 15.0)
        self.assertEqual(calc.wait_horizon_s, 200.0)
        self.assertEqual(calc.throughput_soft_cap, 8.0)

    def test_accepts_very_small_positive(self):
        calc = TripRewardCalculator(target_speed_mps=1e-6)
        self.assertEqual(calc.target_speed_mps, 1e-6)


# ---------------------------------------------------------------------------
# Weight validation
# ---------------------------------------------------------------------------

class WeightValidationTests(unittest.TestCase):
    INVALID_VALUES = (-0.0001, -1.0, float("inf"), float("-inf"), float("nan"))

    def test_rejects_invalid_values_for_every_key(self):
        for key in TripRewardCalculator.DEFAULT_WEIGHTS:
            for value in self.INVALID_VALUES:
                with self.subTest(key=key, value=value):
                    with self.assertRaises(ValueError):
                        TripRewardCalculator(weights={key: value})

    def test_rejects_unknown_key(self):
        with self.assertRaises(ValueError):
            TripRewardCalculator(weights={"bogus": 0.5})

    def test_rejects_wrong_value_type(self):
        for value in ("0.5", None, [0.5]):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    TripRewardCalculator(weights={"wait": value})

    def test_rejects_non_mapping(self):
        for value in ([("wait", 0.5)], "wait=0.5", 0.5, 3):
            with self.subTest(value=type(value).__name__):
                with self.assertRaises((TypeError, ValueError)):
                    TripRewardCalculator(weights=value)

    def test_accepts_zero_weight(self):
        calc = TripRewardCalculator(weights={"wait": 0.0})
        self.assertEqual(calc.weights["wait"], 0.0)

    def test_accepts_weight_above_one(self):
        calc = TripRewardCalculator(weights={"speed": 2.0})
        self.assertEqual(calc.weights["speed"], 2.0)

    def test_empty_or_none_falls_back_to_defaults(self):
        for value in ({}, None):
            with self.subTest(value=value):
                calc = TripRewardCalculator(weights=value)
                self.assertEqual(
                    calc.weights,
                    dict(TripRewardCalculator.DEFAULT_WEIGHTS),
                )

    def test_instance_isolation(self):
        original = dict(TripRewardCalculator.DEFAULT_WEIGHTS)
        before = TripRewardCalculator()
        overridden = TripRewardCalculator(weights={"wait": 0.9})
        after = TripRewardCalculator()

        self.assertEqual(TripRewardCalculator.DEFAULT_WEIGHTS, original)
        for inst in (before, after):
            self.assertEqual(inst.weights["wait"], original["wait"])
        self.assertEqual(overridden.weights["wait"], 0.9)


# ---------------------------------------------------------------------------
# Compute-time per-trip validation
# ---------------------------------------------------------------------------

class ComputeInputValidationTests(unittest.TestCase):
    def test_rejects_non_positive_duration(self):
        for value in (0.0, -0.0001, -1.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TripRewardCalculator().compute(_trip(duration_s=value))

    def test_rejects_non_finite_duration(self):
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TripRewardCalculator().compute(_trip(duration_s=value))

    def test_rejects_negative_distance(self):
        for value in (-0.0001, -1.0):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TripRewardCalculator().compute(_trip(distance_m=value))

    def test_rejects_non_finite_distance(self):
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TripRewardCalculator().compute(_trip(distance_m=value))

    def test_rejects_non_finite_wait(self):
        for value in (float("inf"), float("nan")):
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    TripRewardCalculator().compute(_trip(wait_s=value))

    def test_rejects_non_integer_cleared_vehicles(self):
        for value in (3.5, 0.5, True, "3", None):
            with self.subTest(value=value):
                with self.assertRaises((TypeError, ValueError)):
                    TripRewardCalculator().compute(
                        _trip(cleared_vehicles=value),
                    )


# ---------------------------------------------------------------------------
# Component happy-path values
# ---------------------------------------------------------------------------

class ComponentValueTests(unittest.TestCase):
    def test_components_listed_in_fixed_order(self):
        self.assertEqual(
            COMPONENTS,
            ("speed_factor", "wait_penalty", "delay_ratio", "throughput_ratio"),
        )

    def test_compute_returns_all_components(self):
        result = TripRewardCalculator().compute(_trip())
        self.assertEqual(set(result.components.keys()), set(COMPONENTS))

    def test_speed_factor_matches_ratio(self):
        result = TripRewardCalculator().compute(_trip())
        self.assertAlmostEqual(
            result.components["speed_factor"], 8.0 / 12.0, places=6,
        )

    def test_wait_penalty_linear_before_saturation(self):
        result = TripRewardCalculator(wait_horizon_s=300.0).compute(
            _trip(wait_s=30.0),
        )
        self.assertAlmostEqual(
            result.components["wait_penalty"], 0.1, places=6,
        )

    def test_delay_ratio(self):
        result = TripRewardCalculator().compute(_trip())
        self.assertAlmostEqual(
            result.components["delay_ratio"], 0.5, places=6,
        )

    def test_throughput_ratio_soft_cap(self):
        result = TripRewardCalculator(throughput_soft_cap=10.0).compute(
            _trip(cleared_vehicles=5),
        )
        self.assertAlmostEqual(
            result.components["throughput_ratio"], 0.5, places=6,
        )


# ---------------------------------------------------------------------------
# Component clamp boundaries
# ---------------------------------------------------------------------------

class ComponentBoundaryTests(unittest.TestCase):
    def test_speed_factor_at_exact_target_is_one(self):
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=240.0),
        )
        self.assertEqual(result.components["speed_factor"], 1.0)

    def test_speed_factor_just_below_target(self):
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=239.8),
        )
        self.assertLess(result.components["speed_factor"], 1.0)
        self.assertAlmostEqual(
            result.components["speed_factor"], 239.8 / 20.0 / 12.0, places=6,
        )

    def test_wait_penalty_at_exact_horizon(self):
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
        result = TripRewardCalculator(target_speed_mps=12.0).compute(
            _trip(duration_s=20.0, distance_m=240.0),
        )
        self.assertEqual(result.components["delay_ratio"], 0.0)

    def test_delay_ratio_just_above_free_flow(self):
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
# Stationary trips (geometric edge case)
# ---------------------------------------------------------------------------

class StationaryTripTests(unittest.TestCase):
    def test_zero_distance_speed_factor_is_zero(self):
        result = TripRewardCalculator().compute(
            _trip(distance_m=0.0, duration_s=30.0),
        )
        self.assertEqual(result.components["speed_factor"], 0.0)

    def test_zero_distance_delay_ratio_is_zero(self):
        result = TripRewardCalculator().compute(
            _trip(distance_m=0.0, duration_s=30.0),
        )
        self.assertEqual(result.components["delay_ratio"], 0.0)
        self.assertTrue(math.isfinite(result.reward))


# ---------------------------------------------------------------------------
# Component independence
# ---------------------------------------------------------------------------

class ComponentIndependenceTests(unittest.TestCase):
    def setUp(self):
        self.calc = TripRewardCalculator()

    def _pair(self, **overrides_a):
        overrides_b = dict(overrides_a)
        key, (val_a, val_b) = next(iter(overrides_a.items()))
        overrides_b[key] = val_b
        r1 = self.calc.compute(_trip(**{key: val_a}))
        r2 = self.calc.compute(_trip(**overrides_b))
        return r1.components, r2.components

    def test_changing_distance_moves_speed_and_delay_only(self):
        c1, c2 = self._pair(distance_m=(240.0, 120.0))
        self.assertNotEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertNotEqual(c1["delay_ratio"], c2["delay_ratio"])
        self.assertEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["throughput_ratio"], c2["throughput_ratio"])

    def test_changing_wait_moves_wait_penalty_only(self):
        c1, c2 = self._pair(wait_s=(5.0, 50.0))
        self.assertNotEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertEqual(c1["delay_ratio"], c2["delay_ratio"])
        self.assertEqual(c1["throughput_ratio"], c2["throughput_ratio"])

    def test_changing_cleared_moves_throughput_only(self):
        c1, c2 = self._pair(cleared_vehicles=(2, 9))
        self.assertNotEqual(c1["throughput_ratio"], c2["throughput_ratio"])
        self.assertEqual(c1["speed_factor"], c2["speed_factor"])
        self.assertEqual(c1["wait_penalty"], c2["wait_penalty"])
        self.assertEqual(c1["delay_ratio"], c2["delay_ratio"])


# ---------------------------------------------------------------------------
# Formula and weights
# ---------------------------------------------------------------------------

class FormulaTests(unittest.TestCase):
    def test_reward_matches_weighted_formula(self):
        calc = TripRewardCalculator()
        result = calc.compute(_trip())
        w, c = calc.weights, result.components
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
        self.assertEqual(
            calc.weights["speed"],
            TripRewardCalculator.DEFAULT_WEIGHTS["speed"],
        )


# ---------------------------------------------------------------------------
# Batch and lifecycle
# ---------------------------------------------------------------------------

class BatchTests(unittest.TestCase):
    def test_compute_batch_returns_one_reward_per_trip(self):
        calc = TripRewardCalculator()
        results = calc.compute_batch([_trip(trip_id=f"t{i}") for i in range(5)])
        self.assertEqual(len(results), 5)
        self.assertEqual(
            {r.trip_id for r in results}, {f"t{i}" for i in range(5)},
        )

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
# Totals consistency
# ---------------------------------------------------------------------------

class TotalsTests(unittest.TestCase):
    def test_totals_match_manual_reduction(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a", wait_s=5.0))
        calc.compute(_trip(trip_id="b", wait_s=50.0))
        calc.compute(_trip(trip_id="c", wait_s=0.0))
        rewards = [r.reward for r in calc.rewards]
        totals = calc.totals()
        self.assertEqual(totals["n"], 3)
        self.assertAlmostEqual(totals["sum"], math.fsum(rewards), places=9)
        self.assertAlmostEqual(
            totals["mean"], math.fsum(rewards) / 3, places=9,
        )
        self.assertEqual(totals["min"], min(rewards))
        self.assertEqual(totals["max"], max(rewards))

    def test_totals_after_reset_are_empty(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a"))
        calc.reset()
        totals = calc.totals()
        self.assertEqual(totals["n"], 0)
        for key in ("sum", "mean", "min", "max"):
            self.assertEqual(totals[key], 0.0)

    def test_totals_reflect_only_current_rewards(self):
        calc = TripRewardCalculator()
        calc.compute(_trip(trip_id="a", wait_s=100.0))
        first_sum = calc.totals()["sum"]
        calc.compute(_trip(trip_id="b", wait_s=0.0))
        second_sum = calc.totals()["sum"]
        self.assertNotEqual(first_sum, second_sum)
        self.assertEqual(calc.totals()["n"], 2)


# ---------------------------------------------------------------------------
# Unicode aggregation
# ---------------------------------------------------------------------------

class UnicodeAggregationTests(unittest.TestCase):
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

    def test_unicode_and_ascii_destinations_stay_distinct(self):
        self.calc.compute(
            _unicode_trip(trip_id="extra", destination="Shanghai"),
        )
        summary = self.calc.aggregate_by("destination")
        self.assertEqual(summary["上海"]["n"], 2)
        self.assertEqual(summary["Shanghai"]["n"], 1)


# ---------------------------------------------------------------------------
# Aggregation robustness
# ---------------------------------------------------------------------------

class AggregationRobustnessTests(unittest.TestCase):
    def test_aggregate_preserves_insertion_order(self):
        calc = TripRewardCalculator()
        calc.compute(_unicode_trip(trip_id="1", destination="广州"))
        calc.compute(_unicode_trip(trip_id="2", destination="上海"))
        calc.compute(_unicode_trip(trip_id="3", destination="广州"))
        self.assertEqual(
            list(calc.aggregate_by("destination").keys()), ["广州", "上海"],
        )

    def test_aggregate_single_bucket(self):
        calc = TripRewardCalculator()
        calc.compute_batch([
            _unicode_trip(trip_id="1", destination="上海"),
            _unicode_trip(trip_id="2", destination="上海"),
        ])
        summary = calc.aggregate_by("destination")
        self.assertEqual(list(summary.keys()), ["上海"])
        self.assertEqual(summary["上海"]["n"], 2)

    def test_aggregate_rejects_non_tag_fields(self):
        calc = TripRewardCalculator()
        calc.compute(_trip())
        for field in ("trip_id", "reward", "speed_factor"):
            with self.subTest(field=field):
                with self.assertRaises(ValueError):
                    calc.aggregate_by(field)

    def test_bucket_sum_matches_totals_for_singleton(self):
        calc = TripRewardCalculator()
        calc.compute_batch([
            _unicode_trip(trip_id="1", destination="上海"),
            _unicode_trip(trip_id="2", destination="上海"),
        ])
        summary = calc.aggregate_by("destination")
        self.assertAlmostEqual(
            summary["上海"]["sum"], calc.totals()["sum"], places=9,
        )

    def test_bucket_sums_partition_global_sum(self):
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
# JSON + Unicode regression guards
# ---------------------------------------------------------------------------

class JsonUnicodeTests(unittest.TestCase):
    def setUp(self):
        self.calc = TripRewardCalculator()
        self.calc.compute(_unicode_trip())

    def test_to_json_default_preserves_unicode(self):
        payload = self.calc.to_json()
        for needle in ("北京", "上海", "行程-001", "路口-北"):
            self.assertIn(needle, payload)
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
        self.assertAlmostEqual(
            r.reward, self.calc.rewards[0].reward, places=9,
        )

    def test_round_trip_with_ensure_ascii_preserves_ids(self):
        restored = TripRewardCalculator.from_json(
            self.calc.to_json(ensure_ascii=True),
        )
        r = restored.rewards[0]
        self.assertEqual(r.origin, "北京")
        self.assertEqual(r.destination, "上海")

    def test_utf8_bytes_round_trip(self):
        payload = self.calc.to_json()
        restored = TripRewardCalculator.from_json(
            payload.encode("utf-8").decode("utf-8"),
        )
        self.assertEqual(restored.rewards[0].destination, "上海")

    def test_weights_survive_round_trip(self):
        calc = TripRewardCalculator(
            weights={"wait": 0.9}, target_speed_mps=15.0,
        )
        calc.compute(_trip())
        restored = TripRewardCalculator.from_json(calc.to_json())
        self.assertEqual(restored.weights["wait"], 0.9)
        self.assertEqual(restored.target_speed_mps, 15.0)


# ---------------------------------------------------------------------------
# Serialization shape and determinism
# ---------------------------------------------------------------------------

class SerializationShapeTests(unittest.TestCase):
    def setUp(self):
        self.calc = TripRewardCalculator()
        self.calc.compute_batch([
            _unicode_trip(trip_id="行程-001", destination="上海"),
            _trip(trip_id="t2", destination="B"),
        ])

    def test_to_json_produces_valid_json(self):
        self.assertIsInstance(json.loads(self.calc.to_json()), dict)

    def test_to_json_is_deterministic_across_calls(self):
        self.assertEqual(self.calc.to_json(), self.calc.to_json())

    def test_round_trip_preserves_reward_count(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        self.assertEqual(len(restored.rewards), len(self.calc.rewards))

    def test_round_trip_preserves_every_component(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        for original, copy in zip(self.calc.rewards, restored.rewards):
            for name in COMPONENTS:
                self.assertAlmostEqual(
                    original.components[name],
                    copy.components[name],
                    places=9,
                )

    def test_round_trip_preserves_reward_value(self):
        restored = TripRewardCalculator.from_json(self.calc.to_json())
        for original, copy in zip(self.calc.rewards, restored.rewards):
            self.assertAlmostEqual(original.reward, copy.reward, places=9)

    def test_ensure_ascii_payload_still_decodes_to_unicode(self):
        data = json.loads(self.calc.to_json(ensure_ascii=True))
        self.assertEqual(data["rewards"][0]["origin"], "北京")

    def test_empty_calculator_serializes(self):
        restored = TripRewardCalculator.from_json(TripRewardCalculator().to_json())
        self.assertEqual(restored.rewards, ())


# ---------------------------------------------------------------------------
# Pickle fidelity (process-pool bytes boundary)
# ---------------------------------------------------------------------------

class PickleFidelityTests(unittest.TestCase):
    def test_preserves_weights_and_config(self):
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

    def test_preserves_unicode_ids(self):
        restored = pickle.loads(pickle.dumps(
            TripRewardCalculator(),
        ))
        self.assertEqual(restored.rewards, ())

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

    def test_protocol_independent(self):
        calc = TripRewardCalculator()
        calc.compute(_unicode_trip())
        for protocol in range(0, pickle.HIGHEST_PROTOCOL + 1):
            with self.subTest(protocol=protocol):
                restored = pickle.loads(
                    pickle.dumps(calc, protocol=protocol),
                )
                self.assertEqual(
                    restored.rewards[0].trip_id, calc.rewards[0].trip_id,
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
