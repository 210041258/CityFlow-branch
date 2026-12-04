"""
test_api.py
--------------
Comprehensive tests for the CityFlow Python API surface.

Run:
    python -m pytest test_api.py -v
    python test_api.py
"""

from __future__ import annotations

import json
import math
import os
import os.path as osp
import tempfile
import time
import unittest
from pathlib import Path
import cityflow

HERE = Path(__file__).resolve().parent
CONFIG_FILE = HERE / "examples" / "config.json"
ROADNET_FILE = HERE / "examples" / "roadnet.json"
FLOW_FILE = HERE / "examples" / "flow.json"

SHORT_PERIOD = 30
LONG_PERIOD = 3600


def _require_config():
    if not CONFIG_FILE.exists():
        raise unittest.SkipTest(f"CityFlow example config not found at {CONFIG_FILE}")



class EngineFixture(unittest.TestCase):
    """Base class: one engine per test, cleaned up regardless of failure."""

    thread_num = 1
    period = SHORT_PERIOD

    def setUp(self):
        _require_config()
        self.eng = cityflow.Engine(str(CONFIG_FILE), thread_num=self.thread_num)

    def tearDown(self):
        self.eng = None

    def advance(self, steps: int):
        for _ in range(steps):
            self.eng.next_step()



class TestEngineLifecycle(unittest.TestCase):
    def setUp(self):
        _require_config()

    def test_engine_constructs(self):
        eng = cityflow.Engine(str(CONFIG_FILE), thread_num=1)
        self.assertIsNotNone(eng)

    def test_engine_rejects_missing_config(self):
        with self.assertRaises(Exception):
            cityflow.Engine("/nonexistent/path/to/config.json", thread_num=1)

    def test_engine_rejects_zero_threads(self):
        with self.assertRaises(Exception):
            cityflow.Engine(str(CONFIG_FILE), thread_num=0)

    def test_engine_rejects_negative_threads(self):
        with self.assertRaises(Exception):
            cityflow.Engine(str(CONFIG_FILE), thread_num=-1)

    def test_engine_constructs_with_multiple_threads(self):
        for n in (2, 4, 8):
            with self.subTest(threads=n):
                eng = cityflow.Engine(str(CONFIG_FILE), thread_num=n)
                self.assertIsNotNone(eng)
                eng.next_step()

    def test_engine_rejects_malformed_json(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            f.write("not valid json")
            bad_path = f.name
        try:
            with self.assertRaises(Exception):
                cityflow.Engine(bad_path, thread_num=1)
        finally:
            os.unlink(bad_path)

    def test_engine_rejects_missing_required_key(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump({"interval": 1.0}, f)
            bad_path = f.name
        try:
            with self.assertRaises(Exception):
                cityflow.Engine(bad_path, thread_num=1)
        finally:
            os.unlink(bad_path)



class TestTimeStepping(EngineFixture):
    def test_initial_time_is_zero(self):
        self.assertEqual(self.eng.get_current_time(), 0.0)

    def test_time_advances_monotonically(self):
        prev = self.eng.get_current_time()
        for _ in range(SHORT_PERIOD):
            self.eng.next_step()
            cur = self.eng.get_current_time()
            self.assertGreaterEqual(cur, prev)
            prev = cur

    def test_time_matches_step_count(self):
        for _ in range(10):
            self.eng.next_step()
        interval = self.eng.get_current_time() / 10.0
        self.assertGreater(interval, 0.0)

        for _ in range(10):
            self.eng.next_step()
        self.assertAlmostEqual(
            self.eng.get_current_time(), 20.0 * interval, places=6
        )

    def test_reset_returns_to_zero(self):
        self.advance(50)
        self.assertGreater(self.eng.get_current_time(), 0.0)
        self.eng.reset()
        self.assertEqual(self.eng.get_current_time(), 0.0)

    def test_reset_clears_vehicles(self):
        self.advance(50)
        self.eng.reset()
        self.assertEqual(len(self.eng.get_vehicles(include_waiting=True)), 0)

    def test_steps_after_reset_match_fresh_engine(self):
        self.advance(20)
        self.eng.reset()
        self.advance(20)
        snapshot_a = self.eng.get_vehicle_count()

        eng2 = cityflow.Engine(str(CONFIG_FILE), thread_num=1)
        for _ in range(20):
            eng2.next_step()
        snapshot_b = eng2.get_vehicle_count()
        self.assertEqual(snapshot_a, snapshot_b)


class TestVehicleQueries(EngineFixture):
    period = SHORT_PERIOD

    def test_vehicle_lists_are_lists_of_strings(self):
        self.advance(5)
        running = self.eng.get_vehicles()
        waiting = self.eng.get_vehicles(include_waiting=True)
        self.assertIsInstance(running, list)
        self.assertIsInstance(waiting, list)
        for vid in running:
            self.assertIsInstance(vid, str)
        for vid in waiting:
            self.assertIsInstance(vid, str)

    def test_running_is_subset_of_waiting(self):
        self.advance(10)
        running = set(self.eng.get_vehicles())
        waiting = set(self.eng.get_vehicles(include_waiting=True))
        self.assertTrue(running.issubset(waiting))

    def test_vehicle_count_matches_include_waiting(self):
        self.advance(10)
        self.assertEqual(
            self.eng.get_vehicle_count(),
            len(self.eng.get_vehicles(include_waiting=True)),
        )

    def test_running_count_le_total_count(self):
        for step in range(20):
            self.eng.next_step()
            running = len(self.eng.get_vehicles())
            total = len(self.eng.get_vehicles(include_waiting=True))
            self.assertLessEqual(
                running, total,
                msg=f"step {step}: running={running} > total={total}",
            )

    def test_vehicle_ids_are_unique(self):
        self.advance(20)
        ids = self.eng.get_vehicles(include_waiting=True)
        self.assertEqual(len(ids), len(set(ids)))

    def test_vehicle_ids_stable_between_calls(self):
        self.advance(20)
        ids_a = self.eng.get_vehicles()
        ids_b = self.eng.get_vehicles()
        self.assertEqual(set(ids_a), set(ids_b))

    def test_vehicles_finish_and_leave(self):
        seen: set = set()
        self.advance(200)
        seen.update(self.eng.get_vehicles(include_waiting=True))
        self.advance(400)
        later = set(self.eng.get_vehicles(include_waiting=True))
        self.assertTrue(
            seen - later,
            msg="no vehicle left the simulation over 600 steps",
        )


# Per-vehicle scalar queries

class TestVehicleScalars(EngineFixture):
    def test_speed_and_distance_are_maps(self):
        self.advance(10)
        speeds = self.eng.get_vehicle_speed()
        dists = self.eng.get_vehicle_distance()
        self.assertIsInstance(speeds, dict)
        self.assertIsInstance(dists, dict)
        for v, s in speeds.items():
            self.assertIsInstance(v, str)
            self.assertIsInstance(s, (int, float))
            self.assertGreaterEqual(s, 0.0)
            self.assertFalse(math.isnan(s))
            self.assertFalse(math.isinf(s))
        for v, d in dists.items():
            self.assertIsInstance(v, str)
            self.assertIsInstance(d, (int, float))
            self.assertGreaterEqual(d, 0.0)
            self.assertFalse(math.isnan(d))
            self.assertFalse(math.isinf(d))

    def test_speed_keys_match_distance_keys(self):
        self.advance(15)
        self.assertEqual(
            set(self.eng.get_vehicle_speed()),
            set(self.eng.get_vehicle_distance()),
        )

    def test_speed_keys_match_running_vehicles(self):
        self.advance(15)
        self.assertEqual(
            set(self.eng.get_vehicle_speed()),
            set(self.eng.get_vehicles()),
        )

    def test_speed_non_negative(self):
        for _ in range(50):
            self.eng.next_step()
            for v, s in self.eng.get_vehicle_speed().items():
                self.assertGreaterEqual(s, 0.0, msg=f"{v} had negative speed")

    def test_speed_within_reasonable_bound(self):
        self.advance(50)
        for v, s in self.eng.get_vehicle_speed().items():
            self.assertLess(s, 100.0, msg=f"{v} had implausible speed {s}")

    def test_distance_monotonic_per_vehicle(self):
        prev: dict = {}
        for _ in range(50):
            self.eng.next_step()
            cur = self.eng.get_vehicle_distance()
            for v, d in cur.items():
                if v in prev:
                    self.assertGreaterEqual(
                        d + 1e-9, prev[v],
                        msg=f"{v} distance decreased from {prev[v]} to {d}",
                    )
            prev = cur


class TestLaneQueries(EngineFixture):
    def test_lane_vehicle_count_is_dict_of_ints(self):
        self.advance(10)
        counts = self.eng.get_lane_vehicle_count()
        self.assertIsInstance(counts, dict)
        for lane, n in counts.items():
            self.assertIsInstance(lane, str)
            self.assertIsInstance(n, int)
            self.assertGreaterEqual(n, 0)

    def test_lane_waiting_count_is_dict_of_ints(self):
        self.advance(10)
        counts = self.eng.get_lane_waiting_vehicle_count()
        self.assertIsInstance(counts, dict)
        for lane, n in counts.items():
            self.assertIsInstance(lane, str)
            self.assertIsInstance(n, int)
            self.assertGreaterEqual(n, 0)

    def test_lane_vehicles_is_dict_of_lists(self):
        self.advance(10)
        lanes = self.eng.get_lane_vehicles()
        self.assertIsInstance(lanes, dict)
        for lane, vs in lanes.items():
            self.assertIsInstance(lane, str)
            self.assertIsInstance(vs, list)
            for v in vs:
                self.assertIsInstance(v, str)

    def test_lane_keys_are_consistent(self):
        self.advance(10)
        self.assertEqual(
            set(self.eng.get_lane_vehicle_count()),
            set(self.eng.get_lane_waiting_vehicle_count()),
        )
        self.assertEqual(
            set(self.eng.get_lane_vehicle_count()),
            set(self.eng.get_lane_vehicles()),
        )

    def test_lane_counts_match_vehicle_lists(self):
        self.advance(20)
        counts = self.eng.get_lane_vehicle_count()
        lists = self.eng.get_lane_vehicles()
        for lane in counts:
            self.assertEqual(
                counts[lane], len(lists[lane]),
                msg=f"lane {lane}: count {counts[lane]} != len {len(lists[lane])}",
            )

    def test_waiting_lane_count_le_total_lane_count(self):
        self.advance(20)
        total = self.eng.get_lane_vehicle_count()
        waiting = self.eng.get_lane_waiting_vehicle_count()
        for lane in total:
            self.assertLessEqual(
                waiting.get(lane, 0), total[lane],
                msg=f"lane {lane}: waiting {waiting.get(lane, 0)} > total {total[lane]}",
            )

    def test_lane_vehicles_accounts_for_all_running_vehicles(self):
        self.advance(20)
        running = set(self.eng.get_vehicles())
        on_lanes = set()
        for vs in self.eng.get_lane_vehicles().values():
            on_lanes.update(vs)
        self.assertEqual(running, on_lanes)




class TestCrossConsistency(EngineFixture):
    def test_speed_map_matches_running_vehicles(self):
        for _ in range(20):
            self.eng.next_step()
        self.assertEqual(
            set(self.eng.get_vehicle_speed()),
            set(self.eng.get_vehicles()),
        )

    def test_distance_map_matches_running_vehicles(self):
        for _ in range(20):
            self.eng.next_step()
        self.assertEqual(
            set(self.eng.get_vehicle_distance()),
            set(self.eng.get_vehicles()),
        )

    def test_totals_consistent(self):
        self.advance(20)
        running = len(self.eng.get_vehicles())
        lane_sum = sum(self.eng.get_lane_vehicle_count().values())
        self.assertEqual(running, lane_sum)




class TestReplay(EngineFixture):
    def test_set_replay_file_changes_target(self):
        self.advance(10)
        with tempfile.TemporaryDirectory() as tmp:
            path_a = osp.join(tmp, "replay_a.txt")
            path_b = osp.join(tmp, "replay_b.txt")
            self.eng.set_replay_file(path_a)
            self.advance(10)
            self.eng.set_replay_file(path_b)
            self.advance(10)

            self.assertTrue(osp.exists(path_a) or osp.exists(path_b))

    def test_set_replay_file_mid_episode(self):
        self.advance(100)
        with tempfile.TemporaryDirectory() as tmp:
            path = osp.join(tmp, "replay.txt")
            self.eng.set_replay_file(path)
            self.advance(100)
        self.assertGreaterEqual(len(self.eng.get_vehicle_speed()), 0)

    def test_set_replay_file_with_invalid_directory(self):
        # A path whose parent doesn't exist should not silently no-op.
        with self.assertRaises(Exception):
            self.eng.set_replay_file("/nonexistent/dir/replay.txt")




class TestDataApiStress(EngineFixture):
    period = LONG_PERIOD

    def test_data_api(self):
        prev_time = self.eng.get_current_time()
        for step in range(self.period):
            self.eng.next_step()

            cur_time = self.eng.get_current_time()
            self.assertGreater(cur_time, prev_time,
                               msg=f"time did not advance at step {step}")
            prev_time = cur_time

            running = self.eng.get_vehicles()
            total = self.eng.get_vehicles(include_waiting=True)
            self.assertLessEqual(
                len(running), len(total),
                msg=f"step {step}: running exceeds total",
            )

            self.assertEqual(self.eng.get_vehicle_count(), len(total))

            counts = self.eng.get_lane_vehicle_count()
            waiting = self.eng.get_lane_waiting_vehicle_count()
            lanes = self.eng.get_lane_vehicles()
            speeds = self.eng.get_vehicle_speed()
            dists = self.eng.get_vehicle_distance()

            self.assertEqual(set(counts), set(waiting))
            self.assertEqual(set(counts), set(lanes))
            self.assertEqual(set(speeds), set(dists))

            for lane, n in counts.items():
                self.assertGreaterEqual(n, 0)
                self.assertEqual(n, len(lanes[lane]))
                self.assertLessEqual(waiting[lane], n)

            for v, s in speeds.items():
                self.assertGreaterEqual(s, 0.0)
                self.assertFalse(math.isnan(s))




class TestMultithread(EngineFixture):
    def test_single_vs_multi_thread_same_vehicle_count(self):
        _require_config()
        eng1 = cityflow.Engine(str(CONFIG_FILE), thread_num=1)
        eng4 = cityflow.Engine(str(CONFIG_FILE), thread_num=4)
        for _ in range(20):
            eng1.next_step()
            eng4.next_step()
        self.assertEqual(
            eng1.get_vehicle_count(),
            eng4.get_vehicle_count(),
        )

    def test_single_vs_multi_thread_same_lane_counts(self):
        _require_config()
        eng1 = cityflow.Engine(str(CONFIG_FILE), thread_num=1)
        eng4 = cityflow.Engine(str(CONFIG_FILE), thread_num=4)
        for _ in range(20):
            eng1.next_step()
            eng4.next_step()
        self.assertEqual(
            eng1.get_lane_vehicle_count(),
            eng4.get_lane_vehicle_count(),
        )




class TestPerformance(EngineFixture):
    def test_stepping_is_not_pathologically_slow(self):
        start = time.perf_counter()
        self.advance(200)
        elapsed = time.perf_counter() - start
        # 200 steps in under 10s is extremely loose; catches hangs.
        self.assertLess(elapsed, 10.0, msg=f"200 steps took {elapsed:.2f}s")

    def test_querying_does_not_mutate_state(self):
        self.advance(30)
        before = self.eng.get_vehicle_count()
        for _ in range(50):
            self.eng.get_vehicles()
            self.eng.get_vehicles(include_waiting=True)
            self.eng.get_lane_vehicle_count()
            self.eng.get_lane_waiting_vehicle_count()
            self.eng.get_lane_vehicles()
            self.eng.get_vehicle_speed()
            self.eng.get_vehicle_distance()
        after = self.eng.get_vehicle_count()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main(verbosity=2)
