import math
import os.path as osp
import tempfile
import unittest
from pathlib import Path

import cityflow

CONFIG_FILE = Path(__file__).resolve().parent / "examples" / "config.json"


def _skip_if_missing():
    if not CONFIG_FILE.exists():
        raise unittest.SkipTest(f"missing {CONFIG_FILE}")


class ArchiveTest(unittest.TestCase):
    """Fresh engine per test; shared step/record helpers."""

    period = 100
    thread_num = 1

    def setUp(self):
        _skip_if_missing()
        self.engine = cityflow.Engine(
            config_file=str(CONFIG_FILE), thread_num=self.thread_num
        )

    def tearDown(self):
        self.engine = None

    def run_steps(self):
        for _ in range(self.period):
            self.engine.next_step()

    def record(self):
        counts = self.engine.get_lane_vehicle_count()
        att = self.engine.get_average_travel_time()
        self.assertFalse(math.isnan(att) or math.isinf(att))
        self.assertGreaterEqual(att, 0.0)
        return counts, att

    def load_and_replay(self, archive, expected):
        self.engine.load(archive)
        self.run_steps()
        self.assertEqual(self.record(), expected)

    def temp_path(self, name="save.json"):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        return osp.join(d.name, name)


class TestSnapshotRoundTrip(ArchiveTest):
    def test_save_and_load(self):
        self.run_steps()
        archive = self.engine.snapshot()
        self.run_steps()
        self.load_and_replay(archive, self.record())

    def test_save_and_multi_load(self):
        self.run_steps()
        archive = self.engine.snapshot()
        self.run_steps()
        expected = self.record()
        for _ in range(2):
            self.load_and_replay(archive, expected)

    def test_multi_save_and_multi_load(self):
        repeats = 5
        archives, expected = [], []
        for _ in range(repeats + 1):
            archives.append(self.engine.snapshot())
            expected.append(self.record())
            self.run_steps()

        for j in range(repeats):
            for _ in range(repeats):
                self.load_and_replay(archives[j], expected[j + 1])


class TestSnapshotRoundTripMultithread(TestSnapshotRoundTrip):
    thread_num = 4


class TestSnapshotIsolation(ArchiveTest):
    def test_snapshot_preserves_time(self):
        self.run_steps()
        t = self.engine.get_current_time()
        self.engine.snapshot()
        self.assertEqual(self.engine.get_current_time(), t)

    def test_snapshot_preserves_lane_counts(self):
        self.run_steps()
        before = self.engine.get_lane_vehicle_count()
        self.engine.snapshot()
        self.assertEqual(self.engine.get_lane_vehicle_count(), before)

    def test_load_restores_time(self):
        self.run_steps()
        t = self.engine.get_current_time()
        archive = self.engine.snapshot()
        self.run_steps()
        self.assertGreater(self.engine.get_current_time(), t)
        self.engine.load(archive)
        self.assertAlmostEqual(self.engine.get_current_time(), t, places=6)


class TestResetAndLoad(ArchiveTest):
    def test_reset_clears_state(self):
        self.run_steps()
        self.assertGreater(self.engine.get_current_time(), 0.0)
        self.engine.reset()
        self.assertEqual(self.engine.get_current_time(), 0.0)
        self.assertEqual(self.engine.get_vehicle_count(), 0)

    def test_reset_then_load_matches_run(self):
        self.run_steps()
        archive = self.engine.snapshot()
        self.run_steps()
        expected = self.record()
        self.engine.reset()
        self.load_and_replay(archive, expected)


class TestSnapshotFileIO(ArchiveTest):
    thread_num = 4

    def test_save_and_load_from_file(self):
        path = self.temp_path()
        self.run_steps()
        self.engine.snapshot().dump(path)
        self.assertTrue(osp.exists(path))
        self.run_steps()
        expected = self.record()
        self.engine.load_from_file(path)
        self.run_steps()
        self.assertEqual(self.record(), expected)

    def test_repeated_save_and_load_from_file(self):
        path = self.temp_path()
        for _ in range(2):
            self.run_steps()
            self.engine.snapshot().dump(path)
            self.run_steps()
            expected = self.record()
            for _ in range(2):
                self.engine.load_from_file(path)
                self.run_steps()
                self.assertEqual(self.record(), expected)

    def test_load_from_missing_file_raises(self):
        with self.assertRaises(Exception):
            self.engine.load_from_file(self.temp_path("nope.json"))

    def test_load_from_malformed_file_raises(self):
        path = self.temp_path("bad.json")
        with open(path, "w") as f:
            f.write("not valid json")
        with self.assertRaises(Exception):
            self.engine.load_from_file(path)


class TestCrossThreadParity(unittest.TestCase):
    period = 60

    def setUp(self):
        _skip_if_missing()

    def _run(self, thread_num):
        eng = cityflow.Engine(config_file=str(CONFIG_FILE), thread_num=thread_num)
        for _ in range(self.period):
            eng.next_step()
        return eng.get_lane_vehicle_count(), eng.get_average_travel_time()

    def test_parity(self):
        baseline = self._run(1)
        for n in (2, 4, 8):
            with self.subTest(threads=n):
                self.assertEqual(baseline, self._run(n))


if __name__ == "__main__":
    unittest.main(verbosity=2)
