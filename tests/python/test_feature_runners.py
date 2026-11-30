"""Feature-level tests for the training runner and the scenario matrix.

Layers of coverage
------------------
* Environment contracts (min green, action shape, truncation, reset).

* Training runner determinism and field mapping.


"""

import contextlib
import importlib.util
import io
import json
import math
import statistics
import string
import sys
import tempfile
import unittest
from pathlib import Path

from cityflow_features.run import build_parser, run_training
from cityflow_features.training_env import TrafficSignalEnv


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
CASE_STUDY_DIRECTORY = REPOSITORY_ROOT / "cases-study"


def _load_module_from_path(name: str, path: Path):
    """Load a Python file from an arbitrary path as a module.

    Registers the module in ``sys.modules`` under ``name`` so internal
    self-imports still resolve, and rolls the registration back if the
    load fails — a broken load cannot poison later imports of the same
    name.
    """
    if not path.is_file():
        raise ImportError(
            f"expected module file at {path!s} "
            f"(run tests from the repository root: {REPOSITORY_ROOT!s})"
        )
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot create import spec for {path!s}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


scenario_matrix = _load_module_from_path(
    "scenario_matrix", CASE_STUDY_DIRECTORY / "scenario_matrix.py",
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _quiet(fn, *args, **kwargs):
    """Call ``fn`` while swallowing stdout (used for noisy runners)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


def _silence_stderr(fn, *args, **kwargs):
    """Call ``fn`` and return ``(result, stderr_text)``."""
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf):
        result = fn(*args, **kwargs)
    return result, buf.getvalue()


def _run_matrix(**overrides):
    """Run a small, deterministic matrix; override anything per test."""
    kwargs = dict(
        controllers=["fixed-time"],
        scenarios=["S1"],
        naturals=["N-clear"],
        demands=["D1"],
        seeds=(1,),
        n_steps=1,
        progress=False,
        workers=1,
    )
    kwargs.update(overrides)
    return scenario_matrix.run_scenario_matrix(**kwargs)


def _constant_runner(_case, _n_steps):
    """Module-level callable so it pickles across process boundaries."""
    return {"travel_time_s": 1.0}


# ---------------------------------------------------------------------------
# Environment contracts
# ---------------------------------------------------------------------------

class TrafficSignalEnvTests(unittest.TestCase):
    """Env-level contracts: minimum green, action shape, truncation."""

    def _fresh(self, **overrides):
        kwargs = dict(
            num_intersections=1, max_steps=10, min_green_steps=0, seed=1,
        )
        kwargs.update(overrides)
        env = TrafficSignalEnv(**kwargs)
        env.reset()
        return env

    def test_min_green_two_delays_phase_change(self):
        env = self._fresh(min_green_steps=2, max_steps=5)
        for _ in range(2):
            _, _, _, _, info = env.step([1])
            self.assertEqual(info["per_intersection"]["int_0"]["phase"], 0)
            self.assertEqual(info["phase_changes"], 0)
        _, _, _, _, info = env.step([1])
        self.assertEqual(info["per_intersection"]["int_0"]["phase"], 1)
        self.assertEqual(info["phase_changes"], 1)

    def test_min_green_zero_allows_immediate_change(self):
        env = self._fresh(min_green_steps=0)
        _, _, _, _, info = env.step([1])
        self.assertEqual(info["per_intersection"]["int_0"]["phase"], 1)

    def test_min_green_one_delays_exactly_one_step(self):
        env = self._fresh(min_green_steps=1)
        _, _, _, _, info = env.step([1])
        self.assertEqual(info["per_intersection"]["int_0"]["phase"], 0)
        _, _, _, _, info = env.step([1])
        self.assertEqual(info["per_intersection"]["int_0"]["phase"], 1)

    def test_step_rejects_wrong_action_count(self):
        env = self._fresh(num_intersections=2)
        with self.assertRaisesRegex(ValueError, "action length 1"):
            env.step([0])

    def test_episode_truncates_at_step_limit(self):
        env = self._fresh(max_steps=2)
        _, _, terminated, truncated, _ = env.step([0])
        self.assertFalse(terminated)
        self.assertFalse(truncated)
        _, _, terminated, truncated, info = env.step([0])
        self.assertFalse(terminated)
        self.assertTrue(truncated)
        self.assertEqual(info["step"], 2)

    def test_reset_clears_step_counter(self):
        env = self._fresh()
        env.step([0])
        env.step([0])
        env.reset()
        _, _, _, _, info = env.step([0])
        self.assertEqual(info["step"], 1)

    def test_per_intersection_keys_match_intersection_count(self):
        env = self._fresh(num_intersections=3)
        _, _, _, _, info = env.step([0, 0, 0])
        self.assertEqual(set(info["per_intersection"].keys()),
                         {"int_0", "int_1", "int_2"})

    def test_step_info_reports_step_index(self):
        env = self._fresh(max_steps=5)
        for expected in range(1, 4):
            _, _, _, _, info = env.step([0])
            self.assertEqual(info["step"], expected)


# ---------------------------------------------------------------------------
# Training runner
# ---------------------------------------------------------------------------

class TrainingRunnerTests(unittest.TestCase):
    """``run_training`` returns the same per-episode summary across runs."""

    _ARGS = [
        "--training-env",
        "--simulator", "mock",
        "--num-intersections", "2",
        "--steps", "2",
        "--episodes", "1",
        "--policy", "hold",
        "--seed", "7",
    ]

    def _run(self, extra_args=None):
        argv = list(self._ARGS)
        if extra_args:
            argv.extend(extra_args)
        args = build_parser().parse_args(argv)
        return _quiet(run_training, args)

    def test_returns_episode_summary(self):
        results = self._run()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["steps"], 2)
        self.assertEqual(results[0]["seed"], 7)
        self.assertEqual(results[0]["tracked_intersections"], 2)

    def test_one_result_per_episode(self):
        results = self._run(["--episodes", "3", "--steps", "1",
                             "--num-intersections", "1"])
        self.assertEqual(len(results), 3)

    def test_deterministic_for_fixed_seed(self):
        first = self._run()
        second = self._run()
        self.assertEqual(len(first), len(second))
        for a, b in zip(first, second):
            self.assertEqual(a["steps"], b["steps"])
            self.assertEqual(a["seed"], b["seed"])
            self.assertEqual(a["tracked_intersections"],
                             b["tracked_intersections"])

    def test_hold_policy_produces_results(self):
        results = self._run(["--policy", "hold"])
        self.assertTrue(results)
        self.assertIn("steps", results[0])

    def test_tracked_intersections_equals_num_intersections(self):
        results = self._run(["--num-intersections", "3",
                             "--steps", "1", "--episodes", "1"])
        self.assertEqual(results[0]["tracked_intersections"], 3)

    def test_steps_field_matches_requested(self):
        results = self._run(["--steps", "3", "--episodes", "1"])
        self.assertEqual(results[0]["steps"], 3)


# ---------------------------------------------------------------------------
# Case builder
# ---------------------------------------------------------------------------

class ScenarioMatrixBuilderTests(unittest.TestCase):
    """``build_cases`` — foundation every other runner path relies on."""

    def test_expands_cartesian_product(self):
        cases = scenario_matrix.build_cases(
            controllers=["a", "b"], scenarios=["S1"],
            naturals=["N"], demands=["D"], seeds=(1, 2),
        )
        self.assertEqual(len(cases), 4)
        self.assertEqual(
            {c["case_id"] for c in cases},
            {"a|S1|N|D|s1", "a|S1|N|D|s2",
             "b|S1|N|D|s1", "b|S1|N|D|s2"},
        )

    def test_every_case_carries_full_layer_set(self):
        cases = scenario_matrix.build_cases(
            controllers=["a"], scenarios=["S1"],
            naturals=["N"], demands=["D"], seeds=(1,),
        )
        self.assertEqual(set(cases[0]["layers"].keys()),
                         set(scenario_matrix.LAYER_ORDER))

    def test_empty_axis_yields_no_cases(self):
        for empty_axis in (
            dict(controllers=[], scenarios=["S1"], naturals=["N"],
                 demands=["D"], seeds=(1,)),
            dict(controllers=["a"], scenarios=[], naturals=["N"],
                 demands=["D"], seeds=(1,)),
            dict(controllers=["a"], scenarios=["S1"], naturals=["N"],
                 demands=["D"], seeds=()),
        ):
            with self.subTest(empty_axis=empty_axis):
                self.assertEqual(scenario_matrix.build_cases(**empty_axis), [])

    def test_case_id_matches_expected_format(self):
        cases = scenario_matrix.build_cases(
            controllers=["rl"], scenarios=["S2"],
            naturals=["N-rain"], demands=["D2"], seeds=(42,),
        )
        self.assertEqual(cases[0]["case_id"], "rl|S2|N-rain|D2|s42")
        for part, expected in zip(cases[0]["case_id"].split("|"),
                                  ["rl", "S2", "N-rain", "D2", "s42"]):
            self.assertEqual(part, expected)

    def test_layer_order_matches_documented_schema(self):
        self.assertEqual(
            scenario_matrix.LAYER_ORDER,
            ("controller", "scenario", "natural", "demand", "seed"),
        )
        self.assertEqual(
            scenario_matrix.GROUP_LAYERS,
            ("controller", "scenario", "natural", "demand"),
        )


# ---------------------------------------------------------------------------
# Aggregation — one cached 12-case matrix shared by 17 tests
# ---------------------------------------------------------------------------

class ScenarioMatrixAggregationTests(unittest.TestCase):
    """A single 12-case run feeds every aggregation contract check."""

    _CONTROLLERS = ("fixed-time", "rl")
    _SCENARIOS = ("S1", "S2")
    _SEEDS = (1, 2, 3)

    @classmethod
    def setUpClass(cls):
        cls.rows = _run_matrix(
            controllers=list(cls._CONTROLLERS),
            scenarios=list(cls._SCENARIOS),
            seeds=cls._SEEDS,
        )

    # -- shape --------------------------------------------------------

    def test_one_row_per_controller_scenario(self):
        self.assertEqual(len(self.rows),
                         len(self._CONTROLLERS) * len(self._SCENARIOS))

    def test_every_row_carries_all_layer_fields(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                for layer in scenario_matrix.GROUP_LAYERS:
                    self.assertIn(layer, row)
                    self.assertIsInstance(row[layer], str)

    def test_every_row_reports_seed_aggregation(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                self.assertEqual(row["n_seeds"], len(self._SEEDS))
                self.assertEqual(row["n_ok"], len(self._SEEDS))
                self.assertEqual(row["n_failed"], 0)

    def test_values_length_equals_n_ok(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                self.assertEqual(len(row["travel_time_s_values"]),
                                 row["n_ok"])

    def test_aggregates_expose_mean_sd_ci95(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                for stat in ("mean", "sd", "ci95"):
                    key = f"travel_time_s_{stat}"
                    self.assertIn(key, row)
                    self.assertIsInstance(row[key], float)

    def test_means_are_floats(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                self.assertIsInstance(row["travel_time_s_mean"], float)

    def test_multiseed_sd_and_ci95_are_positive(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                self.assertGreater(row["travel_time_s_sd"], 0.0)
                self.assertGreater(row["travel_time_s_ci95"], 0.0)

    # -- numeric formulas ---------------------------------------------

    def test_sd_formula_matches_sample_stdev(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                expected = statistics.stdev(row["travel_time_s_values"])
                self.assertAlmostEqual(row["travel_time_s_sd"],
                                       expected, places=9)

    def test_ci95_formula_for_three_values(self):
        for row in self.rows:
            with self.subTest(controller=row["controller"]):
                values = row["travel_time_s_values"]
                expected = (1.96 * statistics.stdev(values)
                            / math.sqrt(len(values)))
                self.assertAlmostEqual(row["travel_time_s_ci95"],
                                       expected, places=9)

    def test_sd_zero_with_one_value(self):
        rows = _run_matrix(seeds=(7,))
        self.assertEqual(rows[0]["travel_time_s_sd"], 0.0)

    def test_ci95_zero_with_one_value(self):
        rows = _run_matrix(seeds=(7,))
        self.assertEqual(rows[0]["travel_time_s_ci95"], 0.0)

    # -- determinism --------------------------------------------------

    def test_order_stable_across_runs(self):
        again = _run_matrix(
            controllers=list(self._CONTROLLERS),
            scenarios=list(self._SCENARIOS),
            seeds=self._SEEDS,
        )
        self.assertEqual([r["controller"] for r in self.rows],
                         [r["controller"] for r in again])
        self.assertEqual([r["scenario"] for r in self.rows],
                         [r["scenario"] for r in again])
        for a, b in zip(self.rows, again):
            self.assertAlmostEqual(a["travel_time_s_mean"],
                                   b["travel_time_s_mean"], places=9)

    def test_parallel_workers_match_sequential(self):
        par = _run_matrix(
            controllers=list(self._CONTROLLERS),
            scenarios=list(self._SCENARIOS),
            seeds=self._SEEDS,
            workers=4,
        )
        self.assertEqual(len(self.rows), len(par))
        keys = ("controller", "scenario", "n_seeds", "n_ok", "n_failed")
        for s, p in zip(self.rows, par):
            self.assertEqual({k: s[k] for k in keys},
                             {k: p[k] for k in keys})
            for stat in ("mean", "sd", "ci95"):
                self.assertAlmostEqual(s[f"travel_time_s_{stat}"],
                                       p[f"travel_time_s_{stat}"], places=9)

    # -- pivots -------------------------------------------------------

    def test_aggregate_by_controller_collapses_scenarios(self):
        pivoted = scenario_matrix.aggregate_by_layer(self.rows, "controller")
        self.assertEqual({r["controller"] for r in pivoted},
                         set(self._CONTROLLERS))
        for r in pivoted:
            self.assertEqual(r["n"], len(self._SCENARIOS))
            for stat in ("mean", "sd", "ci95"):
                self.assertIn(stat, r)

    def test_aggregate_by_each_non_seed_layer(self):
        for layer in scenario_matrix.GROUP_LAYERS:
            with self.subTest(layer=layer):
                pivoted = scenario_matrix.aggregate_by_layer(self.rows, layer)
                self.assertTrue(pivoted)
                self.assertTrue(all(layer in r for r in pivoted))

    def test_aggregate_rejects_seed_axis(self):
        with self.assertRaises(ValueError):
            scenario_matrix.aggregate_by_layer(self.rows, "seed")

    def test_aggregate_rejects_unknown_metric(self):
        with self.assertRaises(KeyError):
            scenario_matrix.aggregate_by_layer(
                self.rows, "controller", metric="no_such_metric",
            )


# ---------------------------------------------------------------------------
# Plain study log
# ---------------------------------------------------------------------------

class ScenarioMatrixStudyLogTests(unittest.TestCase):
    """Plain-JSONL study log: shape, append, and file-error paths."""

    _SEEDS = (1, 2, 3)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log_path = Path(self._tmp.name) / "study.jsonl"
        self.rows = _run_matrix(
            seeds=self._SEEDS, study_log=self.log_path,
        )

    def test_log_file_created(self):
        self.assertTrue(self.log_path.exists())
        self.assertGreater(self.log_path.stat().st_size, 0)

    def test_one_record_per_case(self):
        records = scenario_matrix.read_study_log(self.log_path)
        self.assertEqual(len(records), len(self._SEEDS))
        self.assertEqual({r["layers"]["seed"] for r in records},
                         set(self._SEEDS))

    def test_every_record_well_formed(self):
        for record in scenario_matrix.read_study_log(self.log_path):
            with self.subTest(seed=record["layers"]["seed"]):
                for key in ("status", "layers", "metrics",
                            "case_id", "elapsed_s", "attempts"):
                    self.assertIn(key, record)
                self.assertEqual(record["status"], "ok")

    def test_attempts_is_one_on_success(self):
        for record in scenario_matrix.read_study_log(self.log_path):
            self.assertEqual(record["attempts"], 1)

    def test_summary_matches_runner_aggregate(self):
        summary = scenario_matrix.summarize_study_log(
            self.log_path, metric="travel_time_s",
        )
        self.assertEqual(len(summary), 1)
        self.assertEqual(summary[0]["n"], len(self._SEEDS))
        self.assertAlmostEqual(summary[0]["mean"],
                               self.rows[0]["travel_time_s_mean"], places=9)
        self.assertAlmostEqual(summary[0]["sd"],
                               self.rows[0]["travel_time_s_sd"], places=9)

    def test_log_append_semantics(self):
        before = len(self.log_path.read_text().strip().splitlines())
        _run_matrix(seeds=self._SEEDS, study_log=self.log_path)
        after = len(self.log_path.read_text().strip().splitlines())
        self.assertEqual(after, before + len(self._SEEDS))

    def test_read_empty_file_returns_empty_list(self):
        empty = Path(self._tmp.name) / "empty.jsonl"
        empty.write_text("")
        self.assertEqual(scenario_matrix.read_study_log(empty), [])

    def test_read_missing_file_raises(self):
        with self.assertRaises(FileNotFoundError):
            scenario_matrix.read_study_log(self._tmp.name + "/nope.jsonl")


# ---------------------------------------------------------------------------
# Encrypted study log
# ---------------------------------------------------------------------------

class ScenarioMatrixEncryptionTests(unittest.TestCase):
    """XOR/SHA-256 stream cipher over study-log lines.

    Covers the named regression (``ensure_ascii`` / non-UTF-8 encode) plus
    the byte-level primitives that compose with ``TripRewardCalculator``.
    """

    _KEY = "s3cret"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.log_path = Path(self._tmp.name) / "study.jsonl"

    def _make_log(self, **overrides):
        kwargs = dict(study_log=self.log_path, encrypt_key=self._KEY)
        kwargs.update(overrides)
        return _run_matrix(**kwargs)

    # -- round-trip and on-disk shape ---------------------------------

    def test_plain_read_fails_loudly(self):
        self._make_log()
        with self.assertRaises(json.JSONDecodeError):
            scenario_matrix.read_study_log(self.log_path)

    def test_correct_key_round_trips(self):
        self._make_log()
        records = scenario_matrix.read_study_log(
            self.log_path, decrypt_key=self._KEY,
        )
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["layers"]["controller"], "fixed-time")
        self.assertEqual(records[0]["layers"]["seed"], 1)

    def test_wrong_key_fails_to_decode(self):
        self._make_log()
        with self.assertRaises((UnicodeDecodeError, json.JSONDecodeError)):
            scenario_matrix.read_study_log(
                self.log_path, decrypt_key="not-the-key",
            )

    def test_encrypted_differs_from_plaintext(self):
        self._make_log()
        raw = self.log_path.read_text()
        self.assertNotIn("fixed-time", raw)
        self.assertNotIn("controller", raw)

    def test_encrypted_is_urlsafe_base64(self):
        self._make_log()
        raw = self.log_path.read_text().strip()
        allowed = set(string.ascii_letters + string.digits + "-_=")
        self.assertTrue(set(raw).issubset(allowed),
                        f"unexpected chars: {set(raw) - allowed}")

    def test_multiple_records_round_trip(self):
        self._make_log(seeds=(1, 2, 3))
        records = scenario_matrix.read_study_log(
            self.log_path, decrypt_key=self._KEY,
        )
        self.assertEqual(len(records), 3)
        self.assertEqual({r["layers"]["seed"] for r in records}, {1, 2, 3})

    def test_deterministic_encryption_for_same_key(self):
        self.assertEqual(
            scenario_matrix.encrypt_line("hello", self._KEY),
            scenario_matrix.encrypt_line("hello", self._KEY),
        )

    def test_unicode_round_trip(self):
        # Guards both ``ensure_ascii=True`` dropping back into json.dumps
        # and ``str.encode`` / ``str.decode`` omitting "utf-8".
        self._make_log(controllers=["控制器"])
        records = scenario_matrix.read_study_log(
            self.log_path, decrypt_key=self._KEY,
        )
        self.assertEqual(records[0]["layers"]["controller"], "控制器")

    # -- primitives (encrypt_line / decrypt_line) ---------------------

    def test_encrypt_line_empty_string_roundtrip(self):
        token = scenario_matrix.encrypt_line("", self._KEY)
        self.assertEqual(token, "")
        self.assertEqual(scenario_matrix.decrypt_line(token, self._KEY), "")

    def test_encrypt_line_long_payload_roundtrip(self):
        payload = "x" * 100_000
        token = scenario_matrix.encrypt_line(payload, self._KEY)
        self.assertEqual(scenario_matrix.decrypt_line(token, self._KEY),
                         payload)

    def test_encrypt_line_special_chars_in_key(self):
        key = "key with spaces / slashes / ünïcödé"
        payload = '{"name":"北京","n":1}'
        token = scenario_matrix.encrypt_line(payload, key)
        self.assertEqual(scenario_matrix.decrypt_line(token, key), payload)

    def test_different_keys_produce_different_ciphertext(self):
        payload = "hello"
        a = scenario_matrix.encrypt_line(payload, "key-a")
        b = scenario_matrix.encrypt_line(payload, "key-b")
        self.assertNotEqual(a, b)

    def test_decrypt_invalid_base64_raises(self):
        # '!' is not in the urlsafe alphabet and has no valid padding.
        with self.assertRaises((ValueError, UnicodeDecodeError)):
            scenario_matrix.decrypt_line("!!!!", self._KEY)

    def test_empty_key_disables_encryption_at_log_level(self):
        # ``_StudyLog`` treats falsy keys as "no encryption"; explicitly
        # lock that behaviour so a refactor to ``if encrypt_key is not None``
        # doesn't silently start encrypting with an empty password.
        self._make_log(encrypt_key="")
        records = scenario_matrix.read_study_log(self.log_path)
        self.assertEqual(records[0]["layers"]["controller"], "fixed-time")


# ---------------------------------------------------------------------------
# Error isolation
# ---------------------------------------------------------------------------

class ScenarioMatrixErrorIsolationTests(unittest.TestCase):
    """A failing seed cannot sink the study; failing runners are handled.

    Two deliberate behaviour choices are locked here:
      * ``runner`` returning a falsy value (``None`` / ``[]`` / ``""``) is
        **not** an error — it becomes ``metrics={}`` and the case counts
        as ``n_ok`` but contributes no metrics. Silent, but predictable.
      * ``BaseException`` (``KeyboardInterrupt`` / ``SystemExit``) is **not**
        caught. Only ``Exception`` is retried, so Ctrl-C still works.
    """

    def test_failed_seed_excluded_from_aggregate(self):
        def flaky(case, _n_steps):
            if case["layers"]["seed"] == 2:
                raise RuntimeError("boom")
            return {"travel_time_s": 10.0}

        rows = _run_matrix(seeds=(1, 2, 3), runner=flaky)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["n_seeds"], 3)
        self.assertEqual(row["n_ok"], 2)
        self.assertEqual(row["n_failed"], 1)
        self.assertAlmostEqual(row["travel_time_s_mean"], 10.0)

    def test_retries_recover_transient_failure(self):
        counter = {"n": 0}

        def once_failing(_case, _n_steps):
            counter["n"] += 1
            if counter["n"] == 1:
                raise RuntimeError("transient")
            return {"travel_time_s": 5.0}

        rows = _run_matrix(seeds=(1,), runner=once_failing, retries=1)
        self.assertEqual(rows[0]["n_failed"], 0)
        self.assertEqual(rows[0]["n_ok"], 1)
        self.assertAlmostEqual(rows[0]["travel_time_s_mean"], 5.0)

    def test_all_failures_report_n_ok_zero(self):
        def always_fails(_case, _n_steps):
            raise RuntimeError("permanent")

        rows = _run_matrix(seeds=(1, 2), runner=always_fails)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_ok"], 0)
        self.assertEqual(rows[0]["n_failed"], 2)

    # -- runner return-value contracts -------------------------------

    def test_runner_returning_none_is_empty_metrics(self):
        # Documents current behaviour: ``metrics = runner(...) or {}`` means
        # a None return counts as success but contributes no metrics.
        rows = _run_matrix(seeds=(1, 2), runner=lambda c, n: None)  # noqa: E731
        self.assertEqual(rows[0]["n_ok"], 2)
        self.assertNotIn("travel_time_s_values", rows[0])

    def test_runner_returning_none_does_not_crash_aggregation(self):
        # Regression: ``{name for m in ok for name in m["metrics"]}``
        # must not iterate a None; the ``or {}`` guard is what saves us.
        rows = _run_matrix(seeds=(1,), runner=lambda c, n: None)  # noqa: E731
        self.assertEqual(len(rows), 1)
        self.assertIsNotNone(rows[0]["controller"])

    def test_runner_returning_non_numeric_metric_fails_aggregation(self):
        # A bad runner surfaces as a loud failure at aggregation time,
        # not as silently wrong statistics.
        def bad_runner(_case, _n_steps):
            return {"travel_time_s": "not a number"}

        with self.assertRaises((ValueError, TypeError)):
            _run_matrix(seeds=(1,), runner=bad_runner)

    # -- exception hierarchy ----------------------------------------

    def test_keyboardinterrupt_propagates(self):
        # ``except Exception`` intentionally does NOT catch Ctrl-C.
        def interrupted(_case, _n_steps):
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            _run_matrix(seeds=(1,), runner=interrupted)

    def test_systemexit_propagates(self):
        # Same reasoning: ``sys.exit()`` inside a runner aborts the study
        # rather than being recorded as a per-case failure.
        def exiting(_case, _n_steps):
            raise SystemExit(2)

        with self.assertRaises(SystemExit):
            _run_matrix(seeds=(1,), runner=exiting)

    # -- retry semantics --------------------------------------------

    def test_retries_zero_single_attempt(self):
        attempts = {"n": 0}

        def count(_case, _n_steps):
            attempts["n"] += 1
            raise RuntimeError("x")

        _run_matrix(seeds=(1,), runner=count, retries=0)
        self.assertEqual(attempts["n"], 1)

    def test_retries_two_three_attempts(self):
        attempts = {"n": 0}

        def count(_case, _n_steps):
            attempts["n"] += 1
            raise RuntimeError("x")

        _run_matrix(seeds=(1,), runner=count, retries=2)
        self.assertEqual(attempts["n"], 3)


# ---------------------------------------------------------------------------
# Non-picklable runner fallback
# ---------------------------------------------------------------------------

class ScenarioMatrixFallbackTests(unittest.TestCase):
    """``workers>1`` degrades gracefully when the runner can't be pickled."""

    def test_lambda_runner_triggers_fallback(self):
        lambda_runner = lambda case, n_steps: {"travel_time_s": 1.0}  # noqa: E731
        rows, stderr = _silence_stderr(
            _run_matrix, seeds=(1, 2), workers=4, runner=lambda_runner,
        )
        self.assertIn("falling back to workers=1", stderr)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["n_ok"], 2)
        self.assertEqual(rows[0]["n_failed"], 0)

    def test_picklable_runner_no_fallback_warning(self):
        rows, stderr = _silence_stderr(
            _run_matrix, seeds=(1, 2), workers=2, runner=_constant_runner,
        )
        self.assertNotIn("falling back", stderr)
        self.assertEqual(rows[0]["n_ok"], 2)

    def test_nested_function_triggers_fallback(self):
        def outer():
            def inner(_case, _n_steps):
                return {"travel_time_s": 2.0}
            return inner

        _, stderr = _silence_stderr(
            _run_matrix, seeds=(1,), workers=4, runner=outer(),
        )
        self.assertIn("falling back", stderr)

    def test_bound_method_of_local_class_triggers_fallback(self):
        class LocalRunner:
            def __call__(self, _case, _n_steps):
                return {"travel_time_s": 3.0}

        _, stderr = _silence_stderr(
            _run_matrix, seeds=(1,), workers=4, runner=LocalRunner(),
        )
        self.assertIn("falling back", stderr)

    def test_fallback_still_produces_correct_results(self):
        # The fallback path must produce identical aggregates to the
        # picklable-runner path.
        lambda_runner = lambda case, n: {"travel_time_s": 7.0}  # noqa: E731

        def picklable_like(case, n):
            return {"travel_time_s": 7.0}

        rows_fallback, _ = _silence_stderr(
            _run_matrix, seeds=(1, 2), workers=4, runner=lambda_runner,
        )
        rows_pickleable, _ = _silence_stderr(
            _run_matrix, seeds=(1, 2), workers=4, runner=picklable_like,
        )
        self.assertAlmostEqual(
            rows_fallback[0]["travel_time_s_mean"],
            rows_pickleable[0]["travel_time_s_mean"],
            places=9,
        )

    def test_workers_one_never_warns_even_with_lambda(self):
        _, stderr = _silence_stderr(
            _run_matrix,
            seeds=(1,),
            workers=1,
            runner=lambda c, n: {"travel_time_s": 1.0},  # noqa: E731
        )
        self.assertNotIn("falling back", stderr)


# ---------------------------------------------------------------------------
# Study log — null / empty / void states
# ---------------------------------------------------------------------------

class ScenarioMatrixStudyLogNullTests(unittest.TestCase):
    """Null-safe study-log behaviour: empty files, blank lines, missing
    or ``None`` fields, malformed bytes.

    Design intent is to make the failure modes *loud*: missing structural
    fields raise ``KeyError`` / ``TypeError`` rather than silently
    producing wrong statistics. Behavioural contracts locked here:

      * Empty / blank-only files → ``[]``.
      * Records without ``"status"`` are silently skipped by
        ``summarize_study_log`` (treated as non-``"ok"``).
      * Records with ``status != "ok"`` are silently skipped.
      * Records with missing / ``None`` ``layers`` or ``metrics`` raise.
    """

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.dir = Path(self._tmp.name)

    def _write(self, name: str, text: str) -> Path:
        path = self.dir / name
        path.write_text(text, encoding="utf-8")
        return path

    def _write_record(self, name: str, record: dict) -> Path:
        return self._write(name, json.dumps(record) + "\n")

    def _valid_record(self, **overrides):
        record = {
            "case_id": "fixed-time|S1|N-clear|D1|s1",
            "layers": {
                "controller": "fixed-time", "scenario": "S1",
                "natural": "N-clear", "demand": "D1", "seed": 1,
            },
            "status": "ok",
            "attempts": 1,
            "error": None,
            "metrics": {"travel_time_s": 42.0},
            "elapsed_s": 0.001,
        }
        record.update(overrides)
        return record

    # -- file-level emptiness --------------------------------------

    def test_empty_file_returns_empty(self):
        path = self._write("empty.jsonl", "")
        self.assertEqual(scenario_matrix.read_study_log(path), [])

    def test_whitespace_only_file_returns_empty(self):
        path = self._write("ws.jsonl", "   \n\t\n\n")
        self.assertEqual(scenario_matrix.read_study_log(path), [])

    def test_trailing_blank_lines_ignored(self):
        path = self._write(
            "trail.jsonl",
            json.dumps(self._valid_record()) + "\n\n\n",
        )
        self.assertEqual(len(scenario_matrix.read_study_log(path)), 1)

    def test_missing_file_raises_filenotfound(self):
        with self.assertRaises(FileNotFoundError):
            scenario_matrix.read_study_log(self.dir / "nope.jsonl")

    def test_summarize_empty_log_returns_empty(self):
        path = self._write("empty.jsonl", "")
        self.assertEqual(
            scenario_matrix.summarize_study_log(path, metric="travel_time_s"),
            [],
        )

    def test_encrypted_empty_file_returns_empty(self):
        path = self._write("empty.jsonl", "")
        self.assertEqual(
            scenario_matrix.read_study_log(path, decrypt_key="any"),
            [],
        )

    # -- record-level nulls ----------------------------------------

    def test_summarize_skips_records_without_status(self):
        # No ``"status"`` key -> treated as not-"ok" and dropped silently.
        record = self._valid_record()
        del record["status"]
        path = self._write_record("nostatus.jsonl", record)
        self.assertEqual(scenario_matrix.summarize_study_log(path), [])

    def test_summarize_skips_non_ok_status(self):
        path = self._write_record(
            "err.jsonl", self._valid_record(status="error", metrics={}),
        )
        self.assertEqual(scenario_matrix.summarize_study_log(path), [])

    def test_summarize_raises_on_missing_layers(self):
        record = self._valid_record()
        del record["layers"]
        path = self._write_record("nolayers.jsonl", record)
        with self.assertRaises(KeyError):
            scenario_matrix.summarize_study_log(path)

    def test_summarize_raises_on_null_layers(self):
        path = self._write_record(
            "nulllayers.jsonl", self._valid_record(layers=None),
        )
        with self.assertRaises((TypeError, KeyError)):
            scenario_matrix.summarize_study_log(path)

    def test_summarize_raises_on_missing_metrics(self):
        record = self._valid_record()
        del record["metrics"]
        path = self._write_record("nometrics.jsonl", record)
        with self.assertRaises(KeyError):
            scenario_matrix.summarize_study_log(path)

    def test_summarize_raises_on_missing_metric_key(self):
        path = self._write_record(
            "wrongmetric.jsonl",
            self._valid_record(metrics={"other_metric": 1.0}),
        )
        with self.assertRaises(KeyError):
            scenario_matrix.summarize_study_log(path, metric="travel_time_s")

    # -- malformed bytes -------------------------------------------

    def test_read_log_raises_on_malformed_json(self):
        path = self._write("bad.jsonl", "this is not json\n")
        with self.assertRaises(json.JSONDecodeError):
            scenario_matrix.read_study_log(path)

    def test_read_log_raises_on_non_utf8_bytes(self):
        path = self.dir / "binary.jsonl"
        path.write_bytes(b"\xff\xfe\x00\x00")   # invalid UTF-8 sequence
        with self.assertRaises(UnicodeDecodeError):
            scenario_matrix.read_study_log(path)


if __name__ == "__main__":
    unittest.main(verbosity=2)