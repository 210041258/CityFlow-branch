"""pytest suite for signal_characterization.py (v3.712238)."""

from __future__ import annotations

import json
import sys
from argparse import Namespace
from math import isclose

import pytest

import signal_characterization as sc
from signal_characterization import (
    DEMO_DATASET_VERSION,
    DEMO_OBSERVATIONS,
    RenderFlags,
    SignalCharacterization,
    __version__,
    _build_demo_instance,
    _collect_payload,
    _demo_dataset,
    _is_demo_dataset,
    _is_demo_observation,
    _render_dataset_listing,
    _render_text,
    main,
)

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #

@pytest.fixture()
def empty() -> SignalCharacterization:
    return SignalCharacterization(num_intersections=10)


@pytest.fixture()
def demo() -> SignalCharacterization:
    return _build_demo_instance(10)


@pytest.fixture()
def single() -> SignalCharacterization:
    obj = SignalCharacterization(num_intersections=5)
    obj.record_signal_state("A", 0, 30, 10, 20)
    return obj


# --------------------------------------------------------------------------- #
# __init__
# --------------------------------------------------------------------------- #

class TestInit:
    def test_default_cap(self):
        assert SignalCharacterization().num_intersections == 10

    def test_custom_cap(self):
        assert SignalCharacterization(7).num_intersections == 7

    def test_initial_state_empty(self, empty):
        assert len(empty) == 0
        assert empty.phase_changes == 0
        assert empty.signal_history == {}
        assert empty.phase_duration_history == {}
        assert empty.get_metrics()["signal_total_phase_records"] == 0

    def test_rejects_bool(self):
        with pytest.raises(TypeError, match="num_intersections"):
            SignalCharacterization(True)  # type: ignore[arg-type]

    def test_rejects_float(self):
        with pytest.raises(TypeError, match="num_intersections"):
            SignalCharacterization(10.0)  # type: ignore[arg-type]

    def test_rejects_string(self):
        with pytest.raises(TypeError, match="num_intersections"):
            SignalCharacterization("10")  # type: ignore[arg-type]

    def test_rejects_zero(self):
        with pytest.raises(ValueError, match="at least 1"):
            SignalCharacterization(0)

    def test_rejects_negative(self):
        with pytest.raises(ValueError, match="at least 1"):
            SignalCharacterization(-1)


# --------------------------------------------------------------------------- #
# record_signal_state
# --------------------------------------------------------------------------- #

class TestRecordSignalState:
    def test_records_one_entry(self, empty):
        empty.record_signal_state("X", 0, 30.0, 5, 7)
        assert len(empty.signal_history["X"]) == 1
        rec = empty.signal_history["X"][0]
        assert rec["phase"] == 0
        assert rec["duration"] == 30.0
        assert rec["vehicles_ns"] == 5
        assert rec["vehicles_ew"] == 7

    def test_no_phase_change_on_repeat(self, empty):
        empty.record_signal_state("X", 0, 10, 0, 0)
        empty.record_signal_state("X", 0, 10, 0, 0)
        assert empty.phase_changes == 0

    def test_phase_change_counted(self, empty):
        empty.record_signal_state("X", 0, 10, 0, 0)
        empty.record_signal_state("X", 1, 10, 0, 0)
        empty.record_signal_state("X", 0, 10, 0, 0)
        assert empty.phase_changes == 2

    def test_phase_change_tracked_per_intersection(self, empty):
        empty.record_signal_state("A", 0, 10, 0, 0)
        empty.record_signal_state("A", 1, 10, 0, 0)  # A: 1 change
        empty.record_signal_state("B", 0, 10, 0, 0)  # B: 0 changes
        empty.record_signal_state("B", 1, 10, 0, 0)  # B: 1 change
        empty.record_signal_state("B", 2, 10, 0, 0)  # B: 2 changes
        assert empty.phase_changes == 3
        assert empty._changes_per_intersection == {"A": 1, "B": 2}

    def test_running_average_matches_sum(self, empty):
        for d in (10.0, 20.0, 30.0, 40.0):
            empty.record_signal_state("X", 0, d, 0, 0)
        assert isclose(empty.get_average_duration("X"), 25.0)

    def test_running_min_max(self, empty):
        for d in (5.0, 1.0, 9.0, 3.0):
            empty.record_signal_state("X", 0, d, 0, 0)
        assert empty._min_duration["X"] == 1.0
        assert empty._max_duration["X"] == 9.0

    def test_total_records(self, empty):
        empty.record_signal_state("A", 0, 1, 0, 0)
        empty.record_signal_state("B", 0, 1, 0, 0)
        empty.record_signal_state("A", 0, 1, 0, 0)
        assert empty.get_metrics()["signal_total_phase_records"] == 3

    def test_cap_exceeded(self):
        obj = SignalCharacterization(num_intersections=2)
        obj.record_signal_state("A", 0, 1, 0, 0)
        obj.record_signal_state("B", 0, 1, 0, 0)
        with pytest.raises(ValueError, match="cannot track more than 2"):
            obj.record_signal_state("C", 0, 1, 0, 0)

    def test_existing_intersection_allowed_at_cap(self):
        obj = SignalCharacterization(num_intersections=1)
        obj.record_signal_state("A", 0, 1, 0, 0)
        obj.record_signal_state("A", 1, 2, 0, 0)  # still allowed
        assert len(obj) == 1

    @pytest.mark.parametrize(
        "bad_id", [None, "", 123, [], (), object()]
    )
    def test_rejects_bad_identifier(self, empty, bad_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.record_signal_state(bad_id, 0, 1, 0, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_phase", [-1, True, 1.0, None, "0"])
    def test_rejects_bad_phase(self, empty, bad_phase):
        with pytest.raises(ValueError, match="phase_index"):
            empty.record_signal_state("X", bad_phase, 1, 0, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_dur", [-1.0, float("nan"), float("inf"), True, None, "1"])
    def test_rejects_bad_duration(self, empty, bad_dur):
        with pytest.raises((TypeError, ValueError), match="duration"):
            empty.record_signal_state("X", 0, bad_dur, 0, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_ns", [-1, True, 1.0, None, "1"])
    def test_rejects_bad_ns(self, empty, bad_ns):
        with pytest.raises(ValueError, match="vehicle_count_ns"):
            empty.record_signal_state("X", 0, 1, bad_ns, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_ew", [-1, True, 1.0, None, "1"])
    def test_rejects_bad_ew(self, empty, bad_ew):
        with pytest.raises(ValueError, match="vehicle_count_ew"):
            empty.record_signal_state("X", 0, 1, 0, bad_ew)  # type: ignore[arg-type]

    def test_integer_duration_preserved_in_history(self, empty):
        empty.record_signal_state("X", 0, 30, 0, 0)
        assert empty.signal_history["X"][0]["duration"] == 30
        assert isinstance(empty.signal_history["X"][0]["duration"], int)


# --------------------------------------------------------------------------- #
# remove_intersection
# --------------------------------------------------------------------------- #

class TestRemoveIntersection:
    def test_removes_all_state(self, demo):
        before_records = demo.get_metrics()["signal_total_phase_records"]
        before_changes = demo.phase_changes
        demo.remove_intersection("int_0")
        assert "int_0" not in demo
        assert "int_0" not in demo.signal_history
        assert "int_0" not in demo.phase_duration_history
        assert "int_0" not in demo._average_durations
        assert "int_0" not in demo._min_duration
        assert "int_0" not in demo._max_duration
        assert "int_0" not in demo._changes_per_intersection
        assert demo.get_metrics()["signal_total_phase_records"] == before_records - 4
        assert demo.phase_changes == before_changes - 1

    def test_unknown_raises_keyerror(self, empty):
        with pytest.raises(KeyError):
            empty.remove_intersection("ghost")

    def test_bad_identifier_raises(self, empty):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.remove_intersection("")

    def test_invariants_hold_after_removal(self, demo):
        demo.remove_intersection("int_1")
        demo._check_invariants()


# --------------------------------------------------------------------------- #
# reset
# --------------------------------------------------------------------------- #

class TestReset:
    def test_clears_all_state(self, demo):
        demo.reset()
        assert len(demo) == 0
        assert demo.phase_changes == 0
        assert demo.get_metrics() == {
            "signal_total_phase_records": 0,
            "signal_total_phase_changes": 0,
            "signal_intersections_tracked": 0,
            "signal_avg_phases_per_intersection": 0.0,
        }
        demo._check_invariants()

    def test_preserves_cap(self, demo):
        demo.reset()
        assert demo.num_intersections == 10


# --------------------------------------------------------------------------- #
# get_observation_space
# --------------------------------------------------------------------------- #

class TestGetObservationSpace:
    def test_empty_unknown_returns_six_zero_keys(self, empty):
        obs = empty.get_observation_space("ghost")
        assert set(obs) == {
            "phase", "duration", "queue_ratio",
            "avg_duration", "vehicles_ns", "vehicles_ew",
        }
        assert all(v == 0 for v in obs.values())

    def test_populated_shape_matches_empty(self, single):
        obs = single.get_observation_space("A")
        assert set(obs) == set(single.get_observation_space("ghost"))

    def test_populated_values(self, single):
        obs = single.get_observation_space("A")
        assert obs["phase"] == 0
        assert obs["duration"] == 30
        assert obs["vehicles_ns"] == 10
        assert obs["vehicles_ew"] == 20
        assert isclose(obs["queue_ratio"], 10 / 30)
        assert obs["avg_duration"] == 30.0

    def test_queue_ratio_zero_vehicles(self, empty):
        empty.record_signal_state("X", 0, 10, 0, 0)
        assert empty.get_observation_space("X")["queue_ratio"] == 0

    def test_rejects_bad_identifier(self, empty):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.get_observation_space("")


# --------------------------------------------------------------------------- #
# get_metrics
# --------------------------------------------------------------------------- #

class TestGetMetrics:
    def test_empty(self, empty):
        assert empty.get_metrics() == {
            "signal_total_phase_records": 0,
            "signal_total_phase_changes": 0,
            "signal_intersections_tracked": 0,
            "signal_avg_phases_per_intersection": 0.0,
        }

    def test_demo_values(self, demo):
        m = demo.get_metrics()
        assert m["signal_total_phase_records"] == 10
        assert m["signal_total_phase_changes"] == 4
        assert m["signal_intersections_tracked"] == 4
        assert m["signal_avg_phases_per_intersection"] == 2.5

    def test_no_rescan(self, demo, monkeypatch):
        """Metrics must not iterate over signal_history."""
        calls = {"n": 0}
        real_items = demo.signal_history.items
        monkeypatch.setattr(demo.signal_history, "items", lambda: (_ for _ in ()).throw(
            AssertionError("iterated history")
        ))
        demo.get_metrics()  # must not raise


# --------------------------------------------------------------------------- #
# get_duration_stats
# --------------------------------------------------------------------------- #

class TestGetDurationStats:
    def test_untracked_returns_zeros(self, empty):
        assert empty.get_duration_stats("ghost") == {
            "avg": 0.0, "min": 0.0, "max": 0.0, "count": 0,
        }

    def test_tracked_values(self, demo):
        s = demo.get_duration_stats("int_0")
        assert s["count"] == 4
        assert s["min"] == 25.0
        assert s["max"] == 35.0
        assert isclose(s["avg"], 29.625)

    def test_rejects_bad_identifier(self, empty):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.get_duration_stats("")


# --------------------------------------------------------------------------- #
# Tracked intersections / average helpers
# --------------------------------------------------------------------------- #

class TestTrackedHelpers:
    def test_tracked_intersections_order(self, demo):
        assert demo.tracked_intersections() == (
            "int_0", "int_1", "int_2", "int_3",
        )

    def test_get_average_untracked(self, empty):
        assert empty.get_average_duration("ghost") == 0.0


# --------------------------------------------------------------------------- #
# Serialization
# --------------------------------------------------------------------------- #

class TestSerialization:
    def test_to_dict_keys(self, demo):
        d = demo.to_dict()
        assert set(d) == {
            "version", "num_intersections",
            "signal_history", "phase_duration_history", "phase_changes",
        }
        assert d["version"] == __version__
        assert d["num_intersections"] == 10
        assert d["phase_changes"] == 4

    def test_to_dict_json_serializable(self, demo):
        json.dumps(demo.to_dict())  # must not raise

    def test_to_dict_returns_copies(self, demo):
        d = demo.to_dict()
        d["signal_history"]["int_0"][0]["phase"] = 999
        # Original unchanged
        assert demo.signal_history["int_0"][0]["phase"] == 0

    def test_from_dict_roundtrip_equal(self, demo):
        clone = SignalCharacterization.from_dict(demo.to_dict())
        assert clone == demo
        clone._check_invariants()

    def test_from_dict_recomputes_counters(self, demo):
        payload = demo.to_dict()
        payload["phase_changes"] = 999  # ignored by from_dict
        clone = SignalCharacterization.from_dict(payload)
        assert clone.phase_changes == 4

    def test_from_dict_rejects_non_mapping(self):
        with pytest.raises(TypeError, match="Mapping"):
            SignalCharacterization.from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    def test_from_dict_rejects_missing_cap(self):
        with pytest.raises(ValueError, match="num_intersections"):
            SignalCharacterization.from_dict({})

    def test_from_dict_rejects_bad_signal_history(self):
        with pytest.raises(TypeError, match="signal_history"):
            SignalCharacterization.from_dict(
                {"num_intersections": 5, "signal_history": "nope"}
            )

    def test_from_dict_rejects_bad_records(self):
        with pytest.raises(TypeError, match="must be a list"):
            SignalCharacterization.from_dict(
                {"num_intersections": 5, "signal_history": {"A": "not-a-list"}}
            )


# --------------------------------------------------------------------------- #
# Dunders
# --------------------------------------------------------------------------- #

class TestDunders:
    def test_len(self, demo):
        assert len(demo) == 4

    def test_contains(self, demo):
        assert "int_0" in demo
        assert "ghost" not in demo

    def test_iter_order(self, demo):
        assert list(demo) == ["int_0", "int_1", "int_2", "int_3"]

    def test_eq_same_instance(self, demo):
        assert demo == demo

    def test_eq_equal_content(self, demo):
        assert demo == _build_demo_instance(10)

    def test_eq_different_content(self, demo, single):
        assert demo != single

    def test_eq_non_instance(self, demo):
        assert demo != "string"
        assert demo != 42
        assert demo != None  # noqa: E711

    def test_hash_raises(self, demo):
        with pytest.raises(TypeError, match="unhashable"):
            hash(demo)

    def test_repr_contains_fields(self, demo):
        r = repr(demo)
        assert "SignalCharacterization" in r
        assert "num_intersections=10" in r
        assert "tracked=4" in r
        assert "records=10" in r
        assert "changes=4" in r


# --------------------------------------------------------------------------- #
# Invariants
# --------------------------------------------------------------------------- #

class TestCheckInvariants:
    def test_passes_on_valid(self, demo):
        demo._check_invariants()  # must not raise

    def test_detects_average_drift(self, demo):
        demo._average_durations["int_0"] += 10.0
        with pytest.raises(AssertionError, match="average drift"):
            demo._check_invariants()

    def test_detects_min_drift(self, demo):
        demo._min_duration["int_0"] = 0.0
        with pytest.raises(AssertionError, match="min drift"):
            demo._check_invariants()

    def test_detects_max_drift(self, demo):
        demo._max_duration["int_0"] = 999.0
        with pytest.raises(AssertionError, match="max drift"):
            demo._check_invariants()

    def test_detects_change_count_drift(self, demo):
        demo._changes_per_intersection["int_0"] = 0
        with pytest.raises(AssertionError, match="change-count drift"):
            demo._check_invariants()

    def test_detects_total_record_drift(self, demo):
        demo._total_phase_records += 5
        with pytest.raises(AssertionError, match="record counter drift"):
            demo._check_invariants()

    def test_detects_global_change_drift(self, demo):
        demo.phase_changes += 99
        with pytest.raises(AssertionError, match="phase change counter drift"):
            demo._check_invariants()


# --------------------------------------------------------------------------- #
# Demo helpers
# --------------------------------------------------------------------------- #

class TestDemoHelpers:
    def test_is_demo_observation_accepts_valid(self):
        assert _is_demo_observation(("X", 0, 1.0, 0, 0))
        assert _is_demo_observation(("X", 0, 1, 0, 0))

    @pytest.mark.parametrize(
        "row",
        [
            None, "str", (),
            ("X", 0, 1.0, 0),            # too short
            ("X", 0, 1.0, 0, 0, 0),      # too long
            ("", 0, 1.0, 0, 0),          # empty id
            ("X", -1, 1.0, 0, 0),        # negative phase
            ("X", True, 1.0, 0, 0),      # bool phase
            ("X", 0, -1.0, 0, 0),        # negative duration
            ("X", 0, True, 0, 0),        # bool duration
            ("X", 0, 1.0, -1, 0),        # negative ns
            ("X", 0, 1.0, 0, -1),        # negative ew
        ],
    )
    def test_is_demo_observation_rejects_invalid(self, row):
        assert not _is_demo_observation(row)

    def test_is_demo_dataset_accepts_valid(self):
        assert _is_demo_dataset(DEMO_OBSERVATIONS)

    def test_is_demo_dataset_rejects_non_tuple(self):
        assert not _is_demo_dataset(list(DEMO_OBSERVATIONS))

    def test_is_demo_dataset_rejects_bad_row(self):
        assert not _is_demo_dataset((("X", 0, 1.0, 0, 0), ("bad",)))

    def test_demo_dataset_returns_constant(self):
        assert _demo_dataset() == DEMO_OBSERVATIONS
        assert _demo_dataset() is DEMO_OBSERVATIONS

    def test_demo_dataset_version(self):
        assert DEMO_DATASET_VERSION == 2

    @pytest.mark.parametrize("cap,expected", [
        (1, ("int_0",)),
        (2, ("int_0", "int_1")),
        (3, ("int_0", "int_1", "int_2")),
        (4, ("int_0", "int_1", "int_2", "int_3")),
        (10, ("int_0", "int_1", "int_2", "int_3")),
    ])
    def test_build_demo_instance_cap(self, cap, expected):
        assert _build_demo_instance(cap).tracked_intersections() == expected

    def test_build_demo_instance_invariants(self):
        _build_demo_instance(10)._check_invariants()


# --------------------------------------------------------------------------- #
# Render helpers
# --------------------------------------------------------------------------- #

class TestCollectPayload:
    def test_minimal(self, demo):
        p = _collect_payload(demo, with_stats=False, with_roundtrip=False)
        assert set(p) == {"version", "metrics", "observations", "repr"}

    def test_with_stats(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=False)
        assert "duration_stats" in p
        assert set(p["duration_stats"]) == set(p["observations"])

    def test_with_roundtrip(self, demo):
        p = _collect_payload(demo, with_stats=False, with_roundtrip=True)
        assert p["roundtrip_ok"] is True

    def test_both(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=True)
        assert "duration_stats" in p and p["roundtrip_ok"] is True

    def test_json_serializable(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=True)
        json.dumps(p)


class TestRenderText:
    def test_base_sections(self, demo):
        p = _collect_payload(demo, with_stats=False, with_roundtrip=False)
        text = _render_text(p)
        assert "Signal characterization v" in text
        assert "Signal metrics:" in text
        assert "Current observations:" in text
        assert "repr:" in text
        assert "Duration stats:" not in text
        assert "round-trip equal:" not in text

    def test_stats_section(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=False)
        assert "Duration stats:" in _render_text(p)

    def test_roundtrip_section(self, demo):
        p = _collect_payload(demo, with_stats=False, with_roundtrip=True)
        assert "round-trip equal: True" in _render_text(p)


class TestRenderDatasetListing:
    def test_default(self):
        text = _render_dataset_listing()
        assert f"Demo dataset v{DEMO_DATASET_VERSION}:" in text
        for i in ("int_0", "int_1", "int_2", "int_3"):
            assert i in text

    def test_custom(self):
        text = _render_dataset_listing([("Z", 0, 1.0, 0, 0)])
        assert "Z: phase=0 duration=1.0 ns=0 ew=0" in text


# --------------------------------------------------------------------------- #
# RenderFlags
# --------------------------------------------------------------------------- #

class TestRenderFlags:
    def _ns(self, **kw) -> Namespace:
        defaults = dict(
            training_env=False, json=False,
            stats=False, roundtrip=False, full=False,
        )
        defaults.update(kw)
        return Namespace(**defaults)

    def test_no_args(self):
        f = RenderFlags.from_args(self._ns())
        assert not f.show_text and not f.show_json
        assert not f.with_stats and not f.with_roundtrip

    def test_training_env(self):
        f = RenderFlags.from_args(self._ns(training_env=True))
        assert f.show_text and not f.show_json
        assert not f.with_stats and not f.with_roundtrip

    def test_stats_only(self):
        f = RenderFlags.from_args(self._ns(stats=True))
        assert f.show_text and f.with_stats
        assert not f.with_roundtrip

    def test_full(self):
        f = RenderFlags.from_args(self._ns(full=True))
        assert f.show_text and f.with_stats and f.with_roundtrip

    def test_json(self):
        f = RenderFlags.from_args(self._ns(json=True))
        assert f.show_json and not f.show_text


# --------------------------------------------------------------------------- #
# main() — CLI integration
# --------------------------------------------------------------------------- #

class TestMain:
    def _run(self, monkeypatch, capsys, argv):
        monkeypatch.setattr(sys, "argv", ["prog", *argv])
        main()
        return capsys.readouterr().out

    def test_no_args_prints_help(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, [])
        assert "usage:" in out
        assert "Signal characterization" not in out

    def test_list(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--list"])
        assert f"Demo dataset v{DEMO_DATASET_VERSION}:" in out
        assert "Signal metrics" not in out

    def test_training_env(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--training-env"])
        assert "Signal characterization v" in out
        assert "signal_total_phase_records: 10" in out
        assert "Duration stats:" not in out
        assert "round-trip equal:" not in out

    def test_stats(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--stats"])
        assert "Duration stats:" in out
        assert "round-trip equal:" not in out

    def test_roundtrip(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--roundtrip"])
        assert "round-trip equal: True" in out

    def test_full(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--full"])
        assert "Signal metrics:" in out
        assert "Duration stats:" in out
        assert "round-trip equal: True" in out

    def test_json_minimal(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--json"])
        payload = json.loads(out)
        assert set(payload) == {
            "version", "metrics", "observations", "repr",
        }
        assert payload["version"] == __version__

    def test_json_full(self, monkeypatch, capsys):
        out = self._run(monkeypatch, capsys, ["--json", "--full"])
        payload = json.loads(out)
        assert "duration_stats" in payload
        assert payload["roundtrip_ok"] is True

    def test_num_intersections_cap(self, monkeypatch, capsys):
        out = self._run(
            monkeypatch, capsys, ["--training-env", "--num-intersections", "1"]
        )
        assert "int_0:" in out
        assert "int_1:" not in out


# --------------------------------------------------------------------------- #
# End-to-end sanity
# --------------------------------------------------------------------------- #

class TestEndToEnd:
    def test_metrics_consistent_with_observations(self, demo):
        m = demo.get_metrics()
        assert m["signal_intersections_tracked"] == len(demo)
        assert m["signal_total_phase_changes"] == demo.phase_changes
        assert isclose(
            m["signal_avg_phases_per_intersection"],
            m["signal_total_phase_records"] / m["signal_intersections_tracked"],
        )

    def test_observation_avg_matches_stats(self, demo):
        for i in demo:
            obs = demo.get_observation_space(i)
            stats = demo.get_duration_stats(i)
            assert isclose(obs["avg_duration"], stats["avg"])