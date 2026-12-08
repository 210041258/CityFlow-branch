"""pytest suite for signal_characterization.py (v31.78)."""

from __future__ import annotations

import json
import runpy
import sys
from argparse import Namespace
from math import isclose

import pytest
from hypothesis import given, strategies as st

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
# Hypothesis strategies (module-level so they are reused across properties)
# --------------------------------------------------------------------------- #

_ids   = st.text(min_size=1, max_size=8).filter(str.strip)
_phase = st.integers(min_value=0, max_value=3)
_dur   = st.floats(min_value=0.0, max_value=1e6,
                   allow_nan=False, allow_infinity=False)
_cnt   = st.integers(min_value=0, max_value=10**6)


@given(id_=_ids, phase=_phase, dur=_dur, ns=_cnt, ew=_cnt)
@pytest.mark.property
def test_record_roundtrip_is_identity(id_, phase, dur, ns, ew):
    obj = SignalCharacterization(10)
    obj.record_signal_state(id_, phase, dur, ns, ew)
    clone = SignalCharacterization.from_dict(obj.to_dict())
    assert clone == obj
    clone._check_invariants()


@given(rows=st.lists(
    st.tuples(_ids, _phase, _dur, _cnt, _cnt),
    min_size=1, max_size=20,
    unique_by=lambda t: t[0],
))
@pytest.mark.property
def test_metrics_scale_with_records(rows):
    obj = SignalCharacterization(20)
    for id_, p, d, ns, ew in rows:
        obj.record_signal_state(id_, p, d, ns, ew)
    m = obj.get_metrics()
    assert m["signal_total_phase_records"] == len(rows)
    obj._check_invariants()


# --------------------------------------------------------------------------- #
# __init__
# --------------------------------------------------------------------------- #

class TestInit:
    def test_default_cap(self):
        assert SignalCharacterization().num_intersections == 10

    def test_custom_cap(self):
        assert SignalCharacterization(7).num_intersections == 7

    @pytest.mark.parametrize(
        "huge_cap",
        [
            10**6,
            34361 * 10**6,
            5934361 * 10**6,
            10**9,
            7823 * 10**9,
            97823 * 10**9,
        ],
    )
    def test_huge_custom_cap(self, huge_cap):
        obj = SignalCharacterization(huge_cap)
        assert obj.num_intersections == huge_cap
        obj.record_signal_state("A", 0, 30, 5, 7)
        assert len(obj) == 1
        obj._check_invariants()

    @pytest.mark.parametrize(
        "huge_cap",
        [
            10**6,
            34361 * 10**6,
            5934361 * 10**6,
            10**9,
            7823 * 10**9,
            97823 * 10**9,
        ],
    )
    def test_huge_custom_cap_metrics_and_serialization(self, huge_cap):
        obj = SignalCharacterization(huge_cap)
        obj.record_signal_state("intersection_1", 2, 45.5, 100, 25)

        metrics = obj.get_metrics()
        assert metrics["signal_intersections_tracked"] == 1
        assert metrics["signal_total_phase_records"] == 1

        clone = SignalCharacterization.from_dict(obj.to_dict())
        assert clone.num_intersections == huge_cap
        assert clone == obj
        clone._check_invariants()

    def test_custom_cap_21(self):
        obj = SignalCharacterization(23000000091)
        assert obj.num_intersections == 23000000091
        obj.record_signal_state("int_13000000011", 0, 30, 5, 7)
        assert len(obj) == 1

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
        "bad_id", [None, "", "   ", "\t", 123, [], (), object()]
    )
    def test_rejects_bad_identifier(self, empty, bad_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.record_signal_state(bad_id, 0, 1, 0, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_phase", [-1, True, 1.0, None, "0"])
    def test_rejects_bad_phase(self, empty, bad_phase):
        with pytest.raises(ValueError, match="phase_index"):
            empty.record_signal_state("X", bad_phase, 1, 0, 0)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_dur", [-1.0, float("nan"), float("inf"), True, None, "1"]
    )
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

    def test_remove_last_remaining(self):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", 0, 10, 0, 0)
        obj.remove_intersection("A")
        assert len(obj) == 0
        assert obj.phase_changes == 0
        assert obj._total_phase_records == 0
        obj._check_invariants()

    def test_remove_then_reuse_cap(self):
        obj = SignalCharacterization(2)
        obj.record_signal_state("A", 0, 10, 0, 0)
        obj.record_signal_state("B", 0, 10, 0, 0)
        obj.remove_intersection("A")
        obj.record_signal_state("C", 0, 10, 0, 0)  # must succeed at cap
        assert set(obj.tracked_intersections()) == {"B", "C"}
        obj._check_invariants()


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

    def test_can_reuse_after_reset(self, demo):
        demo.reset()
        demo.record_signal_state("new", 2, 7.5, 4, 1)
        assert len(demo) == 1
        assert demo.get_metrics()["signal_total_phase_records"] == 1
        assert demo.get_duration_stats("new")["avg"] == 7.5
        demo._check_invariants()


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

    def test_observation_space_ghost_does_not_touch_history(self, empty):
        before = {k: list(v) for k, v in empty.signal_history.items()}
        empty.get_observation_space("ghost")
        assert empty.signal_history == before

    def test_observation_space_zero_avg_duration_fallback(self, empty):
        """Force the ``avg_duration`` zero fallback in ``get_observation_space``.

        ``avg_duration`` is served from the ``_average_durations`` running
        cache (NOT from ``phase_duration_history``).  Manually zeroing the
        cache entry exercises the defensive fallback branch.
        """
        empty.record_signal_state("A", 0, 10, 1, 2)
        empty._average_durations["A"] = 0.0
        obs = empty.get_observation_space("A")
        assert obs["avg_duration"] == 0.0
        # Intentionally do NOT call _check_invariants here — cache is
        # deliberately out of sync to exercise the fallback path.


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
        """Metrics must be O(1) — no iteration over signal_history.

        ``dict.items`` lives on the type and cannot be monkey-patched on an
        instance, so replace the whole attribute with a subclass whose
        iteration surface explodes.  ``len()`` stays intact because
        ``signal_intersections_tracked = len(signal_history)``.
        """
        class _NoIterDict(dict):
            def _boom(self, *_args, **_kwargs):
                raise AssertionError("get_metrics iterated signal_history")

            def items(self):
                self._boom()

            def keys(self):
                self._boom()

            def values(self):
                self._boom()

            def __iter__(self):
                self._boom()

        monkeypatch.setattr(
            demo, "signal_history", _NoIterDict(demo.signal_history)
        )

        m = demo.get_metrics()  # must not raise

        assert m["signal_total_phase_records"] == 10
        assert m["signal_total_phase_changes"] == 4
        assert m["signal_intersections_tracked"] == 4
        assert m["signal_avg_phases_per_intersection"] == 2.5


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
        assert demo.signal_history["int_0"][0]["phase"] == 0

    def test_to_dict_mutating_nested_record_does_not_affect_original(self, demo):
        d = demo.to_dict()
        d["signal_history"]["int_0"].append({"phase": 99})
        assert len(demo.signal_history["int_0"]) == 4

    def test_to_dict_mutating_duration_history_does_not_affect_original(self, demo):
        d = demo.to_dict()
        d["phase_duration_history"]["int_0"].append(999.0)
        assert len(demo.phase_duration_history["int_0"]) == 4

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

    @pytest.mark.parametrize(
        "record",
        [
            {},
            {"phase": 0, "duration": 1.0, "vehicles_ns": 0},
            {"phase": 0, "duration": 1.0, "vehicles_ew": 0},
        ],
    )
    def test_from_dict_rejects_missing_record_fields(self, record):
        with pytest.raises((KeyError, TypeError, ValueError)):
            SignalCharacterization.from_dict({
                "num_intersections": 5,
                "signal_history": {"A": [record]},
            })

    def test_from_dict_rejects_too_many_intersections(self):
        payload = {
            "num_intersections": 1,
            "signal_history": {
                "A": [{"phase": 0, "duration": 1.0, "vehicles_ns": 0, "vehicles_ew": 0}],
                "B": [{"phase": 0, "duration": 1.0, "vehicles_ns": 0, "vehicles_ew": 0}],
            },
        }
        with pytest.raises(ValueError, match="cannot track more than 1"):
            SignalCharacterization.from_dict(payload)


# --------------------------------------------------------------------------- #
# Extra from_dict reconstruction branches (coverage)
# --------------------------------------------------------------------------- #

class TestFromDictReconstructionBranches:
    def test_rebuilds_running_stats_from_records(self):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [
                    {"phase": 0, "duration": 10.0, "vehicles_ns": 1, "vehicles_ew": 2},
                    {"phase": 1, "duration": 20.0, "vehicles_ns": 3, "vehicles_ew": 4},
                    {"phase": 0, "duration": 30.0, "vehicles_ns": 0, "vehicles_ew": 0},
                ]
            },
            "phase_duration_history": {"A": [10.0, 20.0, 30.0]},
            "phase_changes": 2,
        }
        obj = SignalCharacterization.from_dict(payload)
        assert obj._average_durations["A"] == 20.0
        assert obj._min_duration["A"] == 10.0
        assert obj._max_duration["A"] == 30.0
        assert obj._changes_per_intersection["A"] == 2
        assert obj._total_phase_records == 3
        obj._check_invariants()

    def test_handles_missing_phase_duration_history(self):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [{"phase": 0, "duration": 5.0, "vehicles_ns": 0, "vehicles_ew": 0}]
            },
        }
        obj = SignalCharacterization.from_dict(payload)
        assert obj.phase_duration_history["A"] == [5.0]
        obj._check_invariants()

    def test_handles_empty_records_list(self):
        payload = {
            "num_intersections": 5,
            "signal_history": {"A": []},
        }
        obj = SignalCharacterization.from_dict(payload)
        assert obj._average_durations.get("A", 0.0) == 0.0
        assert obj._min_duration.get("A", 0.0) == 0.0
        obj._check_invariants()

    def test_rejects_unknown_phase_kind(self):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [{"phase": "X", "duration": 5.0,
                       "vehicles_ns": 0, "vehicles_ew": 0}]
            },
        }
        with pytest.raises((TypeError, ValueError)):
            SignalCharacterization.from_dict(payload)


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

    def test_passes_with_explicit_empty_intersection_history(self, empty):
        empty.signal_history["empty"] = []
        empty.phase_duration_history["empty"] = []
        empty._check_invariants()

    def test_passes_with_mixed_empty_and_populated_histories(self, empty):
        empty.signal_history["empty"] = []
        empty.phase_duration_history["empty"] = []
        empty.record_signal_state("populated", 0, 1.0, 1, 1)
        empty._check_invariants()

    def test_detects_duration_history_length_drift(self, demo):
        demo.phase_duration_history["int_0"].pop()
        with pytest.raises(AssertionError, match="duration history mismatch"):
            demo._check_invariants()

    def test_detects_missing_phase_change_cache_entry(self, demo):
        demo._changes_per_intersection.pop("int_0")
        with pytest.raises(AssertionError, match="change-count drift"):
            demo._check_invariants()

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
# Internal recomputation (coverage)
# --------------------------------------------------------------------------- #

class TestInternalRecomputation:
    """Force the recompute loops inside ``record_signal_state``."""

    def test_first_record_seeds_all_caches(self, empty):
        """First record initialises min/max/avg/duration_history.

        Note: ``_changes_per_intersection`` only gets an entry when an
        actual phase transition occurs, so we assert absence here.
        """
        empty.record_signal_state("A", 0, 12.5, 3, 4)
        assert empty._average_durations["A"] == 12.5
        assert empty._min_duration["A"] == 12.5
        assert empty._max_duration["A"] == 12.5
        assert "A" not in empty._changes_per_intersection
        assert empty.phase_duration_history["A"] == [12.5]
        assert empty._total_phase_records == 1
        empty._check_invariants()

    def test_running_average_after_removal_then_readd(self, empty):
        empty.record_signal_state("A", 0, 10, 0, 0)
        empty.record_signal_state("A", 1, 20, 0, 0)
        empty.remove_intersection("A")
        empty.record_signal_state("A", 0, 5, 0, 0)
        assert empty._average_durations["A"] == 5.0
        assert empty._min_duration["A"] == 5.0
        assert empty._max_duration["A"] == 5.0
        empty._check_invariants()

    def test_phase_duration_history_length_matches_records(self, demo):
        for i in demo:
            assert len(demo.phase_duration_history[i]) == len(demo.signal_history[i])


# --------------------------------------------------------------------------- #
# Boundary values
# --------------------------------------------------------------------------- #

class TestBoundaryValues:
    def test_zero_duration_accepted(self, empty):
        empty.record_signal_state("A", 0, 0, 0, 0)
        assert empty._average_durations["A"] == 0.0
        assert empty._min_duration["A"] == 0.0
        empty._check_invariants()

    def test_huge_duration_accepted(self, empty):
        big = 1e308
        empty.record_signal_state("A", 0, big, 0, 0)
        assert empty._max_duration["A"] == big

    def test_huge_vehicle_counts(self, empty):
        empty.record_signal_state("A", 0, 10, 10**15, 10**15)
        obs = empty.get_observation_space("A")
        assert obs["vehicles_ns"] == 10**15
        assert obs["queue_ratio"] > 0

    def test_negative_zero_phase(self, empty):
        empty.record_signal_state("A", -0, 10, 0, 0)  # -0 == 0, allowed
        assert empty.phase_changes == 0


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
        assert not _is_demo_dataset([("X", 0, 1.0, 0, 0)])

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
        assert p.get("roundtrip_ok") is True

    def test_both(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=True)
        assert "duration_stats" in p and p.get("roundtrip_ok") is True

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

    def test_stats_and_roundtrip_together(self, demo):
        p = _collect_payload(demo, with_stats=True, with_roundtrip=True)
        text = _render_text(p)
        assert "Signal metrics:" in text
        assert "Duration stats:" in text
        assert "round-trip equal: True" in text
        assert text.index("Duration stats:") < text.index("round-trip equal:")

    def test_empty_payload_minimal_keys_only(self):
        text = _render_text({
            "version": "test", "metrics": {}, "observations": {}, "repr": "<x>",
        })  # type: ignore[arg-type]
        assert "Duration stats:" not in text
        assert "round-trip equal:" not in text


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

def _ns(**kw) -> Namespace:
    defaults = dict(
        training_env=False, json=False,
        stats=False, roundtrip=False, full=False,
    )
    defaults.update(kw)
    return Namespace(**defaults)


class TestRenderFlags:
    def test_no_args(self):
        f = RenderFlags.from_args(_ns())
        assert not f.show_text and not f.show_json
        assert not f.with_stats and not f.with_roundtrip

    def test_training_env(self):
        f = RenderFlags.from_args(_ns(training_env=True))
        assert f.show_text and not f.show_json
        assert not f.with_stats and not f.with_roundtrip

    def test_stats_only(self):
        f = RenderFlags.from_args(_ns(stats=True))
        assert f.show_text and f.with_stats
        assert not f.with_roundtrip

    def test_full(self):
        f = RenderFlags.from_args(_ns(full=True))
        assert f.show_text and f.with_stats and f.with_roundtrip

    def test_json(self):
        f = RenderFlags.from_args(_ns(json=True))
        assert f.show_json and not f.show_text


class TestRenderFlagsExhaustive:
    """Exhaustively verify the flag-derivation rules for every combination.

    Real semantics (verified against ``TestRenderFlags``):
        show_text       = training_env or stats or roundtrip or full
        show_json       = json
        with_stats      = stats or full
        with_roundtrip  = roundtrip or full
    """

    @pytest.mark.parametrize("full", [False, True])
    @pytest.mark.parametrize("roundtrip", [False, True])
    @pytest.mark.parametrize("stats", [False, True])
    @pytest.mark.parametrize("json_", [False, True])
    @pytest.mark.parametrize("training_env", [False, True])
    def test_all_combinations_produce_valid_flags(
        self, training_env, json_, stats, roundtrip, full
    ):
        f = RenderFlags.from_args(_ns(
            training_env=training_env, json=json_,
            stats=stats, roundtrip=roundtrip, full=full,
        ))

        expected_show_text = training_env or stats or roundtrip or full
        expected_show_json = json_
        expected_with_stats = stats or full
        expected_with_roundtrip = roundtrip or full

        assert f.show_text is expected_show_text
        assert f.show_json is expected_show_json
        assert f.with_stats is expected_with_stats
        assert f.with_roundtrip is expected_with_roundtrip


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

    @pytest.mark.parametrize("invalid_cap", ["0", "-1", "not-an-int"])
    def test_rejects_invalid_num_intersections(
        self, monkeypatch, capsys, invalid_cap
    ):
        with pytest.raises((SystemExit, ValueError)):
            self._run(
                monkeypatch,
                capsys,
                ["--training-env", "--num-intersections", invalid_cap],
            )

    def test_json_takes_precedence_over_text(self, monkeypatch, capsys):
        out = self._run(
            monkeypatch,
            capsys,
            ["--training-env", "--stats", "--json"],
        )
        payload = json.loads(out)
        assert "duration_stats" in payload
        assert "Signal metrics:" not in out

    def test_module_entrypoint_list_mode(self, monkeypatch, capsys):
        monkeypatch.setattr(sys, "argv", ["signal_characterization.py", "--list"])
        runpy.run_module("signal_characterization", run_name="__main__")
        out = capsys.readouterr().out
        assert f"Demo dataset v{DEMO_DATASET_VERSION}:" in out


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


# --------------------------------------------------------------------------- #
# Expanded validation matrices
# --------------------------------------------------------------------------- #

class TestIdentifierValidationMatrix:
    @pytest.mark.parametrize("intersection_id", [
        "", " ", "\t", "\n", "\r", "\r\n", "\v", "\f",
        "\u00a0", "\u2003", "  A  ".strip() if False else "   ",
    ])
    def test_rejects_blank_identifiers_in_record(self, empty, intersection_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.record_signal_state(intersection_id, 0, 1, 0, 0)

    @pytest.mark.parametrize("intersection_id", [
        "", " ", "\t", "\n", "\r", "\u2007", "\u202f",
    ])
    def test_rejects_blank_identifiers_in_observation(self, empty, intersection_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.get_observation_space(intersection_id)

    @pytest.mark.parametrize("intersection_id", [
        "", " ", "\t", "\n", "\r", "\u2007", "\u202f",
    ])
    def test_rejects_blank_identifiers_in_duration_stats(self, empty, intersection_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.get_duration_stats(intersection_id)

    @pytest.mark.parametrize("intersection_id", [
        "", " ", "\t", "\n", "\r", "\u2007", "\u202f",
    ])
    def test_rejects_blank_identifiers_in_remove(self, empty, intersection_id):
        with pytest.raises(ValueError, match="intersection_id"):
            empty.remove_intersection(intersection_id)

    @pytest.mark.parametrize("intersection_id", [
        "A", "A1", "intersection-1", "intersection_1",
        "left/southbound", "区域1", "I\u0307",
    ])
    def test_accepts_nonempty_identifiers(self, empty, intersection_id):
        empty.record_signal_state(intersection_id, 0, 1, 0, 0)
        assert intersection_id in empty


class TestPhaseValidationMatrix:
    @pytest.mark.parametrize("phase", list(range(-10, 0)))
    def test_rejects_negative_phase(self, empty, phase):
        with pytest.raises(ValueError, match="phase_index"):
            empty.record_signal_state("A", phase, 1, 0, 0)

    @pytest.mark.parametrize("phase", [True, False, 1.0, 0.0, 1.5, "0", "1", None])
    def test_rejects_non_integer_phase(self, empty, phase):
        with pytest.raises(ValueError, match="phase_index"):
            empty.record_signal_state("A", phase, 1, 0, 0)

    @pytest.mark.parametrize("phase", list(range(0, 16)))
    def test_accepts_supported_phase_range(self, empty, phase):
        empty.record_signal_state("A", phase, 1, 0, 0)
        assert empty.get_observation_space("A")["phase"] == phase


class TestDurationValidationMatrix:
    @pytest.mark.parametrize("duration", [
        -1, -0.001, -1.0, -1e308,
        float("-inf"), float("inf"), float("nan"),
    ])
    def test_rejects_invalid_negative_or_nonfinite_duration(self, empty, duration):
        with pytest.raises((TypeError, ValueError), match="duration"):
            empty.record_signal_state("A", 0, duration, 0, 0)

    @pytest.mark.parametrize("duration", [
        True, False, None, "1", "1.0", [], {}, object(),
    ])
    def test_rejects_duration_of_invalid_type(self, empty, duration):
        with pytest.raises((TypeError, ValueError), match="duration"):
            empty.record_signal_state("A", 0, duration, 0, 0)

    @pytest.mark.parametrize("duration", [
        0, 0.0, -0.0, 1, 1.0, 0.125, 1e-300, 1e300,
    ])
    def test_accepts_finite_nonnegative_duration(self, empty, duration):
        empty.record_signal_state("A", 0, duration, 0, 0)
        assert empty.get_duration_stats("A")["count"] == 1
        assert empty.get_duration_stats("A")["avg"] >= 0


class TestVehicleCountValidationMatrix:
    @pytest.mark.parametrize("side", ["ns", "ew"])
    @pytest.mark.parametrize("bad_count", [-1, -10, True, False, 1.0, None, "1", [], {}])
    def test_rejects_invalid_vehicle_count(self, empty, side, bad_count):
        ns = bad_count if side == "ns" else 0
        ew = bad_count if side == "ew" else 0
        field = "vehicle_count_ns" if side == "ns" else "vehicle_count_ew"
        with pytest.raises(ValueError, match=field):
            empty.record_signal_state("A", 0, 1, ns, ew)

    @pytest.mark.parametrize("count", [0, 1, 10, 10**3, 10**12, 10**18])
    def test_accepts_nonnegative_vehicle_counts(self, empty, count):
        empty.record_signal_state("A", 0, 10, count, count)
        obs = empty.get_observation_space("A")
        assert obs["vehicles_ns"] == count
        assert obs["vehicles_ew"] == count
        expected_ratio = 0.5 if count else 0.0
        assert isclose(obs["queue_ratio"], expected_ratio)


# --------------------------------------------------------------------------- #
# Expanded observation behavior
# --------------------------------------------------------------------------- #

class TestObservationMatrix:
    @pytest.mark.parametrize("ns,ew", [
        (0, 0), (0, 1), (1, 0), (1, 1),
        (10, 20), (20, 10), (100, 1), (1, 100),
        (10**12, 10**12), (10**15, 1),
    ])
    def test_queue_ratio_matches_vehicle_totals(self, empty, ns, ew):
        empty.record_signal_state("A", 3, 30, ns, ew)
        obs = empty.get_observation_space("A")
        expected = ns / max(ns + ew, 1)
        assert obs["queue_ratio"] == expected
        assert obs["vehicles_ns"] == ns
        assert obs["vehicles_ew"] == ew

    @pytest.mark.parametrize("duration", [1.0, 10.0, 25.5, 100.0])
    def test_latest_record_is_observation(self, empty, duration):
        empty.record_signal_state("A", 0, 1.0, 1, 2)
        empty.record_signal_state("A", 2, duration, 7, 3)
        obs = empty.get_observation_space("A")
        assert obs["phase"] == 2
        assert obs["duration"] == duration
        assert obs["vehicles_ns"] == 7
        assert obs["vehicles_ew"] == 3

    @pytest.mark.parametrize("intersection_id", [
        "unknown", "int_999", "A ", " A",
    ])
    def test_unknown_observation_is_zeroed(self, empty, intersection_id):
        obs = empty.get_observation_space(intersection_id)
        assert set(obs) == {
            "phase", "duration", "queue_ratio",
            "avg_duration", "vehicles_ns", "vehicles_ew",
        }
        assert all(value == 0 for value in obs.values())

    def test_observation_does_not_mutate_history(self, empty):
        empty.record_signal_state("A", 1, 12.5, 4, 6)
        history = {
            key: [dict(record) for record in records]
            for key, records in empty.signal_history.items()
        }
        empty.get_observation_space("A")
        assert empty.signal_history == history


class TestDurationStatsMatrix:
    @pytest.mark.parametrize("durations", [
        [0.0],
        [1.0],
        [1.0, 1.0],
        [1.0, 2.0],
        [5.0, 10.0, 15.0],
        [100.0, 0.0, 50.0],
        [1e-300, 2e-300, 3e-300],
    ])
    def test_stats_match_source_history(self, empty, durations):
        for duration in durations:
            empty.record_signal_state("A", 0, duration, 0, 0)
        stats = empty.get_duration_stats("A")
        assert stats["count"] == len(durations)
        assert isclose(stats["avg"], sum(durations) / len(durations),
                       rel_tol=1e-9, abs_tol=1e-12)
        assert stats["min"] == min(durations)
        assert stats["max"] == max(durations)

    @pytest.mark.parametrize("intersection_id", [
        "ghost", "int_0", "A", "A ",
    ])
    def test_unknown_stats_are_zeroed(self, empty, intersection_id):
        assert empty.get_duration_stats(intersection_id) == {
            "avg": 0.0, "min": 0.0, "max": 0.0, "count": 0,
        }

    def test_average_helper_matches_duration_stats(self, demo):
        for intersection_id in demo:
            assert isclose(
                demo.get_average_duration(intersection_id),
                demo.get_duration_stats(intersection_id)["avg"],
            )

    def test_untracked_average_is_zero(self, empty):
        assert empty.get_average_duration("") == 0.0


# --------------------------------------------------------------------------- #
# Expanded phase-change behavior
# --------------------------------------------------------------------------- #

class TestPhaseChangeMatrix:
    @pytest.mark.parametrize("phases,expected_changes", [
        ([0], 0),
        ([0, 0], 0),
        ([0, 0, 0], 0),
        ([0, 1], 1),
        ([0, 1, 0], 2),
        ([0, 1, 2, 3], 3),
        ([3, 2, 1, 0], 3),
        ([1, 1, 2, 2, 1], 2),
        ([0, 1, 1, 0, 0, 1], 3),
    ])
    def test_phase_change_count(self, empty, phases, expected_changes):
        for phase in phases:
            empty.record_signal_state("A", phase, 1, 0, 0)
        assert empty.phase_changes == expected_changes
        assert empty._changes_per_intersection.get("A", 0) == expected_changes
        empty._check_invariants()

    @pytest.mark.parametrize("phases_a,phases_b,expected", [
        ([0, 0], [0, 0], 0),
        ([0, 1], [0, 0], 1),
        ([0, 1], [1, 0], 2),
        ([0, 1, 2], [2, 1, 0], 4),
        ([0, 1, 0], [3, 2, 1], 4),
    ])
    def test_phase_changes_are_per_intersection(
        self, empty, phases_a, phases_b, expected
    ):
        for phase in phases_a:
            empty.record_signal_state("A", phase, 1, 0, 0)
        for phase in phases_b:
            empty.record_signal_state("B", phase, 1, 0, 0)
        assert empty.phase_changes == expected
        empty._check_invariants()

    def test_readd_has_fresh_phase_change_counter(self, empty):
        empty.record_signal_state("A", 0, 1, 0, 0)
        empty.record_signal_state("A", 1, 1, 0, 0)
        assert empty.phase_changes == 1
        empty.remove_intersection("A")
        empty.record_signal_state("A", 1, 1, 0, 0)
        assert empty.phase_changes == 0
        assert "A" not in empty._changes_per_intersection
        empty._check_invariants()


# --------------------------------------------------------------------------- #
# Expanded removal, reset, and cap behavior
# --------------------------------------------------------------------------- #

class TestRemovalMatrix:
    @pytest.mark.parametrize("removed_count", [1, 2, 3, 4])
    def test_remove_subsets_preserves_remaining_counters(self, removed_count):
        obj = _build_demo_instance(10)
        all_ids = obj.tracked_intersections()
        removed = all_ids[:removed_count]
        for intersection_id in removed:
            obj.remove_intersection(intersection_id)
        remaining = all_ids[removed_count:]
        assert obj.tracked_intersections() == remaining
        assert obj._total_phase_records == sum(
            len(obj.signal_history[i]) for i in remaining
        )
        obj._check_invariants()

    @pytest.mark.parametrize("intersection_id", ["int_0", "int_1", "int_2", "int_3"])
    def test_remove_one_demo_intersection(self, intersection_id):
        obj = _build_demo_instance(10)
        record_count = len(obj.signal_history[intersection_id])
        change_count = obj._changes_per_intersection.get(intersection_id, 0)
        obj.remove_intersection(intersection_id)
        assert obj._total_phase_records == 10 - record_count
        assert obj.phase_changes == 4 - change_count
        obj._check_invariants()

    @pytest.mark.parametrize("cap", [1, 2, 3, 4, 10])
    def test_removal_frees_demo_cap_slot(self, cap):
        obj = _build_demo_instance(cap)
        if not obj.tracked_intersections():
            pytest.skip("No intersections for this cap")
        first = obj.tracked_intersections()[0]
        obj.remove_intersection(first)
        replacement = "replacement"
        obj.record_signal_state(replacement, 0, 1, 0, 0)
        assert replacement in obj
        obj._check_invariants()

    def test_remove_and_readd_stats_are_recomputed(self, empty):
        empty.record_signal_state("A", 0, 10, 1, 1)
        empty.record_signal_state("A", 1, 30, 2, 2)
        empty.remove_intersection("A")
        empty.record_signal_state("A", 0, 5, 3, 3)
        assert empty.get_duration_stats("A") == {
            "avg": 5.0, "min": 5.0, "max": 5.0, "count": 1,
        }
        empty._check_invariants()

    def test_remove_unknown_from_populated_instance(self, demo):
        with pytest.raises(KeyError, match="ghost"):
            demo.remove_intersection("ghost")

    def test_remove_when_duration_history_key_is_absent(self, empty):
        empty.record_signal_state("A", 0, 1.0, 0, 0)
        del empty.phase_duration_history["A"]
        empty.remove_intersection("A")
        assert "A" not in empty.phase_duration_history
        empty._check_invariants()


class TestResetMatrix:
    @pytest.mark.parametrize("cap", [1, 2, 10, 100])
    def test_reset_preserves_cap_and_accepts_reuse(self, cap):
        obj = SignalCharacterization(cap)
        obj.record_signal_state("A", 0, 10, 1, 1)
        obj.reset()
        assert obj.num_intersections == cap
        assert len(obj) == 0
        obj.record_signal_state("B", 3, 20, 2, 3)
        assert obj.tracked_intersections() == ("B",)
        obj._check_invariants()

    def test_reset_twice_is_idempotent(self, demo):
        demo.reset()
        snapshot = demo.to_dict()
        demo.reset()
        assert demo.to_dict() == snapshot

    def test_reset_clears_private_caches(self, demo):
        demo.reset()
        assert demo._average_durations == {}
        assert demo._min_duration == {}
        assert demo._max_duration == {}
        assert demo._changes_per_intersection == {}
        assert demo._total_phase_records == 0
        assert demo.phase_changes == 0

    def test_reset_empty_instance_is_valid(self, empty):
        empty.reset()
        empty._check_invariants()


class TestIntersectionCapMatrix:
    @pytest.mark.parametrize("cap", [1, 2, 3, 10, 100, 10**4])
    def test_cap_allows_exactly_distinct_intersections(self, cap):
        obj = SignalCharacterization(cap)
        for index in range(cap):
            obj.record_signal_state(f"I{index}", 0, 1, 0, 0)
        assert len(obj) == cap
        obj._check_invariants()

    @pytest.mark.parametrize("cap", [1, 2, 5])
    def test_existing_ids_allowed_past_history_limit(self, cap):
        obj = SignalCharacterization(cap)
        obj.record_signal_state("A", 0, 1, 0, 0)
        for phase in range(100):
            obj.record_signal_state("A", phase % 4, 1, 0, 0)
        assert len(obj) == 1
        obj._check_invariants()

    def test_cap_is_not_bypassed_by_same_id_after_remove(self):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", 0, 1, 0, 0)
        obj.remove_intersection("A")
        obj.record_signal_state("B", 0, 1, 0, 0)
        assert obj.tracked_intersections() == ("B",)


# --------------------------------------------------------------------------- #
# Expanded serialization behavior
# --------------------------------------------------------------------------- #

class TestSerializationMatrix:
    @pytest.mark.parametrize("cap", [1, 2, 10, 100])
    def test_serialization_roundtrip_preserves_cap(self, cap):
        obj = SignalCharacterization(cap)
        obj.record_signal_state("A", 1, 12.5, 3, 7)
        clone = SignalCharacterization.from_dict(obj.to_dict())
        assert clone.num_intersections == cap
        assert clone == obj

    @pytest.mark.parametrize("phase", [0, 1, 2, 10, 10**6])
    def test_serialization_roundtrip_preserves_phase(self, phase):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", phase, 1.25, 4, 6)
        clone = SignalCharacterization.from_dict(obj.to_dict())
        assert clone.get_observation_space("A")["phase"] == phase

    @pytest.mark.parametrize("duration", [0.0, 1.0, 0.125, 1e300])
    def test_serialization_roundtrip_preserves_duration(self, duration):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", 0, duration, 0, 0)
        clone = SignalCharacterization.from_dict(obj.to_dict())
        assert clone.get_duration_stats("A")["avg"] == duration

    def test_serialized_payload_has_stable_key_shapes(self, demo):
        payload = demo.to_dict()
        assert set(payload) == {
            "version", "num_intersections", "signal_history",
            "phase_duration_history", "phase_changes",
        }
        for records in payload["signal_history"].values():
            for record in records:
                assert set(record) == {
                    "phase", "duration", "vehicles_ns", "vehicles_ew",
                }

    def test_serialized_payload_is_deep_copied(self, demo):
        payload = demo.to_dict()
        payload["signal_history"]["int_0"][0]["vehicles_ns"] = 999
        payload["phase_duration_history"]["int_0"][0] = 999
        assert demo.signal_history["int_0"][0]["vehicles_ns"] == 50
        assert demo.phase_duration_history["int_0"][0] == 30.0

    def test_empty_serialization_roundtrip(self, empty):
        clone = SignalCharacterization.from_dict(empty.to_dict())
        assert clone == empty
        clone._check_invariants()

    @pytest.mark.parametrize("bad_data", [
        None, [], (), "text", 1, 1.0, True,
    ])
    def test_rejects_non_mapping_serialized_payload(self, bad_data):
        with pytest.raises(TypeError, match="Mapping"):
            SignalCharacterization.from_dict(bad_data)

    @pytest.mark.parametrize("missing_key", [
        "num_intersections",
    ])
    def test_missing_required_serialized_key(self, missing_key):
        payload = {}
        payload.pop(missing_key, None)
        with pytest.raises(ValueError, match="num_intersections"):
            SignalCharacterization.from_dict(payload)

    @pytest.mark.parametrize("history", [
        None, [], (), "A", 1, 1.0, True,
    ])
    def test_rejects_bad_history_mapping_type(self, history):
        with pytest.raises(TypeError, match="signal_history"):
            SignalCharacterization.from_dict({
                "num_intersections": 5,
                "signal_history": history,
            })

    @pytest.mark.parametrize("records", [
        None, {}, (), "record", 1, 1.0, True,
    ])
    def test_rejects_bad_history_records_type(self, records):
        with pytest.raises(TypeError, match="must be a list"):
            SignalCharacterization.from_dict({
                "num_intersections": 5,
                "signal_history": {"A": records},
            })

    @pytest.mark.parametrize("phase", [
        None, True, False, -1, 1.0, "1", [], {},
    ])
    def test_rejects_bad_serialized_phase(self, phase):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [{
                    "phase": phase,
                    "duration": 1.0,
                    "vehicles_ns": 0,
                    "vehicles_ew": 0,
                }],
            },
        }
        with pytest.raises((TypeError, ValueError)):
            SignalCharacterization.from_dict(payload)

    @pytest.mark.parametrize("duration", [
        None, True, False, -1, "1", float("nan"), float("inf"),
    ])
    def test_rejects_bad_serialized_duration(self, duration):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [{
                    "phase": 0,
                    "duration": duration,
                    "vehicles_ns": 0,
                    "vehicles_ew": 0,
                }],
            },
        }
        with pytest.raises((TypeError, ValueError)):
            SignalCharacterization.from_dict(payload)

    @pytest.mark.parametrize("field", ["vehicles_ns", "vehicles_ew"])
    @pytest.mark.parametrize("bad_count", [-1, True, 1.0, None, "1"])
    def test_rejects_bad_serialized_vehicle_count(self, field, bad_count):
        record = {
            "phase": 0,
            "duration": 1.0,
            "vehicles_ns": 0,
            "vehicles_ew": 0,
        }
        record[field] = bad_count
        payload = {
            "num_intersections": 5,
            "signal_history": {"A": [record]},
        }
        with pytest.raises((TypeError, ValueError)):
            SignalCharacterization.from_dict(payload)


class TestFromDictEdgeCases:
    def test_ignores_phase_changes_payload_value(self):
        payload = _build_demo_instance(10).to_dict()
        payload["phase_changes"] = -999
        clone = SignalCharacterization.from_dict(payload)
        assert clone.phase_changes == 4

    def test_ignores_phase_duration_history_for_reconstruction(self):
        payload = {
            "num_intersections": 5,
            "signal_history": {
                "A": [{
                    "phase": 0,
                    "duration": 8.0,
                    "vehicles_ns": 1,
                    "vehicles_ew": 2,
                }],
            },
            "phase_duration_history": {"A": [999.0]},
        }
        clone = SignalCharacterization.from_dict(payload)
        assert clone.phase_duration_history["A"] == [8.0]
        clone._check_invariants()

    def test_rebuilds_multiple_intersections_in_order(self):
        payload = {
            "num_intersections": 3,
            "signal_history": {
                "C": [{"phase": 2, "duration": 3.0, "vehicles_ns": 0, "vehicles_ew": 1}],
                "A": [{"phase": 0, "duration": 1.0, "vehicles_ns": 1, "vehicles_ew": 0}],
                "B": [{"phase": 1, "duration": 2.0, "vehicles_ns": 1, "vehicles_ew": 1}],
            },
        }
        clone = SignalCharacterization.from_dict(payload)
        assert clone.tracked_intersections() == ("C", "A", "B")


# --------------------------------------------------------------------------- #
# Expanded invariant and corruption checks
# --------------------------------------------------------------------------- #

class TestInvariantMatrix:
    @pytest.mark.parametrize("delta", [-100.0, -1.0, 1.0, 100.0])
    def test_detects_average_corruption(self, demo, delta):
        demo._average_durations["int_0"] += delta
        with pytest.raises(AssertionError, match="average drift"):
            demo._check_invariants()

    @pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, 999.0])
    def test_detects_minimum_corruption(self, demo, value):
        demo._min_duration["int_0"] = value
        with pytest.raises(AssertionError, match="min drift"):
            demo._check_invariants()

    @pytest.mark.parametrize("value", [-1.0, 0.0, 1.0, 999.0])
    def test_detects_maximum_corruption(self, demo, value):
        demo._max_duration["int_0"] = value
        with pytest.raises(AssertionError, match="max drift"):
            demo._check_invariants()

    @pytest.mark.parametrize("delta", [-10, -1, 1, 10])
    def test_detects_record_counter_corruption(self, demo, delta):
        demo._total_phase_records += delta
        with pytest.raises(AssertionError, match="record counter drift"):
            demo._check_invariants()

    @pytest.mark.parametrize("delta", [-10, -1, 1, 10])
    def test_detects_phase_change_counter_corruption(self, demo, delta):
        demo.phase_changes += delta
        with pytest.raises(AssertionError, match="phase change counter drift"):
            demo._check_invariants()

    @pytest.mark.parametrize("intersection_id", ["int_0", "int_1", "int_2", "int_3"])
    def test_detects_per_intersection_change_corruption(self, demo, intersection_id):
        demo._changes_per_intersection[intersection_id] = (
            demo._changes_per_intersection.get(intersection_id, 0) + 100
        )
        with pytest.raises(AssertionError, match="change-count drift"):
            demo._check_invariants()

    def test_detects_extra_duration_history_record(self, demo):
        demo.phase_duration_history["int_0"].append(1.0)
        with pytest.raises(AssertionError, match="duration history mismatch"):
            demo._check_invariants()

    def test_detects_cap_corruption(self):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", 0, 1, 0, 0)
        obj.record_signal_state("B", 0, 1, 0, 0) if False else None
        obj.num_intersections = 0
        with pytest.raises(AssertionError, match="cap exceeded"):
            obj._check_invariants()


# --------------------------------------------------------------------------- #
# Expanded demo and payload behavior
# --------------------------------------------------------------------------- #

class TestDemoObservationMatrix:
    @pytest.mark.parametrize("row", [
        ("X", 0, 0, 0, 0),
        ("X", 0, 1.0, 0, 0),
        ("X", 10**6, 1e300, 10**12, 10**12),
        ("区域", 3, 0.25, 1, 2),
    ])
    def test_accepts_valid_demo_observation_shapes(self, row):
        assert _is_demo_observation(row)

    @pytest.mark.parametrize("row", [
        [], {}, set(), None, "", ("X",), ("X", 0, 1.0, 0, 0, 1),
        (123, 0, 1.0, 0, 0),
        ("", 0, 1.0, 0, 0),
        (" ", 0, 1.0, 0, 0),
        ("X", True, 1.0, 0, 0),
        ("X", -1, 1.0, 0, 0),
        ("X", 0, True, 0, 0),
        ("X", 0, float("nan"), 0, 0),
        ("X", 0, float("inf"), 0, 0),
        ("X", 0, -1.0, 0, 0),
        ("X", 0, 1.0, True, 0),
        ("X", 0, 1.0, -1, 0),
        ("X", 0, 1.0, 0, True),
        ("X", 0, 1.0, 0, -1),
    ])
    def test_rejects_invalid_demo_observation_shapes(self, row):
        assert not _is_demo_observation(row)

    @pytest.mark.parametrize("dataset", [
        [], {}, set(), "text", None,
    ])
    def test_rejects_non_tuple_demo_dataset(self, dataset):
        assert not _is_demo_dataset(dataset)

    def test_accepts_empty_tuple_demo_dataset(self):
        assert _is_demo_dataset(())

    def test_rejects_tuple_containing_invalid_rows(self):
        assert not _is_demo_dataset((("X", 0, 1.0, 0, 0), ("bad",)))


class TestBuildDemoMatrix:
    @pytest.mark.parametrize("cap", [1, 2, 3, 4, 5, 10, 100])
    def test_build_demo_respects_cap(self, cap):
        obj = _build_demo_instance(cap)
        assert len(obj) <= cap
        assert len(obj) == min(cap, 4)
        obj._check_invariants()

    @pytest.mark.parametrize("cap", [1, 2, 3, 4])
    def test_build_demo_populates_first_seen_intersections(self, cap):
        obj = _build_demo_instance(cap)
        assert obj.tracked_intersections() == (
            "int_0", "int_1", "int_2", "int_3",
        )[:cap]

    def test_build_demo_is_fresh_each_time(self):
        first = _build_demo_instance(10)
        second = _build_demo_instance(10)
        assert first == second
        first.reset()
        assert first != second


class TestPayloadMatrix:
    @pytest.mark.parametrize("with_stats", [False, True])
    @pytest.mark.parametrize("with_roundtrip", [False, True])
    def test_collect_payload_key_matrix(self, demo, with_stats, with_roundtrip):
        payload = _collect_payload(
            demo,
            with_stats=with_stats,
            with_roundtrip=with_roundtrip,
        )
        assert ("duration_stats" in payload) is with_stats
        assert ("roundtrip_ok" in payload) is with_roundtrip
        assert set(payload["observations"]) == set(demo.tracked_intersections())

    @pytest.mark.parametrize("with_stats", [False, True])
    @pytest.mark.parametrize("with_roundtrip", [False, True])
    def test_payload_is_json_serializable(
        self, demo, with_stats, with_roundtrip
    ):
        payload = _collect_payload(
            demo,
            with_stats=with_stats,
            with_roundtrip=with_roundtrip,
        )
        json.dumps(payload)

    def test_empty_payload_roundtrip(self, empty):
        payload = _collect_payload(
            empty,
            with_stats=True,
            with_roundtrip=True,
        )
        assert payload["observations"] == {}
        assert payload.get("duration_stats") == {}
        assert payload.get("roundtrip_ok") is True


class TestTextRenderingMatrix:
    @pytest.mark.parametrize("with_stats", [False, True])
    @pytest.mark.parametrize("with_roundtrip", [False, True])
    def test_text_sections_follow_payload(
        self, demo, with_stats, with_roundtrip
    ):
        payload = _collect_payload(
            demo,
            with_stats=with_stats,
            with_roundtrip=with_roundtrip,
        )
        text = _render_text(payload)
        assert ("Duration stats:" in text) is with_stats
        assert ("round-trip equal:" in text) is with_roundtrip
        assert "Signal metrics:" in text
        assert "Current observations:" in text
        assert "repr:" in text

    def test_empty_payload_text_has_no_optional_sections(self):
        text = _render_text({  # type: ignore[arg-type]
            "version": "test",
            "metrics": {},
            "observations": {},
            "repr": "<empty>",
        })
        assert "Duration stats:" not in text
        assert "round-trip equal:" not in text
        assert "repr: <empty>" in text

    def test_dataset_listing_preserves_row_order(self):
        rows = [
            ("Z", 2, 3.0, 4, 5),
            ("A", 1, 2.0, 3, 4),
        ]
        text = _render_dataset_listing(rows)
        assert text.index("Z:") < text.index("A:")


class TestRenderFlagsMatrix:
    @pytest.mark.parametrize("training_env", [False, True])
    @pytest.mark.parametrize("json_", [False, True])
    @pytest.mark.parametrize("stats", [False, True])
    @pytest.mark.parametrize("roundtrip", [False, True])
    @pytest.mark.parametrize("full", [False, True])
    def test_render_flag_cross_product(
        self, training_env, json_, stats, roundtrip, full
    ):
        args = _ns(
            training_env=training_env,
            json=json_,
            stats=stats,
            roundtrip=roundtrip,
            full=full,
        )
        flags = RenderFlags.from_args(args)
        assert flags.show_text == (
            training_env or stats or roundtrip or full
        )
        assert flags.show_json is json_
        assert flags.with_stats == (stats or full)
        assert flags.with_roundtrip == (roundtrip or full)


# --------------------------------------------------------------------------- #
# Sequence properties
# --------------------------------------------------------------------------- #

@given(
    phases=st.lists(_phase, min_size=1, max_size=50),
)
def test_phase_sequence_change_counter_matches_recomputation(phases):
    obj = SignalCharacterization(1)
    for phase in phases:
        obj.record_signal_state("A", phase, 1.0, 0, 0)

    expected = sum(
        left != right
        for left, right in zip(phases, phases[1:])
    )
    assert obj.phase_changes == expected
    assert obj._changes_per_intersection.get("A", 0) == expected
    obj._check_invariants()


@given(
    durations=st.lists(_dur, min_size=1, max_size=50),
)
def test_duration_sequence_stats_match_source(durations):
    obj = SignalCharacterization(1)
    for duration in durations:
        obj.record_signal_state("A", 0, duration, 0, 0)

    stats = obj.get_duration_stats("A")
    assert stats["count"] == len(durations)
    assert stats["min"] == min(durations)
    assert stats["max"] == max(durations)
    assert isclose(stats["avg"], sum(durations) / len(durations),
                   rel_tol=1e-9, abs_tol=1e-9)
    obj._check_invariants()


@given(
    ns=st.lists(_cnt, min_size=1, max_size=50),
    ew=st.lists(_cnt, min_size=1, max_size=50),
)
def test_vehicle_sequence_latest_observation(ns, ew):
    size = min(len(ns), len(ew))
    obj = SignalCharacterization(1)
    for index in range(size):
        obj.record_signal_state("A", index % 4, 10.0, ns[index], ew[index])

    obs = obj.get_observation_space("A")
    assert obs["vehicles_ns"] == ns[size - 1]
    assert obs["vehicles_ew"] == ew[size - 1]
    assert obs["queue_ratio"] == (
        ns[size - 1] / max(ns[size - 1] + ew[size - 1], 1)
    )
    obj._check_invariants()


@given(
    phases=st.lists(_phase, min_size=1, max_size=30),
)
def test_remove_single_sequence_restores_empty_state(phases):
    obj = SignalCharacterization(1)
    for phase in phases:
        obj.record_signal_state("A", phase, 1.0, 0, 0)
    obj.remove_intersection("A")

    assert len(obj) == 0
    assert obj.phase_changes == 0
    assert obj._total_phase_records == 0
    assert obj.get_observation_space("A")["phase"] == 0
    obj._check_invariants()


@given(
    rows=st.lists(
        st.tuples(_phase, _dur, _cnt, _cnt),
        min_size=1,
        max_size=30,
    ),
)
def test_serialization_preserves_arbitrary_valid_sequences(rows):
    obj = SignalCharacterization(1)
    for phase, duration, ns, ew in rows:
        obj.record_signal_state("A", phase, duration, ns, ew)

    clone = SignalCharacterization.from_dict(obj.to_dict())
    assert clone == obj
    clone._check_invariants()


@given(
    rows=st.lists(
        st.tuples(_ids, _phase, _dur, _cnt, _cnt),
        min_size=1,
        max_size=20,
        unique_by=lambda row: row[0],
    ),
)
def test_random_remove_preserves_remaining_invariants(rows):
    obj = SignalCharacterization(len(rows))
    for intersection_id, phase, duration, ns, ew in rows:
        obj.record_signal_state(
            intersection_id, phase, duration, ns, ew
        )

    obj.remove_intersection(rows[0][0])
    obj._check_invariants()


@given(
    cap=st.integers(min_value=1, max_value=50),
    row_count=st.integers(min_value=1, max_value=50),
)
def test_demo_style_record_counts_never_exceed_cap(cap, row_count):
    obj = SignalCharacterization(cap)
    for index in range(min(row_count, cap)):
        obj.record_signal_state(f"I{index}", index % 4, float(index + 1), index, 0)
    assert len(obj) <= cap
    obj._check_invariants()


# --------------------------------------------------------------------------- #
# Exhaustive small-state matrices
# --------------------------------------------------------------------------- #

class TestSmallStateExhaustive:
    @pytest.mark.parametrize("count", range(0, 33))
    def test_intersection_count_metrics_for_small_objects(self, count):
        obj = SignalCharacterization(40)
        for index in range(count):
            obj.record_signal_state(f"I{index}", index % 4, 1.0, index, 0)

        metrics = obj.get_metrics()
        assert metrics["signal_total_phase_records"] == count
        assert metrics["signal_intersections_tracked"] == count
        assert metrics["signal_avg_phases_per_intersection"] == (
            count / count if count else 0.0
        )
        obj._check_invariants()

    @pytest.mark.parametrize("count", range(0, 33))
    def test_reset_after_small_object_sizes(self, count):
        obj = SignalCharacterization(40)
        for index in range(count):
            obj.record_signal_state(f"I{index}", index % 4, 1.0, index, 0)
        obj.reset()
        assert len(obj) == 0
        assert obj.get_metrics()["signal_total_phase_records"] == 0
        assert obj.phase_changes == 0
        obj._check_invariants()

    @pytest.mark.parametrize("cap", range(1, 33))
    def test_small_caps_accept_exact_distinct_count(self, cap):
        obj = SignalCharacterization(cap)
        for index in range(cap):
            obj.record_signal_state(f"I{index}", 0, 1.0, 0, 0)
        assert len(obj) == cap
        obj._check_invariants()

    @pytest.mark.parametrize("phase_count", range(1, 33))
    def test_repeated_phase_records_preserve_last_state(self, phase_count):
        obj = SignalCharacterization(1)
        latest_phase = -1
        for index in range(phase_count):
            latest_phase = index % 4
            obj.record_signal_state("A", latest_phase, float(index + 1), index, 0)
        assert obj.get_observation_space("A")["phase"] == latest_phase
        assert obj.get_duration_stats("A")["count"] == phase_count
        obj._check_invariants()

    @pytest.mark.parametrize("phase_count", range(1, 33))
    def test_large_change_sequence_is_reversible(self, phase_count):
        obj = SignalCharacterization(1)
        for index in range(phase_count):
            obj.record_signal_state("A", index % 4, 1.0, 0, 0)
        expected = sum(
            (index % 4) != ((index - 1) % 4)
            for index in range(1, phase_count)
        )
        assert obj.phase_changes == expected
        obj.remove_intersection("A")
        obj._check_invariants()


# --------------------------------------------------------------------------- #
# Two-dimensional queue-ratio matrix
# --------------------------------------------------------------------------- #

class TestQueueRatioMatrix:
    @pytest.mark.parametrize("ns", [0, 1, 2, 5, 10, 100, 10**6])
    @pytest.mark.parametrize("ew", [0, 1, 2, 5, 10, 100, 10**6])
    def test_queue_ratio_for_small_grid(self, empty, ns, ew):
        empty.record_signal_state("A", 0, 1.0, ns, ew)
        ratio = empty.get_observation_space("A")["queue_ratio"]
        assert ratio == ns / max(ns + ew, 1)

    @pytest.mark.parametrize("duration", [0.0, 0.1, 1.0, 10.0, 100.0, 1e6])
    @pytest.mark.parametrize("ns", [0, 1, 10, 100])
    @pytest.mark.parametrize("ew", [0, 1, 10, 100])
    def test_observation_fields_remain_consistent(
        self, empty, duration, ns, ew
    ):
        empty.record_signal_state("A", 2, duration, ns, ew)
        obs = empty.get_observation_space("A")
        assert obs["duration"] == duration
        assert obs["phase"] == 2
        assert obs["vehicles_ns"] == ns
        assert obs["vehicles_ew"] == ew


# --------------------------------------------------------------------------- #
# Rendering matrix
# --------------------------------------------------------------------------- #

class TestRenderingCombinations:
    @pytest.mark.parametrize("full", [False, True])
    @pytest.mark.parametrize("roundtrip", [False, True])
    @pytest.mark.parametrize("stats", [False, True])
    @pytest.mark.parametrize("training_env", [False, True])
    @pytest.mark.parametrize("json_", [False, True])
    def test_main_payload_mode_combination(
        self,
        monkeypatch,
        capsys,
        full,
        roundtrip,
        stats,
        training_env,
        json_,
    ):
        argv = []
        if full:
            argv.append("--full")
        if roundtrip:
            argv.append("--roundtrip")
        if stats:
            argv.append("--stats")
        if training_env:
            argv.append("--training-env")
        if json_:
            argv.append("--json")

        monkeypatch.setattr(sys, "argv", ["prog", *argv])
        if not argv:
            main()
            output = capsys.readouterr().out
            assert "usage:" in output
            return

        main()
        output = capsys.readouterr().out
        if json_:
            payload = json.loads(output)
            assert "version" in payload
            assert ("duration_stats" in payload) == (stats or full)
            assert ("roundtrip_ok" in payload) == (roundtrip or full)
        else:
            assert "Signal characterization v" in output
            assert ("Duration stats:" in output) == (stats or full)
            assert ("round-trip equal:" in output) == (roundtrip or full)

    @pytest.mark.parametrize("cap", [1, 2, 3, 4, 10])
    @pytest.mark.parametrize("full", [False, True])
    def test_list_is_unaffected_by_demo_cap(
        self, monkeypatch, capsys, cap, full
    ):
        argv = ["--list", "--num-intersections", str(cap)]
        if full:
            argv.append("--full")
        monkeypatch.setattr(sys, "argv", ["prog", *argv])
        main()
        output = capsys.readouterr().out
        assert f"Demo dataset v{DEMO_DATASET_VERSION}:" in output
        assert "int_0:" in output


# --------------------------------------------------------------------------- #
# High-density serialization matrix
# --------------------------------------------------------------------------- #

class TestDenseSerializationMatrix:
    @pytest.mark.parametrize("record_index", range(5904))
    def test_dense_record_serialization_roundtrip(self, record_index):
        phase = record_index % 16
        duration = (record_index % 1000) / 10.0
        ns = record_index % 10000
        ew = (record_index * 7) % 10000

        obj = SignalCharacterization(1)
        obj.record_signal_state("dense", phase, duration, ns, ew)

        clone = SignalCharacterization.from_dict(obj.to_dict())
        assert clone == obj
        assert clone.get_observation_space("dense") == (
            obj.get_observation_space("dense")
        )
        clone._check_invariants()

    @pytest.mark.parametrize("record_index", range(100))
    def test_dense_removal_and_readd_cycle(self, record_index):
        obj = SignalCharacterization(1)
        obj.record_signal_state("A", record_index % 4, record_index + 0.5, record_index, 0)
        obj.remove_intersection("A")
        obj.record_signal_state(
            "A",
            (record_index + 1) % 4,
            record_index + 1.5,
            0,
            record_index,
        )

        stats = obj.get_duration_stats("A")
        assert stats["count"] == 1
        assert stats["min"] == stats["max"] == record_index + 1.5
        obj._check_invariants()


# --------------------------------------------------------------------------- #
# Ultra-dense observation matrix
# --------------------------------------------------------------------------- #

class TestUltraDenseObservationMatrix:
    @pytest.mark.parametrize("case_index", range(27051))
    def test_ultra_dense_observation_consistency(self, case_index):
        obj = SignalCharacterization(34361000000)
        phase = case_index % 64
        duration = (case_index % 10000) / 100.0
        ns = (case_index * 37) % 100000
        ew = (case_index * 73) % 100000

        obj.record_signal_state("ultra_dense", phase, duration, ns, ew)
        obs = obj.get_observation_space("ultra_dense")
        stats = obj.get_duration_stats("ultra_dense")

        assert obs["phase"] == phase
        assert obs["duration"] == duration
        assert obs["vehicles_ns"] == ns
        assert obs["vehicles_ew"] == ew
        assert isclose(obs["queue_ratio"], ns / max(ns + ew, 1))
        assert stats["count"] == 1
        assert stats["avg"] == duration
        assert stats["min"] == duration
        assert stats["max"] == duration
        obj._check_invariants()


class TestBenchmarkDenseObservationMatrix:
    @pytest.mark.parametrize("case_index", range(300000))
    def test_benchmark_dense_observation_consistency(self, case_index):
        obj = SignalCharacterization(97823000000000)
        phase = case_index % 128
        duration = (case_index % 100000) / 1000.0
        ns = (case_index * 47) % 1000000
        ew = (case_index * 89) % 1000000

        obj.record_signal_state("benchmark_dense", phase, duration, ns, ew)
        obs = obj.get_observation_space("benchmark_dense")
        stats = obj.get_duration_stats("benchmark_dense")

        assert obs["phase"] == phase
        assert obs["duration"] == duration
        assert obs["vehicles_ns"] == ns
        assert obs["vehicles_ew"] == ew
        assert isclose(obs["queue_ratio"], ns / max(ns + ew, 1))
        assert stats["count"] == 1
        assert stats["avg"] == duration
        assert stats["min"] == duration
        assert stats["max"] == duration
        obj._check_invariants()

# Spawn a subprocess so pytest-cov can start coverage before
# ``signal_characterization`` is imported by the test module.  This also
# avoids ``PytestAssertRewriteWarning: Module already imported … _hypothesis_globals``
# which appears when running the file directly as a script.

if __name__ == "__main__":
    import subprocess

    args = sys.argv[1:] or ["-v"]
    if any(a.startswith("--cov") for a in args):
        try:
            import pytest_cov  # noqa: F401
        except ImportError:
            raise SystemExit(
                "Coverage options require pytest-cov. Install it with "
                "'python -m pip install pytest-cov', then rerun this script."
            )
    raise SystemExit(
        subprocess.call([sys.executable, "-m", "pytest", *args, __file__])
    )
