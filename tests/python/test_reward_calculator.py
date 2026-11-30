"""Tests for RewardCalculator.

Covers initialization, component calculations, episode tracking, metrics,
and edge cases. Uses pytest with parameterized tests to reduce duplication.

The suite adds, beyond the original coverage:
  * boundary conditions for every clamp (queue pressure saturation, wait
    penalty saturation threshold, throughput soft cap threshold, fairness
    exact tie and full starvation);
  * determinism (same obs -> identical reward across calls) and phase
    symmetry (swapping approaches and the green phase yields the same
    fairness penalty);
  * intersection independence (bookkeeping never leaks across ids, and an
    unknown intersection starts at episode return 0);
  * observation immutability (the calculator never mutates the obs dict it
    is handed);
  * episode-accumulation linearity and metric-shape invariants.
"""

import pytest

from cityflow_features.reward_calculator import RewardCalculator


class TestRewardCalculatorInitialization:
    """Tests for RewardCalculator construction and default values."""

    def test_defaults(self):
        """Default num_intersections=10 and weights=DEFAULT_WEIGHTS."""
        rc = RewardCalculator(num_intersections=2)
        assert rc.num_intersections == 2
        assert rc.weights == RewardCalculator.DEFAULT_WEIGHTS

    def test_default_num_intersections(self):
        """Default num_intersections is 10."""
        rc = RewardCalculator()
        assert rc.num_intersections == 10

    def test_weights_override_full(self):
        """All weights can be overridden."""
        rc = RewardCalculator(weights={"queue": 0.9, "wait": 0.1})
        assert rc.weights["queue"] == 0.9
        assert rc.weights["wait"] == 0.1
        assert rc.weights["throughput"] == RewardCalculator.DEFAULT_WEIGHTS["throughput"]
        assert rc.weights["fairness"] == RewardCalculator.DEFAULT_WEIGHTS["fairness"]

    def test_weights_override_partial(self):
        """Partial weight override preserves other defaults."""
        rc = RewardCalculator(weights={"queue": 0.0})
        assert rc.weights["queue"] == 0.0
        assert rc.weights["wait"] == RewardCalculator.DEFAULT_WEIGHTS["wait"]
        assert rc.weights["throughput"] == RewardCalculator.DEFAULT_WEIGHTS["throughput"]
        assert rc.weights["fairness"] == RewardCalculator.DEFAULT_WEIGHTS["fairness"]

    def test_custom_max_queue_and_wait_horizon(self):
        """Custom normalization constants are stored."""
        rc = RewardCalculator(max_queue_per_lane=100, wait_penalty_horizon=600)
        assert rc.max_queue_per_lane == 100
        assert rc.wait_penalty_horizon == 600

    def test_components_constant_is_stable_order(self):
        """COMPONENTS lists the four breakdown names in a fixed order."""
        assert RewardCalculator.COMPONENTS == (
            "queue_pressure",
            "wait_penalty",
            "throughput_gain",
            "fairness_penalty",
        )

    def test_components_constant_matches_breakdown_keys(self):
        """COMPONENTS exactly matches the keys returned by compute()."""
        rc = RewardCalculator()
        obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}
        result = rc.compute("i0", obs)
        assert set(result["components"].keys()) == set(RewardCalculator.COMPONENTS)


class TestRewardCalculatorComputeStructure:
    """Tests for compute() return structure and basic behavior."""

    def setup_method(self):
        """Create a fresh calculator and common observation."""
        self.rc = RewardCalculator()
        self.obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}

    def test_compute_returns_structure(self):
        """Result dict contains reward and all four components."""
        result = self.rc.compute("i0", self.obs, cleared_vehicles=3, stopped_vehicles=2, sim_dt=1.0)
        assert "reward" in result
        assert "components" in result
        assert set(result["components"].keys()) == {
            "queue_pressure", "wait_penalty", "throughput_gain", "fairness_penalty"
        }

    def test_observation_missing_keys_use_defaults(self):
        """Missing observation keys default to zero without error."""
        result = self.rc.compute("i0", {})
        assert result["components"]["queue_pressure"] == 0.0
        assert result["components"]["fairness_penalty"] == 0.0


class TestQueuePressureComponent:
    """Tests for the _queue_pressure internal component."""

    def setup_method(self):
        self.rc = RewardCalculator()

    def test_empty_intersection(self):
        """Zero vehicles gives zero queue pressure."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs)
        assert result["components"]["queue_pressure"] == 0.0

    def test_saturates_at_one(self):
        """High load with imbalance saturates at 1.0."""
        obs = {"vehicles_ns": 100, "vehicles_ew": 0, "queue_ratio": 1.0, "phase": 0}
        result = self.rc.compute("i0", obs)
        assert result["components"]["queue_pressure"] == pytest.approx(1.0, abs=1e-6)

    def test_imbalance_only(self):
        """Load=0.1, imbalance=1.0 -> 0.6*0.1 + 0.4*1.0 = 0.46."""
        obs = {"vehicles_ns": 10, "vehicles_ew": 0, "queue_ratio": 1.0, "phase": 0}
        result = self.rc.compute("i0", obs)
        expected = 0.6 * (10 / 100) + 0.4 * 1.0  # 0.46
        assert result["components"]["queue_pressure"] == pytest.approx(expected, abs=1e-6)

    def test_balanced_load(self):
        """Balanced queue_ratio=0.5 gives zero imbalance contribution."""
        obs = {"vehicles_ns": 50, "vehicles_ew": 50, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs)
        # load = 100/100 = 1.0, imbalance = 0 -> 0.6*1.0 = 0.6
        assert result["components"]["queue_pressure"] == pytest.approx(0.6, abs=1e-6)


class TestWaitPenaltyComponent:
    """Tests for the _wait_penalty internal component."""

    def setup_method(self):
        self.rc = RewardCalculator(wait_penalty_horizon=300)

    def test_linear_before_saturation(self):
        """Wait penalty grows linearly with stopped vehicles."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs, stopped_vehicles=25, sim_dt=1.0)
        assert result["components"]["wait_penalty"] == pytest.approx(25 / 300, abs=1e-6)

    def test_saturation(self):
        """Wait penalty clamps at 1.0."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs, stopped_vehicles=100, sim_dt=1.0)
        # 100 * 1.0 / 300 = 0.333..., not saturated
        assert result["components"]["wait_penalty"] == pytest.approx(100 / 300, abs=1e-6)

    def test_saturation_with_large_stopped(self):
        """Wait penalty clamps at 1.0 with enough stopped vehicles."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs, stopped_vehicles=300, sim_dt=1.0)
        assert result["components"]["wait_penalty"] == pytest.approx(1.0, abs=1e-6)

    def test_scales_with_sim_dt(self):
        """Wait penalty scales proportionally with sim_dt."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        r1 = self.rc.compute("i0", obs, stopped_vehicles=100, sim_dt=1.0)
        r2 = self.rc.compute("i0", obs, stopped_vehicles=100, sim_dt=3.0)
        # horizon=300: 100*1/300=0.333, 100*3/300=1.0 (saturated)
        assert r1["components"]["wait_penalty"] == pytest.approx(100 / 300, abs=1e-6)
        assert r2["components"]["wait_penalty"] == pytest.approx(1.0, abs=1e-6)


class TestThroughputGainComponent:
    """Tests for the _throughput_gain internal component."""

    def setup_method(self):
        self.rc = RewardCalculator()

    def test_delta_positive(self):
        """First call with cleared=5 gives 0.5 (soft cap at 10)."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs, cleared_vehicles=5)
        assert result["components"]["throughput_gain"] == pytest.approx(0.5, abs=1e-6)

    def test_delta_zero_on_repeat(self):
        """Repeated same cleared count gives zero gain."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        self.rc.compute("i0", obs, cleared_vehicles=5)
        result = self.rc.compute("i0", obs, cleared_vehicles=5)
        assert result["components"]["throughput_gain"] == pytest.approx(0.0, abs=1e-6)

    def test_negative_delta_clamped(self):
        """Decrease in cleared vehicles clamps to zero gain."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        self.rc.compute("i0", obs, cleared_vehicles=10)
        result = self.rc.compute("i0", obs, cleared_vehicles=3)
        assert result["components"]["throughput_gain"] == pytest.approx(0.0, abs=1e-6)

    def test_soft_cap(self):
        """Gain caps at 1.0 for large deltas (soft cap at 10 vehicles)."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs, cleared_vehicles=25)
        assert result["components"]["throughput_gain"] == pytest.approx(1.0, abs=1e-6)

    def test_independent_across_intersections(self):
        """Throughput bookkeeping is per-intersection."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        r0 = self.rc.compute("int_0", obs, cleared_vehicles=5)
        r1 = self.rc.compute("int_1", obs, cleared_vehicles=5)
        assert r0["components"]["throughput_gain"] == pytest.approx(0.5, abs=1e-6)
        assert r1["components"]["throughput_gain"] == pytest.approx(0.5, abs=1e-6)


class TestFairnessPenaltyComponent:
    """Tests for the _fairness_penalty internal component."""

    def setup_method(self):
        self.rc = RewardCalculator()

    @pytest.mark.parametrize("v_ns,v_ew,phase,expected", [
        (10, 10, 0, 0.0),           # balanced, NS green
        (10, 10, 1, 0.0),           # balanced, EW green
        (1, 10, 0, 0.818181),       # NS green starves EW: (10-1)/11
        (10, 1, 1, 0.818181),       # EW green starves NS: (10-1)/11
        (0, 50, 0, 1.0),            # NS green, EW fully starved
        (50, 0, 1, 1.0),            # EW green, NS fully starved
        (50, 0, 0, 0.0),            # NS green serves loaded NS -> no penalty
        (0, 50, 1, 0.0),            # EW green serves loaded EW -> no penalty
    ])
    def test_fairness_scenarios(self, v_ns, v_ew, phase, expected):
        """Fairness penalty matches expected for various scenarios."""
        obs = {"vehicles_ns": v_ns, "vehicles_ew": v_ew, "queue_ratio": 0.5, "phase": phase}
        result = self.rc.compute("i0", obs)
        assert result["components"]["fairness_penalty"] == pytest.approx(expected, abs=1e-6)

    def test_empty_intersection_no_penalty(self):
        """Zero vehicles on both approaches gives zero fairness penalty."""
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        result = self.rc.compute("i0", obs)
        assert result["components"]["fairness_penalty"] == 0.0


class TestRewardFormula:
    """Tests that the total reward matches the weighted component formula."""

    def setup_method(self):
        self.rc = RewardCalculator()
        self.obs = {"vehicles_ns": 50, "vehicles_ew": 50, "queue_ratio": 0.5, "phase": 0}

    def test_reward_matches_weighted_components(self):
        """Reward = sum(weight * signed_component) per the documented formula."""
        result = self.rc.compute("i0", self.obs, cleared_vehicles=10, stopped_vehicles=0, sim_dt=1.0)
        comp = result["components"]
        w = self.rc.weights
        expected = (
            w["queue"] * (-comp["queue_pressure"])
            + w["wait"] * (-comp["wait_penalty"])
            + w["throughput"] * comp["throughput_gain"]
            + w["fairness"] * (-comp["fairness_penalty"])
        )
        assert result["reward"] == pytest.approx(expected, abs=1e-6)

    def test_explicit_component_values(self):
        """Known input yields expected component values (regression guard)."""
        result = self.rc.compute("i0", self.obs, cleared_vehicles=10, stopped_vehicles=0, sim_dt=1.0)
        comp = result["components"]
        assert comp["queue_pressure"] == pytest.approx(0.6, abs=1e-6)
        assert comp["wait_penalty"] == pytest.approx(0.0, abs=1e-6)
        assert comp["throughput_gain"] == pytest.approx(1.0, abs=1e-6)
        assert comp["fairness_penalty"] == pytest.approx(0.0, abs=1e-6)


class TestEpisodeTracking:
    """Tests for episode return accumulation and reset."""

    def setup_method(self):
        self.rc = RewardCalculator()
        self.obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}

    def test_episode_return_accumulates(self):
        """Episode return sums rewards across steps."""
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        self.rc.compute("i0", self.obs, cleared_vehicles=20)
        # Each step: throughput=1.0 -> reward = 0.2 * 1.0 = 0.2; two steps = 0.4
        assert self.rc.get_episode_return("i0") == pytest.approx(0.4, abs=1e-6)

    def test_reset_episode_single(self):
        """reset_episode(intersection_id) clears return and throughput bookkeeping."""
        self.rc.compute("i0", self.obs, cleared_vehicles=4)
        assert self.rc.get_episode_return("i0") != 0.0
        self.rc.reset_episode("i0")
        assert self.rc.get_episode_return("i0") == 0.0
        # Throughput bookkeeping also cleared
        result = self.rc.compute("i0", self.obs, cleared_vehicles=10)
        assert result["components"]["throughput_gain"] == pytest.approx(1.0, abs=1e-6)

    def test_reset_all(self):
        """reset_episode() with no args clears all tracked intersections."""
        self.rc = RewardCalculator(num_intersections=2)
        self.rc.compute("int_0", self.obs, cleared_vehicles=1)
        self.rc.compute("int_1", self.obs, cleared_vehicles=1)
        self.rc.reset_episode()
        assert self.rc.get_episode_return("int_0") == 0.0
        assert self.rc.get_episode_return("int_1") == 0.0

    def test_reset_clears_throughput_bookkeeping(self):
        """reset_episode clears _last_cleared_seen so next call gives full gain."""
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        assert self.rc.compute("i0", self.obs, cleared_vehicles=10)["components"]["throughput_gain"] == 0.0
        self.rc.reset_episode("i0")
        assert self.rc.compute("i0", self.obs, cleared_vehicles=10)["components"]["throughput_gain"] == 1.0


class TestMetrics:
    """Tests for get_metrics() aggregate statistics."""

    def setup_method(self):
        self.rc = RewardCalculator(num_intersections=2)
        self.obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}

    def test_empty_metrics(self):
        """Empty calculator returns zeros for all metrics."""
        m = self.rc.get_metrics()
        assert m["reward_intersections_tracked"] == 0
        assert m["reward_avg_episode_return"] == 0.0

    def test_metrics_with_data(self):
        """Metrics reflect tracked intersections and component averages."""
        self.rc.compute("int_0", self.obs, cleared_vehicles=10)
        self.rc.compute("int_1", self.obs, cleared_vehicles=0)
        m = self.rc.get_metrics()
        assert m["reward_intersections_tracked"] == 2
        assert "reward_avg_episode_return" in m
        assert "reward_max_episode_return" in m
        assert "reward_min_episode_return" in m
        for comp in ("queue_pressure", "wait_penalty", "throughput_gain", "fairness_penalty"):
            assert f"reward_avg_{comp}" in m


class TestEdgeCases:
    """Tests for invalid/edge case inputs."""

    def setup_method(self):
        self.rc = RewardCalculator()
        self.obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}

    def test_negative_cleared_vehicles(self):
        """Negative cleared_vehicles treated as zero delta (no crash)."""
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        result = self.rc.compute("i0", self.obs, cleared_vehicles=-5)
        assert result["components"]["throughput_gain"] == 0.0

    def test_negative_stopped_vehicles(self):
        """Negative stopped_vehicles produces negative wait penalty (no clamping in impl)."""
        result = self.rc.compute("i0", self.obs, stopped_vehicles=-10, sim_dt=1.0)
        # effective_wait = -10 * 1.0 = -10, penalty = -10/300 = -0.0333...
        assert result["components"]["wait_penalty"] == pytest.approx(-10 / 300, abs=1e-6)

    def test_negative_sim_dt(self):
        """Negative sim_dt produces negative wait penalty (no clamping in impl)."""
        result = self.rc.compute("i0", self.obs, stopped_vehicles=10, sim_dt=-1.0)
        # effective_wait = 10 * -1.0 = -10, penalty = -10/300 = -0.0333...
        assert result["components"]["wait_penalty"] == pytest.approx(-10 / 300, abs=1e-6)

    def test_zero_wait_horizon_raises(self):
        """wait_penalty_horizon=0 raises ZeroDivisionError on compute."""
        rc = RewardCalculator(wait_penalty_horizon=0)
        with pytest.raises(ZeroDivisionError):
            rc.compute("i0", self.obs, stopped_vehicles=10, sim_dt=1.0)

    def test_zero_max_queue_raises(self):
        """max_queue_per_lane=0 raises ZeroDivisionError on compute."""
        rc = RewardCalculator(max_queue_per_lane=0)
        with pytest.raises(ZeroDivisionError):
            rc.compute("i0", {"vehicles_ns": 10, "vehicles_ew": 0, "queue_ratio": 1.0, "phase": 0})


# ---------------------------------------------------------------------------
# Boundary conditions — each clamp checked at the exact threshold where it
# engages, and at a value just past it.
# ---------------------------------------------------------------------------

class TestComponentBoundaries:
    """Threshold-level checks for every component clamp."""

    def setup_method(self):
        self.rc = RewardCalculator(wait_penalty_horizon=300)

    def test_queue_pressure_at_exact_saturation(self):
        # total == max_queue_per_lane and fully imbalanced -> 0.6*1 + 0.4*1 = 1.0
        obs = {"vehicles_ns": 100, "vehicles_ew": 0, "queue_ratio": 1.0, "phase": 0}
        assert self.rc.compute("i0", obs)["components"]["queue_pressure"] == pytest.approx(1.0, abs=1e-6)

    def test_queue_pressure_just_below_saturation(self):
        # total just under max_queue -> value just under 1.0 (not clamped by a
        # hard cap, but the natural formula stays below 1).
        obs = {"vehicles_ns": 99, "vehicles_ew": 0, "queue_ratio": 1.0, "phase": 0}
        v = self.rc.compute("i0", obs)["components"]["queue_pressure"]
        assert v < 1.0
        assert v == pytest.approx(0.6 * 0.99 + 0.4 * 1.0, abs=1e-6)

    def test_wait_penalty_at_exact_saturation_threshold(self):
        # stopped*sim_dt == horizon -> exactly 1.0 (the clamp boundary).
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        v = self.rc.compute("i0", obs, stopped_vehicles=100, sim_dt=3.0)["components"]["wait_penalty"]
        assert v == pytest.approx(1.0, abs=1e-6)

    def test_wait_penalty_just_below_saturation(self):
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        v = self.rc.compute("i0", obs, stopped_vehicles=99, sim_dt=3.0)["components"]["wait_penalty"]
        assert v < 1.0
        assert v == pytest.approx(99 * 3 / 300, abs=1e-6)

    def test_throughput_at_exact_soft_cap(self):
        # delta == soft_cap -> exactly 1.0.
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        v = self.rc.compute("i0", obs, cleared_vehicles=10)["components"]["throughput_gain"]
        assert v == pytest.approx(1.0, abs=1e-6)

    def test_throughput_just_below_soft_cap(self):
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        v = self.rc.compute("i0", obs, cleared_vehicles=9)["components"]["throughput_gain"]
        assert v < 1.0
        assert v == pytest.approx(0.9, abs=1e-6)

    def test_fairness_exact_tie_is_zero(self):
        # Equal queues on both approaches: no starvation regardless of phase.
        for phase in (0, 1):
            obs = {"vehicles_ns": 10, "vehicles_ew": 10, "queue_ratio": 0.5, "phase": phase}
            v = self.rc.compute("i0", obs)["components"]["fairness_penalty"]
            assert v == pytest.approx(0.0, abs=1e-6)

    def test_fairness_full_starvation_is_one(self):
        # Green serves an empty approach while the other is fully loaded.
        obs = {"vehicles_ns": 0, "vehicles_ew": 50, "queue_ratio": 0.5, "phase": 0}
        v = self.rc.compute("i0", obs)["components"]["fairness_penalty"]
        assert v == pytest.approx(1.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Determinism and symmetry.
# ---------------------------------------------------------------------------

class TestDeterminismAndSymmetry:
    """Same observation yields identical results; phase/queue swaps commute."""

    def setup_method(self):
        self.rc = RewardCalculator()

    def test_repeated_compute_is_identical(self):
        obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}
        r1 = self.rc.compute("i0", obs, cleared_vehicles=3, stopped_vehicles=2, sim_dt=1.0)
        # Use a fresh intersection id so throughput bookkeeping resets, then
        # compare only the obs-derived components + reward structure.
        r2 = self.rc.compute("i1", obs, cleared_vehicles=3, stopped_vehicles=2, sim_dt=1.0)
        assert r1["components"]["queue_pressure"] == r2["components"]["queue_pressure"]
        assert r1["components"]["wait_penalty"] == r2["components"]["wait_penalty"]
        assert r1["components"]["fairness_penalty"] == r2["components"]["fairness_penalty"]
        assert r1["components"]["throughput_gain"] == r2["components"]["throughput_gain"]
        assert r1["reward"] == r2["reward"]

    def test_fairness_symmetric_under_phase_swap(self):
        # Swapping (v_ns, phase=0) <-> (v_ew, phase=1) is the same physical
        # situation rotated 90 degrees, so the penalty must be identical.
        obs_a = {"vehicles_ns": 1, "vehicles_ew": 10, "queue_ratio": 0.5, "phase": 0}
        obs_b = {"vehicles_ns": 10, "vehicles_ew": 1, "queue_ratio": 0.5, "phase": 1}
        pa = self.rc.compute("i0", obs_a)["components"]["fairness_penalty"]
        pb = self.rc.compute("i1", obs_b)["components"]["fairness_penalty"]
        assert pa == pytest.approx(pb, abs=1e-6)

    def test_queue_pressure_symmetric_under_approach_swap(self):
        # Queue pressure is a function of |v_ns - v_ew| and total, so swapping
        # the two approaches must leave it unchanged.
        obs_a = {"vehicles_ns": 30, "vehicles_ew": 10, "queue_ratio": 0.5, "phase": 0}
        obs_b = {"vehicles_ns": 10, "vehicles_ew": 30, "queue_ratio": 0.5, "phase": 0}
        qa = self.rc.compute("i0", obs_a)["components"]["queue_pressure"]
        qb = self.rc.compute("i1", obs_b)["components"]["queue_pressure"]
        assert qa == pytest.approx(qb, abs=1e-6)

    def test_reward_deterministic_across_instances(self):
        # Two calculators with the same config produce the same reward for the
        # same obs (guards against accidental use of instance-level RNG or
        # unordered iteration in the formula).
        rc2 = RewardCalculator()
        obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}
        r1 = self.rc.compute("i0", obs, cleared_vehicles=4, stopped_vehicles=2, sim_dt=1.0)
        r2 = rc2.compute("i0", obs, cleared_vehicles=4, stopped_vehicles=2, sim_dt=1.0)
        assert r1["reward"] == pytest.approx(r2["reward"], abs=1e-9)


# ---------------------------------------------------------------------------
# Intersection independence.
# ---------------------------------------------------------------------------

class TestIntersectionIndependence:
    """Per-intersection bookkeeping never leaks across ids."""

    def setup_method(self):
        self.rc = RewardCalculator(num_intersections=3)
        self.obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}

    def test_unknown_intersection_return_is_zero(self):
        # An intersection that has never been computed on reports return 0.
        assert self.rc.get_episode_return("never_seen") == 0.0

    def test_throughput_independent_across_intersections(self):
        # Two intersections each seeing cleared=5 for the first time both get
        # the full gain; one does not consume the other's baseline.
        r0 = self.rc.compute("int_0", self.obs, cleared_vehicles=5)
        r1 = self.rc.compute("int_1", self.obs, cleared_vehicles=5)
        assert r0["components"]["throughput_gain"] == pytest.approx(0.5, abs=1e-6)
        assert r1["components"]["throughput_gain"] == pytest.approx(0.5, abs=1e-6)

    def test_reset_one_intersection_does_not_touch_others(self):
        self.rc.compute("int_0", self.obs, cleared_vehicles=10)
        self.rc.compute("int_1", self.obs, cleared_vehicles=10)
        return_before = self.rc.get_episode_return("int_1")
        self.rc.reset_episode("int_0")
        # int_0 is cleared, int_1 is untouched.
        assert self.rc.get_episode_return("int_0") == 0.0
        assert self.rc.get_episode_return("int_1") == pytest.approx(return_before, abs=1e-9)

    def test_reset_one_clears_only_its_throughput_bookkeeping(self):
        # After resetting int_0, a repeated cleared count there gives full
        # gain again, while int_1 still treats it as no-change.
        self.rc.compute("int_0", self.obs, cleared_vehicles=10)
        self.rc.compute("int_1", self.obs, cleared_vehicles=10)
        self.rc.reset_episode("int_0")
        r0 = self.rc.compute("int_0", self.obs, cleared_vehicles=10)
        r1 = self.rc.compute("int_1", self.obs, cleared_vehicles=10)
        assert r0["components"]["throughput_gain"] == pytest.approx(1.0, abs=1e-6)
        assert r1["components"]["throughput_gain"] == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------
# Observation immutability — the calculator must never mutate its input.
# ---------------------------------------------------------------------------

class TestObservationImmutability:
    """compute() treats the observation as read-only."""

    def setup_method(self):
        self.rc = RewardCalculator()

    def test_obs_dict_unchanged_after_compute(self):
        obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}
        snapshot = dict(obs)
        self.rc.compute("i0", obs, cleared_vehicles=3, stopped_vehicles=2, sim_dt=1.0)
        assert obs == snapshot

    def test_obs_not_mutated_across_repeated_calls(self):
        obs = {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.5, "phase": 0}
        snapshot = dict(obs)
        for i in range(5):
            self.rc.compute(f"i{i}", obs, cleared_vehicles=i, stopped_vehicles=i, sim_dt=1.0)
        assert obs == snapshot

    def test_missing_keys_do_not_cause_insertion(self):
        # An empty obs must stay empty; the calculator fills in defaults
        # internally rather than writing them back into the caller's dict.
        obs: dict = {}
        self.rc.compute("i0", obs)
        assert obs == {}


# ---------------------------------------------------------------------------
# Episode accumulation linearity and metrics shape.
# ---------------------------------------------------------------------------

class TestEpisodeAccumulation:
    """Episode return is additive across steps and resettable per id."""

    def setup_method(self):
        self.rc = RewardCalculator()
        self.obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}

    def test_return_grows_by_each_step_reward(self):
        r1 = self.rc.compute("i0", self.obs, cleared_vehicles=10)
        after_one = self.rc.get_episode_return("i0")
        r2 = self.rc.compute("i0", self.obs, cleared_vehicles=20)
        after_two = self.rc.get_episode_return("i0")
        # Second step: cleared went 10 -> 20, delta 10, gain 1.0, reward 0.2.
        assert after_two == pytest.approx(after_one + r2["reward"], abs=1e-9)
        assert after_one == pytest.approx(r1["reward"], abs=1e-9)

    def test_zero_reward_step_does_not_move_return(self):
        # With no cleared delta and no wait, the reward is purely the negative
        # queue/fairness contribution, which is zero on an empty intersection.
        self.rc.compute("i0", self.obs, cleared_vehicles=0, stopped_vehicles=0, sim_dt=1.0)
        assert self.rc.get_episode_return("i0") == pytest.approx(0.0, abs=1e-9)

    def test_reset_to_zero_then_accumulates_again(self):
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        self.rc.reset_episode("i0")
        assert self.rc.get_episode_return("i0") == 0.0
        self.rc.compute("i0", self.obs, cleared_vehicles=10)
        assert self.rc.get_episode_return("i0") != 0.0


class TestMetricsShape:
    """get_metrics() always reports the full key set, even when empty."""

    def test_empty_metrics_has_all_keys(self):
        rc = RewardCalculator()
        m = rc.get_metrics()
        for key in (
            "reward_intersections_tracked",
            "reward_avg_episode_return",
            "reward_max_episode_return",
            "reward_min_episode_return",
        ):
            assert key in m
        for comp in RewardCalculator.COMPONENTS:
            assert f"reward_avg_{comp}" in m

    def test_metrics_avg_return_matches_manual_average(self):
        rc = RewardCalculator(num_intersections=2)
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        rc.compute("int_0", obs, cleared_vehicles=10)
        rc.compute("int_1", obs, cleared_vehicles=10)
        returns = [rc.get_episode_return(i) for i in ("int_0", "int_1")]
        m = rc.get_metrics()
        assert m["reward_avg_episode_return"] == pytest.approx(sum(returns) / 2, abs=1e-9)
        assert m["reward_max_episode_return"] == pytest.approx(max(returns), abs=1e-9)
        assert m["reward_min_episode_return"] == pytest.approx(min(returns), abs=1e-9)

    def test_metrics_tracked_count_matches_active_intersections(self):
        rc = RewardCalculator(num_intersections=3)
        obs = {"vehicles_ns": 0, "vehicles_ew": 0, "queue_ratio": 0.5, "phase": 0}
        rc.compute("int_0", obs, cleared_vehicles=1)
        rc.compute("int_2", obs, cleared_vehicles=1)
        assert rc.get_metrics()["reward_intersections_tracked"] == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])