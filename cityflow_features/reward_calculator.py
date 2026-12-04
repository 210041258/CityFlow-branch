#!/usr/bin/env python3
"""
Reward Calculator Module
========================
Second stage of the traffic-signal RL pipeline.

Pipeline
--------
    SignalCharacterization  ->  observation space  (what the agent sees)
    RewardCalculator        ->  scalar reward       (how the agent is scored)

Used by: run.py --training-env (paired with signal_characterization.py)

Reward shape
------------
The scalar reward is a weighted sum of four interpretable components so
that each contribution can be inspected during debugging / tensorboard
logging:

    R = w_queue    * (-queue_pressure)
      + w_wait     * (-wait_penalty)
      + w_through  * (+throughput_gain)
      + w_fair     * (-fairness_penalty)

Every component is normalized to roughly [0, 1] *before* weighting, so
weight tuning stays interpretable regardless of intersection count or
simulation step size:

    queue_pressure     in [0, 1]   (0 = empty, 1 = saturated & imbalanced)
    wait_penalty       in [0, 1]   (vehicle-seconds, saturates at horizon)
    throughput_gain    in [0, 1]   (soft-capped per step)
    fairness_penalty   in [0, 1]   (0 when served side is not behind)

Phase convention
----------------
    0 / 2 -> NS green    1 / 3 -> EW green

Robustness contract
-------------------
* Every numeric input is coerced through ``_as_finite_float`` /
  ``_as_finite_int`` -- ``None``, strings, ``nan``, ``inf`` all degrade
  to a documented default instead of crashing or leaking non-finite
  values into a reward.
* Negative counts, negative ``sim_dt`` and negative cumulative counters
  are clamped to zero *before* any component sees them.
* The throughput component baselines on the first call after construction
  or ``reset_episode()`` and contributes zero delta that step; a counter
  that *regresses* mid-episode is treated as an explicit rebaseline and
  surfaced through the optional ``on_counter_regression`` callback rather
  than silently absorbed.
* ``queue_ratio`` is optional. When absent it is derived from the NS
  fraction of the raw vehicle counts instead of being defaulted to ``0.0``
  (which would otherwise imply maximum imbalance on a balanced split).
"""

import math
from collections import defaultdict, deque
from types import MappingProxyType
from typing import (
    Any,
    Callable,
    Deque,
    Dict,
    Hashable,
    Mapping,
    Optional,
    Tuple,
)


# ---------------------------------------------------------------------- #
# Coercion helpers
# ---------------------------------------------------------------------- #
def _as_finite_float(x: Any, default: float = 0.0) -> float:
    """Coerce to a finite float, falling back to ``default``.

    ``None``, non-numeric strings, ``nan``, ``inf`` and ``-inf`` all map
    to ``default`` so a diverged simulator cannot poison the reward.
    """
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _as_finite_int(x: Any, default: int = 0) -> int:
    """Coerce to a finite int, falling back to ``default``."""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    try:
        return int(f)
    except (OverflowError, ValueError):
        return default


# ---------------------------------------------------------------------- #
# RewardCalculator
# ---------------------------------------------------------------------- #
class RewardCalculator:
    """Multi-objective reward for traffic signal control RL training."""

    #: Default weights. Immutable so no caller can poison other instances.
    #: They need not sum to 1 -- they are independent levers.
    DEFAULT_WEIGHTS: Mapping[str, float] = MappingProxyType({
        'queue':      0.4,   # discourage long queues building up
        'wait':       0.3,   # discourage long cumulative wait times
        'throughput': 0.2,   # reward vehicles clearing the intersection
        'fairness':   0.1,   # discourage one approach starving another
    })

    #: Names of the four breakdown components, in a stable order.
    COMPONENTS: Tuple[str, ...] = (
        'queue_pressure',
        'wait_penalty',
        'throughput_gain',
        'fairness_penalty',
    )

    def __init__(
        self,
        num_intersections: int = 10,
        weights: Optional[Mapping[str, float]] = None,
        max_queue_per_lane: int = 50,
        wait_penalty_horizon: float = 300.0,
        throughput_soft_cap: float = 10.0,
        component_log_size: Optional[int] = 1000,
        on_counter_regression: Optional[
            Callable[[Hashable, int, int], None]
        ] = None,
    ) -> None:
        """
        Args:
            num_intersections: number of intersections being controlled
                (informational; used only by tooling that inspects it).
            weights: optional dict overriding any subset of ``DEFAULT_WEIGHTS``.
                Unknown keys raise ``ValueError`` so typos fail loudly.
            max_queue_per_lane: queue length considered "saturated"; used to
                normalize ``queue_pressure`` into ~[0, 1].
            wait_penalty_horizon: *vehicle-seconds of waiting accrued per step*
                that saturates the wait penalty. The per-step penalty is
                ``(stopped_vehicles * sim_dt) / wait_penalty_horizon``.
            throughput_soft_cap: vehicles cleared in one step that saturates
                the throughput reward (result clamped to 1.0 above that).
            component_log_size: maximum number of recent component values to
                keep per intersection (debugging only). ``None`` = unbounded,
                ``0`` = disabled.
            on_counter_regression: optional callback
                ``f(intersection_id, prev_value, new_value)`` invoked when a
                caller's cumulative ``cleared_vehicles`` counter goes
                backwards. The calculator rebaselines either way; use this
                hook to log / assert so a real counter bug does not become
                invisible.
        """
        if max_queue_per_lane <= 0:
            raise ValueError("max_queue_per_lane must be positive")
        if wait_penalty_horizon <= 0:
            raise ValueError("wait_penalty_horizon must be positive")
        if throughput_soft_cap <= 0:
            raise ValueError("throughput_soft_cap must be positive")
        if component_log_size is not None and component_log_size < 0:
            raise ValueError("component_log_size must be >= 0 or None")

        self.num_intersections = num_intersections

        if weights:
            unknown = set(weights) - set(self.DEFAULT_WEIGHTS)
            if unknown:
                raise ValueError(
                    f"Unknown reward weight(s): {sorted(unknown)}; "
                    f"valid keys: {sorted(self.DEFAULT_WEIGHTS)}"
                )
        self.weights: Dict[str, float] = {
            **self.DEFAULT_WEIGHTS, **(weights or {})
        }
        self.max_queue_per_lane = max_queue_per_lane
        self.wait_penalty_horizon = wait_penalty_horizon
        self.throughput_soft_cap = throughput_soft_cap
        self.component_log_size = component_log_size
        self._on_counter_regression = on_counter_regression

        # Per-intersection accumulators
        self._step_reward: Dict[Hashable, float] = defaultdict(float)
        self._episode_return: Dict[Hashable, float] = defaultdict(float)

        self._component_sum: Dict[Hashable, Dict[str, float]] = defaultdict(
            lambda: defaultdict(float)
        )
        self._component_count: Dict[Hashable, Dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )

        # Bounded (or disabled) history. ``get_metrics`` never reads this;
        # it exists purely for offline debugging dumps.
        self._component_log: Dict[Hashable, Dict[str, Deque[float]]] = (
            defaultdict(
                lambda: defaultdict(
                    lambda: deque(maxlen=component_log_size or 0)
                )
            )
        )

        # Throughput bookkeeping. ``None`` means "no baseline yet since the
        # last reset"; the next ``compute`` seeds it and contributes delta
        # zero rather than fabricating a phantom jump from 0.
        self._last_cleared_seen: Dict[Hashable, Optional[int]] = {}

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def compute(
        self,
        intersection_id: Hashable,
        observation: Mapping[str, Any],
        cleared_vehicles: int = 0,
        stopped_vehicles: int = 0,
        sim_dt: float = 1.0,
    ) -> Dict[str, Any]:
        """
        Compute the scalar reward for one intersection at one step.

        Args:
            intersection_id: hashable id of the intersection.
            observation: dict from ``SignalCharacterization.get_observation_space``.
                Uses ``vehicles_ns``, ``vehicles_ew``, ``queue_ratio``,
                ``phase``. ``queue_ratio`` is optional -- it is derived
                from the NS fraction when missing.
            cleared_vehicles: *cumulative* vehicles cleared since the last
                (re)baseline. The reward uses the per-step delta. The first
                call after construction or ``reset_episode`` seeds the
                baseline and contributes zero throughput reward.
            stopped_vehicles: vehicles currently stopped on any approach.
            sim_dt: simulation step length in seconds.

        Returns:
            ``{
                'reward':    float,
                'components': {<name>: <normalized_value>, ...},
                'weighted':   {<name>: <weighted_contribution>, ...},
            }``
            so callers can log / visualise individual contributions.
        """
        # Coerce + clamp every input up front; components never see a
        # non-finite or negative number.
        v_ns = max(
            0.0, _as_finite_float(observation.get('vehicles_ns', 0))
        )
        v_ew = max(
            0.0, _as_finite_float(observation.get('vehicles_ew', 0))
        )
        phase = _as_finite_int(observation.get('phase', 0))
        queue_ratio_raw = observation.get('queue_ratio', None)
        queue_ratio = (
            None
            if queue_ratio_raw is None
            else _as_finite_float(queue_ratio_raw, default=float('nan'))
        )
        if queue_ratio is not None and not math.isfinite(queue_ratio):
            queue_ratio = None

        stopped = max(0.0, _as_finite_float(stopped_vehicles))
        dt = max(0.0, _as_finite_float(sim_dt))
        cleared = max(0, _as_finite_int(cleared_vehicles))

        queue_pressure = self._queue_pressure(v_ns, v_ew, queue_ratio)
        wait_penalty = self._wait_penalty(stopped, dt)
        throughput_gain = self._throughput_gain(intersection_id, cleared)
        fairness_penalty = self._fairness_penalty(v_ns, v_ew, phase)

        w = self.weights
        weighted = {
            'queue_pressure': w['queue'] * (-queue_pressure),
            'wait_penalty': w['wait'] * (-wait_penalty),
            'throughput_gain': w['throughput'] * throughput_gain,
            'fairness_penalty': w['fairness'] * (-fairness_penalty),
        }
        reward = sum(weighted.values())

        breakdown = {
            'queue_pressure': queue_pressure,
            'wait_penalty': wait_penalty,
            'throughput_gain': throughput_gain,
            'fairness_penalty': fairness_penalty,
        }

        # Bookkeeping
        self._step_reward[intersection_id] = reward
        self._episode_return[intersection_id] += reward

        log = self._component_log[intersection_id]
        for k, v in breakdown.items():
            self._component_sum[intersection_id][k] += v
            self._component_count[intersection_id][k] += 1
            if self.component_log_size:
                log[k].append(v)

        return {
            'reward': reward,
            'components': breakdown,
            'weighted': weighted,
        }

    def reset_episode(
        self, intersection_id: Optional[Hashable] = None
    ) -> None:
        """Reset episodic accumulators.

        If ``intersection_id`` is None, reset every tracked intersection.

        ``_last_cleared_seen`` is cleared so the next ``compute`` re-baselines
        the throughput counter. This makes the reset safe whether the
        caller's cumulative counter is also reset to zero *or* keeps
        accumulating across episodes.
        """
        if intersection_id is not None:
            targets = [intersection_id]
        else:
            targets = list(self._episode_return.keys())

        for iid in targets:
            self._episode_return[iid] = 0.0
            self._step_reward[iid] = 0.0
            self._last_cleared_seen[iid] = None
            self._component_sum[iid].clear()
            self._component_count[iid].clear()
            if iid in self._component_log:
                self._component_log[iid].clear()

    def get_episode_return(self, intersection_id: Hashable) -> float:
        """Total accumulated reward for this intersection this episode."""
        return self._episode_return.get(intersection_id, 0.0)

    def get_step_reward(self, intersection_id: Hashable) -> float:
        """Most recent per-step reward for this intersection."""
        return self._step_reward.get(intersection_id, 0.0)

    def get_component_history(
        self, intersection_id: Hashable
    ) -> Dict[str, list]:
        """Recent component values (bounded by ``component_log_size``)."""
        return {
            k: list(v)
            for k, v in self._component_log.get(intersection_id, {}).items()
        }

    def get_metrics(self) -> Dict[str, float]:
        """Aggregate metrics for logging / tensorboard."""
        returns = list(self._episode_return.values())
        n = max(len(returns), 1)
        avg_return = sum(returns) / n if returns else 0.0

        # O(1) per component: uses running sums/counts rather than
        # re-walking the full component log on every call.
        component_avgs: Dict[str, float] = {}
        for component in self.COMPONENTS:
            total = sum(
                self._component_sum[iid].get(component, 0.0)
                for iid in self._component_sum
            )
            count = sum(
                self._component_count[iid].get(component, 0)
                for iid in self._component_count
            )
            component_avgs[component] = total / count if count else 0.0

        return {
            'reward_intersections_tracked': len(self._episode_return),
            'reward_avg_episode_return':   avg_return,
            'reward_max_episode_return':   max(returns) if returns else 0.0,
            'reward_min_episode_return':   min(returns) if returns else 0.0,
            **{f'reward_avg_{k}': v for k, v in component_avgs.items()},
        }

    # ------------------------------------------------------------------ #
    # Internal component functions (each normalized to ~[0, 1])
    # ------------------------------------------------------------------ #
    def _queue_pressure(
        self,
        v_ns: float,
        v_ew: float,
        queue_ratio: Optional[float],
    ) -> float:
        """Combine total load and directional imbalance, in ~[0, 1].

        When ``queue_ratio`` is missing we derive the NS fraction from the
        raw counts instead of silently treating the split as maximally
        imbalanced (the old ``get(..., 0.0)`` behaviour). Negative raw
        counts are clamped to zero *before* the ratio is derived so a
        faulty simulation cannot fabricate imbalance.
        """
        v_ns = max(0.0, _as_finite_float(v_ns))
        v_ew = max(0.0, _as_finite_float(v_ew))
        total = v_ns + v_ew
        if total <= 0:
            return 0.0

        if queue_ratio is None:
            queue_ratio = v_ns / total
        else:
            queue_ratio = _as_finite_float(queue_ratio, default=0.5)
        queue_ratio = max(0.0, min(1.0, queue_ratio))

        load = min(total / (2.0 * self.max_queue_per_lane), 1.0)
        imbalance = abs(queue_ratio - 0.5) * 2.0
        return 0.6 * load + 0.4 * imbalance

    def _wait_penalty(self, stopped_vehicles: float, sim_dt: float) -> float:
        """Normalized wait penalty in [0, 1].

        Interpreted as *vehicle-seconds of waiting accrued this step*,
        saturating at ``wait_penalty_horizon``.
        """
        stopped = max(0.0, _as_finite_float(stopped_vehicles))
        dt = max(0.0, _as_finite_float(sim_dt))
        return min((stopped * dt) / self.wait_penalty_horizon, 1.0)

    def _throughput_gain(
        self, intersection_id: Hashable, cleared_vehicles: int
    ) -> float:
        """Per-step delta of the cumulative counter, normalized to [0, 1].

        The first call after (re)baseline seeds ``prev`` and returns zero
        so a caller whose cumulative counter was *not* reset alongside the
        calculator cannot trigger a phantom reward.

        A counter that *regresses* is treated as an explicit rebaseline
        and, if a callback was supplied, surfaced to the caller.
        """
        cleared = max(0, _as_finite_int(cleared_vehicles))
        prev = self._last_cleared_seen.get(intersection_id)

        if prev is not None and cleared < prev:
            # Rollback: indistinguishable from a legitimate reset here, so
            # we rebaseline but let the caller observe it.
            if self._on_counter_regression is not None:
                self._on_counter_regression(intersection_id, prev, cleared)
            prev = None

        self._last_cleared_seen[intersection_id] = cleared
        if prev is None:
            return 0.0
        delta = cleared - prev
        return min(delta / self.throughput_soft_cap, 1.0)

    def _fairness_penalty(
        self, v_ns: float, v_ew: float, phase: int
    ) -> float:
        """Penalize serving an empty approach while the other is loaded.

        Returns [0, 1]. Phase convention: 0/2 = NS green, 1/3 = EW green.
        Negative raw counts are clamped to zero so a faulty simulation
        cannot flip the "served side" comparison.
        """
        v_ns = max(0.0, _as_finite_float(v_ns))
        v_ew = max(0.0, _as_finite_float(v_ew))
        total = v_ns + v_ew
        if total <= 0:
            return 0.0

        if phase % 2 == 0:          # NS green
            served_side, starved_side = v_ns, v_ew
        else:                        # EW green
            served_side, starved_side = v_ew, v_ns

        if served_side >= starved_side:
            return 0.0

        return (starved_side - served_side) / total


# ---------------------------------------------------------------------- #
# Smoke test
# ---------------------------------------------------------------------- #
if __name__ == '__main__':
    from signal_characterization import SignalCharacterization

    INT = 'int_0'
    sig = SignalCharacterization(num_intersections=10)
    rew = RewardCalculator(num_intersections=10)

    # (label, phase, duration, v_ns, v_ew, cleared_cumulative, stopped, dt)
    #
    # `cleared_cumulative` is the total number of vehicles cleared since
    # simulation start, so it MUST be non-decreasing across scenarios.
    scenarios = [
        # --- baseline & smooth demand ------------------------------------
        ("empty",              0, 30,   0,   0,   0,   0, 1.0),
        ("light-balanced",     0, 30,  10,  12,   3,   1, 1.0),
        ("moderate-balanced",  1, 25,  30,  30,  10,   5, 1.0),

        # --- directional load & imbalance --------------------------------
        ("heavy-ns-skew",      0, 30,  80,  10,  12,   2, 1.0),
        ("heavy-ew-skew",      1, 30,   5,  70,  15,   3, 1.0),

        # --- fairness stress: serve an empty approach while other loads ---
        ("fairness-starved",   0, 30,   0,  40,  20,  10, 1.0),

        # --- wait stress: 350 stopped * 1 s = 350 v-s > 300 v-s horizon --
        ("wait-saturated",     1, 20,  20,  20,  25, 350, 1.0),

        # --- throughput stress: +25 clears in one step (>10 soft cap) ----
        ("throughput-capped",  0, 30,  15,  15,  50,   5, 1.0),

        # --- zero-throughput step: cleared_cumulative unchanged ----------
        ("throughput-zero",    0, 20,  10,  10,  50,   3, 1.0),

        # --- sub-second step: 60 stopped * 0.5 s / 300 = 0.10 -----------
        ("dt-half-second",     1, 15,  20,  20,  50,  60, 0.5),

        # --- phase 3 == EW green; EW is empty while NS is loaded --------
        ("phase-3-ew-green",   3, 30,  30,   0,  50,   5, 1.0),
    ]

    header = (
        f"{'scenario':<20} {'ph':>3} {'dt':>5} {'v_ns':>5} {'v_ew':>5} "
        f"{'queue':>7} {'wait':>7} {'thru':>7} {'fair':>7} {'reward':>9}"
    )
    print(header)
    print("-" * len(header))

    results: Dict[str, Dict[str, Any]] = {}
    prev_cleared = 0
    for label, ph, dur, v_ns, v_ew, cleared, stopped, dt in scenarios:
        assert cleared >= prev_cleared, (
            f"'{label}': cleared_cumulative must be non-decreasing "
            f"({cleared} < {prev_cleared})"
        )
        prev_cleared = cleared

        sig.record_signal_state(INT, ph, dur, v_ns, v_ew)
        obs = sig.get_observation_space(INT)
        r = rew.compute(
            INT, obs,
            cleared_vehicles=cleared,
            stopped_vehicles=stopped,
            sim_dt=dt,
        )
        c = r['components']

        # Structural invariants: components and their weighted contributions
        # stay inside their expected bounds.
        for name in RewardCalculator.COMPONENTS:
            val = c[name]
            assert 0.0 <= val <= 1.0, (
                f"{label}: {name}={val} outside [0, 1]"
            )
        assert set(r['weighted']) == set(RewardCalculator.COMPONENTS), (
            f"{label}: weighted keys mismatch"
        )
        # Weighted sum must equal the reported scalar reward.
        assert abs(sum(r['weighted'].values()) - r['reward']) < 1e-12

        results[label] = r
        print(
            f"{label:<20} {ph:>3} {dt:>5.1f} {v_ns:>5} {v_ew:>5} "
            f"{c['queue_pressure']:>7.3f} {c['wait_penalty']:>7.3f} "
            f"{c['throughput_gain']:>7.3f} {c['fairness_penalty']:>7.3f} "
            f"{r['reward']:>9.4f}"
        )

    # ---------------------------------------------------------------- #
    # Scenario-specific correctness assertions
    # ---------------------------------------------------------------- #
    def comp(label: str, key: str) -> float:
        return results[label]['components'][key]

    # 1. Empty intersection -> every component exactly zero.
    assert all(
        v == 0.0 for v in results['empty']['components'].values()
    ), "empty scenario should yield zero components"

    # 2. Fairness fires when the green phase serves an empty approach
    #    while the opposing approach is loaded (NS green, NS empty).
    assert comp('fairness-starved', 'fairness_penalty') >= 0.99

    # 3. Fairness is exactly zero when the served approach is *not* behind.
    assert comp('heavy-ns-skew', 'fairness_penalty') == 0.0
    assert comp('heavy-ew-skew', 'fairness_penalty') == 0.0

    # 4. Wait penalty saturates at the configured horizon.
    assert comp('wait-saturated', 'wait_penalty') == 1.0

    # 5. Throughput is clamped to [0, 1]: large delta caps, zero delta floors.
    assert comp('throughput-capped', 'throughput_gain') == 1.0
    assert comp('throughput-zero',   'throughput_gain') == 0.0

    # 6. Wait penalty scales linearly with sim_dt (60 * 0.5 / 300 = 0.10).
    assert abs(comp('dt-half-second', 'wait_penalty') - 0.10) < 1e-9

    # 7. Phase 3 is EW green -> fairness fires when EW empty, NS loaded.
    assert comp('phase-3-ew-green', 'fairness_penalty') >= 0.99

    # 8. First compute() must NOT fabricate a throughput delta even when
    #    the caller's cumulative counter is already non-zero.
    sig2 = SignalCharacterization(num_intersections=1)
    rew2 = RewardCalculator(num_intersections=1)
    sig2.record_signal_state('int_x', 0, 30, 10, 10)
    obs2 = sig2.get_observation_space('int_x')

    first = rew2.compute(
        'int_x', obs2, cleared_vehicles=42, stopped_vehicles=0
    )
    assert first['components']['throughput_gain'] == 0.0, (
        "first step must baseline the throughput counter, not fabricate reward"
    )
    second = rew2.compute(
        'int_x', obs2, cleared_vehicles=45, stopped_vehicles=0
    )
    assert abs(second['components']['throughput_gain'] - 0.3) < 1e-9

    # 9. reset_episode() re-baselines throughput so a monotonic counter
    #    does not grant phantom reward across episodes.
    rew2.reset_episode('int_x')
    post = rew2.compute(
        'int_x', obs2, cleared_vehicles=60, stopped_vehicles=0
    )
    assert post['components']['throughput_gain'] == 0.0, (
        "post-reset first step must re-baseline, not fabricate reward"
    )

    # 10. Missing queue_ratio is derived from the NS fraction instead of
    #     silently implying maximal imbalance.
    obs_missing = {'vehicles_ns': 30, 'vehicles_ew': 30, 'phase': 0}
    r_missing = RewardCalculator().compute('int_y', obs_missing)
    expected_pressure = 0.6 * (60.0 / (2 * 50))   # balanced => imbalance 0
    assert abs(
        r_missing['components']['queue_pressure'] - expected_pressure
    ) < 1e-9

    # 11. Unknown weight keys are rejected loudly.
    try:
        RewardCalculator(weights={'bogus': 1.0})
    except ValueError:
        pass
    else:
        raise AssertionError("unknown weight keys must raise ValueError")

    # 12. DEFAULT_WEIGHTS is immutable so one caller cannot poison others.
    try:
        RewardCalculator.DEFAULT_WEIGHTS['queue'] = 99.0  # type: ignore[index]
    except TypeError:
        pass
    else:
        raise AssertionError("DEFAULT_WEIGHTS should be immutable")

    # 13. NaN / inf never crash and never propagate into components.
    for poison in (float('nan'), float('inf'), float('-inf')):
        r = RewardCalculator().compute(
            'int_nan',
            {'vehicles_ns': poison, 'vehicles_ew': 10, 'phase': 0},
            cleared_vehicles=poison,
            stopped_vehicles=poison,
            sim_dt=poison,
        )
        for name, v in r['components'].items():
            assert math.isfinite(v), f"{name} non-finite for poison={poison}"
            assert 0.0 <= v <= 1.0
        assert math.isfinite(r['reward'])

    # 14. Counter regression triggers the explicit rebaseline callback,
    #     not a silent swallow.
    fired = []
    rew3 = RewardCalculator(
        on_counter_regression=lambda *a: fired.append(a)
    )
    rew3.compute(
        'ix', {'vehicles_ns': 5, 'vehicles_ew': 5, 'phase': 0},
        cleared_vehicles=1000,
    )
    rew3.compute(
        'ix', {'vehicles_ns': 5, 'vehicles_ew': 5, 'phase': 0},
        cleared_vehicles=0,   # rollback
    )
    assert len(fired) == 1 and fired[0][1] == 1000 and fired[0][2] == 0, (
        f"expected exactly one regression callback with (prev=1000, now=0), "
        f"got {fired}"
    )

    # 15. Negative raw counts do not fabricate imbalance; fairness uses the
    #     clamped (non-negative) values.
    r = RewardCalculator().compute(
        'int_neg', {'vehicles_ns': -5, 'vehicles_ew': 10, 'phase': 0},
    )
    # NS treated as empty -> EW starved -> fairness fires at max.
    assert abs(r['components']['fairness_penalty'] - 1.0) < 1e-9
    # queue_pressure bounded by what v_ew alone justifies.
    expected_pressure = (
        0.6 * (10.0 / (2 * 50))     # load term
        + 0.4 * 1.0                  # full imbalance (0 vs 10)
    )
    assert abs(
        r['components']['queue_pressure'] - expected_pressure
    ) < 1e-9

    print("\nAll scenario and regression assertions passed.")

    # ---------------------------------------------------------------- #
    # Aggregate metrics (captured BEFORE reset so they are non-trivial)
    # ---------------------------------------------------------------- #
    print("\n--- Signal metrics ---")
    print(sig.get_metrics())
    print("\n--- Reward metrics ---")
    print(rew.get_metrics())
    print(f"\nEpisode return ({INT}): {rew.get_episode_return(INT):.4f}")
    print(f"Last step reward ({INT}): {rew.get_step_reward(INT):.4f}")

    # ---------------------------------------------------------------- #
    # reset_episode sanity check
    # ---------------------------------------------------------------- #
    rew.reset_episode(INT)
    assert rew.get_episode_return(INT) == 0.0, (
        "reset_episode did not zero the episode return"
    )
    print(f"reset_episode({INT}) -> episode return zeroed.")
