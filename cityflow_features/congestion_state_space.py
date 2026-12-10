#!/usr/bin/env python3
"""
Congestion discretization utilities for training environments.

This module provides a family of small, dependency-free building blocks
for turning continuous congestion readings in ``[0, 1]`` into discrete
state trajectories suitable for reinforcement learning, planning, and
analysis.

Public classes
--------------
``CongestionDiscretizer``
    Pure, stateless converter from continuous readings to discrete
    states.  Not a state machine; useful on its own.

``CongestionStateSpace``
    The canonical, backwards-compatible state space.  Tracks history,
    transitions, and aggregate metrics.

``AdaptiveCongestionStateSpace``
    Variant whose cut points are recomputed from observed quantiles so
    that the empirical distribution stays balanced over time.

``CongestionHysteresisStateSpace``
    Variant that requires a reading to remain in the neighbouring band
    for ``dwell`` observations before committing to the change.  Useful
    to suppress flapping near boundaries.

``RollingCongestionWindow``
    A bounded observation window with rolling statistics (mean,
    variance, min, max, and discretized mode).

``CongestionHistogram``
    Simple histogram helper over discretized states.

``CongestionTransitionAnalyzer``
    Markov-style analysis of a recorded state trajectory: stationary
    distribution, entropy rate, most likely next states, etc.

``CongestionStateSpaceBuilder``
    Fluent builder for ``CongestionStateSpace`` (handy for tests and
    configuration files).

``CongestionSnapshot``
    Immutable snapshot of ``CongestionStateSpace`` metrics.

Public helpers
--------------
``make_state_space``
    Convenience factory.

``make_discretizer``
    Convenience factory.

``to_dict`` / ``from_dict`` / ``to_json`` / ``from_json``
    Serialization.

Compatibility
-------------
The core class ``CongestionStateSpace`` retains every public attribute
and method from the original implementation, plus the following new
methods: ``state_bounds``, ``get_transition_matrix``,
``get_transition_probabilities``, ``snapshot``, ``__len__``,
``__repr__``.

Notes
-----
* All numeric validation is centralized in ``_coerce_real`` so error
  messages remain consistent across classes.
* The module deliberately avoids third-party dependencies so it can be
  imported from constrained training environments.
* Every class is covered by the test suite in the ``__main__`` block
  (executable with ``python congestion_state_space.py --test``).
"""

from __future__ import annotations

import json
import math
import statistics
from bisect import bisect_right
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from numbers import Integral
from types import MappingProxyType
from typing import (
    Any,
    Deque,
    Dict,
    Iterable,
    Iterator,
    List,
    Mapping,
    Optional,
    Tuple,
)

__all__ = [
    "CongestionSnapshot",
    "CongestionDiscretizer",
    "CongestionStateSpace",
    "AdaptiveCongestionStateSpace",
    "CongestionHysteresisStateSpace",
    "RollingCongestionWindow",
    "CongestionHistogram",
    "CongestionTransitionAnalyzer",
    "CongestionStateSpaceBuilder",
    "make_state_space",
    "make_discretizer",
    "to_dict",
    "from_dict",
    "to_json",
    "from_json",
]

Transition = Tuple[int, int]


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

DEFAULT_LEVEL_NAMES: Tuple[str, ...] = (
    "FREE",
    "LIGHT",
    "MODERATE",
    "HEAVY",
    "SEVERE",
)

DEFAULT_BOUNDARIES: Tuple[float, ...] = (0.2, 0.4, 0.6, 0.8)

MIN_CONGESTION: float = 0.0
MAX_CONGESTION: float = 1.0

_INVALID_STATE_NAME = "UNKNOWN"


# ---------------------------------------------------------------------------
# Low-level validation helpers
# ---------------------------------------------------------------------------


def _coerce_real(value: Any, name: str) -> float:
    """Convert ``value`` to ``float`` while rejecting non-real inputs.

    Booleans, strings, and byte strings are explicitly rejected even
    though ``float()`` would happily accept them (``float(True) == 1.0``,
    ``float("0.5") == 0.5``).  NumPy scalars, ``Decimal``, ``Fraction``
    and plain ``int``/``float`` are accepted.

    Parameters
    ----------
    value:
        The candidate value.
    name:
        Human-readable name used in error messages.

    Returns
    -------
    float
        The converted value.

    Raises
    ------
    TypeError
        If ``value`` cannot be interpreted as a real number, or is a
        ``bool`` / ``str`` / ``bytes``.
    """
    if isinstance(value, (bool, str, bytes)):
        raise TypeError(f"{name} must be a real number")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number") from exc


def _coerce_congestion(value: Any, name: str = "congestion_value") -> float:
    """Convert and validate a congestion reading in ``[0, 1]``.

    Parameters
    ----------
    value:
        The candidate reading.
    name:
        Human-readable name used in error messages.

    Returns
    -------
    float
        The validated value in ``[0, 1]``.

    Raises
    ------
    TypeError
        If ``value`` is not a real number.
    ValueError
        If ``value`` is non-finite or outside ``[0, 1]``.
    """
    numeric = _coerce_real(value, name)
    if not math.isfinite(numeric):
        raise ValueError(f"{name} must be finite")
    if not MIN_CONGESTION <= numeric <= MAX_CONGESTION:
        raise ValueError(f"{name} must be between 0 and 1")
    return numeric


def _coerce_levels(levels: Any) -> int:
    """Validate a ``levels`` argument and return it as ``int``."""
    if isinstance(levels, bool) or not isinstance(levels, Integral):
        raise TypeError("levels must be an integer")
    levels = int(levels)
    if levels < 1:
        raise ValueError("levels must be at least 1")
    return levels


def _coerce_level_names(
    levels: int, level_names: Optional[Iterable[str]]
) -> List[str]:
    """Validate and normalize ``level_names``.

    When ``None``, the canonical names are used and padded with
    ``LEVEL_<i>`` beyond the built-in five.
    """
    if level_names is None:
        return [
            DEFAULT_LEVEL_NAMES[index]
            if index < len(DEFAULT_LEVEL_NAMES)
            else f"LEVEL_{index}"
            for index in range(levels)
        ]

    if isinstance(level_names, (str, bytes)):
        raise TypeError("level_names must be an iterable of strings")

    names = list(level_names)
    if len(names) != levels:
        raise ValueError("level_names must contain exactly levels entries")
    if any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("level_names entries must be non-empty strings")
    return names


def _coerce_boundaries(
    levels: int, boundaries: Optional[Iterable[float]]
) -> Tuple[float, ...]:
    """Validate and normalize explicit cut points.

    ``None`` selects the canonical five-level boundaries for
    ``levels == 5`` and *uniform binning* otherwise.  Any explicitly
    supplied iterable is validated and its length must equal
    ``levels - 1``.
    """
    if boundaries is None:
        if levels == len(DEFAULT_BOUNDARIES) + 1:
            return DEFAULT_BOUNDARIES
        return ()

    if isinstance(boundaries, (str, bytes)):
        raise TypeError("boundaries must be an iterable of real numbers")

    values = tuple(
        _coerce_real(value, "boundaries entry") for value in boundaries
    )

    expected = levels - 1
    if len(values) != expected:
        raise ValueError(
            f"boundaries must contain exactly {expected} entries "
            f"for {levels} levels"
        )

    if any(not math.isfinite(value) for value in values):
        raise ValueError("boundaries must be finite")
    if any(value <= 0.0 or value >= 1.0 for value in values):
        raise ValueError("boundaries must be strictly between 0 and 1")
    if any(left >= right for left, right in zip(values, values[1:])):
        raise ValueError("boundaries must be strictly increasing")
    return values


def _coerce_dwell(dwell: Any) -> int:
    """Validate a hysteresis dwell count."""
    if isinstance(dwell, bool) or not isinstance(dwell, Integral):
        raise TypeError("dwell must be an integer")
    dwell = int(dwell)
    if dwell < 1:
        raise ValueError("dwell must be at least 1")
    return dwell


def _coerce_window_size(window: Any) -> int:
    """Validate a rolling window size."""
    if isinstance(window, bool) or not isinstance(window, Integral):
        raise TypeError("window must be an integer")
    window = int(window)
    if window < 1:
        raise ValueError("window must be at least 1")
    return window


def _is_valid_state(state: Any, levels: int) -> bool:
    """Return ``True`` if ``state`` is an integer in ``[0, levels)``."""
    return (
        isinstance(state, Integral)
        and not isinstance(state, bool)
        and 0 <= int(state) < levels
    )


# ---------------------------------------------------------------------------
# Snapshot dataclass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CongestionSnapshot:
    """Immutable snapshot of a congestion state space.

    Instances of this class are hashable and cheap to store in logs or
    replay buffers.  Use :meth:`CongestionStateSpace.snapshot` to build
    one from a live state space.
    """

    levels: int
    level_names: Tuple[str, ...]
    boundaries: Tuple[float, ...]
    observation_count: int
    current_state: int
    current_state_name: str
    distribution: Mapping[int, int]
    probabilities: Mapping[int, float]
    transition_total: int
    transition_unique: int
    most_common_state: int
    most_common_state_name: str

    def __post_init__(self) -> None:
        """Freeze mutable mapping fields and keep snapshot data immutable."""
        object.__setattr__(
            self,
            "distribution",
            MappingProxyType(dict(self.distribution)),
        )
        object.__setattr__(
            self,
            "probabilities",
            MappingProxyType(dict(self.probabilities)),
        )

    def __hash__(self) -> int:
        """Return a stable hash for a fully initialized snapshot."""
        return hash(
            (
                self.levels,
                self.level_names,
                self.boundaries,
                self.observation_count,
                self.current_state,
                self.current_state_name,
                tuple(sorted(self.distribution.items())),
                tuple(sorted(self.probabilities.items())),
                self.transition_total,
                self.transition_unique,
                self.most_common_state,
                self.most_common_state_name,
            )
        )

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------
    def name_for(self, state: int) -> str:
        """Return the name for ``state`` or ``UNKNOWN``."""
        if _is_valid_state(state, self.levels):
            return self.level_names[int(state)]
        return _INVALID_STATE_NAME

    def probability(self, state: int) -> float:
        """Return the empirical probability of ``state`` (0.0 if unseen)."""
        return float(self.probabilities.get(state, 0.0))

    def count(self, state: int) -> int:
        """Return the observation count for ``state``."""
        return int(self.distribution.get(state, 0))

    def as_dict(self) -> Dict[str, Any]:
        """Return a JSON-friendly dict representation."""
        return {
            "levels": self.levels,
            "level_names": list(self.level_names),
            "boundaries": list(self.boundaries),
            "observation_count": self.observation_count,
            "current_state": self.current_state,
            "current_state_name": self.current_state_name,
            "distribution": dict(self.distribution),
            "probabilities": dict(self.probabilities),
            "transition_total": self.transition_total,
            "transition_unique": self.transition_unique,
            "most_common_state": self.most_common_state,
            "most_common_state_name": self.most_common_state_name,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CongestionSnapshot":
        """Reconstruct a snapshot from ``as_dict()`` output."""
        return cls(
            levels=int(payload["levels"]),
            level_names=tuple(payload["level_names"]),
            boundaries=tuple(float(v) for v in payload["boundaries"]),
            observation_count=int(payload["observation_count"]),
            current_state=int(payload["current_state"]),
            current_state_name=str(payload["current_state_name"]),
            distribution={
                int(k): int(v)
                for k, v in payload["distribution"].items()
            },
            probabilities={
                int(k): float(v)
                for k, v in payload["probabilities"].items()
            },
            transition_total=int(payload["transition_total"]),
            transition_unique=int(payload["transition_unique"]),
            most_common_state=int(payload["most_common_state"]),
            most_common_state_name=str(payload["most_common_state_name"]),
        )


# ---------------------------------------------------------------------------
# CongestionDiscretizer — pure, stateless
# ---------------------------------------------------------------------------


class CongestionDiscretizer:
    """Stateless converter from congestion readings to discrete states.

    This is the pure part of :class:`CongestionStateSpace` extracted into
    its own class.  It is useful when the caller does not want to track
    history or transitions.

    Parameters
    ----------
    levels:
        Number of discrete levels (>= 1).
    level_names:
        Optional names for each level.
    boundaries:
        Optional cut points.  ``None`` selects defaults.
    """

    def __init__(
        self,
        levels: int = 5,
        level_names: Optional[Iterable[str]] = None,
        boundaries: Optional[Iterable[float]] = None,
    ) -> None:
        self.levels: int = _coerce_levels(levels)
        self.level_names: List[str] = _coerce_level_names(
            self.levels, level_names
        )
        self.boundaries: Tuple[float, ...] = _coerce_boundaries(
            self.levels, boundaries
        )

    # ------------------------------------------------------------------
    def discretize(self, congestion_value: float) -> int:
        """Map a reading in ``[0, 1]`` to a discrete state."""
        value = _coerce_congestion(congestion_value)
        if self.boundaries:
            state = bisect_right(self.boundaries, value)
            return min(state, self.levels - 1)
        return min(int(value * self.levels), self.levels - 1)

    def name_for(self, state: int) -> str:
        """Return the name of ``state`` or ``UNKNOWN``."""
        if _is_valid_state(state, self.levels):
            return self.level_names[int(state)]
        return _INVALID_STATE_NAME

    def state_bounds(self, state: int) -> Tuple[float, float]:
        """Return the half-open interval ``[low, high)`` for ``state``."""
        if not _is_valid_state(state, self.levels):
            raise ValueError(f"state must be in [0, {self.levels})")
        state = int(state)
        if self.boundaries:
            low = 0.0 if state == 0 else self.boundaries[state - 1]
            high = (
                1.0
                if state == self.levels - 1
                else self.boundaries[state]
            )
            return low, high
        return state / self.levels, (state + 1) / self.levels

    def representative(self, state: int) -> float:
        """Return the midpoint of ``state``'s interval."""
        low, high = self.state_bounds(state)
        return 0.5 * (low + high)

    def __call__(self, congestion_value: float) -> int:
        return self.discretize(congestion_value)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(levels={self.levels}, "
            f"level_names={self.level_names!r}, "
            f"boundaries={self.boundaries!r})"
        )


# ---------------------------------------------------------------------------
# CongestionStateSpace — the canonical state machine
# ---------------------------------------------------------------------------


class CongestionStateSpace:
    """Track and discretize congestion observations.

    The class stores the full discretized history, the count of
    transitions between consecutive states, and incremental state
    counts, and exposes them through :meth:`get_metrics` and
    :meth:`snapshot`.

    Parameters
    ----------
    levels:
        Number of discrete states.
    level_names:
        Optional iterable of ``levels`` non-empty names.
    boundaries:
        Optional iterable of ``levels - 1`` strictly increasing cut
        points in ``(0, 1)``.  ``None`` selects canonical boundaries for
        ``levels == 5``, otherwise uniform binning.
    """

    DEFAULT_LEVEL_NAMES = DEFAULT_LEVEL_NAMES
    DEFAULT_BOUNDARIES = DEFAULT_BOUNDARIES

    def __init__(
        self,
        levels: int = 5,
        level_names: Optional[Iterable[str]] = None,
        boundaries: Optional[Iterable[float]] = None,
    ) -> None:
        self.levels: int = _coerce_levels(levels)
        self.level_names: List[str] = _coerce_level_names(
            self.levels, level_names
        )
        self.boundaries: Tuple[float, ...] = _coerce_boundaries(
            self.levels, boundaries
        )

        self.congestion_levels_history: List[int] = []
        self.state_transitions: Dict[Transition, int] = defaultdict(int)
        self.current_state: int = 0
        self._has_current_state: bool = False

        self._state_counts: List[int] = [0] * self.levels
        self._observation_count: int = 0

    # ------------------------------------------------------------------
    # Core state updates
    # ------------------------------------------------------------------
    def discretize_congestion(self, congestion_value: float) -> int:
        """Convert a congestion reading in ``[0, 1]`` to a discrete state."""
        value = _coerce_congestion(congestion_value)
        if self.boundaries:
            state = bisect_right(self.boundaries, value)
            return min(state, self.levels - 1)
        return min(int(value * self.levels), self.levels - 1)

    def update_state(self, congestion_value: float) -> int:
        """Add an observation and return its discrete state."""
        new_state = self.discretize_congestion(congestion_value)
        self.congestion_levels_history.append(new_state)
        self._state_counts[new_state] += 1
        self._observation_count += 1

        if self._has_current_state:
            self.state_transitions[(self.current_state, new_state)] += 1

        self.current_state = new_state
        self._has_current_state = True
        return new_state

    def reset(self) -> None:
        """Clear observations and transitions, preserving configuration."""
        self.congestion_levels_history.clear()
        self.state_transitions.clear()
        self.current_state = 0
        self._has_current_state = False
        self._state_counts = [0] * self.levels
        self._observation_count = 0

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------
    def get_state_name(self, state: int) -> str:
        """Return the name for ``state`` or ``UNKNOWN`` if invalid."""
        if _is_valid_state(state, self.levels):
            return self.level_names[int(state)]
        return _INVALID_STATE_NAME

    def state_bounds(self, state: int) -> Tuple[float, float]:
        """Return the half-open interval ``[low, high)`` for ``state``.

        The last state is closed on the right, matching
        :meth:`discretize_congestion`.
        """
        if not _is_valid_state(state, self.levels):
            raise ValueError(
                f"state must be an integer in [0, {self.levels})"
            )
        state = int(state)
        if self.boundaries:
            low = 0.0 if state == 0 else self.boundaries[state - 1]
            high = (
                1.0
                if state == self.levels - 1
                else self.boundaries[state]
            )
            return low, high
        return state / self.levels, (state + 1) / self.levels

    def get_metrics(self) -> Dict[str, Any]:
        """Return summary metrics for all observations so far."""
        counts = list(self._state_counts)
        observations = self._observation_count

        if observations:
            most_common_state = counts.index(max(counts))
            most_common_name = self.get_state_name(most_common_state)
        else:
            most_common_state = 0
            most_common_name = _INVALID_STATE_NAME

        distribution = {
            state: count for state, count in enumerate(counts) if count
        }
        probabilities = (
            {
                state: count / observations
                for state, count in distribution.items()
            }
            if observations
            else {}
        )

        return {
            "congestion_state_space_levels": self.levels,
            "congestion_level_names": list(self.level_names),
            "congestion_boundaries": list(self.boundaries),
            "congestion_observation_count": observations,
            "congestion_total_state_transitions": sum(
                self.state_transitions.values()
            ),
            "congestion_unique_state_transitions": len(
                self.state_transitions
            ),
            "congestion_current_state": self.current_state,
            "congestion_current_state_name": self.get_state_name(
                self.current_state
            ),
            "congestion_state_distribution": distribution,
            "congestion_state_probabilities": probabilities,
            "congestion_most_common_state": most_common_state,
            "congestion_most_common_state_name": most_common_name,
        }

    def get_transition_matrix(self) -> List[List[int]]:
        """Return the ``levels x levels`` matrix of transition counts."""
        matrix = [[0] * self.levels for _ in range(self.levels)]
        for (src, dst), count in self.state_transitions.items():
            if 0 <= src < self.levels and 0 <= dst < self.levels:
                matrix[src][dst] = count
        return matrix

    def get_transition_probabilities(self) -> List[List[float]]:
        """Return row-normalized transition probabilities."""
        row_totals = [0] * self.levels
        for transition, count in self.state_transitions.items():
            src = transition[0]
            if 0 <= src < self.levels:
                row_totals[src] += count

        probabilities = [[0.0] * self.levels for _ in range(self.levels)]
        for (src, dst), count in self.state_transitions.items():
            if (
                0 <= src < self.levels
                and 0 <= dst < self.levels
                and row_totals[src]
            ):
                probabilities[src][dst] = count / row_totals[src]
        return probabilities

    def snapshot(self) -> CongestionSnapshot:
        """Return an immutable snapshot of the current state."""
        metrics = self.get_metrics()
        return CongestionSnapshot(
            levels=self.levels,
            level_names=tuple(self.level_names),
            boundaries=tuple(self.boundaries),
            observation_count=metrics["congestion_observation_count"],
            current_state=metrics["congestion_current_state"],
            current_state_name=metrics["congestion_current_state_name"],
            distribution=dict(metrics["congestion_state_distribution"]),
            probabilities=dict(metrics["congestion_state_probabilities"]),
            transition_total=metrics["congestion_total_state_transitions"],
            transition_unique=metrics[
                "congestion_unique_state_transitions"
            ],
            most_common_state=metrics["congestion_most_common_state"],
            most_common_state_name=metrics[
                "congestion_most_common_state_name"
            ],
        )

    # ------------------------------------------------------------------
    # Dunders
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return self._observation_count

    def __iter__(self) -> Iterator[int]:
        return iter(self.congestion_levels_history)

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(levels={self.levels}, "
            f"level_names={self.level_names!r}, "
            f"boundaries={self.boundaries!r}, "
            f"observations={self._observation_count})"
        )


# ---------------------------------------------------------------------------
# AdaptiveCongestionStateSpace
# ---------------------------------------------------------------------------


class AdaptiveCongestionStateSpace(CongestionStateSpace):
    """A congestion state space whose boundaries adapt to observations.

    The cut points are recomputed from the empirical quantiles of a
    bounded sliding window of raw readings.  The class falls back to
    *uniform* boundaries until at least ``min_observations`` readings
    have been collected.

    Parameters
    ----------
    levels:
        Number of discrete states.
    level_names:
        Optional names.
    initial_boundaries:
        Cut points used before the first adaptation.  ``None`` selects
        canonical or uniform boundaries.
    window:
        Number of recent raw readings used to compute quantiles.
    min_observations:
        Minimum number of buffered readings required to adapt.
    """

    def __init__(
        self,
        levels: int = 5,
        level_names: Optional[Iterable[str]] = None,
        initial_boundaries: Optional[Iterable[float]] = None,
        window: int = 256,
        min_observations: int = 16,
    ) -> None:
        super().__init__(
            levels=levels,
            level_names=level_names,
            boundaries=initial_boundaries,
        )
        self.window: int = _coerce_window_size(window)
        if (
            isinstance(min_observations, bool)
            or not isinstance(min_observations, Integral)
        ):
            raise TypeError("min_observations must be an integer")
        min_observations = int(min_observations)
        if min_observations < 1:
            raise ValueError("min_observations must be at least 1")
        self.min_observations: int = min_observations

        self._raw_buffer: Deque[float] = deque(maxlen=self.window)

    # ------------------------------------------------------------------
    def update_state(self, congestion_value: float) -> int:
        """Add an observation, maybe re-adapt, and return the state."""
        # Discretize with the currently-active boundaries first, then
        # buffer the *validated* value and attempt adaptation.  We reuse
        # the coerced value from a single call to ``_coerce_congestion``
        # to avoid validating the caller's argument twice.
        value = _coerce_congestion(congestion_value)
        state = self.discretize_congestion(value)

        self.congestion_levels_history.append(state)
        self._state_counts[state] += 1
        self._observation_count += 1

        if self._has_current_state:
            self.state_transitions[(self.current_state, state)] += 1
        self.current_state = state
        self._has_current_state = True

        self._raw_buffer.append(value)
        self._maybe_adapt()
        return state

    def _maybe_adapt(self) -> None:
        """Recompute boundaries from the current window, if possible."""
        if len(self._raw_buffer) < self.min_observations:
            return
        if self.levels < 2:
            return
        quantiles = [
            (i / self.levels) for i in range(1, self.levels)
        ]
        sorted_values = sorted(self._raw_buffer)
        n = len(sorted_values)
        new_boundaries: List[float] = []
        for q in quantiles:
            # Linear interpolation between adjacent order statistics.
            pos = q * (n - 1)
            lo = int(math.floor(pos))
            hi = min(lo + 1, n - 1)
            frac = pos - lo
            value = (
                sorted_values[lo] * (1 - frac)
                + sorted_values[hi] * frac
            )
            new_boundaries.append(value)
        # Enforce strict monotonicity and clamp into (eps, 1 - eps).
        eps = 1e-9
        clamped: List[float] = []
        for value in new_boundaries:
            clamped_value = min(max(value, eps), 1.0 - eps)
            if clamped and clamped_value <= clamped[-1]:
                clamped_value = min(clamped[-1] + eps, 1.0 - eps)
            clamped.append(clamped_value)
        self.boundaries = tuple(clamped)

    def reset(self) -> None:
        super().reset()
        self._raw_buffer.clear()

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(levels={self.levels}, "
            f"window={self.window}, "
            f"min_observations={self.min_observations}, "
            f"boundaries={self.boundaries!r}, "
            f"observations={self._observation_count})"
        )


# ---------------------------------------------------------------------------
# CongestionHysteresisStateSpace
# ---------------------------------------------------------------------------


class CongestionHysteresisStateSpace(CongestionStateSpace):
    """Congestion state space with hysteresis (debouncing).

    When a reading discretizes to a state different from the current
    one, the new state only takes effect after ``dwell`` consecutive
    observations in the *same* target state.  Intermediate noisy
    readings reset the counter.  The recorded history stores the
    *committed* state.

    Parameters
    ----------
    levels, level_names, boundaries:
        Same as :class:`CongestionStateSpace`.
    dwell:
        Number of consecutive observations required before committing.
    """

    def __init__(
        self,
        levels: int = 5,
        level_names: Optional[Iterable[str]] = None,
        boundaries: Optional[Iterable[float]] = None,
        dwell: int = 2,
    ) -> None:
        super().__init__(
            levels=levels, level_names=level_names, boundaries=boundaries
        )
        self.dwell: int = _coerce_dwell(dwell)
        self._candidate_state: Optional[int] = None
        self._candidate_count: int = 0

    # ------------------------------------------------------------------
    def update_state(self, congestion_value: float) -> int:
        raw_state = self.discretize_congestion(congestion_value)

        # Case 1: first-ever observation — commit and *record* it.
        if not self._has_current_state:
            self._commit(raw_state)
            self._record(committed=raw_state)
            self._candidate_state = None
            self._candidate_count = 0
            return raw_state

        # Case 2: matches the current committed state — no change.
        if raw_state == self.current_state:
            self._candidate_state = None
            self._candidate_count = 0
            self._record(committed=self.current_state)
            return self.current_state

        # Case 3: candidate tracking.
        if raw_state == self._candidate_state:
            self._candidate_count += 1
        else:
            self._candidate_state = raw_state
            self._candidate_count = 1

        # Case 3a: committed after ``dwell`` consecutive votes — record it.
        if self._candidate_count >= self.dwell:
            self._commit(raw_state)
            self._record(committed=raw_state)
            self._candidate_state = None
            self._candidate_count = 0
            return raw_state

        # Case 3b: still waiting — record the *current* committed state.
        self._record(committed=self.current_state)
        return self.current_state

    # ------------------------------------------------------------------
    def _commit(self, state: int) -> None:
        """Move ``current_state`` to ``state`` and record the transition.

        Recording of the *observation* (history + counts) is the caller's
        responsibility, so that every call to :meth:`update_state` records
        exactly once.
        """
        if self._has_current_state and state != self.current_state:
            self.state_transitions[(self.current_state, state)] += 1
        self.current_state = state
        self._has_current_state = True

    def _record(self, committed: int) -> None:
        """Record one observation of ``committed`` in history and counts."""
        self.congestion_levels_history.append(committed)
        self._state_counts[committed] += 1
        self._observation_count += 1

    def reset(self) -> None:
        super().reset()
        self._candidate_state = None
        self._candidate_count = 0

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(levels={self.levels}, "
            f"dwell={self.dwell}, "
            f"boundaries={self.boundaries!r}, "
            f"observations={self._observation_count})"
        )


# ---------------------------------------------------------------------------
# RollingCongestionWindow
# ---------------------------------------------------------------------------


class RollingCongestionWindow:
    """A bounded sliding window of congestion readings.

    Tracks the last ``window`` readings and exposes rolling statistics:
    mean, variance, min, max, and the discrete state produced by an
    attached :class:`CongestionDiscretizer`.

    Parameters
    ----------
    window:
        Maximum number of retained readings.
    discretizer:
        Optional discretizer used to compute :attr:`mode_state`.  If
        ``None``, a default 5-level discretizer is constructed.
    """

    def __init__(
        self,
        window: int = 64,
        discretizer: Optional[CongestionDiscretizer] = None,
    ) -> None:
        self.window: int = _coerce_window_size(window)
        self.discretizer: CongestionDiscretizer = (
            discretizer
            if discretizer is not None
            else CongestionDiscretizer()
        )
        self._values: Deque[float] = deque(maxlen=self.window)

    # ------------------------------------------------------------------
    def add(self, congestion_value: float) -> None:
        """Add a new reading to the window."""
        value = _coerce_congestion(congestion_value)
        self._values.append(value)

    def extend(self, values: Iterable[float]) -> None:
        """Add several readings, preserving order."""
        for value in values:
            self.add(value)

    def clear(self) -> None:
        """Drop all retained readings."""
        self._values.clear()

    def __len__(self) -> int:
        return len(self._values)

    def __iter__(self) -> Iterator[float]:
        return iter(self._values)

    def values(self) -> List[float]:
        """Return a shallow copy of the retained readings."""
        return list(self._values)

    @property
    def full(self) -> bool:
        """``True`` once ``window`` readings have been collected."""
        return len(self._values) >= self.window

    @property
    def mean(self) -> float:
        return statistics.fmean(self._values) if self._values else 0.0

    @property
    def variance(self) -> float:
        if len(self._values) < 2:
            return 0.0
        return statistics.fmean(
            (value - self.mean) ** 2 for value in self._values
        )

    @property
    def stdev(self) -> float:
        return math.sqrt(self.variance)

    @property
    def minimum(self) -> float:
        return min(self._values) if self._values else 0.0

    @property
    def maximum(self) -> float:
        return max(self._values) if self._values else 0.0

    @property
    def mode_state(self) -> int:
        """Most frequent discretized state within the window."""
        if not self._values:
            return 0
        counts = Counter(
            self.discretizer.discretize(v) for v in self._values
        )
        return counts.most_common(1)[0][0]

    def summary(self) -> Dict[str, float]:
        """Return a dict of rolling statistics."""
        return {
            "count": len(self._values),
            "mean": self.mean,
            "variance": self.variance,
            "stdev": self.stdev,
            "min": self.minimum,
            "max": self.maximum,
        }

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(window={self.window}, "
            f"count={len(self._values)}, mean={self.mean:.3f})"
        )


# ---------------------------------------------------------------------------
# CongestionHistogram
# ---------------------------------------------------------------------------


class CongestionHistogram:
    """Simple histogram over discretized congestion states."""

    def __init__(self, levels: int = 5) -> None:
        self.levels: int = _coerce_levels(levels)
        self._counts: List[int] = [0] * self.levels
        self._total: int = 0

    def add(self, state: int) -> None:
        if not _is_valid_state(state, self.levels):
            raise ValueError(f"state must be in [0, {self.levels})")
        self._counts[int(state)] += 1
        self._total += 1

    def add_many(self, states: Iterable[int]) -> None:
        for state in states:
            self.add(state)

    def reset(self) -> None:
        self._counts = [0] * self.levels
        self._total = 0

    def counts(self) -> List[int]:
        return list(self._counts)

    def probabilities(self) -> List[float]:
        if not self._total:
            return [0.0] * self.levels
        return [count / self._total for count in self._counts]

    def mode(self) -> int:
        if not self._total:
            return 0
        return self._counts.index(max(self._counts))

    @property
    def total(self) -> int:
        return self._total

    def __len__(self) -> int:
        return self._total

    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}(levels={self.levels}, "
            f"counts={self._counts})"
        )


# ---------------------------------------------------------------------------
# CongestionTransitionAnalyzer
# ---------------------------------------------------------------------------


class CongestionTransitionAnalyzer:
    """Analyze a discrete state trajectory as a Markov chain.

    Parameters
    ----------
    levels:
        Number of states.
    trajectory:
        Optional initial trajectory (sequence of integer states).
    """

    def __init__(
        self,
        levels: int = 5,
        trajectory: Optional[Iterable[int]] = None,
    ) -> None:
        self.levels: int = _coerce_levels(levels)
        self._transitions: Dict[Transition, int] = defaultdict(int)
        self._state_counts: List[int] = [0] * self.levels
        self._last_state: Optional[int] = None
        self._length: int = 0
        if trajectory is not None:
            self.add_trajectory(trajectory)

    # ------------------------------------------------------------------
    def add_state(self, state: int) -> None:
        if not _is_valid_state(state, self.levels):
            raise ValueError(f"state must be in [0, {self.levels})")
        state = int(state)
        self._state_counts[state] += 1
        self._length += 1
        if self._last_state is not None:
            self._transitions[(self._last_state, state)] += 1
        self._last_state = state

    def add_trajectory(self, trajectory: Iterable[int]) -> None:
        for state in trajectory:
            self.add_state(state)

    def reset(self) -> None:
        self._transitions.clear()
        self._state_counts = [0] * self.levels
        self._last_state = None
        self._length = 0

    # ------------------------------------------------------------------
    def transition_matrix(self) -> List[List[int]]:
        matrix = [[0] * self.levels for _ in range(self.levels)]
        for (src, dst), count in self._transitions.items():
            matrix[src][dst] = count
        return matrix

    def transition_probabilities(self) -> List[List[float]]:
        totals = [0] * self.levels
        for transition, count in self._transitions.items():
            src = transition[0]
            totals[src] += count
        matrix = [[0.0] * self.levels for _ in range(self.levels)]
        for (src, dst), count in self._transitions.items():
            if totals[src]:
                matrix[src][dst] = count / totals[src]
        return matrix

    def stationary_distribution(
        self, iterations: int = 200, tolerance: float = 1e-9
    ) -> List[float]:
        """Iterative power-method approximation of the stationary law."""
        if self._length == 0:
            return [1.0 / self.levels] * self.levels
        probs = [count / self._length for count in self._state_counts]
        matrix = self.transition_probabilities()
        for _ in range(iterations):
            new = [0.0] * self.levels
            for src in range(self.levels):
                p = probs[src]
                if p == 0.0:
                    continue
                row = matrix[src]
                for dst in range(self.levels):
                    if row[dst]:
                        new[dst] += p * row[dst]
            delta = sum(abs(a - b) for a, b in zip(new, probs))
            probs = new
            if delta < tolerance:
                break
        total = sum(probs)
        if total > 0:
            probs = [p / total for p in probs]
        return probs

    def entropy_rate(self) -> float:
        """Entropy of the transition distribution, weighted by visits."""
        matrix = self.transition_probabilities()
        totals = [sum(row) for row in matrix]
        state_weights = [
            (self._state_counts[i] / self._length) if self._length else 0.0
            for i in range(self.levels)
        ]
        rate = 0.0
        for src in range(self.levels):
            if totals[src] == 0 or state_weights[src] == 0:
                continue
            row_entropy = 0.0
            for p in matrix[src]:
                if p > 0:
                    row_entropy -= p * math.log(p)
            rate += state_weights[src] * row_entropy
        return rate

    def most_likely_next(self, state: int) -> Optional[int]:
        """Return the most likely next state from ``state``, if any."""
        if not _is_valid_state(state, self.levels):
            raise ValueError(f"state must be in [0, {self.levels})")
        row = self.transition_matrix()[int(state)]
        total = sum(row)
        if total == 0:
            return None
        return row.index(max(row))

    def summary(self) -> Dict[str, Any]:
        return {
            "length": self._length,
            "state_counts": list(self._state_counts),
            "transition_matrix": self.transition_matrix(),
            "stationary_distribution": self.stationary_distribution(),
            "entropy_rate": self.entropy_rate(),
        }

    def __len__(self) -> int:
        return self._length


# ---------------------------------------------------------------------------
# CongestionStateSpaceBuilder
# ---------------------------------------------------------------------------


class CongestionStateSpaceBuilder:
    """Fluent builder for :class:`CongestionStateSpace`.

    Example
    -------
    >>> space = (
    ...     CongestionStateSpaceBuilder()
    ...     .with_levels(5)
    ...     .with_boundaries([0.1, 0.35, 0.6, 0.85])
    ...     .build()
    ... )
    """

    def __init__(self) -> None:
        self._levels: int = 5
        self._level_names: Optional[Iterable[str]] = None
        self._boundaries: Optional[Iterable[float]] = None

    def with_levels(self, levels: int) -> "CongestionStateSpaceBuilder":
        self._levels = _coerce_levels(levels)
        return self

    def with_level_names(
        self, names: Iterable[str]
    ) -> "CongestionStateSpaceBuilder":
        self._level_names = list(names)
        return self

    def with_boundaries(
        self, boundaries: Iterable[float]
    ) -> "CongestionStateSpaceBuilder":
        self._boundaries = list(boundaries)
        return self

    def build(self) -> CongestionStateSpace:
        return CongestionStateSpace(
            levels=self._levels,
            level_names=self._level_names,
            boundaries=self._boundaries,
        )


# ---------------------------------------------------------------------------
# Serialization
# ---------------------------------------------------------------------------


def to_dict(space: CongestionStateSpace) -> Dict[str, Any]:
    """Return a JSON-friendly dict representation of ``space``.

    The ``class`` field records the concrete runtime class so that
    :func:`from_dict` can dispatch to the matching constructor.  Only the
    state that lives on :class:`CongestionStateSpace` is serialized;
    subclass-specific configuration (adaptive windows, hysteresis dwell)
    must be restored by the caller if it matters.
    """
    payload: Dict[str, Any] = {
        "class": type(space).__name__,
        "levels": space.levels,
        "level_names": list(space.level_names),
        "boundaries": list(space.boundaries),
        "history": list(space.congestion_levels_history),
        "transitions": [
            [src, dst, count]
            for (src, dst), count in space.state_transitions.items()
        ],
        "current_state": space.current_state,
        "has_current_state": space._has_current_state,
    }
    if isinstance(space, CongestionHysteresisStateSpace):
        payload["dwell"] = space.dwell
    if isinstance(space, AdaptiveCongestionStateSpace):
        payload["window"] = space.window
        payload["min_observations"] = space.min_observations
    return payload


def from_dict(payload: Mapping[str, Any]) -> CongestionStateSpace:
    """Reconstruct a :class:`CongestionStateSpace` from ``to_dict()``.

    The concrete class named in ``payload["class"]`` is used when known;
    unknown values fall back to :class:`CongestionStateSpace`.  History
    entries are validated against ``levels`` so that a tampered payload
    cannot raise ``IndexError`` later.
    """
    if "levels" not in payload:
        raise ValueError("payload must contain levels")
    raw_levels = payload["levels"]
    if isinstance(raw_levels, bool) or not isinstance(raw_levels, Integral):
        raise TypeError("levels must be an integer")
    levels = int(raw_levels)
    class_name = payload.get("class", "CongestionStateSpace")
    raw_boundaries = payload.get("boundaries")
    boundaries = (
        None
        if raw_boundaries is None
        or (
            isinstance(raw_boundaries, (list, tuple))
            and len(raw_boundaries) == 0
        )
        else raw_boundaries
    )

    if class_name == "AdaptiveCongestionStateSpace":
        space: CongestionStateSpace = AdaptiveCongestionStateSpace(
            levels=levels,
            level_names=payload.get("level_names"),
            initial_boundaries=boundaries,
            window=payload.get("window", 256),
            min_observations=payload.get("min_observations", 16),
        )
    elif class_name == "CongestionHysteresisStateSpace":
        space = CongestionHysteresisStateSpace(
            levels=levels,
            level_names=payload.get("level_names"),
            boundaries=boundaries,
            dwell=payload.get("dwell", 2),
        )
    else:
        space = CongestionStateSpace(
            levels=levels,
            level_names=payload.get("level_names"),
            boundaries=boundaries,
        )

    for raw_state in payload.get("history", []):
        if isinstance(raw_state, bool) or not isinstance(raw_state, Integral):
            raise TypeError("history entries must be integers")
        state = int(raw_state)
        if not 0 <= state < space.levels:
            raise ValueError(
                f"history entry {state} is out of range for "
                f"{space.levels} levels"
            )
        space.congestion_levels_history.append(state)
        space._state_counts[state] += 1
        space._observation_count += 1

    for entry in payload.get("transitions", []):
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            raise ValueError("transition entries must contain src, dst, and count")
        src, dst, count = entry
        if (
            isinstance(src, bool)
            or isinstance(dst, bool)
            or isinstance(count, bool)
            or not isinstance(src, Integral)
            or not isinstance(dst, Integral)
            or not isinstance(count, Integral)
        ):
            raise TypeError("transition entries must contain integers")
        src, dst, count = int(src), int(dst), int(count)
        if not (0 <= src < space.levels and 0 <= dst < space.levels):
            raise ValueError(
                f"transition ({src}, {dst}) is out of range for "
                f"{space.levels} levels"
            )
        if count < 0:
            raise ValueError("transition counts must be non-negative")
        space.state_transitions[(src, dst)] = count

    raw_current_state = payload.get("current_state", 0)
    if (
        isinstance(raw_current_state, bool)
        or not isinstance(raw_current_state, Integral)
    ):
        raise TypeError("current_state must be an integer")
    space.current_state = int(raw_current_state)
    if not 0 <= space.current_state < space.levels:
        raise ValueError(
            f"current_state {space.current_state} is out of range "
            f"for {space.levels} levels"
        )
    space._has_current_state = bool(payload.get("has_current_state", False))
    return space


def to_json(space: CongestionStateSpace, *, indent: int = 2) -> str:
    """Return a JSON string representation of ``space``."""
    return json.dumps(to_dict(space), indent=indent, sort_keys=True)


def from_json(text: str) -> CongestionStateSpace:
    """Reconstruct a state space from a JSON string."""
    return from_dict(json.loads(text))


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------


def make_state_space(
    levels: int = 5,
    level_names: Optional[Iterable[str]] = None,
    boundaries: Optional[Iterable[float]] = None,
) -> CongestionStateSpace:
    """Convenience constructor for :class:`CongestionStateSpace`."""
    return CongestionStateSpace(
        levels=levels, level_names=level_names, boundaries=boundaries
    )


def make_discretizer(
    levels: int = 5,
    level_names: Optional[Iterable[str]] = None,
    boundaries: Optional[Iterable[float]] = None,
) -> CongestionDiscretizer:
    """Convenience constructor for :class:`CongestionDiscretizer`."""
    return CongestionDiscretizer(
        levels=levels, level_names=level_names, boundaries=boundaries
    )


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------

import unittest


class TestCoerceHelpers(unittest.TestCase):
    def test_coerce_real_accepts_int(self):
        self.assertEqual(_coerce_real(3, "x"), 3.0)

    def test_coerce_real_accepts_float(self):
        self.assertEqual(_coerce_real(0.25, "x"), 0.25)

    def test_coerce_real_rejects_bool(self):
        with self.assertRaises(TypeError):
            _coerce_real(True, "x")

    def test_coerce_real_rejects_str(self):
        with self.assertRaises(TypeError):
            _coerce_real("0.5", "x")

    def test_coerce_real_rejects_bytes(self):
        with self.assertRaises(TypeError):
            _coerce_real(b"0.5", "x")

    def test_coerce_real_rejects_object(self):
        with self.assertRaises(TypeError):
            _coerce_real(object(), "x")

    def test_coerce_congestion_accepts_bounds(self):
        self.assertEqual(_coerce_congestion(0.0), 0.0)
        self.assertEqual(_coerce_congestion(1.0), 1.0)

    def test_coerce_congestion_rejects_negative(self):
        with self.assertRaises(ValueError):
            _coerce_congestion(-0.1)

    def test_coerce_congestion_rejects_too_large(self):
        with self.assertRaises(ValueError):
            _coerce_congestion(1.1)

    def test_coerce_congestion_rejects_nan(self):
        with self.assertRaises(ValueError):
            _coerce_congestion(float("nan"))

    def test_coerce_congestion_rejects_inf(self):
        with self.assertRaises(ValueError):
            _coerce_congestion(float("inf"))

    def test_coerce_levels_rejects_zero(self):
        with self.assertRaises(ValueError):
            _coerce_levels(0)

    def test_coerce_levels_rejects_bool(self):
        with self.assertRaises(TypeError):
            _coerce_levels(True)

    def test_coerce_levels_rejects_float(self):
        with self.assertRaises(TypeError):
            _coerce_levels(5.0)

    def test_coerce_levels_accepts_int(self):
        self.assertEqual(_coerce_levels(3), 3)


class TestCongestionDiscretizer(unittest.TestCase):
    def test_defaults(self):
        d = CongestionDiscretizer()
        self.assertEqual(d.levels, 5)
        self.assertEqual(d.boundaries, DEFAULT_BOUNDARIES)

    def test_boundary_semantics(self):
        d = CongestionDiscretizer()
        self.assertEqual(d.discretize(0.0), 0)
        self.assertEqual(d.discretize(0.19), 0)
        self.assertEqual(d.discretize(0.2), 1)
        self.assertEqual(d.discretize(0.21), 1)
        self.assertEqual(d.discretize(0.8), 4)
        self.assertEqual(d.discretize(1.0), 4)

    def test_uniform_fallback(self):
        d = CongestionDiscretizer(levels=4)
        self.assertEqual(d.boundaries, ())
        self.assertEqual(d.discretize(0.0), 0)
        self.assertEqual(d.discretize(0.25), 1)
        self.assertEqual(d.discretize(1.0), 3)

    def test_names(self):
        d = CongestionDiscretizer()
        self.assertEqual(d.name_for(0), "FREE")
        self.assertEqual(d.name_for(4), "SEVERE")
        self.assertEqual(d.name_for(99), "UNKNOWN")

    def test_custom_names(self):
        d = CongestionDiscretizer(levels=3, level_names=["A", "B", "C"])
        self.assertEqual(d.name_for(0), "A")
        self.assertEqual(d.name_for(2), "C")

    def test_state_bounds(self):
        d = CongestionDiscretizer()
        self.assertEqual(d.state_bounds(0), (0.0, 0.2))
        self.assertEqual(d.state_bounds(4), (0.8, 1.0))

    def test_state_bounds_invalid(self):
        d = CongestionDiscretizer()
        with self.assertRaises(ValueError):
            d.state_bounds(99)

    def test_representative(self):
        d = CongestionDiscretizer()
        self.assertAlmostEqual(d.representative(0), 0.1)

    def test_call(self):
        d = CongestionDiscretizer()
        self.assertEqual(d(0.5), 2)

    def test_repr(self):
        d = CongestionDiscretizer()
        self.assertIn("levels=5", repr(d))

    def test_rejects_invalid_level_names(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=3, level_names=["A"])

    def test_rejects_bare_string_names(self):
        with self.assertRaises(TypeError):
            CongestionDiscretizer(levels=3, level_names="ABC")

    def test_rejects_wrong_boundary_length(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=5, boundaries=[0.5])

    def test_rejects_unsorted_boundaries(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=3, boundaries=[0.5, 0.3])

    def test_rejects_boundary_at_zero(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=2, boundaries=[0.0])

    def test_rejects_boundary_at_one(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=2, boundaries=[1.0])

    def test_rejects_infinite_boundary(self):
        with self.assertRaises(ValueError):
            CongestionDiscretizer(levels=2, boundaries=[float("inf")])


class TestCongestionStateSpace(unittest.TestCase):
    def test_default_construction(self):
        s = CongestionStateSpace()
        self.assertEqual(s.levels, 5)
        self.assertEqual(s.level_names, list(DEFAULT_LEVEL_NAMES))
        self.assertEqual(s.boundaries, DEFAULT_BOUNDARIES)
        self.assertEqual(len(s), 0)

    def test_update_state_records(self):
        s = CongestionStateSpace()
        self.assertEqual(s.update_state(0.1), 0)
        self.assertEqual(s.update_state(0.5), 2)
        self.assertEqual(len(s), 2)
        self.assertEqual(s.congestion_levels_history, [0, 2])

    def test_transitions_recorded(self):
        s = CongestionStateSpace()
        for value in (0.1, 0.5, 0.9):
            s.update_state(value)
        self.assertEqual(s.state_transitions[(0, 2)], 1)
        self.assertEqual(s.state_transitions[(2, 4)], 1)

    def test_metrics_empty(self):
        metrics = CongestionStateSpace().get_metrics()
        self.assertEqual(metrics["congestion_observation_count"], 0)
        self.assertEqual(metrics["congestion_most_common_state"], 0)
        self.assertEqual(
            metrics["congestion_most_common_state_name"], "UNKNOWN"
        )

    def test_metrics_most_common(self):
        s = CongestionStateSpace()
        for _ in range(3):
            s.update_state(0.1)
        s.update_state(0.5)
        metrics = s.get_metrics()
        self.assertEqual(metrics["congestion_most_common_state"], 0)
        self.assertEqual(
            metrics["congestion_most_common_state_name"], "FREE"
        )

    def test_metrics_distribution(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.1)
        s.update_state(0.5)
        dist = s.get_metrics()["congestion_state_distribution"]
        self.assertEqual(dist[0], 2)
        self.assertEqual(dist[2], 1)

    def test_metrics_probabilities(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.5)
        probs = s.get_metrics()["congestion_state_probabilities"]
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(probs[2], 0.5)

    def test_reset(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.reset()
        self.assertEqual(len(s), 0)
        self.assertEqual(dict(s.state_transitions), {})
        self.assertEqual(s.current_state, 0)

    def test_state_name_invalid(self):
        s = CongestionStateSpace()
        self.assertEqual(s.get_state_name(-1), "UNKNOWN")
        self.assertEqual(s.get_state_name(99), "UNKNOWN")
        self.assertEqual(s.get_state_name(True), "UNKNOWN")

    def test_state_bounds_invalid(self):
        s = CongestionStateSpace()
        with self.assertRaises(ValueError):
            s.state_bounds(-1)

    def test_transition_matrix(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.5)
        matrix = s.get_transition_matrix()
        self.assertEqual(matrix[0][2], 1)
        self.assertEqual(matrix[2][0], 0)

    def test_transition_probabilities(self):
        s = CongestionStateSpace()
        for value in (0.1, 0.5, 0.1):
            s.update_state(value)
        probs = s.get_transition_probabilities()
        self.assertAlmostEqual(probs[0][2], 1.0)
        self.assertAlmostEqual(probs[2][0], 1.0)

    def test_snapshot(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        snap = s.snapshot()
        self.assertEqual(snap.levels, 5)
        self.assertEqual(snap.observation_count, 1)
        self.assertEqual(snap.current_state, 0)
        self.assertEqual(snap.most_common_state, 0)
        self.assertEqual(snap.probability(0), 1.0)
        self.assertEqual(snap.count(0), 1)

    def test_snapshot_roundtrip(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.5)
        snap = s.snapshot()
        restored = CongestionSnapshot.from_dict(snap.as_dict())
        self.assertEqual(restored, snap)

    def test_repr(self):
        self.assertIn("levels=5", repr(CongestionStateSpace()))

    def test_iter(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.5)
        self.assertEqual(list(s), [0, 2])

    def test_explicit_boundaries(self):
        s = CongestionStateSpace(levels=3, boundaries=[0.25, 0.75])
        self.assertEqual(s.update_state(0.1), 0)
        self.assertEqual(s.update_state(0.5), 1)
        self.assertEqual(s.update_state(0.9), 2)


class TestAdaptiveStateSpace(unittest.TestCase):
    def test_rejects_bad_window(self):
        with self.assertRaises(ValueError):
            AdaptiveCongestionStateSpace(window=0)

    def test_rejects_bad_min_obs(self):
        with self.assertRaises(ValueError):
            AdaptiveCongestionStateSpace(min_observations=0)

    def test_adaptation_eventually_moves_boundaries(self):
        s = AdaptiveCongestionStateSpace(
            levels=3, window=100, min_observations=10
        )
        for _ in range(50):
            s.update_state(0.05)
        for _ in range(50):
            s.update_state(0.95)
        self.assertLess(s.boundaries[0], 0.5)

    def test_reset_clears_buffer(self):
        s = AdaptiveCongestionStateSpace(levels=3, min_observations=2)
        s.update_state(0.1)
        s.update_state(0.9)
        s.reset()
        self.assertEqual(len(s), 0)
        self.assertEqual(len(s._raw_buffer), 0)

    def test_records_history_and_counts(self):
        # Regression: verify observations are recorded exactly once.
        s = AdaptiveCongestionStateSpace(levels=3, min_observations=2)
        for value in (0.1, 0.5, 0.9):
            s.update_state(value)
        self.assertEqual(len(s), 3)
        self.assertEqual(len(s.congestion_levels_history), 3)
        self.assertEqual(sum(s._state_counts), 3)


class TestHysteresisStateSpace(unittest.TestCase):
    def test_first_observation_commits_immediately(self):
        s = CongestionHysteresisStateSpace(dwell=3)
        self.assertEqual(s.update_state(0.5), 2)

    def test_first_observation_is_recorded(self):
        # Regression: the first observation used to be dropped from
        # history/counts because only ``_commit`` was called.
        s = CongestionHysteresisStateSpace(dwell=3)
        s.update_state(0.5)
        self.assertEqual(len(s), 1)
        self.assertEqual(s.congestion_levels_history, [2])
        self.assertEqual(s._state_counts[2], 1)

    def test_dwell_required(self):
        s = CongestionHysteresisStateSpace(dwell=3)
        s.update_state(0.1)
        self.assertEqual(s.update_state(0.5), 0)
        self.assertEqual(s.update_state(0.5), 0)
        self.assertEqual(s.update_state(0.5), 2)
        self.assertEqual(s.current_state, 2)

    def test_commit_after_dwell_is_recorded(self):
        # Regression: the commit-after-dwell path used to skip
        # ``_record``, under-counting observations.
        s = CongestionHysteresisStateSpace(dwell=2)
        s.update_state(0.1)   # records state 0
        s.update_state(0.5)   # records state 0 (waiting)
        s.update_state(0.5)   # commits -> records state 2
        self.assertEqual(len(s), 3)
        self.assertEqual(s.congestion_levels_history, [0, 0, 2])
        self.assertEqual(s._state_counts[0], 2)
        self.assertEqual(s._state_counts[2], 1)

    def test_noise_resets_candidate(self):
        s = CongestionHysteresisStateSpace(dwell=2)
        s.update_state(0.1)
        s.update_state(0.5)
        s.update_state(0.1)
        self.assertEqual(s.update_state(0.5), 0)

    def test_rejects_bad_dwell(self):
        with self.assertRaises(ValueError):
            CongestionHysteresisStateSpace(dwell=0)

    def test_every_observation_is_recorded_exactly_once(self):
        # Strong invariant: len(space) == number of update_state calls
        # for every code path.
        s = CongestionHysteresisStateSpace(dwell=2)
        values = (0.1, 0.5, 0.5, 0.1, 0.9, 0.9, 0.5, 0.1, 0.1)
        for v in values:
            s.update_state(v)
        self.assertEqual(len(s), len(values))
        self.assertEqual(sum(s._state_counts), len(values))


class TestRollingWindow(unittest.TestCase):
    def test_rolling_mean(self):
        w = RollingCongestionWindow(window=3)
        for value in (0.1, 0.2, 0.3):
            w.add(value)
        self.assertAlmostEqual(w.mean, 0.2)

    def test_rolling_min_max(self):
        w = RollingCongestionWindow(window=3)
        for value in (0.1, 0.2, 0.3):
            w.add(value)
        self.assertEqual(w.minimum, 0.1)
        self.assertEqual(w.maximum, 0.3)

    def test_window_bounded(self):
        w = RollingCongestionWindow(window=2)
        for value in (0.1, 0.2, 0.3):
            w.add(value)
        self.assertEqual(len(w), 2)
        self.assertEqual(w.values(), [0.2, 0.3])

    def test_full(self):
        w = RollingCongestionWindow(window=2)
        self.assertFalse(w.full)
        w.add(0.1)
        self.assertFalse(w.full)
        w.add(0.2)
        self.assertTrue(w.full)

    def test_mode_state(self):
        w = RollingCongestionWindow(window=10)
        for value in (0.1, 0.1, 0.5):
            w.add(value)
        self.assertEqual(w.mode_state, 0)

    def test_empty_stats(self):
        w = RollingCongestionWindow()
        self.assertEqual(w.mean, 0.0)
        self.assertEqual(w.variance, 0.0)
        self.assertEqual(w.mode_state, 0)

    def test_clear(self):
        w = RollingCongestionWindow()
        w.add(0.1)
        w.clear()
        self.assertEqual(len(w), 0)

    def test_rejects_bad_window(self):
        with self.assertRaises(ValueError):
            RollingCongestionWindow(window=0)


class TestHistogram(unittest.TestCase):
    def test_empty(self):
        h = CongestionHistogram(levels=3)
        self.assertEqual(h.total, 0)
        self.assertEqual(h.counts(), [0, 0, 0])
        self.assertEqual(h.probabilities(), [0.0, 0.0, 0.0])
        self.assertEqual(h.mode(), 0)

    def test_add(self):
        h = CongestionHistogram(levels=3)
        h.add(0)
        h.add(2)
        h.add(2)
        self.assertEqual(h.counts(), [1, 0, 2])
        self.assertEqual(h.mode(), 2)

    def test_probabilities(self):
        h = CongestionHistogram(levels=3)
        h.add(0)
        h.add(1)
        probs = h.probabilities()
        self.assertAlmostEqual(probs[0], 0.5)
        self.assertAlmostEqual(probs[1], 0.5)

    def test_invalid_state(self):
        h = CongestionHistogram(levels=3)
        with self.assertRaises(ValueError):
            h.add(99)


class TestTransitionAnalyzer(unittest.TestCase):
    def test_empty(self):
        a = CongestionTransitionAnalyzer(levels=3)
        self.assertEqual(len(a), 0)
        self.assertEqual(a.most_likely_next(0), None)

    def test_transition_matrix(self):
        a = CongestionTransitionAnalyzer(levels=3, trajectory=[0, 1, 0, 1])
        matrix = a.transition_matrix()
        self.assertEqual(matrix[0][1], 2)
        self.assertEqual(matrix[1][0], 1)

    def test_most_likely_next(self):
        a = CongestionTransitionAnalyzer(
            levels=3, trajectory=[0, 1, 0, 2, 0, 1]
        )
        self.assertEqual(a.most_likely_next(0), 1)

    def test_stationary_normalized(self):
        a = CongestionTransitionAnalyzer(levels=3, trajectory=[0, 1] * 50)
        dist = a.stationary_distribution()
        self.assertAlmostEqual(sum(dist), 1.0, places=6)

    def test_entropy_rate_nonnegative(self):
        a = CongestionTransitionAnalyzer(levels=3, trajectory=[0, 1, 2])
        self.assertGreaterEqual(a.entropy_rate(), 0.0)

    def test_reset(self):
        a = CongestionTransitionAnalyzer(levels=3, trajectory=[0, 1])
        a.reset()
        self.assertEqual(len(a), 0)

    def test_invalid_state(self):
        a = CongestionTransitionAnalyzer(levels=3)
        with self.assertRaises(ValueError):
            a.add_state(99)


class TestBuilder(unittest.TestCase):
    def test_build_defaults(self):
        s = CongestionStateSpaceBuilder().build()
        self.assertEqual(s.levels, 5)

    def test_build_custom(self):
        s = (
            CongestionStateSpaceBuilder()
            .with_levels(3)
            .with_boundaries([0.3, 0.7])
            .build()
        )
        self.assertEqual(s.levels, 3)
        self.assertEqual(s.boundaries, (0.3, 0.7))

    def test_build_custom_names(self):
        s = (
            CongestionStateSpaceBuilder()
            .with_levels(3)
            .with_level_names(["a", "b", "c"])
            .build()
        )
        self.assertEqual(s.level_names, ["a", "b", "c"])


class TestSerialization(unittest.TestCase):
    def test_roundtrip_dict(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        s.update_state(0.5)
        restored = from_dict(to_dict(s))
        self.assertEqual(restored.levels, s.levels)
        self.assertEqual(
            restored.congestion_levels_history,
            s.congestion_levels_history,
        )
        self.assertEqual(
            dict(restored.state_transitions), dict(s.state_transitions)
        )

    def test_roundtrip_json(self):
        s = CongestionStateSpace()
        s.update_state(0.1)
        restored = from_json(to_json(s))
        self.assertEqual(
            restored.congestion_levels_history,
            s.congestion_levels_history,
        )

    def test_history_validated_on_load(self):
        payload = to_dict(CongestionStateSpace())
        payload["history"] = [0, 99]
        with self.assertRaises(ValueError):
            from_dict(payload)

    def test_transition_validated_on_load(self):
        payload = to_dict(CongestionStateSpace())
        payload["transitions"] = [[0, 99, 3]]
        with self.assertRaises(ValueError):
            from_dict(payload)

    def test_dispatches_on_class_field(self):
        payload = to_dict(
            CongestionHysteresisStateSpace(dwell=3, levels=3)
        )
        restored = from_dict(payload)
        self.assertIsInstance(restored, CongestionHysteresisStateSpace)
        if not isinstance(restored, CongestionHysteresisStateSpace):
            self.fail("hysteresis state space was not restored")
        self.assertEqual(restored.dwell, 3)
        self.assertEqual(restored.levels, 3)

    def test_adaptive_dispatch_preserves_configuration(self):
        payload = to_dict(
            AdaptiveCongestionStateSpace(
                levels=3,
                window=64,
                min_observations=8,
            )
        )
        restored = from_dict(payload)
        self.assertIsInstance(restored, AdaptiveCongestionStateSpace)
        if not isinstance(restored, AdaptiveCongestionStateSpace):
            self.fail("adaptive state space was not restored")
        self.assertEqual(restored.window, 64)
        self.assertEqual(restored.min_observations, 8)

    def test_unknown_class_falls_back_to_base(self):
        payload = to_dict(CongestionStateSpace())
        payload["class"] = "SomethingElse"
        restored = from_dict(payload)
        self.assertIsInstance(restored, CongestionStateSpace)


class TestFactories(unittest.TestCase):
    def test_make_state_space(self):
        s = make_state_space(levels=3)
        self.assertEqual(s.levels, 3)

    def test_make_discretizer(self):
        d = make_discretizer(levels=3)
        self.assertEqual(d.levels, 3)


# ---------------------------------------------------------------------------
# Demo
# ---------------------------------------------------------------------------


def _demo() -> None:
    print("== CongestionStateSpace demo ==")
    space = CongestionStateSpace()
    for value in (0.1, 0.3, 0.5, 0.7, 0.9):
        state = space.update_state(value)
        print(
            f"Congestion: {value} -> "
            f"State: {space.get_state_name(state)}"
        )

    print("\nMetrics:", space.get_metrics())
    print("\nTransition matrix:", space.get_transition_matrix())


def _run_tests() -> int:
    loader = unittest.TestLoader()
    suite = loader.loadTestsFromModule(__import__(__name__))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    import sys

    if "--test" in sys.argv:
        sys.exit(_run_tests())
    _demo()