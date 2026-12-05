#!/usr/bin/env python3
"""
Object closure and safety metrics for the traffic-signal training environment.

This module records collisions and closure events and checks minimum gap,
braking distance, and speed limits. It is intentionally independent of any
specific simulator implementation.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional, Tuple


__all__ = [
    "DEFAULT_PARAMETERS",
    "VALID_SEVERITIES",
    "SafetyCheckResult",
    "ObjectClosureParameters",
]


DEFAULT_PARAMETERS: Mapping[str, float] = MappingProxyType(
    {
        "min_safety_gap": 2.5,
        "maximum_safe_speed": 15.0,
        "safe_deceleration": 4.5,
    }
)

VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})


# ---------------------------------------------------------------------------
# Coercion helpers
# ---------------------------------------------------------------------------
def _finite_float(value: Any, default: float = 0.0) -> float:
    """Coerce *value* to a finite float, returning *default* otherwise."""
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return result if math.isfinite(result) else default


def _positive_float(value: Any, default: float, name: str) -> float:
    """Coerce *value* to a strictly positive finite float.

    ``None`` means "use the default". Any other value must be coercible to a
    finite, strictly positive float, otherwise :class:`ValueError` is raised.
    """
    if value is None:
        value = default
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite number, got {value!r}") from exc
    if not math.isfinite(result) or result <= 0:
        raise ValueError(
            f"{name} must be a finite number greater than zero, got {value!r}"
        )
    return result


# ---------------------------------------------------------------------------
# Structured safety-check result
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SafetyCheckResult:
    """Structured outcome of a single safety evaluation."""

    gap: float
    relative_speed: float
    speed_limit: float
    required_braking_distance: float
    gap_violation: bool
    braking_violation: bool
    speed_violation: bool

    @property
    def safe(self) -> bool:
        """``True`` only when every constraint is satisfied."""
        return not (
            self.gap_violation or self.braking_violation or self.speed_violation
        )

    @property
    def reasons(self) -> Tuple[str, ...]:
        """Labels of the constraints that were violated."""
        result = []
        if self.gap_violation:
            result.append("minimum_gap")
        if self.braking_violation:
            result.append("insufficient_braking_distance")
        if self.speed_violation:
            result.append("speed_limit")
        return tuple(result)


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------
class ObjectClosureParameters:
    """Safety constraints and object-closure event counters.

    The instance doubles as configuration (``min_safety_gap``,
    ``maximum_safe_speed``, ``safe_deceleration``) and as a mutable metrics
    collector. Call :meth:`reset` at the start of each episode.

    Note: counters are not thread-safe. If the instance is shared between
    threads, the caller must serialize access.
    """

    DEFAULT_PARAMETERS: Mapping[str, float] = DEFAULT_PARAMETERS
    VALID_SEVERITIES = VALID_SEVERITIES

    def __init__(
        self,
        min_safety_gap: float = DEFAULT_PARAMETERS["min_safety_gap"],
        maximum_safe_speed: float = DEFAULT_PARAMETERS["maximum_safe_speed"],
        safe_deceleration: float = DEFAULT_PARAMETERS["safe_deceleration"],
    ) -> None:
        self.min_safety_gap = _positive_float(
            min_safety_gap, DEFAULT_PARAMETERS["min_safety_gap"], "min_safety_gap"
        )
        self.maximum_safe_speed = _positive_float(
            maximum_safe_speed,
            DEFAULT_PARAMETERS["maximum_safe_speed"],
            "maximum_safe_speed",
        )
        self.safe_deceleration = _positive_float(
            safe_deceleration,
            DEFAULT_PARAMETERS["safe_deceleration"],
            "safe_deceleration",
        )

        self.collision_events = 0
        self.near_miss_events = 0
        self.safety_constraint_violations = 0
        self.speed_constraint_violations = 0
        self.closure_events: Dict[str, int] = defaultdict(int)
        self._safety_reasons: Dict[str, int] = defaultdict(int)

    # -- representation ----------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"{type(self).__name__}("
            f"min_safety_gap={self.min_safety_gap!r}, "
            f"maximum_safe_speed={self.maximum_safe_speed!r}, "
            f"safe_deceleration={self.safe_deceleration!r})"
        )

    @property
    def violation_reasons(self) -> Mapping[str, int]:
        """Read-only snapshot of the accumulated violation reasons."""
        return MappingProxyType(dict(self._safety_reasons))

    @property
    def closure_events_view(self) -> Mapping[str, int]:
        """Read-only snapshot of the accumulated closure events."""
        return MappingProxyType(dict(self.closure_events))

    # -- lifecycle ---------------------------------------------------------
    def reset(self) -> None:
        """Clear every episode- or run-specific event counter."""
        self.collision_events = 0
        self.near_miss_events = 0
        self.safety_constraint_violations = 0
        self.speed_constraint_violations = 0
        self.closure_events.clear()
        self._safety_reasons.clear()

    # -- safety evaluation -------------------------------------------------
    def evaluate_safety(
        self,
        vehicle_gap: float,
        relative_speed: float,
        max_speed: Optional[float] = None,
    ) -> SafetyCheckResult:
        """Evaluate gap, braking distance and speed limits in one pass.

        Updates every counter *and* returns a :class:`SafetyCheckResult`
        describing which constraints were violated. Use
        :meth:`check_safety_constraint` when only the boolean outcome is
        needed. The two methods are equivalent in their side-effects.
        """
        gap = max(0.0, _finite_float(vehicle_gap))
        speed = max(0.0, _finite_float(relative_speed))
        limit = (
            self.maximum_safe_speed
            if max_speed is None
            else max(0.0, _finite_float(max_speed, self.maximum_safe_speed))
        )
        required_distance = (speed * speed) / (2.0 * self.safe_deceleration)

        gap_violation = gap < self.min_safety_gap
        braking_violation = gap < required_distance
        speed_violation = speed > limit

        if gap_violation:
            self.safety_constraint_violations += 1
            self._safety_reasons["minimum_gap"] += 1
        if braking_violation:
            self.near_miss_events += 1
            self._safety_reasons["insufficient_braking_distance"] += 1
        if speed_violation:
            self.speed_constraint_violations += 1
            self._safety_reasons["speed_limit"] += 1

        return SafetyCheckResult(
            gap=gap,
            relative_speed=speed,
            speed_limit=limit,
            required_braking_distance=required_distance,
            gap_violation=gap_violation,
            braking_violation=braking_violation,
            speed_violation=speed_violation,
        )

    def check_safety_constraint(
        self,
        vehicle_gap: float,
        relative_speed: float,
        max_speed: Optional[float] = None,
    ) -> bool:
        """Boolean shorthand for :meth:`evaluate_safety`."""
        return self.evaluate_safety(vehicle_gap, relative_speed, max_speed).safe

    # -- event recording ---------------------------------------------------
    def detect_collision(self, vehicle_gap: float) -> bool:
        """Record a collision when a finite ``vehicle_gap`` is non-positive.

        Invalid or non-finite measurements are ignored rather than being
        interpreted as a zero-distance collision.
        """
        gap = _finite_float(vehicle_gap, default=math.inf)
        if gap <= 0:
            self.collision_events += 1
            self.closure_events["collision"] += 1
            return True
        return False

    def record_object_closure(self, closure_type: str, severity: str) -> None:
        """Validate and record an object-closure event."""
        closure_type = str(closure_type).strip().lower()
        severity = str(severity).strip().lower()

        if not closure_type:
            raise ValueError("closure_type must not be empty")
        if severity not in self.VALID_SEVERITIES:
            raise ValueError(
                f"severity must be one of {sorted(self.VALID_SEVERITIES)}"
            )

        self.closure_events[f"{closure_type}_{severity}"] += 1

    # -- reporting ---------------------------------------------------------
    def get_metrics(self) -> Dict[str, Any]:
        """Return a snapshot of parameters and cumulative metrics."""
        return {
            "safety_min_gap_meters": self.min_safety_gap,
            "safety_max_speed_ms": self.maximum_safe_speed,
            "safety_deceleration_ms2": self.safe_deceleration,
            "safety_constraint_violations": self.safety_constraint_violations,
            "safety_speed_constraint_violations": self.speed_constraint_violations,
            "safety_collision_events": self.collision_events,
            "safety_near_miss_events": self.near_miss_events,
            "safety_violation_reasons": dict(self._safety_reasons),
            "safety_closure_events_total": sum(self.closure_events.values()),
            "safety_closure_events_by_type": dict(self.closure_events),
        }

    def summary(self) -> str:
        """Short human-readable summary of the collected metrics."""
        metrics = self.get_metrics()
        return (
            f"collisions={metrics['safety_collision_events']} "
            f"near_misses={metrics['safety_near_miss_events']} "
            f"violations={metrics['safety_constraint_violations']} "
            f"closures={metrics['safety_closure_events_total']}"
        )


def main() -> int:
    """Run a small demonstration of safety evaluation and event recording."""
    closure = ObjectClosureParameters()

    result = closure.evaluate_safety(vehicle_gap=5.0, relative_speed=2.0)
    collision = closure.detect_collision(0.5)
    closure.record_object_closure("intersection", "high")

    print(f"safe={result.safe} reasons={list(result.reasons)}")
    print(f"collision={collision}")
    print(closure.summary())
    print(closure.get_metrics())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
