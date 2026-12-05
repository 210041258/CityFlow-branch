#!/usr/bin/env python3
"""
Object closure and safety metrics for the traffic-signal training environment.

This module records collisions and closure events and checks minimum gap,
braking distance, and speed limits. It is intentionally independent of any
specific simulator implementation.
"""

from collections import defaultdict
import math
from types import MappingProxyType
from typing import Any, Dict, Mapping, Optional


class ObjectClosureParameters:
    """Safety constraints and object-closure event counters."""

    DEFAULT_PARAMETERS: Mapping[str, float] = MappingProxyType(
        {
            "min_safety_gap": 2.5,
            "maximum_safe_speed": 15.0,
            "safe_deceleration": 4.5,
        }
    )

    VALID_SEVERITIES = frozenset({"low", "medium", "high", "critical"})

    def __init__(
        self,
        min_safety_gap: float = 2.5,
        maximum_safe_speed: float = 15.0,
        safe_deceleration: float = 4.5,
    ) -> None:
        parameters = {
            "min_safety_gap": min_safety_gap,
            "maximum_safe_speed": maximum_safe_speed,
            "safe_deceleration": safe_deceleration,
        }

        for name, value in parameters.items():
            value = self._finite_float(value, self.DEFAULT_PARAMETERS[name])
            if value <= 0:
                raise ValueError(f"{name} must be greater than zero")

        self.min_safety_gap = parameters["min_safety_gap"]
        self.maximum_safe_speed = parameters["maximum_safe_speed"]
        self.safe_deceleration = parameters["safe_deceleration"]

        self.collision_events = 0
        self.near_miss_events = 0
        self.safety_constraint_violations = 0
        self.speed_constraint_violations = 0
        self.closure_events: Dict[str, int] = defaultdict(int)
        self._safety_reasons: Dict[str, int] = defaultdict(int)

    @staticmethod
    def _finite_float(value: Any, default: float = 0.0) -> float:
        """Coerce an input to a finite float, otherwise use a default."""
        try:
            result = float(value)
        except (TypeError, ValueError, OverflowError):
            return default
        return result if math.isfinite(result) else default

    def reset(self) -> None:
        """Clear every episode or run-specific event counter."""
        self.collision_events = 0
        self.near_miss_events = 0
        self.safety_constraint_violations = 0
        self.speed_constraint_violations = 0
        self.closure_events.clear()
        self._safety_reasons.clear()

    def check_safety_constraint(
        self,
        vehicle_gap: float,
        relative_speed: float,
        max_speed: Optional[float] = None,
    ) -> bool:
        """
        Check gap, braking distance, and maximum speed constraints.

        Returns ``True`` only when all applicable constraints are satisfied.
        ``max_speed`` is an optional per-call speed limit and defaults to
        ``maximum_safe_speed`` for backward compatibility.
        """
        gap = max(0.0, self._finite_float(vehicle_gap))
        speed = max(0.0, self._finite_float(relative_speed))
        limit = (
            self.maximum_safe_speed
            if max_speed is None
            else max(0.0, self._finite_float(max_speed, self.maximum_safe_speed))
        )

        required_distance = (speed * speed) / (2 * self.safe_deceleration)

        safe = True

        if gap < self.min_safety_gap:
            self.safety_constraint_violations += 1
            self._safety_reasons["minimum_gap"] += 1
            safe = False

        if gap < required_distance:
            self.near_miss_events += 1
            self._safety_reasons["insufficient_braking_distance"] += 1
            safe = False

        if speed > limit:
            self.speed_constraint_violations += 1
            self._safety_reasons["speed_limit"] += 1
            safe = False

        return safe

    def detect_collision(self, vehicle_gap: float) -> bool:
        """Detect a collision and increment closure metrics once."""
        gap = self._finite_float(vehicle_gap)
        if gap <= 0:
            self.collision_events += 1
            self.closure_events["collision"] += 1
            return True
        return False

    def record_object_closure(
        self,
        closure_type: str,
        severity: str,
    ) -> None:
        """Record and validate an object-closure event."""
        closure_type = str(closure_type).strip().lower()
        severity = str(severity).strip().lower()

        if not closure_type:
            raise ValueError("closure_type must not be empty")
        if severity not only in self.VALID_SEVERITIES:
            raise ValueError(
                f"severity must be one of {sorted(self.VALID_SEVERITIES)}"
            )

        self.closure_events[f"{closure_type}_{severity}"] += 1

    def get_metrics(self) -> Dict[str, Any]:
        """Return parameters and cumulative metrics as plain Python types."""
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


if __name__ == "__main__":
    closure = ObjectClosureParameters()
    print("safe:", closure.check_safety_constraint(5.0, 2.0, 15.0))
    print("collision:", closure.detect_collision(0.5))
    closure.record_object_closure("intersection", "high")
    print(closure.get_metrics())
