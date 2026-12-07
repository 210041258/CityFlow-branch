#!/usr/bin/env python3
"""
Feature Counter Module - Signal Characterization
Used by: run.py --training-env (for signal metrics)
"""

from collections import defaultdict
from math import isfinite
from numbers import Real
from typing import Any

class SignalCharacterization:
    """Signal state observation space for training environments."""

    def __init__(self, num_intersections: int = 10) -> None:
        """Initialize a signal characterization instance.

        Args:
            num_intersections: Maximum number of distinct intersections to track.

        Raises:
            TypeError: If ``num_intersections`` is not an integer.
            ValueError: If ``num_intersections`` is less than one.
        """
        if isinstance(num_intersections, bool) or not isinstance(num_intersections, int):
            raise TypeError("num_intersections must be an integer")
        if num_intersections < 1:
            raise ValueError("num_intersections must be at least 1")

        self.num_intersections: int = num_intersections
        self.signal_history: defaultdict[str, list[dict[str, Any]]] = defaultdict(list)
        self.phase_duration_history: defaultdict[str, list[float]] = defaultdict(list)
        self.phase_changes: int = 0
        
    def record_signal_state(
        self,
        intersection_id: str,
        phase_index: int,
        duration: float,
        vehicle_count_ns: int,
        vehicle_count_ew: int,
    ) -> None:
        """Record a signal observation and count changes from the previous phase."""
        if not isinstance(intersection_id, str) or not intersection_id:
            raise ValueError("intersection_id must be a non-empty string")
        if isinstance(phase_index, bool) or not isinstance(phase_index, int) or phase_index < 0:
            raise ValueError("phase_index must be a non-negative integer")

        values = {
            "duration": duration,
            "vehicle_count_ns": vehicle_count_ns,
            "vehicle_count_ew": vehicle_count_ew,
        }
        for name, value in values.items():
            if isinstance(value, bool) or not isinstance(value, Real):
                raise TypeError(f"{name} must be a finite non-negative number")
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be a finite non-negative number")

        # Do not let the histories grow beyond the configured network size.
        if (
            intersection_id not in self.signal_history
            and len(self.signal_history) >= self.num_intersections
        ):  
            raise ValueError(
                f"cannot track more than {self.num_intersections} intersections"
            )

        history = self.signal_history[intersection_id]
        if history and history[-1]['phase'] != phase_index:
            self.phase_changes += 1

        signal_state = {
            'phase': phase_index,
            'duration': duration,
            'vehicles_ns': vehicle_count_ns,
            'vehicles_ew': vehicle_count_ew,
        }
        history.append(signal_state)
        self.phase_duration_history[intersection_id].append(duration)
    
    def get_observation_space(self, intersection_id: str) -> dict[str, Any]:
        """Get current observation space for intersection (training input)"""
        history = self.signal_history.get(intersection_id)
        if not history:
            return {
                'phase': 0,
                'duration': 0,
                'queue_ratio': 0,
                'avg_duration': 0
            }
        
        latest = history[-1]
        durations = self.phase_duration_history[intersection_id]
        avg_duration = sum(durations) / len(durations)
        
        return {
            'phase': latest['phase'],
            'duration': latest['duration'],
            'queue_ratio': latest['vehicles_ns'] / max(
                latest['vehicles_ns'] + latest['vehicles_ew'], 1
            ),
            'avg_duration': avg_duration,
            'vehicles_ns': latest['vehicles_ns'],
            'vehicles_ew': latest['vehicles_ew']
        }
    
    def get_metrics(self) -> dict[str, int | float]:
        """Get signal characterization metrics"""
        tracked_intersections = sum(bool(history) for history in self.signal_history.values())
        total_phases = sum(len(history) for history in self.signal_history.values())
        
        return {
            'signal_total_phase_records': total_phases,
            'signal_total_phase_changes': self.phase_changes,
            'signal_intersections_tracked': tracked_intersections,
            'signal_avg_phases_per_intersection': total_phases / max(tracked_intersections, 1)
        }


if __name__ == '__main__':
    sig_char = SignalCharacterization(num_intersections=10)
    observations = (
        ('int_0', 0, 30, 50, 30),
        ('int_0', 0, 35, 40, 35),
        ('int_0', 1, 25, 30, 45),
        ('int_1', 2, 20, 15, 25),
    )

    for intersection_id, phase, duration, vehicles_ns, vehicles_ew in observations:
        sig_char.record_signal_state(
            intersection_id, phase, duration, vehicles_ns, vehicles_ew
        )

    print('Metrics:', sig_char.get_metrics())
    for intersection_id in ('int_0', 'int_1'):
        print(f'{intersection_id} observation:', sig_char.get_observation_space(intersection_id))
