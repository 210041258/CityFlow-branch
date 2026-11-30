"""Per-trip reward calculation with first-class Unicode support.

The existing ``RewardCalculator`` operates at the intersection level and
aggregates per-step. When trips are labelled with human-readable names
(``"北京 → 上海"``, ``"路口-北"``), the same math must work with Unicode
IDs and must survive JSON serialization without mangling.

Public surface
--------------
* ``TripRecord``       — immutable per-trip input (Unicode-safe ``str`` fields)
* ``TripReward``       — per-trip output (reward + component breakdown)
* ``TripRewardCalculator`` — computes, aggregates, and serializes

Regression guards (see ``test_trip_reward.py``)
-----------------------------------------------
1. ``to_json()`` defaults to ``ensure_ascii=False``; Unicode is preserved
   on the wire. ``to_json(ensure_ascii=True)`` remains available for
   legacy consumers, and both round-trip losslessly.
2. UTF-8 is used everywhere ``str`` meets ``bytes``; the XOR/SHA-256
   study-log cipher in ``scenario_matrix`` composes with the JSON output
   without mangling.
3. ``aggregate_by()`` groups by raw Unicode — ``"上海"`` and ``"Shanghai"``
   are distinct keys, never normalized or folded.
4. The calculator is picklable, so it composes with the parallel
   scenario-matrix runner.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Iterable, Mapping


COMPONENTS: tuple[str, ...] = (
    "speed_factor",
    "wait_penalty",
    "delay_ratio",
    "throughput_ratio",
)

_AGGREGATION_TAGS = ("destination", "origin", "intersection_id")


@dataclass(frozen=True)
class TripRecord:
    """One trip, labelled with any Unicode strings the caller prefers."""

    trip_id: str
    intersection_id: str
    origin: str
    destination: str
    duration_s: float
    wait_s: float
    distance_m: float
    cleared_vehicles: int = 0

    def __post_init__(self) -> None:
        for field_name in ("trip_id", "intersection_id", "origin", "destination"):
            value = getattr(self, field_name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"{field_name} must be a non-empty str")


@dataclass
class TripReward:
    """One trip's reward plus the four component values that produced it."""

    trip_id: str
    intersection_id: str
    origin: str
    destination: str
    reward: float
    components: dict[str, float] = field(default_factory=dict)


class TripRewardCalculator:
    """Computes per-trip rewards with Unicode-safe identifiers."""

    DEFAULT_WEIGHTS: Mapping[str, float] = {
        "speed": 0.2,
        "wait": 0.4,
        "delay": 0.2,
        "throughput": 0.2,
    }

    def __init__(
        self,
        weights: Mapping[str, float] | None = None,
        target_speed_mps: float = 12.0,
        wait_horizon_s: float = 300.0,
        throughput_soft_cap: float = 10.0,
    ) -> None:
        merged = dict(self.DEFAULT_WEIGHTS)
        if weights:
            merged.update(weights)
        for name, weight in merged.items():
            if name not in self.DEFAULT_WEIGHTS:
                raise ValueError(f"unknown weight: {name!r}")
            if weight < 0.0:
                raise ValueError(f"weight {name!r} must be >= 0")
        self.weights: dict[str, float] = merged
        if target_speed_mps <= 0.0:
            raise ValueError("target_speed_mps must be > 0")
        if wait_horizon_s <= 0.0:
            raise ValueError("wait_horizon_s must be > 0")
        if throughput_soft_cap <= 0.0:
            raise ValueError("throughput_soft_cap must be > 0")
        self.target_speed_mps = float(target_speed_mps)
        self.wait_horizon_s = float(wait_horizon_s)
        self.throughput_soft_cap = float(throughput_soft_cap)
        self._rewards: list[TripReward] = []

    # -- compute -------------------------------------------------------

    def compute(self, trip: TripRecord) -> TripReward:
        components = self._components(trip)
        reward = (
            self.weights["speed"] * components["speed_factor"]
            - self.weights["wait"] * components["wait_penalty"]
            - self.weights["delay"] * components["delay_ratio"]
            + self.weights["throughput"] * components["throughput_ratio"]
        )
        result = TripReward(
            trip_id=trip.trip_id,
            intersection_id=trip.intersection_id,
            origin=trip.origin,
            destination=trip.destination,
            reward=float(reward),
            components=components,
        )
        self._rewards.append(result)
        return result

    def compute_batch(self, trips: Iterable[TripRecord]) -> list[TripReward]:
        return [self.compute(t) for t in trips]

    def _components(self, trip: TripRecord) -> dict[str, float]:
        if trip.duration_s <= 0.0:
            raise ValueError("duration_s must be > 0")
        if trip.distance_m < 0.0:
            raise ValueError("distance_m must be >= 0")

        if trip.distance_m > 0.0:
            free_flow_s = trip.distance_m / self.target_speed_mps
            avg_speed_mps = trip.distance_m / trip.duration_s
            delay_ratio = max(
                0.0,
                min((trip.duration_s - free_flow_s) / free_flow_s, 1.0),
            )
        else:
            avg_speed_mps = self.target_speed_mps
            delay_ratio = 0.0

        speed_factor = max(0.0, min(avg_speed_mps / self.target_speed_mps, 1.0))
        wait_penalty = max(0.0, min(trip.wait_s / self.wait_horizon_s, 1.0))
        throughput_ratio = max(
            0.0,
            min(trip.cleared_vehicles / self.throughput_soft_cap, 1.0),
        )
        return {
            "speed_factor": float(speed_factor),
            "wait_penalty": float(wait_penalty),
            "delay_ratio": float(delay_ratio),
            "throughput_ratio": float(throughput_ratio),
        }

    # -- aggregation ---------------------------------------------------

    def aggregate_by(self, tag: str) -> dict[str, dict[str, float]]:
        """Group rewards by ``destination`` / ``origin`` / ``intersection_id``.

        Keys are the raw Unicode strings; no lowercasing, no NFKC
        normalization, no transliteration. ``"上海"`` and ``"Shanghai"``
        are always distinct groups.
        """
        if tag not in _AGGREGATION_TAGS:
            raise ValueError(
                f"cannot aggregate by {tag!r}; "
                f"expected one of {_AGGREGATION_TAGS}"
            )
        groups: dict[str, list[float]] = {}
        for r in self._rewards:
            groups.setdefault(getattr(r, tag), []).append(r.reward)
        return {
            key: {
                "n": len(values),
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "sum": sum(values),
            }
            for key, values in groups.items()
        }

    def totals(self) -> dict[str, float | int]:
        if not self._rewards:
            return {"n": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "sum": 0.0}
        values = [r.reward for r in self._rewards]
        return {
            "n": len(values),
            "mean": sum(values) / len(values),
            "min": min(values),
            "max": max(values),
            "sum": sum(values),
        }

    def reset(self) -> None:
        self._rewards.clear()

    @property
    def rewards(self) -> tuple[TripReward, ...]:
        return tuple(self._rewards)

    # -- serialization -------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "weights": dict(self.weights),
            "target_speed_mps": self.target_speed_mps,
            "wait_horizon_s": self.wait_horizon_s,
            "throughput_soft_cap": self.throughput_soft_cap,
            "rewards": [
                {
                    "trip_id": r.trip_id,
                    "intersection_id": r.intersection_id,
                    "origin": r.origin,
                    "destination": r.destination,
                    "reward": r.reward,
                    "components": dict(r.components),
                }
                for r in self._rewards
            ],
        }

    def to_json(self, ensure_ascii: bool = False) -> str:
        """Serialize to JSON.

        ``ensure_ascii`` defaults to ``False`` so Unicode identifiers are
        preserved on the wire (``"北京"`` stays ``"北京"``). Pass
        ``ensure_ascii=True`` only for legacy consumers that cannot read
        UTF-8; both forms round-trip losslessly through :meth:`from_json`.

        This default is a **deliberate regression guard**: ``json.dumps``
        defaults to ``True``, and a refactor that forgets to forward the
        flag will silently escape every non-ASCII label. ``to_json`` keeps
        the flag visible at the call site so the escape is opt-in.
        """
        return json.dumps(
            self.to_dict(), ensure_ascii=ensure_ascii, sort_keys=True,
        )

    @classmethod
    def from_json(cls, payload: str) -> "TripRewardCalculator":
        data = json.loads(payload)
        calc = cls(
            weights=data.get("weights"),
            target_speed_mps=data.get("target_speed_mps", 12.0),
            wait_horizon_s=data.get("wait_horizon_s", 300.0),
            throughput_soft_cap=data.get("throughput_soft_cap", 10.0),
        )
        for entry in data.get("rewards", []):
            calc._rewards.append(
                TripReward(
                    trip_id=entry["trip_id"],
                    intersection_id=entry["intersection_id"],
                    origin=entry["origin"],
                    destination=entry["destination"],
                    reward=entry["reward"],
                    components=dict(entry["components"]),
                )
            )
        return calc