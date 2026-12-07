#!/usr/bin/env python3
r"""
V2V Communication Module + Driver (merged, v3)

CLI usage:
    python v2v_communication.py --total-comms 469100211 --seed 214 --progress-every 990000 --out v5.json 

What's new in v3 vs v2:
  * single-file merge (module + driver in one place)
  * O(k) neighbour sampling instead of O(N) per step
  * coordinate_lane_change() validates target strings via _normalize_targets
  * new `collision_detections` counter (threshold crossed vs warning emitted)
  * driver: progress line, wall-clock timing, --quiet, --demo, --progress-every
  * driver: top-up path is symmetric and cannot overshoot the target

Test one's issue :


PS C:\Users\ahmedmsalbreem\Downloads> python v2v_communication.py --total-comms 469100211 --seed 2014 --progress-every 990000 --out v5.json       
  step  990000  msgs 2970000/469100211 (  0.6%)
  step 1980000  msgs 5940000/469100211 (  1.3%)
  step 2970000  msgs 8910000/469100211 (  1.9%)
  step 3960000  msgs 11880000/469100211 (  2.5%)
  step 4950000  msgs 14850000/469100211 (  3.2%)
  step 5940000  msgs 17820000/469100211 (  3.8%)
  step 6930000  msgs 20790000/469100211 (  4.4%)
  step 7920000  msgs 23760000/469100211 (  5.1%)
  step 8910000  msgs 26730000/469100211 (  5.7%)
  step 9900000  msgs 29700000/469100211 (  6.3%)
  step 10890000  msgs 32670000/469100211 (  7.0%)
  step 11880000  msgs 35640000/469100211 (  7.6%)
  step 12870000  msgs 38610000/469100211 (  8.2%)
  step 13860000  msgs 41580000/469100211 (  8.9%)
  step 14850000  msgs 44550000/469100211 (  9.5%)
  step 15840000  msgs 47520000/469100211 ( 10.1%)
  step 16830000  msgs 50490000/469100211 ( 10.8%)
  step 17820000  msgs 53460000/469100211 ( 11.4%)
  step 18810000  msgs 56430000/469100211 ( 12.0%)
  step 19800000  msgs 59400000/469100211 ( 12.7%)
  step 20790000  msgs 62370000/469100211 ( 13.3%)
  step 21780000  msgs 65340000/469100211 ( 13.9%)
  step 22770000  msgs 68310000/469100211 ( 14.6%)
  step 23760000  msgs 71280000/469100211 ( 15.2%)
  step 24750000  msgs 74250000/469100211 ( 15.8%)
  step 25740000  msgs 77220000/469100211 ( 16.5%)
  step 26730000  msgs 80190000/469100211 ( 17.1%)
  step 27720000  msgs 83160000/469100211 ( 17.7%)
  step 28710000  msgs 86130000/469100211 ( 18.4%)
  step 29700000  msgs 89100000/469100211 ( 19.0%)
  step 30690000  msgs 92070000/469100211 ( 19.6%)
  step 31680000  msgs 95040000/469100211 ( 20.3%)
  step 32670000  msgs 98010000/469100211 ( 20.9%)
  step 33660000  msgs 100980000/469100211 ( 21.5%)
  step 34650000  msgs 103950000/469100211 ( 22.2%)
  step 35640000  msgs 106920000/469100211 ( 22.8%)
  step 36630000  msgs 109890000/469100211 ( 23.4%)
  step 37620000  msgs 112860000/469100211 ( 24.1%)
  step 38610000  msgs 115830000/469100211 ( 24.7%)
  step 39600000  msgs 118800000/469100211 ( 25.3%)
  step 40590000  msgs 121770000/469100211 ( 26.0%)
  step 41580000  msgs 124740000/469100211 ( 26.6%)
  step 42570000  msgs 127710000/469100211 ( 27.2%)
  step 43560000  msgs 130680000/469100211 ( 27.9%)
  step 44550000  msgs 133650000/469100211 ( 28.5%)
  step 45540000  msgs 136620000/469100211 ( 29.1%)
  step 46530000  msgs 139590000/469100211 ( 29.8%)
  step 47520000  msgs 142560000/469100211 ( 30.4%)
  step 48510000  msgs 145530000/469100211 ( 31.0%)
  step 49500000  msgs 148500000/469100211 ( 31.7%)
  step 50490000  msgs 151470000/469100211 ( 32.3%)
  step 51480000  msgs 154440000/469100211 ( 32.9%)
  step 52470000  msgs 157410000/469100211 ( 33.6%)
  step 53460000  msgs 160380000/469100211 ( 34.2%)
  step 54450000  msgs 163350000/469100211 ( 34.8%)
  step 55440000  msgs 166320000/469100211 ( 35.5%)
  step 56430000  msgs 169290000/469100211 ( 36.1%)
  step 57420000  msgs 172260000/469100211 ( 36.7%)
  step 58410000  msgs 175230000/469100211 ( 37.4%)
  step 59400000  msgs 178200000/469100211 ( 38.0%)
  step 60390000  msgs 181170000/469100211 ( 38.6%)
  step 61380000  msgs 184140000/469100211 ( 39.3%)
  step 62370000  msgs 187110000/469100211 ( 39.9%)
  step 63360000  msgs 190080000/469100211 ( 40.5%)
  step 64350000  msgs 193050000/469100211 ( 41.2%)
  step 65340000  msgs 196020000/469100211 ( 41.8%)
  step 66330000  msgs 198990000/469100211 ( 42.4%)
  step 67320000  msgs 201960000/469100211 ( 43.1%)
  step 68310000  msgs 204930000/469100211 ( 43.7%)
  step 69300000  msgs 207900000/469100211 ( 44.3%)
  step 70290000  msgs 210870000/469100211 ( 45.0%)
  step 71280000  msgs 213840000/469100211 ( 45.6%)
  step 72270000  msgs 216810000/469100211 ( 46.2%)
  step 73260000  msgs 219780000/469100211 ( 46.9%)
  step 74250000  msgs 222750000/469100211 ( 47.5%)
  step 75240000  msgs 225720000/469100211 ( 48.1%)
  step 76230000  msgs 228690000/469100211 ( 48.8%)
  step 77220000  msgs 231660000/469100211 ( 49.4%)
  step 78210000  msgs 234630000/469100211 ( 50.0%)
  step 79200000  msgs 237600000/469100211 ( 50.7%)
  step 80190000  msgs 240570000/469100211 ( 51.3%)
  step 81180000  msgs 243540000/469100211 ( 51.9%)
  step 82170000  msgs 246510000/469100211 ( 52.5%)
  step 83160000  msgs 249480000/469100211 ( 53.2%)
  step 84150000  msgs 252450000/469100211 ( 53.8%)
  step 85140000  msgs 255420000/469100211 ( 54.4%)
  step 86130000  msgs 258390000/469100211 ( 55.1%)
  step 87120000  msgs 261360000/469100211 ( 55.7%)
  step 88110000  msgs 264330000/469100211 ( 56.3%)
  step 89100000  msgs 267300000/469100211 ( 57.0%)
  step 90090000  msgs 270270000/469100211 ( 57.6%)
  step 91080000  msgs 273240000/469100211 ( 58.2%)
  step 92070000  msgs 276210000/469100211 ( 58.9%)
  step 93060000  msgs 279180000/469100211 ( 59.5%)
  step 94050000  msgs 282150000/469100211 ( 60.1%)
  step 95040000  msgs 285120000/469100211 ( 60.8%)
  step 96030000  msgs 288090000/469100211 ( 61.4%)
  step 97020000  msgs 291060000/469100211 ( 62.0%)
  step 98010000  msgs 294030000/469100211 ( 62.7%)
  step 99000000  msgs 297000000/469100211 ( 63.3%)
  step 99990000  msgs 299970000/469100211 ( 63.9%)
  step 100980000  msgs 302940000/469100211 ( 64.6%)
  step 101970000  msgs 305910000/469100211 ( 65.2%)
  step 102960000  msgs 308880000/469100211 ( 65.8%)
  step 103950000  msgs 311850000/469100211 ( 66.5%)
  step 104940000  msgs 314820000/469100211 ( 67.1%)
  step 105930000  msgs 317790000/469100211 ( 67.7%)
  step 106920000  msgs 320760000/469100211 ( 68.4%)
  step 107910000  msgs 323730000/469100211 ( 69.0%)
  step 108900000  msgs 326700000/469100211 ( 69.6%)
  step 109890000  msgs 329670000/469100211 ( 70.3%)
  step 110880000  msgs 332640000/469100211 ( 70.9%)
  step 111870000  msgs 335610000/469100211 ( 71.5%)
  step 112860000  msgs 338580000/469100211 ( 72.2%)
  step 113850000  msgs 341550000/469100211 ( 72.8%)
  step 114840000  msgs 344520000/469100211 ( 73.4%)
  step 115830000  msgs 347490000/469100211 ( 74.1%)
  step 116820000  msgs 350460000/469100211 ( 74.7%)
  step 117810000  msgs 353430000/469100211 ( 75.3%)
  step 118800000  msgs 356400000/469100211 ( 76.0%)
  step 119790000  msgs 359370000/469100211 ( 76.6%)
  step 120780000  msgs 362340000/469100211 ( 77.2%)
  step 121770000  msgs 365310000/469100211 ( 77.9%)
  step 122760000  msgs 368280000/469100211 ( 78.5%)
  step 123750000  msgs 371250000/469100211 ( 79.1%)
  step 124740000  msgs 374220000/469100211 ( 79.8%)
  step 125730000  msgs 377190000/469100211 ( 80.4%)
  step 126720000  msgs 380160000/469100211 ( 81.0%)
  step 127710000  msgs 383130000/469100211 ( 81.7%)
  step 128700000  msgs 386100000/469100211 ( 82.3%)
  step 129690000  msgs 389070000/469100211 ( 82.9%)
  step 130680000  msgs 392040000/469100211 ( 83.6%)
  step 131670000  msgs 395010000/469100211 ( 84.2%)
  step 132660000  msgs 397980000/469100211 ( 84.8%)
  step 133650000  msgs 400950000/469100211 ( 85.5%)
  step 134640000  msgs 403920000/469100211 ( 86.1%)
  step 135630000  msgs 406890000/469100211 ( 86.7%)
  step 136620000  msgs 409860000/469100211 ( 87.4%)
  step 137610000  msgs 412830000/469100211 ( 88.0%)
  step 138600000  msgs 415800000/469100211 ( 88.6%)
  step 139590000  msgs 418770000/469100211 ( 89.3%)
  step 140580000  msgs 421740000/469100211 ( 89.9%)
  step 141570000  msgs 424710000/469100211 ( 90.5%)
  step 142560000  msgs 427680000/469100211 ( 91.2%)
  step 143550000  msgs 430650000/469100211 ( 91.8%)
  step 144540000  msgs 433620000/469100211 ( 92.4%)
  step 145530000  msgs 436590000/469100211 ( 93.1%)
  step 146520000  msgs 439560000/469100211 ( 93.7%)
  step 147510000  msgs 442530000/469100211 ( 94.3%)
  step 148500000  msgs 445500000/469100211 ( 95.0%)
  step 149490000  msgs 448470000/469100211 ( 95.6%)
  step 150480000  msgs 451440000/469100211 ( 96.2%)
  step 151470000  msgs 454410000/469100211 ( 96.9%)
  step 152460000  msgs 457380000/469100211 ( 97.5%)
  step 153450000  msgs 460350000/469100211 ( 98.1%)
  step 154440000  msgs 463320000/469100211 ( 98.8%)
  step 155430000  msgs 466290000/469100211 ( 99.4%)
{
  "v2v_total_messages": 469100211,
  "v2v_collision_warnings": 5889885,
  "v2v_cooperative_maneuvers": 23462899,
  "v2v_coordination_events": 156366737,
  "v2v_message_types": {
    "cooperative_maneuver": 31266732,
    "beacon": 93814913,
    "lane_change_request": 23462899,
    "collision_warning": 5889885,
    "safety": 1932308
  },
  "v2v_communication_range_m": 100.0,
  "v2v_success_rate": 0.95,
  "v2v_dropped_messages": 317700998,
  "v2v_delivery_ratio": 0.3227,
  "v2v_successful_maneuvers": 12540123,
  "v2v_ttc_threshold_s": 3.0,
  "v2v_dedup_window_s": 1.0,
  "v2v_current_time_s": 15636673.66,
  "v2v_collision_detections": 5889885,
  "v2v_dedup_suppressed": 0,
  "v2v_total_comms_target": 469100211,
  "v2v_steps": 156366737,
  "v2v_seed": 2014,
  "v2v_elapsed_s": 1033.3553,
  "v2v_msgs_per_sec": 453958.3
}

Saved -> v5.json



  
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional


MESSAGE_TYPES = frozenset({
    "safety",
    "collision_warning",
    "lane_change_request",
    "cooperative_maneuver",
    "beacon",
})


# ============================================================
# Configuration
# ============================================================
@dataclass
class V2VConfig:
    message_range_m: float = 100.0
    reference_success_rate: float = 0.95
    path_loss_exponent: float = 2.0
    min_gap_m: float = 5.0
    ttc_threshold_s: float = 3.0
    dedup_window_s: float = 1.0
    rng_seed: Optional[int] = None

    def __post_init__(self) -> None:
        numeric = (
            ("message_range_m", self.message_range_m),
            ("reference_success_rate", self.reference_success_rate),
            ("path_loss_exponent", self.path_loss_exponent),
            ("min_gap_m", self.min_gap_m),
            ("ttc_threshold_s", self.ttc_threshold_s),
            ("dedup_window_s", self.dedup_window_s),
        )
        for name, value in numeric:
            if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                raise ValueError(f"{name} must be a finite number")

        if self.message_range_m <= 0:
            raise ValueError("message_range_m must be > 0")
        if not 0.0 <= self.reference_success_rate <= 1.0:
            raise ValueError("reference_success_rate must be in [0, 1]")
        if self.path_loss_exponent <= 0:
            raise ValueError("path_loss_exponent must be > 0")
        if self.min_gap_m < 0:
            raise ValueError("min_gap_m must be >= 0")
        if self.ttc_threshold_s <= 0:
            raise ValueError("ttc_threshold_s must be > 0")
        if self.dedup_window_s < 0:
            raise ValueError("dedup_window_s must be >= 0")


# ============================================================
# Communication module
# ============================================================
class V2VCommunication:
    """V2V (Vehicle-to-Vehicle) Communication Module."""

    def __init__(self, config: Optional[V2VConfig] = None) -> None:
        self.config = config or V2VConfig()
        self._rng = random.Random(self.config.rng_seed)

        # counters
        self.message_count = 0
        self.dropped_messages = 0
        self.collision_detections = 0     # threshold crossed
        self.collision_warnings = 0       # warning actually emitted (post-dedup)
        self.cooperative_maneuvers = 0
        self.successful_maneuvers = 0
        self.vehicle_coordination_events: dict[str, int] = defaultdict(int)

        # temporal state
        self._current_time = 0.0
        self._warned_at: dict[tuple, float] = {}

    # ---------- backward-compatible properties ----------
    @property
    def message_range(self) -> float:
        return self.config.message_range_m

    @property
    def communication_success_rate(self) -> float:
        return self.config.reference_success_rate

    # ---------- lifecycle ----------
    def reset(self) -> None:
        self.message_count = 0
        self.dropped_messages = 0
        self.collision_detections = 0
        self.collision_warnings = 0
        self.cooperative_maneuvers = 0
        self.successful_maneuvers = 0
        self.vehicle_coordination_events.clear()
        self._current_time = 0.0
        self._warned_at.clear()
        self._rng = random.Random(self.config.rng_seed)

    def step_time(self, dt: float) -> None:
        if not isinstance(dt, (int, float)) or not math.isfinite(float(dt)):
            raise ValueError("dt must be a finite number")
        if dt < 0:
            raise ValueError("dt must be >= 0")
        self._current_time += dt

    # ---------- validation helpers ----------
    @staticmethod
    def _validate_id(identifier: object, name: str) -> str:
        if not isinstance(identifier, str) or not identifier.strip():
            raise ValueError(f"{name} must be a non-empty string")
        return identifier.strip()

    @staticmethod
    def _normalize_targets(target_ids: Iterable[str]) -> list[str]:
        if target_ids is None:
            raise ValueError("target_ids must be an iterable of non-empty strings")
        targets: list[str] = []
        for target_id in target_ids:
            if not isinstance(target_id, str) or not target_id.strip():
                raise ValueError("target_ids must contain only non-empty strings")
            targets.append(target_id.strip())
        return targets

    @staticmethod
    def _finite_float(value: float, name: str) -> float:
        if not isinstance(value, (int, float)) or not math.isfinite(float(value)):
            raise ValueError(f"{name} must be a finite number")
        return float(value)

    # ---------- probability model ----------
    def _success_prob(self, distance_m: Optional[float]) -> float:
        if distance_m is None:
            return self.config.reference_success_rate
        d = max(0.0, self._finite_float(distance_m, "distance_m"))
        if d >= self.config.message_range_m:
            return 0.0
        ratio = d / self.config.message_range_m
        return (self.config.reference_success_rate
                * (1.0 - ratio) ** self.config.path_loss_exponent)

    # ---------- public API ----------
    def send_cooperative_message(
        self,
        source_id: str,
        target_ids: Iterable[str],
        message_type: str = "safety",
        distance_m: Optional[float] = None,
    ) -> int:
        """Broadcast a V2V message; return number of targets that received it."""
        self._validate_id(source_id, "source_id")
        if message_type not in MESSAGE_TYPES:
            raise ValueError(f"unknown message_type {message_type!r}")
        targets = self._normalize_targets(target_ids)
        if not targets:
            return 0
        if distance_m is not None:
            self._finite_float(distance_m, "distance_m")

        self.vehicle_coordination_events[message_type] += 1
        self.message_count += len(targets)

        p = self._success_prob(distance_m)
        successful = sum(1 for _ in targets if self._rng.random() < p)
        self.dropped_messages += len(targets) - successful
        return successful

    def detect_collision_risk(
        self,
        vehicle_id: str,
        nearby_vehicles: Iterable[str],
        gap: float,
        relative_speed: float,
    ) -> bool:
        """Warn if gap or TTC crosses thresholds; deduplicated per (pair, window)."""
        vehicle_id = self._validate_id(vehicle_id, "vehicle_id")
        nearby = self._normalize_targets(nearby_vehicles)
        if not nearby:
            return False
        gap = self._finite_float(gap, "gap")
        relative_speed = self._finite_float(relative_speed, "relative_speed")
        if gap < 0 or relative_speed < 0:
            raise ValueError("gap and relative_speed must be >= 0")
        if relative_speed <= 0:
            return False

        ttc = gap / relative_speed
        if gap >= self.config.min_gap_m and ttc >= self.config.ttc_threshold_s:
            return False

        # Threshold crossed
        self.collision_detections += 1

        key = (vehicle_id, tuple(sorted(nearby)))
        last = self._warned_at.get(key)
        if last is not None and (self._current_time - last) < self.config.dedup_window_s:
            return True   # already warned this pair recently — suppressed

        self._warned_at[key] = self._current_time
        self.collision_warnings += 1
        self.send_cooperative_message(
            vehicle_id, key[1], "collision_warning", distance_m=gap
        )
        return True

    def coordinate_lane_change(
        self,
        source_id: str,
        target_lane: str,
        adjacent_vehicles: Iterable[str],
        distance_m: Optional[float] = None,
    ) -> bool:
        """Request a lane change from adjacent vehicles (returns True if any target)."""
        if not isinstance(target_lane, str) or not target_lane:
            raise ValueError("target_lane must be a non-empty string")

        targets = self._normalize_targets(adjacent_vehicles)  # v3: strict validation
        if not targets:
            return False

        self.cooperative_maneuvers += 1
        ack = self.send_cooperative_message(
            source_id, targets, "lane_change_request", distance_m=distance_m
        )
        if ack > 0:
            self.successful_maneuvers += 1
        return True

    # ---------- reporting ----------
    def get_metrics(self) -> dict:
        total_coordination = sum(self.vehicle_coordination_events.values())
        delivered = self.message_count - self.dropped_messages
        delivery_ratio = (delivered / self.message_count) if self.message_count else 1.0

        return {
            # --- original v1 keys (unchanged names) ---
            "v2v_total_messages": self.message_count,
            "v2v_collision_warnings": self.collision_warnings,
            "v2v_cooperative_maneuvers": self.cooperative_maneuvers,
            "v2v_coordination_events": total_coordination,
            "v2v_message_types": dict(self.vehicle_coordination_events),
            "v2v_communication_range_m": self.config.message_range_m,
            "v2v_success_rate": self.config.reference_success_rate,
            # --- v2 additive metrics ---
            "v2v_dropped_messages": self.dropped_messages,
            "v2v_delivery_ratio": round(delivery_ratio, 4),
            "v2v_successful_maneuvers": self.successful_maneuvers,
            "v2v_ttc_threshold_s": self.config.ttc_threshold_s,
            "v2v_dedup_window_s": self.config.dedup_window_s,
            "v2v_current_time_s": round(self._current_time, 3),
            # --- v3 additions ---
            "v2v_collision_detections": self.collision_detections,
            "v2v_dedup_suppressed": self.collision_detections - self.collision_warnings,
        }


# ============================================================
# Driver
# ============================================================
def _sample_neighbors(
    vehicles: list[str], rng: random.Random, src_idx: int, k: int
) -> list[str]:
    """Sample k distinct neighbours excluding source — O(k), not O(N)."""
    n = len(vehicles)
    if n <= 1 or k <= 0:
        return []
    k = min(k, n - 1)
    idxs = rng.sample(range(n - 1), k)          # 0..n-2
    return [vehicles[i if i < src_idx else i + 1] for i in idxs]


def run_v2v(
    total_comms: int,
    seed: int,
    vehicles_n: int,
    targets_per_msg: int,
    probs: dict[str, float],
    cfg: V2VConfig,
    step_dt: float = 0.1,
    progress_every: int = 0,
) -> dict:
    """Drive V2VCommunication to exactly ``total_comms`` messages; return metrics."""
    if total_comms <= 0:
        raise ValueError("total_comms must be > 0")
    if vehicles_n <= 1:
        raise ValueError("vehicles_n must be > 1")
    if targets_per_msg <= 0:
        raise ValueError("targets_per_msg must be > 0")

    v2v = V2VCommunication(cfg)
    rng = random.Random(seed)
    vehicles = [f"veh_{i:04d}" for i in range(vehicles_n)]
    n_vehicles = len(vehicles)

    # normalise event distribution
    names = list(probs.keys())
    total_w = sum(probs.values()) or 1.0
    cum_weights: list[float] = []
    acc = 0.0
    for n in names:
        acc += probs[n] / total_w
        cum_weights.append(acc)

    def pick_event() -> str:
        u = rng.random()
        for i, c in enumerate(cum_weights):
            if u <= c:
                return names[i]
        return names[-1]

    t0 = time.perf_counter()
    step = 0
    while v2v.message_count < total_comms:
        step += 1
        v2v.step_time(step_dt)

        remaining = total_comms - v2v.message_count
        k = min(targets_per_msg, n_vehicles - 1, remaining)
        src_idx = rng.randrange(n_vehicles)
        src = vehicles[src_idx]
        neighbors = _sample_neighbors(vehicles, rng, src_idx, k)

        dist = rng.uniform(5.0, cfg.message_range_m * 0.95)
        before = v2v.message_count
        event = pick_event()

        if event == "collision":
            gap = rng.uniform(1.0, 10.0)
            rel = rng.uniform(0.5, 5.0)
            v2v.detect_collision_risk(src, neighbors, gap, rel)
        elif event == "lane_change":
            v2v.coordinate_lane_change(src, "left_lane", neighbors, distance_m=dist)
        elif event == "beacon":
            v2v.send_cooperative_message(src, neighbors, "beacon", distance_m=dist)
        else:  # coop / safety
            v2v.send_cooperative_message(
                src, neighbors, "cooperative_maneuver", distance_m=dist
            )

        # Reconcile: dedup or threshold pass may suppress the emission.
        emitted = v2v.message_count - before
        if emitted == 0:
            remaining = total_comms - v2v.message_count
            if remaining > 0:
                top = min(len(neighbors), remaining)
                v2v.send_cooperative_message(
                    src, neighbors[:top], "safety", distance_m=dist
                )

        if progress_every and step % progress_every == 0:
            pct = v2v.message_count / total_comms * 100.0
            print(
                f"  step {step:>7d}  msgs {v2v.message_count:>7d}/{total_comms} "
                f"({pct:5.1f}%)",
                file=sys.stderr, flush=True,
            )

    elapsed = time.perf_counter() - t0
    assert v2v.message_count == total_comms, (
        f"target {total_comms}, got {v2v.message_count}"
    )

    metrics = v2v.get_metrics()
    metrics["v2v_total_comms_target"] = total_comms
    metrics["v2v_steps"] = step
    metrics["v2v_seed"] = seed
    metrics["v2v_elapsed_s"] = round(elapsed, 4)
    metrics["v2v_msgs_per_sec"] = round(
        total_comms / elapsed if elapsed > 0 else 0.0, 1
    )
    return metrics


def run_demo() -> None:
    v2v = V2VCommunication(V2VConfig(rng_seed=42))

    for i in range(3):
        v2v.step_time(0.1)
        v2v.detect_collision_risk(f"vehicle_{i}", ["vehicle_0", "vehicle_1"], 4.0, 2.5)

    for i in range(2):
        v2v.step_time(0.1)
        v2v.coordinate_lane_change(
            f"vehicle_{i}", "left_lane", ["adjacent_1", "adjacent_2"], distance_m=20.0
        )

    print("V2V Metrics:")
    for key, value in v2v.get_metrics().items():
        print(f"  {key}: {value}")


# ============================================================
# CLI
# ============================================================
def build_argparser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="V2V communication driver + module (merged)"
    )
    ap.add_argument("--demo", action="store_true",
                    help="Run built-in smoke demo instead of a target run")
    ap.add_argument("--total-comms", type=int, default=None,
                    help="Exact number of V2V messages to emit")
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--vehicles", type=int, default=200)
    ap.add_argument("--targets-per-msg", type=int, default=3)

    ap.add_argument("--collision-prob",   type=float, default=0.05)
    ap.add_argument("--lane-change-prob", type=float, default=0.15)
    ap.add_argument("--beacon-prob",      type=float, default=0.60)
    ap.add_argument("--coop-prob",        type=float, default=0.20)

    ap.add_argument("--message-range-m",    type=float, default=100.0)
    ap.add_argument("--success-rate",       type=float, default=0.95)
    ap.add_argument("--path-loss-exponent", type=float, default=2.0)
    ap.add_argument("--min-gap-m",          type=float, default=5.0)
    ap.add_argument("--ttc-threshold-s",    type=float, default=3.0)
    ap.add_argument("--dedup-window-s",     type=float, default=1.0)
    ap.add_argument("--step-dt",            type=float, default=0.1)

    ap.add_argument("--progress-every", type=int, default=0,
                    help="Print progress every N steps (0 = silent)")
    ap.add_argument("--out", default=None, help="Write metrics JSON to this path")
    ap.add_argument("--quiet", action="store_true", help="Suppress stdout JSON")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    ap = build_argparser()
    args = ap.parse_args(argv)

    if args.demo:
        run_demo()
        return 0

    if args.total_comms is None:
        ap.error("--total-comms is required unless --demo is set")
    if args.total_comms <= 0:
        ap.error("--total-comms must be > 0")
    if args.vehicles <= 1:
        ap.error("--vehicles must be > 1")
    if args.targets_per_msg <= 0:
        ap.error("--targets-per-msg must be > 0")

    cfg = V2VConfig(
        message_range_m=args.message_range_m,
        reference_success_rate=args.success_rate,
        path_loss_exponent=args.path_loss_exponent,
        min_gap_m=args.min_gap_m,
        ttc_threshold_s=args.ttc_threshold_s,
        dedup_window_s=args.dedup_window_s,
        rng_seed=args.seed,
    )
    probs = {
        "collision":   args.collision_prob,
        "lane_change": args.lane_change_prob,
        "beacon":      args.beacon_prob,
        "coop":        args.coop_prob,
    }

    try:
        metrics = run_v2v(
            total_comms=args.total_comms,
            seed=args.seed,
            vehicles_n=args.vehicles,
            targets_per_msg=args.targets_per_msg,
            probs=probs,
            cfg=cfg,
            step_dt=args.step_dt,
            progress_every=args.progress_every,
        )
    except ValueError as exc:
        ap.error(str(exc))

    if not args.quiet:
        print(json.dumps(metrics, indent=2, default=str))
    if args.out:
        Path(args.out).write_text(json.dumps(metrics, indent=2, default=str))
        print(f"\nSaved -> {args.out}", file=sys.stderr)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
