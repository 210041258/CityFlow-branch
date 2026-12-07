#!/usr/bin/env python3
"""
Multi-Attack V2X/V2V Training with Real-World Traffic Formulas
==============================================================
Full pipeline (policy + algorithm + dataset feedback + multi-sim + reward +
V2X->V2V signalling + attack-factor encoding to the action-space threshold):

  1. Generate one dataset per attack profile using dataset.py's generator
     (jamming, wormhole, tamper, replay_burst, dos).
  2. Build a MultiSimulator (several child mock simulators) under one env.
  3. For every dataset row (dataset feedback):
        - encode the attack factors (latency, validity, BER, packet error,
          SNR, load) into a single attack-pressure scalar f in [0, 1];
        - enclose the operational parameters:
            gaps      : safe braking gap  d = v*tau + v^2 / (2*a)
            ratios    : degree of saturation X = q / c
            fractions : green fraction g/C
        - implement the real-world formulas:
            Webster uniform delay  d1 = 0.5*C*(1 - g/C)^2 / (1 - min(1,X)*g/C)
            BPR volume-delay       t  = t0 * (1 + alpha * X^beta)
  4. Algorithm control (TrafficControlAlgorithm) + DQN policy choose phases;
     a V2X broadcast emits a signal that triggers V2V cooperative messages.
  5. An 8 x 8 logistic-signature grid shapes attack pressure and recap
     components; the logistic threshold score drives phase-switch actions,
     while the environment enforces min-green for agent actions.
  6. RewardCalculator scores every step; results aggregate to CSV + console.

Runnable as a script or importable (`run_multi_attack_training`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, TypeVar, cast

# Avoid nested BLAS worker pools alongside the DQN's own intersection workers.
for _thread_var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_thread_var, "1")

import numpy as np

# multi_sim / action_space / reward_calculator use bare module imports, so the
# package directory must be importable on sys.path. The `cityflow_features.*`
# imports need the repo root (parent of the package) on sys.path.
_INSPECT_DIR = Path(__file__).resolve().parent
_PKG_DIR = _INSPECT_DIR.parent            # parent package/repository layout
_REPO_ROOT = _PKG_DIR.parent
_LOCAL_PKG_DIR = _INSPECT_DIR / "cityflow_features"
for _p in (
    str(_REPO_ROOT),
    str(_PKG_DIR),
    str(_INSPECT_DIR),
    str(_LOCAL_PKG_DIR),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_MultiSimulator: Any
try:
    from cityflow_features.dataset import SimulationConfig, DatagramGenerator  # type: ignore[reportAssignmentType]
    from cityflow_features.run import (  # type: ignore[reportAssignmentType]
        DQNConfig,  # type: ignore[reportAssignmentType]
        DQNController,  # type: ignore[reportAssignmentType]
        MockTrafficSimulator,  # type: ignore[reportAssignmentType]
        TrafficSignalEnv,  # type: ignore[reportAssignmentType]
    )
    from cityflow_features.v2x_communication import V2XCommunication  # type: ignore[reportAssignmentType]
    from cityflow_features.v2v_communication import V2VCommunication  # type: ignore[reportAssignmentType]
    from cityflow_features.object_closure_parameters import ObjectClosureParameters  # type: ignore[reportAssignmentType]
    from cityflow_features.congestion_state_space import CongestionStateSpace  # type: ignore[reportAssignmentType]
    from cityflow_features.traffic_control_algorithm import TrafficControlAlgorithm  # type: ignore[reportAssignmentType]
    from cityflow_features.reward_calculator import RewardCalculator  # type: ignore[reportAssignmentType]
    from cityflow_features.action_space import ActionSpace  # type: ignore[reportAssignmentType]
    from multi_sim import MultiSimulator as _ImportedMultiSimulator
    _MultiSimulator = _ImportedMultiSimulator
except ModuleNotFoundError as exc:
    missing_module = exc.name or "an imported module"
    print(
        f"[info] Missing dependency '{missing_module}'; using the built-in "
        "lightweight fallback. Results are mock metrics, not real DQN training."
    )

    @dataclass(frozen=True)
    class NaturalConfig:
        name: str
        capacity: float
        snr_db: float
        demand_multiplier: float

    @dataclass
    class SimulationConfig:
        target_rows: int = 300
        num_intersections: int = 30
        max_queue_per_intersection: float = 100.0
        min_green_time: int = 3
        epsilon: float = 0.1
        pressure_threshold: float = 0.3
        realtime_latency_limit_ms: float = 5.0
        seed: int = 42
        naturals: Tuple[NaturalConfig, ...] = (
            NaturalConfig("N-clear", 100.0, 20.0, 1.0),
            NaturalConfig("N-rain", 90.0, 12.0, 0.95),
            NaturalConfig("N-snow", 75.0, 8.0, 0.75),
            NaturalConfig("N-fog", 80.0, 10.0, 0.90),
            NaturalConfig("N-accident", 70.0, 10.0, 0.70),
        )

    class DatagramGenerator:
        def __init__(self, config: SimulationConfig):
            self.config = config

        def generate(self, out_path: Path) -> None:
            rng = np.random.default_rng(self.config.seed)
            nat = self.config.naturals[0]
            n = self.config.num_intersections
            fields = [
                "Queues_Per_Intersection", "Phases_Per_Intersection",
                "Total_Queue", "Crypto_Latency_MS", "Datagram_Valid",
                "Residual_BER", "Packet_Error_Prob", "SNR_dB",
            ]
            with out_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                for step in range(self.config.target_rows):
                    queues = rng.uniform(2.0, 18.0, n)
                    traffic_scale = nat.demand_multiplier * (1.0 + 0.15 * math.sin(step / 12.0))
                    queues *= traffic_scale
                    phases = [int(rng.integers(0, 4)) for _ in range(n)]
                    snr = float(nat.snr_db + rng.normal(0.0, 1.5))
                    attack_active = rng.random() < (0.35 if nat.name != "N-clear" else 0.15)
                    valid = not attack_active or rng.random() > 0.35
                    latency = float(rng.uniform(0.5, self.config.realtime_latency_limit_ms * 1.2))
                    if attack_active:
                        latency += rng.uniform(0.0, self.config.realtime_latency_limit_ms)
                    writer.writerow({
                        "Queues_Per_Intersection": json.dumps(queues.tolist()),
                        "Phases_Per_Intersection": json.dumps(phases),
                        "Total_Queue": float(queues.sum()),
                        "Crypto_Latency_MS": latency,
                        "Datagram_Valid": "true" if valid else "false",
                        "Residual_BER": float(rng.uniform(1e-6, 2e-3)),
                        "Packet_Error_Prob": float(rng.uniform(0.0, 0.45)),
                        "SNR_dB": snr,
                    })

    @dataclass
    class DQNConfig:
        num_threads: int = 2
        state_dim: int = 12
        action_dim: int = 2
        hidden_dim: int = 64
        learning_rate: float = 1e-3
        gamma: float = 0.95
        epsilon: float = 0.1
        epsilon_decay: float = 0.995
        epsilon_min: float = 0.01
        buffer_size: int = 10000
        batch_size: int = 32
        target_update_freq: int = 100

    class DQNController:
        def __init__(self, config: DQNConfig, num_intersections: int, rng):
            self.config = config
            self.num_intersections = num_intersections
            self.rng = rng
            self.epsilon = config.epsilon
            self.step_count = 0

        def update(self, queues, arrivals, capacity, latency_ms,
                   channel_load, attack_injected, valid, step):
            _ = (arrivals, capacity, latency_ms, channel_load, attack_injected, step)
            queues = np.asarray(queues, dtype=np.float32)
            explore = self.rng.random(len(queues)) < self.epsilon
            actions = np.where(explore,
                               self.rng.integers(0, 2, len(queues)),
                               np.where(queues > 12.0, 1, 0))
            switches = int(np.count_nonzero(actions))
            reward = float(
                10.0 - 0.5 * queues.mean() - 50.0 * (not valid)
                - 0.02 * queues.var() + 0.5 * switches
            )
            self.step_count += 1
            self.epsilon = max(self.config.epsilon_min,
                               self.epsilon * self.config.epsilon_decay)
            return {"reward": reward, "switches": switches,
                    "actions": actions, "epsilon": self.epsilon}

        def shutdown(self) -> None:
            pass

    class MockTrafficSimulator:
        def __init__(self, num_intersections: int, num_phases: int = 4, seed: int = 42):
            self.num_intersections = num_intersections
            self.num_phases = num_phases
            self.rng = np.random.default_rng(seed)
            self.states = [{
                "vehicles_ns": 5.0, "vehicles_ew": 5.0,
                "phase_index": i % num_phases,
                "cleared_total": 1.0, "stopped": 1.0,
            } for i in range(num_intersections)]

        def get_intersection_state(self, iid: str):
            index = min(int(iid.rsplit("_", 1)[1]), len(self.states) - 1)
            return self.states[index]

    class _FallbackMultiSimulator:
        def __init__(self, num_intersections: int, children):
            self.num_intersections = num_intersections
            self.children = children

        def get_intersection_state(self, iid: str):
            i = int(iid.rsplit("_", 1)[1])
            for simulator, ids in self.children:
                if iid in ids:
                    local = ids.index(iid)
                    state = simulator.get_intersection_state(f"int_{local}")
                    return state
            raise KeyError(iid)

        def get_metrics(self):
            return {"multi_sim_num_children": len(self.children)}

    _MultiSimulator = _FallbackMultiSimulator

    class TrafficSignalEnv:
        def __init__(self, num_intersections, num_phases, simulator,
                     max_steps, seed=42):
            self.num_intersections = num_intersections
            self.num_phases = num_phases
            self.simulator = simulator
            self.max_steps = max_steps
            self.min_green_steps = 3
            self._current_phase = [0] * num_intersections
            self._phase_hold_steps = [self.min_green_steps] * num_intersections
            self.rng = np.random.default_rng(seed)

        def reset(self, seed=None):
            if seed is not None:
                self.rng = np.random.default_rng(seed)
            self._current_phase = [0] * self.num_intersections
            self._phase_hold_steps = [self.min_green_steps] * self.num_intersections
            return np.zeros(12, dtype=np.float32), {}

        def step(self, actions):
            for i, action in enumerate(actions):
                action = int(action)
                if action != self._current_phase[i]:
                    self._current_phase[i] = action
                    self._phase_hold_steps[i] = 0
                else:
                    self._phase_hold_steps[i] += 1
            obs = np.zeros(12, dtype=np.float32)
            truncated = False
            info = {}
            return obs, 0.0, False, truncated, info

        def close(self) -> None:
            pass

    class V2XCommunication:
        def __init__(self):
            self.messages = 0
            self.optimizations = 0
            self.latency = []

        def broadcast_signal_state(self, *args, **kwargs):
            _ = (args, kwargs)
            self.messages += 1
            self.latency.append(float(np.random.default_rng().uniform(1.0, 5.0)))

        def optimize_signal_timing(self, *args, **kwargs):
            _ = args
            self.optimizations += 1
            return bool(kwargs.get("congestion_level", 0.0) > 0.5)

        def get_metrics(self):
            return {
                "v2x_total_messages": self.messages,
                "v2x_avg_latency_ms": float(np.mean(self.latency)) if self.latency else 0.0,
                "v2x_signal_optimizations": self.optimizations,
            }

    class V2VCommunication:
        def __init__(self):
            self.messages = 0
            self.warnings = 0
            self.maneuvers = 0

        def send_cooperative_message(self, *args, **kwargs):
            _ = args
            self.messages += 1
            if kwargs.get("message_type") == "v2x_signal":
                self.maneuvers += 1

        def detect_collision_risk(self, *args, **kwargs):
            _ = args
            if kwargs.get("gap", 100.0) < 10.0:
                self.warnings += 1

        def get_metrics(self):
            return {
                "v2v_total_messages": self.messages,
                "v2v_collision_warnings": self.warnings,
                "v2v_cooperative_maneuvers": self.maneuvers,
            }

    class ObjectClosureParameters:
        def __init__(self):
            self.violations = 0
            self.near_misses = 0

        def check_safety_constraint(self, vehicle_gap, relative_speed, max_speed):
            if vehicle_gap < 5.0 or relative_speed > max_speed:
                self.violations += 1
            elif vehicle_gap < 12.0:
                self.near_misses += 1

        def get_metrics(self):
            return {
                "safety_constraint_violations": self.violations,
                "safety_near_miss_events": self.near_misses,
            }

    class CongestionStateSpace:
        def __init__(self):
            self.distribution = {i: 0 for i in range(5)}

        def update_state(self, saturation):
            state = min(4, max(0, int(saturation * 5)))
            self.distribution[state] += 1

        def get_metrics(self):
            return {"congestion_state_distribution": dict(self.distribution)}

    class TrafficControlAlgorithm:
        def __init__(self, algorithm_type):
            self.algorithm_type = algorithm_type
            self.decisions = 0

        def control_signal(self, iid, vehicle_count_ns, vehicle_count_ew,
                           waiting_ns, waiting_ew, current_time,
                           current_congestion):
            _ = (iid, waiting_ns, waiting_ew, current_congestion)
            self.decisions += 1
            if self.algorithm_type == "fixed-time":
                phase = (current_time // 3) % 4
            else:
                phase = 0 if vehicle_count_ns >= vehicle_count_ew else 2
            return phase, 3

        def get_metrics(self):
            return {
                "algorithm_type": self.algorithm_type,
                "algorithm_total_decisions": self.decisions,
            }

    class RewardCalculator:
        def __init__(self, num_intersections):
            self.num_intersections = num_intersections
            self.total_reward = 0.0
            self.episodes = 0

        def compute(self, iid, obs, cleared_vehicles, stopped_vehicles, sim_dt):
            _ = (iid, sim_dt)
            reward = float(cleared_vehicles - stopped_vehicles * 0.5 -
                           2.0 * obs["queue_ratio"])
            self.total_reward += reward
            return {"reward": reward}

        def get_metrics(self):
            return {"reward_avg_episode_return": self.total_reward /
                    max(1.0, float(self.num_intersections))}

    class ActionSpace:
        def __init__(self, num_intersections, num_phases, mode, seed=42):
            _ = (mode, seed)
            self.num_intersections = num_intersections
            self.num_phases = num_phases

        def get_action_mask(self, phases, can_switch):
            return [[phase for phase in range(self.num_phases)
                     if can_switch[i] or phase == phases[i]]
                    for i in range(len(phases))]

        def validate(self, actions):
            if any(int(a) < 0 or int(a) >= self.num_phases for a in actions):
                raise ValueError("Action outside valid phase range")


# ============================================================
# 1. ATTACK PROFILES
# ============================================================
@dataclass(frozen=True)
class AttackProfile:
    """One V2X/V2V attack scenario mapped onto a dataset natural condition."""
    name: str
    natural_condition: str      # dataset.py NaturalConfig name
    demand_multiplier: float    # traffic demand under the attack
    snr_db: float               # channel quality under the attack
    latency_budget_ms: float    # crypto latency budget before datagram is stale
    tau_s: float = 1.0          # driver reaction time (s) for the gap formula
    decel_ms2: float = 4.5      # comfortable deceleration (m/s^2)


ATTACK_PROFILES: Tuple[AttackProfile, ...] = (
    AttackProfile("jamming",      "N-snow",    0.75,  8.0, 5.0),
    AttackProfile("wormhole",     "N-rain",    0.95, 12.0, 5.0),
    AttackProfile("tamper",       "N-accident",0.70, 10.0, 5.0),
    AttackProfile("replay_burst", "N-clear",   1.00, 20.0, 5.0),
    AttackProfile("dos",          "N-accident",0.70, 10.0, 3.0),
)

# Real-world formula constants
FREE_FLOW_SPEED_MS: float = 15.0     # m/s  (matches safety max speed)
CYCLE_LENGTH_S: float = 60.0         # C, signal cycle length (s)
BPR_ALPHA: float = 0.15              # BPR alpha coefficient
BPR_BETA: float = 4.0               # BPR beta exponent
MAX_QUEUE_CAPACITY: float = 100.0    # per-intersection queue capacity
ATTACK_THRESHOLD: float = 0.3        # action-space switch threshold on f

# Scale presets: total intersections controlled in the network.
SCALE_PRESETS: Dict[str, int] = {
    "small": 5,
    "mid": 100,      # 10x10 grid
    "large": 576,    # 24x24 grid
}


# ============================================================
# LOGISTIC SIGNATURES
# ============================================================
@dataclass(frozen=True, slots=True)
class LogisticSignature:
    """Validated, overflow-safe logistic signature."""

    L: float
    k: float
    x0: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(value) for value in (self.L, self.k, self.x0)):
            raise ValueError("Logistic signature parameters must be finite")
        if self.L < 0.0:
            raise ValueError("Logistic signature L must be non-negative")
        if self.k < 0.0:
            raise ValueError("Logistic signature k must be non-negative")

    @property
    def parameters(self) -> Tuple[float, float, float]:
        return (self.L, self.k, self.x0)

    @property
    def midpoint(self) -> float:
        return self.x0

    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the signature without exponential overflow."""
        values = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Logistic signature input must be finite")

        z = self.k * (values - self.x0)
        result = np.empty_like(z, dtype=float)
        positive = z >= 0.0
        result[positive] = self.L / (1.0 + np.exp(-z[positive]))
        exp_z = np.exp(z[~positive])
        result[~positive] = self.L * exp_z / (1.0 + exp_z)
        if np.ndim(result) == 0:
            return float(result)
        return result

    def derivative(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the analytical first derivative."""
        values = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Logistic signature input must be finite")
        z = self.k * (values - self.x0)
        exp_neg_abs_z = np.exp(-np.abs(z))
        result = self.L * self.k * exp_neg_abs_z / (1.0 + exp_neg_abs_z) ** 2
        if np.ndim(result) == 0:
            return float(result)
        return result

    def inverse(self, y: float) -> float:
        """Invert an interior output value."""
        if not math.isfinite(y):
            raise ValueError("Logistic signature output must be finite")
        if y <= 0.0 or y >= self.L:
            raise ValueError("Inverse output must be strictly between 0 and L")
        if self.k == 0.0:
            raise ValueError("Inverse is undefined for k = 0")
        return float(self.x0 - math.log(self.L / y - 1.0) / self.k)

    def __call__(self, x: float | np.ndarray) -> float | np.ndarray:
        return self.evaluate(x)


def _scenario_signature_assets(
    latency_index: int,
    loss_index: int,
) -> Tuple[float, float, float]:
    """Return logistic (L, k, x0) parameters for one 8 x 8 stress-grid cell."""
    if not 0 <= latency_index < 8 or not 0 <= loss_index < 8:
        raise IndexError("Scenario signature grid position must be within 8 x 8")

    latency = latency_index / 7.0
    loss = loss_index / 7.0
    stress = float(np.clip(
        0.58 * latency + 0.42 * loss + 0.08 * latency * loss,
        0.0,
        1.0,
    ))
    stress = stress * stress * (3.0 - 2.0 * stress)
    return (
        140.0 + 151.2 * stress,
        0.0143 + 0.01887 * stress,
        0.05 + 0.315 * stress,
    )


SCENARIO_SIGNATURES: Dict[str, LogisticSignature] = {}
for _latency_index in range(8):
    for _loss_index in range(8):
        _scenario_key = f"S{_latency_index * 8 + _loss_index + 1:02d}"
        SCENARIO_SIGNATURES[_scenario_key] = LogisticSignature(
            *_scenario_signature_assets(_latency_index, _loss_index)
        )

ATTACK_PRESSURE_INPUT_SCALE = 100.0
ATTACK_THRESHOLD_STEEPNESS = 12.0
RECAP_COMPONENT_SIGNATURE = LogisticSignature(L=1.0, k=6.0, x0=0.5)
RECAP_REWARD_SIGNATURE = LogisticSignature(L=1.0, k=2.0, x0=0.0)


def _normalized_logistic(
    value: float,
    signature: LogisticSignature,
    input_min: float = 0.0,
    input_max: float = 1.0,
) -> float:
    """Map a logistic response over a bounded input interval back to [0, 1]."""
    if not math.isfinite(value):
        raise ValueError("Logistic input must be finite")
    if input_max <= input_min:
        raise ValueError("Logistic input range must be increasing")
    clipped = min(input_max, max(input_min, value))
    low = float(signature.evaluate(input_min))
    high = float(signature.evaluate(input_max))
    if high <= low:
        raise ValueError("Logistic signature must increase over the input range")
    return min(
        1.0,
        max(0.0, (float(signature.evaluate(clipped)) - low) / (high - low)),
    )


def logistic_threshold_score(value: float, threshold: float) -> float:
    """Return the logistic activation score for an attack-pressure threshold."""
    if not math.isfinite(value) or not math.isfinite(threshold):
        raise ValueError("Threshold inputs must be finite")
    return float(LogisticSignature(
        L=1.0,
        k=ATTACK_THRESHOLD_STEEPNESS,
        x0=threshold,
    ).evaluate(value))


# ============================================================
# 2. DATASET GENERATION (one per attack)
# ============================================================
def _profile_to_natural(profile: AttackProfile):
    base = SimulationConfig()
    naturals = [n for n in base.naturals if n.name == profile.natural_condition]
    if not naturals:
        naturals = base.naturals[:1]
    nat = naturals[0]
    tuned = type(nat)(
        name=profile.natural_condition,
        capacity=nat.capacity,
        snr_db=profile.snr_db,
        demand_multiplier=profile.demand_multiplier,
    )
    return base, (tuned,)


def generate_attack_datasets(
    rows_per_attack: int,
    out_dir: Path,
    seed: int = 42,
) -> Dict[str, Path]:
    """Generate one CSV dataset per attack profile. Returns name -> path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}
    for index, profile in enumerate(ATTACK_PROFILES):
        base, naturals = _profile_to_natural(profile)
        cfg = SimulationConfig(
            target_rows=rows_per_attack,
            num_intersections=base.num_intersections,
            max_queue_per_intersection=base.max_queue_per_intersection,
            min_green_time=base.min_green_time,
            epsilon=base.epsilon,
            pressure_threshold=base.pressure_threshold,
            realtime_latency_limit_ms=profile.latency_budget_ms,
            seed=seed + index,
            naturals=naturals,
        )
        out_path = out_dir / f"attack_{profile.name}.csv"
        print(f"[dataset] generating {profile.name:12s} -> {out_path.name}")
        DatagramGenerator(cfg).generate(out_path)
        paths[profile.name] = out_path
    return paths


# ============================================================
# 3. REAL-WORLD FORMULAS + ATTACK-FACTOR ENCODING
# ============================================================
def safe_braking_gap(speed_ms: float, tau_s: float, decel_ms2: float) -> float:
    """d = v*tau + v^2 / (2*a)  (reaction distance + braking distance)."""
    v = max(0.0, speed_ms)
    return v * tau_s + (v ** 2) / (2.0 * decel_ms2)


def degree_of_saturation(total_queue: float, capacity: float) -> float:
    """X = q / c  (demand-to-capacity ratio)."""
    c = max(1e-6, capacity)
    return max(0.0, total_queue) / c


def green_fraction(phases: List[int] | List[float]) -> float:
    """g/C proxy: fraction of intersections on the through (even) phase."""
    if not phases:
        return 0.0
    green = sum(1 for p in phases if int(p) % 2 == 0)
    return green / len(phases)


def webster_uniform_delay(x: float, g_over_c: float, cycle: float = CYCLE_LENGTH_S) -> float:
    """d1 = 0.5*C*(1 - g/C)^2 / (1 - min(1,X)*(g/C))."""
    g = min(1.0, max(0.0, g_over_c))
    xc = min(1.0, max(0.0, x))
    denom = 1.0 - xc * g
    if denom <= 1e-6:
        return float("inf")
    return 0.5 * cycle * (1.0 - g) ** 2 / denom


def bpr_volume_delay(x: float, t0: float = 1.0,
                     alpha: float = BPR_ALPHA, beta: float = BPR_BETA) -> float:
    """t = t0 * (1 + alpha * X^beta)."""
    return t0 * (1.0 + alpha * (max(0.0, x) ** beta))


def encode_attack_factors(
    latency_ms: float,
    valid: bool,
    residual_ber: float,
    packet_error_prob: float,
    snr_db: float,
    load_ratio: float,
    latency_budget_ms: float,
    profile_severity: float = 0.0,
) -> float:
    """Encode the dataset attack factors into one attack-pressure scalar [0,1].

    Each factor is normalized to [0,1] then blended. Higher = more attack
    pressure. This scalar is what reaches the action-space threshold. The
    profile_severity term folds in the attack's inherent harshness (low SNR /
    abnormal demand) so a genuine attack can cross the threshold even when the
    per-datagram crypto latency is small.
    """
    # latency pressure: 0 at 0ms, 1 at/above the budget
    lat_p = min(1.0, max(0.0, latency_ms / max(1e-6, latency_budget_ms)))
    # validity pressure
    val_p = 0.0 if valid else 1.0
    # BER pressure (log-ish): 0 at 1e-6, 1 at 1e-1
    ber_p = min(1.0, max(0.0, (math.log10(max(residual_ber, 1e-6)) + 6) / 5))
    # packet error pressure
    pe_p = min(1.0, max(0.0, packet_error_prob))
    # SNR pressure: 0 at 20dB, 1 at 0dB
    snr_p = min(1.0, max(0.0, (20.0 - snr_db) / 20.0))
    # load pressure
    load_p = min(1.0, max(0.0, load_ratio))
    # inherent attack-profile severity (0..1)
    sev_p = min(1.0, max(0.0, profile_severity))

    weighted = (
        0.25 * lat_p
        + 0.20 * val_p
        + 0.10 * ber_p
        + 0.10 * pe_p
        + 0.10 * snr_p
        + 0.05 * load_p
        + 0.20 * sev_p
    )
    latency_index = min(7, max(0, int(round(lat_p * 7.0))))
    loss_index = min(7, max(0, int(round(pe_p * 7.0))))
    signature_key = f"S{latency_index * 8 + loss_index + 1:02d}"
    return _normalized_logistic(
        weighted * ATTACK_PRESSURE_INPUT_SCALE,
        SCENARIO_SIGNATURES[signature_key],
        input_max=ATTACK_PRESSURE_INPUT_SCALE,
    )


def profile_severity(profile: AttackProfile) -> float:
    """Inherent harshness of an attack profile in [0,1].

    Combines channel degradation (SNR) and demand abnormality so that
    jamming/dos (low SNR, altered demand) score higher than replay_burst.
    """
    snr_sev = min(1.0, max(0.0, (20.0 - profile.snr_db) / 20.0))
    demand_sev = min(1.0, abs(profile.demand_multiplier - 1.0) / 0.5)
    return min(1.0, 0.6 * snr_sev + 0.4 * demand_sev)


# ============================================================
# 3b. MODEL RECAP FORMULA (feedback signal)
# ============================================================
# Recap score in [0,1]: how well the agent handled the episode. It blends
# attack mitigation, throughput (reward), and congestion, then is fed back to
# tune the next episode's attack threshold and exploration (epsilon).
RECAP_WEIGHTS = {
    "reduction": 0.40,   # attack_reduction_frac  (higher better)
    "reward": 0.35,      # normalized reward      (higher better)
    "congestion": 0.25,  # 1 - severe_frac        (higher better)
}


def recap_formula(
    attack_reduction_frac: float,
    reward_avg_return: float,
    congestion_severe_frac: float,
    reward_scale: float = 50.0,
) -> Dict[str, float]:
    """Compute the model recap score and its components (all in [0,1]).

    Logistic signatures shape the reduction, reward, and congestion components
    before the weighted recap blend.
    Returns a dict with the components, the weighted recap, and the suggested
    feedback adjustments (threshold delta, epsilon multiplier).
    """
    if not all(math.isfinite(value) for value in (
        attack_reduction_frac, reward_avg_return, congestion_severe_frac,
        reward_scale,
    )):
        raise ValueError("Recap inputs must be finite")
    if reward_scale <= 0.0:
        raise ValueError("reward_scale must be greater than zero")

    red = _normalized_logistic(
        min(1.0, max(0.0, attack_reduction_frac)),
        RECAP_COMPONENT_SIGNATURE,
    )
    rew = float(RECAP_REWARD_SIGNATURE.evaluate(reward_avg_return / reward_scale))
    cong = _normalized_logistic(
        1.0 - min(1.0, max(0.0, congestion_severe_frac)),
        RECAP_COMPONENT_SIGNATURE,
    )
    recap = (
        RECAP_WEIGHTS["reduction"] * red
        + RECAP_WEIGHTS["reward"] * rew
        + RECAP_WEIGHTS["congestion"] * cong
    )
    # Feedback: a high recap -> exploit more (lower threshold, lower epsilon);
    # a low recap -> explore/protect more (higher threshold, higher epsilon).
    threshold_delta = (0.5 - recap) * 0.2          # in [-0.1, +0.1]
    epsilon_mult = 1.0 + (0.5 - recap) * 1.0        # in [0.5, 1.5]
    return {
        "reduction": red,
        "reward_norm": rew,
        "congestion": cong,
        "recap": recap,
        "threshold_delta": threshold_delta,
        "epsilon_mult": epsilon_mult,
    }


# ============================================================
# 4. PER-ATTACK TRAINING
# ============================================================
@dataclass
class AttackResult:
    attack: str
    rows: int
    valid_rows: int
    mean_saturation: float
    mean_green_fraction: float
    mean_safe_gap_m: float
    mean_webster_delay_s: float
    mean_bpr_delay: float
    mean_attack_pressure: float
    threshold_switches: int
    v2x_messages: int
    v2x_avg_latency_ms: float
    v2x_signal_optimizations: int
    v2v_messages: int
    v2v_collision_warnings: int
    v2v_cooperative_maneuvers: int
    safety_violations: int
    near_miss_events: int
    algorithm_type: str
    algorithm_decisions: int
    reward_avg_return: float
    dqn_return: float
    dqn_switches: int
    dqn_epsilon: float
    congestion_severe_frac: float
    multi_sim_children: int
    scale: str
    total_intersections: int
    agent_ratio: float
    agent_intersections: int
    attack_exposure: float
    attack_reduction_frac: float
    residual_attack_frac: float
    recap_score: float
    recap_reward_norm: float
    recap_congestion: float
    episodes: int


def _read_rows(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_multi_sim(num_intersections: int, seed: int) -> Any:
    """Split intersections across two child mock simulators."""
    half = max(1, num_intersections // 2)
    ids_a = [f"int_{i}" for i in range(half)]
    ids_b = [f"int_{i}" for i in range(half, num_intersections)]
    children = []
    if ids_a:
        children.append((MockTrafficSimulator(len(ids_a), 4, seed=seed), ids_a))
    if ids_b:
        children.append((MockTrafficSimulator(len(ids_b), 4, seed=seed + 1), ids_b))
    return _MultiSimulator(num_intersections, children)


_TileValue = TypeVar("_TileValue")


def _tile(values: List[_TileValue], n: int) -> List[_TileValue]:
    """Tile/crop a per-intersection list to length n (for scale > dataset)."""
    if not values:
        return cast(List[_TileValue], [0] * n)
    return [values[i % len(values)] for i in range(n)]


def train_one_attack(
    profile: AttackProfile,
    dataset_path: Path,
    num_intersections: int,
    max_steps: int,
    seed: int,
    algorithm_type: str = "optimized",
    attack_threshold: float = ATTACK_THRESHOLD,
    agent_ratio: float = 1.0,
    scale: str = "small",
    episodes: int = 1,
    feedback: bool = True,
) -> AttackResult:
    """Train the DQN agent on one attack dataset with the full feature stack.

    The DQN agent controls the rounded ``agent_ratio`` share of intersections;
    the remaining intersections are handled by the non-MARL algorithm.
    Attack reduction is measured from actual agent phase changes while the
    encoded attack pressure is above the active threshold.

    When ``episodes`` > 1 the agent trains across episodes and the model recap
    formula feeds back to adjust the attack threshold (and exploration) between
    episodes, so later episodes improve on earlier ones.
    """
    rows = _read_rows(dataset_path)[:max_steps]
    n_total = num_intersections
    n_agent = min(n_total, int(round(agent_ratio * n_total)))
    if agent_ratio > 0.0:
        n_agent = max(1, n_agent)

    # Multi-simulator under a single env
    simulator = _build_multi_sim(n_total, seed)
    env = TrafficSignalEnv(
        num_intersections=n_total, num_phases=4,
        simulator=simulator, max_steps=len(rows) or 1, seed=seed,
    )

    # Feature modules
    v2x = V2XCommunication()
    v2v = V2VCommunication()
    closure = ObjectClosureParameters()
    congestion = CongestionStateSpace()
    algo = TrafficControlAlgorithm(algorithm_type)
    reward_calc = RewardCalculator(n_total)
    action_space = ActionSpace(
        num_intersections=n_total, num_phases=4,
        mode="discrete_phase", seed=seed,
    )

    # DQN policy (only the agent-controlled share of intersections). The same
    # networks persist across episodes so learning carries over (feedback).
    dqn_cfg = DQNConfig(
        num_threads=2, state_dim=12, action_dim=2, hidden_dim=64,
        learning_rate=1e-3, gamma=0.95, epsilon=0.1,
        epsilon_decay=0.995, epsilon_min=0.01,
        buffer_size=10000, batch_size=32, target_update_freq=100,
    )
    dqn = DQNController(dqn_cfg, max(1, n_agent), np.random.default_rng(seed))

    # Aggregators (accumulated across all episodes)
    sat_sum = gf_sum = gap_sum = webster_sum = bpr_sum = 0.0
    attack_pressure_sum = 0.0
    exposure_sum = 0.0
    reduction_sum = 0.0
    threshold_switches = 0
    valid_rows = 0
    dqn_return = 0.0
    reward_return = 0.0
    switches_total = 0
    capacity = MAX_QUEUE_CAPACITY
    total_steps = 0
    recap_sum = 0.0
    recap_reward_norm_sum = 0.0
    recap_congestion_sum = 0.0
    thr = attack_threshold  # live threshold, adjusted by recap feedback

    try:
        for episode in range(max(1, episodes)):
            env.reset(seed=seed + episode)
            ep_reward_return = 0.0
            ep_steps = 0
            ep_attack_pressure_sum = 0.0
            ep_reduction_sum = 0.0
            congestion_before = congestion.get_metrics().get(
                "congestion_state_distribution", {}
            )
            for step, row in enumerate(rows):
                raw_queues = json.loads(row["Queues_Per_Intersection"])
                queues = _tile([float(q) for q in raw_queues], n_total)
                phases = _tile([int(p) for p in json.loads(row["Phases_Per_Intersection"])], n_total)
                total_queue = float(row["Total_Queue"]) * (n_total / max(1, len(raw_queues)))
                latency_ms = float(row["Crypto_Latency_MS"])
                valid = row["Datagram_Valid"].strip().lower() == "true"
                residual_ber = float(row["Residual_BER"])
                pkt_err = float(row["Packet_Error_Prob"])
                snr_db = float(row["SNR_dB"])
                if valid:
                    valid_rows += 1

                # --- enclose parameters from the dataset row ---
                x = degree_of_saturation(total_queue, capacity * n_total)
                g_over_c = green_fraction(phases)
                speed = FREE_FLOW_SPEED_MS * max(0.1, 1.0 - 0.5 * min(1.0, x))
                gap = safe_braking_gap(speed, profile.tau_s, profile.decel_ms2)
                d1 = webster_uniform_delay(x, g_over_c)
                bpr = bpr_volume_delay(x)

                sat_sum += x
                gf_sum += g_over_c
                gap_sum += gap
                if math.isfinite(d1):
                    webster_sum += d1
                bpr_sum += bpr

                # --- encode attack factors -> attack pressure scalar ---
                load_ratio = total_queue / (capacity * n_total)
                attack_pressure = encode_attack_factors(
                    latency_ms, valid, residual_ber, pkt_err, snr_db,
                    load_ratio, profile.latency_budget_ms,
                    profile_severity=profile_severity(profile),
                )
                attack_pressure_sum += attack_pressure
                ep_attack_pressure_sum += attack_pressure

                # --- algorithm control (dataset feedback) for ALL intersections ---
                algo_phases = []
                for i in range(n_total):
                    q_i = queues[i] if i < len(queues) else total_queue / n_total
                    ns = q_i * (0.5 + 0.5 * math.sin(step / 10.0 + i))
                    ew = q_i - ns
                    ph, _ = algo.control_signal(
                        f"int_{i}", vehicle_count_ns=ns, vehicle_count_ew=ew,
                        waiting_ns=ns * 0.3, waiting_ew=ew * 0.3,
                        current_time=step, current_congestion=min(1.0, x),
                    )
                    algo_phases.append(ph)

                # --- V2X signal -> triggers V2V cooperative messaging ---
                v2x.broadcast_signal_state(
                    f"int_{step % n_total}", "green",
                    num_vehicles_aware=int(total_queue),
                )
                signal_opt = v2x.optimize_signal_timing(
                    f"int_{step % n_total}",
                    vehicle_density=total_queue, congestion_level=min(1.0, x),
                )
                v2v.send_cooperative_message(
                    f"veh_{step}",
                    [f"veh_{step}_{k}" for k in range(min(3, n_total))],
                    message_type="v2x_signal" if signal_opt else "safety",
                )
                v2v.detect_collision_risk(
                    f"veh_{step}", [f"veh_{step}_{k}" for k in range(3)],
                    gap=gap, relative_speed=speed * 0.1,
                )

                # --- safety closure from the gap ---
                closure.check_safety_constraint(
                    vehicle_gap=gap, relative_speed=speed * 0.1,
                    max_speed=FREE_FLOW_SPEED_MS,
                )

                # --- congestion discretization ---
                congestion.update_state(min(1.0, x))

                # --- attack-factor encoding reaches the action-space threshold ---
                can_switch = [
                    env._phase_hold_steps[i] >= env.min_green_steps
                    for i in range(n_total)
                ]
                masks = action_space.get_action_mask(env._current_phase, can_switch)
                # When the encoded attack pressure reaches the (recap-tuned)
                # threshold, the action space emits a phase-switch action.
                attack_active = (
                    logistic_threshold_score(attack_pressure, thr) >= 0.5
                )
                threshold_action = []
                for i in range(n_total):
                    if attack_active and can_switch[i]:
                        target = (env._current_phase[i] + 1) % 4
                        threshold_action.append(
                            target if target in masks[i] else masks[i][0])
                    else:
                        threshold_action.append(env._current_phase[i])
                threshold_switches += sum(
                    1 for i in range(n_total)
                    if i < n_agent
                    if threshold_action[i] != env._current_phase[i]
                )

                # --- DQN policy step on the agent-controlled share only ---
                agent_queues = [float(q) for q in queues[:n_agent]]
                agent_arrivals = [max(0.0, q) for q in agent_queues]
                if n_agent:
                    dqn_res = dqn.update(
                        queues=agent_queues,
                        arrivals=agent_arrivals,
                        # Use the same per-intersection capacity as saturation
                        # calculations so the learner receives correctly scaled
                        # queue features instead of treating every queue as overfull.
                        capacity=MAX_QUEUE_CAPACITY,
                        latency_ms=latency_ms,
                        channel_load=min(1.0, load_ratio),
                        attack_injected=attack_active,
                        valid=valid,
                        # Keep schedules continuous across episode resets.
                        step=total_steps,
                    )
                else:
                    dqn_res = {
                        "reward": 0.0,
                        "switches": 0,
                        "actions": np.zeros(0, dtype=int),
                        "epsilon": dqn.epsilon,
                    }
                dqn_return += float(dqn_res["reward"])
                switches_total += int(dqn_res["switches"])

                # --- policy/algorithm controlling ---
                applied = []
                for i in range(n_total):
                    if i < n_agent:
                        if threshold_action[i] != env._current_phase[i]:
                            applied.append(threshold_action[i])
                        elif dqn_res["actions"][i] == 1:
                            target = (env._current_phase[i] + 1) % 4
                            applied.append(
                                target if can_switch[i] and target in masks[i]
                                else env._current_phase[i]
                            )
                        else:
                            applied.append(env._current_phase[i])
                    else:
                        applied.append(algo_phases[i] % 4)

                action_space.validate(threshold_action)
                mitigated_intersections = sum(
                    1 for i in range(n_agent)
                    if attack_active and applied[i] != env._current_phase[i]
                )
                _, _, _, truncated, _ = env.step(applied)

                # Only an actual agent phase change during an active attack
                # counts as mitigation; the configured agent share alone does not.
                reduction = attack_pressure * mitigated_intersections / n_total
                reduction_sum += reduction
                ep_reduction_sum += reduction
                exposure_sum += attack_pressure - reduction

                # --- reward calculation (dedicated module) ---
                step_reward = 0.0
                for i in range(n_total):
                    iid = f"int_{i}"
                    st = simulator.get_intersection_state(iid)
                    obs_i = {
                        "vehicles_ns": st["vehicles_ns"],
                        "vehicles_ew": st["vehicles_ew"],
                        "queue_ratio": min(
                            1.0, (st["vehicles_ns"] + st["vehicles_ew"]) / 100.0),
                        "phase": st["phase_index"],
                    }
                    r = reward_calc.compute(
                        iid, obs_i,
                        cleared_vehicles=st["cleared_total"],
                        stopped_vehicles=st["stopped"],
                        sim_dt=1.0,
                    )
                    step_reward += r["reward"]
                reward_return += step_reward
                ep_reward_return += step_reward
                ep_steps += 1
                total_steps += 1

                if truncated:
                    break

            # --- model recap feedback between episodes ---
            if feedback and episodes > 1:
                dist_after = congestion.get_metrics().get(
                    "congestion_state_distribution", {}
                )
                dist = {
                    key: max(
                        0,
                        int(dist_after.get(key, 0))
                        - int(congestion_before.get(key, 0)),
                    )
                    for key in set(dist_after) | set(congestion_before)
                }
                dist_total = sum(max(0, int(count)) for count in dist.values())
                ep_severe = (
                    max(0, int(dist.get(4, 0))) / max(1, dist_total)
                    if dist_total else 0.0
                )

                # Normalize reward across the episode's intersections and steps.
                ep_reduction_frac = (
                    ep_reduction_sum / ep_attack_pressure_sum
                    if ep_attack_pressure_sum > 1e-9 else 0.0
                )
                ep_reward_avg = ep_reward_return / max(1, ep_steps * n_total)
                recap = recap_formula(ep_reduction_frac, ep_reward_avg, ep_severe)
                recap_sum += recap["recap"]
                recap_reward_norm_sum += recap["reward_norm"]
                recap_congestion_sum += recap["congestion"]

                # Apply both feedback signals: improve exploitation after a strong
                # episode and increase protection/explore after a weak episode.
                thr = min(1.0, max(0.0, thr + recap["threshold_delta"]))
                dqn.epsilon = min(
                    1.0,
                    max(dqn_cfg.epsilon_min, dqn.epsilon * recap["epsilon_mult"]),
                )
    finally:
        dqn.shutdown()
        env.close()

    n = max(1, total_steps)
    v2x_metrics = v2x.get_metrics()
    v2v_metrics = v2v.get_metrics()
    safety_metrics = closure.get_metrics()
    cong_metrics = congestion.get_metrics()
    algo_metrics = algo.get_metrics()
    reward_metrics = reward_calc.get_metrics()
    dist = cong_metrics.get("congestion_state_distribution", {})
    dist_total = sum(max(0, int(count)) for count in dist.values())
    severe_frac = (
        max(0, int(dist.get(4, 0))) / dist_total
        if dist_total else 0.0
    )

    mean_pressure = attack_pressure_sum / n
    mean_exposure = exposure_sum / n
    mean_reduction = reduction_sum / n
    reduction_frac = (mean_reduction / mean_pressure) if mean_pressure > 1e-9 else 0.0
    residual_frac = (mean_exposure / mean_pressure) if mean_pressure > 1e-9 else 0.0

    # episode-averaged recap (falls back to a single computed recap)
    if episodes > 1 and feedback:
        recap_score = recap_sum / episodes
        recap_rew = recap_reward_norm_sum / episodes
        recap_cong = recap_congestion_sum / episodes
    else:
        single = recap_formula(reduction_frac, reward_metrics["reward_avg_episode_return"], severe_frac)
        recap_score = single["recap"]
        recap_rew = single["reward_norm"]
        recap_cong = single["congestion"]

    return AttackResult(
        attack=profile.name,
        rows=len(rows),
        valid_rows=valid_rows,
        mean_saturation=sat_sum / n,
        mean_green_fraction=gf_sum / n,
        mean_safe_gap_m=gap_sum / n,
        mean_webster_delay_s=webster_sum / n,
        mean_bpr_delay=bpr_sum / n,
        mean_attack_pressure=mean_pressure,
        threshold_switches=threshold_switches,
        v2x_messages=v2x_metrics["v2x_total_messages"],
        v2x_avg_latency_ms=v2x_metrics["v2x_avg_latency_ms"],
        v2x_signal_optimizations=v2x_metrics["v2x_signal_optimizations"],
        v2v_messages=v2v_metrics["v2v_total_messages"],
        v2v_collision_warnings=v2v_metrics["v2v_collision_warnings"],
        v2v_cooperative_maneuvers=v2v_metrics["v2v_cooperative_maneuvers"],
        safety_violations=safety_metrics["safety_constraint_violations"],
        near_miss_events=safety_metrics["safety_near_miss_events"],
        algorithm_type=algo_metrics["algorithm_type"],
        algorithm_decisions=algo_metrics["algorithm_total_decisions"],
        reward_avg_return=reward_metrics["reward_avg_episode_return"],
        dqn_return=dqn_return,
        dqn_switches=switches_total,
        dqn_epsilon=dqn.epsilon,
        congestion_severe_frac=severe_frac,
        multi_sim_children=simulator.get_metrics()["multi_sim_num_children"],
        scale=scale,
        total_intersections=n_total,
        agent_ratio=agent_ratio,
        agent_intersections=n_agent,
        attack_exposure=mean_exposure,
        attack_reduction_frac=reduction_frac,
        residual_attack_frac=residual_frac,
        recap_score=recap_score,
        recap_reward_norm=recap_rew,
        recap_congestion=recap_cong,
        episodes=max(1, episodes),
    )


# ============================================================
# 5. ORCHESTRATION + OUTPUT
# ============================================================
RESULT_COLUMNS = [
    "attack", "scale", "total_intersections", "agent_ratio", "agent_intersections",
    "episodes", "recap_score", "recap_reward_norm", "recap_congestion",
    "rows", "valid_rows", "mean_saturation", "mean_green_fraction",
    "mean_safe_gap_m", "mean_webster_delay_s", "mean_bpr_delay",
    "mean_attack_pressure", "attack_exposure", "attack_reduction_frac",
    "residual_attack_frac", "threshold_switches",
    "v2x_messages", "v2x_avg_latency_ms", "v2x_signal_optimizations",
    "v2v_messages", "v2v_collision_warnings", "v2v_cooperative_maneuvers",
    "safety_violations", "near_miss_events",
    "algorithm_type", "algorithm_decisions",
    "reward_avg_return", "dqn_return", "dqn_switches", "dqn_epsilon",
    "congestion_severe_frac", "multi_sim_children",
]


def _write_results(results: List[AttackResult], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULT_COLUMNS)
        writer.writeheader()
        for r in results:
            writer.writerow({c: getattr(r, c) for c in RESULT_COLUMNS})
    print(f"Results written to {output_path.resolve()}")


def _print_summary(results: List[AttackResult]) -> None:
    print("\n" + "=" * 104)
    print("  MULTI-ATTACK V2X/V2V TRAINING - REAL-WORLD FORMULA + CONTROL SUMMARY")
    print("=" * 104)
    header = (f"{'attack':12s} {'scale':>6s} {'N':>4s} {'a_rat':>5s} "
              f"{'ep':>3s} {'recap':>5s} {'f':>5s} {'reduce':>6s} "
              f"{'resid':>5s} {'thr_sw':>6s} {'reward':>8s}")
    print(header)
    print("-" * 104)
    for r in results:
        print(f"{r.attack:12s} {r.scale:>6s} {r.total_intersections:4d} "
              f"{r.agent_ratio:5.2f} {r.episodes:3d} {r.recap_score:5.3f} "
              f"{r.mean_attack_pressure:5.3f} {r.attack_reduction_frac:6.3f} "
              f"{r.residual_attack_frac:5.3f} {r.threshold_switches:6d} "
              f"{r.reward_avg_return:8.3f}")
    print("-" * 104)
    valid = [r for r in results if r.rows]
    if valid:
        avg = lambda attr: sum(getattr(r, attr) for r in valid) / len(valid)
        print(f"OVERALL scale={valid[0].scale}  N={valid[0].total_intersections}  "
              f"agent_ratio={valid[0].agent_ratio:.2f} "
              f"(agent_int={valid[0].agent_intersections})  "
              f"episodes={valid[0].episodes}  algorithm={valid[0].algorithm_type}")
        print(f"         recap={avg('recap_score'):.3f} "
              f"(rew_norm={avg('recap_reward_norm'):.3f} "
              f"cong={avg('recap_congestion'):.3f})  "
              f"attack_f={avg('mean_attack_pressure'):.3f}  "
              f"reduction={avg('attack_reduction_frac'):.3f}  "
              f"residual={avg('residual_attack_frac'):.3f}")
        print(f"         X={avg('mean_saturation'):.3f}  "
              f"g/C={avg('mean_green_fraction'):.3f}  "
              f"gap={avg('mean_safe_gap_m'):.2f}m  "
              f"Webster={avg('mean_webster_delay_s'):.2f}s  "
              f"BPR={avg('mean_bpr_delay'):.3f}")
        print(f"         V2X={sum(r.v2x_messages for r in valid)}  "
              f"V2V={sum(r.v2v_messages for r in valid)}  "
              f"thr_switches={sum(r.threshold_switches for r in valid)}  "
              f"reward_avg={avg('reward_avg_return'):.3f}  "
              f"DQNret={avg('dqn_return'):.2f}  "
              f"multi_sim_children={valid[0].multi_sim_children}")
    print("=" * 104)


def run_multi_attack_training(
    rows_per_attack: int = 300,
    num_intersections: Optional[int] = None,
    max_steps: int = 300,
    seed: int = 42,
    algorithm: str = "optimized",
    attack_threshold: float = ATTACK_THRESHOLD,
    agent_ratio: float = 1.0,
    scale: str = "small",
    episodes: int = 1,
    feedback: bool = True,
    scales: Optional[List[str]] = None,
    out_dir: Optional[Path] = None,
    output_csv: Optional[Path] = None,
    regenerate: bool = True,
) -> List[AttackResult]:
    """Full pipeline: generate attack datasets, train with the full stack.

    ``scale`` selects a preset total-intersection count (small/mid/large) unless
    ``num_intersections`` is given explicitly. ``agent_ratio`` is the fraction
    of intersections the real DQN agent controls; the rest stay on the
    algorithm and remain attack-exposed. When ``scales`` is given, a separate
    team of multi-agents is built and trained for each scale (multi-agent per
    scale). ``episodes`` > 1 enables the model-recap feedback loop.
    """
    agent_ratio = min(1.0, max(0.0, agent_ratio))
    scale_list = scales or [scale]
    unknown_scales = [sc for sc in scale_list if sc not in SCALE_PRESETS]
    if unknown_scales:
        raise ValueError(
            f"Unknown scale(s): {', '.join(unknown_scales)}. "
            f"Choose from: {', '.join(SCALE_PRESETS)}"
        )
    if rows_per_attack < 1:
        raise ValueError("rows_per_attack must be at least 1")
    if max_steps < 1:
        raise ValueError("max_steps must be at least 1")
    if episodes < 1:
        raise ValueError("episodes must be at least 1")
    if num_intersections is not None and num_intersections < 1:
        raise ValueError("num_intersections must be at least 1")
    if not 0.0 <= attack_threshold <= 1.0:
        raise ValueError("attack_threshold must be between 0 and 1")

    out_dir = out_dir or (_INSPECT_DIR / "attack_datasets")
    output_csv = output_csv or (_INSPECT_DIR / "results_multi_attack.csv")

    if regenerate:
        paths = generate_attack_datasets(rows_per_attack, out_dir, seed=seed)
    else:
        paths = {p.stem.replace("attack_", "", 1): p
                 for p in out_dir.glob("attack_*.csv")}

    results: List[AttackResult] = []
    for sc in scale_list:
        n_int = num_intersections if num_intersections is not None \
            else SCALE_PRESETS.get(sc, 5)
        for index, profile in enumerate(ATTACK_PROFILES):
            path = paths.get(profile.name)
            if path is None or not path.exists():
                print(f"[warn] missing dataset for {profile.name}, skipping")
                continue
            print(f"\n[train] {profile.name}  ({path})  scale={sc}  "
                  f"N={n_int}  agent_ratio={agent_ratio:.2f}  "
                  f"episodes={episodes}  algo={algorithm}")
            result = train_one_attack(
                profile, path, num_intersections=n_int,
                max_steps=max_steps, seed=seed + index,
                algorithm_type=algorithm, attack_threshold=attack_threshold,
                agent_ratio=agent_ratio, scale=sc,
                episodes=episodes, feedback=feedback,
            )
            results.append(result)

    if not results:
        raise RuntimeError(
            f"No attack datasets were available in {out_dir.resolve()}"
        )

    _write_results(results, output_csv)
    _print_summary(results)
    return results


# ============================================================
# 6. CLI
# ============================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Multi-attack V2X/V2V training with real-world formulas, "
                    "algorithm control, multi-sim, reward and dataset feedback")
    p.add_argument("--rows-per-attack", type=int, default=200,
                   help="datagrams generated per attack profile")
    p.add_argument("--scale", choices=tuple(SCALE_PRESETS), default="small",
                   help="network scale preset (small=5, mid=100, large=576)")
    p.add_argument("--num-intersections", type=int, default=None,
                   help="override the scale preset intersection count")
    p.add_argument("--agent-ratio", type=float, default=1.0,
                   help="fraction of intersections the real DQN agent controls "
                        "(rest stay on the algorithm and stay attack-exposed)")
    p.add_argument("--max-steps", type=int, default=200,
                   help="max training steps consumed per attack dataset")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--algorithm", choices=("fixed-time", "adaptive", "optimized"),
                   default="optimized", help="traffic control algorithm")
    p.add_argument("--attack-threshold", type=float, default=ATTACK_THRESHOLD,
                   help="action-space switch threshold on the attack factor")
    p.add_argument("--episodes", type=int, default=1,
                   help="training episodes per attack (enables recap feedback if >1)")
    p.add_argument("--no-feedback", action="store_true",
                   help="disable the model-recap feedback loop between episodes")
    p.add_argument("--scales", default=None,
                   help="comma-separated scales to build multi-agents for "
                        "(e.g. small,mid,large); overrides --scale")
    p.add_argument("--out-dir", type=Path, default=_INSPECT_DIR / "attack_datasets")
    p.add_argument("--output", type=Path, default=_INSPECT_DIR / "results_multi_attack.csv")
    p.add_argument("--reuse", action="store_true",
                   help="reuse existing attack_datasets instead of regenerating")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    scales = [s.strip() for s in args.scales.split(",") if s.strip()] \
        if args.scales else None
    run_multi_attack_training(
        rows_per_attack=args.rows_per_attack,
        num_intersections=args.num_intersections,
        max_steps=args.max_steps,
        seed=args.seed,
        algorithm=args.algorithm,
        attack_threshold=args.attack_threshold,
        agent_ratio=args.agent_ratio,
        scale=args.scale,
        episodes=args.episodes,
        feedback=not args.no_feedback,
        scales=scales,
        out_dir=args.out_dir,
        output_csv=args.output,
        regenerate=not args.reuse,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
