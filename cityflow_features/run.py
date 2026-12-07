#!/usr/bin/env python3
"""
CityFlow Feature Package - Unified Runner
==========================================
Single-file entry point combining:
- Traffic signal control (mock & CityFlow simulators)
- Training environment with signal characterization & reward calculation
- DQN-based traffic control with multi-threaded physics
- V2X/V2V communication simulation with attacks
- Congestion state space discretization
- Safety closure parameters
- Operational factor normalization (people/software/hardware)
- Multiple policies: random, max-pressure, fixed-time, hold, DQN
- Experiment runner with CSV/JSON output
"""

import argparse
import csv
import json
import math
import random
import sys
import threading
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

# ============================================================
# 1. ACTION SPACE
# ============================================================
class ActionSpace:
    """Action space definitions for traffic signal control."""
    
    VALID_MODES = ("phase", "switch_hold", "phase_duration")
    
    def __init__(
        self,
        num_intersections: int,
        num_phases: int,
        mode: str = "switch_hold",
        max_duration_steps: int = 60,
        duration_step: int = 5,
        seed: Optional[int] = None,
    ):
        if mode not in self.VALID_MODES:
            raise ValueError(f"mode must be one of {self.VALID_MODES}")
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.mode = mode
        self.max_duration_steps = max_duration_steps
        self.duration_step = duration_step
        self._rng = random.Random(seed)
        
        # Duration grid for phase_duration mode
        self._duration_grid = list(range(duration_step, max_duration_steps + 1, duration_step))
    
    def get_action_mask(
        self, 
        current_phases: List[int], 
        green_satisfied: List[bool]
    ) -> List[List[int]]:
        """Return valid actions per intersection."""
        masks = []
        for i, (phase, can_switch) in enumerate(zip(current_phases, green_satisfied)):
            if self.mode == "switch_hold":
                allowed = [0]  # hold
                if can_switch:
                    allowed.append(1)  # switch
            elif self.mode == "phase_duration":
                allowed = [p for p in range(self.num_phases)]
            else:  # phase
                allowed = list(range(self.num_phases))
            masks.append(allowed)
        return masks
    
    def sample(self, masks: List[List[int]]) -> List[int]:
        """Sample random valid action."""
        return [self._rng.choice(m) for m in masks]
    
    def validate(self, action: List[int]) -> None:
        """Validate action format."""
        if self.mode == "switch_hold":
            if len(action) != self.num_intersections:
                raise ValueError(f"Expected {self.num_intersections} actions, got {len(action)}")
            for a in action:
                if a not in (0, 1):
                    raise ValueError(f"switch_hold actions must be 0 or 1, got {a}")
        elif self.mode == "phase_duration":
            expected = self.num_intersections * 2
            if len(action) != expected:
                raise ValueError(f"Expected {expected} values, got {len(action)}")
            for i in range(0, len(action), 2):
                if not (0 <= action[i] < self.num_phases):
                    raise ValueError(f"Phase {action[i]} out of range")
                if action[i + 1] not in self._duration_grid:
                    raise ValueError(f"Duration {action[i+1]} not in grid {self._duration_grid}")
        else:  # phase
            if len(action) != self.num_intersections:
                raise ValueError(f"Expected {self.num_intersections} phases, got {len(action)}")
            for a in action:
                if not (0 <= a < self.num_phases):
                    raise ValueError(f"Phase {a} out of range [0, {self.num_phases})")
    
    def resolve(self, action: List[int], current_phases: List[int]) -> List[int]:
        """Resolve action to actual phases applied."""
        if self.mode == "switch_hold":
            resolved = []
            for i, a in enumerate(action):
                if a == 1:
                    resolved.append((current_phases[i] + 1) % self.num_phases)
                else:
                    resolved.append(current_phases[i])
            return resolved
        elif self.mode == "phase_duration":
            return [action[i] for i in range(0, len(action), 2)]
        return action


# ============================================================
# 2. SIGNAL CHARACTERIZATION
# ============================================================
class SignalCharacterization:
    """Signal timing and phase observation tracking."""
    
    def __init__(self, num_intersections: int = 10):
        self.num_intersections = num_intersections
        self._phase_history: Dict[str, List[Dict]] = defaultdict(list)
        self._phase_changes = 0
        self._intersection_ids = [f"int_{i}" for i in range(num_intersections)]
    
    def record_signal_state(
        self,
        intersection_id: str,
        phase_index: int,
        duration: float,
        vehicle_count_ns: int,
        vehicle_count_ew: int,
    ) -> None:
        self._phase_history[intersection_id].append({
            "phase": phase_index,
            "duration": duration,
            "vehicles_ns": vehicle_count_ns,
            "vehicles_ew": vehicle_count_ew,
        })
    
    def get_observation_space(self, intersection_id: str) -> Dict[str, Any]:
        history = self._phase_history[intersection_id]
        if not history:
            return {
                "phase": 0, "duration": 0.0, "queue_ratio": 0.0,
                "avg_duration": 0.0, "vehicles_ns": 0, "vehicles_ew": 0
            }
        last = history[-1]
        total_vehicles = last["vehicles_ns"] + last["vehicles_ew"]
        queue_ratio = min(1.0, total_vehicles / 100.0)
        avg_dur = sum(h["duration"] for h in history) / len(history)
        return {
            "phase": last["phase"],
            "duration": last["duration"],
            "queue_ratio": queue_ratio,
            "avg_duration": avg_dur,
            "vehicles_ns": last["vehicles_ns"],
            "vehicles_ew": last["vehicles_ew"],
        }
    
    def get_metrics(self) -> Dict[str, Any]:
        total_records = sum(len(h) for h in self._phase_history.values())
        return {
            "signal_total_phase_records": total_records,
            "signal_total_phase_changes": self._phase_changes,
            "signal_intersections_tracked": len(self._phase_history),
            "signal_avg_phases_per_intersection": (
                total_records / len(self._phase_history) if self._phase_history else 0
            ),
        }


# ============================================================
# 3. REWARD CALCULATOR
# ============================================================
class RewardCalculator:
    """Reward computation for traffic signal control."""
    
    def __init__(self, num_intersections: int = 10, weights: Optional[Dict] = None):
        self.num_intersections = num_intersections
        self.weights = weights or {
            "queue_pressure": 1.0,
            "wait_penalty": 0.5,
            "throughput_gain": 1.0,
            "fairness_penalty": 0.3,
        }
        self._episode_returns: List[float] = []
        self._episode_queue_pressures: List[float] = []
        self._episode_wait_penalties: List[float] = []
        self._episode_throughput_gains: List[float] = []
        self._episode_fairness_penalties: List[float] = []
        self._current_episode_returns: List[float] = []
        self._current_episode_queues: List[float] = []
        self._current_episode_waits: List[float] = []
        self._current_episode_throughputs: List[float] = []
        self._current_episode_fairness: List[float] = []
    
    def compute(
        self,
        intersection_id: str,
        observation: Dict[str, Any],
        cleared_vehicles: int,
        stopped_vehicles: int,
        sim_dt: float,
    ) -> Dict[str, Any]:
        vehicles_ns = observation.get("vehicles_ns", 0)
        vehicles_ew = observation.get("vehicles_ew", 0)
        total = vehicles_ns + vehicles_ew
        
        # Queue pressure
        queue_pressure = min(1.0, total / 100.0)
        
        # Wait penalty
        wait_penalty = min(1.0, stopped_vehicles / 50.0)
        
        # Throughput gain
        throughput_gain = min(1.0, cleared_vehicles / 20.0)
        
        # Fairness penalty
        fairness_penalty = abs(vehicles_ns - vehicles_ew) / max(1, total)
        
        reward = (
            -self.weights["queue_pressure"] * queue_pressure
            - self.weights["wait_penalty"] * wait_penalty
            + self.weights["throughput_gain"] * throughput_gain
            - self.weights["fairness_penalty"] * fairness_penalty
        )
        
        self._current_episode_returns.append(reward)
        self._current_episode_queues.append(queue_pressure)
        self._current_episode_waits.append(wait_penalty)
        self._current_episode_throughputs.append(throughput_gain)
        self._current_episode_fairness.append(fairness_penalty)
        
        return {
            "reward": reward,
            "components": {
                "queue_pressure": queue_pressure,
                "wait_penalty": wait_penalty,
                "throughput_gain": throughput_gain,
                "fairness_penalty": fairness_penalty,
            }
        }
    
    def reset_episode(self) -> None:
        if self._current_episode_returns:
            self._episode_returns.append(sum(self._current_episode_returns))
            self._episode_queue_pressures.append(np.mean(self._current_episode_queues))
            self._episode_wait_penalties.append(np.mean(self._current_episode_waits))
            self._episode_throughput_gains.append(np.mean(self._current_episode_throughputs))
            self._episode_fairness_penalties.append(np.mean(self._current_episode_fairness))
        self._current_episode_returns = []
        self._current_episode_queues = []
        self._current_episode_waits = []
        self._current_episode_throughputs = []
        self._current_episode_fairness = []
    
    def get_metrics(self) -> Dict[str, Any]:
        return {
            "reward_intersections_tracked": self.num_intersections,
            "reward_avg_episode_return": float(np.mean(self._episode_returns)) if self._episode_returns else 0.0,
            "reward_max_episode_return": float(np.max(self._episode_returns)) if self._episode_returns else 0.0,
            "reward_min_episode_return": float(np.min(self._episode_returns)) if self._episode_returns else 0.0,
            "reward_avg_queue_pressure": float(np.mean(self._episode_queue_pressures)) if self._episode_queue_pressures else 0.0,
            "reward_avg_wait_penalty": float(np.mean(self._episode_wait_penalties)) if self._episode_wait_penalties else 0.0,
            "reward_avg_throughput_gain": float(np.mean(self._episode_throughput_gains)) if self._episode_throughput_gains else 0.0,
            "reward_avg_fairness_penalty": float(np.mean(self._episode_fairness_penalties)) if self._episode_fairness_penalties else 0.0,
        }


# ============================================================
# 4. CONGESTION STATE SPACE
# ============================================================
class CongestionStateSpace:
    """Discretized congestion state space."""
    
    def __init__(self, levels: int = 5):
        self.levels = levels
        self.level_names = ['FREE', 'LIGHT', 'MODERATE', 'HEAVY', 'SEVERE']
        self.congestion_levels_history = []
        self.state_transitions = defaultdict(int)
        self.current_state = 0
    
    def update_state(self, congestion_value: float) -> Dict[str, Any]:
        new_state = self.discretize_congestion(congestion_value)
        self.congestion_levels_history.append(new_state)
        
        if self.congestion_levels_history:
            transition = (self.current_state, new_state)
            self.state_transitions[transition] += 1
        
        self.current_state = new_state
        return {
            'state': new_state,
            'state_name': self.get_state_name(new_state),
            'value': congestion_value,
        }
    
    def discretize_congestion(self, congestion_value: float) -> int:
        if congestion_value < 0.2: return 0
        elif congestion_value < 0.4: return 1
        elif congestion_value < 0.6: return 2
        elif congestion_value < 0.8: return 3
        else: return 4
    
    def get_state_name(self, state: int) -> str:
        return self.level_names[state] if 0 <= state < len(self.level_names) else 'UNKNOWN'
    
    def get_metrics(self) -> Dict[str, Any]:
        state_counts = defaultdict(int)
        for state in self.congestion_levels_history:
            state_counts[state] += 1
        return {
            'congestion_state_space_levels': self.levels,
            'congestion_total_state_transitions': len(self.state_transitions),
            'congestion_current_state': self.current_state,
            'congestion_current_state_name': self.get_state_name(self.current_state),
            'congestion_state_distribution': dict(state_counts),
        }


# ============================================================
# 5. OBJECT CLOSURE PARAMETERS (SAFETY)
# ============================================================
class ObjectClosureParameters:
    """Safety constraints and object closure parameters."""
    
    def __init__(self):
        self.min_safety_gap = 2.5
        self.collision_events = 0
        self.near_miss_events = 0
        self.safety_constraint_violations = 0
        self.closure_events = defaultdict(int)
        self.maximum_safe_speed = 15.0
        self.safe_deceleration = 4.5
    
    def check_safety_constraint(self, vehicle_gap: float, relative_speed: float, max_speed: float) -> bool:
        required_distance = (relative_speed ** 2) / (2 * self.safe_deceleration)
        if vehicle_gap < self.min_safety_gap:
            self.safety_constraint_violations += 1
            return False
        if vehicle_gap < required_distance:
            self.near_miss_events += 1
            return False
        return True
    
    def detect_collision(self, vehicle_gap: float) -> bool:
        if vehicle_gap <= 0:
            self.collision_events += 1
            self.closure_events['collision'] += 1
            return True
        return False
    
    def get_metrics(self) -> Dict[str, Any]:
        return {
            'safety_min_gap_meters': self.min_safety_gap,
            'safety_max_speed_ms': self.maximum_safe_speed,
            'safety_deceleration_ms2': self.safe_deceleration,
            'safety_constraint_violations': self.safety_constraint_violations,
            'safety_collision_events': self.collision_events,
            'safety_near_miss_events': self.near_miss_events,
            'safety_closure_events_total': sum(self.closure_events.values()),
            'safety_closure_events_by_type': dict(self.closure_events)
        }


# ============================================================
# 6. TRAFFIC CONTROL ALGORITHM
# ============================================================
class TrafficControlAlgorithm:
    """Non-MARL traffic control strategies."""
    
    def __init__(self):
        self.algorithm_type = "optimized"
        self.total_decisions = 0
        self.optimization_events = 0
        self.phase_durations = []
    
    def set_algorithm(self, algo_type: str) -> None:
        self.algorithm_type = algo_type
    
    def compute_action(self, queues: List[float], current_phase: int, min_green: int, time_in_phase: int) -> int:
        self.total_decisions += 1
        if self.algorithm_type == "fixed-time":
            return current_phase
        elif self.algorithm_type == "adaptive":
            if sum(queues) > 50 and time_in_phase >= min_green:
                self.optimization_events += 1
                return (current_phase + 1) % 4
        else:  # optimized
            if sum(queues) > 30 and time_in_phase >= min_green:
                self.optimization_events += 1
                return (current_phase + 1) % 4
        return current_phase
    
    def get_metrics(self) -> Dict[str, Any]:
        return {
            'algorithm_type': self.algorithm_type,
            'total_decisions': self.total_decisions,
            'optimization_events': self.optimization_events,
            'avg_phase_duration': float(np.mean(self.phase_durations)) if self.phase_durations else 0.0
        }


# ============================================================
# 7. V2X COMMUNICATION
# ============================================================
class V2XCommunication:
    """Vehicle-to-Infrastructure communication."""
    
    def __init__(self):
        self.total_messages = 0
        self.total_latency = 0.0
        self.intersections_broadcasting = 0
        self.signal_optimizations = 0
        self.efficiency_score = 1.0
    
    def simulate_step(self, attack_injected: bool, latency_ms: float, valid: bool) -> Dict[str, Any]:
        self.total_messages += 1
        self.total_latency += latency_ms
        if attack_injected:
            self.efficiency_score *= 0.95
        else:
            self.efficiency_score = min(1.0, self.efficiency_score * 1.001)
        
        return {
            'v2x_total_messages': self.total_messages,
            'v2x_avg_latency_ms': self.total_latency / self.total_messages,
            'v2x_intersections_broadcasting': self.intersections_broadcasting,
            'v2x_signal_optimizations': self.signal_optimizations,
            'v2x_efficiency_score': self.efficiency_score,
            'attack_injected': attack_injected,
            'latency_ms': latency_ms,
            'valid': valid,
        }


# ============================================================
# 8. V2V COMMUNICATION
# ============================================================
class V2VCommunication:
    """Vehicle-to-Vehicle communication."""
    
    def __init__(self):
        self.total_messages = 0
        self.collision_warnings = 0
        self.cooperative_maneuvers = 0
        self.communication_range_m = 300.0
        self.success_rate = 1.0
    
    def simulate_step(self, attack_injected: bool, vehicles_in_range: int) -> Dict[str, Any]:
        self.total_messages += vehicles_in_range
        if attack_injected:
            self.collision_warnings += random.randint(0, 3)
            self.success_rate *= 0.98
        else:
            self.cooperative_maneuvers += random.randint(0, 2)
            self.success_rate = min(1.0, self.success_rate * 1.0005)
        
        return {
            'v2v_total_messages': self.total_messages,
            'v2v_collision_warnings': self.collision_warnings,
            'v2v_cooperative_maneuvers': self.cooperative_maneuvers,
            'v2v_communication_range_m': self.communication_range_m,
            'v2v_success_rate': self.success_rate,
            'vehicles_in_range': vehicles_in_range,
            'attack_injected': attack_injected,
        }


# ============================================================
# 9. FACTOR NORMALIZATION
# ============================================================
@dataclass
class FactorSpec:
    name: str
    minimum: float
    maximum: float
    direction: str = "benefit"
    weight: float = 1.0
    target: Optional[float] = None

class FactorNormalizer:
    def __init__(self, specs: Sequence[FactorSpec], *, missing: str = "skip"):
        self.specs = tuple(specs)
        self.missing = missing
        self._by_name = {spec.name: spec for spec in specs}
    
    def score(self, values: Mapping[str, float]) -> Dict[str, object]:
        normalized = {}
        weighted_sum = 0.0
        present_weight = 0.0
        for spec in self.specs:
            if spec.name not in values or values[spec.name] is None:
                normalized[spec.name] = None
            else:
                v = float(values[spec.name])
                bounded = min(spec.maximum, max(spec.minimum, v))
                span = spec.maximum - spec.minimum
                if spec.direction == "benefit":
                    s = (bounded - spec.minimum) / span
                elif spec.direction == "cost":
                    s = (spec.maximum - bounded) / span
                else:
                    d = abs(bounded - spec.target)
                    f = max(spec.target - spec.minimum, spec.maximum - spec.target)
                    s = 1.0 - d / f if f else 1.0
                s = min(1.0, max(0.0, s))
                normalized[spec.name] = s
                if spec.weight > 0:
                    weighted_sum += s * spec.weight
                    present_weight += spec.weight
        return {
            "normalized": normalized,
            "composite": weighted_sum / present_weight if present_weight else None,
            "factors_used": sum(v is not None for v in normalized.values()),
        }

PEOPLE_MANAGEMENT_FACTORS = (
    FactorSpec("staffing_coverage", 0.0, 1.0, "benefit", 1.0),
    FactorSpec("workload_ratio", 0.25, 2.0, "target", 1.0, target=1.0),
    FactorSpec("skill_match", 0.0, 1.0, "benefit", 1.0),
    FactorSpec("team_retention_rate", 0.0, 1.0, "benefit", 1.0),
)

SOFTWARE_FACTORS = (
    FactorSpec("service_availability", 0.0, 1.0, "benefit", 1.0),
    FactorSpec("latency_ms", 0.0, 1000.0, "cost", 1.0),
    FactorSpec("error_rate", 0.0, 1.0, "cost", 1.0),
    FactorSpec("throughput_rps", 0.0, 10000.0, "benefit", 1.0),
)

HARDWARE_FACTORS = (
    FactorSpec("hardware_availability", 0.0, 1.0, "benefit", 1.0),
    FactorSpec("cpu_utilization_pct", 0.0, 100.0, "target", 1.0, target=70.0),
    FactorSpec("memory_utilization_pct", 0.0, 100.0, "target", 1.0, target=70.0),
    FactorSpec("temperature_c", 20.0, 100.0, "cost", 1.0),
)

def default_normalizers(missing: str = "skip") -> Dict[str, FactorNormalizer]:
    return {
        "people_management": FactorNormalizer(PEOPLE_MANAGEMENT_FACTORS, missing=missing),
        "software": FactorNormalizer(SOFTWARE_FACTORS, missing=missing),
        "hardware": FactorNormalizer(HARDWARE_FACTORS, missing=missing),
    }

def normalize_operational_record(record: Mapping[str, float]) -> Dict[str, Dict[str, object]]:
    normalizers = default_normalizers()
    return {
        group: normalizer.score({key: record[key] for key in normalizer._by_name if key in record})
        for group, normalizer in normalizers.items()
    }


# ============================================================
# 10. DQN CONTROLLER
# ============================================================
@dataclass
class DQNConfig:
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
    num_threads: int = 4


class DQNNetwork:
    def __init__(self, config: DQNConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        self.W1 = rng.normal(0, np.sqrt(2.0 / config.state_dim), (config.state_dim, config.hidden_dim))
        self.b1 = np.zeros(config.hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / config.hidden_dim), (config.hidden_dim, config.hidden_dim))
        self.b2 = np.zeros(config.hidden_dim)
        self.W3 = rng.normal(0, np.sqrt(2.0 / config.hidden_dim), (config.hidden_dim, config.action_dim))
        self.b3 = np.zeros(config.action_dim)
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def forward(self, state: np.ndarray, use_target: bool = False) -> np.ndarray:
        if use_target:
            W1, b1 = self.target_W1, self.target_b1
            W2, b2 = self.target_W2, self.target_b2
            W3, b3 = self.target_W3, self.target_b3
        else:
            W1, b1 = self.W1, self.b1
            W2, b2 = self.W2, self.b2
            W3, b3 = self.W3, self.b3
        h1 = self._relu(state @ W1 + b1)
        h2 = self._relu(h1 @ W2 + b2)
        return h2 @ W3 + b3
    
    def update_target(self):
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()
    
    def train_step(self, states, actions, rewards, next_states, dones) -> float:
        batch_size = len(states)
        q_values = np.array([self.forward(s) for s in states])
        current_q = q_values[np.arange(batch_size), actions]
        next_q_values = np.array([self.forward(s, use_target=True) for s in next_states])
        max_next_q = np.max(next_q_values, axis=1)
        target_q = rewards + self.config.gamma * max_next_q * (1 - dones)
        loss = np.mean((current_q - target_q) ** 2)
        grad_output = 2 * (current_q - target_q) / batch_size
        for i in range(batch_size):
            a = actions[i]
            self.W3[:, a] -= self.config.learning_rate * grad_output[i] * self._get_hidden(states[i])[-1]
            self.b3[a] -= self.config.learning_rate * grad_output[i]
        return float(loss)
    
    def _get_hidden(self, state):
        h1 = self._relu(state @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        return h1, h2


class ReplayBuffer:
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int, rng: np.random.Generator):
        indices = rng.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        return map(np.array, zip(*batch))
    
    def __len__(self):
        return len(self.buffer)


class DQNController:
    def __init__(self, config: DQNConfig, num_intersections: int, rng: np.random.Generator):
        self.config = config
        self.num_intersections = num_intersections
        self.rng = rng
        self.networks = [DQNNetwork(config, rng) for _ in range(num_intersections)]
        self.buffers = [ReplayBuffer(config.buffer_size) for _ in range(num_intersections)]
        self.executor = ThreadPoolExecutor(max_workers=config.num_threads)
        self.step_count = 0
        self.epsilon = config.epsilon
        self.last_phases = [0] * num_intersections
        self.time_since_switch = [0] * num_intersections
        self.min_green_time = 3
        self.SWITCHED_SERVICE = 10.0
        self.HELD_SERVICE = 2.0
        self.LATENCY_PENALTY_PER_MS = 0.08
        self.LATENCY_PENALTY_FLOOR = 0.6
        self.max_queue = 100.0
        self.R_BASE = 10.0
        self.R_QUEUE = 0.5
        self.R_SPILL = 5.0
        self.R_INVALID = 50.0
        self.R_SWITCH = 0.5
        self.R_VARIANCE = 0.02
    
    def _extract_state(self, queues, arrivals, latency_ms, channel_load, attack_injected, step):
        total_queue = sum(queues)
        avg_queue = total_queue / self.num_intersections
        queue_var = float(np.var(queues))
        max_queue = max(queues)
        return np.array([
            avg_queue / 100.0, max_queue / 100.0, queue_var / 100.0,
            sum(arrivals) / 100.0, latency_ms / 50.0, channel_load,
            1.0 if attack_injected else 0.0,
            self.time_since_switch[0] / 20.0, self.last_phases[0],
            np.sin(step / 10.0), np.cos(step / 10.0), step / 1000.0,
        ], dtype=np.float32)
    
    def _compute_physics_batch(self, intersections_data):
        futures = [self.executor.submit(self._compute_single, *d) for d in intersections_data]
        return [f.result() for f in as_completed(futures)]
    
    def _compute_single(self, i, queue, arrival, capacity, latency_ms, action):
        latency_penalty = max(self.LATENCY_PENALTY_FLOOR, 1.0 - latency_ms * self.LATENCY_PENALTY_PER_MS)
        service_mult = self.SWITCHED_SERVICE if action == 1 else self.HELD_SERVICE
        service = service_mult * capacity * latency_penalty
        next_q = queue + arrival - service
        spilled = max(0.0, next_q - self.max_queue)
        next_q = min(self.max_queue, max(0.0, next_q))
        return (i, next_q, spilled)
    
    def select_actions(self, states):
        actions = []
        for i, state in enumerate(states):
            if self.rng.random() < self.epsilon:
                action = self.rng.integers(0, 2) if self.time_since_switch[i] >= self.min_green_time else 0
            else:
                q_vals = self.networks[i].forward(state)
                action = int(np.argmax(q_vals))
                if action == 1 and self.time_since_switch[i] < self.min_green_time:
                    action = 0
            actions.append(action)
        return actions
    
    def update(self, queues, arrivals, capacity, latency_ms, channel_load, attack_injected, valid, step):
        states = [self._extract_state(queues, arrivals, latency_ms, channel_load, attack_injected, step)
                  for _ in range(self.num_intersections)]
        actions = self.select_actions(states)
        intersections_data = [(i, queues[i], arrivals[i], capacity, latency_ms, actions[i])
                              for i in range(self.num_intersections)]
        physics_results = self._compute_physics_batch(intersections_data)
        
        next_queues = [0.0] * self.num_intersections
        total_spilled = 0.0
        switches = 0
        for i, next_q, spilled in physics_results:
            next_queues[i] = next_q
            total_spilled += spilled
            if actions[i] == 1:
                switches += 1
                self.last_phases[i] = (self.last_phases[i] + 1) % 2
                self.time_since_switch[i] = 0
            else:
                self.time_since_switch[i] += 1
        
        n = max(1, self.num_intersections)
        avg_q = sum(next_queues) / n
        var = sum((q - avg_q) ** 2 for q in next_queues) / n
        reward = (self.R_BASE - avg_q * self.R_QUEUE - total_spilled * self.R_SPILL
                  - (0.0 if valid else self.R_INVALID) + switches * self.R_SWITCH - var * self.R_VARIANCE)
        
        next_states = [self._extract_state(next_queues, arrivals, latency_ms, channel_load, attack_injected, step + 1)
                       for _ in range(self.num_intersections)]
        
        for i in range(self.num_intersections):
            self.buffers[i].push(states[i], actions[i], reward, next_states[i], False)
            if len(self.buffers[i]) >= self.config.batch_size:
                batch = self.buffers[i].sample(self.config.batch_size, self.rng)
                self.networks[i].train_step(*batch)
        
        self.step_count += 1
        if self.step_count % self.config.target_update_freq == 0:
            for net in self.networks:
                net.update_target()
        
        self.epsilon = max(self.config.epsilon_min, self.epsilon * self.config.epsilon_decay)
        
        return {
            "next_queues": next_queues,
            "total_spilled": total_spilled,
            "switches": switches,
            "reward": reward,
            "actions": actions,
            "epsilon": self.epsilon,
        }
    
    def shutdown(self):
        self.executor.shutdown(wait=True)


# ============================================================
# 11. MOCK TRAFFIC SIMULATOR
# ============================================================
class TrafficSimulator:
    def reset(self): raise NotImplementedError
    def step(self, actions, dt=1.0): raise NotImplementedError
    def get_intersection_state(self, intersection_id): raise NotImplementedError


class MockTrafficSimulator(TrafficSimulator):
    def __init__(self, num_intersections=10, num_phases=4,
                 arrival_rate=0.4, departure_rate=0.9, seed=None):
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.arrival_rate = arrival_rate
        self.departure_rate = departure_rate
        self._rng = random.Random(seed)
        self._arrival_trials = max(1, int(arrival_rate * 30))
        self._v_ns = [0] * num_intersections
        self._v_ew = [0] * num_intersections
        self._cleared = [0] * num_intersections
        self._cleared_step = [0] * num_intersections
        self._stopped = [0] * num_intersections
        self._phase = [0] * num_intersections
    
    def reset(self):
        self._v_ns = [self._rng.randint(0, 30) for _ in range(self.num_intersections)]
        self._v_ew = [self._rng.randint(0, 30) for _ in range(self.num_intersections)]
        self._cleared = [0] * self.num_intersections
        self._cleared_step = [0] * self.num_intersections
        self._stopped = [0] * self.num_intersections
        self._phase = [0] * self.num_intersections
    
    def step(self, actions, dt=1.0):
        prob = self.arrival_rate * dt
        trials = self._arrival_trials
        depart_cap = int(self.departure_rate * 30 * dt)
        for i in range(self.num_intersections):
            phase = int(actions[i]) % self.num_phases
            self._phase[i] = phase
            self._cleared_step[i] = 0
            
            new_ns = sum(1 for _ in range(trials) if self._rng.random() < prob)
            new_ew = sum(1 for _ in range(trials) if self._rng.random() < prob)
            
            ns_green = (phase % 2 == 0)
            if ns_green and self._v_ns[i] > 0:
                departed = min(self._v_ns[i], depart_cap)
                self._v_ns[i] -= departed
                self._cleared[i] += departed
                self._cleared_step[i] += departed
            elif (not ns_green) and self._v_ew[i] > 0:
                departed = min(self._v_ew[i], depart_cap)
                self._v_ew[i] -= departed
                self._cleared[i] += departed
                self._cleared_step[i] += departed
            
            self._v_ns[i] += new_ns
            self._v_ew[i] += new_ew
            
            self._stopped[i] = self._v_ew[i] if ns_green else self._v_ns[i]
    
    def get_intersection_state(self, intersection_id):
        i = int(intersection_id.split('_')[-1]) if isinstance(intersection_id, str) else int(intersection_id)
        return {
            'vehicles_ns': self._v_ns[i],
            'vehicles_ew': self._v_ew[i],
            'cleared_total': self._cleared[i],
            'cleared_step': self._cleared_step[i],
            'stopped': self._stopped[i],
            'phase_index': self._phase[i],
        }


# ============================================================
# 12. CITYFLOW SIMULATOR (Optional)
# ============================================================
class CityFlowTrafficSimulator:
    """Optional CityFlow adapter - requires cityflow package."""
    
    def __init__(self, config_path: str, intersection_ids: Sequence[str],
                 num_phases: int = 4, threads: int = 1, seed: Optional[int] = None):
        try:
            import cityflow
        except ImportError:
            raise ImportError("CityFlow not installed. Use --simulator mock")
        if threads < 1:
            raise ValueError("threads must be at least 1")
        
        self._cityflow = cityflow
        self.config_path = str(Path(config_path).expanduser().resolve())
        self.threads = threads
        self.seed = seed
        self.intersection_ids = list(intersection_ids)
        self.num_intersections = len(self.intersection_ids)
        self.num_phases = num_phases
        
        with open(self.config_path, "r", encoding="utf-8") as f:
            config = json.load(f)
        roadnet_name = config.get("roadnetFile")
        if not roadnet_name:
            raise ValueError("CityFlow config must define roadnetFile")
        roadnet_path = Path(roadnet_name)
        if not roadnet_path.is_absolute():
            roadnet_path = (Path(self.config_path).parent / roadnet_path).resolve()
        with open(roadnet_path, "r", encoding="utf-8") as f:
            self._roadnet = json.load(f)
        
        self._junctions = {item["id"]: item for item in self._roadnet.get("intersections", [])}
        self._lane_groups = self._build_lane_groups()
        self._phase_cache = [0] * self.num_intersections
        self._cleared_estimate = [0] * self.num_intersections
        self._cleared_step = [0] * self.num_intersections
        self._previous_ns = [0] * self.num_intersections
        self._previous_ew = [0] * self.num_intersections
        self._lane_cache = None
        self._interval = self._read_interval()
        self._engine = None
        self._create_engine()
        self._validate_intersections()
    
    def _read_interval(self):
        with open(self.config_path, "r", encoding="utf-8") as f:
            interval = float(json.load(f).get("interval", 1.0))
        if interval <= 0: raise ValueError("interval must be > 0")
        return interval
    
    def _create_engine(self):
        self._engine = self._cityflow.Engine(self.config_path, thread_num=self.threads)
        self._lane_cache = None
    
    def _build_lane_groups(self):
        roads = {road["id"]: road for road in self._roadnet.get("roads", [])}
        points = {item["id"]: item.get("point", {}) for item in self._roadnet.get("intersections", [])}
        groups = []
        for intersection_id in self.intersection_ids:
            junction = self._junctions[intersection_id]
            ns_lanes, ew_lanes = [], []
            incoming_roads = {link.get("startRoad") for link in junction.get("roadLinks", []) if link.get("startRoad")}
            for road_id in incoming_roads:
                road = roads.get(road_id)
                if not road: continue
                start = points.get(road.get("startIntersection"), {})
                end = points.get(road.get("endIntersection"), {})
                try:
                    dx = float(end["x"]) - float(start["x"])
                    dy = float(end["y"]) - float(start["y"])
                    target = ns_lanes if abs(dy) >= abs(dx) else ew_lanes
                except (KeyError, TypeError, ValueError):
                    target = ew_lanes
                lane_count = len(road.get("lanes", []))
                target.extend(f"{road_id}_{lane_index}" for lane_index in range(lane_count))
            groups.append({"ns": ns_lanes, "ew": ew_lanes})
        return groups
    
    def _validate_intersections(self):
        for intersection_id in self.intersection_ids:
            junction = self._junctions[intersection_id]
            phase_count = len((junction.get("trafficLight") or {}).get("lightphases", []))
            if phase_count < self.num_phases:
                raise ValueError(f"Intersection {intersection_id} has {phase_count} phases; need {self.num_phases}")
    
    def _lane_counts(self):
        if self._lane_cache is None:
            self._lane_cache = (self._engine.get_lane_vehicle_count(), self._engine.get_lane_waiting_vehicle_count())
        return self._lane_cache
    
    def _read_intersection_counts(self, index):
        lane_counts, waiting_counts = self._lane_counts()
        groups = self._lane_groups[index]
        ns = sum(int(lane_counts.get(l, 0)) for l in groups["ns"])
        ew = sum(int(lane_counts.get(l, 0)) for l in groups["ew"])
        stopped = sum(int(waiting_counts.get(l, 0)) for l in groups["ns"] + groups["ew"])
        return ns, ew, stopped
    
    def reset(self):
        self._create_engine()
        self._phase_cache = [0] * self.num_intersections
        self._cleared_estimate = [0] * self.num_intersections
        self._cleared_step = [0] * self.num_intersections
        self._previous_ns = [0] * self.num_intersections
        self._previous_ew = [0] * self.num_intersections
    
    def step(self, actions, dt=1.0):
        phases = [int(a) for a in actions]
        for index, (intersection_id, phase) in enumerate(zip(self.intersection_ids, phases)):
            self._engine.set_tl_phase(intersection_id, phase)
            self._phase_cache[index] = phase
        
        ticks = max(1, int(round(float(dt) / self._interval)))
        self._lane_cache = None
        for _ in range(ticks):
            self._engine.next_step()
            self._lane_cache = None
        
        for index, phase in enumerate(phases):
            ns, ew, _ = self._read_intersection_counts(index)
            if phase % 2 == 0:
                reduction = max(0, self._previous_ns[index] - ns)
            else:
                reduction = max(0, self._previous_ew[index] - ew)
            self._cleared_estimate[index] += reduction
            self._cleared_step[index] = reduction
            self._previous_ns[index] = ns
            self._previous_ew[index] = ew
    
    def get_intersection_state(self, intersection_id):
        try:
            index = self.intersection_ids.index(intersection_id)
        except ValueError:
            raise KeyError(f"Unknown intersection: {intersection_id}")
        ns, ew, stopped = self._read_intersection_counts(index)
        return {
            "vehicles_ns": ns, "vehicles_ew": ew,
            "cleared_total": self._cleared_estimate[index],
            "cleared_step": self._cleared_step[index],
            "stopped": stopped, "phase_index": self._phase_cache[index],
        }
    
    def close(self):
        self._engine = None
        self._lane_cache = None


def discover_cityflow_intersections(config_path: str) -> Tuple[List[str], Dict[str, Any]]:
    config_file = Path(config_path).expanduser().resolve()
    if not config_file.is_file():
        raise FileNotFoundError(f"CityFlow config not found: {config_file}")
    with config_file.open("r", encoding="utf-8") as f:
        config = json.load(f)
    roadnet_name = config.get("roadnetFile")
    if not roadnet_name:
        raise ValueError("CityFlow config must define roadnetFile")
    roadnet_path = Path(roadnet_name)
    if not roadnet_path.is_absolute():
        roadnet_path = (config_file.parent / roadnet_path).resolve()
    with roadnet_path.open("r", encoding="utf-8") as f:
        roadnet = json.load(f)
    
    intersections = roadnet.get("intersections", [])
    ids = []
    for intersection in intersections:
        light = intersection.get("trafficLight") or {}
        phases = light.get("lightphases", [])
        if (not intersection.get("virtual", False)
            and intersection.get("roadLinks")
            and len(phases) >= 2):
            ids.append(intersection["id"])
    if not ids:
        raise ValueError("No signalized intersections found")
    return ids, roadnet


# ============================================================
# 13. TRAFFIC SIGNAL ENVIRONMENT
# ============================================================
class TrafficSignalEnv:
    metadata = {"render_modes": ["human"]}
    
    def __init__(
        self, num_intersections=10, num_phases=4,
        simulator=None, reward_weights=None,
        max_steps=3600, sim_dt=1.0,
        min_green_steps=3, seed=None,
    ):
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.max_steps = max_steps
        self.sim_dt = sim_dt
        self.min_green_steps = min_green_steps
        
        self.simulator = simulator or MockTrafficSimulator(
            num_intersections, num_phases, seed=seed)
        
        self.signal_char = SignalCharacterization(num_intersections)
        self.reward_calc = RewardCalculator(num_intersections, reward_weights)
        
        self._current_phase = [0] * num_intersections
        self._phase_hold_steps = [0] * num_intersections
        self._step_count = 0
        self._episode_phase_changes = 0
        self._episode_cleared = [0] * num_intersections
        self._episode_cleared_total = 0
        self._intersection_ids = [f'int_{i}' for i in range(num_intersections)]
    
    def get_action_space(self):
        return {'type': 'MultiDiscrete', 'nvec': [self.num_phases] * self.num_intersections,
                'shape': (self.num_intersections,)}
    
    def get_observation_space(self):
        return {
            'type': 'Dict',
            'per_intersection': {
                'phase': {'type': 'Discrete', 'n': self.num_phases},
                'duration': {'type': 'Box', 'low': 0, 'high': self.max_steps},
                'queue_ratio': {'type': 'Box', 'low': 0.0, 'high': 1.0},
                'avg_duration': {'type': 'Box', 'low': 0.0, 'high': self.max_steps},
                'vehicles_ns': {'type': 'Box', 'low': 0, 'high': 10000},
                'vehicles_ew': {'type': 'Box', 'low': 0, 'high': 10000},
            },
        }
    
    def reset(self, seed=None, options=None):
        if seed is not None and hasattr(self.simulator, '_rng'):
            self.simulator._rng = random.Random(seed)
        
        self.simulator.reset()
        self.signal_char = SignalCharacterization(self.num_intersections)
        self.reward_calc.reset_episode()
        self._current_phase = [0] * self.num_intersections
        self._phase_hold_steps = [0] * self.num_intersections
        self._step_count = 0
        self._episode_phase_changes = 0
        self._episode_cleared = [0] * self.num_intersections
        self._episode_cleared_total = 0
        
        # Initial no-op step
        self.simulator.step(self._current_phase, dt=self.sim_dt)
        for iid in self._intersection_ids:
            i = int(iid.split('_')[-1])
            state = self.simulator.get_intersection_state(iid)
            self.signal_char.record_signal_state(
                iid, phase_index=state['phase_index'],
                duration=self._phase_hold_steps[i] * self.sim_dt,
                vehicle_count_ns=state['vehicles_ns'],
                vehicle_count_ew=state['vehicles_ew'],
            )
        
        obs = self._build_observation()
        info = {'step': 0, 'phase_changes': 0}
        return obs, info
    
    def step(self, action):
        if len(action) != self.num_intersections:
            raise ValueError(f"action length {len(action)} != num_intersections {self.num_intersections}")
        
        # Min-green enforcement
        applied = []
        for i, req in enumerate(action):
            req = int(req) % self.num_phases
            if req != self._current_phase[i] and self._phase_hold_steps[i] < self.min_green_steps:
                applied.append(self._current_phase[i])
            else:
                if req != self._current_phase[i]:
                    self._episode_phase_changes += 1
                applied.append(req)
        
        self.simulator.step(applied, dt=self.sim_dt)
        self._step_count += 1
        
        total_reward = 0.0
        per_intersection_info = {}
        
        for i, iid in enumerate(self._intersection_ids):
            if applied[i] != self._current_phase[i]:
                self._phase_hold_steps[i] = 1
            else:
                self._phase_hold_steps[i] += 1
            self._current_phase[i] = applied[i]
            
            state = self.simulator.get_intersection_state(iid)
            self.signal_char.record_signal_state(
                iid, phase_index=state['phase_index'],
                duration=self._phase_hold_steps[i] * self.sim_dt,
                vehicle_count_ns=state['vehicles_ns'],
                vehicle_count_ew=state['vehicles_ew'],
            )
            
            cleared_step = state.get('cleared_step', 0)
            self._episode_cleared[i] += cleared_step
            self._episode_cleared_total += cleared_step
            
            obs_i = self.signal_char.get_observation_space(iid)
            result = self.reward_calc.compute(
                iid, obs_i,
                cleared_vehicles=state['cleared_total'],
                stopped_vehicles=state['stopped'],
                sim_dt=self.sim_dt,
            )
            total_reward += result['reward']
            per_intersection_info[iid] = {
                'reward': result['reward'], 'components': result['components'],
                'cleared': state['cleared_total'], 'cleared_step': cleared_step,
                'stopped': state['stopped'], 'phase': state['phase_index'],
            }
        
        obs = self._build_observation()
        terminated = False
        truncated = self._step_count >= self.max_steps
        
        activity = {
            'total_cleared': self._episode_cleared_total,
            'avg_cleared_per_step': self._episode_cleared_total / self._step_count if self._step_count else 0.0,
            'cleared_per_intersection': {iid: self._episode_cleared[i] for i, iid in enumerate(self._intersection_ids)},
        }
        
        info = {
            'step': self._step_count, 'phase_changes': self._episode_phase_changes,
            'per_intersection': per_intersection_info, 'activity': activity,
            'signal_metrics': self.signal_char.get_metrics(),
            'reward_metrics': self.reward_calc.get_metrics(),
        }
        return obs, total_reward, terminated, truncated, info
    
    def render(self, mode='human'):
        sig_m = self.signal_char.get_metrics()
        rew_m = self.reward_calc.get_metrics()
        print(f"[step {self._step_count:>4}] phase_changes={self._episode_phase_changes} "
              f"cleared={self._episode_cleared_total} avg_return={rew_m['reward_avg_episode_return']:.3f} "
              f"avg_queue={rew_m['reward_avg_queue_pressure']:.3f} "
              f"avg_throughput={rew_m['reward_avg_throughput_gain']:.3f} "
              f"intersections={sig_m['signal_intersections_tracked']}")
    
    def close(self):
        if hasattr(self.simulator, 'close'):
            self.simulator.close()
    
    def _build_observation(self):
        return {iid: self.signal_char.get_observation_space(iid) for iid in self._intersection_ids}


# ============================================================
# 14. INTEGRATED ENVIRONMENT (All Features)
# ============================================================
class IntegratedCityFlowEnv:
    """Full CityFlow environment with all features."""
    
    def __init__(
        self, num_intersections=10, num_phases=4,
        max_steps=3600, sim_dt=1.0, min_green_steps=3,
        seed=42, use_dqn=False, dqn_threads=4, attack_rate=0.0,
        simulator=None,
    ):
        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.max_steps = max_steps
        self.sim_dt = sim_dt
        self.min_green_steps = min_green_steps
        self.seed = seed
        self.use_dqn = use_dqn
        self.dqn_threads = dqn_threads
        self.attack_rate = attack_rate
        
        # Base environment
        self.env = TrafficSignalEnv(
            num_intersections=num_intersections, num_phases=num_phases,
            simulator=simulator, max_steps=max_steps, sim_dt=sim_dt,
            min_green_steps=min_green_steps, seed=seed,
        )
        
        # Feature modules
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()
        self.normalizers = default_normalizers()
        
        # DQN
        self.dqn_controller = None
        if use_dqn:
            dqn_config = DQNConfig(
                num_threads=dqn_threads, state_dim=12, action_dim=2,
                hidden_dim=64, learning_rate=1e-3, gamma=0.95,
                epsilon=0.1, epsilon_decay=0.995, epsilon_min=0.01,
                buffer_size=10000, batch_size=32, target_update_freq=100,
            )
            self.dqn_controller = DQNController(dqn_config, num_intersections, np.random.default_rng(seed))
        
        # Episode metrics
        self.episode_metrics = {
            'total_reward': 0.0, 'total_cleared': 0, 'phase_changes': 0,
            'attacks_detected': 0, 'v2x_messages': 0, 'v2v_messages': 0,
            'normalization_scores': [],
        }
    
    def reset(self, seed=None):
        use_seed = seed if seed is not None else self.seed
        obs, info = self.env.reset(seed=use_seed)
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()
        self.episode_metrics = {
            'total_reward': 0.0, 'total_cleared': 0, 'phase_changes': 0,
            'attacks_detected': 0, 'v2x_messages': 0, 'v2v_messages': 0,
            'normalization_scores': [],
        }
        return obs, info
    
    def _generate_v2x_state(self, step):
        attack_injected = random.random() < self.attack_rate
        attack_type = "none"
        if attack_injected:
            attack_type = random.choice(["jamming", "wormhole", "tamper", "replay_burst", "dos"])
            self.episode_metrics['attacks_detected'] += 1
        
        v2x_msg = {'step': step, 'attack_injected': attack_injected, 'attack_type': attack_type,
                   'latency_ms': random.uniform(1, 50) if not attack_injected else random.uniform(50, 200),
                   'valid': not attack_injected or random.random() > 0.5}
        v2v_msg = {'step': step, 'vehicles_in_range': random.randint(5, 30),
                   'collision_warnings': random.randint(0, 3) if attack_injected else 0}
        
        self.episode_metrics['v2x_messages'] += 1
        self.episode_metrics['v2v_messages'] += 1
        return v2x_msg, v2v_msg
    
    def _compute_normalization(self, step, v2x_msg, v2v_msg, env_info):
        per_int = env_info.get('per_intersection', {})
        total_stopped = sum(v.get('stopped', 0) for v in per_int.values())
        total_cleared = sum(v.get('cleared_step', 0) for v in per_int.values())
        avg_queue = sum(v.get('components', {}).get('queue_pressure', 0) for v in per_int.values()) / max(1, len(per_int))
        
        record = {
            'staffing_coverage': min(1.0, 1.0 - self.attack_rate),
            'workload_ratio': min(2.0, avg_queue * 2 + 0.5),
            'skill_match': 1.0 - (self.episode_metrics['attacks_detected'] / max(1, step) * 0.5),
            'team_retention_rate': 0.9,
            'service_availability': 1.0 if v2x_msg['valid'] else 0.5,
            'latency_ms': v2x_msg['latency_ms'],
            'error_rate': 0.0 if v2x_msg['valid'] else 0.1,
            'throughput_rps': total_cleared * 10,
            'hardware_availability': 0.95,
            'cpu_utilization_pct': min(100, avg_queue * 100 + 20),
            'memory_utilization_pct': min(100, 50 + v2v_msg['vehicles_in_range']),
            'temperature_c': 25 + self.attack_rate * 20,
        }
        result = normalize_operational_record(record)
        composite = {f'{k}_composite': v['composite'] for k, v in result.items()}
        composite.update({f'{k}_factors_used': v['factors_used'] for k, v in result.items()})
        self.episode_metrics['normalization_scores'].append(composite)
        return composite
    
    def step(self, action):
        # Min-green enforcement
        applied = []
        for i, req in enumerate(action):
            req = int(req) % self.num_phases
            if req != self.env._current_phase[i] and self.env._phase_hold_steps[i] < self.min_green_steps:
                applied.append(self.env._current_phase[i])
            else:
                if req != self.env._current_phase[i]:
                    self.env._episode_phase_changes += 1
                applied.append(req)
                self.env._phase_hold_steps[i] = 0
        
        # Step simulator
        self.env.simulator.step(applied, dt=self.env.sim_dt)
        self.env._step_count += 1
        
        # V2X/V2V
        v2x_msg, v2v_msg = self._generate_v2x_state(self.env._step_count)
        
        # Phase bookkeeping & observations
        total_reward = 0.0
        per_intersection_info = {}
        
        for i, iid in enumerate(self.env._intersection_ids):
            self.env._current_phase[i] = applied[i]
            self.env._phase_hold_steps[i] += 1
            
            state = self.env.simulator.get_intersection_state(iid)
            self.env.signal_char.record_signal_state(
                iid, phase_index=state['phase_index'],
                duration=self.env._phase_hold_steps[i] * self.env.sim_dt,
                vehicle_count_ns=state['vehicles_ns'],
                vehicle_count_ew=state['vehicles_ew'],
            )
            
            cleared_step = state.get('cleared_step', 0)
            self.env._episode_cleared[i] += cleared_step
            self.env._episode_cleared_total += cleared_step
            
            obs_i = self.env.signal_char.get_observation_space(iid)
            result = self.env.reward_calc.compute(
                iid, obs_i, cleared_vehicles=state['cleared_total'],
                stopped_vehicles=state['stopped'], sim_dt=self.env.sim_dt,
            )
            total_reward += result['reward']
            per_intersection_info[iid] = {
                'reward': result['reward'], 'components': result['components'],
                'cleared': state['cleared_total'], 'cleared_step': cleared_step,
                'stopped': state['stopped'], 'phase': state['phase_index'],
            }
        
        # DQN control
        dqn_result = None
        if self.dqn_controller:
            arrivals = [state['vehicles_ns'] + state['vehicles_ew'] 
                       for state in [self.env.simulator.get_intersection_state(iid) 
                                    for iid in self.env._intersection_ids]]
            queues = [s['vehicles_ns'] + s['vehicles_ew'] 
                     for s in [self.env.simulator.get_intersection_state(iid) 
                              for iid in self.env._intersection_ids]]
            
            dqn_result = self.dqn_controller.update(
                queues=queues, arrivals=arrivals, capacity=1.0,
                latency_ms=v2x_msg['latency_ms'], channel_load=0.3,
                attack_injected=v2x_msg['attack_injected'], valid=v2x_msg['valid'],
                step=self.env._step_count,
            )
        
        # Normalization
        env_info = {
            'step': self.env._step_count, 'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info,
        }
        normalization = self._compute_normalization(self.env._step_count, v2x_msg, v2v_msg, env_info)
        
        # Congestion
        congestion_states = {}
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            cstate = self.congestion_space.update_state(min(1.0, vehicles / 100.0))
            congestion_states[iid] = cstate
        
        # Safety
        closure_events = []
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            if vehicles > 80:
                safe = self.closure_params.check_safety_constraint(1.0, 5.0, 15.0)
                if not safe:
                    collision = self.closure_params.detect_collision(1.0)
                    closure_events.append({'intersection': iid, 'vehicles': vehicles, 'safe': safe, 'collision': collision})
        
        # Build observation
        obs = self.env._build_observation()
        
        terminated = False
        truncated = self.env._step_count >= self.max_steps
        
        activity = {
            'total_cleared': self.env._episode_cleared_total,
            'avg_cleared_per_step': self.env._episode_cleared_total / self.env._step_count if self.env._step_count else 0.0,
            'cleared_per_intersection': {iid: self.env._episode_cleared[i] for i, iid in enumerate(self.env._intersection_ids)},
        }
        
        info = {
            'step': self.env._step_count, 'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info, 'activity': activity,
            'signal_metrics': self.env.signal_char.get_metrics(),
            'reward_metrics': self.env.reward_calc.get_metrics(),
            'congestion_states': congestion_states, 'closure_events': closure_events,
            'v2x_state': v2x_msg, 'v2v_state': v2v_msg,
            'normalization': normalization, 'dqn_result': dqn_result,
        }
        
        self.episode_metrics['total_reward'] += total_reward
        self.episode_metrics['total_cleared'] += sum(v['cleared_step'] for v in per_intersection_info.values())
        self.episode_metrics['phase_changes'] = self.env._episode_phase_changes
        
        return obs, total_reward, terminated, truncated, info
    
    def render(self, mode='human'):
        self.env.render(mode)
    
    def close(self):
        if self.dqn_controller:
            self.dqn_controller.shutdown()
        self.env.close()
    
    def get_action_space(self):
        return self.env.get_action_space()
    
    def get_observation_space(self):
        return self.env.get_observation_space()


# ============================================================
# 15. POLICIES
# ============================================================
POLICIES = ("random", "max-pressure", "fixed-time", "hold", "dqn")

def _allowed_masks(action_space: ActionSpace, env) -> List[List[int]]:
    # Handle both TrafficSignalEnv and IntegratedCityFlowEnv
    base_env = getattr(env, 'env', env)
    phases = list(base_env._current_phase)
    green_satisfied = [base_env._phase_hold_steps[i] >= base_env.min_green_steps for i in range(base_env.num_intersections)]
    return action_space.get_action_mask(phases, green_satisfied)

def choose_action(
    policy: str, action_space: ActionSpace, env: TrafficSignalEnv,
    observation: Dict[str, Dict[str, Any]], step: int, rng: random.Random,
    integrated_env: Optional[IntegratedCityFlowEnv] = None,
) -> List[int]:
    masks = _allowed_masks(action_space, env)
    
    if policy == "random":
        return action_space.sample(masks)
    
    if policy == "dqn" and integrated_env and integrated_env.dqn_controller:
        states = [integrated_env.dqn_controller._extract_state(
            queues=[obs.get('vehicles_ns', 0) + obs.get('vehicles_ew', 0) for obs in observation.values()],
            arrivals=[obs.get('vehicles_ns', 0) + obs.get('vehicles_ew', 0) for obs in observation.values()],
            latency_ms=0.0, channel_load=0.3, attack_injected=False, step=step
        ) for _ in range(env.num_intersections)]
        return integrated_env.dqn_controller.select_actions(states)
    
    desired_phases = []
    base_env = getattr(env, 'env', env)
    for index in range(base_env.num_intersections):
        current = int(base_env._current_phase[index])
        if policy == "hold":
            desired = current
        elif policy == "fixed-time":
            desired = (step // max(1, base_env.min_green_steps * 2)) % base_env.num_phases
        else:  # max-pressure
            state = observation.get(f"int_{index}", {})
            ns = float(state.get("vehicles_ns", 0))
            ew = float(state.get("vehicles_ew", 0))
            desired = current
            if ns > ew:
                desired = 0 if current % 2 else current
            elif ew > ns:
                desired = 1 if current % 2 == 0 else current
            if desired >= base_env.num_phases:
                desired %= base_env.num_phases
        desired_phases.append(desired)
    
    if action_space.mode == "switch_hold":
        actions = []
        for index, desired in enumerate(desired_phases):
            current = int(base_env._current_phase[index])
            allowed = masks[index]
            next_phase = (current + 1) % base_env.num_phases
            should_switch = desired != current and next_phase % 2 == desired % 2
            actions.append(1 if should_switch and 1 in allowed else 0)
        return actions
    
    if action_space.mode == "phase_duration":
        actions = []
        for index, desired in enumerate(desired_phases):
            allowed = masks[index]
            phase = desired if desired in allowed else int(base_env._current_phase[index])
            actions.extend([phase, rng.choice(action_space._duration_grid)])
        return actions
    
    return [
        desired if desired in masks[index] else int(env._current_phase[index])
        for index, desired in enumerate(desired_phases)
    ]


# ============================================================
# 16. EXPERIMENT RUNNER
# ============================================================
def _episode_summary(policy, episode, seed, return_value, steps, info, integrated_env=None):
    reward_metrics = info.get("reward_metrics", {})
    signal_metrics = info.get("signal_metrics", {})
    activity = info.get("activity", {})
    result = {
        "policy": policy, "episode": episode, "seed": seed,
        "steps": steps, "return": return_value,
        "phase_changes": info.get("phase_changes", 0),
        "avg_queue_pressure": reward_metrics.get("reward_avg_queue_pressure", 0.0),
        "avg_wait_penalty": reward_metrics.get("reward_avg_wait_penalty", 0.0),
        "avg_throughput_gain": reward_metrics.get("reward_avg_throughput_gain", 0.0),
        "total_cleared": activity.get("total_cleared", 0),
        "avg_cleared_per_step": activity.get("avg_cleared_per_step", 0.0),
        "tracked_intersections": signal_metrics.get("signal_intersections_tracked", 0),
        "reward_metrics": reward_metrics, "signal_metrics": signal_metrics,
        "activity": activity,
    }
    if integrated_env:
        result["integrated_metrics"] = integrated_env.episode_metrics
    return result


def run_training(args, policy_override: Optional[str] = None) -> List[Dict[str, Any]]:
    policies = [policy_override or args.policy]
    if args.compare:
        policies = ["random", "max-pressure", "fixed-time", "hold"]
        if args.dqn:
            policies.append("dqn")
    
    results = []
    for policy_index, policy in enumerate(policies):
        for episode in range(args.episodes):
            episode_seed = args.seed + policy_index * 100_000 + episode
            
            # Build simulator
            if args.simulator == "mock":
                simulator = MockTrafficSimulator(
                    num_intersections=args.num_intersections,
                    num_phases=args.num_phases,
                    arrival_rate=args.arrival_rate,
                    departure_rate=args.departure_rate,
                    seed=episode_seed,
                )
                intersection_count = args.num_intersections
            else:
                ids, _ = discover_cityflow_intersections(args.cityflow_config)
                if args.intersection_ids:
                    requested = [p.strip() for p in args.intersection_ids.split(",") if p.strip()]
                    missing = [x for x in requested if x not in ids]
                    if missing:
                        raise ValueError(f"Unknown intersections: {missing}")
                    ids = requested
                if args.num_intersections > len(ids):
                    raise ValueError(f"Only {len(ids)} intersections available")
                ids = ids[:args.num_intersections]
                
                simulator = CityFlowTrafficSimulator(
                    config_path=args.cityflow_config, intersection_ids=ids,
                    num_phases=args.num_phases, threads=args.threads, seed=episode_seed,
                )
                intersection_count = len(ids)
            
            # Build environment
            if args.integrated:
                env = IntegratedCityFlowEnv(
                    num_intersections=intersection_count, num_phases=args.num_phases,
                    max_steps=args.steps, sim_dt=args.sim_dt,
                    min_green_steps=args.min_green_steps, seed=episode_seed,
                    use_dqn=(policy == "dqn"), dqn_threads=args.dqn_threads,
                    attack_rate=args.attack_rate, simulator=simulator,
                )
            else:
                env = TrafficSignalEnv(
                    num_intersections=intersection_count, num_phases=args.num_phases,
                    simulator=simulator, max_steps=args.steps, sim_dt=args.sim_dt,
                    min_green_steps=args.min_green_steps, seed=episode_seed,
                )
            
            action_space = ActionSpace(
                num_intersections=intersection_count, num_phases=args.num_phases,
                mode=args.mode, max_duration_steps=args.max_duration_steps,
                duration_step=args.duration_step, seed=episode_seed,
            )
            
            observation, info = env.reset(seed=episode_seed)
            rng = random.Random(episode_seed + 1)
            episode_return = 0.0
            completed_steps = 0
            
            try:
                done = False
                while not done:
                    action = choose_action(
                        policy, action_space, env, observation,
                        completed_steps, rng, env if args.integrated else None,
                    )
                    action_space.validate(action)
                    applied = action_space.resolve(action, getattr(env, 'env', env)._current_phase)
                    observation, reward, terminated, truncated, info = env.step(applied)
                    episode_return += float(reward)
                    completed_steps += 1
                    if args.render_every > 0 and completed_steps % args.render_every == 0:
                        env.render()
                        if args.integrated and 'normalization' in info:
                            norm = info['normalization']
                            print(f"  Norm: pm={norm.get('people_management_composite',0):.3f} "
                                  f"sw={norm.get('software_composite',0):.3f} "
                                  f"hw={norm.get('hardware_composite',0):.3f}")
                    done = terminated or truncated
            finally:
                env.close()
                if hasattr(simulator, "close"):
                    simulator.close()
            
            result = _episode_summary(policy, episode, episode_seed, episode_return, completed_steps, info, env if args.integrated else None)
            results.append(result)
            print(f"policy={policy:12s} episode={episode+1:>3}/{args.episodes} "
                  f"steps={completed_steps:>5} return={episode_return:>10.3f} "
                  f"phase_changes={result['phase_changes']}")
    
    return results


def run_smoke_test():
    print("Running traffic-signal pipeline smoke tests...")
    for mode in ActionSpace.VALID_MODES:
        for policy in POLICIES:
            if policy == "dqn":
                continue  # Skip DQN in smoke test
            args = argparse.Namespace(
                simulator="mock", num_intersections=3, num_phases=4,
                arrival_rate=0.4, departure_rate=0.9, seed=7,
                cityflow_config=None, intersection_ids=None, threads=1,
                mode=mode, max_duration_steps=20, duration_step=5,
                steps=5, sim_dt=1.0, min_green_steps=2, episodes=1,
                compare=False, policy=policy, render_every=0,
                integrated=False, dqn=False, dqn_threads=4, attack_rate=0.0,
            )
            run_training(args)
    print("Smoke test passed (12 mode/policy combinations).")


def save_results(results: List[Dict[str, Any]], output_path: str):
    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.suffix.lower() == ".csv":
        columns = [
            "policy", "episode", "seed", "steps", "return", "phase_changes",
            "avg_queue_pressure", "avg_wait_penalty", "avg_throughput_gain",
            "total_cleared", "avg_cleared_per_step", "tracked_intersections",
        ]
        with destination.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            for result in results:
                writer.writerow({key: result.get(key) for key in columns})
    else:
        with destination.open("w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
            f.write("\n")
    print(f"Results written to {destination.resolve()}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="CityFlow Unified Runner - Traffic signal control with all features"
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--training-env", action="store_true", help="Run training episodes")
    modes.add_argument("--smoke-test", action="store_true", help="Test all policies and action modes")
    
    parser.add_argument("--simulator", choices=("mock", "cityflow"), default="mock")
    parser.add_argument("--cityflow-config", default="config.json", help="CityFlow config JSON path")
    parser.add_argument("--intersection-ids", help="Comma-separated CityFlow junction IDs")
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--num-intersections", type=int, default=5)
    parser.add_argument("--num-phases", type=int, default=4)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--sim-dt", type=float, default=1.0)
    parser.add_argument("--min-green-steps", type=int, default=3)
    parser.add_argument("--mode", choices=ActionSpace.VALID_MODES, default="switch_hold")
    parser.add_argument("--policy", choices=POLICIES, default="random")
    parser.add_argument("--compare", action="store_true", help="Run all policies")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--arrival-rate", type=float, default=0.4)
    parser.add_argument("--departure-rate", type=float, default=0.9)
    parser.add_argument("--max-duration-steps", type=int, default=60)
    parser.add_argument("--duration-step", type=int, default=5)
    parser.add_argument("--render-every", type=int, default=0)
    parser.add_argument("--output", help="Results path (.json or .csv)")
    
    # Integrated features
    parser.add_argument("--integrated", action="store_true", help="Enable all features (DQN, V2X, normalization, etc.)")
    parser.add_argument("--dqn", action="store_true", help="Enable DQN control")
    parser.add_argument("--dqn-threads", type=int, default=4)
    parser.add_argument("--attack-rate", type=float, default=0.0, help="V2X attack injection rate")
    
    return parser


def validate_args(parser: argparse.ArgumentParser, args):
    if args.num_intersections < 1:
        parser.error("--num-intersections must be at least 1")
    if args.num_phases < 2:
        parser.error("--num-phases must be at least 2")
    if args.steps < 1 or args.episodes < 1:
        parser.error("--steps and --episodes must be at least 1")
    if args.sim_dt <= 0:
        parser.error("--sim-dt must be greater than zero")
    if args.min_green_steps < 0:
        parser.error("--min-green-steps cannot be negative")
    if args.threads < 1:
        parser.error("--threads must be at least 1")
    if args.render_every < 0:
        parser.error("--render-every cannot be negative")
    if args.arrival_rate < 0 or args.departure_rate < 0:
        parser.error("Mock arrival/departure rates cannot be negative")
    if args.mode == "phase_duration":
        print("Note: phase-duration actions parsed but only phase component used")


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(parser, args)
    
    if args.smoke_test:
        run_smoke_test()
        return 0
    if not args.training_env:
        parser.print_help()
        print("\nHint: add --training-env or --smoke-test.")
        return 0
    
    try:
        results = run_training(args)
        if args.output:
            save_results(results, args.output)
    except (ImportError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())