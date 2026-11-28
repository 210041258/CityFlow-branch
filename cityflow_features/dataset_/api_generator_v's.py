#!/usr/bin/env python3
"""
powerful_datagram_generator_v3.py
==================================
Synthetic V2X datagram generator: natural environment + encryption + attacks + IDS + RL rewards + derived features.

Usage:
    python powerful_datagram_generator_v3.py --preset stress-test --export all --out stress_v31
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, secrets, sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

try:
    import pandas as pd
except ImportError:
    pd = None


# ============================================================
# 1) Presets
# ============================================================
PRESETS: dict[str, dict[str, Any]] = {
    "default":     {"n": 20_000,  "attack_rate": 0.05, "seed": 42,   "dt": 0.1},
    "quick":       {"n": 1_000,   "attack_rate": 0.05, "seed": 1,    "dt": 0.1},
    "stress-test": {"n": 500_000, "attack_rate": 0.47, "seed": 1337, "dt": 0.1},
    "demo":        {"n": 5_000,   "attack_rate": 0.20, "seed": 7,    "dt": 0.1},
}


# ============================================================
# 2) Natural Environment
# ============================================================
NATURAL_CONDITIONS: dict[str, dict[str, Any]] = {
    "N-clear":    {"snr": 20.0, "rain": 0.0,  "vis": 10000, "temp": 20},
    "N-rain":     {"snr": 12.0, "rain": 12.0, "vis": 2000,  "temp": 15},
    "N-snow":     {"snr":  8.0, "rain":  5.0, "vis": 500,   "temp": -2},
    "N-fog":      {"snr": 10.0, "rain":  0.0, "vis": 200,   "temp":  8},
    "N-accident": {"snr": 10.0, "rain":  0.0, "vis": 5000,  "temp": 18},
}

FADING_MODELS = ["Rician", "Rayleigh", "Nakagami"]


# ============================================================
# 3) V2X Messages + Encryption + Protocols
# ============================================================
MESSAGE_TYPES: dict[str, dict[str, Any]] = {
    "BSM":  {"priority": 1, "base_bytes": 39,  "crypto": True},
    "CAM":  {"priority": 1, "base_bytes": 50,  "crypto": True},
    "DENM": {"priority": 1, "base_bytes": 80,  "crypto": True},
    "SPaT": {"priority": 2, "base_bytes": 130, "crypto": True},
    "MAP":  {"priority": 2, "base_bytes": 500, "crypto": True},
    "TIM":  {"priority": 3, "base_bytes": 250, "crypto": True},
}

# (name, key_bits, quantum_resistant, flops_per_byte)
ENCRYPTION_METHODS = [
    ("ECC-P256-ECDSA", 256, False, 16000.0),
    ("AES-128-GCM",    128, False,  1000.0),
    ("AES-256-GCM",    256, False,  2000.0),
    (None,             128, False,     0.0),   # no encryption (20% of cases)
]

PROTOCOLS = ["DSRC-802.11p", "LTE-V2X", "C-V2X-PC5", "5G-NR-V2X"]


# ============================================================
# 4) Attack Table
# ============================================================
ATTACK_TYPES: dict[str, dict[str, Any]] = {
    "wormhole":     {"severity": 5, "target": "combined",     "burst": (5, 20)},
    "replay_burst": {"severity": 4, "target": "nonce_replay", "burst": (4, 12)},
    "sybil_flood":  {"severity": 5, "target": "rate_anomaly", "burst": (8, 25)},
    "jamming":      {"severity": 5, "target": "weak_signal",  "burst": (6, 20)},
    "dos":          {"severity": 5, "target": "rate_anomaly", "burst": (3, 15)},
    "tamper":       {"severity": 5, "target": "combined",     "burst": (5, 20)},
    "blackhole":    {"severity": 5, "target": "combined",     "burst": (5, 18)},
    "sybil":        {"severity": 4, "target": "rate_anomaly", "burst": (4, 15)},
    "flood_syn":    {"severity": 4, "target": "weak_signal",  "burst": (5, 18)},
    "mitm":         {"severity": 5, "target": "combined",     "burst": (6, 22)},
    "grayhole":     {"severity": 4, "target": "combined",     "burst": (5, 20)},
    "slow_loris":   {"severity": 2, "target": "weak_signal",  "burst": (4, 16)},
}


# ============================================================
# 4b) DQN Traffic Signal Control with Multi-threaded Physics
# ============================================================
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import deque
import random as pyrandom

@dataclass
class DQNConfig:
    """Configuration for DQN traffic controller."""
    state_dim: int = 12
    action_dim: int = 2  # 0: hold, 1: switch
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
    """Simple DQN network using numpy (no PyTorch dependency)."""
    
    def __init__(self, config: DQNConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng
        
        # Initialize weights with Xavier/Glorot initialization
        self.W1 = rng.normal(0, np.sqrt(2.0 / config.state_dim), (config.state_dim, config.hidden_dim))
        self.b1 = np.zeros(config.hidden_dim)
        self.W2 = rng.normal(0, np.sqrt(2.0 / config.hidden_dim), (config.hidden_dim, config.hidden_dim))
        self.b2 = np.zeros(config.hidden_dim)
        self.W3 = rng.normal(0, np.sqrt(2.0 / config.hidden_dim), (config.hidden_dim, config.action_dim))
        self.b3 = np.zeros(config.action_dim)
        
        # Target network weights
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()
    
    def _relu(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)
    
    def forward(self, state: np.ndarray, use_target: bool = False) -> np.ndarray:
        """Forward pass through network."""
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
        q_values = h2 @ W3 + b3
        return q_values
    
    def update_target(self):
        """Copy weights to target network."""
        self.target_W1 = self.W1.copy()
        self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy()
        self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy()
        self.target_b3 = self.b3.copy()
    
    def train_step(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                   next_states: np.ndarray, dones: np.ndarray) -> float:
        """Single training step using batch."""
        batch_size = len(states)
        
        # Current Q values
        q_values = np.array([self.forward(s) for s in states])
        current_q = q_values[np.arange(batch_size), actions]
        
        # Target Q values
        next_q_values = np.array([self.forward(s, use_target=True) for s in next_states])
        max_next_q = np.max(next_q_values, axis=1)
        target_q = rewards + self.config.gamma * max_next_q * (1 - dones)
        
        # Compute gradients (simplified - using MSE loss)
        loss = np.mean((current_q - target_q) ** 2)
        
        # Backpropagation (simplified gradient descent)
        # This is a minimal implementation; in practice use PyTorch/TensorFlow
        grad_output = 2 * (current_q - target_q) / batch_size
        
        # Update weights (simplified - only output layer for stability)
        for i in range(batch_size):
            a = actions[i]
            self.W3[:, a] -= self.config.learning_rate * grad_output[i] * self._get_hidden(states[i])[-1]
            self.b3[a] -= self.config.learning_rate * grad_output[i]
        
        return float(loss)
    
    def _get_hidden(self, state: np.ndarray) -> tuple:
        """Get hidden layer activations."""
        h1 = self._relu(state @ self.W1 + self.b1)
        h2 = self._relu(h1 @ self.W2 + self.b2)
        return h1, h2


class ReplayBuffer:
    """Experience replay buffer."""
    
    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)
    
    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))
    
    def sample(self, batch_size: int, rng: np.random.Generator):
        indices = rng.choice(len(self.buffer), batch_size, replace=False)
        batch = [self.buffer[i] for i in indices]
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))
    
    def __len__(self):
        return len(self.buffer)


class DQNController:
    """DQN-based traffic signal controller with multi-threaded physics."""
    
    def __init__(self, config: DQNConfig, num_intersections: int, rng: np.random.Generator):
        self.config = config
        self.num_intersections = num_intersections
        self.rng = rng
        
        # One network per intersection (or shared)
        self.networks = [DQNNetwork(config, rng) for _ in range(num_intersections)]
        self.buffers = [ReplayBuffer(config.buffer_size) for _ in range(num_intersections)]
        
        # Thread pool for physics computations
        self.executor = ThreadPoolExecutor(max_workers=config.num_threads)
        
        # State tracking
        self.step_count = 0
        self.epsilon = config.epsilon
        self.last_phases = [0] * num_intersections
        self.time_since_switch = [0] * num_intersections
        self.min_green_time = 3
        
        # Physics constants (shared)
        self.SWITCHED_SERVICE = 10.0
        self.HELD_SERVICE = 2.0
        self.LATENCY_PENALTY_PER_MS = 0.08
        self.LATENCY_PENALTY_FLOOR = 0.6
        self.max_queue = 100.0
        
        # Reward constants
        self.R_BASE = 10.0
        self.R_QUEUE = 0.5
        self.R_SPILL = 5.0
        self.R_INVALID = 50.0
        self.R_SWITCH = 0.5
        self.R_VARIANCE = 0.02
    
    def _extract_state(self, queues: list[float], arrivals: list[float],
                       latency_ms: float, channel_load: float,
                       attack_injected: bool, step: int) -> np.ndarray:
        """Extract state vector for DQN."""
        total_queue = sum(queues)
        avg_queue = total_queue / self.num_intersections
        queue_var = float(np.var(queues))
        max_queue = max(queues)
        
        # Normalize features
        state = np.array([
            avg_queue / 100.0,
            max_queue / 100.0,
            queue_var / 100.0,
            sum(arrivals) / 100.0,
            latency_ms / 50.0,
            channel_load,
            1.0 if attack_injected else 0.0,
            self.time_since_switch[0] / 20.0,  # representative
            self.last_phases[0],
            np.sin(step / 10.0),
            np.cos(step / 10.0),
            step / 1000.0,
        ], dtype=np.float32)
        
        return state
    
    def _compute_physics_batch(self, intersections_data: list[tuple]) -> list[tuple]:
        """Compute physics for multiple intersections in parallel.
        
        Args:
            intersections_data: List of (i, queue, arrival, capacity, latency, action)
        
        Returns:
            List of (i, next_queue, spilled)
        """
        futures = []
        for data in intersections_data:
            futures.append(self.executor.submit(self._compute_single_intersection, *data))
        
        results = []
        for future in as_completed(futures):
            results.append(future.result())
        return results
    
    def _compute_single_intersection(self, i: int, queue: float, arrival: float,
                                      capacity: float, latency_ms: float,
                                      action: int) -> tuple:
        """Compute physics for single intersection."""
        latency_penalty = max(
            self.LATENCY_PENALTY_FLOOR,
            1.0 - latency_ms * self.LATENCY_PENALTY_PER_MS
        )
        service_mult = self.SWITCHED_SERVICE if action == 1 else self.HELD_SERVICE
        service = service_mult * capacity * latency_penalty
        next_q = queue + arrival - service
        
        spilled = 0.0
        if next_q > self.max_queue:
            spilled = next_q - self.max_queue
            next_q = self.max_queue
        elif next_q < 0.0:
            next_q = 0.0
        
        return (i, next_q, spilled)
    
    def select_actions(self, states: list[np.ndarray]) -> list[int]:
        """Select actions using epsilon-greedy."""
        actions = []
        for i, state in enumerate(states):
            if self.rng.random() < self.epsilon:
                # Random action (respecting min green time)
                if self.time_since_switch[i] >= self.min_green_time:
                    action = self.rng.integers(0, 2)
                else:
                    action = 0
            else:
                q_vals = self.networks[i].forward(state)
                action = int(np.argmax(q_vals))
                # Respect min green time
                if action == 1 and self.time_since_switch[i] < self.min_green_time:
                    action = 0
            actions.append(action)
        return actions
    
    def update(self, queues: list[float], arrivals: list[float],
               capacity: float, latency_ms: float, channel_load: float,
               attack_injected: bool, valid: bool, step: int) -> dict:
        """Update all intersections with DQN control."""
        # Extract states
        states = [self._extract_state(queues, arrivals, latency_ms, channel_load, attack_injected, step)
                  for _ in range(self.num_intersections)]
        
        # Select actions
        actions = self.select_actions(states)
        
        # Compute physics in parallel
        intersections_data = [
            (i, queues[i], arrivals[i], capacity, latency_ms, actions[i])
            for i in range(self.num_intersections)
        ]
        physics_results = self._compute_physics_batch(intersections_data)
        
        # Process results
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
        
        # Compute reward
        n = max(1, self.num_intersections)
        avg_q = sum(next_queues) / n
        var = sum((q - avg_q) ** 2 for q in next_queues) / n
        
        reward = (
            self.R_BASE
            - avg_q * self.R_QUEUE
            - total_spilled * self.R_SPILL
            - (0.0 if valid else self.R_INVALID)
            + switches * self.R_SWITCH
            - var * self.R_VARIANCE
        )
        
        # Store experiences and train
        next_states = [self._extract_state(next_queues, arrivals, latency_ms, channel_load, attack_injected, step + 1)
                       for _ in range(self.num_intersections)]
        
        for i in range(self.num_intersections):
            self.buffers[i].push(states[i], actions[i], reward, next_states[i], False)
            
            # Train if enough samples
            if len(self.buffers[i]) >= self.config.batch_size:
                batch = self.buffers[i].sample(self.config.batch_size, self.rng)
                self.networks[i].train_step(*batch)
        
        # Update target networks periodically
        self.step_count += 1
        if self.step_count % self.config.target_update_freq == 0:
            for net in self.networks:
                net.update_target()
        
        # Decay epsilon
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
        """Shutdown thread pool."""
        self.executor.shutdown(wait=True)


def _hex(n: int) -> str:
    return secrets.token_hex(n)


# ============================================================
# 5) Temporal State Management (Time-Holding)
# ============================================================
@dataclass
class TemporalState:
    """Manages time-holding state for realistic temporal correlations."""
    # Attack state
    in_attack: bool = False
    attack_type: str = "none"
    attack_campaign_id: int = -1
    attack_step_in_campaign: int = 0
    attack_start_step: int = 0
    attack_end_step: Optional[int] = None
    consecutive_attack_steps: int = 0
    
    # Validity streaks
    consecutive_valid: int = 0
    consecutive_invalid: int = 0
    longest_valid_streak: int = 0
    longest_invalid_streak: int = 0
    
    # Last event steps
    last_attack_step: Optional[int] = None
    last_ids_step: Optional[int] = None
    last_invalid_step: Optional[int] = None
    last_switch_step: int = 0
    last_rotation_step: int = 0
    
    # Sequence tracking
    expected_seq: int = 1
    last_seq: int = 0
    last_seq_gap: int = 0
    max_seq_gap: int = 0
    cum_seq_gap: int = 0
    
    # Counters
    cum_attacks: int = 0
    cum_invalid: int = 0
    cum_alerts: int = 0
    attack_backoff_count: int = 0
    
    # Crypto health rolling window
    crypto_health_hist: list[float] = field(default_factory=list)
    
    # EWMA
    ewma_attack_recency: float = 0.0
    ewma_invalid_recency: float = 0.0
    ewma_interarrival: float = 0.0
    ewma_rotation: float = 0.0
    
    # Nonce tracking
    seen_nonces: set[str] = field(default_factory=set)
    nonce_window_idx: int = 0
    session_idx: int = 0
    key_rotation_idx: int = 0
    crypto_idx: int = 0
    
    # Cascade
    cascade_active: bool = False
    cascade_steps: int = 0
    
    def update_on_step(self, step: int, attack_injected: bool, atype: str, cid: int, atk_step: int,
                       valid: bool, ids_alert: int, switches: int, sig_valid: bool,
                       nonce_reuse: bool, seq_gap_detected: bool, ecc_ok: bool) -> None:
        """Update all temporal state for a new step."""
        # Attack state
        if attack_injected:
            if not self.in_attack:
                self.in_attack = True
                self.attack_type = atype
                self.attack_campaign_id = cid
                self.attack_start_step = step
                self.attack_end_step = None
            self.consecutive_attack_steps += 1
            self.cum_attacks += 1
            
            if self.last_attack_step is not None:
                dt_att = step - self.last_attack_step
                self.ewma_interarrival = 0.9 * self.ewma_interarrival + 0.1 * dt_att
            self.last_attack_step = step
            self.attack_end_step = None
        else:
            self.consecutive_attack_steps = 0
            if self.in_attack:
                self.in_attack = False
                self.attack_end_step = step
                self.attack_type = "none"
                self.attack_campaign_id = -1
        
        self.attack_step_in_campaign = atk_step if attack_injected else 0
        
        # Validity streaks
        if valid:
            self.consecutive_valid += 1
            self.consecutive_invalid = 0
            self.longest_valid_streak = max(self.longest_valid_streak, self.consecutive_valid)
        else:
            self.cum_invalid += 1
            self.consecutive_invalid += 1
            self.consecutive_valid = 0
            self.longest_invalid_streak = max(self.longest_invalid_streak, self.consecutive_invalid)
            self.last_invalid_step = step
        
        # IDS
        if ids_alert:
            self.cum_alerts += 1
            self.last_ids_step = step
            if self.rng.random() < 0.5:
                self.attack_backoff_count += 1
        
        # Switches
        if switches:
            self.last_switch_step = step
        
        # Sequence
        if seq_gap_detected:
            self.cum_seq_gap += self.last_seq_gap
            self.max_seq_gap = max(self.max_seq_gap, self.last_seq_gap)
        
        # Crypto health (rolling 10)
        self.crypto_health_hist.append(1.0 if valid else 0.0)
        if len(self.crypto_health_hist) > 10:
            self.crypto_health_hist.pop(0)
        
        # EWMA updates
        if self.last_attack_step is not None:
            self.ewma_attack_recency = 0.9 * self.ewma_attack_recency + 0.1 * (step - self.last_attack_step)
        if self.last_invalid_step is not None:
            self.ewma_invalid_recency = 0.9 * self.ewma_invalid_recency + 0.1 * (step - self.last_invalid_step)
        self.ewma_rotation = round(0.9 * self.ewma_rotation + 0.1 * 100, 2)
        
        # Key rotation
        if step - self.last_rotation_step >= 100:
            self.key_rotation_idx += 1
            self.last_rotation_step = step
        
        # Nonce window
        if step % 10 == 0:
            self.nonce_window_idx += 1
        if step % 50 == 0:
            self.session_idx += 1
        
        # Cascade
        if (not valid) and ids_alert:
            self.cascade_active = True
            self.cascade_steps += 1
        elif self.cascade_active and self.rng.random() < 0.3:
            self.cascade_active = False
            self.cascade_steps = 0
    
    @property
    def rng(self) -> Any:
        # Will be set by generator
        return getattr(self, '_rng', None)
    
    @rng.setter
    def rng(self, value: Any) -> None:
        self._rng = value
    
    def crypto_health(self) -> float:
        if not self.crypto_health_hist:
            return 0.5
        return round(float(np.mean(self.crypto_health_hist)), 4)
    
    def time_since_last_attack(self, step: int) -> int:
        return step - self.last_attack_step if self.last_attack_step is not None else 0
    
    def time_since_last_ids(self, step: int) -> int:
        return step - self.last_ids_step if self.last_ids_step is not None else step
    
    def time_since_last_invalid(self, step: int) -> int:
        return step - self.last_invalid_step if self.last_invalid_step is not None else 0
    
    def time_since_attack_end(self, step: int) -> int:
        return step - self.attack_end_step if self.attack_end_step is not None else 0


# ============================================================
# 6) Main Generator
# ============================================================
class DatagramGenerator:
    def __init__(self, n: int, attack_rate: float, seed: int = 42, dt: float = 0.1,
                 log_interval: int = 25000, stream: bool = False,
                 use_dqn: bool = False, dqn_threads: int = 4):
        self.n = n
        self.attack_rate = attack_rate
        self.dt = dt
        self.log_interval = log_interval
        self.stream = stream
        self.use_dqn = use_dqn
        
        self.rng = __import__("random").Random(seed)
        self.np_rng = np.random.default_rng(seed)
        
        # Campaign planning
        self.campaigns = self._plan_campaigns()
        
        # Temporal state
        self.state = TemporalState()
        self.state.rng = self.rng
        
        # Queues (persistent across steps)
        self.total_queue_base = 450.0
        self.num_intersections = 30
        
        # DQN Controller
        self.dqn_controller = None
        if use_dqn:
            dqn_config = DQNConfig(
                num_threads=dqn_threads,
                state_dim=12,
                action_dim=2,
                hidden_dim=64,
                learning_rate=1e-3,
                gamma=0.95,
                epsilon=0.1,
                epsilon_decay=0.995,
                epsilon_min=0.01,
                buffer_size=10000,
                batch_size=32,
                target_update_freq=100,
            )
            self.dqn_controller = DQNController(dqn_config, self.num_intersections, self.np_rng)
        
        # Progress tracking
        self._rows_generated = 0
    
    def _plan_campaigns(self) -> list[tuple[int, int, str, int]]:
        plan = []
        step = 1
        cid = 0
        while step <= self.n:
            if self.rng.random() < self.attack_rate:
                atype = self.rng.choice(list(ATTACK_TYPES.keys()))
                lo, hi = ATTACK_TYPES[atype]["burst"]
                length = self.rng.randint(lo, hi)
                end = min(self.n, step + length - 1)
                plan.append((step, end, atype, cid))
                cid += 1
                step = end + 1
            else:
                step += 1
        return plan
    
    def _campaign_at(self, step: int) -> tuple[bool, str, int, int]:
        for (s, e, atype, cid) in self.campaigns:
            if s <= step <= e:
                return True, atype, cid, step - s
        return False, "none", -1, 0
    
    def _pick_crypto(self, force_secure: bool):
        if not force_secure and self.rng.random() < 0.20:
            return ENCRYPTION_METHODS[3]  # no encryption
        return self.rng.choice(ENCRYPTION_METHODS[:3])
    
    @staticmethod
    def _reward(valid: bool, alert: bool, throughput: float,
                queue: float, spill: int,
                safety: float, efficiency: float) -> float:
        r = 0.0
        r += 2.0 if valid else -2.0
        r += -1.0 if alert else 0.0
        r += 0.02 * throughput
        r += -0.01 * queue
        r += -5.0 * spill
        r += safety + efficiency
        return round(r, 3)
    
    def _compute_queues(self, step: int, attack_injected: bool) -> tuple[list[float], float, float, float]:
        """Compute queue state with temporal persistence."""
        # Base queue with sinusoidal pattern + attack impact
        total_queue = max(
            0.0,
            self.total_queue_base
            + 40 * math.sin(step / 10)
            + 30 * (1 if attack_injected else 0)
            + self.rng.uniform(-10, 10)
        )
        
        # Distribute across intersections with some persistence
        queues = []
        for i in range(self.num_intersections):
            base = total_queue / self.num_intersections
            # Add some intersection-specific variation
            variation = self.rng.uniform(-5, 5)
            q = max(0.0, round(base + variation, 2))
            queues.append(q)
        
        queue_var = round(float(np.var(queues)), 3)
        spill = max(0.0, total_queue - 500.0)  # spill if over capacity
        
        return queues, round(total_queue, 2), spill, queue_var
    
    def _compute_throughput(self, attack_injected: bool) -> float:
        base = 60 + 20 * self.rng.random()
        penalty = 50 * 0.5 * (1 if attack_injected else 0)
        return round(base - penalty, 2)
    
    def generate(self) -> Iterator[dict[str, Any]]:
        """Generate datagrams as a streaming iterator."""
        for i in range(1, self.n + 1):
            step = i
            t = round(i * self.dt, 3)
            
            # Campaign
            in_camp, atype, cid, atk_step = self._campaign_at(step)
            attack_injected = in_camp
            
            # Natural environment
            natural = self.rng.choice(list(NATURAL_CONDITIONS.keys()))
            nc = NATURAL_CONDITIONS[natural]
            snr_db = round(nc["snr"] + self.rng.gauss(0, 2), 3)
            sinr_db = round(snr_db - self.rng.uniform(0, 5), 3)
            
            if attack_injected:
                if atype in ("jamming", "wormhole"):
                    sinr_db -= self.rng.uniform(3, 12)
                    snr_db  -= self.rng.uniform(3, 12)
                elif atype == "tamper":
                    sinr_db -= self.rng.uniform(0, 3)
                elif atype == "mitm":
                    sinr_db -= self.rng.uniform(1, 5)
            
            snr_db, sinr_db = round(snr_db, 3), round(sinr_db, 3)
            
            # Message
            mtype = self.rng.choice(list(MESSAGE_TYPES.keys()))
            m = MESSAGE_TYPES[mtype]
            priority = m["priority"]
            payload = m["base_bytes"] + self.rng.randint(-10, 10)
            
            # Encryption
            enc_name, key_bits, qr, flops_per_byte = self._pick_crypto(
                force_secure=not attack_injected
            )
            self.state.crypto_idx += 1
            
            # Nonce
            reuse_nonce = (
                attack_injected
                and atype == "replay_burst"
                and self.state.seen_nonces
                and self.rng.random() < 0.7
            )
            if reuse_nonce:
                nonce = self.rng.choice(list(self.state.seen_nonces))
            else:
                nonce = _hex(6)
            
            nonce_reuse = nonce in self.state.seen_nonces
            self.state.seen_nonces.add(nonce)
            
            # Sequence
            seq = self.state.expected_seq
            if attack_injected and atype in ("replay_burst", "wormhole") \
                    and self.rng.random() < 0.5:
                seq += self.rng.randint(1, 5)
            
            gap_mag = 0
            if i > 1:
                gap_mag = max(0, abs(seq - self.state.last_seq) - 1)
            
            seq_gap_detected = gap_mag > 0
            if seq_gap_detected:
                self.state.last_seq_gap = gap_mag
            
            self.state.last_seq = seq
            self.state.expected_seq = seq + 1
            
            # Signature
            sig_valid = True
            sig_fail_reason = "none"
            if attack_injected and atype in ("tamper", "wormhole", "blackhole", "mitm", "grayhole") \
                    and self.rng.random() < 0.9:
                sig_valid = False
                sig_fail_reason = "tampered"
            sig_hmac = _hex(8)
            
            # Crypto latency
            if enc_name:
                base = flops_per_byte * payload
                crypto_lat = round((base / 1e6) * self.rng.uniform(0.5, 1.5), 4)
                if attack_injected and atype == "dos":
                    crypto_lat *= 3
            else:
                crypto_lat = 0.0
# Channel
            sinr_lin = 10 ** (sinr_db / 10)
            packet_err = 1.0 / (1.0 + sinr_lin) if sinr_lin > 0 else 1.0
            
            packet_err = round(
                min(0.999, max(0.0, packet_err + self.rng.uniform(-0.05, 0.05))), 6
            )
            
            ecc_strength = self.rng.choice([1, 2])
            ecc_ok = self.rng.random() > packet_err
            
            retrans = 0
            if not ecc_ok and packet_err > 0.5:
                retrans = self.rng.randint(1, 3)
            
            residual_ber = round(
                packet_err * (0.5 ** ecc_strength) if ecc_ok else packet_err, 6
            )
            
            # Validity
            valid = (
                sig_valid
                and ecc_ok
                and not nonce_reuse
                and not (attack_injected and atype in ("jamming", "dos"))
            )
            if attack_injected and atype in (
                "wormhole", "blackhole", "tamper",
                "mitm", "grayhole", "replay_burst",
            ) and self.rng.random() < 0.6:
                valid = False
            
            # IDS
            ids_alert = 0
            ids_reason = "none"
            intrusion = False
            if attack_injected:
                ids_reason = ATTACK_TYPES[atype]["target"]
                if self.rng.random() < 0.95:
                    ids_alert = 1
                    intrusion = True
            elif nonce_reuse or seq_gap_detected or not sig_valid:
                ids_alert = 1
                ids_reason = "combined"
                intrusion = True
            
            # DQN-controlled queue update
            dqn_result = {"switches": 0, "actions": [], "epsilon": 0.0}
            if self.use_dqn and self.dqn_controller:
                # Sample arrivals for this step
                arrivals = []
                for _ in range(self.num_intersections):
                    wave = 1.0 + 0.3 * math.sin(step / 50)
                    base = 2.5 * 1.0 * wave  # nat.demand_multiplier = 1.0 for base
                    arrivals.append(max(0.5, self.rng.gauss(base, 0.8)))
                
                dqn_result = self.dqn_controller.update(
                    queues=self.state.current_queues if hasattr(self.state, 'current_queues') else [15.0] * self.num_intersections,
                    arrivals=arrivals,
                    capacity=1.0,  # nat.capacity
                    latency_ms=crypto_lat,
                    channel_load=chan_load if 'chan_load' in locals() else 0.2,
                    attack_injected=attack_injected,
                    valid=valid,
                    step=step
                )
                queues = dqn_result["next_queues"]
                total_queue = sum(queues)
                spill = dqn_result["total_spilled"]
                switches = dqn_result["switches"]
                phases = self.dqn_controller.last_phases
            else:
                # Original queue computation
                queues, total_queue, spill, queue_var = self._compute_queues(step, attack_injected)
                phases = [0] * self.num_intersections
                switches = self.rng.randint(1, 5) if attack_injected else 0
            
            # Compute queue variance
            queue_var = round(float(np.var(queues)), 3)
            
            # Throughput
            throughput = self._compute_throughput(attack_injected)
            avg_speed = round(45 + self.rng.uniform(-3, 3), 2)
            
            chan_load = round(
                min(1.0, 0.2 + 0.5 * (1 if attack_injected else 0)
                    + self.rng.uniform(-0.05, 0.05)), 4
            )
            
            # Action
            if self.use_dqn and dqn_result.get("actions"):
                action_list = [int(a) for a in dqn_result["actions"]]
                action = json.dumps(action_list)
            else:
                action = "[0] * 30" if not ids_alert else "[1] + [0] * 29"
            
            # Data quality flags
            dq_flags = 0
            if nonce_reuse:         dq_flags |= 1
            if seq_gap_detected:    dq_flags |= 2
            if not sig_valid:       dq_flags |= 4
            if not ecc_ok:          dq_flags |= 8
            
            # Reward components
            reward_safety = round(
                0.1 * (1 if valid else -1) + 0.05 * (1 if ids_alert else 0), 4
            )
            reward_efficiency = round(
                0.001 * throughput - 0.0001 * total_queue, 4
            )
            reward = self._reward(
                valid, ids_alert, throughput, total_queue, spill,
                reward_safety, reward_efficiency
            )
            
            # Update temporal state
            self.state.update_on_step(
                step=step,
                attack_injected=attack_injected,
                atype=atype,
                cid=cid,
                atk_step=atk_step,
                valid=valid,
                ids_alert=ids_alert,
                switches=switches,
                sig_valid=sig_valid,
                nonce_reuse=nonce_reuse,
                seq_gap_detected=seq_gap_detected,
                ecc_ok=ecc_ok
            )
            
            # Ratios
            lat_ratio   = round(crypto_lat / 50.0, 6)
            q_cap_ratio = round(total_queue / 500.0, 6)
            defense_r   = round(
                1.0 if (valid and ids_alert) else 0.5 if valid else 0.0, 3
            )
            thr_ratio   = round(throughput / 100.0, 4)
            coding_gain = round(max(0.0, 1.0 - residual_ber), 4)
            key_fresh   = round(1.0 - (step - self.state.last_rotation_step) / 100.0, 4)
            
            # Segments
            def seg_lat(v):   return 0 if v < 0.10 else 1 if v < 0.30 else 2 if v < 0.60 else 3
            def seg_cong(v):  return 0 if v < 0.25 else 1 if v < 0.50 else 2 if v < 0.75 else 3
            def seg_phase(s): return 0 if s < 30 else 1 if s < 60 else 2 if s < 120 else 3
            def seg_sinr(v):  return 0 if v < 0 else 1 if v < 5 else 2 if v < 10 else 3
            
            # Bits / Risks
            perm_bits = max(1, int(math.log2(self.state.cum_attacks + 1))) * 4
            comb_bits = max(1, int(math.log2(len(ATTACK_TYPES) + 1))) * 2
            msg_bits  = max(1, int(math.log2(len(MESSAGE_TYPES) + 1))) * 2
            nonce_birthday = (len(self.state.seen_nonces) ** 2) / (2 ** 48)
            nonce_birthday_risk = round(min(1.0, nonce_birthday), 6)
            key_epoch_factor = round((step - self.state.last_rotation_step) / 100.0, 4)
            nonce_sat = round(len(self.state.seen_nonces) / 10_000.0, 4)
            
            # Build row
            row = {
                "Datagram_Index": i,
                "Step": step,
                "Sim_Time_s": t,
                "Natural_Condition": natural,
                "SNR_dB": snr_db,
                "SINR_dB": sinr_db,
                "Rain_Rate_mm_h": nc["rain"],
                "Visibility_m": nc["vis"],
                "Temperature_C": nc["temp"],
                "Fading_Model": self.rng.choice(FADING_MODELS),
                "Doppler_Hz": round(abs(self.rng.gauss(0, 300)) + 50, 2),
                "Shadowing_dB": round(self.rng.gauss(0, 3), 3),
                "Doppler_Coherence": round(self.rng.uniform(0.60, 0.95), 4),
                "Message_Type": mtype,
                "Message_Priority": priority,
                "Payload_Bytes": payload,
                "Encryption_Method": enc_name,
                "Key_Bits": key_bits,
                "Quantum_Resistant": int(qr),
                "Crypto_Latency_MS": crypto_lat,
                "Crypto_Flops": flops_per_byte,
                "Crypto_Index": self.state.crypto_idx,
                "Key_Rotation_Index": self.state.key_rotation_idx,
                "Nonce_Window_Index": self.state.nonce_window_idx,
                "Session_Index": self.state.session_idx,
                "Sequence_Number": seq,
                "Signature_Failure_Reason": sig_fail_reason,
                "Nonce_Reuse_Detected": nonce_reuse,
                "Sequence_Gap_Detected": seq_gap_detected,
                "Nonce": nonce,
                "Signature_HMAC": sig_hmac,
                "Signature_Valid": sig_valid,
                "Attack_Index": i if attack_injected else 0,
                "Attack_Campaign_ID": cid,
                "Attack_Type": atype,
                "Attack_Target_RSU": self.rng.randint(-1, 30) if attack_injected else -1,
                "Attack_Step_In_Campaign": atk_step,
                "Attack_Escalation_Level": round(min(1.0, atk_step / 20.0), 3),
                "Attack_Injected": attack_injected,
                "Attack_Severity": ATTACK_TYPES[atype]["severity"] if attack_injected else 0,
                "IDS_Alert_Level": ids_alert,
                "IDS_Reason": ids_reason,
                "Intrusion_Detected": intrusion,
                "Protocol": self.rng.choice(PROTOCOLS),
                "RSU_ID": self.rng.randint(0, 30),
                "Channel_Load": chan_load,
                "Packet_Error_Prob": packet_err,
                "Retransmissions": retrans,
                "ECC_Strength": ecc_strength,
                "ECC_Success": ecc_ok,
                "Residual_BER": residual_ber,
                "Action_Taken": action,
                "Switches": switches,
                "Queues_Per_Intersection": json.dumps(queues),
                "Phases_Per_Intersection": json.dumps(phases),
                "Total_Queue": total_queue,
                "Queue_Variance": queue_var,
                "Spilled_Vehicles": spill,
                "Vehicle_Throughput": throughput,
                "Avg_Speed_kmh": avg_speed,
                "Reward": reward,
                "Reward_Safety": reward_safety,
                "Reward_Efficiency": reward_efficiency,
                "Datagram_Valid": valid,
                "Data_Quality_Flags": dq_flags,
                "Sustained_Valid_Streak": self.state.consecutive_valid,
                "Crypto_Health_Rolling_10": self.state.crypto_health(),
                "Attack_Backoff_Count": self.state.attack_backoff_count,
                "Permutation_Complexity_bits": perm_bits,
                "Attack_Combination_bits": comb_bits,
                "Message_Permutation_bits": msg_bits,
                "Nonce_Birthday_Risk": nonce_birthday_risk,
                "Key_Epoch_Factor": key_epoch_factor,
                "Nonce_Cache_Saturation": nonce_sat,
                "SINR_Linear_Ratio": round(10 ** (sinr_db / 10), 6),
                "Latency_Ratio": lat_ratio,
                "Queue_Capacity_Ratio": q_cap_ratio,
                "Attack_Defense_Ratio": defense_r,
                "Throughput_Arrival_Ratio": thr_ratio,
                "Coding_Gain_Ratio": coding_gain,
                "Key_Freshness_Ratio": key_fresh,
                "Latency_Segment": seg_lat(lat_ratio),
                "Congestion_Segment": seg_cong(q_cap_ratio),
                "Attack_Phase_Segment": seg_phase(atk_step),
                "SINR_Segment": seg_sinr(sinr_db),
                "Steps_Since_Last_Attack": self.state.time_since_last_attack(step),
                "Steps_Since_Last_IDS_Alert": self.state.time_since_last_ids(step),
                "Steps_Since_Last_Switch": step - self.state.last_switch_step if switches else 0,
                "Steps_Since_Key_Rotation": step - self.state.last_rotation_step,
                "Consecutive_Invalid_Streak": self.state.consecutive_invalid,
                "Last_Sequence_Gap_Magnitude": self.state.last_seq_gap,
                "Failure_Cascade_Active": self.state.cascade_active,
                "Consecutive_Valid_Streak": self.state.consecutive_valid,
                "Consecutive_Attack_Streak": self.state.consecutive_attack_steps,
                "Longest_Invalid_Streak": self.state.longest_invalid_streak,
                "Longest_Valid_Streak": self.state.longest_valid_streak,
                "Steps_Since_Attack_End": self.state.time_since_attack_end(step),
                "Steps_Since_Last_Invalid": self.state.time_since_last_invalid(step),
                "Cumulative_Attack_Count": self.state.cum_attacks,
                "Cumulative_Invalid_Count": self.state.cum_invalid,
                "Cumulative_Alert_Count": self.state.cum_alerts,
                "Cumulative_Seq_Gap_Magnitude": self.state.cum_seq_gap,
                "Max_Sequence_Gap_Magnitude": self.state.max_seq_gap,
                "Attack_Density_Window": round(self.state.consecutive_attack_steps / 30.0, 4),
                "Alert_Density_Window": round(ids_alert / 30.0, 4),
                "Invalid_Density_Window": round(self.state.consecutive_invalid / 30.0, 4),
                "EWMA_Interarrival_Attacks": round(self.state.ewma_interarrival, 4),
                "EWMA_Attack_Recency": round(self.state.ewma_attack_recency, 4),
                "EWMA_Invalid_Recency": round(self.state.ewma_invalid_recency, 4),
                "EWMA_Rotation_Interval": self.state.ewma_rotation,
                "Log_Steps_Since_Attack": round(math.log1p(
                    max(0, step - self.state.last_attack_step)
                    if self.state.last_attack_step is not None else 0
                ), 4),
                "Log_Steps_Since_Invalid": round(math.log1p(
                    max(0, step - self.state.last_invalid_step)
                    if self.state.last_invalid_step is not None else 0
                ), 4),
            }
            
            # Add DQN fields if enabled
            if self.use_dqn and self.dqn_controller:
                actions_list = [int(a) for a in dqn_result.get("actions", [])]
                row.update({
                    "DQN_Epsilon": round(float(dqn_result.get("epsilon", 0.0)), 4),
                    "DQN_Switches": int(dqn_result.get("switches", 0)),
                    "DQN_Reward": round(float(dqn_result.get("reward", 0.0)), 3),
                    "DQN_Actions": json.dumps(actions_list),
                    "DQN_Total_Spilled": round(float(dqn_result.get("total_spilled", 0.0)), 2),
                })
            
            self._rows_generated += 1
            
            if self.log_interval and self._rows_generated % self.log_interval == 0:
                pct = self._rows_generated / self.n * 100.0
                print(f"  {self._rows_generated}/{self.n} ({pct:.1f}%)", flush=True)
            
            yield row
    
    def generate_list(self) -> list[dict[str, Any]]:
        """Generate all rows as a list (for backward compatibility)."""
        return list(self.generate())


# ============================================================
# 7) Summary Computation
# ============================================================
def compute_summary(rows: list[dict[str, Any]], filename: str = "") -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {"File": filename, "Valid": "0", "Dropped": "0"}
    
    valid       = sum(1 for r in rows if r["Datagram_Valid"])
    attacks     = sum(1 for r in rows if r["Attack_Injected"])
    alerts      = sum(1 for r in rows if r["IDS_Alert_Level"])
    nonce_rep   = sum(1 for r in rows if r["Nonce_Reuse_Detected"])
    seq_gaps    = sum(1 for r in rows if r["Sequence_Gap_Detected"])
    sig_fail    = sum(1 for r in rows if not r["Signature_Valid"])
    backoffs    = sum(1 for r in rows if r["Attack_Backoff_Count"])
    switches    = sum(r["Switches"] for r in rows)
    spilled     = sum(r["Spilled_Vehicles"] for r in rows)
    reward      = sum(r["Reward"] for r in rows) / n
    final_queue = rows[-1]["Total_Queue"]
    
    cascade_steps = sum(1 for r in rows if r["Failure_Cascade_Active"])
    cascade_windows, prev = 0, False
    for r in rows:
        if r["Failure_Cascade_Active"] and not prev:
            cascade_windows += 1
        prev = r["Failure_Cascade_Active"]
    
    return {
        "File": filename,
        "Valid": f"{valid} ({valid / n * 100:.1f}%)",
        "Dropped": f"{n - valid} ({(n - valid) / n * 100:.1f}%)",
        "Attacks": attacks,
        "IDS alerts": alerts,
        "Nonce replays": nonce_rep,
        "Seq gaps": seq_gaps,
        "Sig failures": sig_fail,
        "Backoffs": backoffs,
        "Cascade windows": f"{cascade_windows} ({cascade_steps} steps in cascade)",
        "Total switches": switches,
        "Final queue": round(final_queue, 2),
        "Avg reward": round(reward, 2),
        "Total spilled": spilled,
    }


# ============================================================
# 8) Export Functions
# ============================================================
def export_csv(rows, path: str):
    if pd is None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    else:
        pd.DataFrame(rows).to_csv(path, index=False)


def export_parquet(rows, path: str):
    if pd is None:
        print("  [skip] pandas not installed")
        return
    try:
        pd.DataFrame(rows).to_parquet(path, index=False)
    except Exception as e:
        print(f"  [skip] parquet: {e}")


def export_jsonl(rows, path: str):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_npz(rows, path: str):
    arr = np.array([
        [float(v) if isinstance(v, (int, float)) else 0.0 for v in r.values()]
        for r in rows
    ])
    np.savez_compressed(path, data=arr)


def export_schema(rows, path: str):
    schema = {k: type(v).__name__ for k, v in rows[0].items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)


def config_hash(cfg: dict) -> str:
    s = json.dumps(cfg, sort_keys=True).encode()
    return hashlib.sha256(s).hexdigest()[:16]


# ============================================================
# 9) CLI Entry Point
# ============================================================
def main():
    ap = argparse.ArgumentParser(
        description="Synthetic V2X Datagram Generator with Attacks + IDS + DQN Control"
    )
    ap.add_argument("--preset", choices=list(PRESETS), default="default")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--attack-rate", type=float, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--out", default="out")
    ap.add_argument("--export", default="all",
                    help="csv | parquet | jsonl | npz | schema | all")
    ap.add_argument("--stream", action="store_true",
                    help="Stream rows instead of holding in memory (for large datasets)")
    ap.add_argument("--log-interval", type=int, default=25000,
                    help="Progress log interval (0 to disable)")
    # DQN options
    ap.add_argument("--dqn", action="store_true",
                    help="Enable DQN-based traffic signal control")
    ap.add_argument("--dqn-threads", type=int, default=4,
                    help="Number of threads for DQN physics computation")
    args = ap.parse_args()
    
    cfg = dict(PRESETS[args.preset])
    if args.n is not None:            cfg["n"] = args.n
    if args.attack_rate is not None:  cfg["attack_rate"] = args.attack_rate
    if args.seed is not None:         cfg["seed"] = args.seed
    
    print(f"Generating {cfg['n']} datagrams -> {args.out}.csv")
    if args.stream:
        print("  [streaming mode enabled]")
    if args.dqn:
        print(f"  [DQN control enabled with {args.dqn_threads} threads]")
    
    gen = DatagramGenerator(
        n=cfg["n"],
        attack_rate=cfg["attack_rate"],
        seed=cfg["seed"],
        dt=cfg["dt"],
        log_interval=args.log_interval,
        stream=args.stream,
        use_dqn=args.dqn,
        dqn_threads=args.dqn_threads
    )
    
    targets = (["csv", "parquet", "jsonl", "npz", "schema"]
               if args.export == "all" else args.export.split(","))
    
    if args.stream and "csv" in targets:
        # Streaming CSV export
        print("  Streaming to CSV...")
        first = True
        with open(f"{args.out}.csv", "w", newline="", encoding="utf-8") as f:
            writer = None
            for row in gen.generate():
                if first:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    writer.writeheader()
                    first = False
                writer.writerow(row)
        print(f"  CSV -> {args.out}.csv")
        
        # For other formats, we need to read back or generate again
        # For simplicity, generate a small sample for schema
        if "schema" in targets:
            sample_gen = DatagramGenerator(
                n=min(100, cfg["n"]),
                attack_rate=cfg["attack_rate"],
                seed=cfg["seed"],
                dt=cfg["dt"]
            )
            sample_rows = list(sample_gen.generate())
            export_schema(sample_rows, f"{args.out}.schema.json")
            print(f"  Schema -> {args.out}.schema.json")
        
        # Generate full for other non-csv formats if not streaming
        rows = None
        other_formats = [t for t in targets if t != "csv" and t != "schema"]
        if other_formats:
            print("  Generating full dataset for other formats...")
            rows = list(DatagramGenerator(
                n=cfg["n"],
                attack_rate=cfg["attack_rate"],
                seed=cfg["seed"],
                dt=cfg["dt"]
            ).generate())
    else:
        # Batch mode (original behavior)
        rows = gen.generate_list()
        
        if "csv"     in targets: export_csv(rows, f"{args.out}.csv")
        if "parquet" in targets: export_parquet(rows, f"{args.out}.parquet")
        if "jsonl"   in targets: export_jsonl(rows, f"{args.out}.jsonl")
        if "npz"     in targets: export_npz(rows, f"{args.out}.npz")
        if "schema"  in targets: export_schema(rows, f"{args.out}.schema.json")
    
    # Summary (need rows for this)
    if rows is None:
        # Re-generate for summary if we streamed
        rows = list(DatagramGenerator(
            n=cfg["n"],
            attack_rate=cfg["attack_rate"],
            seed=cfg["seed"],
            dt=cfg["dt"]
        ).generate())
    
    summary = compute_summary(rows, filename=f"{args.out}.csv")
    summary["Config hash"] = config_hash(cfg)
    
    print("\n" + "=" * 60)
    for k, v in summary.items():
        print(f"  {k:18s} {v}")
    print("=" * 60)
    
    meta_path = f"{args.out}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Metadata -> {meta_path}")


if __name__ == "__main__":
    main()