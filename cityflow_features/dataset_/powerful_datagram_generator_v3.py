
from __future__ import annotations

import argparse
import bisect
import csv
import hashlib
import json
import math
import os
import secrets
from collections import deque
from dataclasses import dataclass, field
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

ENCRYPTION_METHODS = [
    ("ECC-P256-ECDSA", 256, False, 16000.0),
    ("AES-128-GCM",    128, False,  1000.0),
    ("AES-256-GCM",    256, False,  2000.0),
    (None,             128, False,     0.0),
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
# 4b) DQN Traffic Signal Control (numpy, no torch dependency)
# ============================================================
@dataclass
class DQNConfig:
    """Configuration for DQN traffic controller."""
    state_dim: int = 14                     # +2: per-intersection queue & time-since-switch
    action_dim: int = 2
    hidden_dim: int = 64
    learning_rate: float = 1e-3
    gamma: float = 0.95
    epsilon: float = 0.1
    epsilon_decay: float = 0.995
    epsilon_min: float = 0.01
    buffer_size: int = 10_000
    batch_size: int = 32
    target_update_freq: int = 100
    #: Train once every N update() calls. 1 = every step (legacy behaviour).
    train_every: int = 4


class DQNNetwork:
    """Simple two-hidden-layer DQN with numpy. Only the output layer is
    trained in-place (kept small & fast on purpose -- physics dominates)."""

    def __init__(self, config: DQNConfig, rng: np.random.Generator):
        self.config = config
        self.rng = rng

        def _glorot(fan_in: int, fan_out: int) -> np.ndarray:
            return rng.normal(0, np.sqrt(2.0 / fan_in), (fan_in, fan_out))

        self.W1 = _glorot(config.state_dim,  config.hidden_dim)
        self.b1 = np.zeros(config.hidden_dim)
        self.W2 = _glorot(config.hidden_dim, config.hidden_dim)
        self.b2 = np.zeros(config.hidden_dim)
        self.W3 = _glorot(config.hidden_dim, config.action_dim)
        self.b3 = np.zeros(config.action_dim)

        self.target_W1 = self.W1.copy(); self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy(); self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy(); self.target_b3 = self.b3.copy()

    @staticmethod
    def _relu(x: np.ndarray) -> np.ndarray:
        return np.maximum(0, x)

    def _hidden(self, state: np.ndarray, use_target: bool) -> tuple[np.ndarray, np.ndarray]:
        if use_target:
            W1, b1, W2, b2 = self.target_W1, self.target_b1, self.target_W2, self.target_b2
        else:
            W1, b1, W2, b2 = self.W1, self.b1, self.W2, self.b2
        h1 = self._relu(state @ W1 + b1)
        h2 = self._relu(h1 @ W2 + b2)
        return h1, h2

    def forward(self, state: np.ndarray, use_target: bool = False) -> np.ndarray:
        _, h2 = self._hidden(state, use_target)
        if use_target:
            return h2 @ self.target_W3 + self.target_b3
        return h2 @ self.W3 + self.b3

    def forward_batch(self, states: np.ndarray, use_target: bool = False) -> np.ndarray:
        """Vectorised forward for a (B, state_dim) batch."""
        if use_target:
            W1, b1, W2, b2, W3, b3 = (self.target_W1, self.target_b1,
                                      self.target_W2, self.target_b2,
                                      self.target_W3, self.target_b3)
        else:
            W1, b1, W2, b2, W3, b3 = (self.W1, self.b1, self.W2, self.b2,
                                      self.W3, self.b3)
        h1 = self._relu(states @ W1 + b1)
        h2 = self._relu(h1 @ W2 + b2)
        return h2 @ W3 + b3

    def update_target(self) -> None:
        self.target_W1 = self.W1.copy(); self.target_b1 = self.b1.copy()
        self.target_W2 = self.W2.copy(); self.target_b2 = self.b2.copy()
        self.target_W3 = self.W3.copy(); self.target_b3 = self.b3.copy()

    def train_step(self, states: np.ndarray, actions: np.ndarray, rewards: np.ndarray,
                   next_states: np.ndarray, dones: np.ndarray) -> float:
        """Vectorised one-step TD update, output layer only."""
        batch = len(states)
        q = self.forward_batch(states)                        # (B, A)
        current_q = q[np.arange(batch), actions]              # (B,)
        next_q = self.forward_batch(next_states, use_target=True)
        target_q = rewards + self.config.gamma * next_q.max(axis=1) * (1 - dones)

        td = current_q - target_q                             # (B,)
        loss = float(np.mean(td ** 2))

        # Backprop to output layer only
        h2 = self._hidden(states, use_target=False)[1]        # (B, H)
        grad = (2.0 * td / batch)[:, None] * h2               # (B, H)
        # scatter into W3[:, actions[i]]
        np.add.at(self.W3.T, actions, -self.config.learning_rate * grad)
        np.add.at(self.b3,   actions, -self.config.learning_rate * (2.0 * td / batch))
        return loss


class ReplayBuffer:
    def __init__(self, capacity: int):
        self._buf: deque = deque(maxlen=capacity)

    def push(self, s, a, r, s2, d):
        self._buf.append((s, a, r, s2, d))

    def sample(self, batch_size: int, rng: np.random.Generator):
        idx = rng.choice(len(self._buf), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*(self._buf[i] for i in idx))
        return (np.asarray(states, dtype=np.float32),
                np.asarray(actions, dtype=np.int64),
                np.asarray(rewards, dtype=np.float32),
                np.asarray(next_states, dtype=np.float32),
                np.asarray(dones, dtype=np.float32))

    def __len__(self) -> int:
        return len(self._buf)


class DQNController:
    """DQN-based traffic signal controller.

    Physics is vectorised with numpy (the per-intersection task is a few
    dozen flops; threading overhead dominates for anything smaller than a
    few thousand intersections, and numpy beats Python threads either way).
    """

    def __init__(self, config: DQNConfig, num_intersections: int,
                 rng: np.random.Generator):
        self.config = config
        self.num_intersections = num_intersections
        self.rng = rng

        self.networks = [DQNNetwork(config, rng) for _ in range(num_intersections)]
        self.buffers  = [ReplayBuffer(config.buffer_size) for _ in range(num_intersections)]

        self.step_count = 0
        self.epsilon = config.epsilon
        self.last_phases = [0] * num_intersections
        self.time_since_switch = [0] * num_intersections
        self.min_green_time = 3

        # Physics constants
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

    # ------------------------------------------------------------------ #
    # State
    # ------------------------------------------------------------------ #
    def _extract_state(self, i: int, queues: np.ndarray, arrivals: np.ndarray,
                       latency_ms: float, channel_load: float,
                       attack_injected: bool, step: int) -> np.ndarray:
        """Per-intersection state (14 features)."""
        n = self.num_intersections
        avg_q = float(queues.mean())
        max_q = float(queues.max())
        var_q = float(queues.var())

        return np.array([
            float(queues[i]) / 100.0,                       # own queue
            avg_q / 100.0,
            max_q / 100.0,
            var_q / 100.0,
            float(arrivals[i]) / 10.0,                     # own arrival
            float(arrivals.sum()) / 100.0,
            latency_ms / 50.0,
            channel_load,
            1.0 if attack_injected else 0.0,
            self.time_since_switch[i] / 20.0,              # own counter
            float(self.last_phases[i]),                    # own phase
            np.sin(step / 10.0),
            np.cos(step / 10.0),
            step / 1000.0,
        ], dtype=np.float32)

    # ------------------------------------------------------------------ #
    # Action selection
    # ------------------------------------------------------------------ #
    def _select_actions(self, states: np.ndarray) -> np.ndarray:
        """ε-greedy, vectorised over intersections."""
        n = self.num_intersections
        explore = self.rng.random(n) < self.epsilon
        actions = np.zeros(n, dtype=np.int64)

        # Greedy branch
        for i in range(n):
            if not explore[i]:
                actions[i] = int(np.argmax(self.networks[i].forward(states[i])))

        # Random branch
        for i in range(n):
            if explore[i]:
                actions[i] = int(self.rng.integers(0, 2))

        # Respect minimum green time
        for i in range(n):
            if actions[i] == 1 and self.time_since_switch[i] < self.min_green_time:
                actions[i] = 0
        return actions

    # ------------------------------------------------------------------ #
    # Physics (vectorised)
    # ------------------------------------------------------------------ #
    def _compute_physics(self, queues: np.ndarray, arrivals: np.ndarray,
                         capacity: float, latency_ms: float,
                         actions: np.ndarray) -> tuple[np.ndarray, float]:
        latency_penalty = max(self.LATENCY_PENALTY_FLOOR,
                              1.0 - latency_ms * self.LATENCY_PENALTY_PER_MS)
        service_mult = np.where(actions == 1, self.SWITCHED_SERVICE, self.HELD_SERVICE)
        service = service_mult * capacity * latency_penalty
        next_q = queues + arrivals - service
        spill = np.maximum(0.0, next_q - self.max_queue)
        next_q = np.clip(next_q, 0.0, self.max_queue)
        return next_q, float(spill.sum())

    # ------------------------------------------------------------------ #
    # Main update
    # ------------------------------------------------------------------ #
    def update(self, queues: np.ndarray, arrivals: np.ndarray,
               capacity: float, latency_ms: float, channel_load: float,
               attack_injected: bool, valid: bool, step: int) -> dict:
        queues = np.asarray(queues, dtype=np.float32)
        arrivals = np.asarray(arrivals, dtype=np.float32)

        states = np.stack([
            self._extract_state(i, queues, arrivals, latency_ms,
                                channel_load, attack_injected, step)
            for i in range(self.num_intersections)
        ])

        actions = self._select_actions(states)

        next_queues, total_spilled = self._compute_physics(
            queues, arrivals, capacity, latency_ms, actions
        )
        next_states = np.stack([
            self._extract_state(i, next_queues, arrivals, latency_ms,
                                channel_load, attack_injected, step + 1)
            for i in range(self.num_intersections)
        ])

        switches = int((actions == 1).sum())
        for i in range(self.num_intersections):
            if actions[i] == 1:
                self.last_phases[i] = (self.last_phases[i] + 1) % 2
                self.time_since_switch[i] = 0
            else:
                self.time_since_switch[i] += 1

        n = max(1, self.num_intersections)
        avg_q = float(next_queues.mean())
        var = float(next_queues.var())

        reward = (
            self.R_BASE
            - avg_q * self.R_QUEUE
            - total_spilled * self.R_SPILL
            - (0.0 if valid else self.R_INVALID)
            + switches * self.R_SWITCH
            - var * self.R_VARIANCE
        )

        # Store + train (cadence-limited)
        for i in range(self.num_intersections):
            self.buffers[i].push(states[i], int(actions[i]), reward,
                                 next_states[i], False)

        if (self.step_count % max(1, self.config.train_every)) == 0:
            for i in range(self.num_intersections):
                if len(self.buffers[i]) >= self.config.batch_size:
                    batch = self.buffers[i].sample(self.config.batch_size, self.rng)
                    self.networks[i].train_step(*batch)

        self.step_count += 1
        if self.step_count % self.config.target_update_freq == 0:
            for net in self.networks:
                net.update_target()

        self.epsilon = max(self.config.epsilon_min,
                           self.epsilon * self.config.epsilon_decay)

        return {
            "next_queues": next_queues,
            "total_spilled": total_spilled,
            "switches": switches,
            "reward": reward,
            "actions": actions,
            "epsilon": self.epsilon,
            "phases": list(self.last_phases),
        }

    def shutdown(self) -> None:
        """No-op: physics is vectorised, no worker pool to tear down."""


def _hex(n: int) -> str:
    return secrets.token_hex(n)


# ============================================================
# 5) Temporal State Management (Time-Holding)
# ============================================================
@dataclass
class TemporalState:
    """Manages time-holding state for realistic temporal correlations."""

    rng: Any                                    # required, no None sentinel

    in_attack: bool = False
    attack_type: str = "none"
    attack_campaign_id: int = -1
    attack_step_in_campaign: int = 0
    attack_start_step: int = 0
    attack_end_step: Optional[int] = None
    consecutive_attack_steps: int = 0

    consecutive_valid: int = 0
    consecutive_invalid: int = 0
    longest_valid_streak: int = 0
    longest_invalid_streak: int = 0

    last_attack_step: Optional[int] = None
    last_ids_step: Optional[int] = None
    last_invalid_step: Optional[int] = None
    last_switch_step: int = 0
    last_rotation_step: int = 0

    expected_seq: int = 1
    last_seq: int = 0
    last_seq_gap: int = 0
    max_seq_gap: int = 0
    cum_seq_gap: int = 0

    cum_attacks: int = 0
    cum_invalid: int = 0
    cum_alerts: int = 0
    attack_backoff_count: int = 0

    crypto_health_hist: list[float] = field(default_factory=list)
    ewma_attack_recency: float = 0.0
    ewma_invalid_recency: float = 0.0
    ewma_interarrival: float = 0.0
    ewma_rotation: float = 0.0

    # Bounded replay pool — attacks pick from here in O(1) instead of
    # materialising ``list(seen_nonces)`` each time (O(n) at scale).
    recent_nonces: deque = field(default_factory=lambda: deque(maxlen=10_000))
    seen_nonces: set[str] = field(default_factory=set)

    nonce_window_idx: int = 0
    session_idx: int = 0
    key_rotation_idx: int = 0
    crypto_idx: int = 0

    cascade_active: bool = False
    cascade_steps: int = 0

    def update_on_step(self, step: int, attack_injected: bool, atype: str,
                       cid: int, atk_step: int, valid: bool, ids_alert: int,
                       switches: int, sig_valid: bool, nonce_reuse: bool,
                       seq_gap_detected: bool, ecc_ok: bool) -> None:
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
                self.ewma_interarrival = (
                    0.9 * self.ewma_interarrival + 0.1 * (step - self.last_attack_step)
                )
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

        if ids_alert:
            self.cum_alerts += 1
            self.last_ids_step = step
            if self.rng.random() < 0.5:
                self.attack_backoff_count += 1

        if switches:
            self.last_switch_step = step

        if seq_gap_detected:
            self.cum_seq_gap += self.last_seq_gap
            self.max_seq_gap = max(self.max_seq_gap, self.last_seq_gap)

        self.crypto_health_hist.append(1.0 if valid else 0.0)
        if len(self.crypto_health_hist) > 10:
            self.crypto_health_hist.pop(0)

        if self.last_attack_step is not None:
            self.ewma_attack_recency = (
                0.9 * self.ewma_attack_recency + 0.1 * (step - self.last_attack_step)
            )
        if self.last_invalid_step is not None:
            self.ewma_invalid_recency = (
                0.9 * self.ewma_invalid_recency + 0.1 * (step - self.last_invalid_step)
            )
        self.ewma_rotation = round(0.9 * self.ewma_rotation + 0.1 * 100, 2)

        if step - self.last_rotation_step >= 100:
            self.key_rotation_idx += 1
            self.last_rotation_step = step
        if step % 10 == 0:
            self.nonce_window_idx += 1
        if step % 50 == 0:
            self.session_idx += 1

        if (not valid) and ids_alert:
            self.cascade_active = True
            self.cascade_steps += 1
        elif self.cascade_active and self.rng.random() < 0.3:
            self.cascade_active = False
            self.cascade_steps = 0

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
    def __init__(
        self,
        n: int,
        attack_rate: float,
        seed: int = 42,
        dt: float = 0.1,
        log_interval: int = 25_000,
        stream: bool = False,
        use_dqn: bool = False,
        dqn_threads: int = 4,                # kept for API compat, unused
        num_intersections: int = 30,
        #: per-intersection steady-state queue target (veh). Total is
        #: ``num_intersections * total_queue_per_intersection`` so the
        #: capacity model scales with network size.
        total_queue_per_intersection: float = 15.0,
        #: per-intersection throughput scale; total = N * value.
        throughput_per_intersection: float = 2.0,
    ):
        self.n = n
        self.attack_rate = attack_rate
        self.dt = dt
        self.log_interval = log_interval
        self.stream = stream
        self.use_dqn = use_dqn

        import random as _random
        self.rng = _random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.num_intersections = num_intersections
        self.total_queue_per_intersection = total_queue_per_intersection
        self.throughput_per_intersection = throughput_per_intersection

        # Spill threshold scales with intersection count so a single step
        # cannot dominate the reward at large N.
        self.spill_threshold = 500.0 * (num_intersections / 30.0)

        # Campaigns: precompute the "which campaign contains step X" lookup
        # as two parallel arrays for O(log C) bisect.
        self.campaigns = self._plan_campaigns()
        self._camp_starts: list[int] = [c[0] for c in self.campaigns]
        self._camp_ends: list[int] = [c[1] for c in self.campaigns]

        self.state = TemporalState(rng=self.rng)

        # Live queue state (feedback into DQN)
        self.current_queues: list[float] = [15.0] * num_intersections
        self.current_phases: list[int] = [0] * num_intersections

        self.dqn_controller: Optional[DQNController] = None
        if use_dqn:
            cfg = DQNConfig()                   # state_dim now 14
            cfg.state_dim = 14
            self.dqn_controller = DQNController(cfg, num_intersections, self.np_rng)

        self._rows_generated = 0

    # ------------------------------------------------------------------ #
    # Campaigns
    # ------------------------------------------------------------------ #
    def _plan_campaigns(self) -> list[tuple[int, int, str, int]]:
        plan: list[tuple[int, int, str, int]] = []
        step, cid = 1, 0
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
        idx = bisect.bisect_right(self._camp_starts, step) - 1
        if idx >= 0 and step <= self._camp_ends[idx]:
            s, e, atype, cid = self.campaigns[idx]
            return True, atype, cid, step - s
        return False, "none", -1, 0

    # ------------------------------------------------------------------ #
    # Crypto
    # ------------------------------------------------------------------ #
    def _pick_crypto(self, force_secure: bool):
        if not force_secure and self.rng.random() < 0.20:
            return ENCRYPTION_METHODS[3]
        return self.rng.choice(ENCRYPTION_METHODS[:3])

    # ------------------------------------------------------------------ #
    # Reward
    # ------------------------------------------------------------------ #
    @staticmethod
    def _reward(valid: bool, alert: bool, throughput: float,
                queue: float, spill: float,
                safety: float, efficiency: float) -> float:
        r = 0.0
        r += 2.0 if valid else -2.0
        r += -1.0 if alert else 0.0
        r += 0.02 * throughput
        r += -0.01 * queue
        r += -5.0 * spill
        r += safety + efficiency
        return round(r, 3)

    # ------------------------------------------------------------------ #
    # Queue / throughput
    # ------------------------------------------------------------------ #
    def _compute_queues(self, step: int, attack_injected: bool) -> tuple[list[float], float, float, float]:
        n = self.num_intersections
        base_total = self.total_queue_per_intersection * n
        total_queue = max(
            0.0,
            base_total
            + 40 * math.sin(step / 10)
            + 30 * (1 if attack_injected else 0)
            + self.rng.uniform(-10, 10),
        )
        mean = total_queue / n
        # One vectorised draw for the whole intersection set
        variation = self.np_rng.uniform(-5, 5, size=n)
        queues_arr = np.clip(mean + variation, 0.0, None)
        queues = [round(float(q), 2) for q in queues_arr]
        queue_var = round(float(queues_arr.var()), 3)
        spill = max(0.0, total_queue - self.spill_threshold)
        return queues, round(total_queue, 2), spill, queue_var

    def _compute_throughput(self, attack_injected: bool) -> float:
        scale = self.num_intersections / 30.0
        base = (
            30.0 * self.throughput_per_intersection
            + 10.0 * self.throughput_per_intersection * self.rng.random()
        ) * scale
        penalty = base * 0.5 * (1 if attack_injected else 0)
        return round(base - penalty, 2)

    # ------------------------------------------------------------------ #
    # Main loop
    # ------------------------------------------------------------------ #
    def generate(self) -> Iterator[dict[str, Any]]:
        n_int = self.num_intersections
        for i in range(1, self.n + 1):
            step = i
            t = round(i * self.dt, 3)

            in_camp, atype, cid, atk_step = self._campaign_at(step)
            attack_injected = in_camp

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

            mtype = self.rng.choice(list(MESSAGE_TYPES.keys()))
            m = MESSAGE_TYPES[mtype]
            priority = m["priority"]
            payload = m["base_bytes"] + self.rng.randint(-10, 10)

            enc_name, key_bits, qr, flops_per_byte = self._pick_crypto(
                force_secure=not attack_injected
            )
            self.state.crypto_idx += 1

            # ---- nonce (O(1) replay pick) ----
            reuse_nonce = (
                attack_injected
                and atype == "replay_burst"
                and self.state.recent_nonces
                and self.rng.random() < 0.7
            )
            if reuse_nonce:
                nonce = self.state.recent_nonces[
                    self.rng.randrange(len(self.state.recent_nonces))
                ]
            else:
                nonce = _hex(6)
            nonce_reuse = nonce in self.state.seen_nonces
            evicted_nonce = None
            if len(self.state.recent_nonces) == self.state.recent_nonces.maxlen:
                evicted_nonce = self.state.recent_nonces[0]
            self.state.recent_nonces.append(nonce)
            self.state.seen_nonces.add(nonce)
            if evicted_nonce is not None and evicted_nonce not in self.state.recent_nonces:
                self.state.seen_nonces.discard(evicted_nonce)

            seq = self.state.expected_seq
            if attack_injected and atype in ("replay_burst", "wormhole") \
                    and self.rng.random() < 0.5:
                seq += self.rng.randint(1, 5)
            gap_mag = max(0, abs(seq - self.state.last_seq) - 1) if i > 1 else 0
            seq_gap_detected = gap_mag > 0
            if seq_gap_detected:
                self.state.last_seq_gap = gap_mag
            self.state.last_seq = seq
            self.state.expected_seq = seq + 1

            sig_valid = True
            sig_fail_reason = "none"
            if attack_injected and atype in (
                "tamper", "wormhole", "blackhole", "mitm", "grayhole"
            ) and self.rng.random() < 0.9:
                sig_valid = False
                sig_fail_reason = "tampered"
            sig_hmac = _hex(8)

            if enc_name:
                base = flops_per_byte * payload
                crypto_lat = round((base / 1e6) * self.rng.uniform(0.5, 1.5), 4)
                if attack_injected and atype == "dos":
                    crypto_lat *= 3
            else:
                crypto_lat = 0.0

            sinr_lin = 10 ** (sinr_db / 10)
            packet_err = 1.0 / (1.0 + sinr_lin) if sinr_lin > 0 else 1.0
            packet_err = round(
                min(0.999, max(0.0, packet_err + self.rng.uniform(-0.05, 0.05))), 6
            )

            ecc_strength = self.rng.choice([1, 2])
            ecc_ok = self.rng.random() > packet_err
            retrans = self.rng.randint(1, 3) if (not ecc_ok and packet_err > 0.5) else 0
            residual_ber = round(
                packet_err * (0.5 ** ecc_strength) if ecc_ok else packet_err, 6
            )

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

            # ---- channel load is computed BEFORE the DQN block so the
            #      controller sees the current step's load. ----
            chan_load = round(
                min(1.0, 0.2 + 0.5 * (1 if attack_injected else 0)
                    + self.rng.uniform(-0.05, 0.05)), 4
            )

            # ---- queue update ----
            if self.use_dqn and self.dqn_controller:
                arrivals = [
                    max(0.5, self.rng.gauss(
                        2.5 * (1.0 + 0.3 * math.sin(step / 50)), 0.8
                    ))
                    for _ in range(n_int)
                ]
                dqn_result = self.dqn_controller.update(
                    queues=self.current_queues,
                    arrivals=arrivals,
                    capacity=1.0,
                    latency_ms=crypto_lat,
                    channel_load=chan_load,
                    attack_injected=attack_injected,
                    valid=valid,
                    step=step,
                )
                queues = [float(q) for q in dqn_result["next_queues"]]
                total_queue = float(sum(queues))
                spill = float(dqn_result["total_spilled"])
                switches = int(dqn_result["switches"])
                phases = dqn_result["phases"]
                self.current_queues = queues
                self.current_phases = phases
            else:
                queues, total_queue, spill, _ = self._compute_queues(step, attack_injected)
                phases = self.current_phases
                switches = self.rng.randint(1, 5) if attack_injected else 0
                self.current_queues = queues

            queue_var = round(float(np.var(queues)), 3)

            throughput = self._compute_throughput(attack_injected)
            avg_speed = round(45 + self.rng.uniform(-3, 3), 2)

            if self.use_dqn and dqn_result.get("actions") is not None:
                action = json.dumps([int(a) for a in dqn_result["actions"]])
            else:
                action = json.dumps(([1] if ids_alert else 0,) + tuple(
                    0 for _ in range(max(0, n_int - 1))
                ))

            dq_flags = 0
            if nonce_reuse:         dq_flags |= 1
            if seq_gap_detected:    dq_flags |= 2
            if not sig_valid:       dq_flags |= 4
            if not ecc_ok:          dq_flags |= 8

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

            self.state.update_on_step(
                step=step, attack_injected=attack_injected, atype=atype,
                cid=cid, atk_step=atk_step, valid=valid, ids_alert=ids_alert,
                switches=switches, sig_valid=sig_valid, nonce_reuse=nonce_reuse,
                seq_gap_detected=seq_gap_detected, ecc_ok=ecc_ok,
            )

            lat_ratio   = round(crypto_lat / 50.0, 6)
            q_cap_ratio = round(total_queue / max(1.0, self.spill_threshold), 6)
            defense_r   = round(
                1.0 if (valid and ids_alert) else 0.5 if valid else 0.0, 3
            )
            thr_ratio   = round(throughput / (100.0 * n_int / 30.0), 4)
            coding_gain = round(max(0.0, 1.0 - residual_ber), 4)
            key_fresh   = round(1.0 - (step - self.state.last_rotation_step) / 100.0, 4)

            def seg_lat(v):   return 0 if v < 0.10 else 1 if v < 0.30 else 2 if v < 0.60 else 3
            def seg_cong(v):  return 0 if v < 0.25 else 1 if v < 0.50 else 2 if v < 0.75 else 3
            def seg_phase(s): return 0 if s < 30 else 1 if s < 60 else 2 if s < 120 else 3
            def seg_sinr(v):  return 0 if v < 0 else 1 if v < 5 else 2 if v < 10 else 3

            perm_bits = max(1, int(math.log2(self.state.cum_attacks + 1))) * 4
            comb_bits = max(1, int(math.log2(len(ATTACK_TYPES) + 1))) * 2
            msg_bits  = max(1, int(math.log2(len(MESSAGE_TYPES) + 1))) * 2
            nonce_birthday = (len(self.state.seen_nonces) ** 2) / (2 ** 48)
            nonce_birthday_risk = round(min(1.0, nonce_birthday), 6)
            key_epoch_factor = round((step - self.state.last_rotation_step) / 100.0, 4)
            nonce_sat = round(len(self.state.seen_nonces) / 10_000.0, 4)

            row = {
                "Datagram_Index": i, "Step": step, "Sim_Time_s": t,
                "Natural_Condition": natural,
                "SNR_dB": snr_db, "SINR_dB": sinr_db,
                "Rain_Rate_mm_h": nc["rain"], "Visibility_m": nc["vis"],
                "Temperature_C": nc["temp"],
                "Fading_Model": self.rng.choice(FADING_MODELS),
                "Doppler_Hz": round(abs(self.rng.gauss(0, 300)) + 50, 2),
                "Shadowing_dB": round(self.rng.gauss(0, 3), 3),
                "Doppler_Coherence": round(self.rng.uniform(0.60, 0.95), 4),
                "Message_Type": mtype, "Message_Priority": priority,
                "Payload_Bytes": payload,
                "Encryption_Method": enc_name, "Key_Bits": key_bits,
                "Quantum_Resistant": int(qr),
                "Crypto_Latency_MS": crypto_lat, "Crypto_Flops": flops_per_byte,
                "Crypto_Index": self.state.crypto_idx,
                "Key_Rotation_Index": self.state.key_rotation_idx,
                "Nonce_Window_Index": self.state.nonce_window_idx,
                "Session_Index": self.state.session_idx,
                "Sequence_Number": seq,
                "Signature_Failure_Reason": sig_fail_reason,
                "Nonce_Reuse_Detected": nonce_reuse,
                "Sequence_Gap_Detected": seq_gap_detected,
                "Nonce": nonce, "Signature_HMAC": sig_hmac,
                "Signature_Valid": sig_valid,
                "Attack_Index": i if attack_injected else 0,
                "Attack_Campaign_ID": cid, "Attack_Type": atype,
                "Attack_Target_RSU": self.rng.randint(0, n_int - 1) if attack_injected else -1,
                "Attack_Step_In_Campaign": atk_step,
                "Attack_Escalation_Level": round(min(1.0, atk_step / 20.0), 3),
                "Attack_Injected": attack_injected,
                "Attack_Severity": ATTACK_TYPES[atype]["severity"] if attack_injected else 0,
                "IDS_Alert_Level": ids_alert, "IDS_Reason": ids_reason,
                "Intrusion_Detected": intrusion,
                "Protocol": self.rng.choice(PROTOCOLS),
                "RSU_ID": self.rng.randint(0, n_int - 1),
                "Channel_Load": chan_load,
                "Packet_Error_Prob": packet_err,
                "Retransmissions": retrans,
                "ECC_Strength": ecc_strength, "ECC_Success": ecc_ok,
                "Residual_BER": residual_ber,
                "Action_Taken": action, "Switches": switches,
                "Queues_Per_Intersection": json.dumps(queues),
                "Phases_Per_Intersection": json.dumps(phases),
                "Total_Queue": total_queue, "Queue_Variance": queue_var,
                "Spilled_Vehicles": spill,
                "Vehicle_Throughput": throughput,
                "Avg_Speed_kmh": avg_speed,
                "Reward": reward,
                "Reward_Safety": reward_safety,
                "Reward_Efficiency": reward_efficiency,
                "Datagram_Valid": valid, "Data_Quality_Flags": dq_flags,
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

            if self.use_dqn and self.dqn_controller:
                row.update({
                    "DQN_Epsilon": round(float(dqn_result.get("epsilon", 0.0)), 4),
                    "DQN_Switches": int(dqn_result.get("switches", 0)),
                    "DQN_Reward": round(float(dqn_result.get("reward", 0.0)), 3),
                    "DQN_Actions": json.dumps([int(a) for a in dqn_result.get("actions", [])]),
                    "DQN_Total_Spilled": round(float(dqn_result.get("total_spilled", 0.0)), 2),
                })

            self._rows_generated += 1
            if self.log_interval and self._rows_generated % self.log_interval == 0:
                pct = self._rows_generated / self.n * 100.0
                print(f"  {self._rows_generated}/{self.n} ({pct:.1f}%)", flush=True)

            yield row

    def generate_list(self) -> list[dict[str, Any]]:
        return list(self.generate())

    def shutdown(self) -> None:
        if self.dqn_controller:
            self.dqn_controller.shutdown()


# ============================================================
# 7) Summary computation
# ============================================================
class SummaryAccumulator:
    """Incrementally accumulate the same fields ``compute_summary`` needs.

    Lets the streaming export path produce a summary in one pass instead of
    regenerating the full sequence.
    """

    def __init__(self) -> None:
        self.n = 0
        self.valid = 0
        self.attacks = 0
        self.alerts = 0
        self.nonce_rep = 0
        self.seq_gaps = 0
        self.sig_fail = 0
        self.backoffs = 0
        self.switches = 0
        self.spilled = 0.0
        self.reward_sum = 0.0
        self.final_queue = 0.0
        self.cascade_steps = 0
        self.cascade_windows = 0
        self._prev_cascade = False

    def feed(self, row: dict[str, Any]) -> None:
        self.n += 1
        if row["Datagram_Valid"]:                    self.valid += 1
        if row["Attack_Injected"]:                   self.attacks += 1
        if row["IDS_Alert_Level"]:                   self.alerts += 1
        if row["Nonce_Reuse_Detected"]:              self.nonce_rep += 1
        if row["Sequence_Gap_Detected"]:             self.seq_gaps += 1
        if not row["Signature_Valid"]:               self.sig_fail += 1
        if row["Attack_Backoff_Count"]:              self.backoffs += 1
        self.switches += row["Switches"]
        self.spilled += row["Spilled_Vehicles"]
        self.reward_sum += row["Reward"]
        self.final_queue = row["Total_Queue"]
        if row["Failure_Cascade_Active"]:
            self.cascade_steps += 1
            if not self._prev_cascade:
                self.cascade_windows += 1
        self._prev_cascade = row["Failure_Cascade_Active"]

    def result(self, filename: str = "") -> dict[str, Any]:
        n = max(1, self.n)
        return {
            "File": filename,
            "Valid": f"{self.valid} ({self.valid / n * 100:.1f}%)",
            "Dropped": f"{self.n - self.valid} ({(self.n - self.valid) / n * 100:.1f}%)",
            "Attacks": self.attacks,
            "IDS alerts": self.alerts,
            "Nonce replays": self.nonce_rep,
            "Seq gaps": self.seq_gaps,
            "Sig failures": self.sig_fail,
            "Backoffs": self.backoffs,
            "Cascade windows": f"{self.cascade_windows} ({self.cascade_steps} steps in cascade)",
            "Total switches": self.switches,
            "Final queue": round(self.final_queue, 2),
            "Avg reward": round(self.reward_sum / n, 2),
            "Total spilled": round(self.spilled, 2),
        }


def compute_summary(rows: list[dict[str, Any]], filename: str = "") -> dict[str, Any]:
    if not rows:
        return SummaryAccumulator().result(filename)
    acc = SummaryAccumulator()
    for r in rows:
        acc.feed(r)
    return acc.result(filename)


# ============================================================
# 8) Export
# ============================================================
def export_csv(rows, path: str) -> None:
    if not rows:
        raise ValueError("cannot export CSV: no rows generated")
    if pd is None:
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    else:
        pd.DataFrame(rows).to_csv(path, index=False)


def export_parquet(rows, path: str) -> None:
    if pd is None:
        print("  [skip] pandas not installed"); return
    try:
        pd.DataFrame(rows).to_parquet(path, index=False)
    except Exception as e:
        print(f"  [skip] parquet: {e}")


def export_jsonl(rows, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def export_npz(rows, path: str) -> None:
    if not rows:
        print("  [skip] npz: no rows"); return
    numeric_arr = np.array([
        [float(v) if isinstance(v, (int, float)) and not isinstance(v, bool)
         else 0.0 for v in r.values()]
        for r in rows
    ])
    payload: dict[str, np.ndarray] = {"data": numeric_arr}
    for key in rows[0]:
        values = [r.get(key) for r in rows]
        if all(isinstance(v, (bool, np.bool_)) for v in values):
            payload[key] = np.asarray(values, dtype=np.bool_)
        elif all(isinstance(v, (int, float, np.integer, np.floating))
                 and not isinstance(v, (bool, np.bool_)) for v in values):
            payload[key] = np.asarray(values)
        else:
            payload[key] = np.asarray(
                ["" if v is None else str(v) for v in values]
            )
    np.savez_compressed(path, **payload)


def export_schema(rows, path: str) -> None:
    if not rows:
        print("  [skip] schema: no rows"); return
    schema = {k: type(v).__name__ for k, v in rows[0].items()}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2, ensure_ascii=False)


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


# ============================================================
# 9) CLI
# ============================================================
def main() -> None:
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
    ap.add_argument("--stream", action="store_true")
    ap.add_argument("--log-interval", type=int, default=25_000)
    ap.add_argument("--dqn", action="store_true")
    ap.add_argument("--dqn-threads", type=int, default=4,
                    help="(deprecated; physics is vectorised)")
    ap.add_argument("--num-intersections", type=int, default=30)
    ap.add_argument("--total-queue-per-intersection", type=float, default=15.0)
    ap.add_argument("--throughput-per-intersection", type=float, default=2.0)
    args = ap.parse_args()

    cfg = dict(PRESETS[args.preset])
    if args.n is not None:            cfg["n"] = args.n
    if args.attack_rate is not None:  cfg["attack_rate"] = args.attack_rate
    if args.seed is not None:         cfg["seed"] = args.seed
    cfg["num_intersections"] = args.num_intersections
    cfg["total_queue_per_intersection"] = args.total_queue_per_intersection
    cfg["throughput_per_intersection"] = args.throughput_per_intersection

    if cfg["n"] <= 0:
        ap.error("--n must be greater than 0")
    if not 0.0 <= cfg["attack_rate"] <= 1.0:
        ap.error("--attack-rate must be between 0 and 1")
    if args.num_intersections <= 0:
        ap.error("--num-intersections must be greater than 0")
    if args.total_queue_per_intersection < 0:
        ap.error("--total-queue-per-intersection must be non-negative")
    if args.throughput_per_intersection < 0:
        ap.error("--throughput-per-intersection must be non-negative")

    supported_targets = {"csv", "parquet", "jsonl", "npz", "schema"}
    requested_targets = [t.strip() for t in args.export.split(",") if t.strip()]
    unknown_targets = set(requested_targets) - supported_targets
    if unknown_targets:
        ap.error("--export contains unsupported format(s): " + ", ".join(sorted(unknown_targets)))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    print(f"Generating {cfg['n']} datagrams -> {args.out}.csv")
    if args.stream:
        print("  [streaming mode enabled]")
    if args.dqn:
        print("  [DQN control enabled]")

    gen = DatagramGenerator(
        n=cfg["n"], attack_rate=cfg["attack_rate"], seed=cfg["seed"],
        dt=cfg["dt"], log_interval=args.log_interval, stream=args.stream,
        use_dqn=args.dqn, dqn_threads=args.dqn_threads,
        num_intersections=args.num_intersections,
        total_queue_per_intersection=args.total_queue_per_intersection,
        throughput_per_intersection=args.throughput_per_intersection,
    )

    targets = (["csv", "parquet", "jsonl", "npz", "schema"]
               if args.export == "all" else args.export.split(","))

    accumulator = SummaryAccumulator()
    streamed_rows: list[dict[str, Any]] = []
    need_rows = not args.stream or "parquet" in targets or "npz" in targets

    first = True
    csv_fh = None
    jsonl_fh = None
    first_row: Optional[dict[str, Any]] = None
    if args.stream and "csv" in targets:
        csv_fh = open(f"{args.out}.csv", "w", newline="", encoding="utf-8")
        csv_writer = None
    if args.stream and "jsonl" in targets:
        jsonl_fh = open(f"{args.out}.jsonl", "w", encoding="utf-8")

    try:
        for row in gen.generate():
            accumulator.feed(row)
            if first_row is None:
                first_row = row
            if csv_fh is not None:
                if first:
                    csv_writer = csv.DictWriter(csv_fh, fieldnames=list(row.keys()))
                    csv_writer.writeheader()
                    first = False
                csv_writer.writerow(row)
            if jsonl_fh is not None:
                jsonl_fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if need_rows:
                streamed_rows.append(row)
    finally:
        if csv_fh is not None:
            csv_fh.close()
            print(f"  CSV -> {args.out}.csv")
        if jsonl_fh is not None:
            jsonl_fh.close()
            print(f"  JSONL -> {args.out}.jsonl")

    rows = streamed_rows if need_rows else []
    if not args.stream and "csv" in targets and rows:
        export_csv(rows, f"{args.out}.csv")
        print(f"  CSV -> {args.out}.csv")
    if "parquet" in targets and rows:
        export_parquet(rows, f"{args.out}.parquet")
    if "jsonl" in targets and not args.stream and rows:
        export_jsonl(rows, f"{args.out}.jsonl")
    if "npz" in targets and rows:
        export_npz(rows, f"{args.out}.npz")
    if "schema" in targets:
        export_schema(rows if rows else ([first_row] if first_row is not None else []),
                      f"{args.out}.schema.json")

    summary = accumulator.result(filename=f"{args.out}.csv")
    summary["Config hash"] = config_hash(cfg)

    print("\n" + "=" * 60)
    for k, v in summary.items():
        print(f"  {k:18s} {v}")
    print("=" * 60)

    meta_path = f"{args.out}.meta.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Metadata -> {meta_path}")

    gen.shutdown()


if __name__ == "__main__":
    main()
