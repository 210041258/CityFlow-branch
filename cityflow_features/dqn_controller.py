#!/usr/bin/env python3
"""
DQN Traffic Signal Controller
=============================
Extracted DQN components for use in integrated training.
"""

import numpy as np
from dataclasses import dataclass, field
from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import List, Tuple, Optional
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
    
    def _extract_state(self, queues: List[float], arrivals: List[float],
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
    
    def _compute_physics_batch(self, intersections_data: List[tuple]) -> List[tuple]:
        """Compute physics for multiple intersections in parallel."""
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
    
    def select_actions(self, states: List[np.ndarray]) -> List[int]:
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
    
    def update(self, queues: List[float], arrivals: List[float],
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