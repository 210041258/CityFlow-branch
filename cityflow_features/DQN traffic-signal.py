
#!/usr/bin/env python3
"""
Dueling Double-DQN traffic-signal control.
 --------
- Vectorized traffic-flow simulator
- Dueling Double-DQN
- Seed simulator RNG independently for repeatable evaluation.
- Compare policies on matched evaluation seeds.
- Use deterministic NoisyNet mean weights for Double-DQN bootstrap
  action selection.

python DQN_traffic_signal.py --flow-file flow_3_4.json \
    --num-envs 32 --total-steps 1000000 --device cuda

Resume
------
python DQN_traffic_signal.py --flow-file flow_3_4.json \
    --resume final.pt --total-steps 1500000 --device cuda
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import errno
import hashlib
import json
import math
import os
import random
import socket
import tempfile
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim



def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def capture_rng_state() -> dict[str, Any]:
    state = {
        "python": random.getstate(),
        "numpy_global": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()

    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy_global"])
    torch.set_rng_state(state["torch_cpu"])

    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def flow_file_digest(path: str) -> str:
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()



class TrainingLock:
    """
    OS-level lock.

    The operating system releases this lock when the process exits, including
    after an abnormal termination. The lock file itself is intentionally kept
    in place to avoid file-replacement races between processes.
    """

    def __init__(self, path: str):
        self.path = path
        self.fp = None
        self.locked = False

    def acquire(self) -> None:
        os.makedirs(
            os.path.dirname(os.path.abspath(self.path)),
            exist_ok=True,
        )

        self.fp = open(self.path, "a+", encoding="utf-8")

        try:
            if os.name == "nt":
                import msvcrt

                self.fp.seek(0, os.SEEK_END)

                if self.fp.tell() == 0:
                    self.fp.write("\0")
                    self.fp.flush()

                self.fp.seek(0)
                msvcrt.locking(
                    self.fp.fileno(),
                    msvcrt.LK_NBLCK,
                    1,
                )
            else:
                import fcntl

                fcntl.flock(
                    self.fp.fileno(),
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                )

            self.locked = True

            self.fp.seek(0)
            self.fp.truncate()
            self.fp.write(
                f"pid={os.getpid()}\n"
                f"host={socket.gethostname()}\n"
                f"started={dt.datetime.now().isoformat()}\n"
            )
            self.fp.flush()

        except OSError as exc:
            self.fp.close()
            self.fp = None
            raise RuntimeError(
                f"Another process appears to hold the training lock: "
                f"{self.path}"
            ) from exc

    def release(self) -> None:
        if self.fp is None:
            return

        try:
            if self.locked:
                if os.name == "nt":
                    import msvcrt

                    self.fp.seek(0)
                    msvcrt.locking(
                        self.fp.fileno(),
                        msvcrt.LK_UNLCK,
                        1,
                    )
                else:
                    import fcntl

                    fcntl.flock(
                        self.fp.fileno(),
                        fcntl.LOCK_UN,
                    )
        finally:
            self.fp.close()
            self.fp = None
            self.locked = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()
        return False



def atomic_torch_save(payload: dict[str, Any], path: str) -> None:
    """
    Write a checkpoint to a temporary file in the destination directory,
    flush it, and atomically replace the destination.
    """

    destination = os.path.abspath(path)
    directory = os.path.dirname(destination)

    os.makedirs(directory, exist_ok=True)

    fd, temp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(destination)}.",
        suffix=".tmp",
        dir=directory,
    )
    os.close(fd)

    try:
        torch.save(payload, temp_path)

        with open(temp_path, "rb+") as file:
            file.flush()
            os.fsync(file.fileno())

        os.replace(temp_path, destination)

    finally:
        if os.path.exists(temp_path):
            os.remove(temp_path)


def torch_load_checkpoint(path: str, device: torch.device):
    """
    Checkpoints are generated by this training program. Explicitly disable
    weights-only loading because the recovery state includes RNG and NumPy
    objects in addition to tensors.
    """

    try:
        return torch.load(
            path,
            map_location=device,
            weights_only=False,
        )
    except TypeError:
        # Compatibility with PyTorch versions without weights_only.
        return torch.load(path, map_location=device)



APPROACH_NAMES = ("N", "S", "E", "W")


def parse_road(road_id: str) -> tuple[int, int, int]:
    parts = road_id.split("_")

    if len(parts) != 4 or parts[0] != "road":
        raise ValueError(f"Unexpected road identifier: {road_id!r}")

    x = int(parts[1])
    y = int(parts[2])
    direction = int(parts[3])

    if direction not in (0, 1, 2, 3):
        raise ValueError(
            f"Invalid road direction in {road_id!r}"
        )

    return x, y, direction


def infer_intersections(flows: list[dict]) -> dict:
    roads = set()

    for flow in flows:
        route = flow.get("route", [])

        if not isinstance(route, list):
            raise ValueError("Each flow route must be a list")

        roads.update(route)

    candidates = set()

    for road in roads:
        x, y, direction = parse_road(road)

        if direction == 0:
            candidates.add((x + 1, y))
        elif direction == 2:
            candidates.add((x - 1, y))
        elif direction == 1:
            candidates.add((x, y + 1))
        elif direction == 3:
            candidates.add((x, y - 1))

    intersections = {}

    for x, y in candidates:
        required = {
            "W": f"road_{x - 1}_{y}_0",
            "E": f"road_{x + 1}_{y}_2",
            "N": f"road_{x}_{y - 1}_1",
            "S": f"road_{x}_{y + 1}_3",
        }

        if all(road in roads for road in required.values()):
            intersections[(x, y)] = required

    return intersections


def build_network(flows, intersections):
    intersection_list = sorted(intersections.keys())
    index_of = {
        intersection: index
        for index, intersection in enumerate(intersection_list)
    }

    n_intersections = len(intersection_list)

    up_dx = (0, 0, 1, -1)
    up_dy = (-1, 1, 0, 0)

    down_dx = (0, 0, -1, 1)
    down_dy = (1, -1, 0, 0)

    upstream = np.full(
        (n_intersections, 4),
        -1,
        dtype=np.int64,
    )

    downstream = np.full(
        (n_intersections, 4),
        -1,
        dtype=np.int64,
    )

    for i, (x, y) in enumerate(intersection_list):
        for approach in range(4):
            ux = x + up_dx[approach]
            uy = y + up_dy[approach]

            if (ux, uy) in index_of:
                upstream[i, approach] = index_of[(ux, uy)]

            dx = x + down_dx[approach]
            dy = y + down_dy[approach]

            if (dx, dy) in index_of:
                downstream[i, approach] = index_of[(dx, dy)]

    external_rate = np.zeros(
        (n_intersections, 4),
        dtype=np.float32,
    )

    for flow in flows:
        route = flow.get("route", [])

        if not route:
            continue

        interval = float(flow["interval"])

        if not math.isfinite(interval) or interval <= 0:
            raise ValueError(
                f"Invalid flow interval: {flow.get('interval')!r}"
            )

        x, y, direction = parse_road(route[0])

        if direction == 0:
            target, target_approach = (x + 1, y), 3
        elif direction == 2:
            target, target_approach = (x - 1, y), 2
        elif direction == 1:
            target, target_approach = (x, y + 1), 0
        else:
            target, target_approach = (x, y - 1), 1

        if target in index_of:
            external_rate[
                index_of[target],
                target_approach,
            ] += 1.0 / interval

    is_boundary = upstream == -1

    return (
        intersection_list,
        external_rate,
        upstream,
        downstream,
        is_boundary,
    )




@dataclass
class SimConfig:
    dt: float = 1.0
    discharge_rate: float = 2.0
    action_steps: int = 5
    episode_decisions: int = 100
    min_green: int = 2
    queue_capacity: float = 40.0
    w_pressure: float = 0.05
    w_throughput: float = 1.0
    w_switch: float = 0.5


class VecFlowSim:


    def __init__(
        self,
        flows: list[dict],
        num_envs: int,
        seed: int,
        cfg: SimConfig,
    ):
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")

        self.cfg = cfg
        self.num_envs = int(num_envs)
        self.rng = np.random.default_rng(seed)

        intersections = infer_intersections(flows)

        (
            self.inter_list,
            self.ext_rate,
            self.upstream,
            self.downstream,
            self.is_boundary,
        ) = build_network(flows, intersections)

        self.n_inter = len(self.inter_list)
        self.n_dir = 4
        self.action_dim = 2
        self.obs_dim = self.n_dir * 2 + self.action_dim + 1

        self.queues = np.zeros(
            (num_envs, self.n_inter, self.n_dir),
            dtype=np.float32,
        )

        self.phases = np.zeros(
            (num_envs, self.n_inter),
            dtype=np.int64,
        )

        self.elapsed = np.zeros(
            (num_envs, self.n_inter),
            dtype=np.int64,
        )

        self.decision_steps = np.zeros(
            num_envs,
            dtype=np.int64,
        )

        self._served = np.asarray(
            [
                [1, 1, 0, 0],
                [0, 0, 1, 1],
            ],
            dtype=np.float32,
        )

        self._up_j = np.where(
            self.upstream >= 0,
            self.upstream,
            0,
        )

        self._up_mask = self.upstream >= 0
        self._app_idx = np.arange(self.n_dir)

    def reset(self, env_ids=None) -> np.ndarray:
        if env_ids is None:
            self.queues.fill(0.0)
            self.phases.fill(0)
            self.elapsed.fill(0)
            self.decision_steps.fill(0)
        else:
            env_ids = np.asarray(env_ids, dtype=np.int64)

            self.queues[env_ids] = 0.0
            self.phases[env_ids] = 0
            self.elapsed[env_ids] = 0
            self.decision_steps[env_ids] = 0

        return self._obs()

    def _obs(self) -> np.ndarray:
        qn = np.clip(
            self.queues / self.cfg.queue_capacity,
            0.0,
            2.0,
        )

        upstream_q = self.queues[
            :,
            self._up_j,
            self._app_idx[None, :],
        ]

        upstream_q = np.where(
            self._up_mask[None, :, :],
            upstream_q,
            0.0,
        )

        upstream_qn = np.clip(
            upstream_q / self.cfg.queue_capacity,
            0.0,
            2.0,
        )

        phase_one_hot = np.eye(
            2,
            dtype=np.float32,
        )[self.phases]

        elapsed_norm = np.clip(
            self.elapsed / max(1, self.cfg.min_green),
            0.0,
            1.0,
        )[..., None]

        return np.concatenate(
            [
                qn,
                upstream_qn,
                phase_one_hot,
                elapsed_norm,
            ],
            axis=-1,
        ).astype(np.float32, copy=False)

    def valid_action_mask(self) -> np.ndarray:
        can_switch = self.elapsed >= self.cfg.min_green

        mask = np.zeros(
            (
                self.num_envs,
                self.n_inter,
                self.action_dim,
            ),
            dtype=bool,
        )

        env_idx = np.arange(self.num_envs)[:, None]
        inter_idx = np.arange(self.n_inter)[None, :]

        keep_action = self.phases
        switch_action = 1 - self.phases

        mask[env_idx, inter_idx, keep_action] = True
        mask[
            env_idx,
            inter_idx,
            switch_action,
        ] = can_switch

        return mask

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.int64)

        expected_shape = (
            self.num_envs,
            self.n_inter,
        )

        if actions.shape != expected_shape:
            raise ValueError(
                f"Expected action shape {expected_shape}, got {actions.shape}"
            )

        if np.any(actions < 0) or np.any(actions >= self.action_dim):
            raise ValueError("Action indices are out of range")

        mask = self.valid_action_mask()

        env_idx = np.arange(self.num_envs)[:, None]
        inter_idx = np.arange(self.n_inter)[None, :]

        allowed = mask[
            env_idx,
            inter_idx,
            actions,
        ]

        # Enforce the minimum-green constraint.
        actions = np.where(
            allowed,
            actions,
            self.phases,
        )

        switched = actions != self.phases

        self.phases = actions.copy()

        self.elapsed = np.where(
            switched,
            1,
            self.elapsed + 1,
        )

        served = self._served[actions]
        discharge = self.cfg.discharge_rate * self.cfg.dt

        total_throughput = np.zeros(
            (self.num_envs, self.n_inter),
            dtype=np.float32,
        )

        pressure_acc = np.zeros_like(total_throughput)

        for _ in range(self.cfg.action_steps):
            arrivals = self.rng.poisson(
                self.ext_rate[None, :, :] * self.cfg.dt,
                size=(
                    self.num_envs,
                    self.n_inter,
                    self.n_dir,
                ),
            ).astype(np.float32)

            capacity = served * discharge
            available = self.queues + arrivals

            outflow = np.minimum(
                capacity,
                available,
            )

            outflow = np.where(
                served > 0,
                outflow,
                0.0,
            )

            upstream_outflow = outflow[
                :,
                self._up_j,
                self._app_idx[None, :],
            ]

            inflow = np.where(
                self._up_mask[None, :, :],
                upstream_outflow,
                0.0,
            )

            self.queues = np.maximum(
                self.queues + arrivals - outflow + inflow,
                0.0,
            )

            total_throughput += outflow.sum(axis=-1)
            pressure_acc += self.queues.sum(axis=-1)

        self.decision_steps += 1

        reward = (
            self.cfg.w_throughput * total_throughput
            - self.cfg.w_pressure * pressure_acc
            - self.cfg.w_switch * switched.astype(np.float32)
        )

        dones = (
            self.decision_steps >= self.cfg.episode_decisions
        )

        # Critical: capture the true post-action state before auto-reset.
        terminal_observation = self._obs().copy()

        done_idx = np.flatnonzero(dones)

        if done_idx.size:
            self.reset(done_idx)

        next_observation = self._obs()

        infos = {
            "throughput": total_throughput,
            "pressure": pressure_acc / self.cfg.action_steps,
            "terminal_observation": terminal_observation,
        }

        return (
            next_observation,
            reward.astype(np.float32),
            dones,
            infos,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "queues": self.queues.copy(),
            "phases": self.phases.copy(),
            "elapsed": self.elapsed.copy(),
            "decision_steps": self.decision_steps.copy(),
            "rng_state": self.rng.bit_generator.state,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        for name in (
            "queues",
            "phases",
            "elapsed",
            "decision_steps",
        ):
            destination = getattr(self, name)
            source = np.asarray(state[name])

            if destination.shape != source.shape:
                raise ValueError(
                    f"Simulator state shape mismatch for {name}: "
                    f"{source.shape} vs {destination.shape}"
                )

            destination[...] = source

        self.rng.bit_generator.state = state["rng_state"]


class NoisyLinear(nn.Module):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        std_init: float = 0.5,
    ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        self.weight_sigma = nn.Parameter(
            torch.empty(out_features, in_features)
        )

        self.register_buffer(
            "weight_eps",
            torch.empty(out_features, in_features),
        )

        self.bias_mu = nn.Parameter(
            torch.empty(out_features)
        )

        self.bias_sigma = nn.Parameter(
            torch.empty(out_features)
        )

        self.register_buffer(
            "bias_eps",
            torch.empty(out_features),
        )

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self) -> None:
        bound = 1.0 / math.sqrt(self.in_features)

        with torch.no_grad():
            self.weight_mu.uniform_(-bound, bound)
            self.weight_sigma.fill_(
                self.std_init / math.sqrt(self.in_features)
            )

            self.bias_mu.uniform_(-bound, bound)
            self.bias_sigma.fill_(
                self.std_init / math.sqrt(self.in_features)
            )

    @staticmethod
    def factorized_noise(size: int, device) -> torch.Tensor:
        x = torch.randn(size, device=device)
        return torch.sign(x) * torch.sqrt(torch.abs(x))

    def reset_noise(self) -> None:
        eps_in = self.factorized_noise(
            self.in_features,
            self.weight_mu.device,
        )

        eps_out = self.factorized_noise(
            self.out_features,
            self.weight_mu.device,
        )

        with torch.no_grad():
            self.weight_eps.copy_(
                torch.outer(eps_out, eps_in)
            )
            self.bias_eps.copy_(eps_out)

    def forward(self, x):
        if self.training:
            weight = (
                self.weight_mu
                + self.weight_sigma * self.weight_eps
            )

            bias = (
                self.bias_mu
                + self.bias_sigma * self.bias_eps
            )
        else:
            weight = self.weight_mu
            bias = self.bias_mu

        return F.linear(x, weight, bias)


def linear_layer(in_features, out_features, noisy):
    if noisy:
        return NoisyLinear(in_features, out_features)

    return nn.Linear(in_features, out_features)


class DuelingQNet(nn.Module):
    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden: int = 128,
        noisy: bool = True,
    ):
        super().__init__()

        self.noisy = noisy
        self.action_dim = action_dim

        self.trunk = nn.Sequential(
            linear_layer(obs_dim, hidden, noisy),
            nn.ReLU(),
            linear_layer(hidden, hidden, noisy),
            nn.ReLU(),
        )

        self.value = linear_layer(
            hidden,
            1,
            noisy,
        )

        self.advantage = linear_layer(
            hidden,
            action_dim,
            noisy,
        )

    def forward(self, x):
        h = self.trunk(x)

        value = self.value(h)
        advantage = self.advantage(h)

        return (
            value
            + advantage
            - advantage.mean(dim=1, keepdim=True)
        )

    def reset_noise(self) -> None:
        if not self.noisy:
            return

        for module in self.modules():
            if isinstance(module, NoisyLinear):
                module.reset_noise()



class SumTree:
    def __init__(self, capacity: int):
        if capacity <= 0:
            raise ValueError("Replay capacity must be positive")

        self.requested_capacity = int(capacity)

        tree_capacity = 1

        while tree_capacity < capacity:
            tree_capacity *= 2

        self.capacity = tree_capacity

        self.tree = np.zeros(
            2 * self.capacity - 1,
            dtype=np.float64,
        )

        self.max_priority = 1.0

    def total(self) -> float:
        return float(self.tree[0])

    def update(self, index: int, priority: float) -> None:
        if not 0 <= index < self.requested_capacity:
            raise IndexError(
                f"SumTree index out of range: {index}"
            )

        priority = float(priority)

        if not math.isfinite(priority) or priority <= 0:
            priority = 1e-8

        tree_index = index + self.capacity - 1

        difference = (
            priority - self.tree[tree_index]
        )

        self.tree[tree_index] = priority

        while tree_index > 0:
            tree_index = (tree_index - 1) // 2
            self.tree[tree_index] += difference

        self.max_priority = max(
            self.max_priority,
            priority,
        )

    def get(self, value: float) -> tuple[int, float]:
        total = self.total()

        if not math.isfinite(total) or total <= 0:
            return -1, 0.0

        value = float(
            np.clip(
                value,
                0.0,
                np.nextafter(total, 0.0),
            )
        )

        tree_index = 0

        while tree_index < self.capacity - 1:
            left = 2 * tree_index + 1
            right = left + 1

            left_mass = self.tree[left]

            if value < left_mass:
                tree_index = left
            else:
                value -= left_mass
                tree_index = right

        index = tree_index - self.capacity + 1
        priority = float(self.tree[tree_index])

        if (
            index < 0
            or index >= self.requested_capacity
            or not math.isfinite(priority)
            or priority <= 0
        ):
            return -1, 0.0

        return index, priority



class ReplayStorage:
    """
    Common replay storage.

    discount stores gamma ** actual_n_step_horizon. It is not calculated from
    the configured maximum n-step horizon at training time.
    """

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        seed: int = 0,
    ):
        if capacity <= 0 or obs_dim <= 0:
            raise ValueError("Invalid replay dimensions")

        self.capacity = int(capacity)
        self.obs_dim = int(obs_dim)

        self.obs = np.zeros(
            (capacity, obs_dim),
            dtype=np.float32,
        )

        self.act = np.zeros(
            capacity,
            dtype=np.int64,
        )

        self.ret = np.zeros(
            capacity,
            dtype=np.float32,
        )

        self.nobs = np.zeros(
            (capacity, obs_dim),
            dtype=np.float32,
        )

        self.done = np.zeros(
            capacity,
            dtype=np.float32,
        )

        self.discount = np.zeros(
            capacity,
            dtype=np.float32,
        )

        self.ptr = 0
        self.size = 0

        self.rng = np.random.default_rng(seed)

    def push(
        self,
        obs,
        act,
        ret,
        nobs,
        done,
        discount,
    ) -> None:
        idx = self.ptr

        self.obs[idx] = obs
        self.act[idx] = act
        self.ret[idx] = ret
        self.nobs[idx] = nobs
        self.done[idx] = done
        self.discount[idx] = discount

        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def _batch(self, indices, weights):
        return (
            self.obs[indices],
            self.act[indices],
            self.ret[indices],
            self.nobs[indices],
            self.done[indices],
            self.discount[indices],
            indices,
            weights.astype(np.float32),
        )

    def _uniform_indices(self, batch):
        if self.size <= 0:
            raise RuntimeError(
                "Cannot sample an empty replay buffer"
            )

        return self.rng.integers(
            0,
            self.size,
            size=batch,
            dtype=np.int64,
        )

    def _base_state(self):
        return {
            "capacity": self.capacity,
            "obs_dim": self.obs_dim,
            "obs": self.obs.copy(),
            "act": self.act.copy(),
            "ret": self.ret.copy(),
            "nobs": self.nobs.copy(),
            "done": self.done.copy(),
            "discount": self.discount.copy(),
            "ptr": self.ptr,
            "size": self.size,
            "rng_state": self.rng.bit_generator.state,
        }

    def _load_base_state(self, state):
        if state["capacity"] != self.capacity:
            raise ValueError("Replay capacity differs from checkpoint")

        if state["obs_dim"] != self.obs_dim:
            raise ValueError("Replay observation dimension differs")

        for name in (
            "obs",
            "act",
            "ret",
            "nobs",
            "done",
            "discount",
        ):
            destination = getattr(self, name)
            source = np.asarray(state[name])

            if destination.shape != source.shape:
                raise ValueError(
                    f"Replay shape mismatch for {name}"
                )

            destination[...] = source

        self.ptr = int(state["ptr"])
        self.size = int(state["size"])

        if not 0 <= self.ptr < self.capacity:
            raise ValueError("Invalid replay pointer in checkpoint")

        if not 0 <= self.size <= self.capacity:
            raise ValueError("Invalid replay size in checkpoint")

        self.rng.bit_generator.state = state["rng_state"]


class UniformReplay(ReplayStorage):
    def sample(self, batch: int):
        if batch <= 0:
            raise ValueError("Batch size must be positive")

        if self.size < batch:
            raise RuntimeError("Insufficient replay samples")

        indices = self._uniform_indices(batch)

        weights = np.ones(
            batch,
            dtype=np.float32,
        )

        return self._batch(indices, weights)

    def state_dict(self):
        state = self._base_state()
        state["type"] = "uniform"
        return state

    def load_state_dict(self, state):
        if state.get("type") != "uniform":
            raise ValueError("Checkpoint replay type mismatch")

        self._load_base_state(state)


class PrioritizedReplay(ReplayStorage):
    def __init__(
        self,
        capacity,
        obs_dim,
        alpha=0.6,
        beta=0.4,
        beta_end=1.0,
        beta_steps=1_000_000,
        priority_epsilon=1e-6,
        priority_max=1e6,
        seed=0,
    ):
        super().__init__(
            capacity,
            obs_dim,
            seed=seed,
        )

        if alpha < 0:
            raise ValueError("PER alpha cannot be negative")

        if not 0 <= beta <= 1:
            raise ValueError("PER beta must be in [0, 1]")

        if not 0 <= beta_end <= 1:
            raise ValueError("PER beta_end must be in [0, 1]")

        if beta_steps <= 0:
            raise ValueError("PER beta_steps must be positive")

        self.alpha = float(alpha)
        self.beta = float(beta)
        self.beta_end = float(beta_end)
        self.beta_steps = int(beta_steps)

        self.priority_epsilon = float(priority_epsilon)
        self.priority_max = float(priority_max)

        self.tree = SumTree(capacity)
        self.sample_count = 0

    def push(
        self,
        obs,
        act,
        ret,
        nobs,
        done,
        discount,
    ) -> None:
        idx = self.ptr

        super().push(
            obs,
            act,
            ret,
            nobs,
            done,
            discount,
        )

        self.tree.update(
            idx,
            self.tree.max_priority,
        )

    def _fallback_sample(self, batch):
        indices = self._uniform_indices(batch)

        weights = np.ones(
            batch,
            dtype=np.float32,
        )

        return self._batch(indices, weights)

    def sample(self, batch: int):
        if batch <= 0:
            raise ValueError("Batch size must be positive")

        if self.size < batch:
            raise RuntimeError("Insufficient replay samples")

        total = self.tree.total()

        if not math.isfinite(total) or total <= 1e-12:
            return self._fallback_sample(batch)

        segment = total / batch

        if not math.isfinite(segment) or segment <= 0:
            return self._fallback_sample(batch)

        indices = np.empty(batch, dtype=np.int64)
        priorities = np.empty(batch, dtype=np.float64)

        invalid_sample = False

        for i in range(batch):
            value = (
                segment * i
                + self.rng.random() * segment
            )

            index, priority = self.tree.get(value)

            if (
                index < 0
                or index >= self.size
                or not math.isfinite(priority)
                or priority <= 0
            ):
                invalid_sample = True
                break

            indices[i] = index
            priorities[i] = priority

        if invalid_sample:
            return self._fallback_sample(batch)

        probabilities = priorities / total

        if (
            not np.all(np.isfinite(probabilities))
            or np.any(probabilities <= 0)
        ):
            return self._fallback_sample(batch)

        beta_fraction = min(
            1.0,
            self.sample_count / max(1, self.beta_steps),
        )

        beta = (
            self.beta
            + (self.beta_end - self.beta) * beta_fraction
        )

        weights = (
            self.size * probabilities
        ) ** (-beta)

        maximum_weight = float(np.max(weights))

        if (
            not math.isfinite(maximum_weight)
            or maximum_weight <= 0
        ):
            return self._fallback_sample(batch)

        weights /= maximum_weight

        self.sample_count += 1

        return self._batch(indices, weights)

    def update_priorities(self, indices, priorities) -> None:
        for index, raw_priority in zip(indices, priorities):
            raw = abs(float(raw_priority))

            if not math.isfinite(raw):
                raw = self.priority_max

            raw = np.clip(
                raw + self.priority_epsilon,
                self.priority_epsilon,
                self.priority_max,
            )

            transformed = float(raw ** self.alpha)

            if (
                not math.isfinite(transformed)
                or transformed <= 0
            ):
                transformed = self.priority_epsilon

            self.tree.update(
                int(index),
                transformed,
            )

    def state_dict(self):
        state = self._base_state()

        state.update(
            {
                "type": "prioritized",
                "alpha": self.alpha,
                "beta": self.beta,
                "beta_end": self.beta_end,
                "beta_steps": self.beta_steps,
                "priority_epsilon": self.priority_epsilon,
                "priority_max": self.priority_max,
                "tree": self.tree.tree.copy(),
                "tree_capacity": self.tree.capacity,
                "tree_max_priority": self.tree.max_priority,
                "sample_count": self.sample_count,
            }
        )

        return state

    def load_state_dict(self, state):
        if state.get("type") != "prioritized":
            raise ValueError("Checkpoint replay type mismatch")

        self._load_base_state(state)

        if state["tree_capacity"] != self.tree.capacity:
            raise ValueError("PER SumTree capacity mismatch")

        tree_array = np.asarray(state["tree"])

        if tree_array.shape != self.tree.tree.shape:
            raise ValueError("PER tree shape mismatch")

        if not np.all(np.isfinite(tree_array)):
            raise ValueError("Checkpoint contains invalid PER tree values")

        self.tree.tree[...] = tree_array

        self.tree.max_priority = float(
            state["tree_max_priority"]
        )

        self.sample_count = int(
            state["sample_count"]
        )


# ============================================================================
# Correct n-step transition collector
# ============================================================================

class NStepCollector:
    """
    Each collector belongs to one (environment, intersection) pair.

    Every queued element retains its own observation and next observation.
    At episode end, all remaining shortened returns are emitted separately.
    """

    def __init__(self, n_step: int, gamma: float):
        if n_step <= 0:
            raise ValueError("n_step must be positive")

        self.n = int(n_step)
        self.gamma = float(gamma)
        self.queue = deque()

    def push(
        self,
        obs,
        action,
        reward,
        next_obs,
        done,
        replay,
    ):
        item = (
            np.asarray(obs, dtype=np.float32).copy(),
            int(action),
            float(reward),
            np.asarray(next_obs, dtype=np.float32).copy(),
            bool(done),
        )

        self.queue.append(item)

        if len(self.queue) >= self.n:
            self._emit(
                replay,
                self.n,
            )

        if done:
            while self.queue:
                self._emit(
                    replay,
                    len(self.queue),
                )

    def _emit(self, replay, horizon: int):
        sequence = list(self.queue)[:horizon]

        if not sequence:
            return

        total_return = 0.0

        for k, item in enumerate(sequence):
            total_return += (
                (self.gamma ** k) * item[2]
            )

        actual_next_obs = sequence[-1][3]
        terminal = any(item[4] for item in sequence)

        actual_discount = self.gamma ** len(sequence)

        replay.push(
            sequence[0][0],
            sequence[0][1],
            total_return,
            actual_next_obs,
            float(terminal),
            actual_discount,
        )

        self.queue.popleft()

    def state_dict(self):
        return {
            "n": self.n,
            "gamma": self.gamma,
            "queue": list(self.queue),
        }

    def load_state_dict(self, state):
        if int(state["n"]) != self.n:
            raise ValueError("N-step collector horizon mismatch")

        if not math.isclose(
            float(state["gamma"]),
            self.gamma,
        ):
            raise ValueError("N-step collector gamma mismatch")

        self.queue = deque(state["queue"])



def fixed_time_policy(
    phases,
    elapsed,
    decision_steps,
    period=5,
):
    desired_phase = (
        decision_steps // period
    ) % 2

    return np.broadcast_to(
        desired_phase[:, None],
        phases.shape,
    ).copy()


def random_policy(
    sim: VecFlowSim,
    rng: np.random.Generator,
):
    mask = sim.valid_action_mask()

    flat_mask = mask.reshape(-1, sim.action_dim)

    actions = np.empty(
        len(flat_mask),
        dtype=np.int64,
    )

    for i, valid in enumerate(flat_mask):
        choices = np.flatnonzero(valid)
        actions[i] = int(rng.choice(choices))

    return actions.reshape(
        sim.num_envs,
        sim.n_inter,
    )


def max_pressure_policy(
    queues,
    phases,
    elapsed,
    min_green,
):
    north_south = (
        queues[..., 0]
        + queues[..., 1]
    )

    east_west = (
        queues[..., 2]
        + queues[..., 3]
    )

    desired_phase = np.where(
        east_west > north_south,
        1,
        np.where(
            north_south > east_west,
            0,
            phases,
        ),
    )

    can_switch = elapsed >= min_green

    return np.where(
        can_switch,
        desired_phase,
        phases,
    )


# ============================================================================
# Evaluation
# ============================================================================

def evaluate(
    sim: VecFlowSim,
    policy_fn: Callable | None,
    n_steps: int,
    device: torch.device,
    q_net: DuelingQNet | None = None,
    seed: int = 1000,
) -> dict[str, float]:
    """
    Evaluate one policy on one deterministic traffic seed.

    The simulator RNG is reset independently of the action-policy RNG.
    """

    if n_steps <= 0:
        raise ValueError("Evaluation steps must be positive")

    sim.rng = np.random.default_rng(seed)
    policy_rng = np.random.default_rng(seed + 1_000_003)

    obs = sim.reset()

    total_reward = 0.0
    total_queue = 0.0
    total_throughput = 0.0

    count_agents = 0

    original_mode = None

    if q_net is not None:
        original_mode = q_net.training
        q_net.eval()

    try:
        for _ in range(n_steps):
            if q_net is not None:
                with torch.no_grad():
                    flat_obs = torch.as_tensor(
                        obs.reshape(-1, sim.obs_dim),
                        dtype=torch.float32,
                        device=device,
                    )

                    q_values = q_net(flat_obs).view(
                        sim.num_envs,
                        sim.n_inter,
                        sim.action_dim,
                    ).cpu().numpy()

                mask = sim.valid_action_mask()

                actions = np.where(
                    mask,
                    q_values,
                    -1e9,
                ).argmax(axis=-1)

            else:
                if policy_fn is None:
                    raise ValueError(
                        "policy_fn is required when q_net is None"
                    )

                actions = policy_fn(
                    sim,
                    policy_rng,
                )

            obs, rewards, dones, infos = sim.step(actions)

            total_reward += float(rewards.sum())

            total_queue += float(
                infos["pressure"].sum()
            )

            total_throughput += float(
                infos["throughput"].sum()
            )

            count_agents += (
                sim.num_envs * sim.n_inter
            )

    finally:
        if q_net is not None:
            q_net.train(original_mode)

    queue_cells = (
        n_steps
        * sim.num_envs
        * sim.n_inter
        * sim.n_dir
    )

    return {
        "R": total_reward / max(1, count_agents),
        "Q": total_queue / max(1, queue_cells),
        "T": total_throughput / max(1, count_agents),
    }


def evaluate_multi_seed(
    sim: VecFlowSim,
    policy_fn: Callable | None,
    n_steps: int,
    device: torch.device,
    seeds: list[int],
    q_net: DuelingQNet | None = None,
) -> dict[str, float]:
    """
    Evaluate every policy on the same explicit list of traffic seeds.

    Standard deviations use sample standard deviation when more than one
    scenario is supplied.
    """

    if not seeds:
        raise ValueError("At least one evaluation seed is required")

    results = [
        evaluate(
            sim,
            policy_fn,
            n_steps,
            device,
            q_net=q_net,
            seed=int(seed),
        )
        for seed in seeds
    ]

    output = {}

    for metric in ("R", "Q", "T"):
        values = np.asarray(
            [result[metric] for result in results],
            dtype=np.float64,
        )

        output[metric] = float(values.mean())

        output[f"{metric}_std"] = float(
            values.std(ddof=1)
            if len(values) > 1
            else 0.0
        )

    return output


# ============================================================================
# Training utilities
# ============================================================================

def autoscale_args(args) -> int:
    """
    Keep logging and evaluation intervals inside short runs.

    target_update_steps is intentionally not scaled here: it is measured in
    gradient updates, not environment iterations.
    """

    total_iterations = max(
        1,
        math.ceil(args.total_steps / args.num_envs),
    )

    changes = []

    def clamp(name, maximum):
        old = getattr(args, name)
        new = min(old, max(1, maximum))

        if new != old:
            setattr(args, name, new)
            changes.append(f"{name}: {old}->{new}")

    if args.eval_every > 0:
        clamp(
            "eval_every",
            max(1, total_iterations // 5),
        )

    clamp(
        "log_every",
        max(1, total_iterations // 12),
    )

    clamp(
        "eps_decay_steps",
        max(1, args.total_steps),
    )

    if changes:
        print("[autoscale] " + ", ".join(changes))

    return total_iterations


def to_tensor(array, device):
    return torch.as_tensor(
        array,
        dtype=torch.float32,
        device=device,
    )


def checkpoint_signature(args, sim, flow_sha256):
    """
    Fields that determine replay/network/simulator compatibility.

    total_steps is omitted so a run can be extended when resuming.
    """

    keys = (
        "num_envs",
        "action_steps",
        "episode_decisions",
        "min_green",
        "queue_capacity",
        "dt",
        "discharge_rate",
        "w_pressure",
        "w_throughput",
        "w_switch",
        "hidden",
        "gamma",
        "n_step",
        "buffer_size",
        "noisy",
        "per",
        "per_alpha",
        "per_beta",
        "per_beta_end",
        "target_tau",
        "target_update_steps",
    )

    return {
        "flow_sha256": flow_sha256,
        "n_inter": sim.n_inter,
        "obs_dim": sim.obs_dim,
        "action_dim": sim.action_dim,
        **{
            key: getattr(args, key)
            for key in keys
        },
    }


def assert_checkpoint_compatible(saved, current):
    differences = []

    for key, current_value in current.items():
        saved_value = saved.get(key)

        if isinstance(current_value, float):
            equal = (
                saved_value is not None
                and math.isclose(
                    float(saved_value),
                    current_value,
                    rel_tol=1e-9,
                    abs_tol=1e-12,
                )
            )
        else:
            equal = saved_value == current_value

        if not equal:
            differences.append(
                f"{key}: checkpoint={saved_value!r}, "
                f"current={current_value!r}"
            )

    if differences:
        raise ValueError(
            "Checkpoint is incompatible with this run:\n  "
            + "\n  ".join(differences)
        )


def create_checkpoint(
    q_net,
    target_net,
    optimizer,
    replay,
    sim,
    collectors,
    states,
    ep_rewards,
    exploration_rng,
    args,
    signature,
    training_state,
):
    return {
        "format_version": 2,
        "signature": signature,
        "args": vars(args).copy(),

        "q_net": q_net.state_dict(),
        "target_net": target_net.state_dict(),
        "optimizer": optimizer.state_dict(),

        "replay": replay.state_dict(),
        "simulator": sim.state_dict(),

        "collectors": [
            [
                collector.state_dict()
                for collector in row
            ]
            for row in collectors
        ],

        "observation": states.copy(),
        "ep_rewards": ep_rewards.copy(),

        "exploration_rng": exploration_rng.bit_generator.state,
        "rng": capture_rng_state(),

        "training": training_state,
    }


def restore_checkpoint(
    checkpoint,
    q_net,
    target_net,
    optimizer,
    replay,
    sim,
    collectors,
    exploration_rng,
    signature,
):
    if checkpoint.get("format_version") != 2:
        raise ValueError(
            "Unsupported checkpoint format. "
            "This script expects format_version=2."
        )

    assert_checkpoint_compatible(
        checkpoint["signature"],
        signature,
    )

    q_net.load_state_dict(checkpoint["q_net"])
    target_net.load_state_dict(checkpoint["target_net"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    target_net.eval()

    replay.load_state_dict(checkpoint["replay"])
    sim.load_state_dict(checkpoint["simulator"])

    saved_collectors = checkpoint["collectors"]

    if len(saved_collectors) != len(collectors):
        raise ValueError("Collector environment count mismatch")

    for env_index, row in enumerate(collectors):
        if len(saved_collectors[env_index]) != len(row):
            raise ValueError("Collector intersection count mismatch")

        for inter_index, collector in enumerate(row):
            collector.load_state_dict(
                saved_collectors[env_index][inter_index]
            )

    exploration_rng.bit_generator.state = (
        checkpoint["exploration_rng"]
    )

    restore_rng_state(checkpoint["rng"])

    states = np.asarray(
        checkpoint["observation"],
        dtype=np.float32,
    )

    ep_rewards = np.asarray(
        checkpoint["ep_rewards"],
        dtype=np.float32,
    )

    return states, ep_rewards, checkpoint["training"]


def checkpoint_training_state(
    total_env_steps,
    iteration,
    gradient_steps,
    best_eval_R,
    best_eval_step,
    reward_window_ep,
    reward_window_dec,
    last_losses,
    last_qs,
    last_td,
):
    return {
        "total_env_steps": int(total_env_steps),
        "iteration": int(iteration),
        "gradient_steps": int(gradient_steps),
        "best_eval_R": float(best_eval_R),
        "best_eval_step": int(best_eval_step),
        "reward_window_ep": list(reward_window_ep),
        "reward_window_dec": list(reward_window_dec),
        "last_losses": list(last_losses),
        "last_qs": list(last_qs),
        "last_td": list(last_td),
    }


def save_resume_checkpoint(
    path,
    q_net,
    target_net,
    optimizer,
    replay,
    sim,
    collectors,
    states,
    ep_rewards,
    exploration_rng,
    args,
    signature,
    total_env_steps,
    iteration,
    gradient_steps,
    best_eval_R,
    best_eval_step,
    reward_window_ep,
    reward_window_dec,
    last_losses,
    last_qs,
    last_td,
):
    training_state = checkpoint_training_state(
        total_env_steps,
        iteration,
        gradient_steps,
        best_eval_R,
        best_eval_step,
        reward_window_ep,
        reward_window_dec,
        last_losses,
        last_qs,
        last_td,
    )

    payload = create_checkpoint(
        q_net,
        target_net,
        optimizer,
        replay,
        sim,
        collectors,
        states,
        ep_rewards,
        exploration_rng,
        args,
        signature,
        training_state,
    )

    atomic_torch_save(
        payload,
        path,
    )


# ============================================================================
# Training loop
# ============================================================================

def train(args, lock=None):
    args.noisy = not args.no_noisy
    args.per = not args.no_per

    seed_everything(args.seed)

    device = torch.device(
        args.device
        or (
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )
    )

    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    with open(args.flow_file, "r", encoding="utf-8") as file:
        flows = json.load(file)

    if not isinstance(flows, list) or not flows:
        raise ValueError(
            "The flow file must contain a non-empty JSON list"
        )

    flow_sha256 = flow_file_digest(args.flow_file)

    sim_cfg = SimConfig(
        dt=args.dt,
        discharge_rate=args.discharge_rate,
        action_steps=args.action_steps,
        episode_decisions=args.episode_decisions,
        min_green=args.min_green,
        queue_capacity=args.queue_capacity,
        w_pressure=args.w_pressure,
        w_throughput=args.w_throughput,
        w_switch=args.w_switch,
    )

    sim = VecFlowSim(
        flows,
        num_envs=args.num_envs,
        seed=args.seed,
        cfg=sim_cfg,
    )

    if sim.n_inter <= 0:
        raise ValueError(
            "The flow file contains no complete four-way intersections"
        )

    n_inter = sim.n_inter
    n_agents = args.num_envs * n_inter

    total_iterations = autoscale_args(args)

    grad_steps_per_iteration = (
        args.grad_steps
        if args.grad_steps > 0
        else max(1, args.num_envs // 8)
    )

    print(
        f"[init] intersections={n_inter} "
        f"envs={args.num_envs} "
        f"obs_dim={sim.obs_dim} "
        f"device={device}"
    )

    print(
        f"[init] demand={float(sim.ext_rate.sum()):.3f} veh/s "
        f"boundary_approaches={int(sim.is_boundary.sum())}/"
        f"{n_inter * 4}"
    )

    print(
        f"[init] env_steps={args.total_steps} "
        f"iterations={total_iterations} "
        f"agents={n_agents}"
    )

    print(
        f"[init] architecture=Dueling Double-DQN "
        f"NoisyNet={args.noisy} PER={args.per} "
        f"n_step={args.n_step}"
    )

    print(
        f"[init] gradient_updates_per_iteration="
        f"{grad_steps_per_iteration} "
        f"target_interval_gradient_steps={args.target_update_steps}"
    )

    # ------------------------------------------------------------------------
    # Networks and optimizer
    # ------------------------------------------------------------------------

    q_net = DuelingQNet(
        sim.obs_dim,
        sim.action_dim,
        args.hidden,
        noisy=args.noisy,
    ).to(device)

    target_net = DuelingQNet(
        sim.obs_dim,
        sim.action_dim,
        args.hidden,
        noisy=args.noisy,
    ).to(device)

    target_net.load_state_dict(
        q_net.state_dict()
    )

    target_net.eval()

    optimizer = optim.Adam(
        q_net.parameters(),
        lr=args.lr,
    )


    replay_seed = args.seed + 31_415

    if args.per:
        replay = PrioritizedReplay(
            args.buffer_size,
            sim.obs_dim,
            alpha=args.per_alpha,
            beta=args.per_beta,
            beta_end=args.per_beta_end,
            beta_steps=args.per_beta_steps,
            priority_epsilon=args.per_epsilon,
            priority_max=args.per_priority_max,
            seed=replay_seed,
        )
    else:
        replay = UniformReplay(
            args.buffer_size,
            sim.obs_dim,
            seed=replay_seed,
        )

    collectors = [
        [
            NStepCollector(
                args.n_step,
                args.gamma,
            )
            for _ in range(n_inter)
        ]
        for _ in range(args.num_envs)
    ]

    exploration_rng = np.random.default_rng(
        args.seed + 271_828
    )

    signature = checkpoint_signature(
        args,
        sim,
        flow_sha256,
    )

    # ------------------------------------------------------------------------
    # State initialization / resume
    # ------------------------------------------------------------------------

    states = sim.reset()

    total_env_steps = 0
    iteration = 0
    gradient_steps = 0

    ep_rewards = np.zeros(
        (args.num_envs, n_inter),
        dtype=np.float32,
    )

    reward_window_ep = deque(maxlen=50)
    reward_window_dec = deque(maxlen=200)

    last_losses = deque(maxlen=50)
    last_qs = deque(maxlen=50)
    last_td = deque(maxlen=500)

    best_eval_R = -float("inf")
    best_eval_step = 0

    if args.resume:
        print(f"[resume] loading {args.resume}")

        checkpoint = torch_load_checkpoint(
            args.resume,
            device,
        )

        (
            states,
            ep_rewards,
            saved_training,
        ) = restore_checkpoint(
            checkpoint,
            q_net,
            target_net,
            optimizer,
            replay,
            sim,
            collectors,
            exploration_rng,
            signature,
        )

        total_env_steps = int(
            saved_training["total_env_steps"]
        )

        iteration = int(
            saved_training["iteration"]
        )

        gradient_steps = int(
            saved_training["gradient_steps"]
        )

        best_eval_R = float(
            saved_training["best_eval_R"]
        )

        best_eval_step = int(
            saved_training["best_eval_step"]
        )

        reward_window_ep.extend(
            saved_training["reward_window_ep"]
        )

        reward_window_dec.extend(
            saved_training["reward_window_dec"]
        )

        last_losses.extend(
            saved_training["last_losses"]
        )

        last_qs.extend(
            saved_training["last_qs"]
        )

        last_td.extend(
            saved_training["last_td"]
        )

        print(
            f"[resume] env_steps={total_env_steps:,} "
            f"iterations={iteration:,} "
            f"gradient_steps={gradient_steps:,} "
            f"replay={replay.size:,}"
        )



    os.makedirs(
        os.path.dirname(os.path.abspath(args.ckpt)),
        exist_ok=True,
    )

    csv_exists = (
        args.resume is not None
        and os.path.exists(args.log_csv)
    )

    log_csv = open(
        args.log_csv,
        "a" if csv_exists else "w",
        newline="",
        encoding="utf-8",
    )

    writer = csv.writer(log_csv)

    if not csv_exists:
        writer.writerow(
            [
                "step",
                "iteration",
                "gradient_steps",
                "epsilon",
                "buffer_size",
                "loss",
                "mean_q",
                "td_abs_mean",
                "td_abs_p95",
                "avg_dec_R",
                "avg_ep_R",
                "sps",
                "eval_R",
                "eval_R_std",
                "eval_Q",
                "eval_Q_std",
                "eval_T",
                "eval_T_std",
                "baseline_gap",
                "fixed_R",
                "random_R",
                "max_pressure_R",
            ]
        )

        log_csv.flush()

    log_jsonl = None

    if args.log_jsonl:
        jsonl_exists = (
            args.resume is not None
            and os.path.exists(args.log_jsonl)
        )

        log_jsonl = open(
            args.log_jsonl,
            "a" if jsonl_exists else "w",
            encoding="utf-8",
        )

    tb_writer = None

    if args.tb_dir:
        try:
            from torch.utils.tensorboard import SummaryWriter

            tb_writer = SummaryWriter(
                log_dir=args.tb_dir
            )
        except Exception as exc:
            print(
                f"[tensorboard] unavailable: {exc}"
            )

    # ------------------------------------------------------------------------
    # Matched-seed baselines
    # ------------------------------------------------------------------------

    print("[eval] evaluating baselines on matched seeds")

    base_sim = VecFlowSim(
        flows,
        num_envs=max(
            1,
            min(args.num_envs, 32),
        ),
        seed=args.seed + 1,
        cfg=sim_cfg,
    )

    validation_seeds = [
        args.seed + 100_000 + i
        for i in range(args.eval_seeds)
    ]

    fixed_metrics = evaluate_multi_seed(
        base_sim,
        lambda s, r: fixed_time_policy(
            s.phases,
            s.elapsed,
            s.decision_steps,
            args.fix_period,
        ),
        args.eval_steps,
        device,
        validation_seeds,
    )

    random_metrics = evaluate_multi_seed(
        base_sim,
        random_policy,
        args.eval_steps,
        device,
        validation_seeds,
    )

    pressure_metrics = evaluate_multi_seed(
        base_sim,
        lambda s, r: max_pressure_policy(
            s.queues,
            s.phases,
            s.elapsed,
            args.min_green,
        ),
        args.eval_steps,
        device,
        validation_seeds,
    )

    fixed_R = fixed_metrics["R"]
    random_R = random_metrics["R"]
    max_pressure_R = pressure_metrics["R"]

    print(
        f"[baseline] fixed={fixed_R:+.4f} "
        f"random={random_R:+.4f} "
        f"max_pressure={max_pressure_R:+.4f}"
    )

    # Evaluation does not consume the training simulator RNG, replay RNG,
    # exploration RNG, or global Torch RNG. Training can now continue exactly
    # from its restored state.

    start_time = time.time()

    try:
        while total_env_steps < args.total_steps:
            iteration += 1

            epsilon_fraction = (
                total_env_steps
                / max(1, args.eps_decay_steps)
            )

            epsilon = max(
                args.eps_end,
                args.eps_start
                - (
                    args.eps_start - args.eps_end
                ) * epsilon_fraction,
            )



            action_mask = sim.valid_action_mask()

            with torch.no_grad():
                q_net.train()
                q_net.reset_noise()

                flat_states = torch.as_tensor(
                    states.reshape(-1, sim.obs_dim),
                    dtype=torch.float32,
                    device=device,
                )

                q_values = q_net(flat_states).view(
                    args.num_envs,
                    n_inter,
                    sim.action_dim,
                ).cpu().numpy()

            masked_q = np.where(
                action_mask,
                q_values,
                -1e9,
            )

            actions = masked_q.argmax(
                axis=-1
            ).reshape(-1)

            explore = (
                exploration_rng.random(n_agents) < epsilon
            )

            if np.any(explore):
                flat_mask = action_mask.reshape(
                    n_agents,
                    sim.action_dim,
                )

                random_actions = flat_mask.argmax(
                    axis=1
                )

                can_choose_both = (
                    flat_mask[:, 0]
                    & flat_mask[:, 1]
                )

                random_both = exploration_rng.integers(
                    0,
                    sim.action_dim,
                    size=n_agents,
                )

                random_actions = np.where(
                    can_choose_both,
                    random_both,
                    random_actions,
                )

                actions[explore] = random_actions[explore]

            actions = actions.reshape(
                args.num_envs,
                n_inter,
            )

            # ---------------------------------------------------------------
            # Environment transition
            # ---------------------------------------------------------------

            next_obs, rewards, dones, infos = sim.step(
                actions
            )

            total_env_steps += args.num_envs

            env_done = dones.astype(bool)

            # This is the post-action observation before auto-reset.
            transition_next_obs = infos[
                "terminal_observation"
            ]

            for env_index in range(args.num_envs):
                done_env = bool(
                    env_done[env_index]
                )

                for inter_index in range(n_inter):
                    collectors[env_index][inter_index].push(
                        states[env_index, inter_index],
                        int(actions[env_index, inter_index]),
                        float(rewards[env_index, inter_index]),
                        transition_next_obs[
                            env_index,
                            inter_index,
                        ],
                        done_env,
                        replay,
                    )

            # The reset observation is used for the next action.
            states = next_obs

            reward_window_dec.append(
                float(rewards.mean())
            )

            ep_rewards += rewards

            for env_index in np.flatnonzero(env_done):
                reward_window_ep.append(
                    float(ep_rewards[env_index].mean())
                )

                ep_rewards[env_index].fill(0.0)



            if replay.size >= max(
                args.batch_size,
                args.train_start,
            ):
                for _ in range(grad_steps_per_iteration):
                    (
                        batch_obs,
                        batch_act,
                        batch_ret,
                        batch_next_obs,
                        batch_done,
                        batch_discount,
                        indices,
                        importance_weights,
                    ) = replay.sample(
                        args.batch_size
                    )

                    obs_t = to_tensor(
                        batch_obs,
                        device,
                    )

                    act_t = torch.as_tensor(
                        batch_act,
                        dtype=torch.long,
                        device=device,
                    )

                    ret_t = to_tensor(
                        batch_ret,
                        device,
                    )

                    next_obs_t = to_tensor(
                        batch_next_obs,
                        device,
                    )

                    done_t = to_tensor(
                        batch_done,
                        device,
                    )

                    discount_t = to_tensor(
                        batch_discount,
                        device,
                    )

                    weights_t = to_tensor(
                        importance_weights,
                        device,
                    )

                    # Online prediction with a fresh NoisyNet sample.
                    q_net.train()
                    q_net.reset_noise()

                    current_q = q_net(
                        obs_t
                    ).gather(
                        1,
                        act_t.unsqueeze(1),
                    ).squeeze(1)

                    # -------------------------------------------------------
                    # Double-DQN target
                    # -------------------------------------------------------

                    with torch.no_grad():
                        phase_start = sim.n_dir * 2

                        next_phase = next_obs_t[
                            :,
                            phase_start:
                            phase_start + sim.action_dim,
                        ].argmax(dim=1)

                        if args.min_green <= 0:
                            can_switch = torch.ones_like(
                                next_phase,
                                dtype=torch.bool,
                            )
                        else:
                            can_switch = (
                                next_obs_t[
                                    :,
                                    phase_start + sim.action_dim,
                                ] >= 1.0 - 1e-6
                            )

                        next_action_mask = F.one_hot(
                            next_phase,
                            num_classes=sim.action_dim,
                        ).bool()

                        next_action_mask |= (
                            can_switch.unsqueeze(1)
                        )

             
                        was_training = q_net.training
                        q_net.eval()

                        next_online_q = q_net(
                            next_obs_t
                        ).masked_fill(
                            ~next_action_mask,
                            -torch.inf,
                        )

                        next_actions = next_online_q.argmax(
                            dim=1
                        )

                        q_net.train(was_training)

                        target_net.eval()

                        next_target_q = target_net(
                            next_obs_t
                        ).gather(
                            1,
                            next_actions.unsqueeze(1),
                        ).squeeze(1)

                        # Correct per-transition gamma**actual_horizon.
                        target_q = (
                            ret_t
                            + discount_t
                            * next_target_q
                            * (1.0 - done_t)
                        )

                    td_error = current_q - target_q

                    per_sample_loss = F.smooth_l1_loss(
                        current_q,
                        target_q,
                        reduction="none",
                    )

                    loss = (
                        weights_t * per_sample_loss
                    ).mean()

                    if not torch.isfinite(loss):
                        optimizer.zero_grad(set_to_none=True)

                        print(
                            "[warning] non-finite loss; "
                            "skipping this gradient update"
                        )

                        continue

                    optimizer.zero_grad(set_to_none=True)

                    loss.backward()

                    grad_norm = nn.utils.clip_grad_norm_(
                        q_net.parameters(),
                        args.max_grad_norm,
                    )

                    if not torch.isfinite(grad_norm):
                        optimizer.zero_grad(set_to_none=True)

                        print(
                            "[warning] non-finite gradient norm; "
                            "skipping optimizer step"
                        )

                        continue

                    optimizer.step()

                    gradient_steps += 1

                    if args.per:
                        replay.update_priorities(
                            indices,
                            td_error.detach().abs().cpu().numpy(),
                        )

                    last_losses.append(
                        float(loss.item())
                    )

                    last_qs.append(
                        float(current_q.detach().mean().item())
                    )

                    td_abs = (
                        td_error.detach().abs().cpu().numpy()
                    )

                    last_td.extend(
                        td_abs.tolist()
                    )

                    # Target update cadence is now based on optimizer steps.
                    if (
                        gradient_steps
                        % args.target_update_steps
                        == 0
                    ):
                        with torch.no_grad():
                            for target_param, online_param in zip(
                                target_net.parameters(),
                                q_net.parameters(),
                            ):
                                target_param.lerp_(
                                    online_param,
                                    args.target_tau,
                                )

            # ---------------------------------------------------------------
            # Evaluation
            # ---------------------------------------------------------------

            evaluation_due = (
                args.eval_every > 0
                and iteration % args.eval_every == 0
            )

            final_training_iteration = (
                total_env_steps >= args.total_steps
            )

            eval_metrics = {
                "R": float("nan"),
                "R_std": float("nan"),
                "Q": float("nan"),
                "Q_std": float("nan"),
                "T": float("nan"),
                "T_std": float("nan"),
            }

            if evaluation_due or final_training_iteration:
                eval_metrics = evaluate_multi_seed(
                    base_sim,
                    None,
                    args.eval_steps,
                    device,
                    validation_seeds,
                    q_net=q_net,
                )

                if eval_metrics["R"] > best_eval_R:
                    best_eval_R = eval_metrics["R"]
                    best_eval_step = total_env_steps

                    best_payload = {
                        "format_version": 1,
                        "q_net": q_net.state_dict(),
                        "args": vars(args).copy(),
                        "step": total_env_steps,
                        "gradient_steps": gradient_steps,
                        "eval_R": eval_metrics["R"],
                        "eval_R_std": eval_metrics["R_std"],
                        "eval_Q": eval_metrics["Q"],
                        "eval_T": eval_metrics["T"],
                        "validation_seeds": validation_seeds,
                    }

                    atomic_torch_save(
                        best_payload,
                        args.ckpt + ".best",
                    )



            logging_due = (
                iteration % args.log_every == 0
                or final_training_iteration
            )

            if logging_due:
                elapsed = time.time() - start_time

                steps_this_run = max(
                    1,
                    total_env_steps
                    - (
                        int(args.resume_step)
                        if hasattr(args, "resume_step")
                        else 0
                    ),
                )

                speed = steps_this_run / max(
                    elapsed,
                    1e-6,
                )

                remaining = max(
                    0,
                    args.total_steps - total_env_steps,
                )

                eta = remaining / max(
                    speed,
                    1e-6,
                )

                avg_dec = (
                    float(np.mean(reward_window_dec))
                    if reward_window_dec
                    else float("nan")
                )

                avg_ep = (
                    float(np.mean(reward_window_ep))
                    if reward_window_ep
                    else float("nan")
                )

                loss_avg = (
                    float(np.mean(last_losses))
                    if last_losses
                    else float("nan")
                )

                q_avg = (
                    float(np.mean(last_qs))
                    if last_qs
                    else float("nan")
                )

                td_mean = (
                    float(np.mean(last_td))
                    if last_td
                    else float("nan")
                )

                td_p95 = (
                    float(np.percentile(last_td, 95))
                    if last_td
                    else float("nan")
                )

                baseline_gap = (
                    eval_metrics["R"]
                    - max(fixed_R, random_R, max_pressure_R)
                    if math.isfinite(eval_metrics["R"])
                    else float("nan")
                )

                writer.writerow(
                    [
                        total_env_steps,
                        iteration,
                        gradient_steps,
                        f"{epsilon:.6f}",
                        replay.size,
                        f"{loss_avg:.7f}",
                        f"{q_avg:.6f}",
                        f"{td_mean:.6f}",
                        f"{td_p95:.6f}",
                        f"{avg_dec:.6f}",
                        f"{avg_ep:.6f}",
                        f"{speed:.3f}",
                        f"{eval_metrics['R']:.6f}",
                        f"{eval_metrics['R_std']:.6f}",
                        f"{eval_metrics['Q']:.6f}",
                        f"{eval_metrics['Q_std']:.6f}",
                        f"{eval_metrics['T']:.6f}",
                        f"{eval_metrics['T_std']:.6f}",
                        f"{baseline_gap:.6f}",
                        f"{fixed_R:.6f}",
                        f"{random_R:.6f}",
                        f"{max_pressure_R:.6f}",
                    ]
                )

                log_csv.flush()

                log_record = {
                    "step": total_env_steps,
                    "iteration": iteration,
                    "gradient_steps": gradient_steps,
                    "epsilon": epsilon,
                    "buffer_size": replay.size,
                    "loss": loss_avg,
                    "mean_q": q_avg,
                    "td_abs_mean": td_mean,
                    "td_abs_p95": td_p95,
                    "avg_dec_R": avg_dec,
                    "avg_ep_R": avg_ep,
                    "sps": speed,
                    "eval": eval_metrics,
                    "baseline_gap": baseline_gap,
                    "fixed_R": fixed_R,
                    "random_R": random_R,
                    "max_pressure_R": max_pressure_R,
                }

                if log_jsonl:
                    log_jsonl.write(
                        json.dumps(log_record, allow_nan=True)
                        + "\n"
                    )

                    log_jsonl.flush()

                if tb_writer is not None:
                    tb_writer.add_scalar(
                        "train/reward_decision",
                        avg_dec,
                        total_env_steps,
                    )

                    tb_writer.add_scalar(
                        "train/loss",
                        loss_avg,
                        total_env_steps,
                    )

                    tb_writer.add_scalar(
                        "train/mean_q",
                        q_avg,
                        total_env_steps,
                    )

                    tb_writer.add_scalar(
                        "train/td_abs_mean",
                        td_mean,
                        total_env_steps,
                    )

                    tb_writer.add_scalar(
                        "train/td_abs_p95",
                        td_p95,
                        total_env_steps,
                    )

                    tb_writer.add_scalar(
                        "train/gradient_steps",
                        gradient_steps,
                        total_env_steps,
                    )

                    if math.isfinite(eval_metrics["R"]):
                        tb_writer.add_scalar(
                            "eval/reward_mean",
                            eval_metrics["R"],
                            total_env_steps,
                        )

                        tb_writer.add_scalar(
                            "eval/reward_std",
                            eval_metrics["R_std"],
                            total_env_steps,
                        )

                        tb_writer.add_scalar(
                            "eval/queue_mean",
                            eval_metrics["Q"],
                            total_env_steps,
                        )

                        tb_writer.add_scalar(
                            "eval/throughput_mean",
                            eval_metrics["T"],
                            total_env_steps,
                        )

                print(
                    f"[{total_env_steps:>9,}/{args.total_steps:,}] "
                    f"iter={iteration:<7} "
                    f"grad={gradient_steps:<9} "
                    f"eps={epsilon:.3f} "
                    f"loss={loss_avg:9.4f} "
                    f"R_dec={avg_dec:+9.4f} "
                    f"R_ep={avg_ep:+9.4f} "
                    f"buf={replay.size:>8,} "
                    f"sps={speed:8.1f} "
                    f"ETA={eta:8.1f}s"
                    + (
                        f" eval={eval_metrics['R']:+.4f}"
                        f" +/- {eval_metrics['R_std']:.4f}"
                        if math.isfinite(eval_metrics["R"])
                        else ""
                    )
                )

                if lock is not None:
                    # Updating file metadata also confirms the run is active.
                    lock.fp.flush()

            # ---------------------------------------------------------------
            # Periodic resumable checkpoint
            # ---------------------------------------------------------------

            if (
                args.ckpt_every > 0
                and iteration % args.ckpt_every == 0
            ):
                print(
                    f"[checkpoint] saving recovery state "
                    f"at env step {total_env_steps:,}"
                )

                save_resume_checkpoint(
                    args.ckpt,
                    q_net,
                    target_net,
                    optimizer,
                    replay,
                    sim,
                    collectors,
                    states,
                    ep_rewards,
                    exploration_rng,
                    args,
                    signature,
                    total_env_steps,
                    iteration,
                    gradient_steps,
                    best_eval_R,
                    best_eval_step,
                    reward_window_ep,
                    reward_window_dec,
                    last_losses,
                    last_qs,
                    last_td,
                )

        # Final full recovery checkpoint
    

        save_resume_checkpoint(
            args.ckpt,
            q_net,
            target_net,
            optimizer,
            replay,
            sim,
            collectors,
            states,
            ep_rewards,
            exploration_rng,
            args,
            signature,
            total_env_steps,
            iteration,
            gradient_steps,
            best_eval_R,
            best_eval_step,
            reward_window_ep,
            reward_window_dec,
            last_losses,
            last_qs,
            last_td,
        )

        print(f"[done] recovery checkpoint: {args.ckpt}")
        print(f"[done] best policy checkpoint: {args.ckpt}.best")
        print(f"[done] best validation reward: {best_eval_R:+.5f}")
        print(f"[done] best validation step: {best_eval_step:,}")

        # --------------------------------------------------------------------
        # Final held-out evaluation
        # --------------------------------------------------------------------

        test_seeds = [
            args.seed + 900_000 + i
            for i in range(args.eval_seeds)
        ]

        print("[final] evaluating held-out traffic scenarios")

        test_fixed = evaluate_multi_seed(
            base_sim,
            lambda s, r: fixed_time_policy(
                s.phases,
                s.elapsed,
                s.decision_steps,
                args.fix_period,
            ),
            args.eval_steps,
            device,
            test_seeds,
        )

        test_random = evaluate_multi_seed(
            base_sim,
            random_policy,
            args.eval_steps,
            device,
            test_seeds,
        )

        test_pressure = evaluate_multi_seed(
            base_sim,
            lambda s, r: max_pressure_policy(
                s.queues,
                s.phases,
                s.elapsed,
                args.min_green,
            ),
            args.eval_steps,
            device,
            test_seeds,
        )

        test_agent = evaluate_multi_seed(
            base_sim,
            None,
            args.eval_steps,
            device,
            test_seeds,
            q_net=q_net,
        )

        print("\n" + "=" * 76)
        print("HELD-OUT POLICY COMPARISON")
        print("Mean per-intersection decision reward; higher is better")
        print("=" * 76)

        for name, metrics in (
            ("Fixed-time", test_fixed),
            ("Random", test_random),
            ("Max-pressure", test_pressure),
            ("Dueling Double-DQN", test_agent),
        ):
            print(
                f"{name:<24}"
                f"{metrics['R']:+10.5f}"
                f" +/- {metrics['R_std']:.5f}"
                f"    queue={metrics['Q']:.4f}"
                f"    throughput={metrics['T']:.4f}"
            )

        strongest_baseline = max(
            test_fixed["R"],
            test_random["R"],
            test_pressure["R"],
        )

        print("-" * 76)

        print(
            "DQN held-out gap against strongest baseline: "
            f"{test_agent['R'] - strongest_baseline:+.5f}"
        )

        print("=" * 76)

    except KeyboardInterrupt:
        print(
            "\n[interrupt] writing recovery checkpoint..."
        )

        save_resume_checkpoint(
            args.ckpt,
            q_net,
            target_net,
            optimizer,
            replay,
            sim,
            collectors,
            states,
            ep_rewards,
            exploration_rng,
            args,
            signature,
            total_env_steps,
            iteration,
            gradient_steps,
            best_eval_R,
            best_eval_step,
            reward_window_ep,
            reward_window_dec,
            last_losses,
            last_qs,
            last_td,
        )

        print(
            f"[interrupt] saved recovery state to {args.ckpt}"
        )

        raise

    finally:
        if log_jsonl is not None:
            log_jsonl.close()

        log_csv.close()

        if tb_writer is not None:
            tb_writer.close()




def plot_training_curves(
    csv_path,
    out_png="training_curves.png",
    smooth=0.85,
):
    try:
        import pandas as pd
        import matplotlib

        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

    except Exception as exc:
        print(f"[plot] skipped: {exc}")
        return

    if not os.path.exists(csv_path):
        print(f"[plot] log does not exist: {csv_path}")
        return

    frame = pd.read_csv(csv_path)

    if frame.empty:
        print("[plot] no data to plot")
        return

    def column(name):
        if name in frame.columns:
            return frame[name]

        return pd.Series(
            np.nan,
            index=frame.index,
        )

    def ema(values, alpha):
        output = []
        previous = None

        for value in values:
            if pd.isna(value):
                output.append(
                    previous if previous is not None else np.nan
                )
                continue

            previous = (
                value
                if previous is None
                else alpha * previous + (1 - alpha) * value
            )

            output.append(previous)

        return output

    fig, axes = plt.subplots(
        2,
        3,
        figsize=(17, 9),
    )

    fig.suptitle(
        f"Traffic signal DQN training: {os.path.basename(csv_path)}",
        fontsize=14,
    )

    step = column("step")

    reward = column("avg_dec_R")

    axes[0, 0].plot(
        step,
        reward,
        alpha=0.25,
        label="raw",
    )

    axes[0, 0].plot(
        step,
        ema(reward, smooth),
        linewidth=2,
        label="EMA",
    )

    axes[0, 0].set_title("Training reward")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    # Loss
    axes[0, 1].plot(
        step,
        column("loss"),
    )

    axes[0, 1].set_title("TD loss")
    axes[0, 1].grid(alpha=0.3)

    # Q estimates
    axes[0, 2].plot(
        step,
        column("mean_q"),
    )

    axes[0, 2].set_title("Mean Q value")
    axes[0, 2].grid(alpha=0.3)

    # Evaluation reward and baselines
    axes[1, 0].plot(
        step,
        column("eval_R"),
        marker="o",
        markersize=3,
        label="DQN validation",
    )

    for name, col in (
        ("Fixed-time", "fixed_R"),
        ("Random", "random_R"),
        ("Max-pressure", "max_pressure_R"),
    ):
        values = column(col).dropna()

        if len(values):
            axes[1, 0].axhline(
                float(values.iloc[-1]),
                linestyle="--",
                label=name,
            )

    axes[1, 0].set_title("Validation reward and baselines")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    # Queue
    axes[1, 1].plot(
        step,
        column("eval_Q"),
        marker="o",
        markersize=3,
    )

    axes[1, 1].set_title("Evaluation queue per approach")
    axes[1, 1].grid(alpha=0.3)

    # TD errors
    axes[1, 2].plot(
        step,
        column("td_abs_mean"),
        label="mean absolute TD",
    )

    axes[1, 2].plot(
        step,
        column("td_abs_p95"),
        label="95th percentile",
    )

    axes[1, 2].set_title("TD-error distribution")
    axes[1, 2].legend(fontsize=8)
    axes[1, 2].grid(alpha=0.3)

    for axis in axes.flat:
        axis.set_xlabel("Environment steps")

    fig.tight_layout()

    os.makedirs(
        os.path.dirname(os.path.abspath(out_png)),
        exist_ok=True,
    )

    fig.savefig(
        out_png,
        dpi=140,
    )

    plt.close(fig)

    print(f"[plot] saved {out_png}")


# CLI

def resolve_flow_file(path: str) -> str:
    expanded = os.path.expanduser(path)

    if os.path.isfile(expanded):
        return expanded

    basename = os.path.basename(
        expanded.replace("\\", "/")
    )

    if os.path.isfile(basename):
        print(
            f"[warning] {expanded!r} not found; "
            f"using {basename!r} in the current directory"
        )

        return basename

    raise FileNotFoundError(
        f"Flow file not found: {expanded!r}\n"
        f"Current directory: {os.getcwd()}"
    )


def validate_args(args):
    positive_integers = (
        "num_envs",
        "total_steps",
        "action_steps",
        "episode_decisions",
        "batch_size",
        "buffer_size",
        "train_start",
        "n_step",
        "hidden",
        "log_every",
        "target_update_steps",
        "eval_steps",
        "eval_seeds",
        "fix_period",
        "per_beta_steps",
    )

    for name in positive_integers:
        value = getattr(args, name)

        if value <= 0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be positive"
            )

    if args.buffer_size < args.batch_size:
        raise ValueError(
            "--buffer-size must be at least --batch-size"
        )

    if args.train_start > args.buffer_size:
        raise ValueError(
            "--train-start cannot exceed --buffer-size"
        )

    if args.grad_steps < 0:
        raise ValueError("--grad-steps cannot be negative")

    if args.ckpt_every < 0:
        raise ValueError("--ckpt-every cannot be negative")

    if args.eval_every < 0:
        raise ValueError("--eval-every cannot be negative")

    if args.min_green < 0:
        raise ValueError("--min-green cannot be negative")

    for name in (
        "dt",
        "discharge_rate",
        "queue_capacity",
        "lr",
        "max_grad_norm",
        "per_priority_max",
        "per_epsilon",
    ):
        value = getattr(args, name)

        if not math.isfinite(value) or value <= 0:
            raise ValueError(
                f"--{name.replace('_', '-')} must be finite and positive"
            )

    if not 0 <= args.gamma <= 1:
        raise ValueError("--gamma must be in [0, 1]")

    if not (
        0 <= args.eps_end <= args.eps_start <= 1
    ):
        raise ValueError(
            "Epsilon must satisfy "
            "0 <= --eps-end <= --eps-start <= 1"
        )

    if not 0 < args.target_tau <= 1:
        raise ValueError("--target-tau must be in (0, 1]")

    if not 0 <= args.per_alpha:
        raise ValueError("--per-alpha cannot be negative")

    if not 0 <= args.per_beta <= 1:
        raise ValueError("--per-beta must be in [0, 1]")

    if not 0 <= args.per_beta_end <= 1:
        raise ValueError("--per-beta-end must be in [0, 1]")

    if not 0 < args.plot_smooth < 1:
        raise ValueError("--plot-smooth must be in (0, 1)")

    if args.log_every <= 0:
        raise ValueError("--log-every must be positive")


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    # Simulator
    parser.add_argument(
        "--flow-file",
        default="flow_3_4.json",
    )

    parser.add_argument(
        "--action-steps",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--episode-decisions",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--discharge-rate",
        type=float,
        default=2.0,
    )

    parser.add_argument(
        "--dt",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--min-green",
        type=int,
        default=2,
    )

    parser.add_argument(
        "--queue-capacity",
        type=float,
        default=40.0,
    )

    parser.add_argument(
        "--w-pressure",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--w-throughput",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--w-switch",
        type=float,
        default=0.5,
    )

    # Training
    parser.add_argument(
        "--num-envs",
        type=int,
        default=210,
    )

    parser.add_argument(
        "--total-steps",
        type=int,
        default=1_000_000,
        help="Total vector environment steps",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--buffer-size",
        type=int,
        default=200_000,
    )

    parser.add_argument(
        "--train-start",
        type=int,
        default=10_000,
    )

    parser.add_argument(
        "--grad-steps",
        type=int,
        default=0,
        help="Gradient updates per vector iteration; 0 selects automatically",
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
    )

    parser.add_argument(
        "--gamma",
        type=float,
        default=0.99,
    )

    parser.add_argument(
        "--hidden",
        type=int,
        default=128,
    )

    parser.add_argument(
        "--max-grad-norm",
        type=float,
        default=10.0,
    )

    # Exploration
    parser.add_argument(
        "--eps-start",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--eps-end",
        type=float,
        default=0.05,
    )

    parser.add_argument(
        "--eps-decay-steps",
        type=int,
        default=300_000,
    )

    # Target network
    parser.add_argument(
        "--target-update-steps",
        type=int,
        default=1_000,
        help="Target updates are scheduled in optimizer steps",
    )

    parser.add_argument(
        "--target-tau",
        type=float,
        default=0.005,
    )

    # Network/replay toggles
    parser.add_argument(
        "--no-noisy",
        action="store_true",
    )

    parser.add_argument(
        "--no-per",
        action="store_true",
    )

    # PER
    parser.add_argument(
        "--per-alpha",
        type=float,
        default=0.6,
    )

    parser.add_argument(
        "--per-beta",
        type=float,
        default=0.4,
    )

    parser.add_argument(
        "--per-beta-end",
        type=float,
        default=1.0,
    )

    parser.add_argument(
        "--per-beta-steps",
        type=int,
        default=1_000_000,
    )

    parser.add_argument(
        "--per-epsilon",
        type=float,
        default=1e-6,
    )

    parser.add_argument(
        "--per-priority-max",
        type=float,
        default=1e6,
    )

    # N-step
    parser.add_argument(
        "--n-step",
        type=int,
        default=3,
    )

    # Evaluation
    parser.add_argument(
        "--eval-every",
        type=int,
        default=200,
    )

    parser.add_argument(
        "--eval-steps",
        type=int,
        default=100,
    )

    parser.add_argument(
        "--eval-seeds",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--fix-period",
        type=int,
        default=5,
    )

    # Logging
    parser.add_argument(
        "--log-every",
        type=int,
        default=50,
    )

    parser.add_argument(
        "--log-csv",
        default="train_log.csv",
    )

    parser.add_argument(
        "--log-jsonl",
        default=None,
    )

    parser.add_argument(
        "--tb-dir",
        default=None,
    )

    # Checkpointing
    parser.add_argument(
        "--ckpt",
        default="final.pt",
    )

    parser.add_argument(
        "--ckpt-every",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--resume",
        default=None,
        help="Path to a full recovery checkpoint",
    )

    # Plotting
    parser.add_argument(
        "--plot-after",
        action="store_true",
    )

    parser.add_argument(
        "--plot-out",
        default=None,
    )

    parser.add_argument(
        "--plot-smooth",
        type=float,
        default=0.85,
    )

    # Runtime
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    try:
        validate_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    return args


# ============================================================================
# Main
# ============================================================================

def main():
    args = parse_args()

    if args.dry_run:
        args.num_envs = min(8, args.num_envs)
        args.total_steps = min(2_000, args.total_steps)

        args.train_start = min(
            200,
            args.train_start,
        )

        args.batch_size = min(
            64,
            args.batch_size,
        )

        args.log_every = 5
        args.eval_every = 50
        args.eval_steps = 30
        args.eval_seeds = min(2, args.eval_seeds)
        args.grad_steps = 2

        args.ckpt = "dry_run.pt"
        args.log_csv = "dry_run_log.csv"
        args.log_jsonl = "dry_run_log.jsonl"

        args.target_update_steps = 10
        args.eps_decay_steps = max(
            1,
            args.total_steps,
        )

        print("[dry-run] small-run settings applied")

    args.flow_file = resolve_flow_file(
        args.flow_file
    )

    lock_path = (
        os.path.splitext(args.ckpt)[0]
        + ".lock"
    )

    lock = TrainingLock(lock_path)

    try:
        with lock:
            train(
                args,
                lock=lock,
            )

    except KeyboardInterrupt:
        print("\n[stopped] training interrupted")

    if args.plot_after:
        output = (
            args.plot_out
            or (
                os.path.splitext(args.ckpt)[0]
                + "_curves.png"
            )
        )

        plot_training_curves(
            args.log_csv,
            out_png=output,
            smooth=args.plot_smooth,
        )


if __name__ == "__main__":
    main()
