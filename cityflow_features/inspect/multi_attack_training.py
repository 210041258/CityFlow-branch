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
  5. Attack-factor encoding reaches the action-space threshold: when f exceeds
     the threshold the action switches (1), otherwise holds (0); the action
     space mask enforces min-green.
  6. RewardCalculator scores every step; results aggregate to CSV + console.

Runnable as a script or importable (`run_multi_attack_training`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

# multi_sim / action_space / reward_calculator use bare module imports, so the
# package directory must be importable on sys.path. The `cityflow_features.*`
# imports need the repo root (parent of the package) on sys.path.
_INSPECT_DIR = Path(__file__).resolve().parent
_PKG_DIR = _INSPECT_DIR.parent            # .../cityflow_features
_REPO_ROOT = _PKG_DIR.parent              # .../CityFlow-branch-master
for _p in (str(_PKG_DIR), str(_REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cityflow_features.dataset import SimulationConfig, DatagramGenerator
from cityflow_features.run import (
    DQNConfig,
    DQNController,
    MockTrafficSimulator,
    TrafficSignalEnv,
)
from cityflow_features.v2x_communication import V2XCommunication
from cityflow_features.v2v_communication import V2VCommunication
from cityflow_features.object_closure_parameters import ObjectClosureParameters
from cityflow_features.congestion_state_space import CongestionStateSpace
from cityflow_features.traffic_control_algorithm import TrafficControlAlgorithm
from cityflow_features.reward_calculator import RewardCalculator
from cityflow_features.action_space import ActionSpace
from multi_sim import MultiSimulator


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
    return base, [tuned]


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


def green_fraction(phases: List[int]) -> float:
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
    return min(1.0, max(0.0, weighted))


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

    The recap is the weighted blend:
        recap = w_red * reduction + w_rew * reward_norm + w_cong * (1 - severe)
    Returns a dict with the components, the weighted recap, and the suggested
    feedback adjustments (threshold delta, epsilon multiplier).
    """
    red = min(1.0, max(0.0, attack_reduction_frac))
    rew = min(1.0, max(0.0, 0.5 + reward_avg_return / (2.0 * reward_scale)))
    cong = min(1.0, max(0.0, 1.0 - congestion_severe_frac))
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
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _build_multi_sim(num_intersections: int, seed: int) -> MultiSimulator:
    """Split intersections across two child mock simulators."""
    half = max(1, num_intersections // 2)
    ids_a = [f"int_{i}" for i in range(half)]
    ids_b = [f"int_{i}" for i in range(half, num_intersections)]
    children = []
    if ids_a:
        children.append((MockTrafficSimulator(len(ids_a), 4, seed=seed), ids_a))
    if ids_b:
        children.append((MockTrafficSimulator(len(ids_b), 4, seed=seed + 1), ids_b))
    return MultiSimulator(num_intersections, children)


def _tile(values: List[float], n: int) -> List[float]:
    """Tile/crop a per-intersection list to length n (for scale > dataset)."""
    if not values:
        return [0.0] * n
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

    The real DQN agent controls ``agent_ratio`` fraction of the intersections;
    the remaining ``1 - agent_ratio`` are handled by the non-MARL algorithm.
    A higher agent ratio means more of the attack is mitigated by the learned
    agent, so the residual attack fraction drops.

    When ``episodes`` > 1 the agent trains across episodes and the model recap
    formula feeds back to adjust the attack threshold (and exploration) between
    episodes, so later episodes improve on earlier ones.
    """
    rows = _read_rows(dataset_path)[:max_steps]
    n_total = num_intersections
    n_agent = max(1, int(round(agent_ratio * n_total)))
    n_agent = min(n_agent, n_total)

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
    dqn = DQNController(dqn_cfg, n_agent, np.random.default_rng(seed))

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
            obs, _ = env.reset(seed=seed + episode)
            ep_reward_return = 0.0
            ep_steps = 0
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
                # exposure = attack pressure weighted by the algorithm-only share
                exposure = attack_pressure * (1.0 - agent_ratio)
                exposure_sum += exposure

                # --- algorithm control (dataset feedback) for ALL intersections ---
                algo_phases = []
                for i in range(n_total):
                    q_i = queues[i] if i < len(queues) else total_queue / n_total
                    ns = q_i * (0.5 + 0.5 * math.sin(step / 10.0 + i))
                    ew = q_i - ns
                    ph, _dur = algo.control_signal(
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
                masks = action_space.get_action_mask(
                    env._current_phase,
                    [env._phase_hold_steps[i] >= env.min_green_steps
                     for i in range(n_total)],
                )
                # When the encoded attack pressure reaches the (recap-tuned)
                # threshold, the action space emits a phase-switch action.
                threshold_action = []
                for i in range(n_total):
                    if attack_pressure >= thr:
                        target = (env._current_phase[i] + 1) % 4
                        threshold_action.append(
                            target if target in masks[i] else masks[i][0])
                    else:
                        threshold_action.append(env._current_phase[i])
                threshold_switches += sum(
                    1 for i in range(n_total)
                    if threshold_action[i] != env._current_phase[i]
                )

                # --- DQN policy step on the agent-controlled share only ---
                agent_queues = [float(q) for q in queues[:n_agent]]
                agent_arrivals = [max(0.0, q) for q in agent_queues]
                dqn_res = dqn.update(
                    queues=agent_queues,
                    arrivals=agent_arrivals,
                    capacity=1.0,
                    latency_ms=latency_ms,
                    channel_load=min(1.0, load_ratio),
                    attack_injected=(attack_pressure >= thr),
                    valid=valid,
                    step=step,
                )
                dqn_return += float(dqn_res["reward"])
                switches_total += int(dqn_res["switches"])

                # --- policy/algorithm controlling ---
                applied = []
                for i in range(n_total):
                    if i < n_agent:
                        if threshold_action[i] != env._current_phase[i]:
                            applied.append(threshold_action[i])
                        elif dqn_res["actions"][i] == 1:
                            applied.append((env._current_phase[i] + 1) % 4)
                        else:
                            applied.append(env._current_phase[i])
                    else:
                        applied.append(algo_phases[i] % 4)

                action_space.validate(threshold_action)
                _, _, _, truncated, info = env.step(applied)

                # --- fractional attack reduction (real agent mitigates share) ---
                reduction = attack_pressure * agent_ratio
                reduction_sum += reduction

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
                dist = congestion.get_metrics().get("congestion_state_distribution", {})
                ep_severe = dist.get(4, 0) / max(1, ep_steps)
                ep_mean_pressure = (attack_pressure_sum / total_steps) if total_steps else 0.0
                ep_reduction_frac = agent_ratio  # agent share neutralizes this fraction
                ep_reward_avg = ep_reward_return / max(1, ep_steps)
                recap = recap_formula(ep_reduction_frac, ep_reward_avg, ep_severe)
                recap_sum += recap["recap"]
                recap_reward_norm_sum += recap["reward_norm"]
                recap_congestion_sum += recap["congestion"]
                # apply feedback to the live threshold for the next episode
                thr = min(1.0, max(0.0, thr + recap["threshold_delta"]))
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
    severe_frac = dist.get(4, 0) / n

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