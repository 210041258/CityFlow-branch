#!/usr/bin/env python3
"""
Pre-training pipeline gate for multi_attack_training.py
=======================================================

WHY THIS EXISTS
---------------
A previous bug let ``run_multi_attack_training`` start on a broken pipeline.
The only validation of an episode's trajectory inspected *phase values* alone
(are they in 0..3? do they switch?). That check passed even when:

  - queues were frozen (the env never advanced);
  - attack pressure was constant (the encoder was a stub, not wired to the row);
  - saturation X was NaN / negative;
  - the reward channel was dead;
  - phase flips violated min-green.

because none of those are phases. Hours of DQN compute were then spent on
garbage episodes before anybody noticed.

This module is the gate. Call ``run_pipeline_gate`` (or ``assert_pipeline_ok``)
BEFORE ``run_multi_attack_training``. It:

  1. smoke-tests every pure-Python formula and the attack-factor encoder;
  2. smoke-tests every pluggable component (dataset generator, multi-sim, env,
     action space, reward, V2X/V2V, closure, congestion, algorithm, DQN);
  3. runs one SHORT episode per attack and records a FULL trajectory
     (queues, effective phases, requested phases, saturation, green fraction,
     safe gap, attack pressure, live threshold, min-green flags, threshold
     flag, DQN action, reward, datagram validity, SNR, latency) -- not just
     phases;
  4. asserts trajectory invariants that phases alone cannot express (see
     ``check_trajectory``);
  5. returns a ``PipelineReport`` and raises ``PipelineCheckError`` on any
     failure, so the real training never starts on a broken pipeline.

Run
---
    python test_pipeline_multi_attack.py                 # full pre-flight gate
    python test_pipeline_multi_attack.py --quick         # one attack, 8 steps
    python test_pipeline_multi_attack.py --attacks jamming,dos
    pytest test_pipeline_multi_attack.py                 # if pytest is present

Wiring (in the real training entrypoint)::

    from test_pipeline_multi_attack import assert_pipeline_ok
    assert_pipeline_ok(rows_per_attack=8, max_steps=8)   # before training
    run_multi_attack_training(...)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Sibling imports: this file lives next to multi_attack_training.py inside
# the cityflow_features package, so a bare `import multi_attack_training`
# resolves once the file's own directory is on sys.path. We also fall back to
# the package-qualified import for pytest runs launched from the repo root.
_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multi_attack_training as mat
from multi_attack_training import (
    ATTACK_PROFILES,
    SCALE_PRESETS,
    ATTACK_THRESHOLD,
    FREE_FLOW_SPEED_MS,
    CYCLE_LENGTH_S,
    MAX_QUEUE_CAPACITY,
    safe_braking_gap,
    degree_of_saturation,
    green_fraction,
    webster_uniform_delay,
    bpr_volume_delay,
    encode_attack_factors,
    profile_severity,
    recap_formula,
    RECAP_WEIGHTS,
)

# Heavy components. Importing them here is intentional: if the package is
# missing or broken, the gate fails loudly at import time instead of silently
# producing an empty report.
from cityflow_features.dataset import SimulationConfig, DatagramGenerator  # noqa: E402
from cityflow_features.run import (  # noqa: E402
    DQNConfig,
    DQNController,
    MockTrafficSimulator,
    TrafficSignalEnv,
)
from cityflow_features.v2x_communication import V2XCommunication  # noqa: E402
from cityflow_features.v2v_communication import V2VCommunication  # noqa: E402
from cityflow_features.object_closure_parameters import ObjectClosureParameters  # noqa: E402
from cityflow_features.congestion_state_space import CongestionStateSpace  # noqa: E402
from cityflow_features.traffic_control_algorithm import TrafficControlAlgorithm  # noqa: E402
from cityflow_features.reward_calculator import RewardCalculator  # noqa: E402
from cityflow_features.action_space import ActionSpace  # noqa: E402
from multi_sim import MultiSimulator  # noqa: E402


# ============================================================
# Public types
# ============================================================
class PipelineCheckError(AssertionError):
    """Raised when the pre-training pipeline gate finds any failure."""


@dataclass
class TrajectoryStep:
    """One recorded step of a short pre-training episode.

    This is the deliberate fix for "the trajectory check only sees phase
    values": every field below the phase columns is what a phase-only check
    cannot see. ``check_trajectory`` asserts on all of them.
    """

    step: int
    attack: str
    # --- the part a phase-only check sees ---
    prev_phases: Tuple[int, ...]
    requested_phases: Tuple[int, ...]   # threshold action
    applied_phases: Tuple[int, ...]     # what was actually sent to env.step
    effective_phases: Tuple[int, ...]   # env._current_phase after env.step
    # --- the part a phase-only check is blind to ---
    row_queues: Tuple[float, ...]      # queues straight from the dataset row
    sim_queues: Tuple[float, ...]      # queues the simulator actually holds
    saturation: float                  # X = q / c
    green_fraction: float              # g / C
    safe_gap_m: float
    attack_pressure: float             # f in [0, 1]
    live_threshold: float
    threshold_switched: bool           # pressure >= live_threshold ?
    min_green_satisfied: Tuple[bool, ...]
    dqn_action_summary: int            # count of agent intersections that switched
    reward: float
    datagram_valid: bool
    snr_db: float
    latency_ms: float


@dataclass
class StageResult:
    name: str
    status: str           # "PASS" | "FAIL" | "SKIP"
    elapsed_s: float
    failures: List[str] = field(default_factory=list)
    note: str = ""


@dataclass
class PipelineReport:
    stages: List[StageResult] = field(default_factory=list)
    trajectory_len: int = 0
    attacks_checked: List[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(s.status == "PASS" for s in self.stages)

    @property
    def all_failures(self) -> List[str]:
        out: List[str] = []
        for s in self.stages:
            out.extend(f"[{s.name}] {m}" for m in s.failures)
        return out

    def render(self) -> str:
        lines = ["=" * 78, "  PRE-TRAINING PIPELINE GATE", "=" * 78]
        for s in self.stages:
            tag = {"PASS": "OK ", "FAIL": "ERR", "SKIP": "-- "}[s.status]
            lines.append(f"  [{tag}] {s.name:30s} {s.elapsed_s:6.3f}s  {s.note}")
            for m in s.failures:
                lines.append(f"        - {m}")
        lines.append("-" * 78)
        verdict = "PASS — pipeline ready for run_multi_attack_training" \
            if self.ok else "FAIL — do NOT start training"
        lines.append(f"  verdict: {verdict}")
        lines.append(f"  trajectory steps recorded: {self.trajectory_len}")
        lines.append(f"  attacks checked: {', '.join(self.attacks_checked) or '(none)'}")
        lines.append("=" * 78)
        return "\n".join(lines)


# ============================================================
# Stage 1 -- pure-formula sanity
# ============================================================
def check_formula_sanity() -> List[str]:
    """Assert the real-world formulas and the encoder behave as documented."""
    f: List[str] = []

    # safe braking gap: d = v*tau + v^2/(2a)
    if safe_braking_gap(0.0, 1.0, 4.5) != 0.0:
        f.append("safe_braking_gap(0) != 0")
    g0 = safe_braking_gap(10.0, 1.0, 4.5)
    g1 = safe_braking_gap(20.0, 1.0, 4.5)
    if not (g0 > 0.0 and g1 > g0):
        f.append(f"safe_braking_gap not monotonic in v: {g0} -> {g1}")

    # degree of saturation X = q / c
    if degree_of_saturation(0.0, 100.0) != 0.0:
        f.append("degree_of_saturation(0) != 0")
    if degree_of_saturation(100.0, 100.0) != 1.0:
        f.append("degree_of_saturation(q=c) != 1")

    # green fraction
    if green_fraction([]) != 0.0:
        f.append("green_fraction([]) != 0")
    if green_fraction([0, 2]) != 1.0:
        f.append("green_fraction all-even != 1")
    if green_fraction([1, 3]) != 0.0:
        f.append("green_fraction all-odd != 0")
    if not (0.0 <= green_fraction([0, 1, 2, 3]) <= 1.0):
        f.append("green_fraction out of [0,1]")

    # Webster uniform delay: 0 at g/C=1, larger at smaller g/C, inf at the corner
    if webster_uniform_delay(0.5, 1.0) != 0.0:
        f.append("webster_uniform_delay(g/C=1) != 0")
    d_lo = webster_uniform_delay(0.5, 0.8)
    d_hi = webster_uniform_delay(0.5, 0.2)
    if not (d_hi > d_lo > 0.0):
        f.append(f"webster delay not decreasing in g/C: {d_lo} vs {d_hi}")
    if math.isfinite(webster_uniform_delay(1.0, 1.0)):
        f.append("webster delay at saturated corner should be inf")

    # BPR: t = t0*(1 + alpha*X^beta); 1 at X=0, increasing in X
    if bpr_volume_delay(0.0) != 1.0:
        f.append("bpr_volume_delay(0) != t0")
    if not (bpr_volume_delay(1.0) > bpr_volume_delay(0.5) > 1.0):
        f.append("bpr_volume_delay not increasing in X")

    # attack-factor encoder: range + monotonic in every "bad" direction
    clean = encode_attack_factors(
        latency_ms=0.0, valid=True, residual_ber=1e-6,
        packet_error_prob=0.0, snr_db=20.0, load_ratio=0.0,
        latency_budget_ms=5.0, profile_severity=0.0,
    )
    harsh = encode_attack_factors(
        latency_ms=5.0, valid=False, residual_ber=1e-1,
        packet_error_prob=1.0, snr_db=0.0, load_ratio=1.0,
        latency_budget_ms=5.0, profile_severity=1.0,
    )
    if not (0.0 <= clean <= 1.0):
        f.append(f"clean pressure {clean} out of [0,1]")
    if not (0.0 <= harsh <= 1.0):
        f.append(f"harsh pressure {harsh} out of [0,1]")
    if not (harsh > clean):
        f.append(f"harsh({harsh}) not > clean({clean})")
    # invalid datagram alone must raise pressure above the clean baseline
    inv = encode_attack_factors(
        latency_ms=0.0, valid=False, residual_ber=1e-6,
        packet_error_prob=0.0, snr_db=20.0, load_ratio=0.0,
        latency_budget_ms=5.0, profile_severity=0.0,
    )
    if not (inv > clean):
        f.append(f"invalid-datagram pressure {inv} not > clean {clean}")

    # profile severity: every profile in [0,1]; jamming/dos harsher than replay_burst
    sev = {p.name: profile_severity(p) for p in ATTACK_PROFILES}
    for name, s in sev.items():
        if not (0.0 <= s <= 1.0):
            f.append(f"profile_severity({name})={s} out of [0,1]")
    if sev["replay_burst"] >= sev["jamming"]:
        f.append(f"replay_burst severity {sev['replay_burst']} >= "
                 f"jamming {sev['jamming']} (expected strictly lower)")

    # recap formula: range + feedback bounds + monotonic in each good direction
    low = recap_formula(0.0, -50.0, 1.0)
    high = recap_formula(1.0, 50.0, 0.0)
    for label, r in (("low", low), ("high", high)):
        if not (0.0 <= r["recap"] <= 1.0):
            f.append(f"recap({label})={r['recap']} out of [0,1]")
        if not (-0.1 - 1e-9 <= r["threshold_delta"] <= 0.1 + 1e-9):
            f.append(f"recap({label}) threshold_delta {r['threshold_delta']} out of [-0.1,0.1]")
        if not (0.5 - 1e-9 <= r["epsilon_mult"] <= 1.5 + 1e-9):
            f.append(f"recap({label}) epsilon_mult {r['epsilon_mult']} out of [0.5,1.5]")
    if not (high["recap"] > low["recap"]):
        f.append("recap not monotonic in (reduction, reward, congestion)")
    # weights sum to 1 so the blend stays interpretable
    if abs(sum(RECAP_WEIGHTS.values()) - 1.0) > 1e-9:
        f.append(f"RECAP_WEIGHTS sum {sum(RECAP_WEIGHTS.values())} != 1.0")
    return f


# ============================================================
# Stage 2 -- attack profiles
# ============================================================
def check_attack_profiles() -> List[str]:
    f: List[str] = []
    names = [p.name for p in ATTACK_PROFILES]
    if len(set(names)) != len(names):
        f.append(f"duplicate attack names: {names}")
    base = SimulationConfig()
    natural_names = {n.name for n in base.naturals}
    for p in ATTACK_PROFILES:
        if p.natural_condition not in natural_names:
            f.append(f"profile {p.name} references unknown natural "
                     f"'{p.natural_condition}'")
        if not (0.0 < p.demand_multiplier <= 2.0):
            f.append(f"profile {p.name} demand_multiplier {p.demand_multiplier} out of (0,2]")
        if not (0.0 <= p.snr_db <= 40.0):
            f.append(f"profile {p.name} snr_db {p.snr_db} out of [0,40]")
        if not (0.0 < p.latency_budget_ms <= 1000.0):
            f.append(f"profile {p.name} latency_budget_ms {p.latency_budget_ms} out of (0,1000]")
        if not (0.0 < p.tau_s <= 5.0):
            f.append(f"profile {p.name} tau_s {p.tau_s} out of (0,5]")
        if not (0.0 < p.decel_ms2 <= 10.0):
            f.append(f"profile {p.name} decel_ms2 {p.decel_ms2} out of (0,10]")
    for key in ("small", "mid", "large"):
        if key not in SCALE_PRESETS or SCALE_PRESETS[key] <= 0:
            f.append(f"SCALE_PRESETS missing/invalid '{key}'")
    return f


# ============================================================
# Stage 3 -- dataset generation
# ============================================================
_DATASET_COLUMNS = (
    "Queues_Per_Intersection", "Phases_Per_Intersection", "Total_Queue",
    "Crypto_Latency_MS", "Datagram_Valid", "Residual_BER",
    "Packet_Error_Prob", "SNR_dB",
)


def check_dataset_generation(
    rows_per_attack: int, out_dir: Path, seed: int = 42,
) -> Tuple[List[str], Dict[str, Path]]:
    f: List[str] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = mat.generate_attack_datasets(rows_per_attack, out_dir, seed=seed)
    for profile in ATTACK_PROFILES:
        p = paths.get(profile.name)
        if p is None or not p.exists():
            f.append(f"no dataset file generated for {profile.name}")
            continue
        with p.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames or []
            missing = [c for c in _DATASET_COLUMNS if c not in cols]
            if missing:
                f.append(f"{p.name}: missing columns {missing}")
                continue
            rows = list(reader)
        if len(rows) < 1:
            f.append(f"{p.name}: empty dataset")
            continue
        # spot-check the first row parses and the SNR matches the profile tuning
        r0 = rows[0]
        try:
            json.loads(r0["Queues_Per_Intersection"])
            json.loads(r0["Phases_Per_Intersection"])
            float(r0["Total_Queue"])
            float(r0["Crypto_Latency_MS"])
            float(r0["Residual_BER"])
            float(r0["Packet_Error_Prob"])
            float(r0["SNR_dB"])
        except (ValueError, json.JSONDecodeError) as e:
            f.append(f"{p.name}: first row does not parse ({type(e).__name__}: {e})")
            continue
        # Total_Queue should be roughly consistent with the per-intersection sum
        q = [float(x) for x in json.loads(r0["Queues_Per_Intersection"])]
        tq = float(r0["Total_Queue"])
        if tq < 0 or any(x < 0 for x in q):
            f.append(f"{p.name}: negative queue value (total={tq}, per={q})")
        # SNR is tuned per profile; the dataset must reflect it (within a slack
        # band that accommodates the generator's natural jitter)
        snr = float(r0["SNR_dB"])
        if abs(snr - profile.snr_db) > 15.0:
            f.append(f"{p.name}: SNR {snr} drifts from profile {profile.snr_db}")
        v = r0["Datagram_Valid"].strip().lower()
        if v not in ("true", "false"):
            f.append(f"{p.name}: Datagram_Valid='{v}' is not a boolean")
    return f, paths


# ============================================================
# Stage 4 -- component smoke
# ============================================================
def check_components_smoke(n_total: int, seed: int) -> List[str]:
    f: List[str] = []
    try:
        sim = mat._build_multi_sim(n_total, seed)
        ms = sim.get_metrics()
        if "multi_sim_num_children" not in ms:
            f.append("MultiSimulator.get_metrics missing 'multi_sim_num_children'")
        # every intersection id resolves to a state dict with the expected keys
        for i in range(n_total):
            st = sim.get_intersection_state(f"int_{i}")
            for k in ("vehicles_ns", "vehicles_ew", "phase_index",
                      "cleared_total", "stopped"):
                if k not in st:
                    f.append(f"sim state for int_{i} missing '{k}'")
                    break
    finally:
        pass

    env = TrafficSignalEnv(
        num_intersections=n_total, num_phases=4, simulator=sim,
        max_steps=8, seed=seed,
    )
    try:
        obs, _ = env.reset(seed=seed)
        # the env must expose the phase bookkeeping the training loop reads
        for attr in ("_current_phase", "_phase_hold_steps", "min_green_steps"):
            if not hasattr(env, attr):
                f.append(f"TrafficSignalEnv missing attribute '{attr}'")
        if not hasattr(env, "_current_phase") or len(env._current_phase) != n_total:
            f.append("env._current_phase length != num_intersections")
        if hasattr(env, "_phase_hold_steps") and len(env._phase_hold_steps) != n_total:
            f.append("env._phase_hold_steps length != num_intersections")
        out = env.step([0] * n_total)
        if len(out) != 5:
            f.append(f"env.step must return 5 values (obs,r,term,trunc,info), got {len(out)}")
        _, _, _, truncated, info = out
        if not isinstance(info, dict):
            f.append("env.step info is not a dict")
    finally:
        env.close()

    asp = ActionSpace(num_intersections=n_total, num_phases=4,
                      mode="discrete_phase", seed=seed)
    masks = asp.get_action_mask(
        [0] * n_total,
        [True] * n_total,
    )
    if len(masks) != n_total:
        f.append(f"action mask length {len(masks)} != {n_total}")
    for i, m in enumerate(masks):
        if not m or not all(p in (0, 1, 2, 3) for p in m):
            f.append(f"action mask[{i}] invalid: {m}")
    asp.validate([0] * n_total)

    rc = RewardCalculator(n_total)
    r = rc.compute("int_0",
                   {"vehicles_ns": 10, "vehicles_ew": 5, "queue_ratio": 0.2,
                    "phase": 0},
                   cleared_vehicles=2, stopped_vehicles=1, sim_dt=1.0)
    if "reward" not in r or not math.isfinite(float(r["reward"])):
        f.append(f"reward compute returned {r}")
    rm = rc.get_metrics()
    if "reward_avg_episode_return" not in rm:
        f.append("reward metrics missing 'reward_avg_episode_return'")

    v2x = V2XCommunication()
    v2x.broadcast_signal_state("int_0", "green", num_vehicles_aware=10)
    v2x.optimize_signal_timing("int_0", vehicle_density=10, congestion_level=0.2)
    vm = v2x.get_metrics()
    for k in ("v2x_total_messages", "v2x_avg_latency_ms", "v2x_signal_optimizations"):
        if k not in vm:
            f.append(f"v2x metrics missing '{k}'")

    v2v = V2VCommunication()
    v2v.send_cooperative_message("veh_0", ["veh_1"], message_type="safety")
    v2v.detect_collision_risk("veh_0", ["veh_1"], gap=10.0, relative_speed=1.0)
    vm2 = v2v.get_metrics()
    for k in ("v2v_total_messages", "v2v_collision_warnings",
              "v2v_cooperative_maneuvers"):
        if k not in vm2:
            f.append(f"v2v metrics missing '{k}'")

    closure = ObjectClosureParameters()
    closure.check_safety_constraint(vehicle_gap=10.0, relative_speed=1.0,
                                    max_speed=FREE_FLOW_SPEED_MS)
    cm = closure.get_metrics()
    for k in ("safety_constraint_violations", "safety_near_miss_events"):
        if k not in cm:
            f.append(f"safety metrics missing '{k}'")

    cong = CongestionStateSpace()
    cong.update_state(0.3)
    cgm = cong.get_metrics()
    if "congestion_state_distribution" not in cgm:
        f.append("congestion metrics missing 'congestion_state_distribution'")

    algo = TrafficControlAlgorithm("optimized")
    ph, dur = algo.control_signal("int_0", vehicle_count_ns=10, vehicle_count_ew=5,
                                  waiting_ns=3, waiting_ew=2,
                                  current_time=0, current_congestion=0.2)
    if ph not in (0, 1, 2, 3):
        f.append(f"algorithm returned illegal phase {ph}")
    am = algo.get_metrics()
    for k in ("algorithm_type", "algorithm_total_decisions"):
        if k not in am:
            f.append(f"algorithm metrics missing '{k}'")

    cfg = DQNConfig(num_threads=2, state_dim=12, action_dim=2, hidden_dim=64,
                    learning_rate=1e-3, gamma=0.95, epsilon=0.1,
                    epsilon_decay=0.995, epsilon_min=0.01,
                    buffer_size=1000, batch_size=8, target_update_freq=10)
    dqn = DQNController(cfg, n_total, __import__("numpy").random.default_rng(seed))
    try:
        res = dqn.update(queues=[5.0] * n_total, arrivals=[5.0] * n_total,
                         capacity=1.0, latency_ms=1.0, channel_load=0.2,
                         attack_injected=False, valid=True, step=0)
        for k in ("reward", "switches", "actions"):
            if k not in res:
                f.append(f"dqn.update result missing '{k}'")
        if not math.isfinite(float(res["reward"])):
            f.append(f"dqn reward not finite: {res['reward']}")
        if not isinstance(res["actions"], (list, tuple)) or len(res["actions"]) != n_total:
            f.append(f"dqn actions shape {getattr(res.get('actions'),'__len__',lambda:None)} != {n_total}")
        if not hasattr(dqn, "epsilon"):
            f.append("dqn missing 'epsilon' attribute")
    finally:
        dqn.shutdown()
    return f


# ============================================================
# Stage 5 -- short episode trajectory (the fix for "phases only")
# ============================================================
def _tile(values: List[float], n: int) -> List[float]:
    return mat._tile(values, n)


def run_short_episode(
    profile: "mat.AttackProfile",
    dataset_path: Path,
    n_total: int,
    max_steps: int,
    seed: int,
    threshold: float = ATTACK_THRESHOLD,
    agent_ratio: float = 1.0,
) -> Tuple[List[TrajectoryStep], List[str]]:
    """Run a tiny episode and record a FULL trajectory.

    Mirrors the construction of ``mat.train_one_attack`` but short (``max_steps``
    rows, one episode) and instruments every step into a :class:`TrajectoryStep`
    so ``check_trajectory`` can assert on the whole state, not just phases.
    """
    problems: List[str] = []
    rows = mat._read_rows(dataset_path)[:max_steps]
    if not rows:
        problems.append(f"{profile.name}: dataset has no rows to replay")
        return [], problems

    n_agent = max(1, min(n_total, int(round(agent_ratio * n_total))))
    simulator = mat._build_multi_sim(n_total, seed)
    env = TrafficSignalEnv(
        num_intersections=n_total, num_phases=4, simulator=simulator,
        max_steps=len(rows) or 1, seed=seed,
    )
    v2x = V2XCommunication()
    v2v = V2VCommunication()
    closure = ObjectClosureParameters()
    congestion = CongestionStateSpace()
    algo = TrafficControlAlgorithm("optimized")
    reward_calc = RewardCalculator(n_total)
    action_space = ActionSpace(num_intersections=n_total, num_phases=4,
                               mode="discrete_phase", seed=seed)
    dqn_cfg = DQNConfig(num_threads=2, state_dim=12, action_dim=2, hidden_dim=64,
                        learning_rate=1e-3, gamma=0.95, epsilon=0.1,
                        epsilon_decay=0.995, epsilon_min=0.01,
                        buffer_size=1000, batch_size=8, target_update_freq=10)
    dqn = DQNController(dqn_cfg, n_agent, __import__("numpy").random.default_rng(seed))
    capacity = MAX_QUEUE_CAPACITY
    thr = threshold

    traj: List[TrajectoryStep] = []
    try:
        env.reset(seed=seed)
        for step, row in enumerate(rows):
            raw_queues = json.loads(row["Queues_Per_Intersection"])
            queues = _tile([float(q) for q in raw_queues], n_total)
            phases_row = _tile([int(p) for p in json.loads(row["Phases_Per_Intersection"])], n_total)
            total_queue = float(row["Total_Queue"]) * (n_total / max(1, len(raw_queues)))
            latency_ms = float(row["Crypto_Latency_MS"])
            valid = row["Datagram_Valid"].strip().lower() == "true"
            residual_ber = float(row["Residual_BER"])
            pkt_err = float(row["Packet_Error_Prob"])
            snr_db = float(row["SNR_dB"])

            x = degree_of_saturation(total_queue, capacity * n_total)
            g_over_c = green_fraction(phases_row)
            speed = FREE_FLOW_SPEED_MS * max(0.1, 1.0 - 0.5 * min(1.0, x))
            gap = safe_braking_gap(speed, profile.tau_s, profile.decel_ms2)
            load_ratio = total_queue / (capacity * n_total)
            attack_pressure = encode_attack_factors(
                latency_ms, valid, residual_ber, pkt_err, snr_db,
                load_ratio, profile.latency_budget_ms,
                profile_severity=profile_severity(profile),
            )

            prev_phases = tuple(int(p) for p in env._current_phase)
            min_green_ok = [env._phase_hold_steps[i] >= env.min_green_steps
                            for i in range(n_total)]
            masks = action_space.get_action_mask(env._current_phase, min_green_ok)
            threshold_switched = attack_pressure >= thr
            requested: List[int] = []
            for i in range(n_total):
                if threshold_switched:
                    target = (env._current_phase[i] + 1) % 4
                    requested.append(target if target in masks[i] else masks[i][0])
                else:
                    requested.append(env._current_phase[i])

            # algorithm phase for the non-agent share (mirrors train_one_attack)
            algo_phases: List[int] = []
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

            # DQN step on the agent share
            agent_queues = [float(q) for q in queues[:n_agent]]
            agent_arrivals = [max(0.0, q) for q in agent_queues]
            dqn_res = dqn.update(
                queues=agent_queues, arrivals=agent_arrivals,
                capacity=1.0, latency_ms=latency_ms,
                channel_load=min(1.0, load_ratio),
                attack_injected=threshold_switched, valid=valid, step=step,
            )
            dqn_switches = int(sum(1 for a in dqn_res["actions"] if a == 1))

            applied: List[int] = []
            for i in range(n_total):
                if i < n_agent:
                    if requested[i] != env._current_phase[i]:
                        applied.append(requested[i])
                    elif dqn_res["actions"][i] == 1:
                        applied.append((env._current_phase[i] + 1) % 4)
                    else:
                        applied.append(env._current_phase[i])
                else:
                    applied.append(algo_phases[i] % 4)
            action_space.validate(requested)

            # V2X/V2V/closure/congestion side effects (exercised, not asserted here)
            v2x.broadcast_signal_state(f"int_{step % n_total}", "green",
                                       num_vehicles_aware=int(total_queue))
            v2v.send_cooperative_message(
                f"veh_{step}", [f"veh_{step}_{k}" for k in range(min(3, n_total))],
                message_type="safety")
            v2v.detect_collision_risk(
                f"veh_{step}", [f"veh_{step}_{k}" for k in range(3)],
                gap=gap, relative_speed=speed * 0.1)
            closure.check_safety_constraint(vehicle_gap=gap, relative_speed=speed * 0.1,
                                            max_speed=FREE_FLOW_SPEED_MS)
            congestion.update_state(min(1.0, x))

            _, _, _, truncated, _ = env.step(applied)
            effective = tuple(int(p) for p in env._current_phase)

            # reward over all intersections
            step_reward = 0.0
            sim_q: List[float] = []
            for i in range(n_total):
                iid = f"int_{i}"
                st = simulator.get_intersection_state(iid)
                sim_q.append(float(st["vehicles_ns"]) + float(st["vehicles_ew"]))
                obs_i = {
                    "vehicles_ns": st["vehicles_ns"], "vehicles_ew": st["vehicles_ew"],
                    "queue_ratio": min(1.0, (st["vehicles_ns"] + st["vehicles_ew"]) / 100.0),
                    "phase": st["phase_index"],
                }
                r = reward_calc.compute(iid, obs_i,
                                        cleared_vehicles=st["cleared_total"],
                                        stopped_vehicles=st["stopped"], sim_dt=1.0)
                step_reward += float(r["reward"])

            traj.append(TrajectoryStep(
                step=step, attack=profile.name,
                prev_phases=prev_phases,
                requested_phases=tuple(requested),
                applied_phases=tuple(int(p) for p in applied),
                effective_phases=effective,
                row_queues=tuple(queues),
                sim_queues=tuple(sim_q),
                saturation=x,
                green_fraction=g_over_c,
                safe_gap_m=gap,
                attack_pressure=attack_pressure,
                live_threshold=thr,
                threshold_switched=threshold_switched,
                min_green_satisfied=tuple(min_green_ok),
                dqn_action_summary=dqn_switches,
                reward=step_reward,
                datagram_valid=valid,
                snr_db=snr_db,
                latency_ms=latency_ms,
            ))
            if truncated:
                break
    finally:
        dqn.shutdown()
        env.close()

    return traj, problems


# ============================================================
# The trajectory check -- asserts on the FULL state, not just phases
# ============================================================
def check_trajectory(traj: Sequence[TrajectoryStep], *, attack: str) -> List[str]:
    f: List[str] = []
    if not traj:
        f.append(f"{attack}: empty trajectory -- env never produced a step")
        return f

    # (a) schema: every step carries the non-phase fields. If any is None/NaN
    #     the trajectory degenerates to phases-only and the blind spot returns.
    for st in traj:
        for field_name in ("row_queues", "sim_queues", "saturation",
                           "green_fraction", "attack_pressure", "reward",
                           "safe_gap_m", "live_threshold"):
            v = getattr(st, field_name)
            if v is None:
                f.append(f"{attack} step {st.step}: field '{field_name}' is None -- "
                         f"trajectory would collapse to phases-only")

    # (b) phases legal
    for st in traj:
        for label, phases in (("prev", st.prev_phases),
                              ("requested", st.requested_phases),
                              ("effective", st.effective_phases)):
            for p in phases:
                if p not in (0, 1, 2, 3):
                    f.append(f"{attack} step {st.step}: illegal {label} phase {p}")

    # (c) env honors the applied action under min-green: when min-green has
    #     elapsed the effective phase must equal the *applied* action; before
    #     min-green elapses it must equal the previous phase. This is the env's
    #     contract and it cannot be expressed by a phase-only check -- it needs
    #     `applied` (what was sent to env.step), `effective` (what the env did)
    #     and the min-green flag together. A threshold-only allowance would let
    #     a broken env flip freely whenever attack pressure is high, so we do
    #     NOT special-case threshold_switched here.
    for st in traj:
        for i, (prev, app, eff) in enumerate(
                zip(st.prev_phases, st.applied_phases, st.effective_phases)):
            mg = (st.min_green_satisfied[i]
                  if i < len(st.min_green_satisfied) else False)
            if mg and eff != app:
                f.append(f"{attack} step {st.step} int {i}: min-green satisfied but "
                         f"effective {eff} != applied {app} -- env ignored the action")
            if not mg and eff != prev:
                f.append(f"{attack} step {st.step} int {i}: min-green NOT satisfied but "
                         f"effective {eff} != prev {prev} -- env flipped before min-green")

    # (d) queues evolve step-to-step (the env actually advanced). This is the
    #     headline check a phase-only trajectory cannot make.
    for a, b in zip(traj, traj[1:]):
        if a.sim_queues == b.sim_queues:
            f.append(f"{attack} steps {a.step}->{b.step}: simulator queues frozen -- "
                     f"trajectory was phase-only and missed that state did not advance")
        if a.row_queues == b.row_queues and a.step + 1 == b.step:
            f.append(f"{attack} steps {a.step}->{b.step}: dataset row queues identical -- "
                     f"generator emitted a constant row")

    # (e) attack pressure in range and wired to the dataset row
    for st in traj:
        if not (0.0 <= st.attack_pressure <= 1.0):
            f.append(f"{attack} step {st.step}: attack_pressure {st.attack_pressure} out of [0,1]")
        if not (0.0 <= st.saturation and math.isfinite(st.saturation)):
            f.append(f"{attack} step {st.step}: saturation {st.saturation} invalid")
        if not (0.0 <= st.green_fraction <= 1.0):
            f.append(f"{attack} step {st.step}: green_fraction {st.green_fraction} out of [0,1]")
        if not math.isfinite(st.reward):
            f.append(f"{attack} step {st.step}: reward not finite ({st.reward})")
        # a harsh row (invalid datagram or low SNR) must raise the pressure
        # above a zero-stub baseline. Floor 0.1 sits comfortably below the real
        # encoder's minimum on a harsh-but-clean row (~0.17 for jamming) while
        # still catching an encoder that returns ~0 regardless of input.
        if (not st.datagram_valid) or st.snr_db < 12.0:
            if st.attack_pressure < 0.1:
                f.append(f"{attack} step {st.step}: harsh row (valid={st.datagram_valid}, "
                         f"snr={st.snr_db:.1f}) but pressure={st.attack_pressure:.3f} -- "
                         f"encoder not wired to the dataset row")

    # (f) pressure must vary across the episode (encoder is not a constant stub)
    pressures = {round(st.attack_pressure, 6) for st in traj}
    if len(traj) >= 3 and len(pressures) == 1:
        f.append(f"{attack}: attack_pressure constant ({next(iter(pressures)):.3f}) across "
                 f"{len(traj)} steps -- encoder is a stub, not reading the rows")

    # (g) threshold action actually fires somewhere when pressure crosses thr
    crossed = [st for st in traj if st.threshold_switched]
    if crossed:
        fired = any(st.requested_phases[i] != st.prev_phases[i]
                    for st in crossed for i in range(len(st.prev_phases)))
        if not fired:
            f.append(f"{attack}: threshold crossed but no phase was ever requested to "
                     f"switch -- action-space mask swallowed every switch")
    return f


# ============================================================
# Gate
# ============================================================
def _stage(name: str, fn, report: PipelineReport, note: str = "") -> bool:
    t0 = time.perf_counter()
    try:
        failures = fn()
    except Exception as e:  # noqa: BLE001 -- the gate must not die, it must report
        import traceback as _tb
        failures = [f"{type(e).__name__}: {e}",
                    "traceback (most recent call last):",
                    *_tb.format_exc().strip().splitlines()[-6:]]
    report.stages.append(StageResult(
        name=name, status="PASS" if not failures else "FAIL",
        elapsed_s=time.perf_counter() - t0,
        failures=failures if isinstance(failures, list) else [str(failures)],
        note=note,
    ))
    return not failures


def run_pipeline_gate(
    rows_per_attack: int = 8,
    max_steps: int = 8,
    attacks: Optional[Sequence[str]] = None,
    seed: int = 42,
    out_dir: Optional[Path] = None,
    scale: str = "small",
    agent_ratio: float = 1.0,
) -> PipelineReport:
    """Run every pre-training stage. Returns a report; never raises."""
    report = PipelineReport()
    out_dir = out_dir or (_HERE / "_pipeline_attack_datasets")
    n_total = SCALE_PRESETS.get(scale, 5)

    _stage("formula_sanity", check_formula_sanity, report)
    _stage("attack_profiles", check_attack_profiles, report)

    # dataset generation is needed by the episode stage; keep its paths
    ds_failures: List[str] = []
    paths: Dict[str, Path] = {}

    def _gen():
        nonlocal ds_failures, paths
        ds_failures, paths = check_dataset_generation(rows_per_attack, out_dir, seed=seed)
        return ds_failures

    _stage("dataset_generation", _gen, report)

    _stage("components_smoke",
           lambda: check_components_smoke(n_total, seed), report,
           note=f"N={n_total}")

    chosen = [p for p in ATTACK_PROFILES if (attacks is None or p.name in set(attacks))]
    if not chosen:
        chosen = list(ATTACK_PROFILES)

    def _trajectory_stage():
        problems: List[str] = []
        total_steps = 0
        for profile in chosen:
            p = paths.get(profile.name)
            if p is None or not p.exists():
                problems.append(f"{profile.name}: dataset path missing -- "
                                f"did dataset_generation stage pass?")
                continue
            traj, ep_problems = run_short_episode(
                profile, p, n_total=n_total, max_steps=max_steps,
                seed=seed, agent_ratio=agent_ratio,
            )
            problems.extend(ep_problems)
            problems.extend(check_trajectory(traj, attack=profile.name))
            total_steps += len(traj)
        report.trajectory_len = total_steps
        report.attacks_checked = [p.name for p in chosen]
        return problems

    _stage("short_episode_trajectory", _trajectory_stage, report,
           note=f"{len(chosen)} attack(s), max_steps={max_steps}")

    return report


def assert_pipeline_ok(**kwargs) -> PipelineReport:
    """Run the gate and raise :class:`PipelineCheckError` on any failure.

    This is the one-liner to call right before ``run_multi_attack_training``.
    """
    report = run_pipeline_gate(**kwargs)
    if not report.ok:
        raise PipelineCheckError(
            "pre-training pipeline gate FAILED:\n" + "\n".join(report.all_failures)
        )
    return report


# ============================================================
# pytest wrappers (optional -- only collected if pytest is installed)
# ============================================================
def test_formula_sanity():
    assert not check_formula_sanity()


def test_attack_profiles():
    assert not check_attack_profiles()


def test_components_smoke():
    assert not check_components_smoke(SCALE_PRESETS["small"], seed=42)


def test_short_episode_trajectory():
    out_dir = _HERE / "_pytest_attack_datasets"
    paths = mat.generate_attack_datasets(8, out_dir, seed=42)
    prof = ATTACK_PROFILES[0]
    traj, ep = run_short_episode(prof, paths[prof.name], n_total=5,
                                 max_steps=8, seed=42)
    assert not ep, ep
    assert not check_trajectory(traj, attack=prof.name)


def test_pipeline_gate_passes():
    assert assert_pipeline_ok(rows_per_attack=8, max_steps=8,
                              attacks=("jamming",), scale="small").ok


# ============================================================
# CLI
# ============================================================
def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Pre-training pipeline gate for multi_attack_training.py. "
                    "Run this BEFORE run_multi_attack_training.")
    p.add_argument("--rows-per-attack", type=int, default=8,
                   help="datagrams generated per attack profile for the gate")
    p.add_argument("--max-steps", type=int, default=8,
                   help="episode steps replayed per attack")
    p.add_argument("--scale", choices=tuple(SCALE_PRESETS), default="small")
    p.add_argument("--agent-ratio", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attacks", default=None,
                   help="comma-separated subset of attacks to run the trajectory "
                        "stage on (default: all)")
    p.add_argument("--quick", action="store_true",
                   help="shortcut: one attack (jamming), 8 rows, 8 steps")
    p.add_argument("--out-dir", type=Path,
                   default=_HERE / "_pipeline_attack_datasets")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.quick:
        attacks = ["jamming"]
        rows_per_attack = 8
        max_steps = 8
    else:
        attacks = [s.strip() for s in args.attacks.split(",") if s.strip()] \
            if args.attacks else None
        rows_per_attack = args.rows_per_attack
        max_steps = args.max_steps
    report = run_pipeline_gate(
        rows_per_attack=rows_per_attack,
        max_steps=max_steps,
        attacks=attacks,
        seed=args.seed,
        out_dir=args.out_dir,
        scale=args.scale,
        agent_ratio=args.agent_ratio,
    )
    print(report.render())
    return 0 if report.ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
