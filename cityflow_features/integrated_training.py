import json
import random
import sys
from pathlib import Path


# ====================================================================== #
# OPTIONAL-DEPENDENCY TRACKING
# Every external import is wrapped so the module always imports.  The
# per-module availability is recorded in `_IMPORT_STATUS` and surfaced
# through `check_dependencies()`; `require_core_dependencies()` is the
# gate the training path calls before touching any of these names.
# ====================================================================== #
_IMPORT_STATUS: "dict[str, str]" = {}   # module -> "ok" or the ImportError text


def _record(module: str, ok: bool, err: str = "") -> None:
    """Record whether an optional import succeeded."""
    _IMPORT_STATUS[module] = "ok" if ok else (err or "import failed")


# --- numpy -------------------------------------------------------------
try:
    import numpy as np
    HAS_NUMPY = True
    _record("numpy", True)
except ImportError as _e:                                   # pragma: no cover
    np = None
    HAS_NUMPY = False
    _record("numpy", False, str(_e))


# --- cityflow_features.training_env ------------------------------------
try:
    from cityflow_features.training_env import (
        TrafficSignalEnv,
        MockTrafficSimulator,
    )
    HAS_TRAFFIC_ENV = True
    _record("cityflow_features.training_env", True)
except ImportError as _e:
    TrafficSignalEnv = None
    MockTrafficSimulator = None
    HAS_TRAFFIC_ENV = False
    _record("cityflow_features.training_env", False, str(_e))


# --- cityflow_features.signal_characterization -------------------------
try:
    from cityflow_features.signal_characterization import SignalCharacterization
    HAS_SIGNAL_CHAR = True
    _record("cityflow_features.signal_characterization", True)
except ImportError as _e:
    SignalCharacterization = None
    HAS_SIGNAL_CHAR = False
    _record("cityflow_features.signal_characterization", False, str(_e))


# --- cityflow_features.reward_calculator -------------------------------
try:
    from cityflow_features.reward_calculator import RewardCalculator
    HAS_REWARD_CALC = True
    _record("cityflow_features.reward_calculator", True)
except ImportError as _e:
    RewardCalculator = None
    HAS_REWARD_CALC = False
    _record("cityflow_features.reward_calculator", False, str(_e))


# --- cityflow_features.congestion_state_space --------------------------
try:
    from cityflow_features.congestion_state_space import CongestionStateSpace
    HAS_CONGESTION_SPACE = True
    _record("cityflow_features.congestion_state_space", True)
except ImportError as _e:
    CongestionStateSpace = None
    HAS_CONGESTION_SPACE = False
    _record("cityflow_features.congestion_state_space", False, str(_e))


# --- cityflow_features.object_closure_parameters -----------------------
try:
    from cityflow_features.object_closure_parameters import ObjectClosureParameters
    HAS_CLOSURE_PARAMS = True
    _record("cityflow_features.object_closure_parameters", True)
except ImportError as _e:
    ObjectClosureParameters = None
    HAS_CLOSURE_PARAMS = False
    _record("cityflow_features.object_closure_parameters", False, str(_e))


# --- cityflow_features.traffic_control_algorithm -----------------------
try:
    from cityflow_features.traffic_control_algorithm import TrafficControlAlgorithm
    HAS_CONTROL_ALGO = True
    _record("cityflow_features.traffic_control_algorithm", True)
except ImportError as _e:
    TrafficControlAlgorithm = None
    HAS_CONTROL_ALGO = False
    _record("cityflow_features.traffic_control_algorithm", False, str(_e))


# --- cityflow_features.v2x_communication -------------------------------
try:
    from cityflow_features.v2x_communication import V2XCommunication
    HAS_V2X = True
    _record("cityflow_features.v2x_communication", True)
except ImportError as _e:
    V2XCommunication = None
    HAS_V2X = False
    _record("cityflow_features.v2x_communication", False, str(_e))


# --- cityflow_features.v2v_communication -------------------------------
try:
    from cityflow_features.v2v_communication import V2VCommunication
    HAS_V2V = True
    _record("cityflow_features.v2v_communication", True)
except ImportError as _e:
    V2VCommunication = None
    HAS_V2V = False
    _record("cityflow_features.v2v_communication", False, str(_e))


# --- cityflow_features.factor_normalization ----------------------------
try:
    from cityflow_features.factor_normalization import (
        normalize_operational_record,
        default_normalizers,
        FactorNormalizer,
        PEOPLE_MANAGEMENT_FACTORS,
        SOFTWARE_FACTORS,
        HARDWARE_FACTORS,
    )
    HAS_FACTOR_NORM = True
    _record("cityflow_features.factor_normalization", True)
except ImportError as _e:
    normalize_operational_record = None
    default_normalizers = None
    FactorNormalizer = None
    PEOPLE_MANAGEMENT_FACTORS = None
    SOFTWARE_FACTORS = None
    HARDWARE_FACTORS = None
    HAS_FACTOR_NORM = False
    _record("cityflow_features.factor_normalization", False, str(_e))


# --- cityflow_features.dqn_controller (truly optional) -----------------
try:
    from cityflow_features.dqn_controller import DQNController, DQNConfig
    HAS_DQN = True
    _record("cityflow_features.dqn_controller", True)
except ImportError as _e:
    DQNController = None
    DQNConfig = None
    HAS_DQN = False
    _record("cityflow_features.dqn_controller", False, str(_e))


# --- composite flags ---------------------------------------------------
# The core set is everything the IntegratedCityFlowEnv constructor and
# step() loop touch directly.  DQN is NOT in the core set: the env can
# run a full episode without it (random/external policy), so a missing
# dqn_controller only downgrades the DQN feature, it does not block
# training.
_CORE_MODULE_FLAGS = {
    "numpy": HAS_NUMPY,
    "cityflow_features.training_env": HAS_TRAFFIC_ENV,
    "cityflow_features.signal_characterization": HAS_SIGNAL_CHAR,
    "cityflow_features.reward_calculator": HAS_REWARD_CALC,
    "cityflow_features.congestion_state_space": HAS_CONGESTION_SPACE,
    "cityflow_features.object_closure_parameters": HAS_CLOSURE_PARAMS,
    "cityflow_features.traffic_control_algorithm": HAS_CONTROL_ALGO,
    "cityflow_features.v2x_communication": HAS_V2X,
    "cityflow_features.v2v_communication": HAS_V2V,
    "cityflow_features.factor_normalization": HAS_FACTOR_NORM,
}
HAS_CORE = all(_CORE_MODULE_FLAGS.values())
# True iff at least one cityflow_features submodule loaded (i.e. the
# package is installed, even if partially).
HAS_CITYFLOW = any(
    v for k, v in _IMPORT_STATUS.items()
    if k.startswith("cityflow_features.") and v == "ok"
)


def missing_core_dependencies() -> "list[str]":
    """Return the names of core modules that failed to import."""
    return [name for name, ok in _CORE_MODULE_FLAGS.items() if not ok]


def check_dependencies() -> dict:
    """Return a structured availability report for programmatic callers.

    Shape::

        {
            "has_core": bool,            # all core deps present
            "has_cityflow": bool,        # the package is installed at all
            "has_dqn": bool,             # the optional DQN controller
            "missing_core": [str, ...],  # names of missing core modules
            "detail": {module: "ok" | error_text, ...},
        }
    """
    return {
        "has_core": HAS_CORE,
        "has_cityflow": HAS_CITYFLOW,
        "has_dqn": HAS_DQN,
        "missing_core": missing_core_dependencies(),
        "detail": dict(_IMPORT_STATUS),
    }


def require_core_dependencies() -> None:
    """Raise RuntimeError if any core dependency is missing.

    Called at the entry of every code path that touches the external
    modules, so the failure happens at the boundary with a message that
    names exactly what to install, rather than mid-loop as a
    ``NameError`` or ``AttributeError`` on a ``None``.
    """
    if HAS_CORE:
        return
    missing = missing_core_dependencies()
    raise RuntimeError(
        "Integrated CityFlow training requires core dependencies that are "
        "not installed: " + ", ".join(missing) + ".\n"
        "Install the `cityflow_features` package (and numpy) and re-run.\n"
        "Run `python integrated_training.py --check-deps` for a full report."
    )


def format_dependency_report() -> str:
    """Render the availability report as a human-readable multi-line string."""
    report = check_dependencies()
    lines = ["=" * 70, "INTEGRATED TRAINING -- DEPENDENCY REPORT", "=" * 70]
    lines.append(f"core available : {'YES' if report['has_core'] else 'NO'}")
    lines.append(f"cityflow pkg   : {'present' if report['has_cityflow'] else 'MISSING'}")
    lines.append(f"DQN controller : {'available' if report['has_dqn'] else 'optional / missing'}")
    lines.append("")
    lines.append("per-module status:")
    for module, status in sorted(report["detail"].items()):
        tag = "ok" if status == "ok" else "MISSING"
        lines.append(f"  [{tag:7s}] {module}")
        if status != "ok":
            lines.append(f"           reason: {status}")
    if report["missing_core"]:
        lines.append("")
        lines.append("missing core (blocks training):")
        for m in report["missing_core"]:
            lines.append(f"  - {m}")
    else:
        lines.append("")
        lines.append("All core dependencies are available; training can run.")
    lines.append("=" * 70)
    return "\n".join(lines)


# ====================================================================== #
# DETERMINISTIC SEED DERIVATION (non-naive seeding)
# ---------------------------------------------------------------------- #
# The old code seeded the base env from the raw --seed, drove V2X/V2V
# draws from the *global* `random` module (so they were NOT reproducible
# even with --seed fixed), hardcoded the demo policy RNG to
# `random.Random(123)`, and reused the master seed for the DQN RNG.
#
# A single master --seed is now split into independent, reproducible
# per-subsystem 64-bit streams (env, attacks, v2x, v2v, policy, dqn)
# using splitmix64 -- the same family NumPy's SeedSequence.spawn /
# PyTorch generator splitting use.  Streams are decorrelated, so e.g.
# changing attack_rate perturbs only the attack/v2x streams and leaves
# the env + policy trajectories intact (experiments stay comparable
# across config changes), and the whole episode is bit-for-bit
# reproducible from --seed alone.
#
# Implemented in pure Python (no numpy) so derivation works on a host
# without numpy, which keeps --dry-run / --check-deps meaningful even
# before the heavy deps are installed.
# ====================================================================== #
_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(state: int) -> "tuple[int, int]":
    """Advance a splitmix64 counter by one step.

    Returns ``(next_state, output)`` where ``output`` is a full-width
    64-bit unsigned integer.  Quality is sufficient for seed splitting;
    the actual stochastic streams come from ``random.Random`` / numpy,
    which re-seed from these outputs.
    """
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z


# Named stochastic streams.  Each gets its own decorrelated 64-bit seed
# derived from the master seed.
_SEED_STREAMS = ("env", "attacks", "v2x", "v2v", "policy", "dqn")


def build_seed_config(master_seed: int) -> dict:
    """Derive independent per-stream seeds from a single master seed.

    Returns ``{"master": int, "env": int, "attacks": int, "v2x": int,
    "v2v": int, "policy": int, "dqn": int}``.  Deterministic and pure:
    the same master always yields the same derived seeds, on every
    platform and every Python version.
    """
    state = int(master_seed) & _MASK64
    config: "dict[str, int]" = {"master": int(master_seed)}
    for name in _SEED_STREAMS:
        state, out = _splitmix64(state)
        config[name] = out
    return config


def format_seed_config(config: dict) -> str:
    """Render a seed config as a human-readable multi-line block."""
    lines = ["seed config (derived via splitmix64):"]
    for name, value in config.items():
        lines.append(f"  {name:9s}: {value}")
    return "\n".join(lines)


class IntegratedCityFlowEnv:
    """Full CityFlow environment with all features."""

    def __init__(self,
                 num_intersections=10,
                 num_phases=4,
                 max_steps=3600,
                 sim_dt=1.0,
                 min_green_steps=3,
                 seed=42,
                 use_dqn=False,
                 dqn_threads=4,
                 attack_rate=0.0):
        # Fail fast with an actionable message if the host cannot run
        # training at all.  DQN is handled separately below because it is
        # optional.
        require_core_dependencies()

        if num_intersections < 1:
            raise ValueError(f"num_intersections must be >= 1, got {num_intersections}")
        if not (0.0 <= attack_rate <= 1.0):
            raise ValueError(f"attack_rate must be in [0, 1], got {attack_rate}")

        self.num_intersections = num_intersections
        self.num_phases = num_phases
        self.max_steps = max_steps
        self.sim_dt = sim_dt
        self.min_green_steps = min_green_steps
        self.seed = seed
        # DQN is optional: if the user asked for it but the controller
        # module is not installed, we warn (handled by the CLI) and
        # silently downgrade rather than crash.
        self.use_dqn = use_dqn and HAS_DQN
        self.dqn_threads = dqn_threads
        self.attack_rate = attack_rate

        # Deterministic per-subsystem seed derivation.  Every stochastic
        # stream in this env (attacks, V2X latency, V2V counts, DQN) gets
        # its own decorrelated seed from the master, so the episode is
        # fully reproducible from --seed alone and streams do not bleed
        # into one another when config changes.  `self.seed` keeps the
        # master for display; the base env consumes the derived `env`
        # stream so it is decorrelated from the V2X/policy streams.
        self.seed_config = build_seed_config(seed)
        env_seed = self.seed_config["env"]
        self.attack_rng = random.Random(self.seed_config["attacks"])
        self.v2x_rng = random.Random(self.seed_config["v2x"])
        self.v2v_rng = random.Random(self.seed_config["v2v"])

        # Base environment
        self.env = TrafficSignalEnv(
            num_intersections=num_intersections,
            num_phases=num_phases,
            max_steps=max_steps,
            sim_dt=sim_dt,
            min_green_steps=min_green_steps,
            seed=env_seed,
        )

        # Additional feature modules
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()

        # Normalization
        self.normalizers = default_normalizers()

        # DQN controller
        self.dqn_controller = None
        if self.use_dqn:
            dqn_config = DQNConfig(
                num_threads=dqn_threads,
                state_dim=12,
                action_dim=num_phases,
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
            self.dqn_controller = DQNController(
                dqn_config, num_intersections,
                np.random.default_rng(self.seed_config["dqn"]),
            )

        # Episode tracking
        self.episode_metrics = {
            'total_reward': 0.0,
            'total_cleared': 0,
            'phase_changes': 0,
            'attacks_detected': 0,
            'v2x_messages': 0,
            'v2v_messages': 0,
            'normalization_scores': [],
        }

        # V2X/V2V state
        self.v2x_enabled = True
        self.v2v_enabled = True

    def reset(self):
        """Reset all components."""
        obs, info = self.env.reset(seed=self.seed_config["env"])

        # Re-seed the per-stream RNGs from the derived config so a second
        # reset() reproduces the same V2X/V2V/attack draws (episode-level
        # reproducibility, not just first-run).
        self.attack_rng = random.Random(self.seed_config["attacks"])
        self.v2x_rng = random.Random(self.seed_config["v2x"])
        self.v2v_rng = random.Random(self.seed_config["v2v"])

        # Reset additional modules
        self.congestion_space = CongestionStateSpace()
        self.closure_params = ObjectClosureParameters()
        self.control_algo = TrafficControlAlgorithm()
        self.v2x = V2XCommunication()
        self.v2v = V2VCommunication()

        # Reset episode metrics
        self.episode_metrics = {
            'total_reward': 0.0,
            'total_cleared': 0,
            'phase_changes': 0,
            'attacks_detected': 0,
            'v2x_messages': 0,
            'v2v_messages': 0,
            'normalization_scores': [],
        }

        return obs, info

    def _generate_v2x_state(self, step):
        """Simulate V2X datagram state for this step.

        All draws come from dedicated per-stream RNGs seeded via
        ``build_seed_config()`` rather than the global ``random`` module,
        so the attack / V2X-latency / V2V-count sequences are fully
        reproducible from ``--seed``.
        """
        # Attack injection, type, and validity come from the attack stream.
        attack_injected = self.attack_rng.random() < self.attack_rate
        attack_type = "none"
        if attack_injected:
            attack_type = self.attack_rng.choice(
                ["jamming", "wormhole", "tamper", "replay_burst", "dos"]
            )
            self.episode_metrics['attacks_detected'] += 1

        # V2X link latency comes from the V2X stream.
        latency_ms = self.v2x_rng.uniform(50, 200) if attack_injected \
            else self.v2x_rng.uniform(1, 50)

        v2x_msg = {
            'step': step,
            'attack_injected': attack_injected,
            'attack_type': attack_type,
            'latency_ms': latency_ms,
            'valid': not attack_injected or self.attack_rng.random() > 0.5,
        }

        # V2V vehicle counts + collision warnings come from the V2V stream.
        v2v_msg = {
            'step': step,
            'vehicles_in_range': self.v2v_rng.randint(5, 30),
            'collision_warnings': self.v2v_rng.randint(0, 3) if attack_injected else 0,
        }

        self.episode_metrics['v2x_messages'] += 1
        self.episode_metrics['v2v_messages'] += 1

        return v2x_msg, v2v_msg

    def _compute_normalization(self, step, v2x_msg, v2v_msg, env_info):
        """Compute operational normalization scores."""
        # Extract factors from environment state
        per_int = env_info.get('per_intersection', {})
        total_stopped = sum(v.get('stopped', 0) for v in per_int.values())
        total_cleared = sum(v.get('cleared_step', 0) for v in per_int.values())
        avg_queue = sum(v.get('components', {}).get('queue_pressure', 0) for v in per_int.values()) / max(1, len(per_int))

        # Build operational record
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

        # Extract composite scores
        composite = {}
        for group, scores in result.items():
            composite[f'{group}_composite'] = scores['composite']
            composite[f'{group}_factors_used'] = scores['factors_used']

        self.episode_metrics['normalization_scores'].append(composite)
        return composite

    def step(self, action):
        """Execute one step with all features."""
        # Apply min-green enforcement (same as base env)
        applied = []
        for i, req in enumerate(action):
            req = int(req) % self.num_phases
            if req != self.env._current_phase[i] and \
                    self.env._phase_hold_steps[i] < self.min_green_steps:
                applied.append(self.env._current_phase[i])
            else:
                if req != self.env._current_phase[i]:
                    self.env._episode_phase_changes += 1
                applied.append(req)
                self.env._phase_hold_steps[i] = 0

        # Advance simulator
        self.env.simulator.step(applied, dt=self.env.sim_dt)
        self.env._step_count += 1

        # V2X/V2V simulation
        v2x_msg, v2v_msg = self._generate_v2x_state(self.env._step_count)

        # Update phase bookkeeping & record observations
        total_reward = 0.0
        per_intersection_info = {}

        for i, iid in enumerate(self.env._intersection_ids):
            self.env._current_phase[i] = applied[i]
            self.env._phase_hold_steps[i] += 1

            state = self.env.simulator.get_intersection_state(iid)
            self.env.signal_char.record_signal_state(
                iid,
                phase_index=state['phase_index'],
                duration=self.env._phase_hold_steps[i] * self.env.sim_dt,
                vehicle_count_ns=state['vehicles_ns'],
                vehicle_count_ew=state['vehicles_ew'],
            )

            cleared_step = state.get('cleared_step', 0)
            self.env._episode_cleared[i] += cleared_step
            self.env._episode_cleared_total += cleared_step

            obs_i = self.env.signal_char.get_observation_space(iid)
            result = self.env.reward_calc.compute(
                iid, obs_i,
                cleared_vehicles=state['cleared_total'],
                stopped_vehicles=state['stopped'],
                sim_dt=self.env.sim_dt,
            )
            total_reward += result['reward']

            per_intersection_info[iid] = {
                'reward': result['reward'],
                'components': result['components'],
                'cleared': state['cleared_total'],
                'cleared_step': cleared_step,
                'stopped': state['stopped'],
                'phase': state['phase_index'],
            }

        # DQN control if enabled
        dqn_result = None
        if self.dqn_controller:
            # Prepare arrivals
            arrivals = [state['vehicles_ns'] + state['vehicles_ew']
                       for state in [self.env.simulator.get_intersection_state(iid)
                                    for iid in self.env._intersection_ids]]

            queues = [s['vehicles_ns'] + s['vehicles_ew']
                     for s in [self.env.simulator.get_intersection_state(iid)
                              for iid in self.env._intersection_ids]]

            dqn_result = self.dqn_controller.update(
                queues=queues,
                arrivals=arrivals,
                capacity=1.0,
                latency_ms=v2x_msg['latency_ms'],
                channel_load=0.3,
                attack_injected=v2x_msg['attack_injected'],
                valid=v2x_msg['valid'],
                step=self.env._step_count,
            )

        # Compute normalization scores
        env_info = {
            'step': self.env._step_count,
            'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info,
        }
        normalization = self._compute_normalization(
            self.env._step_count, v2x_msg, v2v_msg, env_info
        )

        # Congestion state
        congestion_states = {}
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            # Normalize to 0-1 range
            congestion_value = min(1.0, vehicles / 100.0)
            cstate = self.congestion_space.update_state(congestion_value)
            congestion_states[iid] = {
                'state': cstate,
                'state_name': self.congestion_space.get_state_name(cstate),
                'value': congestion_value,
            }

        # Safety closure check
        closure_events = []
        for i, iid in enumerate(self.env._intersection_ids):
            state = self.env.simulator.get_intersection_state(iid)
            vehicles = state['vehicles_ns'] + state['vehicles_ew']
            if vehicles > 80:  # High density threshold
                # Check safety with simulated parameters
                safe = self.closure_params.check_safety_constraint(
                    vehicle_gap=1.0,  # Simplified - close proximity
                    relative_speed=5.0,
                    max_speed=15.0
                )
                if not safe:
                    gap = 1.0
                    collision = self.closure_params.detect_collision(gap)
                    closure_events.append({
                        'intersection': iid,
                        'vehicles': vehicles,
                        'safe': safe,
                        'collision': collision,
                    })

        # Build observation
        obs = self.env._build_observation()

        # Add enhanced info
        terminated = False
        truncated = self.env._step_count >= self.max_steps

        activity = {
            'total_cleared': self.env._episode_cleared_total,
            'avg_cleared_per_step': (
                self.env._episode_cleared_total / self.env._step_count
                if self.env._step_count else 0.0
            ),
            'cleared_per_intersection': {
                iid: self.env._episode_cleared[i]
                for i, iid in enumerate(self.env._intersection_ids)
            },
        }

        info = {
            'step': self.env._step_count,
            'phase_changes': self.env._episode_phase_changes,
            'per_intersection': per_intersection_info,
            'activity': activity,
            'signal_metrics': self.env.signal_char.get_metrics(),
            'reward_metrics': self.env.reward_calc.get_metrics(),
            'congestion_states': congestion_states,
            'closure_events': closure_events,
            'v2x_state': v2x_msg,
            'v2v_state': v2v_msg,
            'normalization': normalization,
            'dqn_result': dqn_result,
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


def run_integrated_episode(
    num_intersections=10,
    max_steps=100,
    attack_rate=0.1,
    use_dqn=False,
    dqn_threads=4,
    seed=42,
    render_every=10
):
    """Run a full integrated episode."""

    # Gate the whole episode on core deps.  This produces a single,
    # readable error instead of a stack trace from deep inside the env.
    require_core_dependencies()

    print("=" * 70)
    print("INTEGRATED CITYFLOW TRAINING EPISODE")
    print("=" * 70)
    print(f"Intersections: {num_intersections}")
    print(f"Max steps: {max_steps}")
    print(f"Attack rate: {attack_rate}")
    print(f"DQN enabled: {use_dqn and HAS_DQN}")
    print(f"DQN threads: {dqn_threads}")
    print(f"Seed: {seed} (split into env/attacks/v2x/v2v/policy/dqn streams)")
    print("=" * 70)

    env = IntegratedCityFlowEnv(
        num_intersections=num_intersections,
        max_steps=max_steps,
        attack_rate=attack_rate,
        use_dqn=use_dqn,
        dqn_threads=dqn_threads,
        seed=seed,
    )

    obs, info = env.reset()
    print(f"\nReset complete. Initial obs keys: {list(obs.keys())[:3]}...")
    print(f"Action space: {env.get_action_space()}")
    print(f"Observation space per intersection: {list(env.get_observation_space()['per_intersection'].keys())}")

    # Demo policy RNG is derived from the master seed (policy stream),
    # not the old hardcoded random.Random(123), so the action sequence is
    # reproducible from --seed and decorrelated from the env/V2X streams.
    rng = random.Random(env.seed_config["policy"])
    episode_return = 0.0
    step_count = 0
    done = False

    while not done:
        # Random action for demo (replace with your policy)
        action = [rng.randint(0, env.num_phases - 1)
                  for _ in range(env.num_intersections)]

        obs, reward, terminated, truncated, info = env.step(action)
        episode_return += reward
        step_count += 1

        if step_count % render_every == 0 or truncated:
            env.render()
            # Print enhanced info
            if 'normalization' in info:
                norm = info['normalization']
                print(f"  Normalization: pm={norm.get('people_management_composite', 0):.3f} "
                      f"sw={norm.get('software_composite', 0):.3f} "
                      f"hw={norm.get('hardware_composite', 0):.3f}")
            if 'congestion_states' in info:
                states = info['congestion_states']
                print(f"  Congestion: {[s['state_name'] for s in states.values()]}")
            if info.get('closure_events'):
                print(f"  Closure events: {len(info['closure_events'])}")
            if info.get('v2x_state', {}).get('attack_injected'):
                print(f"  ATTACK: {info['v2x_state']['attack_type']}")
            if info.get('dqn_result'):
                dqn = info['dqn_result']
                print(f"  DQN: epsilon={dqn.get('epsilon', 0):.4f} switches={dqn.get('switches', 0)} "
                      f"reward={dqn.get('reward', 0):.2f}")

        done = terminated or truncated

    env.close()

    print("\n" + "=" * 70)
    print("EPISODE SUMMARY")
    print("=" * 70)
    print(f"Steps: {step_count}")
    print(f"Total Return: {episode_return:.3f}")
    print(f"Phase Changes: {env.episode_metrics['phase_changes']}")
    print(f"Attacks Detected: {env.episode_metrics['attacks_detected']}")
    print(f"V2X Messages: {env.episode_metrics['v2x_messages']}")
    print(f"V2V Messages: {env.episode_metrics['v2v_messages']}")
    print(f"Total Cleared: {env.episode_metrics['total_cleared']}")

    # Print normalization summary
    if env.episode_metrics['normalization_scores']:
        norms = env.episode_metrics['normalization_scores']
        avg_pm = sum(n.get('people_management_composite', 0) for n in norms) / len(norms)
        avg_sw = sum(n.get('software_composite', 0) for n in norms) / len(norms)
        avg_hw = sum(n.get('hardware_composite', 0) for n in norms) / len(norms)
        print(f"Avg Normalization - PM: {avg_pm:.3f}, SW: {avg_sw:.3f}, HW: {avg_hw:.3f}")

    return env.episode_metrics


# ====================================================================== #
# CLI
# ====================================================================== #
def _validate_args(args) -> "list[str]":
    """Return a list of human-readable validation errors (empty if ok)."""
    errors: "list[str]" = []
    if args.intersections < 1:
        errors.append(f"--intersections must be >= 1 (got {args.intersections})")
    if args.steps < 1:
        errors.append(f"--steps must be >= 1 (got {args.steps})")
    if not (0.0 <= args.attack_rate <= 1.0):
        errors.append(f"--attack-rate must be in [0.0, 1.0] (got {args.attack_rate})")
    if args.dqn_threads < 1:
        errors.append(f"--dqn-threads must be >= 1 (got {args.dqn_threads})")
    if args.render_every < 1:
        errors.append(f"--render-every must be >= 1 (got {args.render_every})")
    return errors


def _build_parser():
    import argparse

    parser = argparse.ArgumentParser(
        description="Integrated CityFlow Training pipeline "
                    "(V2X attacks + DQN + signal/reward + factor normalization).",
    )
    parser.add_argument("--intersections", type=int, default=10,
                        help="Number of intersections to simulate (>= 1).")
    parser.add_argument("--steps", type=int, default=100,
                        help="Maximum episode steps (>= 1).")
    parser.add_argument("--attack-rate", type=float, default=0.1,
                        help="Probability [0,1] of injecting a V2X attack each step.")
    parser.add_argument("--dqn", action="store_true",
                        help="Enable the DQN controller (requires dqn_controller module).")
    parser.add_argument("--dqn-threads", type=int, default=4,
                        help="DQN worker threads (>= 1).")
    parser.add_argument("--seed", type=int, default=42,
                        help="Master RNG seed.")
    parser.add_argument("--render-every", type=int, default=10,
                        help="Print progress every N steps (>= 1).")
    parser.add_argument("--check-deps", action="store_true",
                        help="Print the dependency availability report and exit "
                             "(no training runs).")
    parser.add_argument("--dry-run", action="store_true",
                        help="Validate arguments and dependency availability, "
                             "print the planned config, then exit without running.")
    return parser


def main(argv=None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    # --check-deps works with zero dependencies installed: this is the
    # whole point of guarding the imports.  Report and exit early.
    if args.check_deps:
        print(format_dependency_report())
        return 0 if HAS_CORE else 1

    # Validate arguments before touching any dependency, so a bad
    # --attack-rate etc. is reported even on a host without cityflow.
    errors = _validate_args(args)
    if errors:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        parser.print_help(sys.stderr)
        return 2

    # DQN downgrade warning: keep the user informed but do not crash.
    if args.dqn and not HAS_DQN:
        print("WARNING: --dqn requested but the dqn_controller module is not "
              "available; continuing WITHOUT DQN (random/external policy).",
              file=sys.stderr)

    # --dry-run: validate, echo the planned config (including the derived
    # seed streams), then stop.  Seed derivation is pure-Python, so the
    # full derived seed config is shown EVEN when core deps are missing --
    # this is the non-naive dry-run: you see exactly which 64-bit stream
    # every subsystem (env / attacks / v2x / v2v / policy / dqn) will
    # consume before installing anything.
    if args.dry_run:
        seed_cfg = build_seed_config(args.seed)
        print("=" * 70)
        print("INTEGRATED TRAINING -- DRY RUN (no episode will execute)")
        print("=" * 70)
        print(f"intersections : {args.intersections}")
        print(f"steps         : {args.steps}")
        print(f"attack_rate   : {args.attack_rate}")
        print(f"use_dqn       : {args.dqn and HAS_DQN} "
              f"(requested={args.dqn}, available={HAS_DQN})")
        print(f"dqn_threads   : {args.dqn_threads}")
        print(f"render_every  : {args.render_every}")
        print("")
        print(format_seed_config(seed_cfg))
        print("")
        if HAS_CORE:
            print("core deps     : OK")
            print("=" * 70)
            return 0
        print("core deps     : MISSING (see --check-deps for detail)")
        print("=" * 70)
        return 1

    # Hard gate: if the core set is missing we cannot train at all.
    # Print the full report so the user sees exactly what to install,
    # then exit non-zero.
    if not HAS_CORE:
        print(format_dependency_report(), file=sys.stderr)
        print("ERROR: core dependencies missing; cannot run training. "
              "Run with --check-deps for details.", file=sys.stderr)
        return 1

    metrics = run_integrated_episode(
        num_intersections=args.intersections,
        max_steps=args.steps,
        attack_rate=args.attack_rate,
        use_dqn=args.dqn,
        dqn_threads=args.dqn_threads,
        seed=args.seed,
        render_every=args.render_every,
    )
    # Echo the metrics as JSON on stdout for downstream tooling that may
    # want to capture the episode summary without parsing the banner.
    try:
        print(json.dumps(metrics, default=str, indent=2))
    except (TypeError, ValueError):
        # metrics may contain non-serialisable objects; default=str handles
        # most of them, but fall back to a repr if even that fails.
        print(repr(metrics))
    return 0


if __name__ == '__main__':
    sys.exit(main())
