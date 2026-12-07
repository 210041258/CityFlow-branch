#!/usr/bin/env python3
"""
synthetic_dataset.py
====================
A closed-form, "made-up" dataset laid out as a 3-D tensor of shape
(128, 64, 12).  No traffic simulator is invoked — every cell is computed
analytically from the same multiplicative factors used by
``analytical_surrogate.py`` and perturbed by the same logistic signature
used by ``scenario_advanced.py``.

    Axis 0 — 128 controllers      CONTROLLERS[i]
    Axis 1 —  64 scenarios        SCENARIO_KEYS[j]   (8 lat × 8 loss)
    Axis 2 —  12 conditions       CONDITION_KEYS[k]

    total = 128 × 64 × 12 = 98 304 cells

Presets
-------
    quick      16 ×  8 ×  4       ≈    512 cells
    standard   64 × 32 ×  8       ≈ 16 384 cells
    full      128 × 64 × 12       = 98 304 cells     (default)

CLI
---
    python synthetic_dataset.py                    # full default run
    python synthetic_dataset.py --preset quick     # 16 × 8 × 4
    python synthetic_dataset.py --export           # write CSV
    python synthetic_dataset.py --dump-npy         # write .npy tensor
    python synthetic_dataset.py --preset quick --train
    python synthetic_dataset.py --slice 7          # inspect controller 7
    python synthetic_dataset.py --quiet --export   # silent batch mode

Programmatic
------------
    from synthetic_dataset import SyntheticTrafficDataset

    ds = SyntheticTrafficDataset()                     # full preset
    ds = SyntheticTrafficDataset(preset='quick')       # lighter
    ds = SyntheticTrafficDataset.default(seed=7)       # factory
    ds = SyntheticTrafficDataset(
        training_ridge=0.01,
        training_features=('capacity', 'demand_mult', 'capacity_utilization'),
    )
    ds = SyntheticTrafficDataset(auto_build=True)      # build on init

    M = ds.build()                    # (n1, n2, n3) object array of dicts
    T = ds.as_tensor()                # (n1, n2, n3, F) numeric tensor
    metrics = ds.train_model()        # fit using scenario + condition features
    predictions = ds.predict_model()  # dataset-shaped predictions
    rec = ds[7, 3, 11]                # one record
"""

from __future__ import annotations

import argparse
import csv
import logging
import math
import random
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import product
from typing import Any, Optional, TypedDict

import numpy as np

logger = logging.getLogger(__name__)
__all__ = [
    "SyntheticTrafficDataset",
    "Config",
    "PresetSpec",
    "ConditionSpec",
    "validate_condition",
    "PRESETS",
    "CONDITIONS",
    "CONTROLLERS",
    "SCENARIO_KEYS",
    "CONDITION_KEYS",
    "CF_MODELS",
    "TRAIN_FEATURES",
]


# ===========================================================================
#  CONFIG  —  every tunable in one place, validated on construction
# ===========================================================================
class PresetSpec(TypedDict):
    n_ctrl: int
    n_scen: int
    n_cond: int
    n_steps: int | None


PRESETS: dict[str, PresetSpec] = {
    "quick":    {"n_ctrl": 16,  "n_scen": 8,  "n_cond": 4,  "n_steps": 20},
    "standard": {"n_ctrl": 64,  "n_scen": 32, "n_cond": 8,  "n_steps": 50},
    "full":     {"n_ctrl": 128, "n_scen": 64, "n_cond": 12, "n_steps": None},
}

for _preset_name, _preset in PRESETS.items():
    for _axis_name in ("n_ctrl", "n_scen", "n_cond"):
        _axis_size = _preset[_axis_name]
        if isinstance(_axis_size, bool) or not isinstance(_axis_size, int):
            raise TypeError(
                f"Preset {_preset_name!r} {_axis_name} must be an integer"
            )
        if _axis_size <= 0:
            raise ValueError(
                f"Preset {_preset_name!r} {_axis_name} must be positive"
            )
    _steps = _preset["n_steps"]
    if _steps is not None:
        if isinstance(_steps, bool) or not isinstance(_steps, int):
            raise TypeError(
                f"Preset {_preset_name!r} n_steps must be an integer or None"
            )
        if _steps <= 0:
            raise ValueError(
                f"Preset {_preset_name!r} n_steps must be positive or None"
            )

# Constants used by the factors — kept here so the class never refers to
# global magic numbers.
_CF_BENCHMARK = {
    "SAFE":  {"free_flow": {"in_system_s": 100.0},
            "congested": {"in_system_s": 230.0}},
    "GIPPS": {"free_flow": {"in_system_s": 105.0},
            "congested": {"in_system_s": 250.0}},
    "IDM":   {"free_flow": {"in_system_s": 102.0},
            "congested": {"in_system_s": 240.0}},
}
CF_MODELS = tuple(_CF_BENCHMARK)

SATURATION_FLOW_VPS = 0.5

K_CTRL_FAMILY = {
    "baseline":    1.26,
    "adaptive":    1.06,
    "coordinated": 1.00,
    "field":       0.98,
    "learning":    1.02,
    "resilient":   0.99,
}

RESILIENCE_FLATTENING = {
    "baseline":    1.00,
    "adaptive":    0.95,
    "coordinated": 0.90,
    "field":       0.85,
    "learning":    0.75,
    "resilient":   0.35,
}

_K_COMM_BASE_K     = 1.43 * 100.0
_K_COMM_BASE_X0    = 101.54 / 600.0
_K_COMM_BASE_L     = 0.60

_NUMERIC_COLS = (
    "travel_time_s", "queue_veh", "waiting_time_s", "throughput_vph",
    "mean_aoi_ms", "delivery_ratio",
    "K_ctrl", "K_comm", "K_nat", "K_dem",
    "severity", "true_value",
)

TRAIN_FEATURES = (
    "controller_family",
    "latency_ms",
    "loss_rate",
    "capacity",
    "demand_mult",
    "direction_bias",
    "ns",
    "ew",
    "traffic_load",
    "capacity_demand",
    "capacity_utilization",
)


@dataclass
class Config:
    """All tunable parameters, validated at construction."""

    seed:          int   = 42
    car_following: str   = "SAFE"
    sample_cf:     bool  = False
    noise_frac:    float = 0.06
    outlier_frac:  float = 0.02
    outlier_mult:  float = 2.2
    preset:        str   = "full"
    csv_path:      str   = "synthetic_dataset.csv"
    npy_path:      str   = "synthetic_tensor.npy"
    progress:      bool  = True
    auto_build:    bool  = False
    verbose:       bool  = True
    training_target: str = "travel_time_s"
    training_ridge: float = 1e-6
    training_features: tuple[str, ...] = TRAIN_FEATURES

    def __post_init__(self) -> None:
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise TypeError(f"seed must be an integer; got {type(self.seed).__name__}.")
        if self.preset not in PRESETS:
            raise ValueError(
                f"Unknown preset {self.preset!r}. "
                f"Choose from {tuple(PRESETS)}."
            )
        preset = PRESETS[self.preset]
        axis_limits = (
            ("n_ctrl", len(CONTROLLERS)),
            ("n_scen", len(SCENARIO_KEYS)),
            ("n_cond", len(CONDITION_KEYS)),
        )
        for axis_name, axis_limit in axis_limits:
            if preset[axis_name] > axis_limit:
                raise ValueError(
                    f"Preset {self.preset!r} {axis_name}={preset[axis_name]} "
                    f"exceeds axis size {axis_limit}"
                )
        if self.car_following not in CF_MODELS:
            raise ValueError(
                f"Unknown car_following {self.car_following!r}. "
                f"Choose from {CF_MODELS}."
            )
        if not math.isfinite(self.noise_frac) or not 0.0 <= self.noise_frac < 1.0:
            raise ValueError(f"noise_frac must be in [0, 1); got {self.noise_frac}.")
        if not math.isfinite(self.outlier_frac) or not 0.0 <= self.outlier_frac <= 1.0:
            raise ValueError(f"outlier_frac must be in [0, 1]; got {self.outlier_frac}.")
        if not math.isfinite(self.outlier_mult) or self.outlier_mult <= 0.0:
            raise ValueError(f"outlier_mult must be > 0; got {self.outlier_mult}.")
        if self.training_target not in _NUMERIC_COLS:
            raise ValueError(
                f"Unknown training target {self.training_target!r}. "
                f"Choose from {_NUMERIC_COLS}."
            )
        if (
            isinstance(self.training_ridge, bool)
            or not isinstance(self.training_ridge, (int, float))
            or not math.isfinite(self.training_ridge)
            or self.training_ridge < 0.0
        ):
            raise ValueError("training_ridge must be finite and non-negative")
        if (
            not isinstance(self.training_features, tuple)
            or not self.training_features
            or not all(isinstance(name, str) for name in self.training_features)
        ):
            raise ValueError("training_features must be a non-empty tuple")
        if len(set(self.training_features)) != len(self.training_features):
            raise ValueError("training_features must not contain duplicates")
        unknown_features = [
            name for name in self.training_features if name not in TRAIN_FEATURES
        ]
        if unknown_features:
            raise ValueError(
                f"Unknown training feature(s): {unknown_features}. "
                f"Choose from {TRAIN_FEATURES}."
            )


# ===========================================================================
#  AXIS 0 — 128 CONTROLLERS, built family-by-family
# ===========================================================================
_FAMILY_SPEC = {
    "baseline": {
        "count": 16,
        "bases": ["fixed-time", "actuated", "semi-actuated", "pretimed",
                "gap-out", "cycle-72", "phase-split", "dual-ring"],
    },
    "adaptive": {
        "count": 16,
        "bases": ["adaptive", "adapt-p", "adapt-pi", "adapt-pid",
                "adapt-q", "adapt-a3c", "adapt-lin", "adapt-nonlin"],
    },
    "coordinated": {
        "count": 16,
        "bases": ["coord", "coord-green", "offset-opt", "platoon",
                "green-wave", "green-sync", "flow-sync", "bidir-wave"],
    },
    "field": {
        "count": 32,
        "bases": ["max-pressure", "scats", "scoot", "multiband",
                "mpc", "fuzzy", "weather", "bike",
                "transit", "emergency", "ped-adapt", "rideshare",
                "max-flow", "split-opt", "cycle-opt", "offset-p"],
    },
    "learning": {
        "count": 24,
        "bases": ["idqn", "coop-marl", "ppo-marl", "sac-marl",
                "td3-marl", "a2c-marl", "ddpg-marl", "rainbow",
                "iqn", "cql", "iql", "bc-marl"],
    },
    "resilient": {
        "count": 24,
        "bases": ["res-marl", "res-dqn", "res-ppo", "byz-robust",
                "fed-marl", "sec-agg", "robust-td3", "res-sac",
                "res-td3", "res-a2c", "res-ddpg", "res-iqn"],
    },
}
assert sum(s["count"] for s in _FAMILY_SPEC.values()) == 128


def _build_controllers() -> dict[str, str]:
    """Return an ordered, collision-safe ``controller -> family`` map."""
    out: dict[str, str] = {}

    for family, spec in _FAMILY_SPEC.items():
        bases = tuple(spec["bases"])
        count = int(spec["count"])

        if count < 0:
            raise ValueError(f"Invalid controller count for {family!r}: {count}")
        if count and not bases:
            raise ValueError(f"Family {family!r} has no base controller names")

        names: list[str] = []
        for index in range(count):
            if index < len(bases):
                names.append(bases[index])
                continue

            offset = index - len(bases)
            cycle = offset // len(bases)
            base = bases[offset % len(bases)]
            candidate = f"{base}-v{2 + cycle}"

            # Defensive handling for future base names that already contain
            # a numeric suffix: keep every controller name globally unique.
            suffix = 2
            while candidate in out or candidate in names:
                suffix += 1
                candidate = f"{base}-v{suffix + cycle}"
            names.append(candidate)

        for name in names:
            if name in out:
                raise ValueError(f"Duplicate controller name: {name}")
            out[name] = family

    return out


CONTROLLER_FAMILY: dict[str, str] = _build_controllers()
CONTROLLERS: tuple[str, ...] = tuple(CONTROLLER_FAMILY)
assert len(CONTROLLERS) == 128


# ===========================================================================
#  AXIS 1 — 64 SCENARIOS (8 latencies × 8 loss rates)
# ===========================================================================
_LATENCY_GRID = np.linspace(10.0, 1000.0, 8)
_LOSS_GRID    = np.linspace(0.005, 0.650, 8)

SCENARIOS: dict[str, dict[str, float]] = {}
_SCENARIO_KEYS: list[str] = []
for _i, _lat in enumerate(_LATENCY_GRID):
    for _j, _loss in enumerate(_LOSS_GRID):
        _key = f"S{_i * 8 + _j + 1:02d}"
        SCENARIOS[_key] = {"latency_ms": float(_lat), "loss_rate": float(_loss)}
        _SCENARIO_KEYS.append(_key)
SCENARIO_KEYS: tuple[str, ...] = tuple(_SCENARIO_KEYS)
assert len(SCENARIO_KEYS) == 64


# ===========================================================================
#  AXIS 2 — 12 CONDITIONS
# ===========================================================================
class ConditionSpec(TypedDict):
    capacity: float
    demand_mult: float
    direction_bias: float
    ns: float
    ew: float


_CONDITION_FIELDS = frozenset(
    {"capacity", "demand_mult", "direction_bias", "ns", "ew"}
)


def validate_condition(key: str, spec: ConditionSpec) -> None:
    """Validate a condition key and its complete parameter specification."""
    if not isinstance(key, str) or not key.strip():
        raise ValueError("Condition keys must be non-empty strings")

    if not isinstance(spec, dict):
        raise TypeError(f"Condition {key!r} specification must be a dictionary")

    fields = set(spec)
    missing = _CONDITION_FIELDS - fields
    extra = fields - _CONDITION_FIELDS
    if missing:
        raise ValueError(
            f"Condition {key!r} is missing fields: {sorted(missing)}"
        )
    if extra:
        raise ValueError(
            f"Condition {key!r} has unknown fields: {sorted(extra)}"
        )

    for field_name, field_value in spec.items():
        if isinstance(field_value, bool) or not isinstance(field_value, (int, float)):
            raise TypeError(
                f"Condition {key!r} {field_name} must be numeric"
            )
        if not math.isfinite(float(field_value)):
            raise ValueError(
                f"Condition {key!r} {field_name} must be finite"
            )

    if not 0.1 <= spec["capacity"] <= 1.5:
        raise ValueError(
            f"Condition {key!r} capacity must be in [0.1, 1.5]"
        )
    if not 0.1 <= spec["demand_mult"] <= 3.0:
        raise ValueError(
            f"Condition {key!r} demand_mult must be in [0.1, 3.0]"
        )
    if not -1.0 <= spec["direction_bias"] <= 1.0:
        raise ValueError(
            f"Condition {key!r} direction_bias must be in [-1.0, 1.0]"
        )
    for flow_name in ("ns", "ew"):
        if not 0.0 <= spec[flow_name] <= 1.0:
            raise ValueError(
                f"Condition {key!r} {flow_name} must be in [0.0, 1.0]"
            )


CONDITIONS: dict[str, ConditionSpec] = {
    "C01-clear":        {"capacity": 1.00, "demand_mult": 1.00, "direction_bias": 0.00, "ns": 0.30, "ew": 0.30},
    "C02-rain":         {"capacity": 0.85, "demand_mult": 0.95, "direction_bias": 0.05, "ns": 0.28, "ew": 0.32},
    "C03-snow":         {"capacity": 0.60, "demand_mult": 0.80, "direction_bias": 0.10, "ns": 0.26, "ew": 0.24},
    "C04-hailstorm":    {"capacity": 0.45, "demand_mult": 0.55, "direction_bias": 0.00, "ns": 0.22, "ew": 0.22},
    "C05-flooding":     {"capacity": 0.35, "demand_mult": 0.50, "direction_bias": 0.05, "ns": 0.20, "ew": 0.20},
    "C06-accident":     {"capacity": 0.55, "demand_mult": 0.90, "direction_bias": 0.25, "ns": 0.35, "ew": 0.25},
    "C07-major-crash":  {"capacity": 0.40, "demand_mult": 0.85, "direction_bias": 0.30, "ns": 0.36, "ew": 0.24},
    "C08-rush-am":      {"capacity": 0.95, "demand_mult": 1.35, "direction_bias": 0.30, "ns": 0.40, "ew": 0.18},
    "C09-rush-pm":      {"capacity": 0.95, "demand_mult": 1.35, "direction_bias": 0.30, "ns": 0.18, "ew": 0.40},
    "C10-oversat":      {"capacity": 1.00, "demand_mult": 1.60, "direction_bias": 0.00, "ns": 0.60, "ew": 0.50},
    "C11-blackout":     {"capacity": 1.00, "demand_mult": 0.85, "direction_bias": 0.00, "ns": 0.28, "ew": 0.28},
    "C12-power-outage": {"capacity": 0.90, "demand_mult": 0.75, "direction_bias": 0.00, "ns": 0.26, "ew": 0.26},
}

for _condition_key, _condition in CONDITIONS.items():
    validate_condition(_condition_key, _condition)

CONDITION_KEYS = tuple(CONDITIONS)
if len(CONDITION_KEYS) != 12:
    raise ValueError(
        f"Expected 12 conditions, but found {len(CONDITION_KEYS)}"
    )


# ===========================================================================
#  LOGISTIC SIGNATURE  —  f(x) = L / (1 + exp(-k * (x - x0)))
# ===========================================================================
@dataclass(frozen=True, slots=True)
class LogisticSignature:
    """A validated, overflow-safe logistic signature.

    The object is callable and exposes its complete parameter set, evaluation,
    derivative, and inverse helpers.  ``x`` may be a scalar or NumPy array;
    scalar calls keep the original ``float`` return contract.
    """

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
    def parameters(self) -> tuple[float, float, float]:
        """Return the signature assets ``(L, k, x0)``."""
        return (self.L, self.k, self.x0)

    @property
    def midpoint(self) -> float:
        """Return the input value at which the signature is at 50% of ``L``."""
        return self.x0

    def evaluate(self, x: float | np.ndarray) -> float | np.ndarray:
        """Evaluate the logistic function without overflowing."""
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
        """Return the analytical first derivative with respect to ``x``."""
        values = np.asarray(x, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Logistic signature input must be finite")

        z = self.k * (values - self.x0)
        abs_z = np.abs(z)
        result = self.L * self.k * np.exp(-abs_z) / (
            (1.0 + np.exp(-abs_z)) ** 2
        )
        if np.ndim(result) == 0:
            return float(result)
        return result

    def inverse(self, y: float) -> float:
        """Map an interior output value ``y`` back to its input ``x``."""
        if not math.isfinite(y):
            raise ValueError("Logistic signature output must be finite")
        if y <= 0.0 or y >= self.L:
            raise ValueError("Inverse output must be strictly between 0 and L")
        if self.k == 0.0:
            raise ValueError("Inverse is undefined for k = 0")

        return float(self.x0 - math.log(self.L / y - 1.0) / self.k)

    def __call__(self, x: float | np.ndarray) -> float | np.ndarray:
        """Callable alias for :meth:`evaluate`."""
        return self.evaluate(x)


# --- 2-D signature grid -----------------------------------------------
# The scenario axis is an 8 x 8 latency/loss grid.  Build each signature from
# that grid (rather than from the row-major scenario index) so neighbouring
# scenarios receive continuous, closed parameter shapes with no uncovered gaps.
def _scenario_signature_assets(latency_index: int,
                            loss_index: int) -> tuple[float, float, float]:
    """Return ``(L, k, x0)`` for one point in the scenario grid."""
    if not 0 <= latency_index < 8 or not 0 <= loss_index < 8:
        raise IndexError("Scenario signature grid position must be within 8 x 8")

    latency = latency_index / 7.0
    loss = loss_index / 7.0

    # Weighted stress with a small latency-loss interaction.  Smoothstep closes
    # the parameter shape over both grid directions and avoids abrupt gaps.
    stress = np.clip(
        0.58 * latency + 0.42 * loss + 0.08 * latency * loss,
        0.0,
        1.0,
    )
    stress = float(stress * stress * (3.0 - 2.0 * stress))

    L = 140.0 + 151.2 * stress
    k = 0.0143 + 0.01887 * stress
    x0 = 0.05 + 0.315 * stress
    return L, k, x0


SCENARIO_SIGNATURES: dict[str, LogisticSignature] = {}
for _latency_index in range(8):
    for _loss_index in range(8):
        _scenario_key = f"S{_latency_index * 8 + _loss_index + 1:02d}"
        _L, _k, _x0 = _scenario_signature_assets(_latency_index, _loss_index)
        SCENARIO_SIGNATURES[_scenario_key] = LogisticSignature(
            L=_L,
            k=_k,
            x0=_x0,
        )

assert len(SCENARIO_SIGNATURES) == len(SCENARIO_KEYS) == 64
assert tuple(SCENARIO_SIGNATURES) == SCENARIO_KEYS


# ===========================================================================
#  THE DATASET CLASS
# ===========================================================================
@dataclass
class SyntheticTrafficDataset:
    """
    Generates the tensor ``M`` with shape ``(n_ctrl, n_scen, n_cond)``:

        M[i, j, k]  ==  record for
                        CONTROLLERS[i]
                    × SCENARIO_KEYS[j]
                    × CONDITION_KEYS[k]

    All parameters fall back to :class:`Config` defaults.  Presets
    (``'quick'`` / ``'standard'`` / ``'full'``) shrink the axes.
    """

    # ---- config-replicated fields (so dataclass introspection works) ----
    seed:          int   = 42
    car_following: str   = "SAFE"
    sample_cf:     bool  = False
    noise_frac:    float = 0.06
    outlier_frac:  float = 0.02
    outlier_mult:  float = 2.2
    csv_path:      str   = "synthetic_dataset.csv"
    npy_path:      str   = "synthetic_tensor.npy"
    preset:        str   = "full"       
    progress:      bool  = True
    auto_build:    bool  = False
    verbose:       bool  = True
    training_target: str = "travel_time_s"
    training_ridge: float = 1e-6
    training_features: tuple[str, ...] = TRAIN_FEATURES

    # ---- internal state (not part of the dataclass surface) ------------
    _cfg:       Config               = field(init=False, repr=False, compare=False)
    _ctrls:     tuple[str, ...]      = field(init=False, repr=False, compare=False)
    _scens:     tuple[str, ...]      = field(init=False, repr=False, compare=False)
    _conds:     tuple[str, ...]      = field(init=False, repr=False, compare=False)
    _shape:     tuple[int, int, int] = field(init=False, repr=False, compare=False)
    _arrays:    Optional[dict[str, np.ndarray]] = field(init=False, repr=False, compare=False, default=None)
    _M:         Optional[np.ndarray] = field(init=False, repr=False, compare=False, default=None)
    _T:         Optional[np.ndarray] = field(init=False, repr=False, compare=False, default=None)
    _model:     Optional[dict[str, Any]] = field(init=False, repr=False, compare=False, default=None)

    NUMERIC_COLS: tuple[str, ...] = _NUMERIC_COLS

    # ------------------------------------------------------------------ init
    def __post_init__(self) -> None:
        self._cfg = Config(
            seed=self.seed,
            car_following=self.car_following,
            sample_cf=self.sample_cf,
            noise_frac=self.noise_frac,
            outlier_frac=self.outlier_frac,
            outlier_mult=self.outlier_mult,
            preset=self.preset,
            csv_path=self.csv_path,
            npy_path=self.npy_path,
            progress=self.progress,
            auto_build=self.auto_build,
            verbose=self.verbose,
            training_target=self.training_target,
            training_ridge=self.training_ridge,
            training_features=self.training_features,
        )
        p = PRESETS[self._cfg.preset]
        self._ctrls = CONTROLLERS[: p["n_ctrl"]]
        self._scens = SCENARIO_KEYS[: p["n_scen"]]
        self._conds = CONDITION_KEYS[: p["n_cond"]]
        self._shape = (len(self._ctrls), len(self._scens), len(self._conds))
        if self._cfg.auto_build:
            self.build()

    # ---------------------------------------------------------- factories
    @classmethod
    def default(cls, **overrides: Any) -> "SyntheticTrafficDataset":
        """Factory returning a dataset with the module's default config."""
        cfg = Config(**overrides) if overrides else Config()
        return cls(**cfg.__dict__)

    # -------------------------------------------------------- introspection
    @property
    def shape(self) -> tuple[int, int, int]:
        """Shape of the underlying tensor."""
        return self._shape

    @property
    def size(self) -> int:
        """Total number of cells."""
        return self._shape[0] * self._shape[1] * self._shape[2]

    def __len__(self) -> int:
        return self.size

    def __repr__(self) -> str:
        state = "built" if self._M is not None else "empty"
        return (f"SyntheticTrafficDataset(preset={self.preset!r}, "
                f"shape={self._shape}, seed={self.seed}, {state})")

    # ------------------------------------------------------------- access
    def __getitem__(self, key: tuple[int, int, int]) -> dict[str, Any]:
        i, j, k = key
        return self._ensure_records()[i, j, k]

    def __iter__(self) -> Iterator[dict[str, Any]]:
        M = self._ensure_records()
        for i, j, k in product(range(self._shape[0]),
                            range(self._shape[1]),
                            range(self._shape[2])):
            yield M[i, j, k]

    # =========================================================================
    #  FACTORS — vectorised, closed-form (mirror the scalar versions
    #  that used to live in `cell()`).
    # =========================================================================
    @staticmethod
    def _K_comm_vector(family_flat: np.ndarray,
                    latency: np.ndarray,
                    loss: np.ndarray) -> np.ndarray:
        rho = 0.5 * (latency / 600.0) + 0.5 * loss
        k   = _K_COMM_BASE_K / family_flat
        x0  = _K_COMM_BASE_X0 * (1.0 + 0.5 * (1.0 - family_flat))
        L   = _K_COMM_BASE_L * family_flat
        return 1.0 + L / (1.0 + np.exp(-k * (rho - x0)))

    @staticmethod
    def _K_nat_vector(capacity: np.ndarray, demand_mult: np.ndarray,
                    bias: np.ndarray) -> np.ndarray:
        return ((1.0 / np.maximum(capacity, 0.1))
                * (1.0 + 0.35 * (demand_mult - 1.0))
                * (1.0 + 0.15 * np.abs(bias)))

    @staticmethod
    def _K_dem_vector(ns: np.ndarray, ew: np.ndarray,
                    capacity: np.ndarray) -> np.ndarray:
        arrival = ns + ew
        service = 2 * SATURATION_FLOW_VPS * capacity * 10.0
        rho = np.minimum(0.95, arrival / np.maximum(service, 1e-6))
        return 1.0 / (1.0 - rho)

    # =========================================================================
    #  VECTORISED CORE — computes every numeric field as an array of shape
    #  (n1, n2, n3) in a single pass.
    # =========================================================================
    def _compute_arrays(self, force: bool = False) -> dict[str, np.ndarray]:
        if self._arrays is not None and not force:
            return self._arrays

        n1, n2, n3 = self._shape
        rng = np.random.default_rng(self._cfg.seed)

        # --- axis vectors -----------------------------------------------
        ctrl_family = np.array([CONTROLLER_FAMILY[c] for c in self._ctrls])
        kc   = np.array([K_CTRL_FAMILY[f] for f in ctrl_family])           # (n1,)
        flat = np.array([RESILIENCE_FLATTENING[f] for f in ctrl_family])   # (n1,)

        latency = np.array([SCENARIOS[s]["latency_ms"] for s in self._scens])
        loss    = np.array([SCENARIOS[s]["loss_rate"]  for s in self._scens])

        sig_L  = np.array([SCENARIO_SIGNATURES[s].L  for s in self._scens])
        sig_k  = np.array([SCENARIO_SIGNATURES[s].k  for s in self._scens])
        sig_x0 = np.array([SCENARIO_SIGNATURES[s].x0 for s in self._scens])

        cap   = np.array([CONDITIONS[c]["capacity"]       for c in self._conds])
        dmult = np.array([CONDITIONS[c]["demand_mult"]    for c in self._conds])
        bias  = np.array([CONDITIONS[c]["direction_bias"] for c in self._conds])
        ns    = np.array([CONDITIONS[c]["ns"]             for c in self._conds])
        ew    = np.array([CONDITIONS[c]["ew"]             for c in self._conds])

        # --- broadcast to (n1, n2, n3) ----------------------------------
        kc_b    = kc[:, None, None]
        flat_b  = flat[:, None, None]
        lat_b   = latency[None, :, None]
        loss_b  = loss[None, :, None]
        sigL_b  = sig_L[None, :, None]
        sigk_b  = sig_k[None, :, None]
        sigx0_b = sig_x0[None, :, None]
        cap_b   = cap[None, None, :]
        dmult_b = dmult[None, None, :]
        bias_b  = bias[None, None, :]
        ns_b    = ns[None, None, :]
        ew_b    = ew[None, None, :]

        # --- severities --------------------------------------------------
        sev_comm   = 0.5 * (lat_b / 600.0) + 0.5 * loss_b
        sev_nat    = 1.0 - cap_b
        sev_dem    = np.minimum(0.5, (ns_b + ew_b - 0.6) / 1.2)
        sev        = 0.5 * sev_comm + 0.3 * sev_nat + 0.2 * sev_dem
        congestion = np.minimum(0.99,
                                0.4 * sev_comm + 0.4 * sev_nat + 0.2 * sev_dem)

        # --- car-following base time ------------------------------------
        ff_lut = np.array([_CF_BENCHMARK[c]["free_flow"]["in_system_s"]
                        for c in CF_MODELS])
        cg_lut = np.array([_CF_BENCHMARK[c]["congested"]["in_system_s"]
                        for c in CF_MODELS])
        if self._cfg.sample_cf:
            cf_idx = rng.integers(0, len(CF_MODELS), size=(n1, n2, n3))
            ff = ff_lut[cf_idx]
            cg = cg_lut[cf_idx]
        else:
            idx = CF_MODELS.index(self._cfg.car_following)
            ff, cg = ff_lut[idx], cg_lut[idx]

        w    = np.clip(congestion, 0.0, 1.0)
        base = (1.0 - w) * ff + w * cg

        # --- multiplicative factors -------------------------------------
        K_comm = self._K_comm_vector(flat_b, lat_b, loss_b)   # (n1, n2, 1)
        K_nat  = self._K_nat_vector(cap_b, dmult_b, bias_b)   # (1, 1, n3)
        K_dem  = self._K_dem_vector(ns_b * dmult_b,
                                    ew_b * dmult_b,
                                    cap_b)                    # (1, 1, n3)

        raw = base * kc_b * K_comm * K_nat * K_dem

        # --- logistic correction ----------------------------------------
        # log_c = sig(sev) / sig(x0) = 2 / (1 + exp(-k (sev - x0)))
        log_c      = 2.0 / (1.0 + np.exp(-sigk_b * (sev - sigx0_b)))
        true_value = raw * (0.85 + 0.30 * log_c)

        # --- noise + outliers -------------------------------------------
        noisy = true_value * (1.0 + rng.normal(0.0, self._cfg.noise_frac,
                                            size=true_value.shape))
        outlier = rng.random(size=true_value.shape) < self._cfg.outlier_frac
        noisy = np.where(outlier, noisy * self._cfg.outlier_mult, noisy)

        # --- derived metrics --------------------------------------------
        travel = np.maximum(5.0, noisy)
        excess = np.maximum(0.0, travel / np.maximum(base, 1.0) - 1.0)

        queue = np.maximum(0.0, 3.0 + 12.0 * excess
                                + rng.normal(0.0, 0.6, size=travel.shape))
        wait  = np.maximum(0.0, 5.0 + 20.0 * excess
                                + rng.normal(0.0, 1.2, size=travel.shape))
        thr   = np.maximum(50.0, 950.0 / (1.0 + 0.9 * excess))
        aoi   = np.maximum(0.0, 40.0 + 350.0 * sev_comm
                                + 20.0 * np.abs(rng.normal(0.0, 1.0,
                                                        size=travel.shape)))
        deliver = np.clip(
            0.99 - 0.55 * sev_comm - 0.20 * sev_nat
                + rng.normal(0.0, 0.01, size=travel.shape),
            0.0, 1.0,
        )

        # --- pack into a dict; broadcast singletons so every array
        #     shares the same (n1, n2, n3) shape -------------------------
        def _broadcast(x: np.ndarray) -> np.ndarray:
            return np.broadcast_to(x, (n1, n2, n3)).copy()

        arrays: dict[str, np.ndarray] = {
            "travel_time_s":  _broadcast(travel),
            "queue_veh":      _broadcast(queue),
            "waiting_time_s": _broadcast(wait),
            "throughput_vph": _broadcast(thr),
            "mean_aoi_ms":    _broadcast(aoi),
            "delivery_ratio": _broadcast(deliver),
            "K_ctrl":         _broadcast(kc_b * np.ones_like(base)),
            "K_comm":         _broadcast(K_comm * np.ones_like(base)),
            "K_nat":          _broadcast(K_nat  * np.ones_like(base)),
            "K_dem":          _broadcast(K_dem  * np.ones_like(base)),
            "severity":       _broadcast(sev),
            "true_value":     _broadcast(true_value),
        }
        self._arrays = arrays
        return arrays

    # =========================================================================
    #  BUILDERS
    # =========================================================================
    def _ensure_records(self) -> np.ndarray:
        if self._M is None:
            self.build()
        assert self._M is not None
        return self._M

    def build(self, force: bool = False) -> np.ndarray:
        """
        Build and return the ``(n1, n2, n3)`` object array of dict records.

        Results are cached — pass ``force=True`` to rebuild.
        """
        if self._M is not None and not force:
            return self._M

        arrays = self._compute_arrays(force=force)
        n1, n2, n3 = self._shape

        if self._cfg.progress and self._cfg.verbose and self.size > 1000:
            print(f"  building M with shape {(n1, n2, n3)} "
                f"= {self.size:,} cells ...")

        # Pre-extract per-axis names for fast dict construction.
        ctrl_names = np.array(self._ctrls)[:, None, None]
        scen_names = np.array(self._scens)[None, :, None]
        cond_names = np.array(self._conds)[None, None, :]

        M = np.empty((n1, n2, n3), dtype=object)
        for i, j, k in product(range(n1), range(n2), range(n3)):
            M[i, j, k] = {
                "i": i, "j": j, "k": k,
                "controller":     ctrl_names[i, 0, 0],
                "car_following":  self._cfg.car_following,
                "scenario":       scen_names[0, j, 0],
                "condition":      cond_names[0, 0, k],
                "travel_time_s":  round(float(arrays["travel_time_s"][i, j, k]), 3),
                "queue_veh":      round(float(arrays["queue_veh"][i, j, k]), 3),
                "waiting_time_s": round(float(arrays["waiting_time_s"][i, j, k]), 3),
                "throughput_vph": round(float(arrays["throughput_vph"][i, j, k]), 2),
                "mean_aoi_ms":    round(float(arrays["mean_aoi_ms"][i, j, k]), 2),
                "delivery_ratio": round(float(arrays["delivery_ratio"][i, j, k]), 4),
                "K_ctrl":         round(float(arrays["K_ctrl"][i, j, k]), 4),
                "K_comm":         round(float(arrays["K_comm"][i, j, k]), 4),
                "K_nat":          round(float(arrays["K_nat"][i, j, k]), 4),
                "K_dem":          round(float(arrays["K_dem"][i, j, k]), 4),
                "severity":       round(float(arrays["severity"][i, j, k]), 4),
                "true_value":     round(float(arrays["true_value"][i, j, k]), 3),
            }
        self._M = M
        return M

    def _model_feature_matrix(
        self,
        M: np.ndarray,
        selected_features: tuple[str, ...],
    ) -> tuple[np.ndarray, tuple[str, ...]]:
        """Create aligned features from each record's controller/scenario/condition."""
        if M.shape != self._shape:
            raise ValueError(f"M.shape must be {self._shape}; got {M.shape}")

        families = tuple(sorted(set(CONTROLLER_FAMILY.values())))
        family_index = {family: index for index, family in enumerate(families)}
        records = M.reshape(-1)
        controllers: list[str] = []
        scenarios: list[str] = []
        conditions: list[str] = []
        for index, record in enumerate(records):
            if not isinstance(record, dict):
                raise TypeError(f"Record {index} must be a dictionary")
            try:
                controllers.append(record["controller"])
                scenarios.append(record["scenario"])
                conditions.append(record["condition"])
            except KeyError as exc:
                raise KeyError(
                    f"Record {index} lacks feature field {exc.args[0]!r}"
                ) from exc

        try:
            family_ids = np.fromiter(
                (
                    family_index[CONTROLLER_FAMILY[controller]]
                    for controller in controllers
                ),
                dtype=int,
                count=self.size,
            )
            latency = np.fromiter(
                (SCENARIOS[key]["latency_ms"] for key in scenarios),
                dtype=float,
                count=self.size,
            )
            loss = np.fromiter(
                (SCENARIOS[key]["loss_rate"] for key in scenarios),
                dtype=float,
                count=self.size,
            )
            condition_data = {
                name: np.fromiter(
                    (CONDITIONS[key][name] for key in conditions),
                    dtype=float,
                    count=self.size,
                )
                for name in (
                    "capacity",
                    "demand_mult",
                    "direction_bias",
                    "ns",
                    "ew",
                )
            }
        except KeyError as exc:
            raise ValueError(f"Unknown controller, scenario, or condition: {exc}") from exc

        family_features = np.eye(len(families), dtype=float)[family_ids]
        capacity = condition_data["capacity"]
        demand = condition_data["demand_mult"]
        ns = condition_data["ns"]
        ew = condition_data["ew"]
        traffic_load = ns + ew
        capacity_utilization = np.minimum(
            0.95,
            traffic_load * demand / np.maximum(10.0 * capacity, 1e-6),
        )
        available_features = {
            "controller_family": family_features,
            "latency_ms": latency,
            "loss_rate": loss,
            "capacity": capacity,
            "demand_mult": demand,
            "direction_bias": condition_data["direction_bias"],
            "ns": ns,
            "ew": ew,
            "traffic_load": traffic_load,
            "capacity_demand": capacity * demand,
            "capacity_utilization": capacity_utilization,
        }
        feature_columns: list[np.ndarray] = []
        feature_names_list: list[str] = []
        for name in selected_features:
            values = available_features[name]
            if name == "controller_family":
                feature_columns.append(values)
                feature_names_list.extend(
                    f"family:{family}" for family in families
                )
            else:
                feature_columns.append(values[:, None])
                feature_names_list.append(name)

        features = np.column_stack(feature_columns)
        feature_names = tuple(feature_names_list)
        return features, feature_names

    def as_tensor(self, M: Optional[np.ndarray] = None,
                cols: Optional[tuple[str, ...]] = None) -> np.ndarray:
        """
        Return a dense numeric tensor of shape ``(n1, n2, n3, F)``.

        If ``M`` is supplied, numeric values are reconstructed from that
        object array.  Otherwise, cached array values are returned directly.
        Unknown columns raise ``KeyError`` instead of failing opaquely.
        """
        cols = cols or self.NUMERIC_COLS
        unknown = [name for name in cols if name not in self.NUMERIC_COLS]
        if unknown:
            raise KeyError(f"Unknown numeric column(s): {unknown}")

        if M is None:
            arrays = self._compute_arrays()
            return np.stack([arrays[name] for name in cols], axis=-1)

        if M.shape != self._shape:
            raise ValueError(f"M.shape must be {self._shape}; got {M.shape}")

        n1, n2, n3 = M.shape
        tensor = np.empty((n1, n2, n3, len(cols)), dtype=float)
        for i, j, k in product(range(n1), range(n2), range(n3)):
            record = M[i, j, k]
            for f, name in enumerate(cols):
                if name not in record:
                    raise KeyError(f"Record [{i}, {j}, {k}] lacks column {name!r}")
                tensor[i, j, k, f] = float(record[name])
        return tensor

    build_numeric = as_tensor  # explicit alias

    def train_model(
        self,
        target: Optional[str] = None,
        M: Optional[np.ndarray] = None,
        ridge: Optional[float] = None,
    ) -> dict[str, Any]:
        """Fit a ridge model; returned scores describe this training data."""
        target = self._cfg.training_target if target is None else target
        ridge = self._cfg.training_ridge if ridge is None else ridge
        if target not in self.NUMERIC_COLS:
            raise KeyError(f"Unknown training target {target!r}")
        if isinstance(ridge, bool) or not isinstance(ridge, (int, float)):
            raise TypeError("ridge must be a finite, non-negative number")
        ridge = float(ridge)
        if not math.isfinite(ridge) or ridge < 0.0:
            raise ValueError("ridge must be a finite, non-negative value")

        M = self._ensure_records() if M is None else M
        if M.shape != self._shape:
            raise ValueError(f"M.shape must be {self._shape}; got {M.shape}")

        selected_features = self._cfg.training_features
        X, feature_names = self._model_feature_matrix(M, selected_features)
        y = self.as_tensor(M, cols=(target,)).reshape(-1)
        if y.size < 2:
            raise ValueError("At least two records are required to train a model")
        if not np.all(np.isfinite(y)):
            raise ValueError(f"Training target {target!r} contains non-finite values")

        mean = X.mean(axis=0)
        scale = X.std(axis=0)
        scale[scale < 1e-12] = 1.0
        X_scaled = (X - mean) / scale
        y_mean = float(y.mean())
        try:
            if ridge:
                penalty = np.sqrt(ridge) * np.eye(X_scaled.shape[1])
                fit_X = np.vstack((X_scaled, penalty))
                fit_y = np.concatenate((y - y_mean, np.zeros(X_scaled.shape[1])))
            else:
                fit_X = X_scaled
                fit_y = y - y_mean
            coefficients, _, _, _ = np.linalg.lstsq(fit_X, fit_y, rcond=None)
        except np.linalg.LinAlgError as exc:
            raise RuntimeError("Unable to solve the ridge regression system") from exc

        predictions = y_mean + X_scaled @ coefficients
        residual = y - predictions
        ss_res = float(residual @ residual)
        ss_tot = float((y - y_mean) @ (y - y_mean))
        if ss_tot <= 1e-12:
            r2 = 1.0 if ss_res <= 1e-12 else 0.0
        else:
            r2 = 1.0 - ss_res / ss_tot

        self._model = {
            "target": target,
            "ridge": ridge,
            "selected_features": selected_features,
            "feature_names": feature_names,
            "mean": mean,
            "scale": scale,
            "coefficients": coefficients,
            "y_mean": y_mean,
            "metrics": {
                "rmse": float(np.sqrt(np.mean(residual ** 2))),
                "mae": float(np.mean(np.abs(residual))),
                "r2": float(r2),
            },
        }
        return {
            "target": target,
            "n_samples": int(y.size),
            "n_features": len(feature_names),
            "selected_features": selected_features,
            "ridge": ridge,
            "metrics_scope": "training",
            **self._model["metrics"],
        }

    def predict_model(
        self,
        M: Optional[np.ndarray] = None,
        target: Optional[str] = None,
    ) -> np.ndarray:
        """Predict the trained target over the dataset shape.

        If no model is fitted, a default model is fitted on ``M`` or this
        dataset. Pass ``target`` to fit a different numeric target.
        """
        M = self._ensure_records() if M is None else M
        if M.shape != self._shape:
            raise ValueError(f"M.shape must be {self._shape}; got {M.shape}")

        if target is not None and target not in self.NUMERIC_COLS:
            raise KeyError(f"Unknown training target {target!r}")
        if self._model is None or (
            target is not None and target != self._model["target"]
        ):
            self.train_model(target=target, M=M)
        model = self._model
        assert model is not None

        X, feature_names = self._model_feature_matrix(
            M,
            model["selected_features"],
        )
        if feature_names != model["feature_names"]:
            raise ValueError("Model feature schema does not match this dataset")
        scaled = (X - model["mean"]) / model["scale"]
        return (
            model["y_mean"] + scaled @ model["coefficients"]
        ).reshape(self._shape)

    # =========================================================================
    #  SLICES — read-only views over the object array
    # =========================================================================
    def slice_controller(self, i: int, M: Optional[np.ndarray] = None) -> np.ndarray:
        """``M[i, :, :]`` → shape ``(n2, n3)``."""
        return (self._ensure_records() if M is None else M)[i]

    def slice_scenario(self, j: int, M: Optional[np.ndarray] = None) -> np.ndarray:
        """``M[:, j, :]`` → shape ``(n1, n3)``."""
        return (self._ensure_records() if M is None else M)[:, j, :]

    def slice_condition(self, k: int, M: Optional[np.ndarray] = None) -> np.ndarray:
        """``M[:, :, k]`` → shape ``(n1, n2)``."""
        return (self._ensure_records() if M is None else M)[:, :, k]

    # =========================================================================
    #  STATISTICS
    # =========================================================================
    def stats(self, M: Optional[np.ndarray] = None) -> dict[str, Any]:
        """Return mean / stdev / min / max for every numeric column.

        When ``M`` is supplied, statistics are computed from that object array
        (including any caller-created modifications).  Otherwise the cached
        numeric arrays are used.
        """
        out: dict[str, Any] = {"shape": self._shape, "n_cells": self.size}

        if M is None:
            arrays = self._compute_arrays()
            for name in self.NUMERIC_COLS:
                x = arrays[name]
                out[name] = {
                    "mean":  round(float(x.mean()), 3),
                    "stdev": round(float(x.std()), 3),
                    "min":   round(float(x.min()), 3),
                    "max":   round(float(x.max()), 3),
                }
            return out

        if M.shape != self._shape:
            raise ValueError(f"M.shape must be {self._shape}; got {M.shape}")

        n1, n2, n3 = self._shape
        for name in self.NUMERIC_COLS:
            values = np.fromiter(
                (float(M[i, j, k][name])
                for i, j, k in product(range(n1), range(n2), range(n3))),
                dtype=float,
                count=self.size,
            )
            out[name] = {
                "mean":  round(float(values.mean()), 3),
                "stdev": round(float(values.std()), 3),
                "min":   round(float(values.min()), 3),
                "max":   round(float(values.max()), 3),
            }
        return out

    # =========================================================================
    #  EXPORTERS
    # =========================================================================
    def to_csv(self, M: Optional[np.ndarray] = None,
            path: Optional[str] = None) -> str:
        """Write every record to ``path`` (defaults to ``self.csv_path``)."""
        path = path or self.csv_path
        M = self._ensure_records() if M is None else M
        n1, n2, n3 = M.shape
        sample = M[0, 0, 0]
        cols = list(sample.keys())
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=cols)
            w.writeheader()
            for i, j, k in product(range(n1), range(n2), range(n3)):
                w.writerow(M[i, j, k])
        if self._cfg.verbose:
            print(f"  wrote {n1 * n2 * n3:,} rows "
                f"({n1} × {n2} × {n3}) → {path}")
        return path

    def to_npy(self, M: Optional[np.ndarray] = None,
            path: Optional[str] = None) -> str:
        """Save the numeric tensor to ``path`` (defaults to ``self.npy_path``)."""
        path = path or self.npy_path
        T = self.as_tensor(M) if M is not None else self.as_tensor()
        np.save(path, T)
        if self._cfg.verbose:
            print(f"  wrote tensor {T.shape} → {path}")
        return path

    # =========================================================================
    #  REPORTS
    # =========================================================================
    def summary(self, M: Optional[np.ndarray] = None) -> str:
        """Return (and optionally print) a multi-line report string."""
        s = self.stats(M)
        n1, n2, n3 = self._shape
        lines = [
            "=" * 90,
            f"  SYNTHETIC DATASET  —  preset={self._cfg.preset!r}",
            "=" * 90,
            f"  shape          : {self._shape}",
            f"  total cells    : {self.size:,}",
            f"  axis 0 (ctrl)  : {n1}",
            f"  axis 1 (scen)  : {n2}",
            f"  axis 2 (cond)  : {n3}",
            f"  seed           : {self._cfg.seed}",
            f"  car-following  : {self._cfg.car_following}"
            + ("  (sampled per cell)" if self._cfg.sample_cf else ""),
            f"  noise frac     : {self._cfg.noise_frac}",
            "",
            f"  {'metric':<18}{'mean':>10}{'stdev':>10}"
            f"{'min':>10}{'max':>10}",
            "  " + "-" * 58,
        ]
        for k, v in s.items():
            if k in ("shape", "n_cells"):
                continue
            lines.append(f"  {k:<18}{v['mean']:>10.3f}{v['stdev']:>10.3f}"
                        f"{v['min']:>10.3f}{v['max']:>10.3f}")
        text = "\n".join(lines)
        if self._cfg.verbose:
            print(text)
        return text

    def print_slice_controller(self, i: int,
                            M: Optional[np.ndarray] = None,
                            max_rows: int = 8) -> None:
        """Print the ``(n2 × n3)`` travel-time slice for controller ``i``."""
        M = self._ensure_records() if M is None else M
        n2, n3 = self._shape[1], self._shape[2]
        ctrl = self._ctrls[i]
        print("=" * 100)
        print(f"  M[{i}, :, :]  —  controller = {ctrl}  "
            f"(family = {CONTROLLER_FAMILY[ctrl]})")
        print("=" * 100)
        hdr = f"{'scenario':<10}" + "".join(f"{k[:8]:>9}"
                                            for k in self._conds[:n3])
        print(hdr)
        print("-" * len(hdr))
        for j in range(min(max_rows, n2)):
            sc = self._scens[j]
            line = f"{sc:<10}"
            for k in range(n3):
                line += f"{M[i, j, k]['travel_time_s']:>9.1f}"
            print(line)
        if n2 > max_rows:
            print(f"  …   ({n2 - max_rows} more scenario rows)")
        print()


# ===========================================================================
#  CLI
# ===========================================================================
def _build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Build the synthetic (128, 64, 12) traffic dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--preset", choices=tuple(PRESETS), default="full",
                help="quick | standard | full")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--noise", type=float, default=0.06,
                help="fractional Gaussian noise added to the true value")
    p.add_argument("--car-following", default="SAFE", choices=CF_MODELS)
    p.add_argument("--sample-cf", action="store_true",
                help="sample a car-following model per cell")
    p.add_argument("--export", action="store_true",
                help="write CSV (default path: synthetic_dataset.csv)")
    p.add_argument("--dump-npy", action="store_true",
                help="write .npy tensor (default: synthetic_tensor.npy)")
    p.add_argument("--slice", type=int, default=None, metavar="I",
                help="print M[i, :, :] for controller i")
    p.add_argument("--train", action="store_true",
                help="train a ridge model using scenario and condition features")
    p.add_argument("--target", default=None,
                choices=tuple(_NUMERIC_COLS),
                help="numeric target column for --train (defaults to Config)")
    p.add_argument("--ridge", type=float, default=None,
                help="ridge regularization strength (defaults to Config)")
    p.add_argument("--quiet", action="store_true",
                help="suppress progress + summary printing")
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    quiet = args.quiet
    if not quiet:
        print("#" * 90)
        print("#  SYNTHETIC DATASET  —  128 × 64 × 12 tensor")
        print("#" * 90)

    ds = SyntheticTrafficDataset(
        seed=args.seed,
        car_following=args.car_following,
        sample_cf=args.sample_cf,
        noise_frac=args.noise,
        preset=args.preset,
        verbose=not quiet,
    )
    n1, n2, n3 = ds.shape
    if not quiet:
        print(f"\n[1] Building M with shape ({n1}, {n2}, {n3}) "
            f"[preset={ds.preset!r}] ...")
    M = ds.build()
    if not quiet:
        print(f"    M.shape = {M.shape}   M.size = {M.size:,}")

        print("\n[2] Summary:")
        ds.summary(M)

        print("\n[3] Numeric tensor:")
        T = ds.as_tensor()
        print(f"    T.shape = {T.shape}  "
            f"(×{len(ds.NUMERIC_COLS)} numeric columns)")
        print(f"    columns = {ds.NUMERIC_COLS}")

    if args.train:
        training = ds.train_model(
            target=args.target,
            M=M,
            ridge=args.ridge,
        )
        if not quiet:
            print(f"\n[4] Ridge training: target={training['target']}")
            print(f"    samples={training['n_samples']} "
                f"features={training['n_features']}")
            print(f"    RMSE={training['rmse']:.3f} "
                f"MAE={training['mae']:.3f} "
                f"R2={training['r2']:.4f}")

    if args.slice is not None and not quiet:
        print(f"\n[5] Slice for controller {args.slice}:")
        ds.print_slice_controller(args.slice, M)

    if args.export:
        if not quiet:
            print("\n[6] CSV export ...")
        ds.to_csv(M)

    if args.dump_npy:
        if not quiet:
            print("\n[7] .npy export ...")
        ds.to_npy(M)

    if not quiet:
        print("\nDone.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())