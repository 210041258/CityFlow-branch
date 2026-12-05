
#!/usr/bin/env python3
"""
Action Space Module — Improved
==============================

Action representation for multi-intersection traffic-signal reinforcement
learning.

Compatible pipeline:
    signal_characterization.py -> observation space
    reward_calculator.py       -> scalar reward
    action_space.py            -> action representation
    training_env.py            -> environment integration

Dependencies:
    Python standard library only.

Supported modes
---------------
1. discrete_phase:
       [phase_0, phase_1, ..., phase_N]

2. switch_hold:
       [switch_0, switch_1, ..., switch_N]
       0 = keep current phase
       1 = advance to the next phase

3. phase_duration:
       [phase_0, duration_0, phase_1, duration_1, ...]

Key improvements
----------------
- Strict action and configuration validation.
- Correct MultiDiscrete bounds for actual duration values.
- Explicit phase-duration resolution without losing duration data.
- Action-mask shape and value validation.
- Deterministic seeded sampling.
- Save/restore support for RNG and metrics.
- Optional Gymnasium adapter without a mandatory dependency.
- Backward-compatible resolve() behavior.
- Additional flat mask, metadata, and validation helpers.

Run:
    python action_space.py
"""

from __future__ import annotations

import math
import operator
import random
from collections.abc import Iterable, Sequence
from typing import Any


class ActionSpace:
    """
    Discrete action space for N signalized intersections.

    Parameters
    ----------
    num_intersections:
        Number of intersections.

    num_phases:
        Number of discrete phases per intersection.

    mode:
        One of:
            "discrete_phase"
            "switch_hold"
            "phase_duration"

    max_duration_steps:
        Maximum permitted duration, in simulation steps.

    duration_step:
        Duration grid spacing.

    seed:
        Optional random seed for reproducible action sampling.
    """

    VALID_MODES = (
        "discrete_phase",
        "switch_hold",
        "phase_duration",
    )

    FORMAT_VERSION = 2

    def __init__(
        self,
        num_intersections: int = 10,
        num_phases: int = 4,
        mode: str = "discrete_phase",
        max_duration_steps: int = 60,
        duration_step: int = 1,
        seed: int | None = None,
    ):
        self.num_intersections = self._require_int(
            num_intersections,
            "num_intersections",
        )

        self.num_phases = self._require_int(
            num_phases,
            "num_phases",
        )

        self.max_duration_steps = self._require_int(
            max_duration_steps,
            "max_duration_steps",
        )

        self.duration_step = self._require_int(
            duration_step,
            "duration_step",
        )

        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Unknown mode {mode!r}; "
                f"expected one of {self.VALID_MODES}"
            )

        if self.num_intersections < 1:
            raise ValueError(
                "num_intersections must be >= 1"
            )

        # switch_hold advances cyclically through the phases, so it also
        # needs at least two phases.
        if self.num_phases < 2:
            raise ValueError(
                "num_phases must be >= 2"
            )

        if self.max_duration_steps < 1:
            raise ValueError(
                "max_duration_steps must be >= 1"
            )

        if self.duration_step < 1:
            raise ValueError(
                "duration_step must be >= 1"
            )

        self.mode = mode

        self._duration_grid = tuple(
            range(
                self.duration_step,
                self.max_duration_steps + 1,
                self.duration_step,
            )
        )

        if not self._duration_grid:
            raise ValueError(
                "The duration grid is empty. "
                "max_duration_steps must be at least duration_step."
            )

        self._rng = random.Random(seed)
        self._seed = seed

        self._sample_count = 0
        self._validate_count = 0
        self._validate_failures = 0
        self._resolve_count = 0

    # ======================================================================
    # Basic validation helpers
    # ======================================================================

    @staticmethod
    def _require_int(value: Any, name: str) -> int:
        """
        Accept integer-like objects, including NumPy integer scalars,
        without silently accepting floats or booleans.
        """
        if isinstance(value, bool):
            raise ValueError(
                f"{name} must be an integer, not bool"
            )

        try:
            result = operator.index(value)
        except TypeError as exc:
            raise ValueError(
                f"{name} must be an integer; got {value!r}"
            ) from exc

        return int(result)

    @staticmethod
    def _as_sequence(value, name: str) -> list:
        if isinstance(value, (str, bytes)):
            raise ValueError(
                f"{name} must be a sequence of values"
            )

        if not isinstance(value, Iterable):
            raise ValueError(
                f"{name} must be iterable"
            )

        try:
            return list(value)
        except TypeError as exc:
            raise ValueError(
                f"{name} could not be converted to a list"
            ) from exc

    def _validate_phases(self, current_phases) -> list[int]:
        phases = self._as_sequence(
            current_phases,
            "current_phases",
        )

        if len(phases) != self.num_intersections:
            raise ValueError(
                "current_phases length mismatch: "
                f"expected {self.num_intersections}, "
                f"got {len(phases)}"
            )

        result = []

        for i, phase in enumerate(phases):
            phase = self._require_int(
                phase,
                f"current_phases[{i}]",
            )

            if not 0 <= phase < self.num_phases:
                raise ValueError(
                    f"current_phases[{i}]={phase} is outside "
                    f"[0, {self.num_phases})"
                )

            result.append(phase)

        return result

    def _validate_green_flags(self, flags) -> list[bool]:
        flags = self._as_sequence(
            flags,
            "min_green_satisfied",
        )

        if len(flags) != self.num_intersections:
            raise ValueError(
                "min_green_satisfied length mismatch: "
                f"expected {self.num_intersections}, "
                f"got {len(flags)}"
            )

        result = []

        for i, flag in enumerate(flags):
            # Also allow NumPy bool_ without importing NumPy.
            if not isinstance(flag, bool) and type(flag).__name__ != "bool_":
                raise ValueError(
                    f"min_green_satisfied[{i}] must be boolean"
                )

            result.append(bool(flag))

        return result

    def _normalise_action_masks(self, action_masks) -> list[list[int]]:
        masks = self._as_sequence(
            action_masks,
            "action_masks",
        )

        if len(masks) != self.num_intersections:
            raise ValueError(
                "action_masks length mismatch: "
                f"expected {self.num_intersections}, "
                f"got {len(masks)}"
            )

        result = []

        for i, choices in enumerate(masks):
            choices = self._as_sequence(
                choices,
                f"action_masks[{i}]",
            )

            if not choices:
                raise ValueError(
                    f"action_masks[{i}] cannot be empty"
                )

            clean = []

            for choice in choices:
                choice = self._require_int(
                    choice,
                    f"action_masks[{i}] choice",
                )

                if choice not in clean:
                    clean.append(choice)

            upper = (
                2
                if self.mode == "switch_hold"
                else self.num_phases
            )

            if any(choice < 0 or choice >= upper for choice in clean):
                raise ValueError(
                    f"Invalid action choice in action_masks[{i}]"
                )

            result.append(clean)

        return result

    # ======================================================================
    # Core properties
    # ======================================================================

    @property
    def action_len(self) -> int:
        """Length of the flat action list consumed by the environment."""
        if self.mode == "phase_duration":
            return 2 * self.num_intersections

        return self.num_intersections

    @property
    def duration_grid(self) -> tuple[int, ...]:
        """Allowed phase durations in simulation steps."""
        return self._duration_grid

    @property
    def per_intersection_choices(self) -> int:
        """Number of legal choices at one intersection."""
        if self.mode == "switch_hold":
            return 2

        if self.mode == "phase_duration":
            return (
                self.num_phases
                * len(self._duration_grid)
            )

        return self.num_phases

    @property
    def num_actions(self) -> int:
        """
        Number of possible joint actions.

        This is a Python integer and therefore does not overflow, although
        it can become extremely large for many intersections.
        """
        return (
            self.per_intersection_choices
            ** self.num_intersections
        )

    # ======================================================================
    # Gymnasium specification
    # ======================================================================

    def to_multidiscrete_nvec(self) -> list[int]:
        """
        Return the nvec for Gymnasium MultiDiscrete.

        In phase_duration mode the duration component is the actual duration
        in simulation steps, not a duration-grid index. Therefore its
        MultiDiscrete bound is max_duration_steps + 1.

        MultiDiscrete represents a superset of legal durations. The
        ActionSpace.validate() method rejects values outside duration_grid.
        """

        if self.mode == "phase_duration":
            nvec = []

            for _ in range(self.num_intersections):
                nvec.extend(
                    [
                        self.num_phases,
                        self.max_duration_steps + 1,
                    ]
                )

            return nvec

        return [
            self.per_intersection_choices
        ] * self.num_intersections

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable action-space specification."""
        return {
            "type": "MultiDiscrete",
            "mode": self.mode,
            "nvec": self.to_multidiscrete_nvec(),
            "shape": (self.action_len,),
            "num_intersections": self.num_intersections,
            "num_phases": self.num_phases,
            "action_len": self.action_len,
            "per_intersection_choices": self.per_intersection_choices,
            "num_actions": self.num_actions,
            "max_duration_steps": self.max_duration_steps,
            "duration_step": self.duration_step,
            "duration_grid": list(self.duration_grid),
        }

    def to_gymnasium_space(self):
        """
        Optional Gymnasium adapter.

        Gymnasium is imported only when this method is called.
        """
        try:
            from gymnasium.spaces import MultiDiscrete
        except ImportError as exc:
            raise ImportError(
                "Install gymnasium to use to_gymnasium_space(): "
                "pip install gymnasium"
            ) from exc

        return MultiDiscrete(
            self.to_multidiscrete_nvec()
        )

    # ======================================================================
    # Flat / structured conversion
    # ======================================================================

    def unflatten(self, flat_action):
        """
        Convert a flat action into a structured representation.

        Returns:
            phase_duration:
                [(phase, duration), ...]

            Other modes:
                [action_0, action_1, ...]
        """
        action = self._as_sequence(
            flat_action,
            "flat_action",
        )

        self.validate(action)

        if self.mode != "phase_duration":
            return action.copy()

        return [
            (
                action[2 * i],
                action[2 * i + 1],
            )
            for i in range(self.num_intersections)
        ]

    def flatten(self, structured_action):
        """Convert the structured representation into a flat action."""
        if self.mode != "phase_duration":
            action = self._as_sequence(
                structured_action,
                "structured_action",
            )

            self.validate(action)
            return action

        entries = self._as_sequence(
            structured_action,
            "structured_action",
        )

        if len(entries) != self.num_intersections:
            raise ValueError(
                "structured_action must contain "
                f"{self.num_intersections} (phase, duration) pairs"
            )

        flat = []

        for i, entry in enumerate(entries):
            pair = self._as_sequence(
                entry,
                f"structured_action[{i}]",
            )

            if len(pair) != 2:
                raise ValueError(
                    f"structured_action[{i}] must contain "
                    "(phase, duration)"
                )

            flat.extend(pair)

        self.validate(flat)

        return flat

    # ======================================================================
    # Action resolution
    # ======================================================================

    def resolve(
        self,
        action,
        current_phases=None,
    ) -> list[int]:
        """
        Resolve a flat action to concrete phase indices.

        Backward-compatible behavior:
            discrete_phase:
                Returns the requested phase list.

            switch_hold:
                Returns the resulting cyclic phase list.

            phase_duration:
                Returns the phase list only.

        For phase_duration, use resolve_components() to retrieve both the
        phase and duration for every intersection.
        """
        action = self._as_sequence(
            action,
            "action",
        )

        self.validate(action)

        if self.mode == "discrete_phase":
            resolved = action.copy()

        elif self.mode == "switch_hold":
            if current_phases is None:
                raise ValueError(
                    "current_phases is required in switch_hold mode"
                )

            current = self._validate_phases(
                current_phases
            )

            resolved = []

            for i, command in enumerate(action):
                if command == 0:
                    resolved.append(current[i])
                else:
                    resolved.append(
                        (current[i] + 1) % self.num_phases
                    )

        else:
            resolved = [
                action[2 * i]
                for i in range(self.num_intersections)
            ]

        self._resolve_count += 1

        return resolved

    def resolve_components(self, action) -> list[tuple[int, int]]:
        """
        Resolve phase_duration actions without discarding duration data.

        Returns:
            [(phase_0, duration_0), ..., (phase_N, duration_N)]
        """
        if self.mode != "phase_duration":
            raise ValueError(
                "resolve_components() is only available "
                "in phase_duration mode"
            )

        action = self._as_sequence(
            action,
            "action",
        )

        self.validate(action)

        result = [
            (
                action[2 * i],
                action[2 * i + 1],
            )
            for i in range(self.num_intersections)
        ]

        self._resolve_count += 1

        return result

    # ======================================================================
    # Action masks
    # ======================================================================

    def get_action_mask(
        self,
        current_phases,
        min_green_satisfied,
    ) -> list[list[int]]:
        """
        Return allowed actions for each intersection.

        discrete_phase:
            Returns all phase choices. The environment is responsible for
            applying its existing min-green hold logic.

        switch_hold:
            Only [0] is allowed until min-green is satisfied.
            Then [0, 1] is allowed.

        phase_duration:
            Until min-green is satisfied, the current phase is the only
            allowed phase. All allowed durations remain available.

        This method returns legal action values, not boolean arrays.
        """
        phases = self._validate_phases(
            current_phases
        )

        green_ok = self._validate_green_flags(
            min_green_satisfied
        )

        if self.mode == "discrete_phase":
            return [
                list(range(self.num_phases))
                for _ in range(self.num_intersections)
            ]

        masks = []

        for i in range(self.num_intersections):
            if self.mode == "switch_hold":
                masks.append(
                    [0, 1] if green_ok[i] else [0]
                )

            elif self.mode == "phase_duration":
                masks.append(
                    list(range(self.num_phases))
                    if green_ok[i]
                    else [phases[i]]
                )

        return masks

    def get_flat_action_mask(
        self,
        current_phases,
        min_green_satisfied,
    ) -> list[list[int]]:
        """
        Return one legal-value list per flat action component.

        In phase_duration mode, each intersection has:
            phase mask, duration mask
        """
        phase_masks = self.get_action_mask(
            current_phases,
            min_green_satisfied,
        )

        if self.mode != "phase_duration":
            return phase_masks

        result = []

        for i in range(self.num_intersections):
            result.append(phase_masks[i].copy())
            result.append(list(self.duration_grid))

        return result

    # ======================================================================
    # Sampling
    # ======================================================================

    def sample(self, action_masks=None) -> list[int]:
        """
        Sample a uniformly random valid flat action.

        Sampling is deterministic when the same seed and sequence of calls
        are used.

        action_masks:
            Optional per-intersection allowed-value lists returned by
            get_action_mask().
        """
        masks = None

        if action_masks is not None:
            masks = self._normalise_action_masks(
                action_masks
            )

        rng = self._rng

        if self.mode == "switch_hold":
            if masks is None:
                action = [
                    rng.randint(0, 1)
                    for _ in range(self.num_intersections)
                ]
            else:
                action = [
                    rng.choice(masks[i])
                    for i in range(self.num_intersections)
                ]

        elif self.mode == "phase_duration":
            action = []

            for i in range(self.num_intersections):
                if masks is None:
                    phase = rng.randrange(
                        self.num_phases
                    )
                else:
                    phase = rng.choice(masks[i])

                duration = rng.choice(
                    self.duration_grid
                )

                action.extend(
                    [
                        phase,
                        duration,
                    ]
                )

        else:
            if masks is None:
                action = [
                    rng.randrange(self.num_phases)
                    for _ in range(self.num_intersections)
                ]
            else:
                action = [
                    rng.choice(masks[i])
                    for i in range(self.num_intersections)
                ]

        self._sample_count += 1

        return action

    def reseed(self, seed: int | None) -> None:
        """Reset the internal random generator."""
        self._seed = seed
        self._rng.seed(seed)

    # ======================================================================
    # Validation
    # ======================================================================

    def validate(
        self,
        action,
        action_masks=None,
    ) -> bool:
        """
        Validate action format, value ranges, and optional action masks.

        Raises:
            ValueError if any component is invalid.
        """
        self._validate_count += 1

        try:
            action = self._as_sequence(
                action,
                "action",
            )

            self._validate_action_values(action)

            if action_masks is not None:
                masks = self._normalise_action_masks(
                    action_masks
                )

                for i in range(self.num_intersections):
                    value = (
                        action[2 * i]
                        if self.mode == "phase_duration"
                        else action[i]
                    )

                    if value not in masks[i]:
                        raise ValueError(
                            f"action at intersection {i} "
                            f"uses disallowed value {value}"
                        )

            return True

        except (ValueError, TypeError, IndexError):
            self._validate_failures += 1
            raise

    def _validate_action_values(self, action) -> None:
        if len(action) != self.action_len:
            raise ValueError(
                f"Action length {len(action)} != expected "
                f"{self.action_len} for mode {self.mode!r}"
            )

        values = [
            self._require_int(value, f"action[{i}]")
            for i, value in enumerate(action)
        ]

        if self.mode == "switch_hold":
            for i, value in enumerate(values):
                if value not in (0, 1):
                    raise ValueError(
                        f"action[{i}]={value} is invalid in switch_hold "
                        "mode; expected 0 or 1"
                    )

        elif self.mode == "phase_duration":
            for i, value in enumerate(values):
                if i % 2 == 0:
                    if not 0 <= value < self.num_phases:
                        raise ValueError(
                            f"action[{i}] phase={value} is outside "
                            f"[0, {self.num_phases})"
                        )
                else:
                    if value not in self.duration_grid:
                        raise ValueError(
                            f"action[{i}] duration={value} is invalid; "
                            f"allowed durations: {self.duration_grid}"
                        )

        else:
            for i, value in enumerate(values):
                if not 0 <= value < self.num_phases:
                    raise ValueError(
                        f"action[{i}]={value} is outside "
                        f"[0, {self.num_phases})"
                    )

    # ======================================================================
    # Checkpoint / reproducibility support
    # ======================================================================

    def state_dict(self) -> dict[str, Any]:
        """
        Capture configuration, RNG state, and diagnostic counters.

        This lets a training checkpoint reproduce subsequent sample() calls.
        """
        return {
            "format_version": self.FORMAT_VERSION,
            "config": {
                "num_intersections": self.num_intersections,
                "num_phases": self.num_phases,
                "mode": self.mode,
                "max_duration_steps": self.max_duration_steps,
                "duration_step": self.duration_step,
            },
            "rng_state": self._rng.getstate(),
            "seed": self._seed,
            "sample_count": self._sample_count,
            "validate_count": self._validate_count,
            "validate_failures": self._validate_failures,
            "resolve_count": self._resolve_count,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("format_version") != self.FORMAT_VERSION:
            raise ValueError(
                "Unsupported ActionSpace checkpoint version"
            )

        expected = {
            "num_intersections": self.num_intersections,
            "num_phases": self.num_phases,
            "mode": self.mode,
            "max_duration_steps": self.max_duration_steps,
            "duration_step": self.duration_step,
        }

        saved = state.get("config", {})

        if saved != expected:
            raise ValueError(
                "ActionSpace configuration mismatch:\n"
                f"checkpoint={saved}\n"
                f"current={expected}"
            )

        self._rng.setstate(
            state["rng_state"]
        )

        self._seed = state.get("seed")

        self._sample_count = int(
            state.get("sample_count", 0)
        )

        self._validate_count = int(
            state.get("validate_count", 0)
        )

        self._validate_failures = int(
            state.get("validate_failures", 0)
        )

        self._resolve_count = int(
            state.get("resolve_count", 0)
        )

        counters = (
            self._sample_count,
            self._validate_count,
            self._validate_failures,
            self._resolve_count,
        )

        if any(value < 0 for value in counters):
            raise ValueError(
                "Invalid negative ActionSpace counters"
            )

    # ======================================================================
    # Metrics
    # ======================================================================

    def get_metrics(self) -> dict[str, Any]:
        """Metrics compatible with pipeline logging."""
        return {
            "action_mode": self.mode,
            "action_num_intersections": self.num_intersections,
            "action_num_phases": self.num_phases,
            "action_action_len": self.action_len,
            "action_per_intersection_choices": (
                self.per_intersection_choices
            ),
            "action_num_joint_actions": self.num_actions,
            "action_samples_drawn": self._sample_count,
            "action_validations": self._validate_count,
            "action_validation_failures": (
                self._validate_failures
            ),
            "action_resolutions": self._resolve_count,
            "action_duration_count": len(self.duration_grid),
            "action_duration_min": min(self.duration_grid),
            "action_duration_max": max(self.duration_grid),
            "action_duration_step": self.duration_step,
        }

    # ======================================================================
    # Display
    # ======================================================================

    def __repr__(self) -> str:
        return (
            f"ActionSpace("
            f"mode={self.mode!r}, "
            f"N={self.num_intersections}, "
            f"P={self.num_phases}, "
            f"action_len={self.action_len}, "
            f"choices={self.per_intersection_choices}"
            f")"
        )


# ============================================================================
# Self-tests
# ============================================================================

def run_self_tests() -> None:
    print("Running ActionSpace tests...")

    # ------------------------------------------------------------------
    # Discrete phase
    # ------------------------------------------------------------------

    space = ActionSpace(
        num_intersections=5,
        num_phases=4,
        seed=123,
    )

    action = space.sample()

    assert len(action) == 5
    assert space.validate(action)

    assert space.resolve(
        [0, 1, 2, 3, 0]
    ) == [0, 1, 2, 3, 0]

    assert space.to_multidiscrete_nvec() == [4] * 5

    # Reproducible sampling.
    same_seed = ActionSpace(
        num_intersections=5,
        num_phases=4,
        seed=123,
    )

    assert action == same_seed.sample()

    # ------------------------------------------------------------------
    # switch_hold
    # ------------------------------------------------------------------

    space = ActionSpace(
        num_intersections=4,
        num_phases=4,
        mode="switch_hold",
        seed=123,
    )

    current = [0, 1, 2, 3]
    command = [1, 0, 1, 0]

    resolved = space.resolve(
        command,
        current,
    )

    assert resolved == [1, 1, 3, 3]

    masks = space.get_action_mask(
        current,
        [True, False, True, False],
    )

    assert masks == [
        [0, 1],
        [0],
        [0, 1],
        [0],
    ]

    sampled = space.sample(masks)

    assert space.validate(
        sampled,
        action_masks=masks,
    )

    # ------------------------------------------------------------------
    # phase_duration
    # ------------------------------------------------------------------

    space = ActionSpace(
        num_intersections=3,
        num_phases=4,
        mode="phase_duration",
        max_duration_steps=30,
        duration_step=5,
        seed=123,
    )

    assert space.duration_grid == (
        5, 10, 15, 20, 25, 30
    )

    action = space.sample()

    assert len(action) == 6
    assert space.validate(action)

    structured = space.unflatten(action)

    assert space.flatten(structured) == action

    components = space.resolve_components(
        action
    )

    assert len(components) == 3
    assert all(
        duration in space.duration_grid
        for phase, duration in components
    )

    # Raw durations must be supported by the MultiDiscrete bounds.
    nvec = space.to_multidiscrete_nvec()

    assert nvec == [
        4, 31,
        4, 31,
        4, 31,
    ]

    # ------------------------------------------------------------------
    # Action-mask checks
    # ------------------------------------------------------------------

    masks = space.get_action_mask(
        [0, 1, 2],
        [False, True, False],
    )

    assert masks == [
        [0],
        [0, 1, 2, 3],
        [2],
    ]

    flat_masks = space.get_flat_action_mask(
        [0, 1, 2],
        [False, True, False],
    )

    assert flat_masks[0] == [0]
    assert flat_masks[1] == list(space.duration_grid)
    assert flat_masks[2] == [0, 1, 2, 3]

    masked_action = space.sample(masks)

    assert space.validate(
        masked_action,
        action_masks=masks,
    )

    # ------------------------------------------------------------------
    # Invalid actions
    # ------------------------------------------------------------------

    invalid_actions = (
        [0, 0, 0],
        [0, 1, 2, 3, 9],
        [0.5, 1, 2, 3, 0],
        [True, 1, 2, 3, 0],
    )

    ordinary_space = ActionSpace(
        num_intersections=5,
        num_phases=4,
        seed=0,
    )

    for invalid in invalid_actions:
        try:
            ordinary_space.validate(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Invalid action accepted: {invalid!r}"
            )

    # ------------------------------------------------------------------
    # Checkpoint RNG recovery
    # ------------------------------------------------------------------

    original = ActionSpace(
        num_intersections=4,
        num_phases=4,
        mode="phase_duration",
        max_duration_steps=20,
        duration_step=5,
        seed=999,
    )

    original.sample()

    saved = original.state_dict()

    expected_next = original.sample()

    restored = ActionSpace(
        num_intersections=4,
        num_phases=4,
        mode="phase_duration",
        max_duration_steps=20,
        duration_step=5,
        seed=0,
    )

    restored.load_state_dict(saved)

    actual_next = restored.sample()

    assert actual_next == expected_next

    print("All ActionSpace tests passed.")


if __name__ == "__main__":
    print("=== Action Space Module ===")

    run_self_tests()

    print()
    print("=== Example specifications ===")

    for mode in ActionSpace.VALID_MODES:
        space = ActionSpace(
            num_intersections=34,
            num_phases=14,
            mode=mode,
            max_duration_steps=135,
            duration_step=16,
            seed=32,
        )

        print()
        print(space)
        print("Specification:", space.to_dict())
        print("Sample:", space.sample())
        print("Metrics:", space.get_metrics())
