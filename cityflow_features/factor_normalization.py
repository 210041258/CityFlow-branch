
#!/usr/bin/env python3
"""
Operational Factor Normalization

Features
--------
- Strict validation of factor definitions and raw values.
- Bounded normalization to [0, 1].
- Configurable weights and missing-value handling.
- Weighted composite scores with explicit coverage.
- Per-factor explanations and clipping diagnostics.

"""

from __future__ import annotations

import math

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


def _to_finite_float(value: Any, label: str) -> float:
    """
    Convert a numeric value to float.

    Reject booleans, strings, None, NaN, and infinities. Rejecting booleans
    avoids silently interpreting True as 1.0 and False as 0.0.
    """

    if isinstance(value, bool):
        raise ValueError(
            f"{label}: boolean values are not valid numeric inputs"
        )

    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            f"{label}: expected a numeric value, got {value!r}"
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{label}: value must be finite, got {value!r}"
        )

    return result


def _validate_probability(value: Any, label: str) -> float:
    """Validate a number within [0, 1]."""

    result = _to_finite_float(value, label)

    if not 0.0 <= result <= 1.0:
        raise ValueError(
            f"{label}: expected a value in [0, 1], got {result}"
        )

    return result


@dataclass(frozen=True)
class FactorSpec:
    """
    Configuration for one normalized factor.

    Parameters
    ----------
    name:
        Unique factor name.

    minimum:
        Lower raw-value bound.

    maximum:
        Upper raw-value bound.

    direction:
        "benefit", "cost", or "target".

    weight:
        Nonnegative contribution weight.

    target:
        Required when direction="target".

    unit:
        Optional descriptive unit, such as "ms", "%", or "requests/s".
        This is metadata only and does not change the calculation.

    Normalization
    -------------
    Raw values are clipped to [minimum, maximum] before normalization.

    benefit:
        (value - minimum) / (maximum - minimum)

    cost:
        (maximum - value) / (maximum - minimum)

    target:
        1 - abs(value - target) / max(
            target - minimum,
            maximum - target
        )

    The target formula reaches 1 at the target and 0 at the furthest bound.
    It is bounded to [0, 1].
    """

    name: str
    minimum: float
    maximum: float
    direction: str = "benefit"
    weight: float = 1.0
    target: float | None = None
    unit: str | None = None

    VALID_DIRECTIONS = (
        "benefit",
        "cost",
        "target",
    )

    def __post_init__(self) -> None:
        if not isinstance(self.name, str):
            raise ValueError("factor name must be a string")

        clean_name = self.name.strip()

        if not clean_name:
            raise ValueError("factor name must not be empty")

        object.__setattr__(
            self,
            "name",
            clean_name,
        )

        minimum = _to_finite_float(
            self.minimum,
            f"{clean_name}.minimum",
        )

        maximum = _to_finite_float(
            self.maximum,
            f"{clean_name}.maximum",
        )

        weight = _to_finite_float(
            self.weight,
            f"{clean_name}.weight",
        )

        if maximum <= minimum:
            raise ValueError(
                f"{clean_name}: maximum must be greater than minimum"
            )

        if weight < 0:
            raise ValueError(
                f"{clean_name}: weight must be nonnegative"
            )

        if self.direction not in self.VALID_DIRECTIONS:
            raise ValueError(
                f"{clean_name}: unsupported direction "
                f"{self.direction!r}"
            )

        target = self.target

        if self.direction == "target":
            if target is None:
                raise ValueError(
                    f"{clean_name}: target direction requires a target"
                )

            target = _to_finite_float(
                target,
                f"{clean_name}.target",
            )

            if not minimum <= target <= maximum:
                raise ValueError(
                    f"{clean_name}: target must lie within "
                    f"[{minimum}, {maximum}]"
                )

        elif target is not None:
            raise ValueError(
                f"{clean_name}: target is only valid "
                "when direction='target'"
            )

        if self.unit is not None:
            if not isinstance(self.unit, str):
                raise ValueError(
                    f"{clean_name}: unit must be a string or None"
                )

            object.__setattr__(
                self,
                "unit",
                self.unit.strip() or None,
            )

        object.__setattr__(self, "minimum", minimum)
        object.__setattr__(self, "maximum", maximum)
        object.__setattr__(self, "weight", weight)
        object.__setattr__(self, "target", target)

    def normalize(self, value: float) -> float:
        """
        Convert a raw value into a desirability score in [0, 1].

        Raises ValueError for invalid or non-finite input.
        """

        raw = _to_finite_float(
            value,
            self.name,
        )

        bounded = min(
            self.maximum,
            max(self.minimum, raw),
        )

        span = self.maximum - self.minimum

        if self.direction == "benefit":
            score = (
                bounded - self.minimum
            ) / span

        elif self.direction == "cost":
            score = (
                self.maximum - bounded
            ) / span

        else:
            distance = abs(
                bounded - self.target
            )

            furthest_distance = max(
                self.target - self.minimum,
                self.maximum - self.target,
            )

            if furthest_distance == 0:
                score = 1.0
            else:
                score = (
                    1.0
                    - distance / furthest_distance
                )

        return min(
            1.0,
            max(0.0, float(score)),
        )

    def explain(self, value: float) -> dict[str, Any]:
        """
        Return a detailed explanation of one normalization operation.

        Includes the original value, clipped value, normalized score,
        and whether clipping occurred.
        """

        raw = _to_finite_float(
            value,
            self.name,
        )

        bounded = min(
            self.maximum,
            max(self.minimum, raw),
        )

        score = self.normalize(raw)

        return {
            "name": self.name,
            "raw_value": raw,
            "bounded_value": bounded,
            "normalized_score": score,
            "clipped": not math.isclose(
                raw,
                bounded,
                rel_tol=0.0,
                abs_tol=0.0,
            ),
            "direction": self.direction,
            "weight": self.weight,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "target": self.target,
            "unit": self.unit,
        }

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable factor definition."""

        return {
            "name": self.name,
            "minimum": self.minimum,
            "maximum": self.maximum,
            "direction": self.direction,
            "weight": self.weight,
            "target": self.target,
            "unit": self.unit,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FactorSpec:
        """Reconstruct a factor definition from a mapping."""

        if not isinstance(data, Mapping):
            raise ValueError(
                "FactorSpec.from_dict expects a mapping"
            )

        allowed = {
            "name",
            "minimum",
            "maximum",
            "direction",
            "weight",
            "target",
            "unit",
        }

        unknown = set(data) - allowed

        if unknown:
            raise ValueError(
                "Unknown FactorSpec fields: "
                + ", ".join(sorted(map(str, unknown)))
            )

        return cls(**dict(data))


# ============================================================================
# Factor normalizer
# ============================================================================

class FactorNormalizer:
    """
    Normalize a factor group and compute a weighted composite.

    Parameters
    ----------
    specs:
        Sequence of FactorSpec objects.

    missing:
        "skip": absent or None values are excluded from the composite.
        "error": absent or None values raise ValueError.

    unknown:
        "error": reject keys not present in the factor specification.
        "ignore": ignore unknown keys.

    min_coverage:
        Minimum fraction of configured weight that must be present before
        a composite score is reported.

        Default 0.0 preserves the original behavior.

    Composite
    ---------
        sum(normalized_score * weight) / sum(present_weights)

    Missing weights are not treated as zero: the remaining weights are
    renormalized over the available observations.
    """

    def __init__(
        self,
        specs: Sequence[FactorSpec],
        *,
        missing: str = "skip",
        unknown: str = "error",
        min_coverage: float = 0.0,
    ):
        if isinstance(specs, (str, bytes)):
            raise ValueError(
                "specs must be a sequence of FactorSpec objects"
            )

        try:
            specs = tuple(specs)
        except TypeError as exc:
            raise ValueError(
                "specs must be iterable"
            ) from exc

        if not specs:
            raise ValueError(
                "at least one factor specification is required"
            )

        if any(
            not isinstance(spec, FactorSpec)
            for spec in specs
        ):
            raise ValueError(
                "all specifications must be FactorSpec objects"
            )

        if missing not in {"skip", "error"}:
            raise ValueError(
                "missing must be either 'skip' or 'error'"
            )

        if unknown not in {"error", "ignore"}:
            raise ValueError(
                "unknown must be either 'error' or 'ignore'"
            )

        min_coverage = _validate_probability(
            min_coverage,
            "min_coverage",
        )

        names = [
            spec.name
            for spec in specs
        ]

        if len(set(names)) != len(names):
            raise ValueError(
                "factor names must be unique within a normalizer"
            )

        total_weight = sum(
            spec.weight
            for spec in specs
        )

        if not math.isfinite(total_weight) or total_weight <= 0:
            raise ValueError(
                "at least one factor must have a positive weight"
            )

        self.specs = specs
        self.missing = missing
        self.unknown = unknown
        self.min_coverage = min_coverage

        self._by_name = {
            spec.name: spec
            for spec in specs
        }

        self._total_weight = total_weight

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def factor_names(self) -> tuple[str, ...]:
        """Factor names in specification order."""
        return tuple(
            spec.name
            for spec in self.specs
        )

    @property
    def total_weight(self) -> float:
        """Sum of configured factor weights."""
        return self._total_weight

    # ------------------------------------------------------------------
    # Input validation
    # ------------------------------------------------------------------

    def _validate_mapping(
        self,
        values: Mapping[str, Any],
    ) -> None:
        if not isinstance(values, Mapping):
            raise ValueError(
                "values must be a mapping of factor names to values"
            )

        if any(not isinstance(key, str) for key in values):
            raise ValueError(
                "all factor names in values must be strings"
            )

        unknown_names = (
            set(values) - set(self._by_name)
        )

        if unknown_names and self.unknown == "error":
            raise ValueError(
                "unknown factor(s): "
                + ", ".join(sorted(unknown_names))
            )

    # ------------------------------------------------------------------
    # Normalization
    # ------------------------------------------------------------------

    def normalize(
        self,
        values: Mapping[str, Any],
    ) -> dict[str, float | None]:
        """
        Return normalized values in specification order.

        Missing or None values become None when missing='skip'.
        """

        self._validate_mapping(values)

        result = {}

        for spec in self.specs:
            if (
                spec.name not in values
                or values[spec.name] is None
            ):
                if self.missing == "error":
                    raise ValueError(
                        f"missing required factor: {spec.name}"
                    )

                result[spec.name] = None

            else:
                result[spec.name] = spec.normalize(
                    values[spec.name]
                )

        return result


    def score(
        self,
        values: Mapping[str, Any],
    ) -> dict[str, Any]:
        """
        Calculate a composite score with factor-level diagnostics.

        Returns
        -------
        normalized:
            Mapping of factor name to normalized score or None.

        details:
            Explanation of each available factor.

        composite:
            Weighted composite, or None if coverage is insufficient.

        composite_unfiltered:
            Weighted composite before applying min_coverage.

        coverage:
            Fraction of configured weight represented by available values.

        factors_used:
            Number of non-missing factors, including zero-weight factors.

        weighted_factors_used:
            Number of non-missing factors with positive weight.

        missing_factors:
            Names of absent or None factors.

        clipped_factors:
            Names whose raw values were clipped to configured bounds.
        """

        normalized = self.normalize(values)

        weighted_sum = 0.0
        available_weight = 0.0

        factors_used = 0
        weighted_factors_used = 0

        missing_factors = []
        clipped_factors = []
        details = {}

        for spec in self.specs:
            value = normalized[spec.name]

            if value is None:
                missing_factors.append(
                    spec.name
                )
                continue

            factors_used += 1

            explanation = spec.explain(
                values[spec.name]
            )

            details[spec.name] = explanation

            if explanation["clipped"]:
                clipped_factors.append(
                    spec.name
                )

            if spec.weight > 0:
                weighted_sum += (
                    value * spec.weight
                )

                available_weight += spec.weight
                weighted_factors_used += 1

        composite_unfiltered = (
            weighted_sum / available_weight
            if available_weight > 0
            else None
        )

        coverage = (
            available_weight / self._total_weight
        )

        coverage = min(
            1.0,
            max(0.0, coverage),
        )

        enough_coverage = (
            available_weight > 0
            and coverage >= self.min_coverage
        )

        composite = (
            composite_unfiltered
            if enough_coverage
            else None
        )

        return {
            "normalized": normalized,
            "details": details,
            "composite": composite,
            "composite_unfiltered": composite_unfiltered,
            "factors_used": factors_used,
            "weighted_factors_used": weighted_factors_used,
            "missing_factors": missing_factors,
            "clipped_factors": clipped_factors,
            "total_weight": self._total_weight,
            "available_weight": available_weight,
            "coverage": coverage,
            "min_coverage": self.min_coverage,
            "coverage_sufficient": enough_coverage,
        }



    def score_many(
        self,
        records: Iterable[Mapping[str, Any]],
    ) -> list[dict[str, Any]]:
        """
        Score multiple records.

        Returns one independent result dictionary per input record.
        """

        if isinstance(records, (str, bytes, Mapping)):
            raise ValueError(
                "records must be an iterable of mappings"
            )

        try:
            iterator = iter(records)
        except TypeError as exc:
            raise ValueError(
                "records must be iterable"
            ) from exc

        return [
            self.score(record)
            for record in iterator
        ]

    # ------------------------------------------------------------------
    # Configuration serialization
    # ------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Return a serializable normalizer configuration."""

        return {
            "format_version": 1,
            "missing": self.missing,
            "unknown": self.unknown,
            "min_coverage": self.min_coverage,
            "specs": [
                spec.to_dict()
                for spec in self.specs
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
    ) -> FactorNormalizer:
        """Reconstruct a normalizer from its serialized configuration."""

        if not isinstance(data, Mapping):
            raise ValueError(
                "FactorNormalizer.from_dict expects a mapping"
            )

        if data.get("format_version") != 1:
            raise ValueError(
                "Unsupported normalizer configuration version"
            )

        allowed = {
            "format_version",
            "missing",
            "unknown",
            "min_coverage",
            "specs",
        }

        unknown_fields = set(data) - allowed

        if unknown_fields:
            raise ValueError(
                "Unknown normalizer fields: "
                + ", ".join(sorted(map(str, unknown_fields)))
            )

        try:
            specs = [
                FactorSpec.from_dict(item)
                for item in data["specs"]
            ]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Normalizer configuration is missing valid specs"
            ) from exc

        return cls(
            specs,
            missing=data.get("missing", "skip"),
            unknown=data.get("unknown", "error"),
            min_coverage=data.get("min_coverage", 0.0),
        )


# These are illustrative ranges, not universal policy thresholds.
# Validate them against the relevant organization, workload, and data source.

PEOPLE_MANAGEMENT_FACTORS = (
    FactorSpec(
        "staffing_coverage",
        0.0,
        1.0,
        "benefit",
        1.0,
        unit="ratio",
    ),

    FactorSpec(
        "workload_ratio",
        0.25,
        2.0,
        "target",
        1.0,
        target=1.0,
        unit="ratio",
    ),

    FactorSpec(
        "skill_match",
        0.0,
        1.0,
        "benefit",
        1.0,
        unit="ratio",
    ),

    FactorSpec(
        "team_retention_rate",
        0.0,
        1.0,
        "benefit",
        1.0,
        unit="ratio",
    ),
)


SOFTWARE_FACTORS = (
    FactorSpec(
        "service_availability",
        0.0,
        1.0,
        "benefit",
        1.0,
        unit="ratio",
    ),

    FactorSpec(
        "latency_ms",
        0.0,
        1000.0,
        "cost",
        1.0,
        unit="ms",
    ),

    FactorSpec(
        "error_rate",
        0.0,
        1.0,
        "cost",
        1.0,
        unit="ratio",
    ),

    FactorSpec(
        "throughput_rps",
        0.0,
        10000.0,
        "benefit",
        1.0,
        unit="requests/s",
    ),
)


HARDWARE_FACTORS = (
    FactorSpec(
        "hardware_availability",
        0.0,
        1.0,
        "benefit",
        1.0,
        unit="ratio",
    ),

    FactorSpec(
        "cpu_utilization_pct",
        0.0,
        100.0,
        "target",
        1.0,
        target=70.0,
        unit="percent",
    ),

    FactorSpec(
        "memory_utilization_pct",
        0.0,
        100.0,
        "target",
        1.0,
        target=70.0,
        unit="percent",
    ),

    FactorSpec(
        "temperature_c",
        20.0,
        100.0,
        "cost",
        1.0,
        unit="C",
    ),
)


def default_normalizers(
    *,
    missing: str = "skip",
    min_coverage: float = 0.0,
) -> dict[str, FactorNormalizer]:
    """
    Create standard people-management, software, and hardware normalizers.

    Each call returns independent normalizer instances.
    """

    return {
        "people_management": FactorNormalizer(
            PEOPLE_MANAGEMENT_FACTORS,
            missing=missing,
            min_coverage=min_coverage,
        ),

        "software": FactorNormalizer(
            SOFTWARE_FACTORS,
            missing=missing,
            min_coverage=min_coverage,
        ),

        "hardware": FactorNormalizer(
            HARDWARE_FACTORS,
            missing=missing,
            min_coverage=min_coverage,
        ),
    }


# ============================================================================
# Aggregate record scoring
# ============================================================================

def normalize_operational_record(
    record: Mapping[str, Any],
    *,
    missing: str = "skip",
    min_coverage: float = 0.0,
    strict_unknown: bool = False,
) -> dict[str, dict[str, Any]]:
    """
    Score all standard operational factor groups from one flat record.

    Parameters
    ----------
    record:
        Mapping containing some or all standard factor values.

    missing:
        "skip" or "error", applied separately to each group.

    min_coverage:
        Minimum represented weight required for each group composite.

    strict_unknown:
        When True, reject keys that do not belong to any standard factor
        group. The default False preserves the original permissive behavior.
    """

    if not isinstance(record, Mapping):
        raise ValueError(
            "record must be a mapping"
        )

    normalizers = default_normalizers(
        missing=missing,
        min_coverage=min_coverage,
    )

    all_known_names = {
        name
        for normalizer in normalizers.values()
        for name in normalizer.factor_names
    }

    if strict_unknown:
        unknown_names = set(record) - all_known_names

        if unknown_names:
            raise ValueError(
                "unknown operational factor(s): "
                + ", ".join(sorted(map(str, unknown_names)))
            )

    results = {}

    for group, normalizer in normalizers.items():
        group_values = {
            key: record[key]
            for key in normalizer.factor_names
            if key in record
        }

        results[group] = normalizer.score(
            group_values
        )

    return results


# ============================================================================
# Module exports
# ============================================================================

__all__ = [
    "FactorSpec",
    "FactorNormalizer",
    "PEOPLE_MANAGEMENT_FACTORS",
    "SOFTWARE_FACTORS",
    "HARDWARE_FACTORS",
    "default_normalizers",
    "normalize_operational_record",
]


# ============================================================================
# Self-tests
# ============================================================================

def run_self_tests() -> None:
    """Run dependency-free tests of core normalization behavior."""

    # Benefit
    benefit = FactorSpec(
        "quality",
        0,
        100,
        "benefit",
    )

    assert benefit.normalize(0) == 0.0
    assert benefit.normalize(50) == 0.5
    assert benefit.normalize(100) == 1.0

    # Cost
    cost = FactorSpec(
        "latency",
        0,
        1000,
        "cost",
    )

    assert cost.normalize(0) == 1.0
    assert cost.normalize(500) == 0.5
    assert cost.normalize(1000) == 0.0

    # Clipping
    assert benefit.normalize(-100) == 0.0
    assert benefit.normalize(200) == 1.0

    assert benefit.explain(150)["clipped"] is True
    assert benefit.explain(75)["clipped"] is False

    # Target
    target = FactorSpec(
        "utilization",
        0,
        100,
        "target",
        target=70,
    )

    assert target.normalize(70) == 1.0
    assert target.normalize(0) == 0.0
    assert target.normalize(100) == 0.5714285714285714

    normalizer = FactorNormalizer(
        [
            FactorSpec(
                "availability",
                0,
                1,
                "benefit",
                weight=2,
            ),
            FactorSpec(
                "latency",
                0,
                100,
                "cost",
                weight=1,
            ),
        ]
    )

    result = normalizer.score(
        {
            "availability": 1.0,
            "latency": 50.0,
        }
    )

    assert math.isclose(
        result["composite"],
        5.0 / 6.0,
    )

    assert result["coverage"] == 1.0
    assert result["factors_used"] == 2

    # Missing value: remaining weights are renormalized.
    partial = normalizer.score(
        {
            "availability": 0.5,
        }
    )

    assert partial["composite"] == 0.5
    assert math.isclose(
        partial["coverage"],
        2.0 / 3.0,
    )

    assert partial["missing_factors"] == [
        "latency"
    ]

    # Missing data with minimum-coverage threshold.
    strict_coverage = FactorNormalizer(
        normalizer.specs,
        min_coverage=0.8,
    )

    low_coverage_result = strict_coverage.score(
        {
            "availability": 0.5,
        }
    )

    assert low_coverage_result["composite"] is None
    assert low_coverage_result["composite_unfiltered"] == 0.5

    # Missing policy.
    required = FactorNormalizer(
        normalizer.specs,
        missing="error",
    )

    try:
        required.score(
            {
                "availability": 0.5,
            }
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Missing required factor was accepted"
        )

    # Unknown keys.
    try:
        normalizer.score(
            {
                "availability": 0.5,
                "unknown_metric": 12,
            }
        )
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Unknown factor was accepted"
        )

    # Non-finite values.
    for invalid in (
        float("nan"),
        float("inf"),
        float("-inf"),
    ):
        try:
            benefit.normalize(invalid)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Invalid numeric input accepted: {invalid}"
            )

    # Boolean values must not masquerade as measurements.
    try:
        benefit.normalize(True)
    except ValueError:
        pass
    else:
        raise AssertionError(
            "Boolean numeric value was accepted"
        )

    # Zero-weight factors can be reported but do not affect the composite.
    zero_weight_normalizer = FactorNormalizer(
        [
            FactorSpec(
                "primary",
                0,
                10,
                weight=1,
            ),
            FactorSpec(
                "diagnostic",
                0,
                10,
                weight=0,
            ),
        ]
    )

    zero_weight_result = zero_weight_normalizer.score(
        {
            "primary": 5,
            "diagnostic": 10,
        }
    )

    assert zero_weight_result["composite"] == 0.5
    assert zero_weight_result["factors_used"] == 2
    assert zero_weight_result["weighted_factors_used"] == 1

    # Batch.
    batch = normalizer.score_many(
        [
            {
                "availability": 1.0,
                "latency": 0.0,
            },
            {
                "availability": 0.0,
                "latency": 100.0,
            },
        ]
    )

    assert len(batch) == 2
    assert batch[0]["composite"] == 1.0
    assert batch[1]["composite"] == 0.0

    # Configuration round-trip.
    configuration = normalizer.to_dict()

    restored = FactorNormalizer.from_dict(
        configuration
    )

    assert restored.factor_names == normalizer.factor_names

    original_result = normalizer.score(
        {
            "availability": 0.8,
            "latency": 25,
        }
    )

    restored_result = restored.score(
        {
            "availability": 0.8,
            "latency": 25,
        }
    )

    assert math.isclose(
        original_result["composite"],
        restored_result["composite"],
    )

   
    defaults = default_normalizers()

    assert set(defaults) == {
        "people_management",
        "software",
        "hardware",
    }

    software_result = defaults["software"].score(
        {
            "service_availability": 0.999,
            "latency_ms": 120,
            "error_rate": 0.01,
            "throughput_rps": 2500,
        }
    )

    assert software_result["composite"] is not None
    assert 0 <= software_result["composite"] <= 1

    # Aggregate.
    operational = normalize_operational_record(
        {
            "service_availability": 0.999,
            "latency_ms": 120,
            "error_rate": 0.01,
            "throughput_rps": 2500,
            "hardware_availability": 0.98,
            "cpu_utilization_pct": 70,
        }
    )

    assert operational["software"]["composite"] is not None
    assert operational["hardware"]["composite"] is not None
    assert operational["people_management"]["composite"] is None

    print("All factor-normalization tests passed.")


if __name__ == "__main__":
    print("Operational Factor Normalization")
    print("=" * 50)

    run_self_tests()

    print()
    print("Example software score")

    normalizers = default_normalizers()

    example = normalizers["software"].score(
        {
            "service_availability": 0.999,
            "latency_ms": 120,
            "error_rate": 0.01,
            "throughput_rps": 2500,
        }
    )

    print(
        f"Composite: {example['composite']:.4f}"
    )

    print(
        f"Coverage: {example['coverage']:.1%}"
    )

    print(
        f"Factors used: {example['factors_used']}"
    )

    print(
        f"Clipped factors: {example['clipped_factors']}"
    )

    print()
    print("Factor details")

    for name, details in example["details"].items():
        print(
            f"  {name:<25}"
            f"{details['normalized_score']:.4f}"
        )
