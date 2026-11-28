#!/usr/bin/env python3
"""CityFlow Feature Package.

This package provides traffic simulation features and operational normalization utilities.

Traffic Features:
    SignalCharacterization: Traffic signal timing analysis
    CongestionStateSpace: Congestion state representation
    ObjectClosureParameters: Object interaction parameters
    TrafficControlAlgorithm: Traffic signal control algorithms
    V2XCommunication: Vehicle-to-everything communication
    V2VCommunication: Vehicle-to-vehicle communication
    LargeScaleConfig: Large-scale simulation configuration
    MidScaleConfig: Mid-scale simulation configuration

Normalization Utilities:
    FactorSpec: Factor definition with normalization behavior
    FactorNormalizer: Normalizes factor groups to weighted composite scores
    PEOPLE_MANAGEMENT_FACTORS: Standard people management indicators
    SOFTWARE_FACTORS: Standard software performance indicators
    HARDWARE_FACTORS: Standard hardware health indicators
    default_normalizers: Factory for standard normalizer groups
    normalize_operational_record: Score flat mappings against standard factor groups

The normalization utilities are general-purpose operational indicators that
can be used alongside the traffic features. They do not grant permissions or
authorize access to people, software, hardware, or CityFlow resources.
"""

from __future__ import annotations

from .signal_characterization import SignalCharacterization
from .congestion_state_space import CongestionStateSpace
from .object_closure_parameters import ObjectClosureParameters
from .traffic_control_algorithm import TrafficControlAlgorithm
from .v2x_communication import V2XCommunication
from .v2v_communication import V2VCommunication
from .scale_large import LargeScaleConfig
from .scale_mid import MidScaleConfig
from .factor_normalization import (
    FactorSpec,
    FactorNormalizer,
    PEOPLE_MANAGEMENT_FACTORS,
    SOFTWARE_FACTORS,
    HARDWARE_FACTORS,
    default_normalizers,
    normalize_operational_record,
)

__version__ = "1.1.0"

# Traffic simulation features
TRAFFIC_FEATURES = [
    "SignalCharacterization",
    "CongestionStateSpace",
    "ObjectClosureParameters",
    "TrafficControlAlgorithm",
    "V2XCommunication",
    "V2VCommunication",
    "LargeScaleConfig",
    "MidScaleConfig",
]

# Operational normalization utilities
NORMALIZATION_UTILITIES = [
    "FactorSpec",
    "FactorNormalizer",
    "PEOPLE_MANAGEMENT_FACTORS",
    "SOFTWARE_FACTORS",
    "HARDWARE_FACTORS",
    "default_normalizers",
    "normalize_operational_record",
]

__all__ = TRAFFIC_FEATURES + NORMALIZATION_UTILITIES


def get_traffic_features() -> list[type]:
    """Return all traffic feature classes."""
    return [
        SignalCharacterization,
        CongestionStateSpace,
        ObjectClosureParameters,
        TrafficControlAlgorithm,
        V2XCommunication,
        V2VCommunication,
        LargeScaleConfig,
        MidScaleConfig,
    ]


def get_normalization_utilities() -> list:
    """Return all normalization utility objects."""
    return [
        FactorSpec,
        FactorNormalizer,
        PEOPLE_MANAGEMENT_FACTORS,
        SOFTWARE_FACTORS,
        HARDWARE_FACTORS,
        default_normalizers,
        normalize_operational_record,
    ]


def create_default_normalizers(missing: str = "skip") -> dict[str, FactorNormalizer]:
    """Convenience function to create default normalizer instances.

    Args:
        missing: How to handle missing factors - "skip" or "error"

    Returns:
        Dictionary with "people_management", "software", "hardware" normalizers
    """
    return default_normalizers(missing=missing)
