#!/usr/bin/env python3
"""CityFlow Feature Package.

This package provides traffic simulation features and operational
normalization utilities.

    1. Add the import above.
    2. Register it in the appropriate registry.

"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from typing import Any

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

# Falls back to an explicit "unknown" marker for source-tree / uninstalled
# runs so a stale hardcoded string can never masquerade as a real version.

try:
    __version__: str = version(__name__)
except PackageNotFoundError:  
    __version__ = "0.0.0+unknown"


_TRAFFIC_REGISTRY: dict[str, Any] = {
    "SignalCharacterization":  SignalCharacterization,
    "CongestionStateSpace":    CongestionStateSpace,
    "ObjectClosureParameters": ObjectClosureParameters,
    "TrafficControlAlgorithm": TrafficControlAlgorithm,
    "V2XCommunication":        V2XCommunication,
    "V2VCommunication":        V2VCommunication,
    "LargeScaleConfig":        LargeScaleConfig,
    "MidScaleConfig":          MidScaleConfig,
}

_NORMALIZATION_REGISTRY: dict[str, Any] = {
    "FactorSpec":                   FactorSpec,
    "FactorNormalizer":             FactorNormalizer,
    "PEOPLE_MANAGEMENT_FACTORS":    PEOPLE_MANAGEMENT_FACTORS,
    "SOFTWARE_FACTORS":             SOFTWARE_FACTORS,
    "HARDWARE_FACTORS":             HARDWARE_FACTORS,
    "default_normalizers":          default_normalizers,
    "normalize_operational_record": normalize_operational_record,
}

# Public constants -- all derived from the registries.

TRAFFIC_FEATURES: list[str] = list(_TRAFFIC_REGISTRY)

NORMALIZATION_UTILITIES: list[str] = list(_NORMALIZATION_REGISTRY)

__all__: list[str] = [*TRAFFIC_FEATURES, *NORMALIZATION_UTILITIES]

def get_traffic_features() -> list[type]:
    """Return all traffic feature classes.

    """
    return list(_TRAFFIC_REGISTRY.values())


def get_normalization_utilities() -> list[Any]:
    """Return all normalization utility objects.
    """
    return list(_NORMALIZATION_REGISTRY.values())


def create_default_normalizers(
    missing: str = "skip",
) -> dict[str, FactorNormalizer]:
    return default_normalizers(missing=missing)
