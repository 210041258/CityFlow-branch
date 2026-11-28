#!/usr/bin/env python3
"""Dataset performance enhancement using operational factor normalization.

This module applies the FactorNormalizer utilities to enrich V2X/traffic datasets
with normalized operational scores for people, software, and hardware dimensions.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cityflow_features.factor_normalization import (
    FactorNormalizer,
    HARDWARE_FACTORS,
    PEOPLE_MANAGEMENT_FACTORS,
    SOFTWARE_FACTORS,
    default_normalizers,
    normalize_operational_record,
)


@dataclass
class NormalizationConfig:
    """Configuration for dataset normalization enhancement."""
    include_people_management: bool = True
    include_software: bool = True
    include_hardware: bool = True
    missing_policy: str = "skip"  # "skip" or "error"
    output_prefix: str = "normalized_"


def extract_people_factors(row: dict[str, Any]) -> dict[str, float]:
    """Extract people-management factors from a dataset row."""
    return {
        "staffing_coverage": min(1.0, row.get("Channel_Load", 0.5) * 2),
        "workload_ratio": row.get("Queue_Capacity_Ratio", 0.5) * 2,
        "skill_match": 1.0 - row.get("Nonce_Birthday_Risk", 0.0),
        "team_retention_rate": row.get("Crypto_Health_Rolling_10", 0.5),
    }


def extract_software_factors(row: dict[str, Any]) -> dict[str, float]:
    """Extract software performance factors from a dataset row."""
    return {
        "service_availability": 1.0 if row.get("Datagram_Valid", False) else 0.0,
        "latency_ms": row.get("Crypto_Latency_MS", 0.0),
        "error_rate": 1.0 - row.get("ECC_Success", 1.0),
        "throughput_rps": row.get("Vehicle_Throughput", 0.0) * 10,
    }


def extract_hardware_factors(row: dict[str, Any]) -> dict[str, float]:
    """Extract hardware health factors from a dataset row."""
    return {
        "hardware_availability": 1.0 - row.get("Channel_Load", 0.0),
        "cpu_utilization_pct": row.get("Queue_Capacity_Ratio", 0.5) * 100,
        "memory_utilization_pct": row.get("Nonce_Cache_Saturation", 0.0) * 100,
        "temperature_c": 20.0 + row.get("Attack_Severity", 0) * 5,
    }


def enrich_dataset_with_normalization(
    input_path: Path,
    output_path: Path | None = None,
    config: NormalizationConfig | None = None,
) -> pd.DataFrame:
    """Enrich a generated dataset with normalized operational factor scores.

    Args:
        input_path: Path to the input CSV dataset
        output_path: Optional output path (defaults to input with prefix)
        config: Normalization configuration

    Returns:
        Enriched DataFrame with added normalized factor columns
    """
    config = config or NormalizationConfig()
    normalizers = default_normalizers(missing=config.missing_policy)

    df = pd.read_csv(input_path)

    results = []
    for _, row in df.iterrows():
        row_dict = row.to_dict()

        people_factors = extract_people_factors(row_dict)
        software_factors = extract_software_factors(row_dict)
        hardware_factors = extract_hardware_factors(row_dict)

        enrichment = {}
        if config.include_people_management:
            pm_result = normalizers["people_management"].score(people_factors)
            enrichment.update({
                "pm_composite_score": pm_result["composite"],
                "pm_factors_used": pm_result["factors_used"],
            })
            for k, v in pm_result["normalized"].items():
                enrichment[f"pm_{k}"] = v

        if config.include_software:
            sw_result = normalizers["software"].score(software_factors)
            enrichment.update({
                "sw_composite_score": sw_result["composite"],
                "sw_factors_used": sw_result["factors_used"],
            })
            for k, v in sw_result["normalized"].items():
                enrichment[f"sw_{k}"] = v

        if config.include_hardware:
            hw_result = normalizers["hardware"].score(hardware_factors)
            enrichment.update({
                "hw_composite_score": hw_result["composite"],
                "hw_factors_used": hw_result["factors_used"],
            })
            for k, v in hw_result["normalized"].items():
                enrichment[f"hw_{k}"] = v

        results.append(enrichment)

    enrich_df = pd.DataFrame(results, index=df.index)
    enriched = pd.concat([df, enrich_df], axis=1)

    if output_path is None:
        output_path = input_path.parent / (config.output_prefix + input_path.name)

    enriched.to_csv(output_path, index=False)
    return enriched


def enrich_rows_directly(rows: list[dict[str, Any]], config: NormalizationConfig | None = None) -> list[dict[str, Any]]:
    """Enrich a list of row dicts with normalized operational scores.

    Args:
        rows: List of dataset row dictionaries
        config: Normalization configuration

    Returns:
        List of enriched row dictionaries
    """
    config = config or NormalizationConfig()
    normalizers = default_normalizers(missing=config.missing_policy)

    enriched = []
    for row in rows:
        new_row = row.copy()

        if config.include_people_management:
            pm_factors = extract_people_factors(row)
            pm_result = normalizers["people_management"].score(pm_factors)
            new_row.update({
                "pm_composite_score": pm_result["composite"],
                "pm_factors_used": pm_result["factors_used"],
            })
            for k, v in pm_result["normalized"].items():
                new_row[f"pm_{k}"] = v

        if config.include_software:
            sw_factors = extract_software_factors(row)
            sw_result = normalizers["software"].score(sw_factors)
            new_row.update({
                "sw_composite_score": sw_result["composite"],
                "sw_factors_used": sw_result["factors_used"],
            })
            for k, v in sw_result["normalized"].items():
                new_row[f"sw_{k}"] = v

        if config.include_hardware:
            hw_factors = extract_hardware_factors(row)
            hw_result = normalizers["hardware"].score(hw_factors)
            new_row.update({
                "hw_composite_score": hw_result["composite"],
                "hw_factors_used": hw_result["factors_used"],
            })
            for k, v in hw_result["normalized"].items():
                new_row[f"hw_{k}"] = v

        enriched.append(new_row)

    return enriched


def analyze_normalization_impact(enriched_df: pd.DataFrame) -> dict[str, Any]:
    """Analyze the impact of normalization on dataset quality metrics.

    Args:
        enriched_df: DataFrame with normalization columns

    Returns:
        Dictionary with analysis results
    """
    analysis = {}

    composite_cols = [c for c in enriched_df.columns if c.endswith("_composite_score")]
    for col in composite_cols:
        if col in enriched_df.columns:
            vals = enriched_df[col].dropna()
            if len(vals) > 0:
                analysis[col] = {
                    "mean": float(vals.mean()),
                    "std": float(vals.std()),
                    "min": float(vals.min()),
                    "max": float(vals.max()),
                    "count": int(len(vals)),
                }

    # Correlation with target variables
    target_vars = ["Reward", "Datagram_Valid", "Vehicle_Throughput", "Total_Queue"]
    for target in target_vars:
        if target in enriched_df.columns:
            analysis[f"corr_with_{target}"] = {}
            for col in composite_cols:
                if col in enriched_df.columns:
                    valid = enriched_df[[target, col]].dropna()
                    if len(valid) > 1:
                        corr = valid[target].corr(valid[col])
                        if not pd.isna(corr):
                            analysis[f"corr_with_{target}"][col] = float(corr)

    return analysis


def main():
    """CLI for dataset normalization enrichment."""
    import argparse

    parser = argparse.ArgumentParser(
        description="Enrich V2X dataset with normalized operational factor scores"
    )
    parser.add_argument("input", type=Path, help="Input CSV dataset path")
    parser.add_argument("--output", "-o", type=Path, help="Output CSV path")
    parser.add_argument("--prefix", default="normalized_", help="Output prefix if no --output")
    parser.add_argument("--no-people", action="store_true", help="Skip people management factors")
    parser.add_argument("--no-software", action="store_true", help="Skip software factors")
    parser.add_argument("--no-hardware", action="store_true", help="Skip hardware factors")
    parser.add_argument("--analyze", action="store_true", help="Print normalization impact analysis")
    parser.add_argument("--missing", choices=["skip", "error"], default="skip")

    args = parser.parse_args()

    config = NormalizationConfig(
        include_people_management=not args.no_people,
        include_software=not args.no_software,
        include_hardware=not args.no_hardware,
        missing_policy=args.missing,
        output_prefix=args.prefix,
    )

    enriched = enrich_dataset_with_normalization(args.input, args.output, config)
    print(f"Enriched dataset saved with {len(enriched.columns)} columns (was {len(pd.read_csv(args.input).columns)})")

    if args.analyze:
        analysis = analyze_normalization_impact(enriched)
        print("\n=== Normalization Impact Analysis ===")
        print(json.dumps(analysis, indent=2))


if __name__ == "__main__":
    main()