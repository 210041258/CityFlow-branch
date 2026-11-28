#!/usr/bin/env python3
"""
Command Help and Usage Guide for CityFlow Feature Package.
Shows all reachable commands, modules, and their parameters.
"""

import sys
import argparse
from pathlib import Path


COMMAND_HELP = """
================================================================================
                    CITYFLOW FEATURE PACKAGE - COMMAND REFERENCE
                         All Reachable Commands & Arguments
================================================================================

PACKAGE OVERVIEW:
    CityFlow Feature Package provides:
    * Traffic simulation features (signals, congestion, control algorithms, V2X/V2V)
    * Operational normalization utilities (people/software/hardware factors)
    * Dataset generation and enrichment tools

--------------------------------------------------------------------------------

MAIN ENTRY POINTS:

1. run.py - Simulation Orchestrator
--------------------------------------------------------------------------------
BASIC USAGE:
    python run.py <config_file> [OPTIONS]

REQUIRED ARGUMENTS:
    config                  Path to CityFlow config.json file
                           Default: data/config.json

SCALE OPTIONS (--scale):
    --scale large           Large-scale 24x24 grid network simulation
                           Intersections: 576 (24x24)
                           Complexity: HIGH
                           Related module: scale_large.py
                           
    --scale mid             Mid-scale 10x10 grid network simulation
                           Intersections: 100 (10x10)
                           Complexity: MEDIUM
                           Related module: scale_mid.py
                           
    --scale both            Run BOTH large and mid-scale simulations sequentially
                           Generates combined CSV output
                           
    Default: large

SIMULATION PARAMETERS:
    --steps N               Number of simulation steps to run
                           Default: 500
                           Range: 1-10000
                           
    --output FILE.csv       Output CSV file for detailed metrics
                           If not specified, prints to console only
                           
    --threads N             Number of simulation threads (parallel execution)
                           Default: 1
                           Recommended: 1-4 (higher may not improve performance)

COMMUNICATION MODULES:

V2X (Vehicle-to-Infrastructure):
    --v2x                   Enable V2X communication
                           Tracks: infrastructure broadcasts, signal optimization
                           Related module: v2x_communication.py
                           
    --no-v2x                Disable V2X communication
                           Default: ENABLED
                           
    Metrics collected:
        - v2x_total_messages
        - v2x_avg_latency_ms
        - v2x_intersections_broadcasting
        - v2x_signal_optimizations
        - v2x_efficiency_score

V2V (Vehicle-to-Vehicle):
    --v2v                   Enable V2V communication
                           Tracks: collision warnings, cooperative maneuvers
                           Related module: v2v_communication.py
                           
    --no-v2v                Disable V2V communication
                           Default: ENABLED

    Metrics collected:
        - v2v_total_messages
        - v2v_collision_warnings
        - v2v_cooperative_maneuvers
        - v2v_communication_range_m
        - v2v_success_rate

TRAINING ENVIRONMENT (Non-MARL Mode):
    --training-env          Enable training environment metrics
                           Activates: signal characterization, congestion state space,
                                       object closure parameters, traffic control
                           Related modules:
                               - signal_characterization.py
                               - congestion_state_space.py
                               - object_closure_parameters.py
                               - traffic_control_algorithm.py
                           
    Metrics collected:
        - Signal state space (phase, duration, queue ratios)
        - Congestion state discretization (5 levels: FREE to SEVERE)
        - Safety constraints (collisions, near-misses, violations)
        - Algorithm performance (decisions, optimizations)

TRAFFIC CONTROL ALGORITHMS (--algorithm):
    --algorithm fixed-time  Fixed-time signal control (baseline)
                           60-second cycle, no adaptation
                           Related module: traffic_control_algorithm.py
                           
    --algorithm adaptive    Queue-length responsive control
                           Adjusts timing based on vehicle density
                           Optimization events on high congestion
                           
    --algorithm optimized   Multi-parameter optimized control (DEFAULT)
                           Uses urgency scoring and dynamic cycle times
                           Balances waiting vehicles and queue lengths
                           
    Note: Algorithm requires --training-env flag to be active

EXAMPLE COMMANDS:
    # Basic large-scale simulation
    python run.py data/config.json --scale large --steps 500

    # Large-scale with V2X/V2V communication
    python run.py data/config.json --scale large --v2x --v2v --output results.csv

    # Training environment with adaptive control
    python run.py data/config.json --training-env --algorithm adaptive --output train.csv

    # Optimized algorithm comparison
    python run.py data/config.json --algorithm optimized --training-env --output optimized.csv

    # Both scales with all features
    python run.py data/config.json --scale both --v2x --v2v --training-env \
        --algorithm optimized --steps 500 --output full_analysis.csv

    # Mid-scale with fixed-time baseline
    python run.py data/config.json --scale mid --algorithm fixed-time \
        --training-env --steps 300 --output baseline.csv

    # Large-scale without communication (core metrics only)
    python run.py data/config.json --scale large --no-v2x --no-v2v --steps 500

    # Multi-threaded simulation
    python run.py data/config.json --scale large --threads 4 --steps 500


2. dataset.py - Secure V2X Datagram Generator
--------------------------------------------------------------------------------
BASIC USAGE:
    python dataset.py [OPTIONS]

OPTIONS:
    --rows N                Number of datagrams to emit (default: 3121)
    --out PATH              Output CSV path (default: improved_datagrams.csv)
    --plot                  Render diagnostic PNG after generation
    --seed N                RNG seed (default: 42)
    --num-intersections N   Number of controlled intersections (default: 10)
    --epsilon F             epsilon-greedy exploration rate (default: 0.10)
    --threshold F           Queue threshold above which agent switches (default: 15.0)
    --max-queue F           Per-intersection queue capacity (default: 100.0)
    --min-green N           Minimum green time/steps between switches (default: 3)
    --latency-limit F       Crypto latency budget in ms (default: 5.0)

EXAMPLES:
    python dataset.py --rows 1000 --plot
    python dataset.py --rows 5000 --out my_data.csv --seed 123
    python dataset.py --num-intersections 20 --steps 1000


3. dataset_/api_generator_v's.py - Powerful V2X Datagram Generator v3
--------------------------------------------------------------------------------
BASIC USAGE:
    python dataset_/api_generator_v's.py [OPTIONS]

PRESETS:
    --preset default        20,000 rows, 5% attack rate
    --preset quick          1,000 rows, 5% attack rate
    --preset stress-test    500,000 rows, 47% attack rate
    --preset demo           5,000 rows, 20% attack rate

OPTIONS:
    --n N                   Override row count
    --attack-rate F         Override attack rate (0.0-1.0)
    --seed N                Override RNG seed
    --out PREFIX            Output file prefix (default: out)
    --export FORMAT         Export format: csv, parquet, jsonl, npz, schema, all (default: all)

EXAMPLES:
    python dataset_/api_generator_v's.py --preset quick --out test
    python dataset_/api_generator_v's.py --preset stress-test --n 100000 --export csv,parquet


4. dataset_normalization.py - Dataset Normalization Enhancer
--------------------------------------------------------------------------------
BASIC USAGE:
    python dataset_normalization.py <input.csv> [OPTIONS]

Applies FactorNormalizer utilities to enrich V2X/traffic datasets with
normalized operational scores for people, software, and hardware dimensions.

OPTIONS:
    -o, --output PATH       Output CSV path (default: normalized_<input>.csv)
    --prefix STR            Output prefix if no --output (default: normalized_)
    --no-people             Skip people management factors
    --no-software           Skip software factors
    --no-hardware           Skip hardware factors
    --analyze               Print normalization impact analysis
    --missing skip|error    How to handle missing factors (default: skip)

ADDED COLUMNS:
    People Management: pm_composite_score, pm_factors_used, pm_staffing_coverage,
                       pm_workload_ratio, pm_skill_match, pm_team_retention_rate
    Software:          sw_composite_score, sw_factors_used, sw_service_availability,
                       sw_latency_ms, sw_error_rate, sw_throughput_rps
    Hardware:          hw_composite_score, hw_factors_used, hw_hardware_availability,
                       hw_cpu_utilization_pct, hw_memory_utilization_pct, hw_temperature_c

EXAMPLES:
    python dataset_normalization.py data.csv --output enriched.csv --analyze
    python dataset_normalization.py data.csv --no-hardware
    python dataset_normalization.py data.csv --analyze


--------------------------------------------------------------------------------

REACHABLE .PY MODULES IN cityflow_features/:

Module Name                         Triggered By                      Purpose
--------------------------------------------------------------------------------
run.py                             (main script)                     Orchestrates all features
signal_characterization.py          --training-env                    Signal state observations
congestion_state_space.py           --training-env                    Congestion discretization (5 levels)
object_closure_parameters.py        --training-env                    Safety constraints & closures
traffic_control_algorithm.py        --training-env --algorithm        Non-MARL control strategies
v2x_communication.py                --v2x                             Infrastructure communication
v2v_communication.py                --v2v                             Vehicle-to-vehicle coordination
scale_large.py                      --scale large                     24x24 grid network config
scale_mid.py                        --scale mid                       10x10 grid network config
factor_normalization.py             (importable)                      Operational factor normalization
dataset.py                          (standalone)                      Secure V2X datagram generator
dataset_/api_generator_v's.py       (standalone)                      Attack-augmented V2X generator
dataset_normalization.py            (standalone/importable)           Dataset enrichment with factors
training_env.py                     --training-env                    Training environment coordinator
reward_calculator.py                --training-env                    Reward computation
multi_sim.py                        (importable)                      Multi-simulation utilities
action_space.py                     (importable)                      Action space definitions
triangular_tests.py                 (standalone)                      Triangular distribution tests
panel.py                            (importable)                      Dashboard panel utilities


--------------------------------------------------------------------------------

NORMALIZATION UTILITIES (factor_normalization.py):

Classes & Functions:
    FactorSpec                  Define one numeric factor with bounds, direction, weight
    FactorNormalizer            Normalize factor group to weighted composite score
    PEOPLE_MANAGEMENT_FACTORS   4 standard people-management indicators
    SOFTWARE_FACTORS            4 standard software performance indicators
    HARDWARE_FACTORS            4 standard hardware health indicators
    default_normalizers()       Factory creating standard normalizer groups
    normalize_operational_record()  Score flat mappings against standard groups

Factor Directions:
    benefit   - Higher is better (e.g., availability, throughput)
    cost      - Lower is better (e.g., latency, error_rate)
    target    - Near target is best (e.g., cpu_utilization ~70%)

Example Usage:
    from cityflow_features.factor_normalization import default_normalizers, normalize_operational_record
    
    record = {
        'staffing_coverage': 0.8, 'workload_ratio': 1.2, 'skill_match': 0.9,
        'team_retention_rate': 0.85, 'service_availability': 0.99,
        'latency_ms': 50.0, 'error_rate': 0.01, 'throughput_rps': 5000.0,
        'hardware_availability': 0.95, 'cpu_utilization_pct': 65.0,
        'memory_utilization_pct': 70.0, 'temperature_c': 45.0,
    }
    result = normalize_operational_record(record)
    # Returns: {'people_management': {...}, 'software': {...}, 'hardware': {...}}
    # Each with: composite (0-1), factors_used, normalized: {factor: score}


--------------------------------------------------------------------------------

FEATURES MEASURED BY run.py:

1. VEHICLE METRICS:
   - Count (current, max, min, average)
   - Speed (average, max, min)
   - Distance (total, average)
   - Travel time (average)

2. LANE METRICS:
   - Vehicle count per lane
   - Waiting vehicles
   - Congestion level (0-1)

3. TIME METRICS:
   - Current simulation time
   - Step count
   - Average travel time

4. SIGNAL METRICS (with --training-env):
   - Phase records
   - Phase change count
   - Intersections tracked
   - Average phases per intersection

5. CONGESTION STATE SPACE (with --training-env):
   - Discrete state levels (5: FREE, LIGHT, MODERATE, HEAVY, SEVERE)
   - State transitions
   - Current state name
   - State distribution

6. OBJECT CLOSURE & SAFETY (with --training-env):
   - Minimum safety gap: 2.5m
   - Collision events
   - Near-miss events
   - Safety constraint violations
   - Closure events by type

7. TRAFFIC CONTROL (with --training-env --algorithm):
   - Algorithm type
   - Total decisions
   - Optimization events
   - Average phase duration

8. V2X COMMUNICATION (with --v2x):
   - Total messages sent
   - Average latency
   - Intersections broadcasting
   - Signal optimizations
   - Efficiency score

9. V2V COMMUNICATION (with --v2v):
   - Total messages
   - Collision warnings
   - Cooperative maneuvers
   - Message types distribution
   - Communication success rate

10. COMPOSITE METRICS:
    - System efficiency score
    - Network capacity utilization
    - System throughput
    - Total communication overhead


--------------------------------------------------------------------------------

OUTPUT FORMAT:

CSV Output includes all metrics in columns:
    - Timestamps and step numbers
    - Vehicle metrics (count, speed, distance, travel time)
    - Lane metrics (occupancy, waiting, congestion)
    - Signal metrics (phases, changes, optimizations)
    - Communication metrics (V2X, V2V message counts/latencies)
    - Training environment metrics (state, transitions, safety)
    - Composite system metrics (efficiency, throughput, utilization)
    - Normalized operational factors (with dataset_normalization.py)

Console Output includes formatted summary tables with:
    - Feature category sections
    - Min/Max/Average statistics
    - State distribution histograms
    - Algorithm performance comparisons
    - Normalization impact analysis (with --analyze)


================================================================================
"""


QUICK_REFERENCE = """
+===============================================================================================+
|                                    QUICK REFERENCE                                            |
+===============================================================================================+
| SIMULATION (run.py):                                                                          |
|   python run.py <config>                          # Default: large, 500 steps                |
|   python run.py <config> --scale mid              # Mid-scale only                            |
|   python run.py <config> --scale both             # Both scales                               |
|   python run.py <config> --training-env           # Enable training metrics                   |
|   python run.py <config> --algorithm adaptive     # Adaptive control                          |
|   python run.py <config> --v2x --v2v              # Enable communications                     |
|   python run.py <config> --output results.csv     # Save to CSV                               |
|   python run.py <config> --steps 1000             # 1000 steps                                |
|   python run.py <config> --threads 4              # Multi-threaded                            |
+-----------------------------------------------------------------------------------------------+
| DATASET GENERATION:                                                                           |
|   python dataset.py --rows 1000 --plot            # Basic generator with plots                |
|   python dataset_/api_generator_v's.py --preset quick --out test                             |
|   python dataset_/api_generator_v's.py --preset stress-test --n 100000 --export csv,parquet  |
+-----------------------------------------------------------------------------------------------+
| DATASET ENRICHMENT:                                                                           |
|   python dataset_normalization.py data.csv --analyze                                          |
|   python dataset_normalization.py data.csv -o enriched.csv --no-hardware                      |
+-----------------------------------------------------------------------------------------------+
| NORMALIZATION API:                                                                            |
|   from cityflow_features.factor_normalization import normalize_operational_record            |
|   result = normalize_operational_record(record)                                               |
+===============================================================================================+
"""


def print_help():
    """Print full help text"""
    print(COMMAND_HELP)


def print_quick_reference():
    """Print quick reference"""
    print(QUICK_REFERENCE)


def print_module_list():
    """Print just the module reference table"""
    print("""
REACHABLE MODULES IN cityflow_features/:
================================================================================
Module Name                         Triggered By                      Purpose
--------------------------------------------------------------------------------
run.py                             (main script)                     Orchestrates all features
signal_characterization.py          --training-env                    Signal state observations
congestion_state_space.py           --training-env                    Congestion discretization (5 levels)
object_closure_parameters.py        --training-env                    Safety constraints & closures
traffic_control_algorithm.py        --training-env --algorithm        Non-MARL control strategies
v2x_communication.py                --v2x                             Infrastructure communication
v2v_communication.py                --v2v                             Vehicle-to-vehicle coordination
scale_large.py                      --scale large                     24x24 grid network config
scale_mid.py                        --scale mid                       10x10 grid network config
factor_normalization.py             (importable)                      Operational factor normalization
dataset.py                          (standalone)                      Secure V2X datagram generator
dataset_/api_generator_v's.py       (standalone)                      Attack-augmented V2X generator
dataset_normalization.py            (standalone/importable)           Dataset enrichment with factors
training_env.py                     --training-env                    Training environment coordinator
reward_calculator.py                --training-env                    Reward computation
multi_sim.py                        (importable)                      Multi-simulation utilities
action_space.py                     (importable)                      Action space definitions
triangular_tests.py                 (standalone)                      Triangular distribution tests
panel.py                            (importable)                      Dashboard panel utilities
================================================================================
""")


def print_run_help():
    """Print run.py specific help"""
    print("""
================================================================================
run.py - Simulation Orchestrator
================================================================================
BASIC USAGE:
    python run.py <config_file> [OPTIONS]

REQUIRED ARGUMENTS:
    config                  Path to CityFlow config.json file
                           Default: data/config.json

SCALE OPTIONS (--scale):
    --scale large           Large-scale 24x24 grid network simulation
                           Intersections: 576 (24x24)
                           Complexity: HIGH
                           Related module: scale_large.py
                           
    --scale mid             Mid-scale 10x10 grid network simulation
                           Intersections: 100 (10x10)
                           Complexity: MEDIUM
                           Related module: scale_mid.py
                           
    --scale both            Run BOTH large and mid-scale simulations sequentially
                           Generates combined CSV output
                           
    Default: large

SIMULATION PARAMETERS:
    --steps N               Number of simulation steps to run
                           Default: 500
                           Range: 1-10000
                           
    --output FILE.csv       Output CSV file for detailed metrics
                           If not specified, prints to console only
                           
    --threads N             Number of simulation threads (parallel execution)
                           Default: 1
                           Recommended: 1-4 (higher may not improve performance)

COMMUNICATION MODULES:

V2X (Vehicle-to-Infrastructure):
    --v2x                   Enable V2X communication
                           Tracks: infrastructure broadcasts, signal optimization
                           Related module: v2x_communication.py
                           
    --no-v2x                Disable V2X communication
                           Default: ENABLED
                           
    Metrics collected:
        - v2x_total_messages
        - v2x_avg_latency_ms
        - v2x_intersections_broadcasting
        - v2x_signal_optimizations
        - v2x_efficiency_score

V2V (Vehicle-to-Vehicle):
    --v2v                   Enable V2V communication
                           Tracks: collision warnings, cooperative maneuvers
                           Related module: v2v_communication.py
                           
    --no-v2v                Disable V2V communication
                           Default: ENABLED

    Metrics collected:
        - v2v_total_messages
        - v2v_collision_warnings
        - v2v_cooperative_maneuvers
        - v2v_communication_range_m
        - v2v_success_rate

TRAINING ENVIRONMENT (Non-MARL Mode):
    --training-env          Enable training environment metrics
                           Activates: signal characterization, congestion state space,
                                       object closure parameters, traffic control
                           Related modules:
                               - signal_characterization.py
                               - congestion_state_space.py
                               - object_closure_parameters.py
                               - traffic_control_algorithm.py
                           
    Metrics collected:
        - Signal state space (phase, duration, queue ratios)
        - Congestion state discretization (5 levels: FREE to SEVERE)
        - Safety constraints (collisions, near-misses, violations)
        - Algorithm performance (decisions, optimizations)

TRAFFIC CONTROL ALGORITHMS (--algorithm):
    --algorithm fixed-time  Fixed-time signal control (baseline)
                           60-second cycle, no adaptation
                           Related module: traffic_control_algorithm.py
                           
    --algorithm adaptive    Queue-length responsive control
                           Adjusts timing based on vehicle density
                           Optimization events on high congestion
                           
    --algorithm optimized   Multi-parameter optimized control (DEFAULT)
                           Uses urgency scoring and dynamic cycle times
                           Balances waiting vehicles and queue lengths
                           
    Note: Algorithm requires --training-env flag to be active

EXAMPLE COMMANDS:
    # Basic large-scale simulation
    python run.py data/config.json --scale large --steps 500

    # Large-scale with V2X/V2V communication
    python run.py data/config.json --scale large --v2x --v2v --output results.csv

    # Training environment with adaptive control
    python run.py data/config.json --training-env --algorithm adaptive --output train.csv

    # Optimized algorithm comparison
    python run.py data/config.json --algorithm optimized --training-env --output optimized.csv

    # Both scales with all features
    python run.py data/config.json --scale both --v2x --v2v --training-env \\
        --algorithm optimized --steps 500 --output full_analysis.csv

    # Mid-scale with fixed-time baseline
    python run.py data/config.json --scale mid --algorithm fixed-time \\
        --training-env --steps 300 --output baseline.csv

    # Large-scale without communication (core metrics only)
    python run.py data/config.json --scale large --no-v2x --no-v2v --steps 500

    # Multi-threaded simulation
    python run.py data/config.json --scale large --threads 4 --steps 500
================================================================================
""")


def print_dataset_help():
    """Print dataset.py specific help"""
    print("""
================================================================================
dataset.py - Secure V2X Datagram Generator
================================================================================
BASIC USAGE:
    python dataset.py [OPTIONS]

OPTIONS:
    --rows N                Number of datagrams to emit (default: 3121)
    --out PATH              Output CSV path (default: improved_datagrams.csv)
    --plot                  Render diagnostic PNG after generation
    --seed N                RNG seed (default: 42)
    --num-intersections N   Number of controlled intersections (default: 10)
    --epsilon F             epsilon-greedy exploration rate (default: 0.10)
    --threshold F           Queue threshold above which agent switches (default: 15.0)
    --max-queue F           Per-intersection queue capacity (default: 100.0)
    --min-green N           Minimum green time/steps between switches (default: 3)
    --latency-limit F       Crypto latency budget in ms (default: 5.0)

EXAMPLES:
    python dataset.py --rows 1000 --plot
    python dataset.py --rows 5000 --out my_data.csv --seed 123
    python dataset.py --num-intersections 20 --steps 1000
================================================================================
""")


def print_dataset_v3_help():
    """Print dataset_v3 specific help"""
    print("""
================================================================================
dataset_/api_generator_v's.py - Powerful V2X Datagram Generator v3
================================================================================
BASIC USAGE:
    python dataset_/api_generator_v's.py [OPTIONS]

PRESETS:
    --preset default        20,000 rows, 5% attack rate
    --preset quick          1,000 rows, 5% attack rate
    --preset stress-test    500,000 rows, 47% attack rate
    --preset demo           5,000 rows, 20% attack rate

OPTIONS:
    --n N                   Override row count
    --attack-rate F         Override attack rate (0.0-1.0)
    --seed N                Override RNG seed
    --out PREFIX            Output file prefix (default: out)
    --export FORMAT         Export format: csv, parquet, jsonl, npz, schema, all (default: all)

EXAMPLES:
    python dataset_/api_generator_v's.py --preset quick --out test
    python dataset_/api_generator_v's.py --preset stress-test --n 100000 --export csv,parquet
================================================================================
""")


def print_enrich_help():
    """Print dataset_normalization specific help"""
    print("""
================================================================================
dataset_normalization.py - Dataset Normalization Enhancer
================================================================================
BASIC USAGE:
    python dataset_normalization.py <input.csv> [OPTIONS]

Applies FactorNormalizer utilities to enrich V2X/traffic datasets with
normalized operational scores for people, software, and hardware dimensions.

OPTIONS:
    -o, --output PATH       Output CSV path (default: normalized_<input>.csv)
    --prefix STR            Output prefix if no --output (default: normalized_)
    --no-people             Skip people management factors
    --no-software           Skip software factors
    --no-hardware           Skip hardware factors
    --analyze               Print normalization impact analysis
    --missing skip|error    How to handle missing factors (default: skip)

ADDED COLUMNS:
    People Management: pm_composite_score, pm_factors_used, pm_staffing_coverage,
                       pm_workload_ratio, pm_skill_match, pm_team_retention_rate
    Software:          sw_composite_score, sw_factors_used, sw_service_availability,
                       sw_latency_ms, sw_error_rate, sw_throughput_rps
    Hardware:          hw_composite_score, hw_factors_used, hw_hardware_availability,
                       hw_cpu_utilization_pct, hw_memory_utilization_pct, hw_temperature_c

EXAMPLES:
    python dataset_normalization.py data.csv --output enriched.csv --analyze
    python dataset_normalization.py data.csv --no-hardware
    python dataset_normalization.py data.csv --analyze
================================================================================
""")


def print_normalization_help():
    """Print normalization utilities help"""
    print("""
================================================================================
NORMALIZATION UTILITIES (factor_normalization.py)
================================================================================
Classes & Functions:
    FactorSpec                  Define one numeric factor with bounds, direction, weight
    FactorNormalizer            Normalize factor group to weighted composite score
    PEOPLE_MANAGEMENT_FACTORS   4 standard people-management indicators
    SOFTWARE_FACTORS            4 standard software performance indicators
    HARDWARE_FACTORS            4 standard hardware health indicators
    default_normalizers()       Factory creating standard normalizer groups
    normalize_operational_record()  Score flat mappings against standard groups

Factor Directions:
    benefit   - Higher is better (e.g., availability, throughput)
    cost      - Lower is better (e.g., latency, error_rate)
    target    - Near target is best (e.g., cpu_utilization ~70%)

Example:
    from cityflow_features.factor_normalization import normalize_operational_record
    result = normalize_operational_record(record)
    # Returns: {'people_management': {...}, 'software': {...}, 'hardware': {...}}
================================================================================
""")


def main():
    """CLI entry point for help commands"""
    parser = argparse.ArgumentParser(
        description="CityFlow Feature Package - Help System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=QUICK_REFERENCE
    )
    parser.add_argument(
        "topic",
        nargs="?",
        choices=["full", "quick", "modules", "normalization", "run", "dataset", "dataset_v3", "enrich"],
        default="full",
        help="Help topic to display (default: full)"
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Show quick reference only"
    )
    parser.add_argument(
        "--modules", "-m",
        action="store_true",
        help="Show module reference table only"
    )

    args = parser.parse_args()

    if args.quick or args.topic == "quick":
        print_quick_reference()
    elif args.modules or args.topic == "modules":
        print_module_list()
    elif args.topic == "normalization":
        print_normalization_help()
    elif args.topic == "run":
        print_run_help()
    elif args.topic == "dataset":
        print_dataset_help()
    elif args.topic == "dataset_v3":
        print_dataset_v3_help()
    elif args.topic == "enrich":
        print_enrich_help()
    else:
        print_help()


if __name__ == '__main__':
    main()