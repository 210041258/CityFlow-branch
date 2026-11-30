#!/usr/bin/env bash
# engine.sh — build + run engine_contract_test at the requested complexity tier.
#
# Usage:
#   ./engine.sh                          # default config (examples/config.json)
#   ./engine.sh --tier baseline          # explicit default
#   ./engine.sh --tier scaled            # examples/scaled/config.json
#   ./engine.sh --tier skip              # examples/skip/config.json
#   ./engine.sh --filter 'Differential.*' --repeat 5
#   ./engine.sh --direct                 # bypass ctest, run the binary
#   ./engine.sh --no-build               # skip the build step
#
# Environment overrides:
#   CITYFLOW_CONFIG   path to the config file (default depends on --tier)
#   BUILD_DIR         cmake build directory (default: build)
#   JOBS              parallel build jobs (default: nproc)
#
# Exit codes:
#   0  all tests passed (or all skips were expected for the tier)
#   1  a test failed
#   2  build failed
#   3  a tier was expected to run tests but they were skipped

set -euo pipefail

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
BUILD_DIR="${BUILD_DIR:-build}"
JOBS="${JOBS:-$( (nproc 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4) )}"
TIER="baseline"
FILTER="*"
REPEAT=1
MODE="ctest"
DO_BUILD=1
WORKDIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# Tier → config path, expected minimum tests-run count, expected max skips.
# "min_passed" is the floor below which a tier is considered broken — e.g.
# if the scaled tier SKIPs everything, the user almost certainly pointed
# at the wrong config file.
declare -A TIER_CONFIG=(
    [baseline]="examples/config.json"
    [scaled]="examples/scaled/config.json"
    [skip]="examples/skip/config.json"
)
declare -A TIER_MIN_PASSED=(
    [baseline]=15
    [scaled]=15
    [skip]=5      # only Structural runs on the skip tier
)
declare -A TIER_EXPECTED_SKIPS=(
    [baseline]=0
    [scaled]=0
    [skip]=10
)

# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        --tier)       TIER="${2:-}"; shift 2 ;;
        --filter)     FILTER="${2:-}"; shift 2 ;;
        --repeat)     REPEAT="${2:-1}"; shift 2 ;;
        --direct)     MODE="direct"; shift ;;
        --no-build)   DO_BUILD=0; shift ;;
        -h|--help)
            sed -n '2,/^set -euo/p' "$0" | sed 's/^# \?//;1d;$d'
            exit 0
            ;;
        *)
            echo "unknown argument: $1" >&2
            echo "run with --help for usage" >&2
            exit 1
            ;;
    esac
done

if [[ -z "${TIER_CONFIG[$TIER]:-}" ]]; then
    echo "unknown tier: $TIER (expected: baseline | scaled | skip)" >&2
    exit 1
fi

# CITYFLOW_CONFIG env wins over the tier-derived path.
CONFIG_PATH="${CITYFLOW_CONFIG:-${TIER_CONFIG[$TIER]}}"

# ---------------------------------------------------------------------------
# Preflight: config exists and is readable
# ---------------------------------------------------------------------------
if [[ ! -r "$CONFIG_PATH" ]]; then
    echo "config not found: $CONFIG_PATH" >&2
    echo "the $TIER tier expects ${TIER_CONFIG[$TIER]}" >&2
    echo "generate it with: python tools/gen_config.py <N> $(dirname "$CONFIG_PATH")" >&2
    exit 1
fi

# ---------------------------------------------------------------------------
# Sanity: the config must satisfy the test's implicit assumptions
# ---------------------------------------------------------------------------
# The test file hardcodes rlTrafficLight=false and laneChange=false in its
# assumptions. Re-check them here so a misconfigured --tier fails with a
# clear message instead of an opaque "0 phase changes" assertion.
if command -v python3 >/dev/null 2>&1; then
    python3 - "$CONFIG_PATH" <<'PY' || exit 1
import json, sys
cfg = json.load(open(sys.argv[1]))
errors = []
if cfg.get("rlTrafficLight", False):
    errors.append("rlTrafficLight must be false (the test assumes a fixed-time controller)")
if cfg.get("laneChange", False):
    errors.append("laneChange must be false (Perturbation.DisablingLaneChangeDisablesLaneChange asserts this)")
if cfg.get("interval", 0) <= 0:
    errors.append(f"interval must be > 0 (got {cfg.get('interval')})")
if cfg.get("seed", 0) == 0:
    errors.append("seed must be non-zero (seed=0 seeds from the wall clock, breaking Differential.*)")
if errors:
    print("config validation failed:", file=sys.stderr)
    for e in errors:
        print(f"  - {e}", file=sys.stderr)
    sys.exit(1)
PY
fi

# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------
cd "$WORKDIR"

if (( DO_BUILD )); then
    echo "==> configuring ($BUILD_DIR)"
    cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release

    echo "==> building engine_contract_test (-j$JOBS)"
    cmake --build "$BUILD_DIR" --target engine_contract_test -j "$JOBS" \
        || { echo "build failed" >&2; exit 2; }
fi

BINARY="$BUILD_DIR/tests/engine/engine_contract_test"
if [[ ! -x "$BINARY" ]]; then
    echo "binary not found: $BINARY" >&2
    echo "run without --no-build, or check that --target engine_contract_test built to that path" >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
export CITYFLOW_CONFIG="$CONFIG_PATH"

LOG="$(mktemp -t engine_contract.XXXXXX.log)"
trap 'rm -f "$LOG"' EXIT

if [[ "$MODE" == "ctest" ]]; then
    echo "==> ctest -R engine_contract_test (tier=$TIER filter=$FILTER repeat=$REPEAT)"
    ctest --test-dir "$BUILD_DIR" \
          -R engine_contract_test \
          --output-on-failure \
          --test-command "$BINARY --gtest_color=yes --gtest_filter=$FILTER --gtest_repeat=$REPEAT" \
        2>&1 | tee "$LOG"
    RCT=$?
else
    echo "==> $BINARY (tier=$TIER filter=$FILTER repeat=$REPEAT)"
    "$BINARY" --gtest_color=yes --gtest_filter="$FILTER" --gtest_repeat="$REPEAT" \
        2>&1 | tee "$LOG"
    RCT=${PIPESTATUS[0]}
fi

# ---------------------------------------------------------------------------
# Post-run checks
# ---------------------------------------------------------------------------
# 1. Fail loudly if the tier expected tests to run but gtest skipped them all.
PASSED=$(grep -oE '\[  PASSED  \] [0-9]+' "$LOG" | awk '{print $NF}' | tail -1)
SKIPPED=$(grep -oE '\[  SKIPPED \] [0-9]+' "$LOG" | awk '{print $NF}' | tail -1)
PASSED=${PASSED:-0}
SKIPPED=${SKIPPED:-0}

if (( RCT != 0 )); then
    echo "" >&2
    echo "FAIL: tests failed (ctest/gtest exit $RCT)" >&2
    exit 1
fi

MIN_PASSED=${TIER_MIN_PASSED[$TIER]}
if (( PASSED < MIN_PASSED )); then
    echo "" >&2
    echo "FAIL: tier=$TIER expected at least $MIN_PASSED passed tests, got $PASSED" >&2
    echo "      (gtest ran $((PASSED + SKIPPED)) tests total)" >&2
    exit 3
fi

EXPECTED_SKIPS=${TIER_EXPECTED_SKIPS[$TIER]}
if (( SKIPPED != EXPECTED_SKIPS )); then
    echo "" >&2
    echo "WARN: tier=$TIER expected $EXPECTED_SKIPS skips, got $SKIPPED" >&2
    echo "      the config may be larger than the tier assumes" >&2
fi

echo ""
echo "==> OK: tier=$TIER passed=$PASSED skipped=$SKIPPED"
