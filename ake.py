#!/usr/bin/env python3
"""Analyze flow JSON files: direction demand, ratios, factorials, and top flows.

Flow entries must contain a non-empty route of CityFlow road IDs in the strict
form ``road_<x>_<y>_<direction>`` (non-negative decimal coordinates and a
 direction suffix from 0 to 3). Specify a positive finite numeric interval
 either at the flow level or in ``vehicle.interval``.

Usage::

    python ake.py flow_3_4.json
    python ake.py flow_3_4.json --json
    python ake.py flow_3_4.json --top 10
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import defaultdict
from numbers import Real

DIR_NAMES = {0: "WE (east)", 1: "NS (south)", 2: "EW (west)", 3: "SN (north)"}
DIR_SHORT = {0: "WE", 1: "NS", 2: "EW", 3: "SN"}
ROAD_ID_RE = re.compile(r"road_(0|[1-9][0-9]*)_(0|[1-9][0-9]*)_([0-3])\Z")


def parse_road(road_id: str) -> tuple[int, int, int]:
    """Parse a canonical road ID, rejecting malformed or unsupported suffixes."""
    if not isinstance(road_id, str):
        raise ValueError(f"road ID must be a string, got {type(road_id).__name__}")
    match = ROAD_ID_RE.fullmatch(road_id)
    if match is None:
        raise ValueError(
            f"invalid road ID {road_id!r}; expected road_<x>_<y>_<d> where "
            "x and y are non-negative integers and d is 0, 1, 2, or 3"
        )
    x, y, direction = (int(value) for value in match.groups())
    return x, y, direction


def direction_of(flow: dict, flow_index: int) -> int:
    route = flow.get("route")
    if not isinstance(route, list) or not route:
        raise ValueError(f"flow {flow_index}: route must be a non-empty JSON list")
    for segment_index, road_id in enumerate(route, start=1):
        try:
            parse_road(road_id)
        except ValueError as exc:
            raise ValueError(f"flow {flow_index}, route[{segment_index - 1}]: {exc}") from exc
    # Direction is defined by the first road in the route; later segments may
    # legitimately turn and therefore have different suffixes.
    return parse_road(route[0])[2]


def _positive_interval(value: object, location: str) -> float:
    # JSON numbers decode to int/float. Reject strings and bools rather than
    # silently coercing values such as "2.5" or True.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{location} must be a JSON number (not a string or boolean)")
    interval = float(value)
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError(f"{location} must be finite and greater than zero")
    return interval


def interval_of(flow: dict, flow_index: int) -> float:
    """Read the interval from exactly one supported location."""
    vehicle = flow.get("vehicle")
    if "vehicle" in flow and not isinstance(vehicle, dict):
        raise ValueError(f"flow {flow_index}: vehicle must be a JSON object")

    top_level = "interval" in flow
    nested = isinstance(vehicle, dict) and "interval" in vehicle
    if top_level and nested:
        raise ValueError(
            f"flow {flow_index}: specify interval in either the flow or vehicle, not both"
        )
    if not top_level and not nested:
        raise ValueError(
            f"flow {flow_index}: missing interval (expected interval or vehicle.interval)"
        )

    value = flow["interval"] if top_level else vehicle["interval"]
    location = f"flow {flow_index} {'interval' if top_level else 'vehicle.interval'}"
    return _positive_interval(value, location)


def demand_per_hour(interval: float) -> float:
    demand = 3600.0 / interval
    if not math.isfinite(demand):
        raise ValueError("interval produces a demand outside the supported numeric range")
    return demand


def log10_factorial(n: int) -> float:
    """Compute log10(n!) without constructing the factorial itself."""
    if n < 0:
        return float("nan")
    try:
        return math.lgamma(n + 1) / math.log(10)
    except (OverflowError, ValueError):
        if n == 0:
            return 0.0
        return (
            n * (math.log(n) - 1.0)
            + 0.5 * math.log(2.0 * math.pi * n)
            + 1.0 / (12.0 * n)
        ) / math.log(10)


def fmt_factorial(n: int) -> str:
    if n < 0:
        return "n/a"
    if n <= 20:
        return f"{n}! = {math.factorial(n):,}"
    return f"{n}! ~= 10^{log10_factorial(n):.3f}"


def safe_ratio(a: float, b: float) -> float | None:
    if not b or not math.isfinite(a) or not math.isfinite(b):
        return None
    result = a / b
    return result if math.isfinite(result) else None


def build_report(flows: list[dict]) -> dict:
    if not isinstance(flows, list):
        raise ValueError("top-level JSON value must be a list of flows")

    detail: list[dict] = []
    for index, flow in enumerate(flows, start=1):
        if not isinstance(flow, dict):
            raise ValueError(f"flow {index} must be a JSON object")
        direction = direction_of(flow, index)
        interval = interval_of(flow, index)
        detail.append({
            "flow_index": index,
            "direction": direction,
            "direction_short": DIR_SHORT[direction],
            "n_segments": len(flow["route"]),
            "interval_s": interval,
            "demand_veh_per_h": demand_per_hour(interval),
        })

    by_dir: dict[int, list[dict]] = defaultdict(list)
    for row in detail:
        by_dir[row["direction"]].append(row)

    per_dir: dict[int, dict] = {}
    total_count = len(detail)
    total_demand = 0.0
    for direction, rows in sorted(by_dir.items()):
        count = len(rows)
        demand = math.fsum(row["demand_veh_per_h"] for row in rows)
        if not math.isfinite(demand):
            raise ValueError(f"aggregated demand for {DIR_SHORT[direction]} is outside numeric range")
        per_dir[direction] = {
            "name": DIR_NAMES[direction],
            "short": DIR_SHORT[direction],
            "count": count,
            "total_demand_veh_per_h": demand,
            "mean_interval_s": math.fsum(row["interval_s"] for row in rows) / count,
            "min_interval_s": min(row["interval_s"] for row in rows),
            "max_interval_s": max(row["interval_s"] for row in rows),
        }
        total_demand += demand
    if not math.isfinite(total_demand):
        raise ValueError("total demand is outside the supported numeric range")

    for info in per_dir.values():
        info["share_pct"] = 100.0 * info["total_demand_veh_per_h"] / total_demand if total_demand else 0.0

    we = per_dir.get(0, {}).get("total_demand_veh_per_h", 0.0)
    ns = per_dir.get(1, {}).get("total_demand_veh_per_h", 0.0)
    ew = per_dir.get(2, {}).get("total_demand_veh_per_h", 0.0)
    sn = per_dir.get(3, {}).get("total_demand_veh_per_h", 0.0)
    we_count = per_dir.get(0, {}).get("count", 0)
    ns_count = per_dir.get(1, {}).get("count", 0)
    ew_count = per_dir.get(2, {}).get("count", 0)
    sn_count = per_dir.get(3, {}).get("count", 0)
    positive = [value for value in (we, ew, ns, sn) if value > 0]
    ratios = {
        "demand_WE_over_EW": safe_ratio(we, ew),
        "demand_NS_over_SN": safe_ratio(ns, sn),
        "demand_EWaxis_over_NSaxis": safe_ratio(we + ew, ns + sn),
        "demand_max_over_min": safe_ratio(max(positive), min(positive)) if len(positive) >= 2 else None,
        "count_WE_over_EW": safe_ratio(we_count, ew_count),
        "count_NS_over_SN": safe_ratio(ns_count, sn_count),
        "count_EWaxis_over_NSaxis": safe_ratio(we_count + ew_count, ns_count + sn_count),
    }

    interval_facts: dict[str, str] = {}
    for interval in sorted({round(row["interval_s"], 6) for row in detail}):
        label = f"{interval:g}s"
        interval_facts[label] = (
            fmt_factorial(int(round(interval)))
            if interval.is_integer()
            else "non-integer - skipped"
        )

    demand_facts = {}
    for direction, info in per_dir.items():
        rounded_demand = int(round(info["total_demand_veh_per_h"]))
        demand_facts[DIR_SHORT[direction]] = {
            "veh_per_h": info["total_demand_veh_per_h"],
            "log10_factorial": log10_factorial(rounded_demand),
        }

    return {
        "total_flows": total_count,
        "total_demand_veh_per_h": total_demand,
        "per_direction": per_dir,
        "ratios": ratios,
        "factorials": {
            "n_flows": total_count,
            "n_flows_factorial": fmt_factorial(total_count),
            "per_direction_counts": {
                DIR_SHORT[direction]: {
                    "count": info["count"],
                    "factorial": fmt_factorial(info["count"]),
                }
                for direction, info in per_dir.items()
            },
            "interval_factorials": interval_facts,
            "demand_log10_factorials": demand_facts,
        },
        "flows": detail,
    }


def print_report(report: dict, top: int) -> None:
    bar = "=" * 78
    print(bar)
    print(f" FLOW ANALYSIS - {report['total_flows']} flows | total demand ~= "
          f"{report['total_demand_veh_per_h']:.1f} veh/h")
    print(bar)
    print("\n PER-DIRECTION")
    print("-" * 78)
    print(f"  {'dir':<6}{'name':<16}{'flows':>7}{'demand':>14}{'share':>9}{'mean int':>11}")
    for direction in sorted(report["per_direction"]):
        info = report["per_direction"][direction]
        print(f"  {info['short']:<6}{info['name']:<16}{info['count']:>7}"
              f"{info['total_demand_veh_per_h']:>11.1f}/h{info['share_pct']:>8.1f}%"
              f"{info['mean_interval_s']:>10.3f}s")

    print("\n RATIOS")
    print("-" * 78)
    for key, value in report["ratios"].items():
        print(f"  {key:<32} {value:>10.4f}" if value is not None
              else f"  {key:<32} n/a (division by zero)")

    print("\n FACTORIALS")
    print("-" * 78)
    factorials = report["factorials"]
    print(f"  total flows          {factorials['n_flows_factorial']}")
    for short, info in factorials["per_direction_counts"].items():
        print(f"  per-direction {short:<5}    {info['factorial']}")
    for interval, text in factorials["interval_factorials"].items():
        print(f"  interval {interval:<8}     {text}")
    print()
    for short, info in factorials["demand_log10_factorials"].items():
        print(f"  {short} demand {info['veh_per_h']:>8.1f} veh/h -> "
              f"log10(n!) ~= {info['log10_factorial']:.3f}")
    print("\n  note: factorials of veh/h are combinatorially meaningful "
          "(orderings of arrivals),\n        not a quantity the trainer uses - presented for completeness.")

    top = min(max(0, top), len(report["flows"]))
    if top:
        rows = sorted(report["flows"], key=lambda row: -row["demand_veh_per_h"])[:top]
        print(f"\n TOP-{top} FLOWS (highest demand)")
        print("-" * 78)
        print(f"  {'#':>3}  {'dir':<6}{'segments':>9}{'interval':>10}{'demand':>12}")
        for row in rows:
            print(f"  {row['flow_index']:>3}  {row['direction_short']:<6}"
                  f"{row['n_segments']:>9}{row['interval_s']:>9.3f}s"
                  f"{row['demand_veh_per_h']:>10.1f}/h")
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("flow_file", help="path to a flow JSON file containing a list of flow objects")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON instead of a table")
    parser.add_argument("--top", type=int, default=5,
                        help="print the top-N highest-demand flows (default 5)")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not os.path.isfile(args.flow_file):
        print(f"[ake] file not found: {args.flow_file}", file=sys.stderr)
        return 1
    try:
        with open(args.flow_file, encoding="utf-8") as source:
            flows = json.load(source)
    except json.JSONDecodeError as exc:
        print(f"[ake] invalid JSON in {args.flow_file}: {exc.msg} "
              f"(line {exc.lineno}, column {exc.colno})", file=sys.stderr)
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"[ake] could not read {args.flow_file}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(flows, list) or not flows:
        print(f"[ake] expected a non-empty JSON list in {args.flow_file}", file=sys.stderr)
        return 1
    try:
        report = build_report(flows)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        print(f"[ake] invalid flow data: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(report, indent=2, allow_nan=False))
    else:
        print_report(report, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
