#!/usr/bin/env python3
"""
case-1.py - ratios & factorials for a flow JSON consumed by the DQN trainer.

Loads a flow_*.json (list of {route, interval, vehicle, ...} dicts), groups
flows by direction suffix (0=WE, 1=NS, 2=EW, 3=SN), and prints:

  RATIOS
    * Per-direction demand (veh/h), share %, and interval statistics
    * EW-axis and NS-axis total demand
    * Pairwise demand ratios     (WE:EW, NS:SN, EW-axis:NS-axis, max:min)
    * Pairwise flow-count ratios (n_we:n_ew, n_ns:n_sn, axis ratios)

  FACTORIALS
    * Exact factorials of small counts  (n_flows!, per-direction n!)
    * Factorials of integer intervals   (2.0 s -> 2! = 2)
    * log10(n!) for per-direction demand - avoids 4-digit-exponent overflow

  DETAIL
    * Top-N flows by demand, with route length, direction, interval

Usage
-----
    python case-1.py flow_3_4.json
    python case-1.py flow_3_4.json --json        # machine-readable
    python case-1.py flow_3_4.json --top 10      # top-10 by demand
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from typing import Any

DIR_NAMES = {0: "WE (east)", 1: "NS (south)", 2: "EW (west)", 3: "SN (north)"}
DIR_SHORT = {0: "WE", 1: "NS", 2: "EW", 3: "SN"}


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_road(road_id: str) -> tuple[int, int, int]:
    """road_{x}_{y}_{d} -> (x, y, d)."""
    if not isinstance(road_id, str):
        raise ValueError("route entries must be road IDs")
    p = road_id.split("_")
    if len(p) != 4 or p[0] != "road":
        raise ValueError(f"invalid road ID: {road_id!r}")
    try:
        x, y, d = (int(value) for value in p[1:])
    except ValueError as exc:
        raise ValueError(f"invalid road ID: {road_id!r}") from exc
    if d not in DIR_NAMES:
        raise ValueError(f"unsupported direction {d} in road ID {road_id!r}")
    return x, y, d


def direction_of(flow: dict[str, Any]) -> int:
    route = flow.get("route")
    if not isinstance(route, list) or not route:
        raise ValueError("route must be a non-empty list")
    first = parse_road(route[0])
    for road_id in route[1:]:            # don't re-parse route[0]
        parse_road(road_id)
    return first[2]


def interval_of(flow: dict[str, Any]) -> float:
    """Interval may be at top level or inside a SUMO-style .vehicle block."""
    if "interval" in flow:
        value = flow["interval"]
    else:
        veh = flow.get("vehicle", {})
        if veh is None:
            veh = {}
        elif not isinstance(veh, dict):
            raise ValueError("vehicle must be an object")
        value = veh["interval"] if "interval" in veh else 1.0

    if isinstance(value, bool):
        raise ValueError("interval must be a finite positive number")
    try:
        interval = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError("interval must be a finite positive number") from exc
    if not math.isfinite(interval) or interval <= 0:
        raise ValueError("interval must be a finite positive number")
    return interval


def demand_per_hour(interval: float) -> float:
    demand = 3600.0 / interval
    if not math.isfinite(demand):
        raise ValueError("interval produces a demand outside the supported range")
    return demand


def log10_factorial(n: int) -> float:
    """log10(n!) via lgamma - safe for any n that fits in a Python int."""
    if n < 0:
        return float("nan")
    try:
        return math.lgamma(n + 1) / math.log(10)
    except (OverflowError, ValueError):
        # Stirling's approximation also handles values too large for lgamma.
        if n == 0:
            return 0.0
        ln10 = math.log(10)
        return (
            n * (math.log(n) - 1.0)
            + 0.5 * math.log(2.0 * math.pi * n)
            + 1.0 / (12.0 * n)
        ) / ln10


def fmt_factorial(n: int) -> str:
    """Exact for n <= 20, log10 form otherwise."""
    if n < 0:
        return "n/a"
    if n <= 20:
        return f"{n}! = {math.factorial(n):,}"
    return f"{n}! ~= 10^{log10_factorial(n):.3f}"


def safe_ratio(a: int | float, b: int | float) -> float | None:
    if not b or not math.isfinite(a) or not math.isfinite(b):
        return None
    return a / b


# --------------------------------------------------------------------------- #
# core report
# --------------------------------------------------------------------------- #
def build_report(flows: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(flows, list):
        raise ValueError("flows must be a list")

    # Per-flow rows
    detail: list[dict[str, Any]] = []
    for i, f in enumerate(flows, start=1):
        if not isinstance(f, dict):
            raise ValueError(f"flow {i} must be an object")
        try:
            d = direction_of(f)
            iv = interval_of(f)
            demand = demand_per_hour(iv)
        except ValueError as exc:
            raise ValueError(f"flow {i}: {exc}") from exc
        detail.append({
            "flow_index":        i,
            "direction":         d,
            "direction_short":   DIR_SHORT[d],
            "n_segments":        len(f["route"]),
            "interval_s":        iv,
            "demand_veh_per_h":  demand,
        })

    # Per-direction aggregate
    by_dir: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for row in detail:
        by_dir[row["direction"]].append(row)

    per_dir: dict[int, dict[str, Any]] = {}
    total_count = 0
    total_demand = 0.0
    for d in sorted(by_dir):
        rows = by_dir[d]
        cnt = len(rows)
        total_veh = math.fsum(r["demand_veh_per_h"] for r in rows)
        avg_iv = math.fsum(r["interval_s"] for r in rows) / cnt
        per_dir[d] = {
            "name":                   DIR_NAMES[d],
            "short":                  DIR_SHORT[d],
            "count":                  cnt,
            "total_demand_veh_per_h": total_veh,
            "mean_interval_s":        avg_iv,
            "min_interval_s":         min(r["interval_s"] for r in rows),
            "max_interval_s":         max(r["interval_s"] for r in rows),
        }
        total_count += cnt
        total_demand += total_veh

    for d in per_dir:
        per_dir[d]["share_pct"] = (
            100.0 * per_dir[d]["total_demand_veh_per_h"] / total_demand
            if total_demand else 0.0
        )

    # Convenience accessors
    def dv(d: int) -> float:
        return per_dir.get(d, {}).get("total_demand_veh_per_h", 0.0)

    def dc(d: int) -> int:
        return per_dir.get(d, {}).get("count", 0)

    we, ew, ns, sn = dv(0), dv(2), dv(1), dv(3)
    we_c, ew_c, ns_c, sn_c = dc(0), dc(2), dc(1), dc(3)
    ew_axis_total = math.fsum((we, ew))
    ns_axis_total = math.fsum((ns, sn))

    positive = [v for v in (we, ew, ns, sn) if v > 0]
    ratios = {
        "demand_WE_over_EW":         safe_ratio(we, ew),
        "demand_NS_over_SN":         safe_ratio(ns, sn),
        "demand_EWaxis_over_NSaxis": safe_ratio(ew_axis_total, ns_axis_total),
        "demand_max_over_min":       (safe_ratio(max(positive), min(positive))
                                      if len(positive) >= 2 else None),
        "count_WE_over_EW":          safe_ratio(we_c, ew_c),
        "count_NS_over_SN":          safe_ratio(ns_c, sn_c),
        "count_EWaxis_over_NSaxis":  safe_ratio(we_c + ew_c, ns_c + sn_c),
    }

    # Factorials
    intervals = sorted(set(round(r["interval_s"], 6) for r in detail))
    interval_facts: dict[str, str] = {}
    for iv in intervals:
        if iv > 0 and abs(iv - round(iv)) < 1e-9:
            interval_facts[f"{iv:g}s"] = fmt_factorial(int(round(iv)))
        else:
            interval_facts[f"{iv:g}s"] = "non-integer - skipped"

    demand_facts: dict[str, dict[str, Any]] = {}
    for d in per_dir:
        total = per_dir[d]["total_demand_veh_per_h"]
        n = int(round(total))
        demand_facts[DIR_SHORT[d]] = {
            "veh_per_h":       total,
            "log10_factorial": log10_factorial(n),
        }

    return {
        "total_flows":            total_count,
        "total_demand_veh_per_h": total_demand,
        "per_direction":          per_dir,
        "axes": {
            "EW_total_veh_per_h": ew_axis_total,
            "NS_total_veh_per_h": ns_axis_total,
        },
        "ratios":                 ratios,
        "factorials": {
            "n_flows":                 total_count,
            "n_flows_factorial":       fmt_factorial(total_count),
            "per_direction_counts": {
                DIR_SHORT[d]: {
                    "count":     per_dir[d]["count"],
                    "factorial": fmt_factorial(per_dir[d]["count"]),
                } for d in per_dir
            },
            "interval_factorials":     interval_facts,
            "demand_log10_factorials": demand_facts,
        },
        "flows":                  detail,
    }


# --------------------------------------------------------------------------- #
# pretty printer
# --------------------------------------------------------------------------- #
def print_report(rep: dict[str, Any], top: int) -> None:
    bar = "=" * 78
    print(bar)
    print(f" FLOW ANALYSIS - {rep['total_flows']} flows | "
          f"total demand ~= {rep['total_demand_veh_per_h']:.1f} veh/h")
    print(bar)

    # per-direction
    print("\n PER-DIRECTION")
    print("-" * 78)
    print(f"  {'dir':<6}{'name':<16}{'flows':>7}{'demand':>14}"
          f"{'share':>9}{'min int':>10}{'max int':>10}")
    for d in sorted(rep["per_direction"]):
        info = rep["per_direction"][d]
        print(f"  {info['short']:<6}{info['name']:<16}"
              f"{info['count']:>7}"
              f"{info['total_demand_veh_per_h']:>11.1f}/h"
              f"{info['share_pct']:>8.1f}%"
              f"{info['min_interval_s']:>9.2f}s"
              f"{info['max_interval_s']:>9.2f}s")

    # axes
    print("\n AXIS TOTALS")
    print("-" * 78)
    ax = rep["axes"]
    print(f"  EW-axis (WE+EW)     {ax['EW_total_veh_per_h']:>11.1f} veh/h")
    print(f"  NS-axis (NS+SN)     {ax['NS_total_veh_per_h']:>11.1f} veh/h")

    # ratios
    print("\n RATIOS")
    print("-" * 78)
    for key, val in rep["ratios"].items():
        if val is None:
            print(f"  {key:<32} n/a (division by zero)")
        else:
            print(f"  {key:<32} {val:>10.4f}")

    # factorials
    print("\n FACTORIALS")
    print("-" * 78)
    fac = rep["factorials"]
    print(f"  total flows          {fac['n_flows_factorial']}")
    for short, info in fac["per_direction_counts"].items():
        print(f"  per-direction {short:<5}    {info['factorial']}")
    for iv, txt in fac["interval_factorials"].items():
        print(f"  interval {iv:<8}     {txt}")
    print()
    for short, info in fac["demand_log10_factorials"].items():
        print(f"  {short} demand {info['veh_per_h']:>8.1f} veh/h -> "
              f"log10(n!) ~= {info['log10_factorial']:.3f}")
    print("\n  note: factorials of veh/h are combinatorially meaningful "
          "(orderings of arrivals),\n"
          "        not a quantity the trainer uses - presented for completeness.")

    # top flows
    top = max(0, min(top, len(rep["flows"])))
    if top:
        rows = sorted(rep["flows"], key=lambda r: -r["demand_veh_per_h"])[:top]
        print(f"\n TOP-{top} FLOWS (highest demand)")
        print("-" * 78)
        print(f"  {'#':>3}  {'dir':<6}{'segments':>9}{'interval':>10}{'demand':>12}")
        for r in rows:
            print(f"  {r['flow_index']:>3}  {r['direction_short']:<6}"
                  f"{r['n_segments']:>9}{r['interval_s']:>9.3f}s"
                  f"{r['demand_veh_per_h']:>10.1f}/h")
    print()


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("flow_file",
                   help="path to a flow_*.json (list of {route, interval} dicts)")
    p.add_argument("--json", action="store_true",
                   help="emit machine-readable JSON instead of a table")
    p.add_argument("--top", type=int, default=5,
                   help="print the top-N highest-demand flows (default 5)")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if not os.path.isfile(args.flow_file):
        print(f"[case-1] file not found: {args.flow_file}", file=sys.stderr)
        return 1

    try:
        with open(args.flow_file, encoding="utf-8") as f:
            flows = json.load(f)
    except json.JSONDecodeError as exc:
        print(
            f"[case-1] invalid JSON in {args.flow_file}: "
            f"{exc.msg} (line {exc.lineno}, column {exc.colno})",
            file=sys.stderr,
        )
        return 1
    except (OSError, UnicodeDecodeError) as exc:
        print(f"[case-1] could not read {args.flow_file}: {exc}", file=sys.stderr)
        return 1

    if not isinstance(flows, list) or not flows:
        print(f"[case-1] expected a non-empty JSON list in {args.flow_file}",
              file=sys.stderr)
        return 1

    try:
        rep = build_report(flows)
    except (KeyError, TypeError, ValueError, OverflowError) as e:
        print(f"[case-1] malformed flow entry: {e}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(rep, indent=2))
    else:
        print_report(rep, args.top)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())