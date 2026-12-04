
from __future__ import annotations
import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

from typing import Any, Dict, List, Optional, Sequence, Tuple


from generate_json_from_grid import gridToRoadnet


log = logging.getLogger("gen-grid")



DEFAULT_L  = 302.2328
DEFAULT_K  = 0.0143
DEFAULT_X0 = 101.5374


def logistic(x: float, L: float = DEFAULT_L, k: float = DEFAULT_K,
             x0: float = DEFAULT_X0) -> float:
    """Logistic response curve with overflow-safe saturation."""
    z = -k * (x - x0)
    if z > 700:  
        return 0.0
    if z < -700:
        return float(L)
    return float(L / (1.0 + math.exp(z)))

def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Generate a grid roadnet + flow from a logistic model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("x", type=float,
                   help="Traffic-intensity parameter fed to the logistic model.")

    p.add_argument("--turn", action="store_true",
                   help="Add zig-zag turning routes (8 extra routes).")
    p.add_argument("--tlPlan", action="store_true",
                   help="Emit a traffic-light plan in the roadnet.")
    p.add_argument("--dir", "-o", "--out-dir", dest="dir", default=".",
                   help="Output directory (created if missing).")
    p.add_argument("--rows", type=int, default=None,
                   help="Grid rows (default: derived from logistic output).")
    p.add_argument("--cols", type=int, default=None,
                   help="Grid columns (default: derived from logistic output).")

    # Logistic-parameter overrides (rarely needed; useful for debugging).
    p.add_argument("--L",  type=float, default=DEFAULT_L,
                   help="Logistic saturation value.")
    p.add_argument("--k",  type=float, default=DEFAULT_K,
                   help="Logistic steepness.")
    p.add_argument("--x0", type=float, default=DEFAULT_X0,
                   help="Logistic midpoint.")

    p.add_argument("--quiet", "-q", action="store_true",
                   help="Suppress progress output.")
    p.add_argument("--verbose", "-v", action="store_true",
                   help="Show debug-level output.")
    return p.parse_args(argv)



MOVE = [(1, 0), (0, 1), (-1, 0), (0, -1)]


def _straight_route(start: Tuple[int, int], direction: int,
                    steps: int) -> List[str]:
    x, y = start
    dx, dy = MOVE[direction]
    return [f"road_{x + i * dx}_{y + i * dy}_{direction}"
            for i in range(steps)]


def _zigzag_route(start: Tuple[int, int],
                  d1: int, d2: int,
                  rowNum: int, colNum: int) -> List[str]:
    """Alternating d1/d2 route until the next step would leave the grid.

    Grid node coordinates range x ∈ [0, colNum+1], y ∈ [0, rowNum+1].
    """
    x, y = start
    dirs = (d1, d2)
    cur = 0
    route: List[str] = []
    while True:
        d = dirs[cur]
        dx, dy = MOVE[d]
        nx, ny = x + dx, y + dy
        if not (0 <= nx <= colNum + 1 and 0 <= ny <= rowNum + 1):
            break
        route.append(f"road_{x}_{y}_{d}")
        x, y = nx, ny
        cur = 1 - cur
        if len(route) > 10_000:
            raise RuntimeError("runaway zigzag route — check MOVE table")
    return route


def generate_route(rowNum: int, colNum: int, turn: bool = False) -> List[List[str]]:
    """Return straight-through (and optionally zig-zag) routes."""
    routes: List[List[str]] = []

    for i in range(1, rowNum + 1):
        routes.append(_straight_route((0,           i), 0, colNum + 1))
        routes.append(_straight_route((colNum + 1,  i), 2, colNum + 1))
    for i in range(1, colNum + 1):
        routes.append(_straight_route((i, 0),           1, rowNum + 1))
        routes.append(_straight_route((i, rowNum + 1),  3, rowNum + 1))

    if turn:
        specs = [
            ((1, 0),                1, 0),
            ((0, 1),                0, 1),
            ((colNum + 1, rowNum),  2, 3),
            ((colNum, rowNum + 1),  3, 2),
            ((0, rowNum),           0, 3),
            ((1, rowNum + 1),       3, 0),
            ((colNum + 1, 1),       2, 1),
            ((colNum, 0),           1, 2),
        ]
        for start, d1, d2 in specs:
            routes.append(_zigzag_route(start, d1, d2, rowNum, colNum))

    return routes


#  Logistic → grid parameters

def derive_parameters(y: float,
                      rows_override: Optional[int] = None,
                      cols_override: Optional[int] = None) -> Dict[str, Any]:
    rowNum = max(2, int(y // 10))
    colNum = max(2, int(y // 10))
    if rows_override is not None:
        rowNum = max(1, rows_override)
    if cols_override is not None:
        colNum = max(1, cols_override)

    numStraight = min(5, max(1, int(y // 100)))
    numLeft     = max(1, numStraight // 2)
    numRight    = max(1, numStraight // 2)

    laneMaxSpeed = max(5.0, 25.0 - y / 20.0)

    # 500 / y ≈ (original 10 / (y/50)).
    if y <= 1e-6:
        interval = 3600.0
    else:
        interval = max(0.5, 500.0 / y)

    return {
        "rowNum":           rowNum,
        "colNum":           colNum,
        "numLeftLanes":     numLeft,
        "numStraightLanes": numStraight,
        "numRightLanes":    numRight,
        "laneMaxSpeed":     laneMaxSpeed,
        "interval":         interval,
    }



def _write_json_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        with open(tmp, "w") as fh:
            json.dump(obj, fh, indent=2)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    log.debug("Wrote %s (%d bytes)", path, path.stat().st_size)



def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    logging.basicConfig(
        level=(logging.DEBUG   if args.verbose else
               logging.WARNING if args.quiet   else
               logging.INFO),
        format="%(message)s",
    )

    if not math.isfinite(args.x):
        log.error("x must be finite; got %r", args.x)
        return 2

    y = logistic(args.x, L=args.L, k=args.k, x0=args.x0)
    params = derive_parameters(y, args.rows, args.cols)

    log.info(
        "Logistic Traffic Model -> x=%.4f, y=%.4f, grid=%dx%d, "
        "lanes(L/S/R)=%d/%d/%d, speed=%.2f, interval=%.3f",
        args.x, y,
        params["rowNum"], params["colNum"],
        params["numLeftLanes"], params["numStraightLanes"],
        params["numRightLanes"], params["laneMaxSpeed"], params["interval"],
    )

    out_dir = Path(args.dir)
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        log.error("cannot create output directory %s: %s", out_dir, e)
        return 1

 
    grid = {
        "rowNumber":          params["rowNum"],
        "columnNumber":       params["colNum"],
        "rowDistances":       [300] * (params["colNum"] - 1),
        "columnDistances":    [300] * (params["rowNum"] - 1),
        "outRowDistance":     300,
        "outColumnDistance":  300,
        "intersectionWidths": [[30] * params["colNum"]
                               for _ in range(params["rowNum"])],
        "numLeftLanes":       params["numLeftLanes"],
        "numStraightLanes":   params["numStraightLanes"],
        "numRightLanes":      params["numRightLanes"],
        "laneMaxSpeed":       params["laneMaxSpeed"],
        "tlPlan":             args.tlPlan,
    }

    suffix        = "_turn" if args.turn else ""
    roadnet_file  = out_dir / f"roadnet_{params['rowNum']}_{params['colNum']}{suffix}.json"
    flow_file     = out_dir / f"flow_{params['rowNum']}_{params['colNum']}{suffix}.json"

    try:
        roadnet = gridToRoadnet(**grid)
    except Exception as e:                                   
        log.error("gridToRoadnet failed: %s", e)
        return 1
    _write_json_atomic(roadnet_file, roadnet)

    vehicle_template = {
        "length":       5.0,
        "width":        2.0,
        "maxPosAcc":    2.0,
        "maxNegAcc":    4.5,
        "usualPosAcc":  2.0,
        "usualNegAcc":  4.5,
        "minGap":       2.5,
        "maxSpeed":     params["laneMaxSpeed"],
        "headwayTime":  1.5,
    }

    routes = generate_route(params["rowNum"], params["colNum"], args.turn)
    if not routes:
        log.warning("no routes generated — the flow file will be empty")

    flow = [{
        "vehicle":   vehicle_template,
        "route":     route,
        "interval":  params["interval"],
        "startTime": 0,
        "endTime":   -1,     
    } for route in routes]
    _write_json_atomic(flow_file, flow)

    log.info("Generated: %s & %s", roadnet_file, flow_file)
    return 0


if __name__ == "__main__":
    sys.exit(main())
