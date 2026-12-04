import argparse
import json
import os
import random
import sys

from generate_json_from_grid import gridToRoadnet


# RNG FACTORIZATION
# A reproducible 64-bit
# streams (interval / starttime / vehicle / route) using splitmix64.

_MASK64 = 0xFFFFFFFFFFFFFFFF


def _splitmix64(state):
    """Advance a splitmix64 counter; return (next_state, 64-bit output)."""
    state = (state + 0x9E3779B97F4A7C15) & _MASK64
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK64
    z = z ^ (z >> 31)
    return state, z


_SEED_STREAMS = ("interval", "starttime", "vehicle", "route")


def build_seed_config(master_seed):
    """Derive independent per-stream seeds from one master seed."""
    state = int(master_seed) & _MASK64
    cfg = {"master": int(master_seed)}
    for name in _SEED_STREAMS:
        state, out = _splitmix64(state)
        cfg[name] = out
    return cfg


def format_seed_config(cfg):
    lines = ["seed config (derived via splitmix64):"]
    for k, v in cfg.items():
        lines.append("  %-10s: %d" % (k, v))
    return "\n".join(lines)


# Vehicle properties that may be varied per route.  maxSpeed and
# headwayTime are intentionally left fixed: maxSpeed is tied to the lane
# speed policy, headwayTime to the car-following model.
_VEH_VARY_KEYS = ("length", "width", "maxPosAcc", "maxNegAcc",
                  "usualPosAcc", "usualNegAcc", "minGap")


class ScenarioRNG:
    """Factorized RNG: independent per-stream generators derived from one
    master seed, so route timing, start staggering and vehicle diversity
    are decorrelated and the scenario is reproducible from --seed alone.
    """

    def __init__(self, master_seed):
        self.config = build_seed_config(master_seed)
        self.interval = random.Random(self.config["interval"])
        self.starttime = random.Random(self.config["starttime"])
        self.vehicle = random.Random(self.config["vehicle"])
        self.route = random.Random(self.config["route"])

    @staticmethod
    def _jitter(base, frac, rng):
        """base * (1 + frac * u), u uniform in [-1, 1].  No draw when frac==0."""
        if not frac:
            return base
        return base * (1.0 + frac * (rng.random() * 2.0 - 1.0))

    def interval_for(self, base_interval, jitter):
        return self._jitter(float(base_interval), jitter, self.interval)

    def start_for(self, stagger):
        """Uniform in [0, stagger]; 0 (int) when stagger == 0."""
        if not stagger:
            return 0
        return self.starttime.random() * float(stagger)

    def vehicle_for(self, base_template, variation):
        """Return an independent vehicle dict; vary kinematic params by
        ``variation`` (fraction).  No draw when variation == 0."""
        v = dict(base_template)
        if not variation:
            return v
        for key in _VEH_VARY_KEYS:
            if key in v:
                v[key] = self._jitter(v[key], variation, self.vehicle)
        return v


# ====================================================================== #
# CLI
# ====================================================================== #
def parse_args():
    parser = argparse.ArgumentParser(description="Generate a CityFlow grid scenario (roadnet + flow).")
    parser.add_argument("rowNum", type=int)
    parser.add_argument("colNum", type=int)
    parser.add_argument("--rowDistance", type=int, default=300)
    parser.add_argument("--columnDistance", type=int, default=300)
    parser.add_argument("--intersectionWidth", type=int, default=30)
    parser.add_argument("--numLeftLanes", type=int, default=1)
    parser.add_argument("--numStraightLanes", type=int, default=1)
    parser.add_argument("--numRightLanes", type=int, default=1)
    parser.add_argument("--laneMaxSpeed", type=float, default=16.67)
    parser.add_argument("--vehLen", type=float, default=5.0)
    parser.add_argument("--vehWidth", type=float, default=2.0)
    parser.add_argument("--vehMaxPosAcc", type=float, default=2.0)
    parser.add_argument("--vehMaxNegAcc", type=float, default=4.5)
    parser.add_argument("--vehUsualPosAcc", type=float, default=2.0)
    parser.add_argument("--vehUsualNegAcc", type=float, default=4.5)
    parser.add_argument("--vehMinGap", type=float, default=2.5)
    parser.add_argument("--vehMaxSpeed", type=float, default=16.67)
    parser.add_argument("--vehHeadwayTime", type=float, default=1.5)
    #scenario shape.
    parser.add_argument("--dir", type=str, default="./")
    parser.add_argument("--roadnetFile", type=str)
    parser.add_argument("--flowFile", type=str)
    parser.add_argument("--turn", action="store_true")
    parser.add_argument("--tlPlan", action="store_true")
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--channel-mode", dest="channel_mode", action="store_true",
                        help="encode roadLink movements as compact channels instead of per-lane laneLinks.")
    # RNG factorization + per-route variation (defaults preserve original output).
    parser.add_argument("--seed", type=int, default=42, help="Master RNG seed.")
    parser.add_argument("--interval-jitter", dest="interval_jitter", type=float, default=0.0,
                        help="Fractional per-route jitter around --interval (0 = none).")
    parser.add_argument("--stagger", type=float, default=0.0,
                        help="Spread route startTimes uniformly across [0, stagger] seconds (0 = all start at 0).")
    parser.add_argument("--veh-variation", dest="veh_variation", type=float, default=0.0,
                        help="Fractional per-route variation of vehicle kinematic params (0 = none).")
    parser.add_argument("--seed-info", dest="seed_info", action="store_true",
                        help="Print the derived seed config and exit (no files written).")
    parser.add_argument("--no-recap", dest="no_recap", action="store_true",
                        help="Suppress the generation recap.")
    return parser.parse_args()


# ROUTE TEMPLATE


def generate_route(rowNum, colNum, turn=False):
    routes = []
    move = [(1, 0), (0, 1), (-1, 0), (0, -1)]

    def get_straight_route(start, direction, step):
        x, y = start
        route = []
        for _ in range(step):
            route.append("road_%d_%d_%d" % (x, y, direction))
            x += move[direction][0]
            y += move[direction][1]
        return route

    for i in range(1, rowNum+1):
        routes.append(get_straight_route((0, i), 0, colNum+1))
        routes.append(get_straight_route((colNum+1, i), 2, colNum+1))
    for i in range(1, colNum+1):
        routes.append(get_straight_route((i, 0), 1, rowNum+1))
        routes.append(get_straight_route((i, rowNum+1), 3, rowNum+1))

    if turn:
        def get_turn_route(start, direction):
            if direction[0] % 2 == 0:
                step = min(rowNum*2, colNum*2+1)
            else:
                step = min(colNum*2, rowNum*2+1)
            x, y = start
            route = []
            cur = 0
            for _ in range(step):
                route.append("road_%d_%d_%d" % (x, y, direction[cur]))
                x += move[direction[cur]][0]
                y += move[direction[cur]][1]
                cur = 1 - cur
            return route

        routes.append(get_turn_route((1, 0), (1, 0)))
        routes.append(get_turn_route((0, 1), (0, 1)))
        routes.append(get_turn_route((colNum+1, rowNum), (2, 3)))
        routes.append(get_turn_route((colNum, rowNum+1), (3, 2)))
        routes.append(get_turn_route((0, rowNum), (0, 3)))
        routes.append(get_turn_route((1, rowNum+1), (3, 0)))
        routes.append(get_turn_route((colNum+1, 1), (2, 1)))
        routes.append(get_turn_route((colNum, 0), (1, 2)))

    return routes


def vehicle_base(args):
    """Base vehicle template (canonical key order)."""
    return {
        "length": args.vehLen,
        "width": args.vehWidth,
        "maxPosAcc": args.vehMaxPosAcc,
        "maxNegAcc": args.vehMaxNegAcc,
        "usualPosAcc": args.vehUsualPosAcc,
        "usualNegAcc": args.vehUsualNegAcc,
        "minGap": args.vehMinGap,
        "maxSpeed": args.vehMaxSpeed,
        "headwayTime": args.vehHeadwayTime,
    }


def build_flow_entry(route, base_template, args, rng):
    """Construct one self-contained flow entry.

    The vehicle dict is an independent copy (not a shared reference), and
    per-route interval / startTime / vehicle variation are drawn from the
    factorized RNG streams.  With jitter=stagger=variation=0 the entry is
    identical to the original generator's output.
    """
    return {
        "vehicle": rng.vehicle_for(base_template, args.veh_variation),
        "route": route,
        "interval": rng.interval_for(args.interval, args.interval_jitter),
        "startTime": rng.start_for(args.stagger),
        "endTime": -1,
    }


def build_flow(routes, base_template, args, rng):
    return [build_flow_entry(r, base_template, args, rng) for r in routes]


# ====================================================================== #
# RECAP
# ====================================================================== #
def print_recap(args, rng, routes, flow, roadnet_path, flow_path):
    straight = 2 * args.rowNum + 2 * args.colNum
    turn = len(routes) - straight
    sep = "=" * 70
    print(sep)
    print("GRID SCENARIO RECAP")
    print(sep)
    print("grid          : %d x %d  (rowDist=%d, colDist=%d, intWidth=%d)"
          % (args.rowNum, args.colNum, args.rowDistance,
             args.columnDistance, args.intersectionWidth))
    print("lanes (L/S/R) : %d/%d/%d  laneMaxSpeed=%.2f"
          % (args.numLeftLanes, args.numStraightLanes, args.numRightLanes,
             args.laneMaxSpeed))
    print("tlPlan        : %s   channelMode: %s"
          % (args.tlPlan, args.channel_mode))
    print("vehicle base  : len=%.2f wid=%.2f maxPosAcc=%.2f maxNegAcc=%.2f "
          "usualPosAcc=%.2f usualNegAcc=%.2f minGap=%.2f maxSpeed=%.2f "
          "headway=%.2f"
          % (args.vehLen, args.vehWidth, args.vehMaxPosAcc, args.vehMaxNegAcc,
             args.vehUsualPosAcc, args.vehUsualNegAcc, args.vehMinGap,
             args.vehMaxSpeed, args.vehHeadwayTime))
    print("routes        : %d total (%d straight, %d turn)"
          % (len(routes), straight, turn))
    print("flow entries  : %d   interval=%.3f (jitter=%.3f)   stagger=%.3f   "
          "veh-variation=%.3f"
          % (len(flow), args.interval, args.interval_jitter, args.stagger,
             args.veh_variation))
    print(format_seed_config(rng.config))
    rn_size = os.path.getsize(roadnet_path) if os.path.exists(roadnet_path) else -1
    fl_size = os.path.getsize(flow_path) if os.path.exists(flow_path) else -1
    print("roadnet file  : %s  (%d bytes)" % (roadnet_path, rn_size))
    print("flow file     : %s  (%d bytes)" % (flow_path, fl_size))
    print(sep)


# ====================================================================== #
# MAIN
# ====================================================================== #
def main():
    args = parse_args()

    # Pure-Python.
    rng = ScenarioRNG(args.seed)
    if args.seed_info:
        print(format_seed_config(rng.config))
        return 0

    suffix = ""
    if args.turn:
        suffix += "_turn"
    if args.channel_mode:
        suffix += "_channels"
    if args.roadnetFile is None:
        args.roadnetFile = "roadnet_%d_%d%s.json" % (args.rowNum, args.colNum, suffix)
    if args.flowFile is None:
        args.flowFile = "flow_%d_%d%s.json" % (args.rowNum, args.colNum, suffix)

    grid = {
        "rowNumber": args.rowNum,
        "columnNumber": args.colNum,
        "rowDistances": [args.rowDistance] * (args.colNum-1),
        "columnDistances": [args.columnDistance] * (args.rowNum-1),
        "outRowDistance": args.rowDistance,
        "outColumnDistance": args.columnDistance,
        "intersectionWidths": [[args.intersectionWidth] * args.colNum] * args.rowNum,
        "numLeftLanes": args.numLeftLanes,
        "numStraightLanes": args.numStraightLanes,
        "numRightLanes": args.numRightLanes,
        "laneMaxSpeed": args.laneMaxSpeed,
        "tlPlan": args.tlPlan,
        "channelMode": args.channel_mode,
    }

    roadnet_path = os.path.join(args.dir, args.roadnetFile)
    flow_path = os.path.join(args.dir, args.flowFile)

    json.dump(gridToRoadnet(**grid), open(roadnet_path, "w"), indent=2)

    base_template = vehicle_base(args)
    
    routes = generate_route(args.rowNum, args.colNum, args.turn)
    flow = build_flow(routes, base_template, args, rng)
    json.dump(flow, open(flow_path, "w"), indent=2)

    if not args.no_recap:
        
        print_recap(args, rng, routes, flow, roadnet_path, flow_path)
    return 0


if __name__ == '__main__':
    sys.exit(main())



