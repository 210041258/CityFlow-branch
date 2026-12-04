
#!/usr/bin/env python3
"""
CityFlow simulation runner.

Runs a configurable number of simulation steps against a CityFlow road-network
and flow file, collecting per-step metrics to CSV and a summary JSON.

Usage
-----
    python run_sim.py                              # smoke test: 500 steps
    python run_sim.py --steps 3600 --threads 4
    python run_sim.py --config data/config_engine.json --no-replay
    python run_sim.py --roadnet atlanta_out.json --flow atlanta_flow.json \\
                      --results results/atlanta/

Outputs
-------
    <results>/metrics.csv    per-step vehicle count, speed, waiting totals
    <results>/summary.json   aggregate summary
    <roadnetLogFile>         replay roadnet (only if --save-replay)
    <replayLogFile>          replay log     (only if --save-replay)

Notes
-----
*   `roadnetFile` and `flowFile` are resolved against the config's `dir` key.
    `roadnetLogFile` / `replayLogFile` are used *verbatim* by CityFlow
    (relative to CWD), so their parent directories are created explicitly
    below — otherwise CityFlow fails silently.
*   For reproducible runs, prefer `--threads 1` together with `--seed`.
*   `saveReplay=True` writes files that can be hundreds of MB on large nets.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cityflow

log = logging.getLogger("cityflow-runner")


DEFAULT_CONFIG: Dict[str, Any] = {
    "interval": 1.0,
    "warning": True,
    "seed": 0,
    "dir": "data/",
    "roadnetFile": "atlanta_out.json",
    "flowFile": "atlanta_flow.json",
    "rlTrafficLight": False,
    "laneChange": False,
    "saveReplay": True,
    "roadnetLogFile": "frontend/test_atlanta.json",
    "replayLogFile": "frontend/atlanta_replay.txt",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run a CityFlow simulation and collect metrics.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--config", type=Path, default=None,
                   help="Base config JSON to load before CLI overrides.")
    p.add_argument("--roadnet", default=None, help="Override roadnetFile.")
    p.add_argument("--flow", default=None, help="Override flowFile.")
    p.add_argument("--data-dir", type=Path, default=None,
                   help="Override the config's `dir` key (input directory).")
    p.add_argument("--steps", type=int, default=500,
                   help="Number of simulation steps to run.")
    p.add_argument("--threads", type=int, default=1,
                   help="CityFlow thread count (1 = deterministic).")
    p.add_argument("--seed", type=int, default=None,
                   help="Override config seed.")
    p.add_argument("--results", type=Path, default=Path("results"),
                   help="Directory for metrics.csv / summary.json.")
    p.add_argument("--config-out", type=Path, default=Path("data/config_engine.json"),
                   help="Where to write the generated config JSON.")

    replay = p.add_mutually_exclusive_group()
    replay.add_argument("--save-replay", dest="save_replay",
                        action="store_true", default=None)
    replay.add_argument("--no-replay", dest="save_replay",
                        action="store_false")

    p.add_argument("--collect-every", type=int, default=1,
                   help="Record a metrics row every N steps (0 = never).")
    p.add_argument("--log-level", default="INFO",
                   choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args()

def build_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = dict(DEFAULT_CONFIG)

    if args.config is not None:
        with open(args.config) as fh:
            cfg.update(json.load(fh))

    if args.roadnet is not None:    cfg["roadnetFile"] = args.roadnet
    if args.flow    is not None:    cfg["flowFile"]    = args.flow
    if args.data_dir is not None:   cfg["dir"]         = str(args.data_dir) + os.sep
    if args.seed    is not None:    cfg["seed"]        = args.seed
    if args.save_replay is not None: cfg["saveReplay"] = args.save_replay

    return cfg


def validate_paths(cfg: Dict[str, Any], base: Path = Path(".")) -> None:
    """Fail loudly before CityFlow does."""
    data_dir = base / cfg["dir"]

    for key in ("roadnetFile", "flowFile"):
        p = data_dir / cfg[key]
        if not p.is_file():
            raise FileNotFoundError(f"{key} not found: {p}")

    if cfg.get("saveReplay"):
        for key in ("roadnetLogFile", "replayLogFile"):
            # CityFlow uses these paths verbatim (relative to CWD).
            p = Path(cfg[key])
            if not p.is_absolute():
                p = base / p
            p.parent.mkdir(parents=True, exist_ok=True)
            log.debug("Ensured output dir: %s", p.parent)


def write_config(cfg: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as fh:
        json.dump(cfg, fh, indent=4)
    log.info("Wrote config -> %s", path)

class MetricsCollector:
    """Stream per-step metrics to CSV; also keep them in memory for summary."""

    FIELDS = ("step", "sim_time", "vehicles", "avg_speed",
              "total_speed", "waiting_lanes", "total_waiting")

    def __init__(self, out_csv: Path):
        out_csv.parent.mkdir(parents=True, exist_ok=True)
        self.out_csv = out_csv
        self._fh = open(out_csv, "w", newline="", buffering=1)  # line-buffered
        self._writer = csv.DictWriter(self._fh, fieldnames=self.FIELDS)
        self._writer.writeheader()
        self.rows: List[Dict[str, Any]] = []

    def record(self, step: int, engine: cityflow.Engine) -> Dict[str, Any]:
        speeds    = engine.get_vehicle_speed()
        wait_map  = engine.get_lane_waiting_vehicle_count()  # cache once
        row = {
            "step":          step,
            "sim_time":      engine.get_current_time(),
            "vehicles":      engine.get_vehicle_count(),
            "avg_speed":     round(sum(speeds) / len(speeds), 4) if speeds else 0.0,
            "total_speed":   round(sum(speeds), 4),
            "waiting_lanes": sum(1 for v in wait_map.values() if v),
            "total_waiting": sum(wait_map.values()),
        }
        self._writer.writerow(row)
        self.rows.append(row)
        return row

    def close(self) -> None:
        self._fh.close()

    def summary(self) -> Dict[str, Any]:
        if not self.rows:
            return {"steps": 0}
        n = len(self.rows)
        last = self.rows[-1]
        return {
            "steps":            n,
            "sim_time":         last["sim_time"],
            "final_vehicles":   last["vehicles"],
            "peak_vehicles":    max(r["vehicles"] for r in self.rows),
            "peak_total_speed": max(r["total_speed"] for r in self.rows),
            "avg_vehicles":     round(sum(r["vehicles"] for r in self.rows) / n, 2),
        }


def run(cfg_path: Path, steps: int, threads: int,
        collect_every: int, results_dir: Path) -> Dict[str, Any]:
    log.info("Loading engine from %s", cfg_path)
    engine = cityflow.Engine(str(cfg_path), thread_num=threads)

    metrics = MetricsCollector(results_dir / "metrics.csv")
    log_progress_every = max(1, steps // 20)

    t0 = time.perf_counter()
    try:
        for t in range(steps):
            if collect_every > 0 and (t % collect_every == 0):
                metrics.record(t, engine)

            if t % log_progress_every == 0:
                log.info("step %d/%d  sim_time=%.1fs  vehicles=%d",
                         t, steps, engine.get_current_time(),
                         engine.get_vehicle_count())

            engine.next_step()
    finally:
        metrics.close()

    elapsed = time.perf_counter() - t0

    summary: Dict[str, Any] = metrics.summary()
    summary.update({
        "avg_travel_time":   round(engine.get_average_travel_time(), 3),
        "wall_seconds":      round(elapsed, 3),
        "steps_per_second":  round(steps / elapsed, 2) if elapsed else 0.0,
    })

    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    log.info("Wrote summary -> %s", results_dir / "summary.json")

    return summary



def main(argv: Optional[List[str]] = None) -> int:
    args = parse_args()
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s  %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    try:
        cfg = build_config(args)
        validate_paths(cfg)
        write_config(cfg, args.config_out)

        summary = run(
            cfg_path=args.config_out,
            steps=args.steps,
            threads=args.threads,
            collect_every=args.collect_every,
            results_dir=args.results,
        )
    except (FileNotFoundError, RuntimeError) as e:
        log.error("%s", e)
        return 1

    log.info("Done. Summary: %s", json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
