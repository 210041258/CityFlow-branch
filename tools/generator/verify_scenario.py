#!/usr/bin/env python3
"""Verify the route-template / recap / RNG-factorization improvements in
generate_grid_scenario.py.

Checks:
  1. py_compile
  2. DEFAULT mode is byte-identical to the original upload's roadnet+flow
     (jitter=stagger=variation=0 preserves the original output)
  3. RNG factorization: splitmix64 vector, build_seed_config determinism +
     decorrelation; ScenarioRNG streams are decorrelated
  4. reproducibility: same seed+variation -> identical flow; diff seed -> diff
  5. per-entry vehicle dicts are independent objects (no shared reference)
  6. variation / jitter / stagger stay within their stated bounds
  7. --seed-info prints the config and writes no files
  8. recap prints by default, suppressed by --no-recap
  9. --channel-mode produces a roadnet with channels
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DL = ROOT / "download"
UP = ROOT / "upload"
TMP = ROOT / "download" / "_scenario_verify_out"
if TMP.exists():
    shutil.rmtree(TMP)
TMP.mkdir()

failures = []


def check(label, cond):
    print(f"[{'PASS' if cond else 'FAIL'}] {label}")
    if not cond:
        failures.append(label)


def load(name, path):
    # ensure the module's sibling imports (e.g. generate_json_from_grid) resolve
    parent = str(Path(path).resolve().parent)
    if parent not in sys.path:
        sys.path.insert(0, parent)
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


scen = load("scenario", DL / "generate_grid_scenario.py")

# ---- 1. py_compile ----
r = subprocess.run([sys.executable, "-m", "py_compile", str(DL / "generate_grid_scenario.py")],
                   capture_output=True, text=True)
check("py_compile generate_grid_scenario.py", r.returncode == 0)

# ---- 2. default mode byte-identical to original upload ----
orig_dir = TMP / "orig"
new_dir = TMP / "new"
orig_dir.mkdir(); new_dir.mkdir()
# original (runs with upload/generate_json_from_grid.py on its sys.path)
ro = subprocess.run([sys.executable, str(UP / "generate_grid_scenario.py"),
                     "3", "3", "--dir", str(orig_dir)],
                    capture_output=True, text=True, cwd=str(UP))
rn = subprocess.run([sys.executable, str(DL / "generate_grid_scenario.py"),
                     "3", "3", "--dir", str(new_dir), "--no-recap"],
                    capture_output=True, text=True, cwd=str(DL))
check("original script runs", ro.returncode == 0)
check("new script runs (defaults)", rn.returncode == 0)
orig_roadnet = (orig_dir / "roadnet_3_3.json").read_bytes()
new_roadnet = (new_dir / "roadnet_3_3.json").read_bytes()
orig_flow = (orig_dir / "flow_3_3.json").read_bytes()
new_flow = (new_dir / "flow_3_3.json").read_bytes()
check("default roadnet byte-identical to original", orig_roadnet == new_roadnet)
check("default flow byte-identical to original", orig_flow == new_flow)
if orig_flow != new_flow:
    # show first diff
    a, b = orig_flow.decode(), new_flow.decode()
    for i, (ca, cb) in enumerate(zip(a, b)):
        if ca != cb:
            print(f"  flow first diff at {i}: orig={ca!r} new={cb!r}")
            print(f"   orig ctx: ...{a[max(0,i-50):i+50]}...")
            print(f"   new  ctx: ...{b[max(0,i-50):i+50]}...")
            break

# ---- 3. RNG factorization ----
# splitmix64 reference vector: state 0 -> 0xE220A8397B1DCDAF
_, out0 = scen._splitmix64(0)
check("splitmix64(0) -> 0xE220A8397B1DCDAF", out0 == 0xE220A8397B1DCDAF)
# determinism
check("build_seed_config deterministic", scen.build_seed_config(42) == scen.build_seed_config(42))
cfg = scen.build_seed_config(42)
expected = {"master", "interval", "starttime", "vehicle", "route"}
check("seed config has master + 4 streams", set(cfg) == expected)
check("all stream seeds distinct", len(set(cfg.values())) == len(cfg))
# diff master -> no shared stream
cfg2 = scen.build_seed_config(43)
check("seed 42 vs 43 share no stream", not any(cfg[k] == cfg2[k] for k in expected))
# ScenarioRNG streams decorrelated
rng_a = scen.ScenarioRNG(42)
iv = [rng_a.interval.random() for _ in range(8)]
ve = [rng_a.vehicle.random() for _ in range(8)]
check("interval stream != vehicle stream", iv != ve)

# ---- 4. reproducibility ----
def flow_for(seed, **kw):
    import argparse
    ns = argparse.Namespace(
        rowNum=3, colNum=3, rowDistance=300, columnDistance=300, intersectionWidth=30,
        numLeftLanes=1, numStraightLanes=1, numRightLanes=1, laneMaxSpeed=16.67,
        vehLen=5.0, vehWidth=2.0, vehMaxPosAcc=2.0, vehMaxNegAcc=4.5,
        vehUsualPosAcc=2.0, vehUsualNegAcc=4.5, vehMinGap=2.5, vehMaxSpeed=16.67,
        vehHeadwayTime=1.5, interval=2.0,
        interval_jitter=kw.get("interval_jitter", 0.1),
        stagger=kw.get("stagger", 5.0),
        veh_variation=kw.get("veh_variation", 0.1),
        seed=seed,
    )
    r = scen.ScenarioRNG(seed)
    base = scen.vehicle_base(ns)
    routes = scen.generate_route(3, 3, turn=False)
    return scen.build_flow(routes, base, ns, r), r.config

f1, _ = flow_for(42)
f2, _ = flow_for(42)
f3, _ = flow_for(99)
check("same seed -> identical flow", json.dumps(f1, sort_keys=True) == json.dumps(f2, sort_keys=True))
check("different seed -> different flow", json.dumps(f1, sort_keys=True) != json.dumps(f3, sort_keys=True))

# ---- 5. independent vehicle dicts ----
import argparse
ns5 = argparse.Namespace(vehLen=5.0, vehWidth=2.0, vehMaxPosAcc=2.0, vehMaxNegAcc=4.5,
                         vehUsualPosAcc=2.0, vehUsualNegAcc=4.5, vehMinGap=2.5,
                         vehMaxSpeed=16.67, vehHeadwayTime=1.5, interval=2.0,
                         interval_jitter=0.0, stagger=0.0, veh_variation=0.0)
r5 = scen.ScenarioRNG(42)
base5 = scen.vehicle_base(ns5)
e1 = scen.build_flow_entry(["road_0_1_0"], base5, ns5, r5)
e2 = scen.build_flow_entry(["road_0_2_0"], base5, ns5, r5)
check("flow entries have independent vehicle dicts", e1["vehicle"] is not e2["vehicle"])
# mutating one must not affect the other
e1["vehicle"]["length"] = 999.0
check("mutating one vehicle does not leak into another", e2["vehicle"]["length"] == 5.0)

# ---- 6. variation / jitter / stagger bounds ----
ns6 = argparse.Namespace(vehLen=5.0, vehWidth=2.0, vehMaxPosAcc=2.0, vehMaxNegAcc=4.5,
                         vehUsualPosAcc=2.0, vehUsualNegAcc=4.5, vehMinGap=2.5,
                         vehMaxSpeed=16.67, vehHeadwayTime=1.5, interval=10.0,
                         interval_jitter=0.2, stagger=8.0, veh_variation=0.3)
r6 = scen.ScenarioRNG(7)
base6 = scen.vehicle_base(ns6)
routes6 = scen.generate_route(2, 2, turn=False)
flow6 = scen.build_flow(routes6, base6, ns6, r6)
# interval within [10*(1-0.2), 10*(1+0.2)] = [8, 12]
ok_int = all(8.0 - 1e-9 <= e["interval"] <= 12.0 + 1e-9 for e in flow6)
check("jittered interval within [base*(1-j), base*(1+j)]", ok_int)
# startTime within [0, stagger]
ok_st = all(0 <= e["startTime"] <= 8.0 for e in flow6)
check("staggered startTime within [0, stagger]", ok_st)
# varied vehicle params within [base*(1-v), base*(1+v)] for the 7 varied keys
vary_keys = ("length", "width", "maxPosAcc", "maxNegAcc", "usualPosAcc", "usualNegAcc", "minGap")
ok_var = True
for e in flow6:
    for k in vary_keys:
        bv = base6[k]
        vv = e["vehicle"][k]
        if not (bv * (1 - 0.3) - 1e-9 <= vv <= bv * (1 + 0.3) + 1e-9):
            ok_var = False
check("varied vehicle params within [base*(1-v), base*(1+v)]", ok_var)
# maxSpeed and headwayTime left fixed
ok_fixed = all(e["vehicle"]["maxSpeed"] == base6["maxSpeed"] and
               e["vehicle"]["headwayTime"] == base6["headwayTime"] for e in flow6)
check("maxSpeed and headwayTime not varied", ok_fixed)
# at least some variation actually happened (not all equal to base)
some_varied = any(any(e["vehicle"][k] != base6[k] for k in vary_keys) for e in flow6)
check("variation actually perturbs some params", some_varied)

# ---- 7. --seed-info writes no files, prints config ----
info_dir = TMP / "info"; info_dir.mkdir()
ri = subprocess.run([sys.executable, str(DL / "generate_grid_scenario.py"),
                     "3", "3", "--dir", str(info_dir), "--seed-info", "--seed", "123"],
                    capture_output=True, text=True, cwd=str(DL))
check("--seed-info exits 0", ri.returncode == 0)
check("--seed-info prints seed config", "seed config (derived via splitmix64)" in ri.stdout)
check("--seed-info shows master 123", "master" in ri.stdout and "123" in ri.stdout)
check("--seed-info writes no files", len(os.listdir(info_dir)) == 0)

# ---- 8. recap ----
rec_dir = TMP / "rec"; rec_dir.mkdir()
rr = subprocess.run([sys.executable, str(DL / "generate_grid_scenario.py"),
                     "2", "2", "--dir", str(rec_dir), "--seed", "5",
                     "--interval-jitter", "0.1", "--stagger", "3", "--veh-variation", "0.05"],
                    capture_output=True, text=True, cwd=str(DL))
check("recap prints by default", "GRID SCENARIO RECAP" in rr.stdout)
check("recap shows route breakdown", "straight" in rr.stdout and "turn" in rr.stdout)
check("recap shows seed config", "seed config (derived via splitmix64)" in rr.stdout)
check("recap shows file sizes", "bytes" in rr.stdout)
nr_dir = TMP / "norec"; nr_dir.mkdir()
rn2 = subprocess.run([sys.executable, str(DL / "generate_grid_scenario.py"),
                      "2", "2", "--dir", str(nr_dir), "--no-recap"],
                     capture_output=True, text=True, cwd=str(DL))
check("--no-recap suppresses recap", "GRID SCENARIO RECAP" not in rn2.stdout)

# ---- 9. --channel-mode ----
ch_dir = TMP / "chan"; ch_dir.mkdir()
rc = subprocess.run([sys.executable, str(DL / "generate_grid_scenario.py"),
                     "2", "2", "--dir", str(ch_dir), "--channel-mode", "--no-recap"],
                    capture_output=True, text=True, cwd=str(DL))
check("--channel-mode runs", rc.returncode == 0)
chan_files = list(ch_dir.glob("roadnet_*_channels.json"))
check("--channel-mode wrote *_channels.json", len(chan_files) == 1)
if chan_files:
    net = json.load(open(chan_files[0]))
    rls = [rl for inter in net["intersections"] for rl in inter["roadLinks"]]
    check("--channel-mode roadnet uses channels", bool(rls) and "channels" in rls[0])

# cleanup
shutil.rmtree(TMP)

print()
if failures:
    print(f"FAILED checks ({len(failures)}):")
    for f in failures:
        print(f"  - {f}")
    sys.exit(1)
print("ALL CHECKS PASSED")
