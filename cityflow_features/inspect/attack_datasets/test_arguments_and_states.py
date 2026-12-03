"""
Argument + state coverage tests for multi_attack_training.py
=============================================================

Companion to test_pipeline_multi_attack.py. That file is the pre-training
*gate* (does the pipeline work at all?). This file is the *coverage* suite:
it exercises every ARGUMENT of the public entrypoints and every STATE field
of the AttackResult they return, so a regression in any knob or any output
column is caught.

Coverage
--------
Arguments
  - run_multi_attack_training: rows_per_attack, num_intersections, max_steps,
    seed, algorithm, attack_threshold, agent_ratio, scale, episodes,
    feedback, scales, out_dir, output_csv, regenerate
  - train_one_attack: profile, dataset_path, num_intersections, max_steps,
    seed, algorithm_type, attack_threshold, agent_ratio, scale, episodes,
    feedback
  - CLI: every --flag, plus rejection of invalid choices

States (the 37 AttackResult columns)
  - populated (not None, finite for floats)
  - in valid ranges
  - cross-field consistency (agent_intersections vs ratio*N,
    reduction_frac+residual_frac==1, episodes echo, scale echo,
    total_intersections echo, multi_sim_children, rows vs max_steps, ...)

Run
---
    python test_arguments_and_states.py
    pytest test_arguments_and_states.py
"""
from __future__ import annotations

import contextlib
import math
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

_HERE = Path(__file__).resolve().parent
for _p in (str(_HERE), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import multi_attack_training as mat
from multi_attack_training import (
    RESULT_COLUMNS,
    ATTACK_PROFILES,
    SCALE_PRESETS,
    ATTACK_THRESHOLD,
)


# ============================================================
# Helpers
# ============================================================
_OUT_DIR = _HERE / "_aas_attack_datasets"
_CSV = _HERE / "_aas_results.csv"
_DEFAULTS = dict(
    rows_per_attack=8, max_steps=8, seed=42, algorithm="optimized",
    attack_threshold=ATTACK_THRESHOLD, agent_ratio=1.0,
    scale="small", episodes=1, feedback=True,
)


@contextlib.contextmanager
def _silence():
    devnull = open(os.devnull, "w")
    old, sys.stdout = sys.stdout, devnull
    try:
        yield
    finally:
        sys.stdout = old
        devnull.close()


_DS_CACHE: Optional[Dict[str, Path]] = None


def _datasets() -> Dict[str, Path]:
    global _DS_CACHE
    if _DS_CACHE is None:
        with _silence():
            _DS_CACHE = mat.generate_attack_datasets(8, _OUT_DIR, seed=42)
    return _DS_CACHE


def _train(**over) -> List["mat.AttackResult"]:
    kw = dict(_DEFAULTS)
    kw.update(over)
    with _silence():
        return mat.run_multi_attack_training(out_dir=_OUT_DIR, output_csv=_CSV, **kw)


def _train_one(profile_name: str, **over) -> "mat.AttackResult":
    prof = next(p for p in ATTACK_PROFILES if p.name == profile_name)
    ds = _datasets()[profile_name]
    kw = dict(num_intersections=5, max_steps=8, seed=42,
              algorithm_type="optimized", attack_threshold=ATTACK_THRESHOLD,
              agent_ratio=1.0, scale="small", episodes=1, feedback=True)
    kw.update(over)
    with _silence():
        return mat.train_one_attack(prof, ds, **kw)


def _clamp_ratio(r: float) -> float:
    return min(1.0, max(0.0, r))


def _expected_agent_int(ratio: float, n: int) -> int:
    r = _clamp_ratio(ratio)
    return max(1, min(n, int(round(r * n))))


def _approx(a: float, b: float, tol: float = 1e-6) -> bool:
    return math.isfinite(float(a)) and abs(float(a) - float(b)) <= tol


# ============================================================
# State checker -- validates every AttackResult field
# ============================================================
def _state_failures(res, *, ratio=None, scale=None, n=None,
                    episodes=None, algorithm=None) -> List[str]:
    f: List[str] = []

    def fin(label: str, v) -> None:
        if v is None:
            f.append(f"{label} is None")
            return
        try:
            x = float(v)
        except (TypeError, ValueError):
            f.append(f"{label}={v!r} not numeric")
            return
        if not math.isfinite(x):
            f.append(f"{label}={v} not finite")

    def rng(label: str, v, lo: float, hi: float) -> None:
        fin(label, v)
        try:
            x = float(v)
        except (TypeError, ValueError):
            return
        if math.isfinite(x) and not (lo <= x <= hi):
            f.append(f"{label}={x} out of [{lo},{hi}]")

    # --- every RESULT_COLUMN must be populated ---
    for col in RESULT_COLUMNS:
        if getattr(res, col, None) is None:
            f.append(f"column '{col}' is None")

    # --- ranges ---
    rng("mean_attack_pressure", res.mean_attack_pressure, 0.0, 1.0)
    rng("mean_saturation", res.mean_saturation, 0.0, math.inf)
    rng("mean_green_fraction", res.mean_green_fraction, 0.0, 1.0)
    rng("mean_safe_gap_m", res.mean_safe_gap_m, 0.0, math.inf)
    rng("mean_webster_delay_s", res.mean_webster_delay_s, 0.0, math.inf)
    rng("mean_bpr_delay", res.mean_bpr_delay, 1.0, math.inf)   # t0*(1+...) >= 1
    rng("recap_score", res.recap_score, 0.0, 1.0)
    rng("recap_reward_norm", res.recap_reward_norm, 0.0, 1.0)
    rng("recap_congestion", res.recap_congestion, 0.0, 1.0)
    rng("attack_reduction_frac", res.attack_reduction_frac, 0.0, 1.0)
    rng("residual_attack_frac", res.residual_attack_frac, 0.0, 1.0)
    rng("congestion_severe_frac", res.congestion_severe_frac, 0.0, 1.0)
    rng("agent_ratio", res.agent_ratio, 0.0, 1.0)
    rng("dqn_epsilon", res.dqn_epsilon, 0.01, 0.1)             # [epsilon_min, epsilon]
    rng("v2x_avg_latency_ms", res.v2x_avg_latency_ms, 0.0, math.inf)

    # --- non-negative integer counters ---
    for label in ("rows", "valid_rows", "threshold_switches", "v2x_messages",
                  "v2x_signal_optimizations", "v2v_messages",
                  "v2v_collision_warnings", "v2v_cooperative_maneuvers",
                  "safety_violations", "near_miss_events",
                  "algorithm_decisions", "dqn_switches",
                  "agent_intersections", "total_intersections",
                  "multi_sim_children", "episodes"):
        v = getattr(res, label)
        fin(label, v)
        try:
            if math.isfinite(float(v)) and float(v) < 0:
                f.append(f"{label}={v} negative")
        except (TypeError, ValueError):
            pass

    # --- finite floats ---
    for label in ("attack_exposure", "reward_avg_return", "dqn_return"):
        fin(label, getattr(res, label))

    # --- cross-field consistency ---
    ep = max(1, episodes) if episodes else 1
    if res.rows is not None and res.valid_rows is not None:
        # valid_rows accumulates across episodes; rows is per-episode, so the
        # upper bound is rows * episodes (a quirk of train_one_attack's accounting).
        if res.valid_rows > res.rows * ep:
            f.append(f"valid_rows({res.valid_rows}) > rows*episodes"
                     f"({res.rows}*{ep}={res.rows * ep})")
        if res.valid_rows < 0:
            f.append(f"valid_rows({res.valid_rows}) < 0")
    if res.agent_intersections is not None and res.total_intersections:
        if not (1 <= res.agent_intersections <= res.total_intersections):
            f.append(f"agent_intersections({res.agent_intersections}) not in "
                     f"[1,{res.total_intersections}]")
    if ratio is not None and res.total_intersections:
        exp = _expected_agent_int(ratio, res.total_intersections)
        if res.agent_intersections != exp:
            f.append(f"agent_intersections({res.agent_intersections}) != "
                     f"expected {exp} (ratio={ratio}, N={res.total_intersections})")
    if res.mean_attack_pressure and res.mean_attack_pressure > 1e-9:
        if ratio is not None and not _approx(res.attack_reduction_frac,
                                             _clamp_ratio(ratio), 1e-6):
            f.append(f"attack_reduction_frac({res.attack_reduction_frac}) != "
                     f"ratio({_clamp_ratio(ratio)})")
        if ratio is not None and not _approx(res.residual_attack_frac,
                                             1.0 - _clamp_ratio(ratio), 1e-6):
            f.append(f"residual_attack_frac({res.residual_attack_frac}) != "
                     f"{1.0 - _clamp_ratio(ratio)}")
        if not _approx(res.attack_reduction_frac + res.residual_attack_frac, 1.0, 1e-6):
            f.append(f"reduction({res.attack_reduction_frac}) + "
                     f"residual({res.residual_attack_frac}) != 1")
        if ratio is not None and not _approx(
                res.attack_exposure,
                res.mean_attack_pressure * (1.0 - _clamp_ratio(ratio)), 1e-6):
            f.append(f"attack_exposure({res.attack_exposure}) != "
                     f"pressure*(1-ratio)")
    if episodes is not None and res.episodes != max(1, episodes):
        f.append(f"episodes({res.episodes}) != max(1,{episodes})={max(1, episodes)}")
    if scale is not None and res.scale != scale:
        f.append(f"scale({res.scale}) != {scale}")
    if n is not None and res.total_intersections != n:
        f.append(f"total_intersections({res.total_intersections}) != {n}")
    if scale is not None and n is None and res.total_intersections != SCALE_PRESETS.get(scale):
        f.append(f"total_intersections({res.total_intersections}) != "
                 f"SCALE_PRESETS[{scale}]={SCALE_PRESETS.get(scale)}")
    if algorithm is not None and res.algorithm_type != algorithm:
        f.append(f"algorithm_type({res.algorithm_type}) != {algorithm}")
    if res.total_intersections and res.total_intersections >= 2 \
            and res.multi_sim_children != 2:
        f.append(f"multi_sim_children({res.multi_sim_children}) != 2 "
                 f"(for N={res.total_intersections}>=2)")
    return f


# ============================================================
# Section A -- arguments of run_multi_attack_training
# ============================================================
def test_arg_rows_per_attack():
    fails = []
    for rpa in (1, 8, 20):
        for res in _train(rows_per_attack=rpa):
            exp = min(rpa, _DEFAULTS["max_steps"])
            if res.rows != exp:
                fails.append(f"rows_per_attack={rpa}: {res.attack} rows={res.rows}!={exp}")
    assert not fails, "\n  ".join(fails)


def test_arg_max_steps():
    fails = []
    for ms in (1, 4, 8):
        for res in _train(max_steps=ms):
            exp = min(_DEFAULTS["rows_per_attack"], ms)
            if res.rows != exp:
                fails.append(f"max_steps={ms}: {res.attack} rows={res.rows}!={exp}")
    assert not fails, "\n  ".join(fails)


def test_arg_seed_determinism():
    a = _train(seed=42)
    b = _train(seed=42)
    fails = []
    for ra, rb in zip(a, b):
        for field in ("mean_attack_pressure", "recap_score",
                      "threshold_switches", "dqn_return"):
            if not _approx(getattr(ra, field), getattr(rb, field), 1e-9):
                fails.append(f"{ra.attack}.{field}: {getattr(ra, field)} "
                             f"!= {getattr(rb, field)}")
    assert not fails, "\n  ".join(fails)


def test_arg_seed_variation():
    a = _train(seed=42)
    b = _train(seed=7)
    # at least one numeric field should differ between two seeds
    diffs = 0
    for ra, rb in zip(a, b):
        for field in ("mean_attack_pressure", "dqn_return", "dqn_switches"):
            if not _approx(getattr(ra, field), getattr(rb, field), 1e-9):
                diffs += 1
    assert diffs > 0, "different seeds produced identical results"


def test_arg_num_intersections():
    fails = []
    for n in (3, 7):
        for res in _train(num_intersections=n):
            if res.total_intersections != n:
                fails.append(f"num_intersections={n}: got {res.total_intersections}")
    assert not fails, "\n  ".join(fails)


def test_arg_scale():
    fails = []
    for sc in ("small", "mid"):
        for res in _train(scale=sc, max_steps=4):
            if res.total_intersections != SCALE_PRESETS[sc]:
                fails.append(f"scale={sc}: N={res.total_intersections}!={SCALE_PRESETS[sc]}")
            if res.scale != sc:
                fails.append(f"scale={sc}: res.scale={res.scale}")
    # large with tiny max_steps so it stays fast
    for res in _train(scale="large", max_steps=2):
        if res.total_intersections != SCALE_PRESETS["large"]:
            fails.append(f"scale=large: N={res.total_intersections}")
    assert not fails, "\n  ".join(fails)


def test_arg_algorithm():
    fails = []
    for algo in ("fixed-time", "adaptive", "optimized"):
        for res in _train(algorithm=algo):
            if res.algorithm_type != algo:
                fails.append(f"algorithm={algo}: got {res.algorithm_type}")
    assert not fails, "\n  ".join(fails)


def test_arg_attack_threshold():
    high = _train(attack_threshold=0.0)        # always crosses
    mid = _train(attack_threshold=0.3)
    off = _train(attack_threshold=1.0)         # never crosses (pressure < 1)
    s_high = sum(r.threshold_switches for r in high)
    s_mid = sum(r.threshold_switches for r in mid)
    s_off = sum(r.threshold_switches for r in off)
    fails = []
    if s_off != 0:
        fails.append(f"threshold=1.0 should give 0 switches, got {s_off}")
    if not (s_high >= s_mid >= s_off):
        fails.append(f"switches not monotone in threshold: "
                     f"0.0->{s_high} 0.3->{s_mid} 1.0->{s_off}")
    assert not fails, "\n  ".join(fails)


def test_arg_agent_ratio():
    fails = []
    for ratio in (0.0, 0.5, 1.0):
        for res in _train(agent_ratio=ratio):
            fails.extend(_state_failures(res, ratio=ratio))
    # out-of-range is clamped, not rejected
    for ratio, expect in ((1.5, 1.0), (-0.5, 0.0)):
        res = _train(agent_ratio=ratio)[0]
        if not _approx(res.agent_ratio, expect, 1e-9):
            fails.append(f"agent_ratio={ratio} clamped to {res.agent_ratio}, expected {expect}")
    assert not fails, "\n  ".join(fails)


def test_arg_episodes():
    fails = []
    for ep in (1, 3):
        for res in _train(episodes=ep):
            fails.extend(_state_failures(res, episodes=ep))
    assert not fails, "\n  ".join(fails)


def test_arg_feedback():
    fails = []
    for fb in (True, False):
        for res in _train(episodes=3, feedback=fb):
            fails.extend(_state_failures(res, episodes=3))
            if not (0.0 <= res.recap_score <= 1.0):
                fails.append(f"feedback={fb}: recap {res.recap_score} out of [0,1]")
    assert not fails, "\n  ".join(fails)


def test_arg_scales_multi():
    fails = []
    for sc_list in (["small"], ["small", "mid"]):
        results = _train(scales=sc_list, max_steps=4)
        if len(results) != len(sc_list) * len(ATTACK_PROFILES):
            fails.append(f"scales={sc_list}: got {len(results)} results, "
                         f"expected {len(sc_list) * len(ATTACK_PROFILES)}")
        if {r.scale for r in results} != set(sc_list):
            fails.append(f"scales={sc_list}: scale set={ {r.scale for r in results} }")
    assert not fails, "\n  ".join(fails)


def test_arg_regenerate_reuse():
    fails = []
    _train(regenerate=True)                       # prime the dataset dir
    reused = _train(regenerate=False)
    if len(reused) != len(ATTACK_PROFILES):
        fails.append(f"reuse produced {len(reused)} results")
    assert not fails, "\n  ".join(fails)


def test_arg_out_dir_and_output_csv():
    fails = []
    custom_out = _HERE / "_aas_custom_out"
    custom_csv = _HERE / "_aas_custom_results.csv"
    if custom_csv.exists():
        custom_csv.unlink()
    with _silence():
        mat.run_multi_attack_training(
            rows_per_attack=8, max_steps=8, seed=42, scale="small",
            out_dir=custom_out, output_csv=custom_csv,
        )
    if not custom_csv.exists() or custom_csv.stat().st_size == 0:
        fails.append("output_csv not written / empty")
    if not any(custom_out.glob("attack_*.csv")):
        fails.append("out_dir did not receive attack datasets")
    assert not fails, "\n  ".join(fails)


# ============================================================
# Section A2 -- arguments of train_one_attack
# ============================================================
def test_train_one_attack_args():
    fails = []
    for algo in ("fixed-time", "adaptive", "optimized"):
        res = _train_one("jamming", algorithm_type=algo)
        if res.algorithm_type != algo:
            fails.append(f"algorithm_type={algo}: got {res.algorithm_type}")
    for n in (3, 6):
        res = _train_one("jamming", num_intersections=n)
        if res.total_intersections != n:
            fails.append(f"num_intersections={n}: got {res.total_intersections}")
    for ratio in (0.0, 0.5, 1.0):
        res = _train_one("wormhole", agent_ratio=ratio)
        fails.extend(_state_failures(res, ratio=ratio, scale="small"))
    for ep in (1, 2):
        res = _train_one("dos", episodes=ep)
        if res.episodes != max(1, ep):
            fails.append(f"episodes={ep}: got {res.episodes}")
    assert not fails, "\n  ".join(fails)


def test_train_one_attack_every_profile():
    fails = []
    for prof in ATTACK_PROFILES:
        res = _train_one(prof.name)
        if res.attack != prof.name:
            fails.append(f"profile={prof.name}: res.attack={res.attack}")
        fails.extend(_state_failures(res, scale="small"))
    assert not fails, "\n  ".join(fails)


# ============================================================
# Section B -- state fields (all 37 columns)
# ============================================================
def test_state_all_columns_populated():
    fails = []
    for res in _train():
        for col in RESULT_COLUMNS:
            if getattr(res, col, None) is None:
                fails.append(f"{res.attack}.{col} is None")
    assert not fails, "\n  ".join(fails)


def test_state_ranges_and_consistency():
    fails = []
    for res in _train():
        fails.extend(_state_failures(res, scale="small",
                                     episodes=1, algorithm="optimized"))
    assert not fails, "\n  ".join(fails)


def test_state_csv_columns_match_result_columns():
    fails = []
    _train()
    import csv as _csv
    with _CSV.open("r", encoding="utf-8") as fh:
        header = next(_csv.reader(fh))
    if header != RESULT_COLUMNS:
        fails.append(f"CSV header != RESULT_COLUMNS\n  header={header}\n  cols ={RESULT_COLUMNS}")
    assert not fails, "\n  ".join(fails)


def test_state_one_result_per_attack():
    results = _train()
    names = sorted(r.attack for r in results)
    expected = sorted(p.name for p in ATTACK_PROFILES)
    assert names == expected, f"{names} != {expected}"


def test_state_dqn_counters():
    fails = []
    for res in _train():
        if not math.isfinite(float(res.dqn_return)):
            fails.append(f"{res.attack}: dqn_return not finite")
        if res.dqn_switches < 0:
            fails.append(f"{res.attack}: dqn_switches={res.dqn_switches} < 0")
        if not (0.01 <= res.dqn_epsilon <= 0.1):
            fails.append(f"{res.attack}: dqn_epsilon={res.dqn_epsilon} out of [0.01,0.1]")
    assert not fails, "\n  ".join(fails)


def test_state_comm_and_safety_counters():
    fails = []
    for res in _train():
        if res.v2x_messages <= 0:
            fails.append(f"{res.attack}: v2x_messages={res.v2x_messages} <= 0")
        if res.v2v_messages <= 0:
            fails.append(f"{res.attack}: v2v_messages={res.v2v_messages} <= 0")
        if res.algorithm_decisions <= 0:
            fails.append(f"{res.attack}: algorithm_decisions={res.algorithm_decisions} <= 0")
        for label in ("v2v_collision_warnings", "v2v_cooperative_maneuvers",
                      "safety_violations", "near_miss_events",
                      "v2x_signal_optimizations"):
            if getattr(res, label) < 0:
                fails.append(f"{res.attack}: {label}={getattr(res, label)} < 0")
    assert not fails, "\n  ".join(fails)


def test_state_congestion_severe_frac():
    fails = []
    for res in _train():
        if not (0.0 <= res.congestion_severe_frac <= 1.0):
            fails.append(f"{res.attack}: severe_frac={res.congestion_severe_frac}")
    assert not fails, "\n  ".join(fails)


def test_state_recap_components():
    fails = []
    for res in _train():
        for label in ("recap_score", "recap_reward_norm", "recap_congestion"):
            v = getattr(res, label)
            if not (0.0 <= v <= 1.0):
                fails.append(f"{res.attack}: {label}={v} out of [0,1]")
        # recap is a convex blend of the three components, so it lies in their span
        lo = min(res.recap_reward_norm, res.recap_congestion,
                 res.attack_reduction_frac)
        hi = max(res.recap_reward_norm, res.recap_congestion,
                 res.attack_reduction_frac)
        if not (lo - 1e-9 <= res.recap_score <= hi + 1e-9):
            fails.append(f"{res.attack}: recap {res.recap_score} outside "
                         f"[{lo},{hi}] component span")
    assert not fails, "\n  ".join(fails)


# ============================================================
# Section C -- CLI
# ============================================================
def _parse(argv):
    return mat._build_parser().parse_args(argv)


def test_cli_defaults():
    a = _parse([])
    assert a.rows_per_attack == 200
    assert a.scale == "small"
    assert a.algorithm == "optimized"
    assert abs(a.attack_threshold - ATTACK_THRESHOLD) < 1e-9
    assert a.agent_ratio == 1.0
    assert a.max_steps == 200
    assert a.seed == 42
    assert a.episodes == 1
    assert a.no_feedback is False
    assert a.reuse is False


def test_cli_every_flag():
    a = _parse(["--rows-per-attack", "8", "--scale", "mid",
                "--num-intersections", "7", "--agent-ratio", "0.5",
                "--max-steps", "5", "--seed", "1", "--algorithm", "adaptive",
                "--attack-threshold", "0.4", "--episodes", "3",
                "--no-feedback", "--scales", "small,mid", "--reuse"])
    assert a.rows_per_attack == 8 and a.scale == "mid"
    assert a.num_intersections == 7 and a.agent_ratio == 0.5
    assert a.max_steps == 5 and a.seed == 1 and a.algorithm == "adaptive"
    assert abs(a.attack_threshold - 0.4) < 1e-9 and a.episodes == 3
    assert a.no_feedback is True and a.reuse is True
    assert a.scales == "small,mid"


def test_cli_invalid_choices_rejected():
    fails = []
    for argv in (["--scale", "huge"], ["--algorithm", "bogus"]):
        try:
            _parse(argv)
            fails.append(f"{argv} was accepted")
        except SystemExit:
            pass
    assert not fails, "\n  ".join(fails)


def test_cli_main_runs_returns_zero():
    # mat's CLI has no --quick/--attacks; use its real flags.
    with _silence():
        rc = mat.main(["--rows-per-attack", "8", "--max-steps", "4",
                       "--scale", "small"])
    assert rc == 0


def test_cli_main_scales_returns_zero():
    with _silence():
        rc = mat.main(["--rows-per-attack", "8", "--max-steps", "4",
                       "--scales", "small"])
    assert rc == 0


def test_cli_main_invalid_returns_nonzero():
    with _silence():
        try:
            rc = mat.main(["--no-such-flag"])
        except SystemExit as e:
            rc = int(e.code) if e.code is not None else 2
    assert rc != 0


# ============================================================
# Standalone runner
# ============================================================
def _run_all() -> int:
    tests = sorted(k for k in globals() if k.startswith("test_"))
    passed = failed = 0
    for name in tests:
        fn = globals()[name]
        try:
            fn()
            print(f"  [OK ] {name}")
            passed += 1
        except AssertionError as e:
            print(f"  [ERR] {name}: {e}")
            failed += 1
        except Exception as e:  # noqa
            print(f"  [ERR] {name}: {type(e).__name__}: {e}")
            failed += 1
    print("-" * 60)
    print(f"  {passed} passed, {failed} failed, {passed + failed} total")
    return 0 if failed == 0 else 2


if __name__ == "__main__":
    raise SystemExit(_run_all())
