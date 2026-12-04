"""Reconstruct Scout observations from executed commands and cross-solve each release."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.scout_return_course import run as course
from experiments.scout_return_course.fast_solver import CourseSolver, prepare_native

ARMS = ("py_prefix", "native_prefix", "native_full")
TOL = 1e-9


def read_log(path, releases):
    with path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(r["time_s"]) for r in rows])
    np.testing.assert_allclose(times, np.arange(releases)*course.DT, atol=1e-12, rtol=0)
    logs = {
        "horizon": np.array([int(r["selected_T"]) for r in rows]),
        "scanned": np.array([int(r["scanned"]) for r in rows]),
        "cost": np.array([float(r["cost"]) for r in rows]),
        "commands": np.array([[float(r[k]) for k in ("left_command_m_s", "right_command_m_s")]
                              for r in rows]),
    }
    return logs


def replay(model, initial, commands, expected):
    robot = course.Plant(model)
    if robot.manifest != expected:
        raise ValueError("MuJoCo model differs from the pinned reference manifest")
    robot.reset(*initial[:3])
    half_ticks = round(course.DT/(2*robot.dt))
    np.testing.assert_allclose(2*half_ticks*robot.dt, course.DT, atol=1e-12, rtol=0)
    observations = []
    positions = [robot.data.qpos.copy()]
    velocities = [robot.data.qvel.copy()]
    for u in commands:
        observations.append(robot.observe())
        for _ in range(2):
            robot.step(u, half_ticks)
            positions.append(robot.data.qpos.copy())
            velocities.append(robot.data.qvel.copy())
    return np.array(observations), np.array(positions), np.array(velocities)


def maximum(a, b):
    return float(np.max(np.abs(a-b)))


def check_observations(states, raw, actual, log, owner):
    candidates = {name: CourseSolver(states, raw) for name in ("native_prefix", "native_full")}
    scans, decisions = 0, 0
    worst_cmd = worst_bound = worst_cost = worst_prefix = worst_logged = 0.
    for k, obs in enumerate(actual):
        items = {"py_prefix": course.solve(obs, states, raw, k, "prefix")}
        for name, candidate in candidates.items():
            items[name] = candidate.solve(obs, k, name.split("_")[1])
        py, native = items["py_prefix"][0], items["native_prefix"][0]
        scans += py.scanned == native.scanned
        decisions += py.horizon == native.horizon == items["native_full"][0].horizon
        if items["native_full"][0].scanned != course.CAP:
            raise AssertionError("Full scan ended before its cap")
        worst_bound = max(worst_bound, abs(py.future_lower_bound-native.future_lower_bound))
        worst_prefix = max(worst_prefix, abs(py.prefix_cost-native.prefix_cost))
        values = np.array([plan.cost for plan, _ in items.values()])
        commands = np.stack([u for _, u in items.values()])
        worst_cost = max(worst_cost, float(np.ptp(values)))
        worst_cmd = max(worst_cmd, float(np.max(np.ptp(commands, axis=0))))
        plan, cmd = items[owner]
        if (plan.horizon, plan.scanned) != (log["horizon"][k], log["scanned"][k]):
            raise AssertionError(f"Replay differs from recorded {owner} decision at release {k}")
        worst_logged = max(worst_logged, abs(plan.cost-log["cost"][k]), maximum(cmd, log["commands"][k]))
    if decisions != len(actual) or scans != len(actual) or max(
            worst_cmd, worst_bound, worst_cost, worst_prefix, worst_logged) > TOL:
        raise AssertionError(f"Cross-solve disagreement on {owner} observations")
    if any(candidate.fallback_calls for candidate in candidates.values()):
        raise AssertionError("A compiled solve fell back to Python")
    return dict(releases=len(actual), all_three_matched_horizons=decisions, prefix_matched_stop_points=scans,
                all_three_max_cost_difference=worst_cost, all_three_max_wheel_target_difference_m_s=worst_cmd,
                prefix_max_running_cost_difference=worst_prefix, prefix_max_future_lower_bound_difference=worst_bound,
                max_recomputed_owner_cost_or_command_difference_from_log=worst_logged,
                native_fallback_calls=sum(c.fallback_calls for c in candidates.values()))


def independent_pair(first_name, second_name, logs, replays):
    first, second = logs[first_name], logs[second_name]
    _, x1, v1 = replays[first_name]
    _, x2, v2 = replays[second_name]
    different_h = np.flatnonzero(first["horizon"] != second["horizon"])
    different_u = np.flatnonzero(np.any(first["commands"] != second["commands"], axis=1))
    different_q = np.flatnonzero(np.any(x1 != x2, axis=1))
    return dict(releases=len(first["horizon"]), half_step_pose_samples=len(x1),
                bitwise_equal_wheel_targets=first["commands"].tobytes() == second["commands"].tobytes(),
                bitwise_equal_generalized_trajectory=x1.tobytes() == x2.tobytes() and v1.tobytes() == v2.tobytes(),
                matched_horizons=len(first["horizon"])-len(different_h),
                exact_wheel_target_pairs=len(first["horizon"])-len(different_u),
                max_wheel_target_difference_m_s=maximum(first["commands"], second["commands"]),
                max_xy_distance_m=float(np.max(np.linalg.norm(x1[:, :2]-x2[:, :2], axis=1))),
                max_generalized_position_component_difference=maximum(x1,x2),
                max_generalized_velocity_component_difference=maximum(v1,v2),
                first_different_horizon_s=float(different_h[0]*course.DT) if different_h.size else None,
                first_different_wheel_target_s=float(different_u[0]*course.DT) if different_u.size else None,
                first_wheel_target_difference_m_s=(maximum(first["commands"][different_u[0]],
                    second["commands"][different_u[0]]) if different_u.size else None),
                first_different_generalized_position_s=(float(different_q[0]*course.DT/2) if different_q.size else None))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path(__file__).parent / "scout_data")
    parser.add_argument("--out", type=Path, help="defaults to DATA/cross_replay.json")
    args = parser.parse_args()
    states, raw, lap = course.build_reference()
    releases = lap+round(course.SETTLE_S/course.DT)
    expected = json.loads((ROOT / "experiments/scout_mujoco/model/reference_manifest.json").read_text())
    files = {k: args.data/(k+"_closed_queries.csv") for k in ARMS}
    logs = {k: read_log(f, releases) for k, f in files.items()}
    replays = {k: replay(args.model, states[0], logs[k]["commands"], expected) for k in ARMS}
    with TemporaryDirectory() as build:
        if not prepare_native(build):
            raise RuntimeError("A C99 compiler is required for this audit")
        same = {k: check_observations(states, raw, replays[k][0], logs[k], k)
                for k in ("py_prefix", "native_prefix")}
    compiled = independent_pair("native_full","native_prefix",logs,replays)
    if (compiled["matched_horizons"] != releases or compiled["exact_wheel_target_pairs"] != releases
            or not compiled["bitwise_equal_wheel_targets"] or not compiled["bitwise_equal_generalized_trajectory"]
            or compiled["max_generalized_position_component_difference"] != 0
            or compiled["max_generalized_velocity_component_difference"] != 0):
        raise AssertionError("Independent compiled full and prefix trajectories differ")
    report = dict(mujoco=mujoco.__version__, model_sha256=expected["xml_sha256"],
                  log_sha256={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in files.items()},
                  same_observation_abs_tolerance=TOL, same_observation=same,
                  independent_native_full_vs_native_prefix=compiled,
                  independent_py_prefix_vs_native_prefix=independent_pair("py_prefix","native_prefix",logs,replays))
    out = args.out or args.data/"cross_replay.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
