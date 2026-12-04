"""Factorial replay of the legacy lateral-flight controller on its frozen development cases."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from ..cross_task.design import (
    INPUT,
    digest,
    frozen_cases,
    frozen_model,
    programs,
    write_json,
)
from ..cross_task.immediate import AXES, LinearPlant, controller
from ..cross_task.run import Dispatch, request
from ..cross_task.tasks import (
    INERTIA_Y,
    LEVER,
    MASS,
    PAIR_LIMIT,
    PERIOD,
    PHYSICS_DT,
    PITCH_LIMIT,
    ROTOR_LAG,
    TICKS,
    G,
    Plant,
    _accelerations,
    metrics,
    terminal_reason,
)

KINDS = ("linear", "nonlinear")
POLICIES = ("atcs", "recovery")
NAMES = AXES["rotor"]
HERE = Path(__file__).resolve().parent
ARCHIVE = INPUT.parent / "data"


def limit_forces(u):
    total, diff = np.clip([u.sum(), u[1] - u[0]], -PAIR_LIMIT, PAIR_LIMIT)
    return 0.5 * np.array([total - diff, total + diff])


class NonlinearInstant(Plant):
    def step(self, u):
        # Achieve the commanded forces before evaluating both stages of midpoint RK.
        self.actual = limit_forces(np.asarray(u))
        return super().step(u)


@lru_cache(maxsize=1)
def lag_map():
    # Augment x with two actual forces, two held commands and three held accelerations.
    m = frozen_model("rotor")
    aug = np.zeros((13, 13))
    aug[:6, :6] = m["Ac"]
    aug[:6, 6:8] = m["Bc"]
    aug[6:8, 6:8] = -np.eye(2) / ROTOR_LAG
    aug[6:8, 8:10] = np.eye(2) / ROTOR_LAG
    aug[3:6, 10:13] = np.eye(3)
    return expm(PHYSICS_DT * aug)[:8]


class LinearLag(Plant):
    def step(self, u):
        self.raw = np.asarray(u).copy()
        self.applied = limit_forces(self.raw)
        y = (
            lag_map()
            @ np.r_[self.state, self.actual, self.applied, self._dist[self.tick]]
        )
        self.state, self.actual = y[:6].copy(), y[6:].copy()
        self.tick += 1
        return self.state


CLASSES = {
    ("linear", False): LinearPlant,
    ("linear", True): LinearLag,
    ("nonlinear", False): NonlinearInstant,
    ("nonlinear", True): Plant,
}


class LinearMidpoint(Plant):
    """Legacy linear equations integrated with the physical simulator's midpoint rule."""

    def __init__(self, case, model, loads, lag):
        super().__init__(case, model, loads)
        self.lag = lag

    def step(self, u):
        self.raw = np.asarray(u).copy()
        self.applied = limit_forces(self.raw)
        if not self.lag:
            self.actual = self.applied.copy()
        mid_force = self.applied + (self.actual - self.applied) * self._half_decay
        m = self.model
        load = np.r_[np.zeros(3), self._dist[self.tick]]
        a0 = m["Ac"] @ self.state + m["Bc"] @ self.actual + load
        mid = self.state + 0.5 * PHYSICS_DT * a0
        self.state += PHYSICS_DT * (m["Ac"] @ mid + m["Bc"] @ mid_force + load)
        self.actual = self.applied + (mid_force - self.applied) * self._half_decay
        self.tick += 1
        return self.state


def run_episode(arguments):
    case, mode, dynamics, lag, common_midpoint = arguments
    m = frozen_model("rotor")
    loads = programs()[case.case_id + "_load"]
    plant = (
        LinearMidpoint(case, m, loads, lag)
        if common_midpoint
        else CLASSES[dynamics, lag](case, m, loads)
    )
    ctl = controller("rotor", mode)
    ctl.reset()
    dispatch = Dispatch(m)
    queue = None
    states, raw, applied, actual = [plant.state.copy()], [], [], []
    queries, residuals = [], []
    for tick in range(TICKS):
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            observed = plant.state.copy()
            reset = queue is None or queue["slot"] != slot - 1 or queue["horizon"] == 1
            row, plan = request(ctl, case, slot, plant, reset)
            if plan is not None:
                ctl.commit(plan)
                queue = row
            force = dispatch.command(queue, tick, plant.state)
            queries.append(
                {
                    "slot": slot,
                    "status": row["status"],
                    "horizon": row.get("horizon"),
                    "branch": row.get("branch"),
                    "installed_slot": queue["slot"] if queue else None,
                    "initial_actual": plant.actual.tolist(),
                    "command": force.tolist(),
                }
            )
        plant.step(force)
        states.append(plant.state.copy())
        raw.append(plant.raw.copy())
        applied.append(plant.applied.copy())
        actual.append(plant.actual.copy())
        reason = terminal_reason(case, m, plant.state)
        if (tick + 1) % PERIOD == 0:
            residuals.append(plant.state - m["A"] @ observed - m["B"] @ plant.applied)
        if reason:
            break
    trace = np.column_stack(
        [states[1:], raw, applied, actual, plant._dist[: plant.tick]]
    )
    result = metrics(case, m, states, raw, applied, actual)
    bounds = m["state_bounds"]
    crossed = (plant.state < bounds[:, 0]) | (plant.state > bounds[:, 1])
    excess = np.abs(np.asarray(residuals)) > m["W"] + 1e-10
    result.update(
        case_id=case.case_id,
        task=case.task,
        policy=mode,
        dynamics=dynamics,
        lag=lag,
        integrator="midpoint"
        if common_midpoint or dynamics == "nonlinear"
        else "exact",
        queries=queries,
        exit_axes=[k for k, v in zip(NAMES, crossed) if v],
        outside_W_by_axis=np.sum(excess, axis=0).tolist(),
        intervals=len(excess),
        outside_W=int(np.count_nonzero(excess.any(axis=1))),
        trace_sha256=digest(trace),
    )
    return result, trace


def equality_check(rows, old):
    # Check the pre-existing diagonal factorial cells against the original archive.
    previous = {(r["case_id"], r["method"], r["plant"]): r for r in old["episodes"]}
    for r in rows:
        if (r["dynamics"] == "nonlinear") != r["lag"]:
            continue
        prior = previous[
            r["case_id"], r["policy"], "nonlinear" if r["lag"] else "matched"
        ]
        for key in ("success", "steps", "terminal", "exit_axes", "violation_events"):
            if prior[key] != r[key]:
                raise AssertionError((r["case_id"], key, prior[key], r[key]))
        np.testing.assert_allclose(
            prior["terminal_error"], r["terminal_error"], rtol=0, atol=1e-8
        )


def impulse(case, trace):
    """Partition the original midpoint integrator's realized angular and lateral impulse."""
    # Contributions sum to the measured change in angular/horizontal speed until exit.
    x0 = np.asarray(case.x0)
    before = np.vstack((x0, trace[:-1, :6]))
    prior_act = np.vstack((np.zeros(2), trace[:-1, 10:12]))
    applied = trace[:, 8:10]
    load = trace[:, 12:15]
    decay = np.exp(-PHYSICS_DT / (2 * ROTOR_LAG))
    mid_force = applied + (prior_act - applied) * decay
    a0 = (
        np.asarray([_accelerations("rotor", x, f) for x, f in zip(before, prior_act)])
        + load
    )
    mid = before + 0.5 * PHYSICS_DT * np.column_stack((before[:, 3:], a0))
    gain = 2 * LEVER / INERTIA_Y
    alpha_cmd = gain * (applied[:, 1] - applied[:, 0])
    alpha_lag = gain * np.diff(mid_force - applied, axis=1)[:, 0]
    theta, vx, omega = mid[:, 2], mid[:, 3], mid[:, 5]
    ax_linear = G * theta
    ax_geom = (
        G * (np.sin(theta) - theta) + 2 * applied.sum(axis=1) * np.sin(theta) / MASS
    )
    ax_lag = 2 * (mid_force - applied).sum(axis=1) * np.sin(theta) / MASS
    breakdown = np.column_stack(
        (
            alpha_cmd,
            alpha_lag,
            -0.014 * omega * abs(omega),
            load[:, 2],
            ax_linear,
            ax_geom,
            ax_lag,
            -0.045 * vx * abs(vx),
            load[:, 0],
        )
    )
    nominal_next = before[:, [5, 3]] + PHYSICS_DT * np.column_stack(
        (breakdown[:, :4].sum(axis=1), breakdown[:, 4:].sum(axis=1))
    )
    np.testing.assert_allclose(nominal_next, trace[:, [5, 3]], rtol=0, atol=3e-12)
    return breakdown * PHYSICS_DT


def engineering_row(case, r, trace):
    """Reconstruct the final 150 ms (or less) before first crossing, with the correct sign."""
    names = NAMES
    m = frozen_model("rotor")
    last = trace[-1, :6]
    bounds = m["state_bounds"]
    axes = [k for k, (v, lo, hi) in enumerate(zip(last, *bounds.T)) if v < lo or v > hi]
    start = max(0, len(trace) - PERIOD)
    window_x = np.array(case.x0) if start == 0 else trace[start - 1, :6]
    cont = impulse(case, trace)
    d = np.sum(cont[start:], axis=0)
    torque_cmd = 2 * LEVER * (trace[start:, 9] - trace[start:, 8])
    torque_act = 2 * LEVER * (trace[start:, 11] - trace[start:, 10])
    installs = [v["install_tick"] for v in r["logs"] if v.get("delivered", False)]
    side = np.sign(last[axes[0]] - bounds[axes[0]].mean()) if axes else 0
    # Optimistic stopping distance if the largest possible opposing angular
    # acceleration inside the envelope were applied instantly.
    max_decel = PITCH_LIMIT / INERTIA_Y + 0.014 * m["state_bounds"][5, 1] ** 2 + 0.13
    stopping_margin = None
    if axes == [2]:
        remaining_angle = m["state_bounds"][2, 1] - side * window_x[2]
        stopping_margin = remaining_angle - max(0.0, side * window_x[5]) ** 2 / (
            2 * max_decel
        )
    return {
        "case_id": case.case_id,
        "task": case.task,
        "policy": r["method"],
        "order": r["order"],
        "budget_ms": r["budget_ms"],
        "time_s": len(trace) * PHYSICS_DT,
        "exit_axes": "/".join(names[i] for i in axes),
        "side": int(side),
        "installed_queues": len(installs),
        "last_install_s": None if not installs else installs[-1] * PHYSICS_DT,
        "boundary_interval_s": len(trace[start:]) * PHYSICS_DT,
        "optimistic_pitch_stopping_margin_rad": stopping_margin,
        "pitch_start_rad": window_x[2],
        "pitch_exit_rad": last[2],
        "pitch_rate_start": window_x[5],
        "pitch_rate_exit": last[5],
        "vx_start": window_x[3],
        "vx_exit": last[3],
        "commanded_angular_impulse": d[0],
        "angular_impulse_from_lag": d[1],
        "angular_impulse_from_drag": d[2],
        "angular_impulse_from_load": d[3],
        "vx_impulse_g_times_pitch": d[4],
        "vx_impulse_geometry_and_collective": d[5],
        "vx_impulse_from_lag": d[6],
        "vx_impulse_drag": d[7],
        "vx_impulse_load": d[8],
        "opposite_torque_sign_ticks": int(
            np.count_nonzero(torque_act * torque_cmd < -1e-10)
        ),
        "window_ticks": len(torque_cmd),
    }


def timed_failure_diagnosis():
    case_by_id = {c.case_id: c for c in frozen_cases() if c.robot == "rotor"}
    result = []
    with (
        gzip.open(ARCHIVE / "episodes.jsonl.gz", "rt") as f,
        np.load(ARCHIVE / "waveforms.npz") as traces,
    ):
        for line in f:
            r = json.loads(line)
            if r["case_id"] in case_by_id and r["method"] in POLICIES:
                result.append(
                    engineering_row(
                        case_by_id[r["case_id"]], r, traces[r["trace_sha256"]]
                    )
                )
    return result


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def run(out, workers):
    out.mkdir(exist_ok=True, parents=True)
    cases = [c for c in frozen_cases() if c.robot == "rotor"]
    jobs = [
        (c, p, d, k, False)
        for c in cases
        for p in POLICIES
        for d in KINDS
        for k in (False, True)
    ]
    sensitivity = [
        (c, p, "linear", k, True)
        for c in cases
        for p in POLICIES
        for k in (False, True)
    ]
    jobs.extend(sensitivity)
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            result = list(pool.map(run_episode, jobs))
    else:
        result = list(map(run_episode, jobs))
    sensitivity_rows = [r for r, _ in result[-len(sensitivity) :]]
    rows = [r for r, _ in result[: -len(sensitivity)]]
    baseline = {
        (r["case_id"], r["policy"], r["lag"]): r
        for r in rows
        if r["dynamics"] == "linear"
    }
    check = []
    for r in sensitivity_rows:
        prior = baseline[r["case_id"], r["policy"], r["lag"]]
        check.append(
            {
                "case_id": r["case_id"],
                "policy": r["policy"],
                "lag": r["lag"],
                "exact_success": prior["success"],
                "midpoint_success": r["success"],
                "exact_terminal": prior["terminal"],
                "midpoint_terminal": r["terminal"],
                "exact_first_axis": "/".join(prior["exit_axes"]),
                "midpoint_first_axis": "/".join(r["exit_axes"]),
                "exact_steps": prior["steps"],
                "midpoint_steps": r["steps"],
            }
        )
    save_csv(out / "integrator_sensitivity.csv", check)
    equality_check(rows, json.loads((ARCHIVE / "immediate.json").read_text()))
    groups = []
    for p in POLICIES:
        for dyn in KINDS:
            for lag in (False, True):
                subset = [
                    r
                    for r in rows
                    if (r["policy"], r["dynamics"], r["lag"]) == (p, dyn, lag)
                ]
                axes = Counter(k for r in subset for k in r["exit_axes"])
                thresholds = frozen_model("rotor")["thresholds"]
                missed = Counter(
                    k
                    for r in subset
                    if r["terminal"] == "finished"
                    for k, v, t in zip(NAMES, r["hold_max_error"], thresholds)
                    if v > t
                )
                groups.append(
                    {
                        "policy": p,
                        "dynamics": dyn,
                        "lag": lag,
                        "n": len(subset),
                        "successes": sum(r["success"] for r in subset),
                        "exits": sum(r["terminal"] == "envelope" for r in subset),
                        "pitch_exits": axes["pitch"],
                        "vx_exits": axes["vx"],
                        "pitch_rate_exits": axes["pitch_rate"],
                        "other_exits": sum(
                            v
                            for k, v in axes.items()
                            if k not in ("vx", "pitch", "pitch_rate")
                        ),
                        "completion_dwell_misses": dict(missed),
                        "outside_W": sum(r["outside_W"] for r in subset),
                        "intervals": sum(r["intervals"] for r in subset),
                    }
                )
    save_csv(out / "factorial.csv", groups)
    timed = timed_failure_diagnosis()
    save_csv(out / "deadline_first_exit.csv", timed)
    np.savez_compressed(out / "traces.npz", **{r["trace_sha256"]: t for r, t in result})
    with gzip.open(out / "episodes.jsonl.gz", "wt") as stream:
        for row in [*rows, *sensitivity_rows]:
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    write_json(
        out / "manifest.json",
        {
            "cases": len(cases),
            "episodes": len(rows),
            "source_design_sha256": hashlib.sha256(
                (INPUT / "design.json").read_bytes()
            ).hexdigest(),
            "source_archive_sha256": hashlib.sha256(
                (ARCHIVE / "episodes.jsonl.gz").read_bytes()
            ).hexdigest(),
            "immediate_delivery": True,
            "motor_lag_s": ROTOR_LAG,
            "step_s": PHYSICS_DT,
            "held_command_s": PHYSICS_DT * PERIOD,
            "columns": [
                *NAMES,
                "raw_front",
                "raw_rear",
                "applied_front",
                "applied_rear",
                "actual_front",
                "actual_rear",
                "gust_x",
                "gust_z",
                "gust_pitch",
            ],
            "cases_per_group": len(cases),
            "linear_integrator_sensitivity_episodes": len(sensitivity_rows),
            "old_diagonal_episodes_verified": len(rows) // 2,
            "original_deadline_episodes_explained": len(timed),
        },
    )
    for group in groups:
        print(group)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.out, args.workers)
