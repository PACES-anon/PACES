"""Wheel-limited longitudinal and yaw braking on recorded Scout Mini states.

The longitudinal axis is fixed at the observed heading. The two outputs are
signed displacement along that axis and unwrapped heading relative to a stop.
Wheel rim speeds and the previous motor speed targets are in metres/second.
"""

import csv
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.scout_mujoco import planner
from .common import Case


EXPERIMENTS = Path(__file__).resolve().parents[1]
COURSE_TIMES = (5, 10, 15, 20, 25.2, 30, 35, 40, 45)
LOOKAHEAD_S = 1.0
ACCELERATIONS = (0.4, 1.0)


def _observation_cases():
    """Reuse every first full-scan observation from the first docking batch."""
    with gzip.open(EXPERIMENTS / "scout_mujoco/data/batch1.jsonl.gz", "rt") as stream:
        for line in stream:
            episode = json.loads(line)
            if episode["mode"] == "full":
                first = episode["plans"][0]
                if first["cycle"] != 0:
                    raise ValueError("Missing first docking observation")
                yield f"dock-{episode['seed']}", first["observation"], np.zeros(3)

    with (EXPERIMENTS / "scout_return_course/data/prefix.csv").open(newline="") as stream:
        rows = {round(float(r["time_s"]), 8): r for r in csv.DictReader(stream)}
    for time_s in COURSE_TIMES:
        observed = rows[time_s]
        target = rows[round(time_s + LOOKAHEAD_S, 8)]
        state = [float(observed[k]) for k in ("x", "y", "yaw", "left_m_s", "right_m_s")]
        stop = [float(target[k]) for k in ("ref_x", "ref_y", "ref_yaw")]
        yield f"route-{time_s:04.1f}s", state, stop


def _model():
    h, track = planner.DT, planner.TRACK
    A = np.zeros((6, 6))
    A[0, 0] = A[1, 1] = 1.0
    A[0, 2:4] = (h / 2, h / 2)
    A[1, 2:4] = (-h / track, h / track)
    A[2:4, 2:4] = A[4:6, 2:4] = np.eye(2)
    B = np.zeros((6, 2))
    B[0] = (h**2 / 4, h**2 / 4)
    B[1] = (-h**2 / (2 * track), h**2 / (2 * track))
    B[2:4] = h * np.eye(2)
    B[4:6] = h / (1 - planner.RETENTION) * np.eye(2)
    return A, B


def cases():
    A, B = _model()
    limit = planner.SPEED_CAP
    lower = np.array([-np.inf, -np.inf, -limit, -limit, -limit, -limit])
    result = []
    for label, obs, stop in _observation_cases():
        heading = np.array([np.cos(obs[2]), np.sin(obs[2])])
        along = float(heading @ (np.asarray(obs[:2]) - stop[:2]))
        angle = np.arctan2(np.sin(obs[2] - stop[2]), np.cos(obs[2] - stop[2]))
        x0 = np.array([along, angle, *obs[3:5], *obs[3:5]])
        for accel in ACCELERATIONS:
            result.append(Case(
                name=f"scout-{label}-a{accel:g}",
                x0=x0, A=A, B=B, q=np.array([2., .4, .05, .05, 0., 0.]),
                r=np.full(2, .035), qf=np.array([180., 35., 3., 3., 0., 0.]),
                umin=np.full(2, -accel), umax=np.full(2, accel),
                xmin=lower, xmax=-lower,
                dt=planner.DT, first=3, cap=60, price=planner.TIME_PRICE,
            ))
    return result


def command_queue(case, controls, states):
    """Return the selected left/right motor speed targets for all plan steps."""
    if states.shape != (len(controls) + 1, 6) or controls.shape != (len(states) - 1, 2):
        raise ValueError("Expected two wheel accelerations and six states per step")
    wheels = states[:, 2:4]
    realized_acceleration = np.diff(wheels, axis=0) / case.dt
    targets = wheels[:-1] + (case.dt / (1 - planner.RETENTION)) * controls
    tol = 1e-8
    if (
        not np.isfinite(targets).all() or not np.isfinite(states).all()
        or np.max(np.abs(realized_acceleration - controls)) > tol
        or np.any(realized_acceleration < case.umin - tol)
        or np.any(realized_acceleration > case.umax + tol)
        or np.any(wheels < case.xmin[2:4] - tol)
        or np.any(wheels > case.xmax[2:4] + tol)
        or np.any(targets < case.xmin[4:6] - tol)
        or np.any(targets > case.xmax[4:6] + tol)
        or np.max(np.abs(targets - states[1:, 4:6])) > tol
    ):
        raise ArithmeticError("Scout wheel speed, acceleration or servo-command check failed")
    return targets


def envelope(case):
    """Outer bounds before constructing any horizon-specific QP.

    The wheel speed can grow by at most h*a each step and cannot exceed V.
    Integrating its lower/upper bounds by the trapezoid rule encloses wheel
    travel. Translation uses the sum and heading uses the signed difference.
    """
    h, track, cap = case.dt, planner.TRACK, case.cap
    k = np.arange(cap + 1)[:, None]
    speed_min = np.maximum(case.xmin[2:4], case.x0[2:4] + k * h * case.umin)
    speed_max = np.minimum(case.xmax[2:4], case.x0[2:4] + k * h * case.umax)
    if np.any(speed_min > speed_max):
        raise ValueError("Initial wheel speeds are outside the hard speed limits")
    zero = np.zeros((1, 2))
    def travel(speed):
        increments = (h / 2) * (speed[:-1] + speed[1:])
        return np.concatenate((zero, np.cumsum(increments, axis=0)), axis=0)

    dist_min, dist_max = travel(speed_min), travel(speed_max)
    lo = np.empty((cap + 1, 6))
    hi = np.empty_like(lo)
    lo[:, 0] = case.x0[0] + .5 * np.sum(dist_min, axis=1)
    hi[:, 0] = case.x0[0] + .5 * np.sum(dist_max, axis=1)
    lo[:, 1] = case.x0[1] + (dist_min[:, 1] - dist_max[:, 0]) / track
    hi[:, 1] = case.x0[1] + (dist_max[:, 1] - dist_min[:, 0]) / track
    lo[:, 2:4], hi[:, 2:4] = speed_min, speed_max
    command_gain = h / (1 - planner.RETENTION)
    lo[1:, 4:6] = np.maximum(case.xmin[4:6], speed_min[:-1] + command_gain * case.umin)
    hi[1:, 4:6] = np.minimum(case.xmax[4:6], speed_max[:-1] + command_gain * case.umax)
    lo[0] = hi[0] = case.x0
    # Pad accumulated floating-point operations in these fixed-size models.
    pad = 1e-12 * (cap + 1) * (1.0 + np.maximum(np.abs(lo), np.abs(hi)))
    return lo - pad, hi + pad


def audit_envelope():
    """Check all reported enclosures against rational bounds for the stored A,B.

    Work with one wheel at a time. In the binary64 model, a coordinate
    increment is exactly A_ij*(v_j+v_j')/2 plus the small term
    (B_ij-A_ij*B_jj/2)*a_j. Keeping that term covers coefficient rounding.
    """
    from fractions import Fraction as F

    def fl(value):
        return F.from_float(float(value))

    def scaled(gain, lo, hi):
        a, b = gain * lo, gain * hi
        return min(a, b), max(a, b)

    state_boxes = 0
    for case in cases():
        lo, hi = envelope(case)
        upper = list(map(fl, case.x0))
        lower = upper.copy()
        for k in range(case.cap + 1):
            if any(fl(left) > exact for left, exact in zip(lo[k], lower, strict=True)):
                raise AssertionError(f"Lower envelope is inside reachable bound at {case.name}, step {k}")
            if any(fl(right) < exact for right, exact in zip(hi[k], upper, strict=True)):
                raise AssertionError(f"Upper envelope is inside reachable bound at {case.name}, step {k}")
            state_boxes += 1
            if k == case.cap:
                break
            nxt_lo, nxt_hi = lower.copy(), upper.copy()
            for i in range(2):
                vel, cmd = 2 + i, 4 + i
                amin, amax = fl(case.umin[i]), fl(case.umax[i])
                h = fl(case.B[vel, i])
                nxt_lo[vel] = max(fl(case.xmin[vel]), lower[vel] + h * amin)
                nxt_hi[vel] = min(fl(case.xmax[vel]), upper[vel] + h * amax)
                nxt_lo[cmd] = max(fl(case.xmin[cmd]), lower[vel] + fl(case.B[cmd, i]) * amin)
                nxt_hi[cmd] = min(fl(case.xmax[cmd]), upper[vel] + fl(case.B[cmd, i]) * amax)
                for row in range(2):
                    gain = fl(case.A[row, vel]) / 2
                    travel = scaled(gain, lower[vel] + nxt_lo[vel], upper[vel] + nxt_hi[vel])
                    error = scaled(fl(case.B[row, i]) - gain * h, amin, amax)
                    nxt_lo[row] += travel[0] + error[0]
                    nxt_hi[row] += travel[1] + error[1]
            lower, upper = nxt_lo, nxt_hi
    return {"cases": len(cases()), "state_boxes": state_boxes, "coordinate_intervals": 6 * state_boxes}
