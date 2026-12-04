"""Frozen planar flight and horizontal two-link robot tasks for variable-horizon planning.

Positions, joint and body angles, velocities, and forces use SI units.
The sampled linear model is used by all planners.  The simulation integrates a
different nonlinear plant at 5 ms with actuator lag and frozen external loads.
"""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, exp, sin, sqrt

import numpy as np
from scipy.linalg import expm, solve_discrete_are


CONTROL_DT = 0.15
PHYSICS_DT = 0.005
DURATION = 6.0
HOLD = 0.5
HORIZON_CAP = 24
TICKS = round(DURATION / PHYSICS_DT)
PERIOD = round(CONTROL_DT / PHYSICS_DT)
G = 9.81
MASS = 1.0
HOVER = MASS * G / 4
LEVER = 0.20 / sqrt(2.0)
INERTIA_Y = 0.020
# Independent engineering command envelope in sum/difference motor coordinates.
# One corner has [u_front,u_rear]=[0,.75] N. Both wrench limits are attainable.
PAIR_LIMIT = 0.75
COLLECTIVE_MARGIN = 2 * PAIR_LIMIT
PITCH_LIMIT = 2 * LEVER * PAIR_LIMIT
ARM_LIMITS = np.array([1.8, 0.72])
ARM_LENGTHS = (0.46, 0.36)
ARM_MASSES = (1.15, 0.82)
ARM_DAMPING = np.array([0.08, 0.045])
ROTOR_LAG = 0.035
ARM_LAG = 0.025
SATURATION_FRACTION = 0.95
LIMIT_TOL = 1.0e-6
TASKS = ("rotor_brake", "rotor_intercept", "arm_reach", "arm_intercept")


@dataclass(frozen=True)
class Case:
    case_id: str
    robot: str
    task: str
    seed: int
    x0: tuple
    direction: int


def arm_inertia(q2):
    """Mass matrix of uniform slender links, revolute joints, horizontal plane."""
    l1, l2 = ARM_LENGTHS
    m1, m2 = ARM_MASSES
    c1, c2 = l1 / 2, l2 / 2
    i1, i2 = m1 * l1**2 / 12, m2 * l2**2 / 12
    b = m2 * l1 * c2
    d = i2 + m2 * c2**2
    return np.array(
        [
            [i1 + m1 * c1**2 + m2 * l1**2 + d + 2 * b * cos(q2), d + b * cos(q2)],
            [d + b * cos(q2), d],
        ]
    )


def _sample(A, B, dt):
    nx, nu = B.shape
    augmented = np.zeros((nx + nu, nx + nu))
    augmented[:nx, :nx] = A
    augmented[:nx, nx:] = B
    sampled = expm(augmented * dt)
    return sampled[:nx, :nx], sampled[:nx, nx:]


@lru_cache(maxsize=2)
def get_model(robot):
    if robot == "rotor":
        nx = 6
        ac, bc = np.zeros((nx, nx)), np.zeros((nx, 2))
        ac[:3, 3:] = np.eye(3)
        ac[3, 2] = G
        bc[4] = [2 / MASS, 2 / MASS]
        bc[5] = [-2 * LEVER / INERTIA_Y, 2 * LEVER / INERTIA_Y]
        xlimits = [
            (-3.0, 3.0),
            (0.25, 3.0),
            (-0.75, 0.75),
            (-2.8, 2.8),
            (-2.0, 2.0),
            (-3.8, 3.8),
        ]
        ulim = [0.75, 0.75]
        w = [0.0016, 0.0016, 0.0016, 0.019, 0.019, 0.023]
        q = [0.72, 0.75, 0.19, 0.25, 0.25, 0.065]
        r = [0.13, 0.13]
        lqr_q = [4, 6, 3, 2, 2, 0.35]
        lqr_r = [0.95, 0.95]
        tol = [0.13, 0.10, 0.14, 0.19, 0.16, 0.30]
        C = [[1, 1], [-1, -1], [-1, 1], [1, -1]]
        d = [PAIR_LIMIT] * 4
    elif robot == "arm":
        nx = 4
        ac, bc = np.zeros((nx, nx)), np.zeros((nx, 2))
        ac[:2, 2:] = np.eye(2)
        inverse = np.linalg.inv(arm_inertia(0.55))
        ac[2:, 2:] = -inverse @ np.diag(ARM_DAMPING)
        bc[2:] = inverse
        xlimits = [(-1.9, 1.9), (-1.55, 1.55), (-3.0, 3.0), (-3.5, 3.5)]
        ulim = ARM_LIMITS
        w = [0.0018, 0.0025, 0.023, 0.030]
        q = [0.75, 0.72, 0.17, 0.15]
        r = [0.18, 0.20]
        lqr_q = [6, 5, 1.2, 0.9]
        lqr_r = [0.9, 1.1]
        tol = [0.09, 0.09, 0.18, 0.18]
        C, d = [], []
    else:
        raise ValueError(f"Unknown robot {robot}")
    A, B = _sample(ac, bc, CONTROL_DT)
    A_tick, B_tick = _sample(ac, bc, PHYSICS_DT)
    p = solve_discrete_are(A, B, np.diag(lqr_q), np.diag(lqr_r))
    K = -np.linalg.solve(np.diag(lqr_r) + B.T @ p @ B, B.T @ p @ A)
    return dict(
        robot=robot,
        A=A,
        B=B,
        Ac=ac,
        Bc=bc,
        A_tick=A_tick,
        B_tick=B_tick,
        K=K,
        W=np.asarray(w),
        state_bounds=np.array(xlimits),
        input_bounds=np.column_stack((-np.asarray(ulim), ulim)),
        C_u=np.array(C, dtype=float).reshape(-1, 2),
        d_u=np.asarray(d, dtype=float),
        q=np.asarray(q),
        r=np.asarray(r),
        cap=HORIZON_CAP,
        dt=CONTROL_DT,
        dt_physics=PHYSICS_DT,
        duration=DURATION,
        hold=HOLD,
        thresholds=np.asarray(tol),
    )


def cases():
    """Separate seed family with six mirrored-envelope draws per task and robot."""
    result = []
    for task in TASKS:
        robot = task.split("_", 1)[0]
        offset = 0 if robot == "rotor" else 100
        for i in range(6):
            seed = 401701 + offset + i
            rng = np.random.default_rng(seed)
            direction = 1 if i % 2 == 0 else -1
            if robot == "rotor":
                # Approach from both sides with outward momentum, and split
                # starts above/below the target to load the collective channel.
                x0 = (
                    direction * rng.uniform(0.72, 1.20),
                    1.5 + (-1 if i < 3 else 1) * rng.uniform(0.35, 0.62),
                    direction * rng.uniform(0.04, 0.12),
                    direction * rng.uniform(0.28, 0.60),
                    (-1 if i < 3 else 1) * rng.uniform(0.08, 0.26),
                    direction * rng.uniform(0.03, 0.14),
                )
            else:
                # Both links move. Relative elbow position spans configurations
                # on both sides of the predictor's 0.55 rad nominal geometry.
                x0 = (
                    0.1 + direction * rng.uniform(0.62, 1.0),
                    0.55 - direction * rng.uniform(0.46, 0.78),
                    direction * rng.uniform(0.13, 0.43),
                    -direction * rng.uniform(0.14, 0.36),
                )
            result.append(
                Case(f"{task}-{i + 1:02}", robot, task, seed, tuple(x0), direction)
            )
    return tuple(result)


def reference(case, t):
    """Known quintic interception reference continuing as a fixed terminal pose."""
    t = np.asarray(t, dtype=float)
    u = np.clip((t - 0.45) / 2.55, 0.0, 1.0)
    s = u**3 * (10 + u * (-15 + 6 * u))
    v = 30 / 2.55 * u**2 * (1.0 - u) ** 2
    zero = np.zeros_like(t)
    if case.robot == "rotor":
        dx, dz = (
            (-case.direction * 0.74, 0.27)
            if case.task == "rotor_intercept"
            else (0.0, 0.0)
        )
        return np.stack((dx * s, 1.5 + dz * s, zero, dx * v, dz * v, zero), axis=-1)
    dq1, dq2 = (
        (-case.direction * 0.48, case.direction * 0.38)
        if case.task == "arm_intercept"
        else (0.0, 0.0)
    )
    return np.stack((0.10 + dq1 * s, 0.55 + dq2 * s, dq1 * v, dq2 * v), axis=-1)


def disturbances(case):
    """Bounded acceleration programs [ax,az,alpha] or [alpha1,alpha2] by absolute tick."""
    t = (np.arange(TICKS) + 0.5) * PHYSICS_DT
    amplitudes = (
        np.array([0.105, 0.095, 0.13])
        if case.robot == "rotor"
        else np.array([0.12, 0.15])
    )
    rng = np.random.default_rng(case.seed + 100003)
    phases = rng.uniform(-np.pi, np.pi, (2, len(amplitudes)))
    return amplitudes * (
        0.57 * np.sin(2 * np.pi * t[:, None] * 0.69 + phases[0])
        + 0.43 * np.sin(2 * np.pi * t[:, None] * 1.21 + phases[1])
    )


def actuator_commands(robot, u):
    u = np.asarray(u, dtype=float)
    if robot == "rotor":
        return HOVER + u[..., [0, 1, 1, 0]]
    if robot == "arm":
        return u.copy()
    raise ValueError(robot)


def physical_output(robot, u):
    """[f0,f1,f2,f3,collective thrust,pitch torque] or [shoulder,elbow torque]."""
    u = np.asarray(u, dtype=float)
    if robot == "arm":
        return actuator_commands(robot, u)
    motors = actuator_commands(robot, u)
    return np.concatenate(
        (
            motors,
            motors.sum(axis=-1, keepdims=True),
            (2 * LEVER * (u[..., 1] - u[..., 0]))[..., None],
        ),
        axis=-1,
    )


def _accelerations(robot, x, act):
    if robot == "rotor":
        total = 4 * HOVER + 2 * sum(act)
        angle = x[2]
        d = x[3:]
        return np.array(
            [
                total * sin(angle) / MASS,
                total * cos(angle) / MASS - G,
                2 * LEVER * (act[1] - act[0]) / INERTIA_Y,
            ]
        ) - np.array([0.045, 0.035, 0.014]) * d * abs(d)
    q2 = x[1]
    w1, w2 = x[2:]
    b = ARM_MASSES[1] * ARM_LENGTHS[0] * ARM_LENGTHS[1] / 2 * sin(q2)
    coriolis = np.array([-b * (2 * w1 * w2 + w2 * w2), b * w1 * w1])
    return np.linalg.solve(
        arm_inertia(q2),
        act - coriolis - ARM_DAMPING * x[2:] - 0.012 * x[2:] * abs(x[2:]),
    )


class Plant:
    def __init__(self, case, model, disturbance_samples):
        self.robot = case.robot
        self.model = model
        self.state = np.asarray(case.x0, dtype=float).copy()
        self.tick = 0
        self.raw = np.zeros(2)
        self.actual = np.zeros(2)
        self.applied = np.zeros(2)
        self._dist = np.asarray(disturbance_samples)
        if self._dist.shape != (TICKS, len(self.state) // 2) or not np.all(
            np.isfinite(self._dist)
        ):
            raise ValueError("Invalid disturbance program")
        tau = ROTOR_LAG if self.robot == "rotor" else ARM_LAG
        self._half_decay = exp(-PHYSICS_DT / (2 * tau))

    def step(self, u):
        self.raw = np.asarray(u, dtype=float).copy()
        if self.raw.shape != (2,) or not np.isfinite(self.raw).all():
            raise ValueError("Expected two finite actuator requests")
        if self.robot == "rotor":
            # Rotate the command into the two independent wrench bounds. Their
            # intersection also lies inside both motor envelopes.
            total, diff = np.clip(
                [self.raw.sum(), self.raw[1] - self.raw[0]], -PAIR_LIMIT, PAIR_LIMIT
            )
            self.applied = 0.5 * np.array([total - diff, total + diff])
        else:
            self.applied = np.clip(self.raw, -ARM_LIMITS, ARM_LIMITS)
        mid_force = self.applied + (self.actual - self.applied) * self._half_decay
        n = len(self.state) // 2
        y = self.state
        dist = self._dist[self.tick]
        a0 = _accelerations(self.robot, y, self.actual) + dist
        mid = y + 0.5 * PHYSICS_DT * np.r_[y[n:], a0]
        self.state = (
            y
            + PHYSICS_DT
            * np.r_[mid[n:], _accelerations(self.robot, mid, mid_force) + dist]
        )
        self.actual = self.applied + (mid_force - self.applied) * self._half_decay
        self.tick += 1
        return self.state


def terminal_reason(case, model, state):
    x = np.asarray(state)
    if not np.isfinite(x).all():
        return "nonfinite"
    if case.robot == "rotor" and x[1] <= 0:
        return "ground"
    bounds = model["state_bounds"]
    if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
        return "envelope"
    return None


def _axis_fractions(robot, inputs):
    if robot == "rotor":
        # Absolute excursions from hover for collective; pitch has zero trim.
        return (
            np.stack(
                (abs(inputs.sum(axis=1)), abs(inputs[:, 1] - inputs[:, 0])), axis=1
            )
            / PAIR_LIMIT
        )
    return abs(inputs) / ARM_LIMITS


def _events(mask):
    return int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]]))


def metrics(case, model, states, raw, applied, actual):
    """Assess complete per-tick state/input records, including the initial state."""
    states = np.asarray(states)
    signals = {
        k: np.asarray(a, dtype=float)
        for k, a in (("raw", raw), ("applied", applied), ("actual", actual))
    }
    n = len(states) - 1
    if (
        n < 1
        or states.shape != (n + 1, len(case.x0))
        or any(a.shape != (n, 2) for a in signals.values())
    ):
        raise ValueError(
            "Need initial state and one input/state sample per completed tick"
        )
    times = np.arange(n + 1) * PHYSICS_DT
    abs_error = abs(states - reference(case, times))
    hold_steps = round(HOLD / PHYSICS_DT)
    hold_errors = np.max(abs_error[-hold_steps:], axis=0)
    status = terminal_reason(case, model, states[-1])
    success = bool(
        n == TICKS and status is None and np.all(hold_errors <= model["thresholds"])
    )
    bounds = model["state_bounds"]
    out_of_bounds = np.any(
        (states[1:] < bounds[:, 0] - LIMIT_TOL)
        | (states[1:] > bounds[:, 1] + LIMIT_TOL),
        axis=1,
    )
    violations = {"state": _events(out_of_bounds)}
    for name, series in signals.items():
        ulimits = model["input_bounds"]
        over = np.any(
            (series < ulimits[:, 0] - LIMIT_TOL) | (series > ulimits[:, 1] + LIMIT_TOL),
            axis=1,
        )
        if len(model["C_u"]):
            over |= np.any(series @ model["C_u"].T > model["d_u"] + LIMIT_TOL, axis=1)
        violations[name] = _events(over)
    physical = physical_output(case.robot, signals["actual"])
    if case.robot == "rotor":
        # Physical motor box is separate from the narrower study command envelope.
        motor = np.any(
            (physical[:, :4] < -LIMIT_TOL) | (physical[:, :4] > 4.905 + LIMIT_TOL),
            axis=1,
        )
        violations["physical_motor"] = _events(motor)
        torque = float(np.max(np.abs(physical[:, 5])))
    else:
        torque = float(np.max(abs(physical)))
    fraction = _axis_fractions(case.robot, signals["actual"])
    near = fraction >= SATURATION_FRACTION
    return dict(
        steps=n,
        terminal=status or ("finished" if n == TICKS else "truncated"),
        success=success,
        terminal_error=abs_error[-1].tolist(),
        hold_max_error=hold_errors.tolist(),
        violation_events=violations,
        axis_near_ticks=near.sum(axis=0).astype(int).tolist(),
        both_near_ticks=int(np.sum(np.all(near, axis=1))),
        axis_peak_fraction=fraction.max(axis=0).tolist(),
        peak_abs_torque=torque,
        active_ticks=int(np.sum(np.max(fraction, axis=1) > 0.01)),
    )
