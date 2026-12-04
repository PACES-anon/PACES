"""Level, vertical quadrotor simulation for the common variable-horizon tasks.

World z points up. The state is [height (m), vertical velocity (m/s)]. All four
motors receive equal commands. On this invariant subsystem the X mixer gives
zero roll, pitch and yaw torque. Lateral motion and attitude are held fixed.
"""
from dataclasses import dataclass
from math import cos, expm1, pi, sin
from numbers import Integral

import numpy as np


DT = 0.005                     # Physical integration / actuator clock, s.
G = 9.81                       # Gravity, m/s^2.
MASS_KG = 1.0
ARM_M = 0.20
REACTION_ARM_M = 0.016
MOTOR_MIN_N = 0.0
MOTOR_MAX_N = 4.905
HOVER_MOTOR_N = MASS_KG * G / 4.0
COMMAND_MIN_N = 1.7025         # Shared study envelope (inside the physical box).
COMMAND_MAX_N = 3.2025
MOTOR_TAU_S = 0.035
DRAG_PER_M = 0.025             # Acceleration from drag: -c v |v|.
DISTURBANCE_BOUND_MPS2 = 0.18
REFERENCE_START_S = 0.4
REFERENCE_DURATION_S = 2.4
BASE_HEIGHT_M = 1.50
REFERENCE_TRAVEL_M = 0.45
TASKS = ("altitude_hold", "moving_capture")

# Same ordering and signs as the motor-bounded four-rotor benchmark.
_MOTOR_XY = ARM_M / np.sqrt(2.0) * np.array([[1, 1], [-1, 1], [-1, -1], [1, -1]])
MIX = np.vstack(
    [np.ones(4), _MOTOR_XY[:, 1], -_MOTOR_XY[:, 0], REACTION_ARM_M * np.array([1, -1, 1, -1])]
)


@dataclass(frozen=True)
class Case:
    case_id: str
    task: str
    z0: float
    v0: float
    seed: int
    reference_direction: int
    gust_sign: int
    phase_rad: float
    gust_shift_s: float


def cases():
    """Return the frozen six initial conditions for each of the two tasks.

    Both tasks reuse each initial state and gust program, including both
    vertical gust polarities. No randomness is consumed while stepping a run.
    """
    states = ((0.96, -0.12), (1.03, 0.13), (1.23, -0.17),
              (1.79, 0.17), (1.98, -0.13), (2.04, 0.12))
    result = []
    for task in TASKS:
        for i, (height, speed) in enumerate(states):
            seed = 2026111100 + i
            rng = np.random.default_rng(seed)
            result.append(Case(f"{task}-{i + 1:02}", task, height, speed, seed,
                               1 if i % 2 == 0 else -1, 1 if i in (0, 1, 5) else -1,
                               float(rng.uniform(-pi, pi)), float(rng.uniform(-0.17, 0.17))))
    return tuple(result)


def reference(case, t):
    """Return [..., 2] world-frame [height, velocity] for time t in seconds.

    The moving intercept uses a minimum-jerk position profile with analytic
    velocity. At t=2.8 s it stops at the final height and holds indefinitely.
    """
    time = np.asarray(t, dtype=float)
    if not np.all(np.isfinite(time)):
        raise ValueError("reference time must be finite")
    if case.task == "altitude_hold":
        return np.stack((np.full_like(time, BASE_HEIGHT_M), np.zeros_like(time)), axis=-1)
    if case.task != "moving_capture":
        raise ValueError(f"Unknown task: {case.task}")
    u = np.clip((time - REFERENCE_START_S) / REFERENCE_DURATION_S, 0.0, 1.0)
    travel = case.reference_direction * REFERENCE_TRAVEL_M
    height = BASE_HEIGHT_M + travel * u**3 * (10 + u * (-15 + 6 * u))
    speed = travel * 30 / REFERENCE_DURATION_S * (u * (1.0 - u))**2
    return np.stack((height, speed), axis=-1)


def _gust_pulse(t, center, width):
    u = (t - center) / width
    return 0.5 * (1.0 + cos(2.0 * pi * u)) if abs(u) < 0.5 else 0.0


def disturbance(case, tick):
    """Prescribed upward external acceleration (m/s²) held over absolute tick.

    Sample at the midpoint of the 5 ms interval [tick, tick+1). Three
    nonoverlapping gusts and two bounded oscillations remain within ±0.18.
    """
    if not isinstance(tick, Integral) or tick < 0:
        raise ValueError("physical tick must be a nonnegative integer")
    t = (tick + 0.5) * DT
    shifted = t - case.gust_shift_s
    gust = (0.130 * _gust_pulse(shifted, 0.84, 0.78)
            - 0.120 * _gust_pulse(shifted, 2.16, 0.86)
            + 0.095 * _gust_pulse(shifted, 3.82, 0.76))
    ripple = 0.030 * sin(2.0 * pi * 0.59 * t + case.phase_rad)
    ripple += 0.020 * sin(2.0 * pi * 1.17 * t - case.phase_rad)
    return case.gust_sign * (gust + ripple)


def motors_from_acceleration(acceleration):
    """Unclipped requested motor forces (N) for a net upward acceleration (m/s²)."""
    value = float(acceleration)
    if not np.isfinite(value):
        raise ValueError("requested acceleration must be finite")
    return np.full(4, MASS_KG * (G + value) / 4.0)


def wrench(motors):
    """Map [..., 4] motor forces (N) to [thrust (N), roll/pitch/yaw torque (N·m)]."""
    values = np.asarray(motors, dtype=float)
    if values.ndim == 0 or values.shape[-1] != 4:
        raise ValueError("expected four motor forces on the final axis")
    return values @ MIX.T


class Plant:
    """A 5 ms physical clock, independent of planner completion or dispatch.

    raw_motor_n is the requested force. accepted_motor_n applies the shared
    command envelope. motor_n is the true lagged force at the end of the tick.
    matched=True disables lag and drag only; external acceleration is retained.
    """

    def __init__(self, case, *, matched=False, acceleration_samples=None):
        self.case = case
        self.acceleration_samples = acceleration_samples
        self.matched = matched
        self.tick = 0
        self.state = np.array([case.z0, case.v0], dtype=float)
        self.motor_n = np.full(4, HOVER_MOTOR_N)
        self.raw_motor_n = self.motor_n.copy()
        self.accepted_motor_n = self.motor_n.copy()
        self.external_acceleration = 0.0

    @property
    def time(self):
        return self.tick * DT

    def step(self, motors):
        """Apply one requested motor vector and advance the simulation one tick."""
        raw = np.asarray(motors, dtype=float)
        if raw.shape != (4,) or not np.all(np.isfinite(raw)):
            raise ValueError("expected four finite motor commands")
        if np.ptp(raw) > 1e-9:
            raise ValueError("vertical flight requires equal thrust commands on all four motors")
        self.raw_motor_n = raw.copy()
        target = np.clip(raw, COMMAND_MIN_N, COMMAND_MAX_N)
        self.accepted_motor_n = target
        self.external_acceleration = (disturbance(self.case, self.tick) if self.acceleration_samples is None
                                      else float(self.acceleration_samples[self.tick]))
        height, speed = self.state
        acc = target.sum() / MASS_KG - G + self.external_acceleration
        if self.matched:
            velocity_increment = acc * DT
            height_increment = speed * DT + 0.5 * acc * DT**2
            self.motor_n = target.copy()
        else:
            # f(s) = target + (old_force-target) exp(-s/tau). Both force
            # moments are integrated exactly for a held target. Drag is added
            # at the midpoint of the tick, using a midpoint velocity predictor.
            difference = self.motor_n - target
            transient = difference.sum() / MASS_KG
            integral = -MOTOR_TAU_S * expm1(-DT / MOTOR_TAU_S)
            half_integral = -MOTOR_TAU_S * expm1(-0.5 * DT / MOTOR_TAU_S)
            initial_drag = -DRAG_PER_M * speed * abs(speed)
            mid_speed = speed + 0.5 * DT * (acc + initial_drag) + transient * half_integral
            acc -= DRAG_PER_M * mid_speed * abs(mid_speed)
            velocity_increment = acc * DT + transient * integral
            height_increment = (speed * DT + 0.5 * acc * DT**2
                                + transient * MOTOR_TAU_S * (DT - integral))
            self.motor_n = self.motor_n + (target - self.motor_n) * (integral / MOTOR_TAU_S)
        self.state = np.array([height + height_increment, speed + velocity_increment])
        self.tick += 1
        return self.state.copy()
