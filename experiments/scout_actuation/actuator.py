"""Sampled wheel-speed governor for the unchanged Scout MuJoCo plant.

This is a simulation-state feedback controller, not a PACES certificate and
not a hardware safety proof.  A separate MjData evaluates candidate velocity
servo commands one tick ahead.  The measured plant state, actuator parameters,
contact model and integration settings are never changed by this module.

The high-level interface remains two side references.  Four independently
driven wheel servos are needed: equal front/rear commands need not admit equal
acceleration bounds under unequal contact loads.  All compared planners must
share this governor and account for its wall/CPU time and prediction steps.
"""
from dataclasses import dataclass
from time import perf_counter, process_time

import mujoco
import numpy as np


@dataclass(frozen=True)
class ActuationResult:
    motor_targets_mps: np.ndarray
    predicted_wheel_speeds_mps: np.ndarray
    desired_wheel_speeds_mps: np.ndarray
    prediction_steps: int
    iterations: int
    converged: bool
    feasible: bool
    predicted_speed_excess_mps: float
    predicted_acceleration_excess_mps2: float
    wall_seconds: float
    cpu_seconds: float


class SampledWheelGovernor:
    """Invert the existing four velocity servos with measured-state feedback.

    ``command`` only reads ``robot`` and returns four physical velocity targets.
    The caller applies them using the unchanged actuators, then takes exactly
    one ordinary MuJoCo step.  ``desired_next_mps`` optionally supplies a
    continuous reference derived from the high-level predicted wheel states;
    without it the governor rate-limits pursuit of the side reference.  Queue
    exhaustion must call the same interface with a zero reference.

    Newton iterations and finite differences use a copied state, including
    solver warm starts, but never alter the measured state's qvel or qacc.
    A failed inverse is returned with ``feasible=False``; it is not silently
    counted as a safe action.  Feasibility refers only to this exact sampled
    simulation model, not intersample maxima or uncertain physical hardware.
    """

    def __init__(self, robot, *, speed_limit=.75, acceleration_limit=1.,
                 reference_speed_reserve=.05, acceleration_reserve=.005, residual_tolerance=1e-7,
                 finite_difference=1e-4, maximum_iterations=12):
        if speed_limit != .75 or acceleration_limit != 1.:
            raise ValueError("this registered controller preserves .75 m/s and 1 m/s²")
        if not 0 < acceleration_reserve < acceleration_limit:
            raise ValueError("a positive internal numerical reserve is required")
        if not 0 <= reference_speed_reserve < speed_limit:
            raise ValueError("invalid internal reference speed reserve")
        if residual_tolerance <= 0 or finite_difference <= 0 or maximum_iterations < 1:
            raise ValueError("invalid inverse solver settings")
        self.speed_limit = float(speed_limit)
        self.acceleration_limit = float(acceleration_limit)
        self.reference_speed_reserve = float(reference_speed_reserve)
        self.acceleration_reserve = float(acceleration_reserve)
        self.residual_tolerance = float(residual_tolerance)
        self.finite_difference = float(finite_difference)
        self.maximum_iterations = int(maximum_iterations)
        self.reset(robot)

    def reset(self, robot):
        self._model = robot.model
        self._shadow = mujoco.MjData(robot.model)
        self._eye = np.eye(4)

    @staticmethod
    def _four(values):
        values = np.asarray(values, dtype=float)
        if values.shape == (2,):
            values = np.repeat(values, 2)
        if values.shape != (4,) or not np.isfinite(values).all():
            raise ValueError("expected two side or four wheel finite speeds")
        return values

    def command(self, robot, target_mps, *, desired_next_mps=None):
        wall_start, cpu_start = perf_counter(), process_time()
        if robot.model is not self._model:
            raise ValueError("reset the governor before changing the plant model")
        reference = np.clip(self._four(target_mps), -self.speed_limit, self.speed_limit)
        current = robot.data.qvel[robot._wheels].copy() * robot.radius
        max_delta = (self.acceleration_limit-self.acceleration_reserve) * robot.dt
        requested = reference if desired_next_mps is None else self._four(desired_next_mps)
        # A velocity target at the physical speed limit leaves no positive
        # servo-torque headroom to oppose contact-induced deceleration.  This
        # common internal reference reserve does not relax either constraint.
        reference_limit = self.speed_limit-self.reference_speed_reserve
        requested = np.clip(requested, -reference_limit, reference_limit)
        desired = np.clip(current + np.clip(requested-current, -max_delta, max_delta),
                          -self.speed_limit+1e-7, self.speed_limit-1e-7)
        calls = 0

        def predict(target):
            nonlocal calls
            mujoco.mj_copyData(self._shadow, robot.model, robot.data)
            self._shadow.ctrl[robot._drives] = target / robot.radius
            mujoco.mj_step(robot.model, self._shadow)
            calls += 1
            return self._shadow.qvel[robot._wheels].copy() * robot.radius

        command = np.clip(current, -self.speed_limit, self.speed_limit)
        predicted = predict(command)
        iterations = 0
        jacobian = None
        for iterations in range(1, self.maximum_iterations+1):
            residual = desired-predicted
            if np.max(np.abs(residual)) <= self.residual_tolerance:
                break
            if jacobian is None:
                jacobian = np.column_stack([
                    (predict(command+self.finite_difference*self._eye[i])-predicted)
                    / self.finite_difference for i in range(4)])
            # Least squares is robust to temporary actuator saturation.  The
            # local trust interval avoids crossing many contact active sets.
            delta = np.linalg.lstsq(jacobian, residual, rcond=1e-5)[0]
            delta = np.clip(delta, -.03, .03)
            old_error = float(residual @ residual)
            for alpha in (1., .5, .25, .125, .0625):
                candidate = np.clip(command+alpha*delta, -self.speed_limit, self.speed_limit)
                candidate_prediction = predict(candidate)
                candidate_residual = desired-candidate_prediction
                if float(candidate_residual @ candidate_residual) < old_error:
                    command, predicted = candidate, candidate_prediction
                    # Reuse this SAME-STATE local Jacobian while its contraction
                    # is strong. Every trial still receives a full discrete
                    # physical prediction at the unchanged residual tolerance.
                    # No derivative or numerical state crosses control ticks.
                    if float(candidate_residual @ candidate_residual) > .25*old_error:
                        jacobian = None
                    break
            else:
                jacobian = None

        speed_excess = max(0., float(np.max(np.abs(predicted)))-self.speed_limit)
        acceleration_excess = max(0., float(np.max(np.abs(predicted-current)))/robot.dt
                                 - self.acceleration_limit)
        converged = bool(np.max(np.abs(desired-predicted)) <= self.residual_tolerance)
        feasible = bool(speed_excess <= 1e-10 and acceleration_excess <= 1e-10)
        return ActuationResult(command, predicted, desired, calls, iterations,
            converged, feasible, speed_excess, acceleration_excess,
            perf_counter()-wall_start, process_time()-cpu_start)
