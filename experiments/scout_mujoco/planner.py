"""Identical local iLQR models for full and certified prefix horizon scans.

The effective turn width is 0.98 m from independent straight/turn development
tests on the contact plant. Its command interface in the upstream Gazebo
plugin uses 0.451 m. The 0.10 s lag approximates the observed body-speed step
response. The independent MuJoCo plant resolves contact during execution.
"""
import math

import numpy as np

from reproduction.model_prefix import solve_model_prefix


DT = 0.1
TRACK = 0.98
SPEED_CAP = 0.75
TAU = 0.10
N = 120
T_MIN = 3
MAX_ITER = 1  # The iLQR loop allows max_iter + 1 passes.
TIME_PRICE = 0.04

GOAL = np.zeros(5)
ZERO_INPUT = np.zeros(2)
Q = np.diag([2.0, 2.0, 0.4, 0.05, 0.05])
R = np.diag([0.035, 0.035])
TERMINAL = np.diag([180.0, 180.0, 35.0, 3.0, 3.0])
RETENTION = math.exp(-DT / TAU)


def commands(u):
    """Convert unconstrained inputs to left/right wheel-rim targets in m/s."""
    return SPEED_CAP * np.tanh(u)


def _motion(state, control):
    left, right = state[3:]
    tanh_left, tanh_right = math.tanh(control[0]), math.tanh(control[1])
    gain = (1.0 - RETENTION) * SPEED_CAP
    new_left = RETENTION * left + gain * tanh_left
    new_right = RETENTION * right + gain * tanh_right
    mean_left, mean_right = 0.5 * (left + new_left), 0.5 * (right + new_right)
    distance = 0.5 * DT * (mean_left + mean_right)
    turn = DT * (mean_right - mean_left) / TRACK
    mid_heading = state[2] + 0.5 * turn
    return new_left, new_right, distance, turn, math.cos(mid_heading), math.sin(mid_heading), tanh_left, tanh_right


def predict(state, control):
    """Midpoint planar pose with first-order wheel response over one DT."""
    left, right, distance, turn, cosine, sine, _, _ = _motion(state, control)
    return np.array([state[0] + distance*cosine, state[1] + distance*sine,
                     state[2] + turn, left, right])


def jacobian(model, state, control):
    """Differentiate predict in the same unwrapped heading chart."""
    _, _, distance, _, cosine, sine, tanh_left, tanh_right = _motion(state, control)
    A = np.eye(5)
    B = np.zeros((5, 2))
    A[0, 2], A[1, 2] = -distance*sine, distance*cosine
    A[3, 3] = A[4, 4] = RETENTION
    for wheel, steering_sign, tanh_input in ((0, -1, tanh_left), (1, 1, tanh_right)):
        wheel_gain = (1.0 - RETENTION) * SPEED_CAP * (1.0 - tanh_input*tanh_input)
        B[3+wheel, wheel] = wheel_gain
        for matrix, column, mean_gain in ((A, 3+wheel, 0.5*(1.0+RETENTION)),
                                          (B, wheel, 0.5*wheel_gain)):
            d_distance = 0.5 * DT * mean_gain
            d_turn = steering_sign * DT * mean_gain / TRACK
            matrix[0, column] = d_distance*cosine - 0.5*distance*sine*d_turn
            matrix[1, column] = d_distance*sine + 0.5*distance*cosine*d_turn
            matrix[2, column] = d_turn
    return A, B


def solve(observation, mode):
    """Cold-start a new solve. Only the stopping rule differs between arms."""
    if mode not in ("full", "prefix"):
        raise ValueError("mode must be full or prefix")
    return solve_model_prefix(predict, np.asarray(observation, dtype=float), GOAL,
                              ZERO_INPUT, Q, R, TERMINAL, TIME_PRICE, N, T_MIN, N,
                              max_iter=MAX_ITER, wrap_idx=[2], stage_jacobian=jacobian,
                              stopping="off" if mode == "full" else "prefix")
