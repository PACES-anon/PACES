"""Capture controller for the documented velocity/yaw-rate docking prediction model.

A controller instance owns the observations of one episode. This specialization
is for docking_mpc.model (100 ms Euler steps), optionally augmented by the
capture policy's constant body-lateral drift. It is not a generic Jacobian
for arbitrary caller models. 'capture_fd' differentiates the supplied model.
"""
from functools import partial
import math

import numpy as np

if __package__:
    from .docking_capture import DockingCapture
    from .prefix_v3 import solve_prefix_v3
    from .model_prefix import solve_model_prefix
else:
    from docking_capture import DockingCapture
    from prefix_v3 import solve_prefix_v3
    from model_prefix import solve_model_prefix


def docking_jacobian(F, x, u):
    """Analytic derivatives of the Euler prediction, not of the evaluation plant."""
    dt = float(getattr(F, "dt", .1))
    drift = float(getattr(F, "slip_speed", 0.))
    _, _, theta, speed = x
    a, rate = u
    c, s = math.cos(theta), math.sin(theta)
    A = np.eye(4)
    A[0, 2] = -dt * (speed*s + drift*c)
    A[1, 2] = dt * (speed*c - drift*s)
    A[0, 3], A[1, 3], A[3, 3] = dt*c, dt*s, 1.-dt*.1
    B = np.zeros((4,2))
    B[2, 1] = dt * (1.-math.tanh(rate/1.5)**2)
    B[3, 0] = dt * (1.-math.tanh(a/2.)**2)
    return A, B


def make_solver(mode="full"):
    """Return a fresh episode controller. No compilation or access to simulator truth."""
    analytic = partial(solve_model_prefix, stage_jacobian=docking_jacobian)
    if mode == "nominal_analytic":
        return analytic
    if mode == "capture_fd":
        return DockingCapture(solve_prefix_v3)
    if mode == "full":
        return DockingCapture(analytic)
    raise ValueError("mode must be full, nominal_analytic or capture_fd")
