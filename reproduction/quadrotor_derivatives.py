"""Jacobian and time-price ablations for the pinned HOP tutorial quadrotor.

Set BLAS to one thread. Put the previously supplied quadrotor_benchmark.py and
prefix_lqr.py on PYTHONPATH, then run:

  python quadrotor_derivatives.py --hop ./public_HOP_horizon_optimal_tutorial

Prints one JSON Lines record for derivative validation and each timed solve.
The original F is used unchanged for all rollouts, residuals, and verification.
"""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
from time import process_time
from unittest.mock import patch

import numpy as np


def quad_jacobian(x, u, dt):
    """Exact derivative of the forward Euler map in systems.make_quadrotor."""
    phi, theta, yaw = x[6:9]
    p, q, r = x[9:12]
    sf, cf = math.sin(phi), math.cos(phi)
    st, ct = math.sin(theta), math.cos(theta)
    sy, cy = math.sin(yaw), math.cos(yaw)
    tan = st / ct
    axis_x = cy * st * cf + sy * sf
    axis_y = sy * st * cf - cy * sf
    body_z = np.array([axis_x, axis_y, ct * cf])
    dbody_z = np.array([
        [sy * cf - cy * st * sf, cy * ct * cf, -axis_y],
        [-cy * cf - sy * st * sf, sy * ct * cf, axis_x],
        [-ct * sf, -st * cf, 0.0],
    ])

    mass = 1.0
    inertia = np.array([0.02, 0.02, 0.04])
    ix, iy, iz = inertia
    c1, c2, c3 = (iy - iz) / ix, (iz - ix) / iy, (ix - iy) / iz
    kv, kw = 0.05, 0.01
    k = sf * q + cf * r
    h = cf * q - sf * r
    A = np.eye(12)
    A[:3, 3:6] = dt * np.eye(3)
    A[3:6, 3:6] *= 1 - dt * kv
    A[3:6, 6:9] = dt * u[0] / mass * dbody_z
    A[6:9, 6:9] += dt * np.array([
        [tan * h, k / ct**2, 0.0],
        [-k, 0.0, 0.0],
        [h / ct, k * tan / ct, 0.0],
    ])
    A[6:9, 9:12] = dt * np.array([
        [1.0, sf * tan, cf * tan],
        [0.0, cf, -sf],
        [0.0, sf / ct, cf / ct],
    ])
    A[9:12, 9:12] += dt * np.array([
        [-kw, c1 * r, c1 * q],
        [c2 * r, -kw, c2 * p],
        [c3 * q, c3 * p, -kw],
    ])
    B = np.zeros((12, 4))
    B[3:6, 0] = dt / mass * body_z
    B[9:12, 1:] = np.diag(dt / inertia)
    return A, B


def verify_derivatives(F, numerical):
    rng = np.random.default_rng(2026)
    n = 128
    max_a = max_b = 0.0
    for _ in range(n):
        x = np.r_[rng.uniform(-3, 3, 3), rng.uniform(-2, 2, 3),
                  rng.uniform(-0.9, 0.9, 2), rng.uniform(-np.pi, np.pi),
                  rng.uniform(-2, 2, 3)]
        u = np.r_[rng.uniform(0, 20), rng.uniform(-0.5, 0.5, 3)]
        A, B = quad_jacobian(x, u, F.dt)
        a, b = numerical(F, x[None, :], u[None, :], eps=1e-5)
        max_a = max(max_a, float(np.max(np.abs(A - a[0]))))
        max_b = max(max_b, float(np.max(np.abs(B - b[0]))))
    print(json.dumps({"kind": "Jacobian check", "seed": 2026, "samples": n,
                      "epsilon": 1e-5, "A_max_abs": max_a, "B_max_abs": max_b}), flush=True)
    if max(max_a, max_b) > 1e-8:
        raise AssertionError("Analytic dynamics Jacobians disagree with central differences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--time-prices", type=float, nargs="+", default=[0.0, 0.01, 0.05, 0.2])
    parser.add_argument("--derivatives", nargs="+", choices=["analytic", "central"],
                        default=["analytic"])
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.hop.resolve()))
    import ddp
    from systems import make_quadrotor
    from quadrotor_benchmark import run_one, solve_prefix

    original_jacobian = ddp.linearize_trajectory
    problem = list(make_quadrotor())
    dt = problem[0].dt
    verify_derivatives(problem[0], original_jacobian)
    methods = [("HOP", ddp.solve_hop), ("full_scan", partial(solve_prefix, stopping="off")),
               ("prefix", solve_prefix)]
    for w in args.time_prices:
        problem[7] = w
        for derivative in args.derivatives:
            ref = {}
            for rep in range(args.repeats):
                # Rotate method order; deterministic, same physical initial state in every solve.
                for label, solver in methods[rep % 3:] + methods[:rep % 3]:
                    measurements = {"stage_derivatives": 0}
                    def jacobian(F, X, U):
                        measurements["stage_derivatives"] += len(U)
                        if derivative == "central":
                            return original_jacobian(F, X, U)
                        values = [quad_jacobian(x, u, dt) for x, u in zip(X, U)]
                        a, b = zip(*values)
                        return list(a), list(b)

                    def timed_solver(*pos, **kw):
                        start = process_time()
                        result = solver(*pos, **kw)
                        measurements["cpu_s"] = process_time() - start
                        measurements["trajectory"] = (result["X"], result["U"])
                        return result

                    row = {"kind": "run", "derivative": derivative, "method": label,
                           "price": w, "repetition": rep}
                    try:
                        with patch.object(ddp, "linearize_trajectory", jacobian):
                            raw = run_one(timed_solver, problem, 15)
                        X, U = measurements.pop("trajectory")
                        if label == "HOP" and rep == 0:
                            ref["X"], ref["U"] = X, U
                        if ref:
                            row.update(max_state_diff_from_HOP=float(np.max(np.abs(ref["X"] - X))),
                                       max_control_diff_from_HOP=float(np.max(np.abs(ref["U"] - U))))
                        row.update(raw, **measurements)
                    except (ArithmeticError, ValueError, np.linalg.LinAlgError, AssertionError) as exc:
                        row.update(error_type=type(exc).__name__, error=str(exc),
                                   stage_derivatives=measurements["stage_derivatives"])
                    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
