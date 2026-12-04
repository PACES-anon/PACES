"""Six upright-relative damped pendulum regulation tests with the HOP iLQR code.

Place beside quadrotor_benchmark.py and prefix_lqr.py. Run
    python pendulum_benchmark.py --hop ./public_HOP_horizon_optimal_tutorial
with VECLIB_MAXIMUM_THREADS, OPENBLAS_NUM_THREADS, and OMP_NUM_THREADS set to 1.
The continuous model is the standard torque-driven point-mass pendulum, using
an upright-relative angle: https://underactuated.mit.edu/pend.html .
"""
import argparse
from functools import partial
import json
import math
from pathlib import Path
import sys
from time import process_time

import numpy as np

from quadrotor_benchmark import run_one, solve_prefix


def make_pendulum(theta0):
    m, length, g, b, dt = 1.0, 1.0, 9.81, 0.08, 0.05

    def dynamics(x, u):
        theta, omega = x
        acceleration = g / length * math.sin(theta) + (u[0] - b * omega) / (m * length**2)
        return np.array([theta + dt * omega, omega + dt * acceleration])

    return (dynamics, np.array([theta0, 0.0]), np.zeros(2), np.zeros(1),
            np.diag([2.0, 0.2]), np.array([[0.04]]), np.diag([150.0, 12.0]),
            0.05, 120, 5, 120, None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    sys.path.insert(0, str(args.hop.resolve()))
    from ddp import solve_hop
    from utils import rollout

    methods = [("HOP", solve_hop), ("full_scan", partial(solve_prefix, stopping="off")),
               ("prefix", solve_prefix)]
    for case, angle in enumerate((-1.5, -1.0, -0.5, 0.5, 1.0, 1.5)):
        problem = make_pendulum(angle)
        for rep in range(args.repeats):
            rows, trajectories = {}, {}
            shift = (case + rep) % len(methods)
            for label, solver in methods[shift:] + methods[:shift]:
                row = {"method": label, "repetition": rep, "theta0": angle}
                rows[label] = row

                def record(*pos, **kw):
                    start = process_time()
                    result = solver(*pos, **kw)
                    row["cpu_s"] = process_time() - start
                    trajectories[label] = result["X"], result["U"]
                    return result

                try:
                    row.update(run_one(record, problem, 15))
                    T = row["T"]
                    X = rollout(problem[0], problem[1], trajectories[label][1][:T])
                    theta, omega = X[-1]
                    row.update(theta_terminal=float(theta), omega_terminal=float(omega),
                               success=bool(abs(theta) <= 0.1 and abs(omega) <= 0.1),
                               stage_derivatives=sum(row["scanned_per_pass"]))
                except (ArithmeticError, ValueError, AssertionError, np.linalg.LinAlgError) as ex:
                    row.update(error_type=type(ex).__name__, error=str(ex))

            for label, row in rows.items():
                if label in trajectories and "HOP" in trajectories:
                    X, U = trajectories[label]
                    ref_x, ref_u = trajectories["HOP"]
                    row.update(max_state_diff_from_HOP=float(np.max(np.abs(X - ref_x))),
                               max_control_diff_from_HOP=float(np.max(np.abs(U - ref_u))))
                print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
