"""Shared tutorial import, exact Jacobians, instrumentation and replay."""

import hashlib
import subprocess
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from . import design
from .solver import solve_onepass, terminal_weight, trajectory_cost, wrap

TUTORIAL_COMMIT = "6efd35e2b468b1e4e07f1c177b15129a9d56516f"
ROOT = Path(__file__).resolve().parents[2]


def initialize(tutorial):
    tutorial = Path(tutorial).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(tutorial), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != TUTORIAL_COMMIT:
        raise ValueError("The paired benchmark requires the pinned HOP tutorial commit")
    sys.path[:0] = [str(tutorial), str(ROOT / "reproduction")]
    import ddp

    if Path(ddp.__file__).resolve().parent != tutorial:
        raise ValueError("Another ddp module was loaded before the pinned tutorial")
    return tutorial


def source_manifest(tutorial):
    local = [p for p in Path(__file__).parent.glob("*.py")]
    local += [
        ROOT / "reproduction" / name
        for name in (
            "quadrotor_benchmark.py",
            "quadrotor_derivatives.py",
            "pendulum_benchmark.py",
            "prefix_lqr.py",
            "prefix_fast.py",
            "forward_prefix.py",
        )
    ]
    manifest = {
        str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(local)
    }
    for name in ("ddp.py", "systems.py", "lqr.py", "utils.py"):
        manifest[f"tutorial/{name}"] = hashlib.sha256(
            (Path(tutorial) / name).read_bytes()
        ).hexdigest()
    return manifest


def analytic_jacobian(task, x, u, dt=0.05):
    if task == "quadrotor":
        from reproduction.quadrotor_derivatives import quad_jacobian

        return quad_jacobian(x, u, dt)
    if task == "pendulum":
        return np.array(
            [[1.0, dt], [dt * 9.81 * np.cos(x[0]), 1 - dt * 0.08]]
        ), np.array([[0.0], [dt]])
    raise ValueError(task)


@contextmanager
def shared_instrumentation(task, counters):
    import ddp

    from reproduction import forward_prefix

    original_linearize, original_backward, original_forward = (
        ddp.linearize_trajectory,
        ddp.iLQR_backward_pass,
        ddp.forward_pass,
    )
    original_prefix_forward = forward_prefix.forward_prefix

    def linearize(F, X, U):
        counters["derivative_stages"] += len(U)
        values = [analytic_jacobian(task, x, u) for x, u in zip(X, U)]
        a, b = zip(*values, strict=True)
        return list(a), list(b)

    def backward(*args, **kwargs):
        result = original_backward(*args, **kwargs)
        counters["backward_calls"] += 1
        return result

    def record_forward(function, *args, **kwargs):
        result = function(*args, **kwargs)
        now = perf_counter()
        counters["pass_seconds"].append(now - counters["last_pass_end"])
        counters["last_pass_end"] = now
        counters["outer_trace"].append(
            {
                "horizon": int(args[9]),
                "true_cost_at_selected_horizon": float(result[2]),
                "accepted": bool(result[3]),
            }
        )
        return result

    def forward(*args, **kwargs):
        return record_forward(original_forward, *args, **kwargs)

    def prefix_forward(*args, **kwargs):
        return record_forward(original_prefix_forward, *args, **kwargs)

    ddp.linearize_trajectory, ddp.iLQR_backward_pass, ddp.forward_pass = (
        linearize,
        backward,
        forward,
    )
    forward_prefix.forward_prefix = prefix_forward
    try:
        yield
    finally:
        ddp.linearize_trajectory, ddp.iLQR_backward_pass, ddp.forward_pass = (
            original_linearize,
            original_backward,
            original_forward,
        )
        forward_prefix.forward_prefix = original_prefix_forward


def execute(case, method, window, max_iter=design.MAX_ITER):
    import ddp

    from reproduction.quadrotor_benchmark import solve_prefix_fast

    problem = design.make_problem(case)
    F, x0, goal, u_ref, Q, R, terminal, price, N, _low, _high, indices = problem
    counters = {
        "dynamics_calls": 0,
        "derivative_stages": 0,
        "backward_calls": 0,
        "pass_seconds": [],
        "outer_trace": [],
        "last_pass_end": 0.0,
    }

    def dynamics(x, u):
        counters["dynamics_calls"] += 1
        return F(x, u)

    solver = {
        "HOP": ddp.solve_hop,
        "PACES": solve_prefix_fast,
        "OnePass": partial(solve_onepass, window=window),
    }[method]
    with shared_instrumentation(case["task"], counters):
        start = perf_counter()
        counters["last_pass_end"] = start
        result = solver(dynamics, *problem[1:-1], max_iter=max_iter, wrap_idx=indices)
        elapsed = perf_counter() - start
    T = int(result["T_star"])
    X, U = np.asarray(result["X"][: T + 1]), np.asarray(result["U"][:T])
    if method == "OnePass":
        counters["pass_seconds"] = [r["seconds"] for r in result["onepass_traces"]]
        counters["outer_trace"] = result["onepass_traces"]
    counters.pop("last_pass_end")
    row = {
        "case_id": case["case_id"],
        "task": case["task"],
        "case_role": case["role"],
        "method": method,
        "seconds": elapsed,
        "T": T,
        "X": X.tolist(),
        "U": U.tolist(),
        "accepted_horizons": [int(t) for t in result["T_hist"]],
        "scanned_per_pass": [
            int(t) for t in result.get("scanned", [N] * (max_iter + 1))
        ],
        "true_cost": trajectory_cost(
            X, U, goal, u_ref, Q, R, terminal_weight(terminal, len(x0)), price, indices
        ),
        "window": window if method == "OnePass" else None,
        **counters,
    }
    return {**row, **verify_trajectory(case, row)}


def verify_trajectory(case, row):
    F, x0, goal, u_ref, Q, R, terminal, price, _N, low, high, indices = (
        design.make_problem(case)
    )
    T = row["T"]
    X, U = np.asarray(row["X"]), np.asarray(row["U"])
    if (
        not low <= T <= high
        or X.shape != (T + 1, len(x0))
        or U.shape != (T, len(u_ref))
    ):
        raise ValueError("Invalid returned horizon or trajectory dimensions")
    replay = np.empty_like(X)
    replay[0] = x0
    for i in range(T):
        replay[i + 1] = F(replay[i], U[i])
    if not np.isfinite(replay).all() or np.max(abs(replay - X)) > 1e-8:
        raise ValueError("Returned nonlinear trajectory fails independent rollout")
    cost = trajectory_cost(
        replay, U, goal, u_ref, Q, R, terminal_weight(terminal, len(x0)), price, indices
    )
    if abs(cost - row["true_cost"]) > 1e-8 * max(1.0, abs(cost)):
        raise ValueError("Returned cost fails independent nonlinear replay")
    return {
        "replay_peak_state_error": float(np.max(abs(replay - X))),
        "max_abs_control": np.max(abs(U), axis=0).tolist(),
        "hard_input_constraints": False,
        **design.success_metrics(case["task"], wrap(replay[-1] - goal, indices)),
    }
