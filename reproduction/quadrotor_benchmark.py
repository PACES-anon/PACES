"""Replace only the tutorial quadrotor's horizon-selection/linearization stage.

Clone https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial,
place prefix_lqr.py beside this script, then run:

    python quadrotor_benchmark.py --hop ./public_HOP_horizon_optimal_tutorial

The timer covers the complete solve. A separate re-simulation verifies the
returned physical trajectory and objective, outside the timed solve.
"""

import argparse
from functools import partial
import json
from pathlib import Path
import statistics
import sys
from time import perf_counter

import numpy as np

if __package__:
    from .prefix_lqr import Stage, search
else:
    from prefix_lqr import Stage, search


def solve_prefix(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                 *, max_iter, wrap_idx, stopping="prefix", fast=False):
    from ddp import forward_pass, iLQR_backward_pass, linearize_trajectory
    from utils import _wrap, as_terminal_weight, rollout

    selector = search
    if fast:
        if __package__:
            from .forward_prefix import forward_prefix as forward_pass
            from .prefix_fast import search as selector
        else:
            from forward_prefix import forward_prefix as forward_pass
            from prefix_fast import search as selector

    n = len(x0)
    H = np.linalg.cholesky(Q).T
    C = np.linalg.cholesky(as_terminal_weight(terminal, n)).T
    Lr = np.linalg.cholesky(R).T
    U = np.tile(u_ref, (N, 1))
    X = rollout(F, x0, U)
    accepted_horizons = []
    attempted_horizons = []
    scanned = []

    def stages(A_list, B_list):
        for k in range(T_max):
            Ak, Bk = linearize_trajectory(F, X[k:k + 2], U[k:k + 1])
            A, B = Ak[0], Bk[0]
            A_list.append(A)
            B_list.append(B)
            input_shift = B @ (U[k] - u_ref)
            # Initial and accepted nominals were rolled with this same F.
            offset = -input_shift if fast else F(X[k], U[k]) - X[k + 1] - input_shift
            y = -H @ _wrap(X[k] - goal, wrap_idx)
            d = -C @ _wrap(X[k + 1] - goal, wrap_idx)
            yield Stage(A, B, offset, H, y, C, d, Lr)

    # solve_hop also executes max_iter + 1 passes.
    for _ in range(max_iter + 1):
        A_list, B_list = [], []
        result = selector(np.zeros(n), stages(A_list, B_list), T_min, w,
                        stopping=stopping)
        T = result.horizon
        attempted_horizons.append(T)
        scanned.append(result.scanned)
        ks, Ks, ok = iLQR_backward_pass(A_list, B_list, X, U, goal, u_ref,
                                         Q, R, terminal, T, wrap_idx=wrap_idx)
        if ok:
            Xn, Un, _, accepted = forward_pass(F, X, U, goal, u_ref, Q, R,
                                                terminal, w, T, ks, Ks, wrap_idx)
            if accepted:
                X, U = Xn, Un
                accepted_horizons.append(T)

    return {"X": X, "U": U, "T_star": accepted_horizons[-1] if accepted_horizons else T,
            "T_hist": accepted_horizons, "scanned": scanned, "attempted_horizons": attempted_horizons}


# Both paths share initialization, Jacobians, the backward pass and termination rules.
# The fast path assumes pure, deterministic dynamics for its nominal rollout.
solve_prefix_fast = partial(solve_prefix, fast=True)


def run_one(solver, problem, max_iter):
    from ddp import cost_true
    from utils import _wrap, rollout

    F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max, wrap = problem
    calls = 0

    def counted_F(x, u):
        nonlocal calls
        calls += 1
        return F(x, u)

    start = perf_counter()
    result = solver(counted_F, *problem[1:-1], max_iter=max_iter, wrap_idx=wrap)
    elapsed = perf_counter() - start
    T, U = result["T_star"], result["U"]
    X = rollout(F, x0, U[:T])
    np.testing.assert_allclose(X, result["X"][:T + 1], rtol=1e-9, atol=1e-9)
    J = cost_true(X, U[:T], goal, u_ref, Q, R, terminal, w, T, wrap)
    return {
        "seconds": elapsed, "dynamics_calls": calls, "T": int(T),
        "true_cost": float(J),
        "terminal_error": float(np.linalg.norm(_wrap(X[-1] - goal, wrap))),
        "scanned_per_pass": [int(v) for v in result.get("scanned", [N] * (max_iter + 1))],
        "accepted_horizons": [int(v) for v in result["T_hist"]],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True, help="Tutorial checkout")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=15)
    parser.add_argument("--include-full-scan", action="store_true",
                        help="Also run the same forward solver with stopping disabled")
    parser.add_argument("--include-fast", action="store_true",
                        help="Include the fused QR and prefix-first line search")
    parser.add_argument("--random-starts", type=int, default=0,
                        help="Use this many random initial states instead of the tutorial start")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.repeats < 1 or args.max_iter < 0 or args.random_starts < 0:
        parser.error("require --repeats >= 1, --max-iter >= 0 and --random-starts >= 0")
    sys.path.insert(0, str(args.hop.resolve()))
    from ddp import solve_hop
    from systems import make_quadrotor

    methods = [("HOP", solve_hop), ("prefix", solve_prefix)]
    if args.include_fast:
        methods.append(("prefix_fast", solve_prefix_fast))
    if args.include_full_scan:
        methods.append(("full_scan", partial(solve_prefix, stopping="off")))
    rng = np.random.default_rng(args.seed)
    for case in range(max(1, args.random_starts)):
        problem = make_quadrotor()
        x0 = problem[1]
        if args.random_starts:
            x0[:3] = rng.uniform(-3, 3, size=3)
            x0[3:6] = rng.uniform(-0.25, 0.25, size=3)
            x0[6:9] = rng.uniform(-0.12, 0.12, size=3)
            x0[9:] = 0.0
        results = {name: [] for name, _ in methods}
        for i in range(args.repeats):
            for name, solver in (methods if (case + i) % 2 == 0 else reversed(methods)):
                try:
                    results[name].append(run_one(solver, problem, args.max_iter))
                except (ArithmeticError, np.linalg.LinAlgError, AssertionError, ValueError) as exc:
                    results[name].append({"error": str(exc), "kind": type(exc).__name__})
        for name, runs in results.items():
            meta = {"case": case if args.random_starts else "tutorial", "method": name,
                    "initial_state": x0.tolist()}
            if any("error" in run for run in runs):
                print(json.dumps({**meta, "runs": runs}), flush=True)
                continue
            seconds = [r["seconds"] for r in runs]
            summary = {k: v for k, v in runs[0].items() if k != "seconds"}
            for run in runs[1:]:
                assert {k: v for k, v in run.items() if k != "seconds"} == summary
            summary.update(meta, times=seconds, median_seconds=statistics.median(seconds))
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
