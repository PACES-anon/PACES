"""Reproduce the linear tests with NumPy and a checkout of the HOP tutorial.

    python benchmark_lqr.py --hop /path/to/public_HOP_horizon_optimal_tutorial

Tested upstream revision: 6efd35e2b468b1e4e07f1c177b15129a9d56516f.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

from prefix_lqr import Stage, recover_trajectory, search
from streaming_hop import stream_hop


def objective(x0, stages, price):
    states, controls = recover_trajectory(x0, stages)
    cost = price * len(controls)
    for s, x, u in zip(stages, states, controls):
        ex, eu = s.H @ x - s.y, s.Lr @ u
        cost += (ex @ ex + eu @ eu) / 2
    terminal = stages[-1].C @ states[-1] - stages[-1].d
    return cost + terminal @ terminal / 2


def check(name, x0, stages, lo, price, hop_curve=None):
    # Exhaustive backward Riccati + independent rollout at *every* valid T.
    reference = np.array([objective(x0, stages[:t], price) for t in range(lo, len(stages) + 1)])
    optimum = lo + int(reference.argmin())
    print(f"\n{name} | allowed {lo}..{len(stages)} | w={price:g}")
    print(f"Riccati + rollout: T={optimum}, J={reference.min():.10f}")
    if hop_curve is not None:
        chosen = lo + int(hop_curve[lo - 1:].argmin())
        print(f"Upstream HOP:      T={chosen}, J={hop_curve[chosen - 1]:.10f}")
        assert chosen == optimum
    for mode in ("off", "time", "prefix"):
        result = search(x0, stages, lo, price, stopping=mode)
        print(f"{mode:>6} | T={result.horizon:3d} | J={result.cost:.10f}"
              f" | steps={result.scanned:3d} | suffix bound={result.future_lower_bound:.10f}")
        np.testing.assert_allclose(result.cost, reference.min(), atol=1e-9, rtol=1e-10)
        np.testing.assert_allclose(reference[result.horizon - lo], reference.min(), atol=1e-9)
        if result.scanned < len(stages):
            assert result.future_lower_bound <= reference[result.scanned - lo + 1:].min() + 1e-9
    if hop_curve is not None:
        # These regulator cases have zero offsets and constant positive weights.
        s = stages[0]
        t, value, count = stream_hop([s.A for s in stages], [s.B for s in stages],
                                     s.H.T @ s.H, s.Lr.T @ s.Lr, s.C.T @ s.C,
                                     x0, price, lo, len(stages))
        print(f"Streaming HOP + same bound: T={t}, J={value:.10f}, steps={count}")
        assert (t, count) == (optimum, result.scanned)
        np.testing.assert_allclose(value, reference.min(), atol=1e-9, rtol=1e-10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hop", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.hop.resolve()))
    from ddp import linearize_trajectory
    from lqr import build_augmented_system, hop_horizon_search
    from systems import make_double_integrator
    from utils import rollout

    F, x0, goal, ref, Q, R, alpha, price, N, lo, hi = make_double_integrator()
    U = np.tile(ref, (N, 1))
    X = rollout(F, x0, U)
    As, Bs = linearize_trajectory(F, X, U)
    augmented = build_augmented_system(F, As, Bs, X, U, goal, ref, Q, R, price, alpha)
    upstream = hop_horizon_search(*augmented, hi)

    # Exact physical error coordinates, the tutorial goal is an equilibrium.
    error = x0 - goal
    A = np.array([[1.0, F.dt], [0.0, 1.0]])
    B = np.array([[0.0], [F.dt]])
    H = np.linalg.cholesky(Q).T
    C = np.sqrt(alpha) * np.eye(2)
    Lr = np.linalg.cholesky(R).T
    zero = np.zeros(2)
    constant = Stage(A, B, zero, H, zero, C, zero, Lr)
    stages = [constant] * hi
    check("Tutorial double integrator", error, stages, lo, price, upstream)
    check("Zero time charge", error, stages, lo, 0.0)

    # Two deterministic time-varying systems with identical cost and horizon range.
    for scale in (0.45, 0.85):
        stages = []
        for k in range(hi):
            Ak = A.copy()
            Ak[1, 1] -= 0.025 * scale * (1 + np.sin(0.17 * k))
            Bk = B * (1 + scale * np.cos(0.2 * k))
            stages.append(Stage(Ak, Bk, zero, H, zero, C, zero, Lr))
        upstream = hop_horizon_search(
            [s.A for s in stages], [s.B for s in stages], [Q] * hi, R, error,
            [alpha * np.eye(2)] * hi, hi,
        ) + price * np.arange(1, hi + 1)
        check(f"LTV double integrator, variation {scale:g}", error, stages, lo, price, upstream)

    # Nonzero offsets, moving residual targets, rank-one stage and terminal costs.
    stages = [
        Stage(A, B, np.array([0.0, 0.015 * np.sin(k)]),
              H[:1], np.array([0.04 * np.cos(0.2 * k)]),
              C[:1], np.array([0.1 * np.sin(0.5 * k)]), Lr)
        for k in range(hi)
    ]
    check("Affine tracking with rank-one weights", error, stages, lo, price)


if __name__ == "__main__":
    main()
