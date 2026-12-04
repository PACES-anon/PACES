"""Lower bounds from the distance between an LQ optimum and reachable boxes.

Consider a fixed LTI model and horizon T. For every feasible (x,u), differences
from the unconstrained optimum (xh,uh) satisfy the homogeneous dynamics and
dx_0=0. The linear term in the cost expansion vanishes by stationarity in the
stacked controls. Consequently J-J_rel equals half the sum of the squared
Q-, R- and Qf-norms of the respective state, input and terminal differences.
Each squared difference is at least its squared distance to any enclosing box;
the distances may be summed without requiring a shared nearest trajectory.

For a numerical nominal, the remaining first-order term is sum g_k'(u_k-uh_k).
The verifier below includes its minimum over the actuator box. All arithmetic
in this planning routine is binary64.
"""

import numpy as np


def _box_distance_squared(values, lo, hi, weights):
    gap = np.maximum(0., np.maximum(lo - values, values - hi))
    return np.square(gap) @ weights


def riccati_steps(case):
    """Yield finite-horizon cost matrices and first feedback gains, shortest first."""
    Q, R, P = np.diag(case.q), np.diag(case.r), np.diag(case.qf)
    for _ in range(case.cap):
        bt_p = case.B.T @ P
        gain = -np.linalg.solve(R + bt_p @ case.B, bt_p @ case.A)
        closed = case.A + case.B @ gain
        P = Q + closed.T @ P @ closed + gain.T @ R @ gain
        P = .5 * (P + P.T)
        yield P, gain


def floors(case, lo=None, hi=None):
    """Return the relaxed and actuator-aware lower curves including the time price.

    Entry T describes the full fixed-horizon problem. With no state boxes,
    omit the control rollouts and return None for the second curve.
    """
    if (lo is None) != (hi is None):
        raise ValueError("Provide both bounds of the reachable sets")
    cap, (n, m) = case.cap, case.B.shape
    A, B, x0 = case.A, case.B, case.x0
    q, r, qf = case.q, case.r, case.qf
    if np.any(q < 0) or np.any(qf < 0) or np.any(r <= 0):
        raise ValueError("Diagonal LQ weights require q,qf >= 0 and r > 0")
    if lo is not None:
        lo, hi = np.asarray(lo), np.asarray(hi)
        if lo.shape != (cap + 1, n) or hi.shape != lo.shape or np.any(lo > hi):
            raise ValueError("Provide an ordered reachable box for every stage")
        if not np.isfinite(case.umin).all() or not np.isfinite(case.umax).all():
            raise ValueError("The actuator check requires finite control bounds")
    P = np.diag(qf)
    relaxed = np.empty(cap + 1)
    relaxed[0] = .5 * (x0 @ P @ x0)
    feedback = np.empty((cap + 1, m, n)) if lo is not None else None
    for length, (P, gain) in enumerate(riccati_steps(case), start=1):
        relaxed[length] = length * case.price + .5 * (x0 @ P @ x0)
        if feedback is not None:
            feedback[length] = gain
    if feedback is None:
        return relaxed, None

    # Batch the active endpoint horizons T=k+1,...,cap at each clock index k.
    states = np.empty((cap + 1, cap + 1, n))
    inputs = np.empty((cap, cap + 1, m))
    states[0] = x0
    penalty = np.zeros(cap + 1)
    running = np.zeros(cap + 1)
    for k in range(cap):
        active = slice(k + 1, None)
        x = states[k, active]
        u = np.einsum("tij,tj->ti", feedback[1:cap-k+1], x)
        inputs[k, active] = u
        states[k+1, active] = x @ A.T + u @ B.T
        penalty[active] += _box_distance_squared(x, lo[k], hi[k], q)
        penalty[active] += _box_distance_squared(u, case.umin, case.umax, r)
        running[active] += np.square(x) @ q + np.square(u) @ r
    times = np.arange(cap + 1)
    terminal = states[times, times]
    penalty += _box_distance_squared(terminal, lo, hi, qf)
    nominal = .5 * (running + np.square(terminal) @ qf) + case.price * times

    # Use the true control gradient of each computed rollout, obtained by an
    # adjoint sweep. Any sign of the residual receives its worst correction.
    adjoint = terminal * qf
    first_order = np.zeros(cap + 1)
    for k in range(cap - 1, -1, -1):
        active = slice(k + 1, None)
        u = inputs[k, active]
        gradient = u * r + adjoint[active] @ B
        first_order[active] += np.minimum(gradient * (case.umin - u),
                                          gradient * (case.umax - u)).sum(axis=1)
        adjoint[active] = states[k, active] * q + adjoint[active] @ A
    return relaxed, nominal + .5 * penalty + first_order
