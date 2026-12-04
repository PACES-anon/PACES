"""Sec. IV / Algorithm 1 of Stachowicz and Theodorou, ICRA 2022.

Independent Python implementation, using the explicitly discussed iLQR
approximation. This is a nonlinear suffix-value method, not a stationary
linearization at the initial state. See README.md for disclosed numerical
choices where the publication does not specify an implementation detail.
"""

from time import perf_counter

import numpy as np

ALPHAS = (1.0, 0.5, 0.25, 0.1, 0.05)
WINDOW = 20
REGULARIZATION = 1e-3


def wrap(x, indices):
    result = np.asarray(x, dtype=float).copy()
    if indices is not None:
        result[indices] = (result[indices] + np.pi) % (2 * np.pi) - np.pi
    return result


def terminal_weight(weight, n):
    return np.eye(n) * weight if np.ndim(weight) == 0 else np.asarray(weight)


def trajectory_cost(X, U, goal, control_reference, Q, R, terminal, price, indices):
    state_error = np.asarray([wrap(x - goal, indices) for x in X])
    control_error = U - control_reference
    return float(
        0.5 * np.einsum("ti,ij,tj->", state_error[:-1], Q, state_error[:-1])
        + 0.5 * np.einsum("ti,ij,tj->", control_error, R, control_error)
        + len(U) * price
        + 0.5 * state_error[-1] @ terminal @ state_error[-1]
    )


def finite_jacobian(F, x, u, eps=1e-5):
    A, B = np.empty((len(x), len(x))), np.empty((len(x), len(u)))
    for i in range(len(x)):
        direction = np.zeros_like(x)
        direction[i] = eps
        A[:, i] = (F(x + direction, u) - F(x - direction, u)) / (2 * eps)
    for i in range(len(u)):
        direction = np.zeros_like(u)
        direction[i] = eps
        B[:, i] = (F(x, u + direction) - F(x, u - direction)) / (2 * eps)
    return A, B


def extend_nominal(F, X, U, control_reference, count, linearize=None):
    """Prepend a feasible nominal path (Sec. IV-B), checking every inverse step.

    Solve F(x_previous,u_ref)=x_next by Newton's method. This is an inverse of
    the *discrete* model, not a negative-dt approximation. Fixed-point starts
    follow the paper's exact repeated-state construction.
    """
    previous = []
    target = X[0].copy()
    peak_residual = 0.0
    for _ in range(count):
        candidate = target.copy()
        for _ in range(20):
            residual = F(candidate, control_reference) - target
            if not np.isfinite(residual).all():
                raise ArithmeticError("Nonfinite backward nominal extension")
            if np.max(abs(residual)) <= 1e-10:
                break
            if linearize is None:
                A, _ = finite_jacobian(F, candidate, control_reference)
            else:
                matrices, _ = linearize(
                    F, candidate[None, :], control_reference[None, :]
                )
                A = matrices[0]
            candidate -= np.linalg.solve(A, residual)
        residual = float(np.max(abs(F(candidate, control_reference) - target)))
        if not np.isfinite(residual) or residual > 1e-10:
            raise ArithmeticError(
                "Backward nominal extension is not dynamically feasible"
            )
        peak_residual = max(peak_residual, residual)
        previous.append(candidate.copy())
        target = candidate
    if not previous:
        return X, U, peak_residual
    return (
        np.concatenate((np.asarray(previous[::-1]), X)),
        np.concatenate((np.tile(control_reference, (count, 1)), U)),
        peak_residual,
    )


def backward_values(
    A_list,
    B_list,
    X,
    U,
    goal,
    control_reference,
    Q,
    R,
    terminal,
    price,
    indices=None,
    regularization=REGULARIZATION,
):
    """Store every suffix value and feedback policy from one backward sweep.

    With zero regularization these are Eq. (4) and its Schur complements.
    With damping, substitute the regularized policy into the *unregularized*
    local objective, matching the tutorial's feedback/value convention.
    """
    count, n, m = len(U), X.shape[1], U.shape[1]
    P, p, c = np.empty((count + 1, n, n)), np.empty((count + 1, n)), np.empty(count + 1)
    feedback, feedforward = np.empty((count, m, n)), np.empty((count, m))
    error = wrap(X[-1] - goal, indices)
    P[-1], p[-1], c[-1] = terminal, terminal @ error, 0.5 * error @ terminal @ error
    for i in reversed(range(count)):
        A, B = A_list[i], B_list[i]
        error, du = wrap(X[i] - goal, indices), U[i] - control_reference
        qx = Q @ error + A.T @ p[i + 1]
        qu = R @ du + B.T @ p[i + 1]
        qxx = Q + A.T @ P[i + 1] @ A
        quu = R + B.T @ P[i + 1] @ B
        qux = B.T @ P[i + 1] @ A
        regularized = (quu + quu.T) / 2 + regularization * np.eye(m)
        np.linalg.cholesky(regularized)
        k = -np.linalg.solve(regularized, qu)
        K = -np.linalg.solve(regularized, qux)
        feedforward[i], feedback[i] = k, K
        P[i] = qxx + K.T @ qux + qux.T @ K + K.T @ quu @ K
        P[i] = (P[i] + P[i].T) / 2
        p[i] = qx + K.T @ qu + qux.T @ k + K.T @ quu @ k
        c[i] = (
            0.5 * error @ Q @ error
            + 0.5 * du @ R @ du
            + price
            + c[i + 1]
            + qu @ k
            + 0.5 * k @ quu @ k
        )
    return P, p, c, feedforward, feedback


def window_sequence(window):
    yield window
    while window:
        window //= 2
        yield window


def select_horizon(values, X, x0, nominal_horizon, prefix, radius, low, high, indices):
    """Evaluate the shifted suffix quadratic at the fixed physical initial state."""
    P, p, c = values[:3]
    scores = []
    for horizon in range(
        max(low, nominal_horizon - radius),
        min(high, nominal_horizon + radius, nominal_horizon + prefix) + 1,
    ):
        index = prefix + nominal_horizon - horizon
        delta = wrap(x0 - X[index], indices)
        value = 0.5 * delta @ P[index] @ delta + p[index] @ delta + c[index]
        scores.append((float(value), horizon, index))
    return min(scores, key=lambda row: (row[0], row[1])), scores


def rollout_policy(F, x0, X, U, feedforward, feedback, index, horizon, step, indices):
    states = np.empty((horizon + 1, len(x0)))
    controls = np.empty((horizon, U.shape[1]))
    states[0] = x0
    for j in range(horizon):
        i = index + j
        controls[j] = (
            U[i] + step * feedforward[i] + feedback[i] @ wrap(states[j] - X[i], indices)
        )
        states[j + 1] = F(states[j], controls[j])
        if not np.isfinite(states[j + 1]).all():
            return None, None
    return states, controls


def solve_onepass(
    F,
    x0,
    xg,
    u_ref,
    Q,
    R,
    alpha,
    w,
    N,
    T_min,
    T_max,
    *,
    max_iter=15,
    wrap_idx=None,
    window=WINDOW,
    regularization=REGULARIZATION,
    linearize=None,
):
    """Nonlinear Alg. 1, with the same max_iter+1 budget as the HOP tutorial.

    The models in this campaign have no hard input constraints, exactly as in
    the tutorial. This implementation adds no clipping or post-hoc feasibility
    filter and must not be labelled a control-constrained DDP implementation.
    """
    if not (1 <= T_min <= T_max <= N) or window < 0:
        raise ValueError("Invalid shared horizon domain or horizon window")
    if linearize is None:
        from ddp import linearize_trajectory

        linearize = linearize_trajectory
    terminal = terminal_weight(alpha, len(x0))
    U = np.tile(u_ref, (T_max, 1))
    X = np.empty((T_max + 1, len(x0)))
    X[0] = x0
    for i in range(T_max):
        X[i + 1] = F(X[i], U[i])
    if not np.isfinite(X).all():
        raise ArithmeticError("Initial nominal rollout is not finite")
    current = trajectory_cost(X, U, xg, u_ref, Q, R, terminal, w, wrap_idx)
    costs, accepted_horizons, attempts, derivative_stages, traces = [], [], [], [], []
    for _ in range(max_iter + 1):
        pass_start = perf_counter()
        nominal_horizon = len(U)
        prefix = min(window, T_max - nominal_horizon)
        extended_X, extended_U, residual = extend_nominal(
            F, X, U, u_ref, prefix, linearize
        )
        A, B = linearize(F, extended_X, extended_U)
        derivative_stages.append(len(extended_U))
        values = backward_values(
            A,
            B,
            extended_X,
            extended_U,
            xg,
            u_ref,
            Q,
            R,
            terminal,
            w,
            wrap_idx,
            regularization,
        )
        accepted = False
        trace = {
            "nominal_horizon": nominal_horizon,
            "extension": prefix,
            "extension_residual": residual,
            "trials": [],
        }
        for radius in window_sequence(window):
            (predicted, horizon, index), _ = select_horizon(
                values,
                extended_X,
                x0,
                nominal_horizon,
                prefix,
                radius,
                T_min,
                T_max,
                wrap_idx,
            )
            attempts.append(horizon)
            for step in ALPHAS:
                candidate_X, candidate_U = rollout_policy(
                    F,
                    x0,
                    extended_X,
                    extended_U,
                    values[3],
                    values[4],
                    index,
                    horizon,
                    step,
                    wrap_idx,
                )
                candidate_cost = (
                    None
                    if candidate_X is None
                    else trajectory_cost(
                        candidate_X, candidate_U, xg, u_ref, Q, R, terminal, w, wrap_idx
                    )
                )
                trace["trials"].append(
                    {
                        "window": radius,
                        "horizon": horizon,
                        "step": step,
                        "predicted": predicted,
                        "actual": candidate_cost,
                    }
                )
                if (
                    candidate_cost is not None
                    and np.isfinite(candidate_cost)
                    and candidate_cost < current
                ):
                    X, U, current = candidate_X, candidate_U, candidate_cost
                    costs.append(current)
                    accepted_horizons.append(horizon)
                    accepted = True
                    break
            if accepted:
                break
        trace["accepted"] = accepted
        trace["seconds"] = perf_counter() - pass_start
        traces.append(trace)
    return {
        "X": X,
        "U": U,
        "T_star": len(U),
        "T_hist": accepted_horizons,
        "J_hist": costs,
        "attempted_horizons": attempts,
        "scanned": derivative_stages,
        "onepass_traces": traces,
        "method_provenance": "Independent Sec. IV nonlinear iLQR reproduction",
    }
