"""Horizon selection by forward square-root elimination with a prefix-cost bound.

For each step use x' = A x + B u + a, cost (||H x-y||² + ||Lr u||²)/2
plus time_price. At a candidate endpoint x' add ||C x'-d||²/2.
Lr is a nonsingular input factor (e.g. cholesky(R).T). Control references
can be included by shifting u and the dynamics offset a. All data are real.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Stage:
    A: np.ndarray
    B: np.ndarray
    a: np.ndarray
    H: np.ndarray
    y: np.ndarray
    C: np.ndarray
    d: np.ndarray
    Lr: np.ndarray


@dataclass(frozen=True)
class Result:
    horizon: int
    cost: float
    scanned: int
    prefix_cost: float  # Optimal running cost through scanned, without time charge.
    future_lower_bound: float


def _preview_increment(mean, root, state_cost):
    """Minimum of (||z||² + ||H(mean + root z) - y||²)/2."""
    H, y = (np.asarray(value, dtype=float) for value in state_cost)
    if H.ndim != 2 or H.shape[1] != mean.size or y.shape != (H.shape[0],):
        raise ValueError("preview requires a state factor H and a matching target vector y")
    if not np.isfinite(H).all() or not np.isfinite(y).all():
        raise ValueError("preview cost must be finite")
    if not len(y):
        return 0.0
    n = mean.size
    augmented = np.zeros((n + len(y), n + 1))
    augmented[:n, :n] = np.eye(n)
    augmented[n:, :n] = H @ root
    augmented[n:, n] = y - H @ mean
    triangle = np.linalg.qr(augmented, mode="r")
    with np.errstate(over="raise", invalid="raise"):
        increment = float(0.5 * triangle[n, n] * triangle[n, n])
    if not np.isfinite(increment):
        raise FloatingPointError("nonfinite state-cost preview")
    return increment


def search(x0, stages, min_horizon, time_price, stopping="prefix", *, next_state_cost=None):
    """Return the shortest minimizing horizon, up to floating-point accuracy.

    'stages' may be generated on demand, starting at step zero; its length
    bounds the search domain. Optional next_state_cost(t) may supply the known
    (H, y) for the next zero-based stage t, or None at the cap or if unknown.
    It must agree with that stage's cost and be available independently of its
    dynamics. A preview changes the reported suffix bound but not prefix_cost.
    With positive time_price a stream may also be
    infinite if early stopping is enabled and a finite incumbent is found.
    stopping='time' ablates the prefix term. 'off' evaluates the full stream.
    """
    if min_horizon < 1 or min_horizon != int(min_horizon):
        raise ValueError("min_horizon must be a positive integer")
    if not np.isfinite(time_price) or time_price < 0:
        raise ValueError("time_price must be finite and nonnegative")
    if stopping not in ("prefix", "time", "off"):
        raise ValueError("unknown stopping rule")
    if next_state_cost is not None and stopping != "prefix":
        raise ValueError("state-cost preview requires prefix stopping")
    mean = np.asarray(x0, dtype=float).copy()
    n = mean.size
    root = np.zeros((n, n))
    prefix_cost = 0.0
    best_cost = np.inf
    best_horizon = None

    for t, s in enumerate(stages, start=1):
        # Given x = mean + root @ z, the cheapest latent z pays ||z||²/2.
        # The block QR absorbs the current state cost and retains its residual.
        rows = s.H.shape[0]
        if rows:
            joint = np.zeros((rows + n, rows + n))
            joint[:rows, :rows] = np.eye(rows)
            joint[:rows, rows:] = s.H @ root
            joint[rows:, rows:] = root
            factor = np.linalg.qr(joint.T, mode="r").T
            residual = np.linalg.solve(factor[:rows, :rows], s.y - s.H @ mean)
            prefix_cost += 0.5 * (residual @ residual)
            mean = mean + factor[rows:, :rows] @ residual
            root = factor[rows:, rows:]

        mean = s.A @ mean + s.a
        input_root = np.linalg.solve(s.Lr.T, s.B.T).T
        reach = np.column_stack((s.A @ root, input_root))
        root = np.linalg.qr(reach.T, mode="r").T

        if t < min_horizon:
            continue
        # The terminal query leaves the running-cost message intact.
        projection = s.C @ root
        error = s.d - s.C @ mean
        terminal_factor = np.linalg.cholesky(np.eye(len(error)) + projection @ projection.T)
        residual = np.linalg.solve(terminal_factor, error)
        value = float(prefix_cost + t * time_price + 0.5 * (residual @ residual))
        if not np.isfinite(value):
            raise FloatingPointError(f"nonfinite quadratic cost at horizon {t}")
        if value < best_cost:
            best_horizon, best_cost = t, value
        lower_bound = prefix_cost + (t + 1) * time_price
        criterion = lower_bound if stopping == "prefix" else (t + 1) * time_price
        # This margin avoids stopping on a roundoff-level equality. Formal
        # machine-verified bounds would require validated arithmetic.
        margin = 1e-11 * max(1.0, abs(best_cost), abs(criterion))
        if stopping != "off" and criterion > best_cost + margin:
            break
        if next_state_cost is not None:
            preview = next_state_cost(t)
            if preview is not None:
                lower_bound += _preview_increment(mean, root, preview)
                margin = 1e-11 * max(1.0, abs(best_cost), abs(lower_bound))
                if lower_bound > best_cost + margin:
                    break

    if best_horizon is None:
        raise ValueError("the stage stream ended before min_horizon")
    return Result(best_horizon, best_cost, t, float(prefix_cost), float(lower_bound))


def recover_trajectory(x0, stages):
    """Recover optimal X, U for the chosen prefix with one backward Riccati pass."""
    stages = list(stages)
    if not stages:
        raise ValueError("at least one stage is required")
    final = stages[-1]
    P = final.C.T @ final.C
    p = -final.C.T @ final.d
    policies = []
    for s in reversed(stages):
        gradient = P @ s.a + p
        coupling = s.B.T @ P @ s.A
        hessian = s.Lr.T @ s.Lr + s.B.T @ P @ s.B
        policy = -np.linalg.solve(hessian, np.column_stack((coupling, s.B.T @ gradient)))
        policies.append(policy)
        p = -s.H.T @ s.y + s.A.T @ gradient + coupling.T @ policy[:, -1]
        P = s.H.T @ s.H + s.A.T @ P @ s.A + coupling.T @ policy[:, :-1]
        P = 0.5 * (P + P.T)
    states = [np.asarray(x0, dtype=float)]
    controls = []
    for s, policy in zip(stages, reversed(policies)):
        u = policy[:, :-1] @ states[-1] + policy[:, -1]
        controls.append(u)
        states.append(s.A @ states[-1] + s.B @ u + s.a)
    return np.array(states), np.array(controls)
