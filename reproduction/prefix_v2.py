"""Prefix iLQR for a pure, deterministic, autonomous transition model.

The outer iterations use fixed penalties, regularization and line-search steps.
Both derivative evaluation and nonlinear acceptance use the supplied plant.
"""

import numpy as np

if __package__:
    from .backward_fast import iLQR_backward_pass as backward
    from .prefix_fast import Stage, search
    from .stage_stream import StageJacobianCache
else:
    from backward_fast import iLQR_backward_pass as backward
    from prefix_fast import Stage, search
    from stage_stream import StageJacobianCache


class _Objective:
    """Batch diagonal quadratic costs; use the reference ordering for close decisions."""

    def __init__(self, goal, u_ref, Q, R, terminal, w, wrap):
        from utils import as_terminal_weight
        self.goal, self.u_ref = goal, u_ref
        self.Q, self.R = Q, R
        self.terminal = as_terminal_weight(terminal, len(goal))
        self.w, self.wrap = w, wrap
        weights = (Q, R, self.terminal)
        self.diag = [np.diag(W).copy() for W in weights]
        self.batch = all(np.array_equal(W, np.diag(d)) and np.all(d >= 0)
                         for W, d in zip(weights, self.diag)) and w >= 0

    def scalar(self, X, U, t):
        from ddp import cost_true
        return cost_true(X, U, self.goal, self.u_ref, self.Q, self.R, self.terminal,
                         self.w, t, self.wrap)

    def cost(self, X, U, t):
        if not self.batch:
            return self.scalar(X, U, t)
        e = X[:t + 1] - self.goal
        for i in self.wrap or ():
            e[:, i] = (e[:, i] + np.pi) % (2 * np.pi) - np.pi
        u = U[:t] - self.u_ref
        q, r, terminal = self.diag
        return ((0.5 * e[:-1] * q * e[:-1]).sum() +
                (0.5 * u * r * u).sum() + (0.5 * e[-1] * terminal * e[-1]).sum()
                + self.w * t)

    def improves(self, X, U, candidate, inputs, t, old_cost):
        value = self.cost(candidate, inputs, t)
        if self.batch:
            # Both reduction orders sum nonnegative terms. Allow for all operations
            # and for absolute rounding in the subnormal range before a strict test.
            nops = 16 * (t + 1) * (len(self.goal) + len(self.u_ref) + 2)
            eps = np.finfo(float).eps
            scale = max(1., abs(value), abs(old_cost))
            if not (np.isfinite(value) and np.isfinite(old_cost)) or abs(value - old_cost) <= nops * eps * scale:
                return self.scalar(candidate, inputs, t) < self.scalar(X, U, t)
        return value < old_cost


def _line_search(F, X, U, objective, t, ks, Ks):
    from utils import _wrap
    old_cost = objective.cost(X, U, t)
    states = np.empty_like(X)
    controls = U.copy()
    states[0] = X[0]
    for step in (1.0, 0.5, 0.25, 0.1, 0.05):
        for k in range(t):
            error = _wrap(states[k] - X[k], objective.wrap)
            controls[k] = U[k] + Ks[k] @ error + step * ks[k]
            states[k + 1] = F(states[k], controls[k])
            if not np.isfinite(states[k+1]).all():
                break
        else:
            if objective.improves(X, U, states, controls, t, old_cost):
                for k in range(t, len(U)):
                    states[k+1] = F(states[k], controls[k])
                    if not np.isfinite(states[k+1]).all():
                        break
                else:
                    return states, controls, True
    return X, U, False


def solve_prefix_v2(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                    *, max_iter, wrap_idx, stopping="prefix", audit_pass=None):
    """Solve the same fixed-pass optimization as solve_prefix_fast, up to roundoff.

    A rejected update leaves a deterministic optimization at a fixed point.
    attempted_horizons and scanned report only passes actually evaluated.
    The optional callback receives (previous_X, previous_U, search_result, accepted).
    """
    from ddp import linearize_trajectory
    from utils import rollout, _wrap

    if not 1 <= T_min <= T_max <= N or max_iter < 0:
        raise ValueError("require 1 <= T_min <= T_max <= N and max_iter >= 0")
    objective = _Objective(goal, u_ref, Q, R, terminal, w, wrap_idx)
    H, C, Lr = (np.linalg.cholesky(W).T for W in (Q, objective.terminal, R))
    U = np.tile(u_ref, (N, 1))
    X = rollout(F, x0, U)
    reference = np.zeros(len(x0))
    attempted, accepted_horizons, scans = [], [], []

    def evaluate(x, u):
        a, b = linearize_trajectory(F, x[None, :], u[None, :])
        return a[0], b[0]

    derivatives = StageJacobianCache(evaluate)
    for _ in range(max_iter + 1):
        A_list, B_list = [], []

        def stages():
            error = _wrap(X[0] - goal, wrap_idx)
            for k in range(T_max):
                A, B = derivatives(X[k], U[k])
                A_list.append(A)
                B_list.append(B)
                next_error = _wrap(X[k+1] - goal, wrap_idx)
                yield Stage(A, B, -(B @ (U[k]-u_ref)), H, -H @ error,
                            C, -C @ next_error, Lr)
                error = next_error

        result = search(reference, stages(), T_min, w, stopping=stopping)
        t = result.horizon
        attempted.append(t)
        scans.append(result.scanned)
        ks, Ks, ok = backward(A_list, B_list, X, U, goal, u_ref, Q, R,
                              terminal, t, wrap_idx=wrap_idx)
        Xn, Un, accepted = _line_search(F, X, U, objective, t, ks, Ks) if ok else (X,U,False)
        if audit_pass is not None:
            audit_pass(X, U, result, accepted)
        if not accepted:
            break
        accepted_horizons.append(t)
        X, U = Xn, Un
    return dict(X=X, U=U, T_star=accepted_horizons[-1] if accepted_horizons else attempted[-1],
                T_hist=accepted_horizons, scanned=scans, attempted_horizons=attempted,
                jacobian_evaluations=derivatives.evaluations, jacobian_cache_hits=derivatives.hits,
                passes_skipped=(max_iter+1)-len(scans))
