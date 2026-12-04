"""Prefix iLQR with batched tracking targets and an optional native backward pass.

The same autonomous deterministic plant must be used throughout a solve. Call
prepare_native(build_directory) once before timing to enable the optional kernel.
"""
import numpy as np

if __package__:
    from .native_backward import iLQR_backward_pass as backward, prepare_native
    from .prefix_fast import Stage
    from .prefix_qr_v3 import search
    from .prefix_v2 import _Objective, _line_search
    from .stage_stream import StageJacobianCache
else:
    from native_backward import iLQR_backward_pass as backward, prepare_native
    from prefix_fast import Stage
    from prefix_qr_v3 import search
    from prefix_v2 import _Objective, _line_search
    from stage_stream import StageJacobianCache


def _constant_input_rollout(F, x0, U):
    """Identical repeated inputs admit an exact fixed-point fill after step one."""
    U = np.asarray(U, dtype=float)
    X = np.empty((len(U) + 1, len(x0)), dtype=float)
    X[0] = x0
    X[1] = F(X[0], U[0])
    if X[1].tobytes() == X[0].tobytes() and np.isfinite(X[1]).all():
        X[2:] = X[1]
    else:
        for k in range(1, len(U)):
            X[k + 1] = F(X[k], U[k])
    return X


class _StageTargets:
    def __init__(self, H, C):
        self.H, self.C = -H, -C
        self.h, self.c = self.H.diagonal(), self.C.diagonal()
        self.diagonal = (np.array_equal(H, np.diag(-self.h)) and
                         np.array_equal(C, np.diag(-self.c)))

    def block(self, X, goal, wrap):
        e = X - goal
        for j in wrap or ():
            e[:, j] = (e[:, j] + np.pi) % (2 * np.pi) - np.pi
        if self.diagonal:
            return self.h * e[:-1], self.c * e[1:]
        # Per-item matrix-vector products retain the original dense summation order.
        return ((self.H @ e[:-1, :, None])[:, :, 0],
                (self.C @ e[1:, :, None])[:, :, 0])


def solve_prefix_v3(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                    *, max_iter, wrap_idx, stopping="prefix", audit_pass=None):
    """Solve the v2 objective; prepare_native is optional and never called here."""
    return _solve(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                  max_iter=max_iter, wrap_idx=wrap_idx, stopping=stopping,
                  audit_pass=audit_pass, horizon_search=search)


def _solve(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
           *, max_iter, wrap_idx, stopping, audit_pass, horizon_search):
    from ddp import linearize_trajectory
    if not 1 <= T_min <= T_max <= N or max_iter < 0:
        raise ValueError("require 1 <= T_min <= T_max <= N and max_iter >= 0")
    objective = _Objective(goal, u_ref, Q, R, terminal, w, wrap_idx)
    H, C, Lr = (np.linalg.cholesky(W).T for W in (Q, objective.terminal, R))
    targets = _StageTargets(H, C)
    U = np.tile(u_ref, (N, 1))
    X = _constant_input_rollout(F, x0, U)
    reference = np.zeros(len(x0))
    attempted, accepted_horizons, scans = [], [], []

    def evaluate(x, u):
        a, b = linearize_trajectory(F, x[None, :], u[None, :])
        return a[0], b[0]

    derivatives = StageJacobianCache(evaluate)
    for _ in range(max_iter + 1):
        A_list, B_list = [], []

        def stages():
            for start in range(0, T_max, 16):
                end = min(start + 16, T_max)
                y, d = targets.block(X[start:end+1], goal, wrap_idx)
                du = U[start:end] - u_ref
                for j, k in enumerate(range(start, end)):
                    A, B = derivatives(X[k], U[k])
                    A_list.append(A)
                    B_list.append(B)
                    yield Stage(A, B, -(B @ du[j]), H, y[j], C, d[j], Lr)

        result = horizon_search(reference, stages(), T_min, w, stopping=stopping)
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
