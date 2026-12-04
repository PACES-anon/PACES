"""Stage-derivative extension of the archived v3 loop.

A supplied Jacobian differentiates the exact nonlinear predict function used
for this solve. The objective, line search and prefix rule are unchanged.
"""
import numpy as np

if __package__:
    from .prefix_v3 import Stage, StageJacobianCache, _Objective, _StageTargets, _line_search, _constant_input_rollout, backward, search
else:
    from prefix_v3 import Stage, StageJacobianCache, _Objective, _StageTargets, _line_search, _constant_input_rollout, backward, search


def solve_model_prefix(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                    *, max_iter, wrap_idx, stage_jacobian, stopping="prefix", audit_pass=None):
    """stage_jacobian(F,x,u), if supplied, must differentiate this exact F."""
    if not 1 <= T_min <= T_max <= N or max_iter < 0:
        raise ValueError("require 1 <= T_min <= T_max <= N and max_iter >= 0")
    objective = _Objective(goal, u_ref, Q, R, terminal, w, wrap_idx)
    H, C, Lr = (np.linalg.cholesky(W).T for W in (Q, objective.terminal, R))
    targets = _StageTargets(H, C)
    U = np.tile(u_ref, (N, 1))
    X = _constant_input_rollout(F, x0, U)
    reference = np.zeros(len(x0))
    attempted, accepted_horizons, scans = [], [], []

    derivatives = StageJacobianCache(lambda x, u: stage_jacobian(F, x, u))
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
