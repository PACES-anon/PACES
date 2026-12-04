"""iLQR backward recursion with a shared factor for both policy gains."""
import numpy as np
from scipy.linalg.lapack import dpotrf, dpotrs


def iLQR_backward_pass(A_list, B_list, X, U, xg, u_ref, Q, R, alpha, T_star,
                       lm=1e-3, wrap_idx=None):
    """Compute the tutorial's regularized gains on the requested trajectory prefix."""
    n, m = X.shape[1], U.shape[1]
    terminal = np.asarray(alpha, dtype=float)
    if terminal.ndim == 0:
        terminal = float(terminal) * np.eye(n)
    elif terminal.ndim == 1:
        terminal = np.diag(terminal)
    else:
        terminal = 0.5 * (terminal + terminal.T)

    errors = X[:T_star + 1] - xg
    if wrap_idx:
        errors = np.asarray(errors, dtype=float)
        for index in wrap_idx:
            errors[:, index] = (errors[:, index] + np.pi) % (2 * np.pi) - np.pi
    value_x = terminal @ errors[-1]
    value_xx = terminal
    cost_x = (Q @ errors[:-1, :, None])[:, :, 0]
    cost_u = (R @ (U[:T_star] - u_ref)[:, :, None])[:, :, 0]
    feedforward, feedback = [None] * T_star, [None] * T_star
    identity = np.eye(m)
    damping = lm * identity
    rhs = np.empty((m, n + 1), order="F")

    for k in reversed(range(T_star)):
        A, B = A_list[k], B_list[k]
        state_grad = cost_x[k] + A.T @ value_x
        input_grad = cost_u[k] + B.T @ value_x
        input_value = B.T @ value_xx
        state_hess = Q + A.T @ value_xx @ A
        input_hess = R + input_value @ B
        coupling = input_value @ A

        # The tutorial checks positive definiteness before adding solver jitter.
        # Adding the jitter first can accept a step the original would reject.
        regularized = 0.5 * (input_hess + input_hess.T) + damping
        if m:
            _, info = dpotrf(regularized, lower=1, clean=0)
            if info:
                return None, None, False
            jitter = 1e-9
            for _ in range(8):
                factor, info = dpotrf(regularized + jitter * identity, lower=1, clean=0)
                if info == 0:
                    break
                jitter *= 10.
            else:
                raise np.linalg.LinAlgError("chol_solve failed")
            rhs[:, 0] = -input_grad
            rhs[:, 1:] = -coupling
            gains, info = dpotrs(factor, rhs, lower=1)
            if info:
                raise np.linalg.LinAlgError("gain solve failed")
        else:
            gains = np.empty((0, n + 1))
        step, gain = gains[:, 0], gains[:, 1:]
        feedforward[k], feedback[k] = step, gain
        gain_hessian = gain.T @ input_hess
        value_x = state_grad + gain.T @ input_grad + coupling.T @ step + gain_hessian @ step
        updated = state_hess + gain.T @ coupling + coupling.T @ gain + gain_hessian @ gain
        value_xx = 0.5 * (updated + updated.T)
    return feedforward, feedback, True
