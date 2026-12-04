"""Fixed-horizon iLQR for the docking comparisons; built independently of HOP."""
import numpy as np


def _error(value, reference, wrap):
    delta = value - reference
    for i in wrap or ():
        delta[..., i] = (delta[..., i] + np.pi) % (2 * np.pi) - np.pi
    return delta


def _linearize(F, x, u):
    eps = 1e-5
    A = np.empty((len(x), len(x)))
    B = np.empty((len(x), len(u)))
    for j in range(len(x)):
        v = np.zeros_like(x)
        v[j] = eps
        A[:, j] = (F(x + v, u) - F(x - v, u)) / (2 * eps)
    for j in range(len(u)):
        v = np.zeros_like(u)
        v[j] = eps
        B[:, j] = (F(x, u + v) - F(x, u - v)) / (2 * eps)
    return A, B


def solve_fixed(F, x0, goal, ur, Q, R, Qf, price, N, lo, hi,
                *, max_iter, wrap_idx, horizon):
    if not lo <= horizon <= hi <= N:
        raise ValueError("fixed horizon outside allowed interval")
    T = horizon
    U = np.tile(ur, (T, 1))
    X = np.empty((T + 1, len(x0)))
    X[0] = x0
    for t in range(T):
        X[t + 1] = F(X[t], U[t])

    def objective(X, U):
        e = _error(X, goal, wrap_idx)
        v = U - ur
        return (np.sum((e[:-1] @ Q) * e[:-1]) + np.sum((v @ R) * v)
                + e[-1] @ Qf @ e[-1]) / 2 + T * price

    accepted = []
    for _ in range(max_iter + 1):
        e = _error(X, goal, wrap_idx)
        p, P = Qf @ e[-1], Qf.copy()
        policy = []
        for t in range(T - 1, -1, -1):
            A, B = _linearize(F, X[t], U[t])
            qx = Q @ e[t] + A.T @ p
            qu = R @ (U[t] - ur) + B.T @ p
            qxx = Q + A.T @ P @ A
            quu = R + B.T @ P @ B
            qux = B.T @ P @ A
            # Match the tutorial's control damping plus first Cholesky jitter.
            reg = (quu + quu.T) / 2 + (1e-3 + 1e-9) * np.eye(len(ur))
            lower = np.linalg.cholesky(reg)
            gain = -np.linalg.solve(lower.T, np.linalg.solve(lower, np.column_stack((qu, qux))))
            k, K = gain[:, 0], gain[:, 1:]
            p = qx + K.T @ qu + qux.T @ k + K.T @ quu @ k
            P = qxx + K.T @ qux + qux.T @ K + K.T @ quu @ K
            P = (P + P.T) / 2
            policy.append((k, K))
        policy.reverse()
        old = objective(X, U)
        for step in (1.0, 0.5, 0.25, 0.1, 0.05):
            x_new, u_new = np.empty_like(X), np.empty_like(U)
            x_new[0] = x0
            for t, (k, K) in enumerate(policy):
                u_new[t] = U[t] + K @ _error(x_new[t], X[t], wrap_idx) + step * k
                x_new[t + 1] = F(x_new[t], u_new[t])
            if np.isfinite(x_new).all() and objective(x_new, u_new) < old:
                X, U = x_new, u_new
                accepted.append(T)
                break
    return {"X": X, "U": U, "T_star": T, "T_hist": accepted,
            "scanned": [T] * (max_iter + 1)}
