"""HOP-LQR LFT composition with the same optional free-terminal certificate.

This benchmark ablation uses homogeneous error coordinates, constant positive
definite Q, R, and Qf, and time-varying A and B. Time charge w stays outside
the LFT. Storing a single triple suffices for a sequential horizon scan.
"""

import numpy as np


def _sym(a):
    return 0.5 * (a + a.T)


def stream_hop(a_seq, b_seq, q, r, qf, e0, w, t_min, t_max, prune=True):
    """Return (best horizon, cost, final prefix length) for an LTV regulator."""
    if not 1 <= t_min <= t_max <= min(len(a_seq), len(b_seq)):
        raise ValueError("invalid horizon range")
    if not np.isfinite(w) or w < 0:
        raise ValueError("w must be nonnegative")

    n, m = b_seq[0].shape
    q_inv = np.linalg.solve(q, np.eye(n))
    r_inv = np.linalg.solve(r, np.eye(m))
    terminal_inv = np.linalg.solve(qf, np.eye(n))
    best_value = np.inf
    best_horizon = None
    for k in range(t_max):
        a, b = a_seq[k], b_seq[k]
        f = q_inv @ a.T
        g = _sym(a @ f + b @ r_inv @ b.T)
        if k == 0:
            e_bar, f_bar, g_bar = q_inv, f, g
        else:
            # Both columns of this block right-hand side share a factorization.
            right = np.concatenate((f_bar.T, f), axis=1)
            solved = np.linalg.solve(q_inv + g_bar, right)
            ef, ff = solved[:, :n], solved[:, n:]
            e_bar = _sym(e_bar - f_bar @ ef)
            f_bar = f_bar @ ff
            g_bar = _sym(g - f.T @ ff)

        t = k + 1
        if t < t_min:
            continue
        # P0(S)^{-1} = Ebar - Fbar (S^{-1}+Gbar)^{-1} Fbar^T.
        value_inverse = _sym(e_bar - f_bar @ np.linalg.solve(terminal_inv + g_bar, f_bar.T))
        value = 0.5 * float(e0 @ np.linalg.solve(value_inverse, e0)) + t * w
        if value < best_value:
            best_horizon, best_value = t, value
        if prune:
            # The limit S -> 0 gives P0(0)^{-1} = Ebar.
            lower = 0.5 * float(e0 @ np.linalg.solve(e_bar, e0)) + (t + 1) * w
            if lower > best_value + 1e-10 * max(1.0, abs(best_value)):
                break
    return best_horizon, best_value, t
