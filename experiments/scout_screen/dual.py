"""Transfer equality multipliers between horizons of one stationary, box-constrained QP."""

import numpy as np

EPS = np.finfo(float).eps
TINY = np.finfo(float).tiny


def _box_minimum(weight, center, radius, lo, hi):
    """Lower-bound min_x (w*x²/2 + c*x) for c in [center-radius,center+radius]."""
    bounded = np.isfinite(lo) & np.isfinite(hi)
    # The Scout position/yaw box is free and strictly penalized. All other
    # coordinates have two finite faces, including cost-free target speeds.
    if np.any(~bounded & (np.isfinite(lo) | np.isfinite(hi) | (weight <= 0))):
        raise ValueError("Expected finite boxes or free, strictly penalized coordinates")
    values = np.zeros(center.shape[0])
    magnitude = np.zeros_like(values)
    if np.any(bounded):
        w = weight[bounded]
        c, e = center[:, bounded], radius[:, bounded]
        a, b = lo[bounded], hi[bounded]
        z = np.clip(-c / np.where(w > 0, w, 1.), a, b)
        # z is any trial point. The tangent at z is a global lower bound,
        # including when locating the minimum on an active face was rounded.
        slope = w*z + c
        half_square = .5 * w*z*z
        limit = np.maximum(np.abs(a), np.abs(b))
        values += np.sum(np.minimum(slope*a, slope*b) - half_square - e*limit, axis=1)
        magnitude += np.sum((np.abs(w*z)+np.abs(c)+e)*limit + half_square, axis=1)
    if np.any(~bounded):
        e = np.abs(center[:, ~bounded]) + radius[:, ~bounded]
        negative_min = .5*e*e / weight[~bounded]
        values -= np.sum(negative_min, axis=1)
        magnitude += np.sum(negative_min, axis=1)
    return values - 64*EPS*(magnitude+1.)


def _tail_curve(case, ys):
    """Evaluate all terminal-aligned suffixes in a single backwards sum."""
    n = ys.shape[1]
    cap = len(ys)
    eps_dot = 8*(n+2)*EPS
    abs_y = np.abs(ys)
    by = -ys @ case.B
    rad_u = eps_dot*(abs_y @ np.abs(case.B)) + TINY
    inputs = _box_minimum(case.r, by, rad_u, case.umin, case.umax)
    grad = ys[:-1] - ys[1:] @ case.A
    rad_x = eps_dot*(abs_y[:-1] + abs_y[1:] @ np.abs(case.A)) + TINY
    state = _box_minimum(case.q, grad, rad_x, case.xmin, case.xmax)
    terminal = _box_minimum(case.qf, ys[-1:], np.zeros_like(ys[-1:]), case.xmin, case.xmax)
    stages = inputs + np.r_[state, terminal]
    # Each suffix starts at the SAME observation, regardless of where its
    # multipliers were borrowed. Add the fixed stage cost and first RHS here.
    x = case.x0
    initial = .5*(x*x @ case.q)
    rhs = case.A @ x
    offsets = -(ys @ rhs)[::-1]
    tail = np.cumsum(stages[::-1])
    horizons = np.arange(1, cap+1)
    clock = case.price*horizons
    absolute_sum = np.cumsum((np.abs(inputs) + np.abs(np.r_[state, terminal]))[::-1])
    rhs_magnitude = (abs_y @ (np.abs(case.A) @ np.abs(x)))[::-1]
    pad = (8*(cap+n+2)*EPS)*(absolute_sum+rhs_magnitude+np.abs(clock)+abs(initial)+1.)
    return np.r_[-np.inf, initial+clock+offsets+tail-pad]


def _head_curve(case, ys):
    """Truncate a single multiplier trajectory at each candidate's terminal state."""
    cap, n = ys.shape
    eps_dot = 8*(n+2)*EPS
    abs_y = np.abs(ys)
    inputs = _box_minimum(case.r, -ys @ case.B, eps_dot*(abs_y @ np.abs(case.B))+TINY,
                          case.umin, case.umax)
    grad = ys[:-1] - ys[1:] @ case.A
    radius = eps_dot*(abs_y[:-1] + abs_y[1:] @ np.abs(case.A)) + TINY
    state = _box_minimum(case.q, grad, radius, case.xmin, case.xmax)
    terminal = _box_minimum(case.qf, ys, np.zeros_like(ys), case.xmin, case.xmax)
    x = case.x0
    initial = .5*(x*x @ case.q)
    rhs = case.A @ x
    offset = -(ys[0] @ rhs)
    clock = case.price*np.arange(1,cap+1)
    prefix = np.cumsum(inputs+np.r_[0.,state])
    absolute_sum = np.cumsum(np.abs(inputs)+np.r_[0.,np.abs(state)])
    scale = abs(initial) + abs_y[0] @ (np.abs(case.A) @ np.abs(x))
    pad = 8*(cap+n+2)*EPS*(absolute_sum+np.abs(terminal)+np.abs(clock)+scale+1.)
    return np.r_[-np.inf, initial+clock+offset+prefix+terminal-pad]


def transfer(case, pivot, eq_dual, lo=None, hi=None):
    """Take any pivot dual and return a candidate-specific lower bound indexed by T.

    The state and actuator domains used here are the physical boxes constant
    across steps. lo and hi may contain a tighter reach tube used by other
    bounds. Stationarity allows a target horizon H to borrow the last H equality
    multipliers. For H > pivot, pad at the initial end. Both constant and linear
    extensions are legal dual witnesses. These operations change no primal data.
    """
    y = np.asarray(eq_dual, dtype=float)
    if not 1 <= pivot <= case.cap or y.shape != (pivot,len(case.x0)) or not np.isfinite(y).all():
        raise ValueError("Expected finite equality multipliers, one row per pivot step")
    pad = case.cap-pivot
    sequence = np.empty((case.cap,y.shape[1]))
    sequence[pad:] = y
    sequence[:pad] = y[0]
    lower = _tail_curve(case, sequence)
    if pad and pivot >= 2:
        sequence[:pad] += np.arange(pad, 0, -1)[:, None]*(y[0]-y[1])
        extrapolated = _tail_curve(case, sequence)
        lower[pivot+1:] = np.maximum(lower[pivot+1:], extrapolated[pivot+1:])
    sequence[:pivot] = y
    sequence[pivot:] = 0.
    lower = np.maximum(lower, _head_curve(case, sequence))
    # A nonfinite lower bound cannot eliminate a candidate.
    return np.where(np.isfinite(lower), lower, -np.inf)
