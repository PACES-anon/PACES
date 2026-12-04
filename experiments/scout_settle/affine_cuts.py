"""Compile and evaluate a fixed box-QP equality-dual witness at many initial states."""
import numpy as np

from experiments.scout_screen.dual import _box_minimum, EPS, TINY


def compile_witness(case, horizons, stacked_y):
    """Return a guarded constant and minus the first multiplier for every horizon.

    Rows of stacked_y concatenate one independent length-T witness per horizon.
    Coefficients operate on A @ x0; static costs include the horizon charge.
    """
    horizons = np.asarray(horizons, dtype=int)
    y = np.asarray(stacked_y, dtype=float)
    n = len(case.x0)
    if horizons.ndim != 1 or len(horizons) == 0 or np.any(horizons < 1):
        raise ValueError("Expected positive horizon lengths")
    if y.shape != (sum(horizons), n) or not np.isfinite(y).all():
        raise ValueError("Expected finite concatenated equality multipliers")
    ends = np.cumsum(horizons)-1
    starts = ends-horizons+1
    running = np.ones(len(y), dtype=bool)
    running[ends] = False
    k = np.flatnonzero(running)
    magnitude = np.abs(y)
    dot_guard = 8*(n+2)*EPS
    inputs = _box_minimum(case.r, -y@case.B, dot_guard*(magnitude@np.abs(case.B))+TINY,
                          case.umin, case.umax)
    states = np.empty(len(y))
    gradient = y[k] - y[k+1] @ case.A
    radii = dot_guard*(magnitude[k]+magnitude[k+1]@np.abs(case.A)) + TINY
    states[k] = _box_minimum(case.q, gradient, radii, case.xmin, case.xmax)
    states[ends] = _box_minimum(case.qf, y[ends], np.zeros_like(y[ends]), case.xmin, case.xmax)
    clock = case.price*horizons
    total = np.add.reduceat(inputs+states, starts)
    absolute = np.add.reduceat(np.abs(inputs)+np.abs(states), starts)
    guard = 8*(horizons+n+2)*EPS*(absolute + np.abs(clock) + 1.)
    return total + clock - guard, -y[starts].copy()


class AffineEnvelope:
    """Maximum of guarded cuts at each horizon, for one fixed set of coefficients."""

    def __init__(self, constants, coefficients):
        self.constants = np.ascontiguousarray(constants, dtype=float)
        self.coefficients = np.ascontiguousarray(coefficients, dtype=float)
        if (self.constants.ndim != 2 or self.coefficients.ndim != 3
                or self.coefficients.shape[:2] != self.constants.shape
                or not self.constants.size or not np.isfinite(self.constants).all()
                or not np.isfinite(self.coefficients).all()):
            raise ValueError("Invalid offline horizon cuts")
        self.max_coeff = np.max(np.abs(self.coefficients), axis=(0, 1))
        self.max_constant = np.max(np.abs(self.constants))

    def lower(self, case, x=None):
        """Evaluate the fixed intercept, initial-state quadratic and linear RHS term."""
        if x is None:
            x = case.x0
        rhs = case.A @ x
        initial = .5 * (np.square(x) @ case.q)
        scale = self.max_coeff @ (np.abs(case.A) @ np.abs(x))
        guard = 16*(len(x)+2)*EPS*(scale+abs(initial)+self.max_constant+1.)
        curves = self.constants + self.coefficients @ rhs
        lower = np.max(curves, axis=0) + initial - guard
        return np.where(np.isfinite(lower), lower, -np.inf)
