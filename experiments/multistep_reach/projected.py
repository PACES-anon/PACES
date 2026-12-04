"""Multistep cost bound for an LTI predictor with box-bounded inputs.

For a suffix of length j the terminal residual lies in
P[j] (mean + S z) + W[j], with P[j] = Qf^(1/2) A^j. The box encloses
W[j] = sum_i Qf^(1/2) A^i B [umin, umax]. Its nearest separating
direction gives a scalar residual bound. Another direction stacks the running
and terminal residuals. Each test charges the free-prefix cost ||z||^2/2 once.
"""

import numpy as np


def terminal_factor(weight):
    weight = np.asarray(weight, dtype=float)
    if weight.ndim == 2:
        diagonal = np.diag(weight)
        if np.array_equal(weight, np.diag(diagonal)):
            weight = diagonal
        else:
            if not np.allclose(weight, weight.T, atol=1e-14, rtol=0):
                raise ValueError("terminal weight must be symmetric")
            values, axes = np.linalg.eigh((weight + weight.T) / 2)
            if np.min(values) < 0:
                raise ValueError("terminal weight must be positive semidefinite")
            return np.sqrt(values)[:, None] * axes.T
    if weight.ndim != 1 or not np.all(weight >= 0):
        raise ValueError("expected nonnegative terminal weights")
    return np.diag(np.sqrt(weight))


class Projected:
    """Build the input reach tubes inside each measured planning request.

    The predictor is x' = A x + B u, the goal is zero, and the terminal
    penalty is x' Qf x / 2. State constraints may shrink the feasible
    set further. The online bound needs the free-prefix covariance S S'
    and its center, including when S has deficient rank.
    """

    def __init__(self, case):
        self.cap = case.cap
        self.price = case.price
        A = np.asarray(case.A, dtype=float)
        B = np.asarray(case.B, dtype=float)
        lower = np.asarray(case.umin, dtype=float)
        upper = np.asarray(case.umax, dtype=float)
        if np.any(lower > upper) or not np.all(np.isfinite([lower, upper])):
            raise ValueError("finite lower and upper input limits are required")
        center = (lower + upper) / 2
        radius = (upper - lower) / 2
        running = terminal_factor(case.q)
        arrival = terminal_factor(case.qf)
        self.running_rows = running.shape[0]
        projection = np.vstack((running, arrival))
        rows, n = projection.shape
        self.maps = np.empty((self.cap + 1, rows, n))
        self.offsets = np.empty((self.cap + 1, rows))
        self.radii = np.empty_like(self.offsets)
        offset = np.zeros(rows)
        reach = np.zeros(rows)
        self.maps[0] = projection
        self.offsets[0] = offset
        self.radii[0] = reach
        for j in range(1, self.cap + 1):
            input_map = projection @ B
            offset += input_map @ center
            reach += np.abs(input_map) @ radius
            projection = projection @ A
            self.maps[j] = projection
            self.offsets[j] = offset
            self.radii[j] = reach
        self.steps = np.arange(1, self.cap + 1)
        self.guard = 32 * np.finfo(float).eps * (self.cap + 1) * max(1, n)

    def _direction(self, mean, times, rows):
        maps = self.maps[times, rows]
        radii = self.radii[times, rows]
        centers = maps @ mean + self.offsets[times, rows]
        # Enlarge each box to reduce roundoff sensitivity. The online
        # implementation computes the real-arithmetic formula in binary64.
        distances = np.maximum(np.abs(centers) - radii
                               - self.guard * (1 + np.abs(centers) + radii), 0)
        residual = np.copysign(distances, centers)
        squared_distance = np.sum(residual**2, axis=1)
        directions = (residual[:, None, :] @ maps)[:, 0, :]
        return squared_distance, directions

    def _cost(self, d2, h, gram):
        # In unnormalized coordinates a separation d2 and latent variation
        # h z give an excess of d2^2 / (2 (d2 + h gram h')).
        variance = np.sum((h @ gram) * h, axis=1)
        variance = np.maximum(variance, 0) + self.guard * (
            d2 + np.max(np.abs(gram)) * np.sum(np.abs(h), axis=1)**2
        )
        ratio = np.divide(variance, d2, out=np.zeros_like(d2), where=d2 > 0)
        return .5 * d2 / (1 + ratio)

    def lower(self, t, mean, gram, free):
        """Lower-bound every arrival strictly later than t; an empty suffix costs infinity."""
        count = self.cap - t
        if count == 0:
            return float("inf")
        if count < 0 or t < 0:
            raise ValueError("stage index is outside the planning domain")
        base = free + (t + 1) * self.price
        split = self.running_rows
        final_d2, final_h = self._direction(mean, slice(1, count+1), slice(split, None))
        run_d2, run_h = self._direction(mean, slice(count), slice(split))
        # The j-step running residual includes times 0 through j-1. Stacking
        # these coordinates with the arrival residual permits one application
        # of the prefix latent penalty across the entire suffix.
        joint_d2 = np.cumsum(run_d2) + final_d2
        joint_h = np.cumsum(run_h, axis=0) + final_h
        floor = np.maximum(self._cost(final_d2, final_h, gram), self._cost(joint_d2, joint_h, gram))
        bound = free + np.min((t + self.steps[:count]) * self.price + floor)
        return float(bound) if np.isfinite(bound) else base
