"""Causal lateral-drift compensation for forward approaches to a planar dock.

The state is (world x, world y, heading, forward speed). Create a controller
per episode. Supply monotonic release times in seconds and the observed state.
The wrapped solver runs its usual dynamics, horizon search, and line search
on a corrected prediction and a lateral approach reference.
"""
import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SlipPrediction:
    """Euler prediction with a fixed body-lateral speed for this one solve."""
    base_model: object
    slip_speed: float
    dt: float

    def __call__(self, state, control):
        next_state = np.array(self.base_model(state, control), dtype=float, copy=True)
        displacement = self.dt * self.slip_speed
        next_state[0] -= displacement * math.sin(state[2])
        next_state[1] += displacement * math.cos(state[2])
        return next_state


class DockingCapture:
    """Estimate body-frame drift from measured displacements, then solve once.

    The initial 0.6 s of zero-drift prior damps velocity noise on first updates.
    During approach the virtual goal cancels 2.4 s of predicted drift and
    increases lateral tracking feedback by up to 35%. The latter tapers away
    over the last 0.25 m of longitudinal approach. Scoring uses the true goal.
    """

    def __init__(self, solver, *, prediction_dt=0.1):
        if not math.isfinite(prediction_dt) or prediction_dt <= 0.0:
            raise ValueError("prediction_dt must be finite and positive")
        self.solver = solver
        self.prediction_dt = prediction_dt
        self._last = None
        self._last_time = None
        self._lateral_travel = 0.
        self._duration = 0.
        self.slip_speed = 0.
        self.last_target = None

    def observe(self, elapsed_s, state):
        z = np.asarray(state, dtype=float)
        if z.shape != (4,) or not np.isfinite(z).all() or not math.isfinite(elapsed_s):
            raise ValueError("expected a finite time and a four-component observation")
        if self._last is not None:
            interval = elapsed_s - self._last_time
            if interval <= 0.:
                raise ValueError("observation time must increase at each release")
            old = self._last
            half_turn = .5 * math.remainder(z[2] - old[2], 2*math.pi)
            mid_heading = old[2] + half_turn
            observed_lateral = (-math.sin(mid_heading) * (z[0] - old[0])
                                + math.cos(mid_heading) * (z[1] - old[1]))
            # Simpson integration of the body-forward velocity projected on the
            # midpoint normal. Its midpoint contribution vanishes.
            expected_lateral = interval * (z[3] - old[3]) * math.sin(half_turn) / 6.
            self._lateral_travel += observed_lateral - expected_lateral
            self._duration += interval
            self.slip_speed = max(-.1, min(.1, self._lateral_travel / (.6 + self._duration)))
        self._last_time = elapsed_s
        self._last = z.copy()
        return self.slip_speed

    def approach_goal(self, state, goal):
        target = np.array(goal, dtype=float, copy=True)
        c, s = math.cos(target[2]), math.sin(target[2])
        dx, dy = state[0] - target[0], state[1] - target[1]
        lateral = -s*dx + c*dy
        remaining = -(c*dx + s*dy)
        approach_fraction = max(0., min(1., remaining / .25))
        offset = -2.4*self.slip_speed - .35*lateral*approach_fraction
        target[0] -= s*offset
        target[1] += c*offset
        return target

    def solve_at(self, elapsed_s, F, x0, goal, *args, **kwargs):
        slip = self.observe(elapsed_s, x0)
        model = SlipPrediction(F, slip, self.prediction_dt)
        target = self.approach_goal(x0, goal)
        self.last_target = tuple(map(float, target))
        return self.solver(model, x0, target, *args, **kwargs)
