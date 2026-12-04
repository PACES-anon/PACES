"""Numerically feasible Scout horizon candidates starting at measured wheel speeds."""

from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from fractions import Fraction
from time import perf_counter_ns

import clarabel
import numpy as np

from experiments.adaptive_reach.planner import Prepared as CachedPrepared
from experiments.multistep_reach import scout


class UnrecoverableWheel(ValueError):
    """The current measurement leaves no acceleration satisfying the first-step boxes."""


class UnresolvedBoundary(ArithmeticError):
    """A narrow feasible interval or cost change could not be resolved numerically."""


def _interval(v, amin, amax, vlo, vhi, clo, chi, h, g):
    """Feasible interval for one acceleration, using the original binary64 coefficients."""
    low = max(amin, (vlo-v)/h, (clo-v)/g)
    high = min(amax, (vhi-v)/h, (chi-v)/g)
    eps = np.finfo(float).eps
    if high-low > 128*eps*max(1., abs(low), abs(high)):
        return low, high
    v, amin, amax, vlo, vhi, clo, chi, h, g = map(
        Fraction.from_float, map(float, (v, amin, amax, vlo, vhi, clo, chi, h, g)))
    lower = max(amin, (vlo-v)/h, (clo-v)/g)
    upper = min(amax, (vhi-v)/h, (chi-v)/g)
    if lower > upper:
        raise UnrecoverableWheel("Empty wheel-acceleration interval for the next prediction step")
    low, high = float(lower), float(upper)
    if Fraction.from_float(low) < lower:
        low = float(np.nextafter(low, np.inf))
    if Fraction.from_float(high) > upper:
        high = float(np.nextafter(high, -np.inf))
    if low > high:
        raise UnresolvedBoundary("No binary64 acceleration represents the nonempty interval")
    return low, high


def _first_step(case):
    """A feasible first step admits a continuation at zero acceleration on this Scout model."""
    for j in range(2):
        _wheel_interval(case, case.x0[2+j], j)


def _wheel_interval(case, v, j):
    return _interval(v, case.umin[j], case.umax[j], case.xmin[2+j], case.xmax[2+j],
                     case.xmin[4+j], case.xmax[4+j], case.B[2+j,j], case.B[4+j,j])


def _rollout(case, controls):
    states = np.empty((len(controls)+1, 6))
    states[0] = case.x0
    for k, control in enumerate(controls):
        states[k+1] = case.A @ states[k] + case.B @ control
    return states


def _violation(case, controls, states):
    # The measured initial state is fixed. Bounds constrain every subsequent state.
    return max(0., np.max(case.xmin-states[1:]), np.max(states[1:]-case.xmax),
               np.max(case.umin-controls), np.max(controls-case.umax))


def _cost(case, controls, states):
    return float(.5*(np.square(states[:-1]).sum(axis=0) @ case.q
                     + np.square(controls).sum(axis=0) @ case.r
                     + np.square(states[-1]) @ case.qf) + case.price*len(controls))


def _repair(case, proposed):
    """Project only optimization variables, then roll forward the unchanged prediction."""
    states = np.empty((len(proposed)+1, 6))
    states[0] = case.x0
    controls = np.empty_like(proposed)
    for k, step in enumerate(proposed):
        for j in range(2):
            lo, hi = _wheel_interval(case, states[k,2+j], j)
            # Choose an interior representable point when the interval has width.
            # The final acceptance below always uses the original bounds.
            pad = min(1e-10*max(1., abs(lo), abs(hi)), (hi-lo)/4)
            controls[k,j] = min(hi-pad, max(lo+pad, step[j]))
        states[k+1] = case.A @ states[k] + case.B @ controls[k]
    if _violation(case, controls, states) > 0.:
        raise UnresolvedBoundary("Representable repaired candidate failed exact box comparisons")
    return controls, states


class _Platform:
    @staticmethod
    def command_queue(case, controls, states):
        # The two target-state rows equal v + g a for each prediction step.
        # The exact command reconstruction uses the same evaluation as the original planner.
        targets = states[:-1,2:4] + np.diag(case.B[4:6])*controls
        if (not np.isfinite(targets).all() or not np.isfinite(states).all()
                or np.any(targets < case.xmin[4:6]) or np.any(targets > case.xmax[4:6])
                or not np.array_equal(targets, states[1:,4:6])):
            raise UnresolvedBoundary("Selected motor targets failed physical command reconstruction")
        return targets

    @staticmethod
    def envelope(case):
        wheel = case.x0[2:4]
        if np.any(wheel < case.xmin[2:4]) or np.any(wheel > case.xmax[2:4]):
            # The baseline enclosure intersects wheel reach with a fixed box at k=0.
            # Widen just this relaxation to include v0; every feasible constrained
            # trajectory from the same v0 remains enclosed at every future index.
            lo, hi = case.xmin.copy(), case.xmax.copy()
            lo[2:4] = np.minimum(lo[2:4], wheel)
            hi[2:4] = np.maximum(hi[2:4], wheel)
            case = replace(case, xmin=lo, xmax=hi)
        return scout.envelope(case)


@dataclass
class _Stats:
    repaired: set = field(default_factory=set)
    max_control_correction: float = 0.
    max_repaired_cost_change: float = 0.


class _RecoveryQPs:
    """Use the existing sparse QP layout. Validate or minimally repair each solver output."""

    def __init__(self, templates):
        self.tables = templates.tables
        self.options = templates.options
        self.stats = ContextVar("scout_repair_stats")

    def raw_solution(self, case, t, first_state):
        quadratic, linear, matrix, rhs_template, cones = self.tables[t]
        rhs = rhs_template.copy()
        rhs[:6] = first_state
        solution = clarabel.DefaultSolver(quadratic, linear, matrix, rhs, cones, self.options).solve()
        if str(solution.status) not in {"Solved", "AlmostSolved"}:
            raise RuntimeError(f"{case.name}, horizon {t}: {solution.status}")
        return solution

    def solve(self, case, t, first_state):
        return self.recover(case, t, self.raw_solution(case, t, first_state))

    def recover(self, case, t, solution):
        # Exactly the legacy provisional control when it already satisfies the boxes.
        controls = np.asarray(solution.x[6*t:]).reshape(t, 2)
        controls *= 1.0 - 1e-8
        states = _rollout(case, controls)
        value = _cost(case, controls, states)
        if not np.isfinite(value):
            raise ArithmeticError("Nonfinite candidate objective")
        if _violation(case, controls, states) > 0.:
            new_controls, new_states = _repair(case, controls)
            new_value = _cost(case, new_controls, new_states)
            difference = abs(new_value-value)
            # A repair is a numerical correction, not an alternative tracking policy.
            # This bounds its distance in objective from the provisional rollout,
            # not the optimization gap with respect to the unknown exact minimum.
            if not np.isfinite(new_value) or difference > 1e-7*max(1., abs(value)):
                raise UnresolvedBoundary("Numerical repair exceeds the objective perturbation guard")
            stats = self.stats.get()
            stats.repaired.add(t)
            stats.max_control_correction = max(stats.max_control_correction,
                                               float(np.max(np.abs(new_controls-controls))))
            stats.max_repaired_cost_change = max(stats.max_repaired_cost_change, difference)
            value, controls, states = new_value, new_controls, new_states
        return value, controls, states, 0.


class RecoveryPrepared(CachedPrepared):
    """Drop-in Scout planner with original full, prefix and actuator-aware searches."""

    def __init__(self, case, platform=scout):
        A, B = scout._model()
        if (platform is not scout or not np.array_equal(case.A, A) or not np.array_equal(case.B, B)
                or not np.array_equal(case.xmin[2:4], case.xmin[4:6])
                or not np.array_equal(case.xmax[2:4], case.xmax[4:6])
                or not np.all(np.isneginf(case.xmin[:2])) or not np.all(np.isposinf(case.xmax[:2]))
                or not np.all(case.umin <= 0.) or not np.all(case.umax >= 0.)):
            raise ValueError("Expected the Scout wheel/target model and common side-speed limits")
        super().__init__(case, _Platform)
        self.templates = _RecoveryQPs(self.templates)

    def plan(self, case, method, gate=None):
        start = perf_counter_ns()
        if not np.isfinite(case.x0).all():
            raise ValueError("Nonfinite Scout observation")
        _first_step(case)
        stats = _Stats()
        token = self.templates.stats.set(stats)
        try:
            result = super().plan(case, method, gate)
        finally:
            self.templates.stats.reset(token)
        v0 = case.x0[2:4]
        result.update(overspeed_mps=float(max(0., np.max(case.xmin[2:4]-v0),
                                              np.max(v0-case.xmax[2:4]))),
                      repaired_candidates=len(stats.repaired), selected_repaired=result["T"] in stats.repaired,
                      max_control_correction=stats.max_control_correction,
                      max_repaired_cost_change=stats.max_repaired_cost_change)
        result["latency_ms"] = (perf_counter_ns()-start)/1e6
        return result


Prepared = RecoveryPrepared
