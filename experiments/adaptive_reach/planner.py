"""Cache fixed LTI operators and apply PACES or Reach to a new observation."""

from dataclasses import replace
from hashlib import sha256
from threading import Lock
from time import perf_counter_ns

import numpy as np

from experiments.multistep_reach import common
from experiments.multistep_reach.actuator_floor import _box_distance_squared, riccati_steps
from experiments.multistep_reach.projected import Projected


def model_key(case):
    """Identity of the predictor, objective and limits, excluding the observation."""
    digest = sha256()
    for name in ("A", "B", "q", "r", "qf", "umin", "umax", "xmin", "xmax",
                 "dt", "first", "cap", "price"):
        array = np.ascontiguousarray(getattr(case, name), dtype="<f8")
        digest.update(f"{name}:{array.shape};".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _minimum_linear(gradient, lower, upper):
    """Minimum of each row's linear form over its coordinate box."""
    return np.sum(gradient * np.where(gradient >= 0., lower, upper), axis=1)


class _ActuatorMaps:
    """State, control and adjoint maps for every unconstrained horizon.

    Each horizon's unconstrained trajectory is linear in x0. The packed arrays
    contain the triangular set of pairs 0 <= k <= T <= cap, sorted by T then k.
    They are generated without reading an observation.
    """

    def __init__(self, case):
        cap = case.cap
        n, m = case.B.shape
        times = np.arange(cap+1)
        self.start = times*(times+1)//2
        self.end = self.start + times
        self.horizon = np.repeat(times, times+1)
        self.step = np.arange(len(self.horizon)) - self.start[self.horizon]
        self.active = np.flatnonzero(self.step < self.horizon)
        self.control_horizon = self.horizon[self.active]
        total = len(self.horizon)
        self.state = np.empty((total, n, n))
        self.input = np.empty((len(self.active), m, n))
        self.adjoint = np.empty_like(self.state)
        costs = np.empty((cap+1, n, n))
        gains = np.empty((cap+1, m, n))
        costs[0] = np.diag(case.qf)
        for length, (cost, gain) in enumerate(riccati_steps(case), 1):
            costs[length] = cost
            gains[length] = gain
        self.state[self.start] = np.eye(n)
        for k in range(cap+1):
            horizons = times[k:]
            indices = self.start[k:] + k
            remaining = horizons-k
            self.adjoint[indices] = costs[remaining] @ self.state[indices]
            # The first element is the terminal state of horizon k.
            stages = indices[1:]
            u = gains[remaining[1:]] @ self.state[stages]
            self.input[stages-horizons[1:]] = u
            self.state[stages+1] = case.A @ self.state[stages] + case.B @ u
        self.clock = times * case.price

    def lower(self, case, lo, hi):
        """Apply the cached maps to the observed x0 and current reachable boxes.

        For arbitrary nominal states/inputs xh,uh and adjoints p, expand the
        quadratic objective about xh,uh. After substitution of the dynamics the
        linear coefficients are Q*xh + A.T*p_next - p and R*uh + B.T*p_next.
        Minimize these terms over the state and actuator boxes; the terminal
        coefficient is Qf*xh_T - p_T. Add half the squared distance of every
        nominal point to its enclosing box and the fixed term p0.T*x0. This
        keeps the first-order correction even if the cached maps are rounded.
        """
        x = self.state @ case.x0
        u = self.input @ case.x0
        p = self.adjoint @ case.x0
        active, end = self.active, self.end
        k = self.step[active]
        xa, xt = x[active], x[end]
        next_p = p[active+1]
        grad_x = xa*case.q + next_p @ case.A - p[active]
        grad_u = u*case.r + next_p @ case.B
        stage = _minimum_linear(grad_x, lo[k], hi[k])
        stage += _minimum_linear(grad_u, case.umin, case.umax)
        stage += .5 * (_box_distance_squared(xa, lo[k], hi[k], case.q)
                       + _box_distance_squared(u, case.umin, case.umax, case.r)
                       - np.square(xa) @ case.q - np.square(u) @ case.r)
        terminal = .5 * (_box_distance_squared(xt, lo, hi, case.qf) - np.square(xt) @ case.qf)
        terminal += _minimum_linear(xt*case.qf - p[end], lo, hi)
        total_running = np.bincount(self.control_horizon, weights=stage, minlength=len(end))
        return self.clock + p[self.start] @ case.x0 + total_running + terminal


class _ReachModel:
    def __init__(self, case):
        self.actuator = _ActuatorMaps(case)
        self.projected = Projected(case)

    def floor(self, case, platform):
        return common.ReachFloor(case, platform.envelope, include_actuators=True,
                                 projected=self.projected, actuator_curve=self.actuator.lower)


class Prepared:
    """A solver for repeated requests with identical model coefficients and limits.

    setup_ms measures the common QP templates. The first Reach request also pays
    for its lazy model cache unless warm_reach(case) was explicitly requested.
    New observations, physical command recovery and gate decisions are timed on
    each query. Any different fixed model must use its own Prepared instance.
    """

    def __init__(self, case, platform):
        start = perf_counter_ns()
        self.key = model_key(case)
        self.platform = platform
        self.templates = common.HorizonQPs(case)
        self.setup_ms = (perf_counter_ns() - start)/1e6
        self.reach_cache_ms = 0.
        self._reach = None
        self._lock = Lock()

    def _check(self, case):
        if model_key(case) != self.key:
            raise ValueError("Prepared predictor, weights, actuator limits or horizon domain changed")

    def _warm_reach(self, case):
        if self._reach is not None:
            return 0.
        with self._lock:
            if self._reach is not None:
                return 0.
            start = perf_counter_ns()
            # Supplying a neutral observation makes any accidental x0-dependent
            # cache entry detectable by the multi-observation equivalence tests.
            fixed = replace(case, x0=np.zeros_like(case.x0))
            self._reach = _ReachModel(fixed)
            self.reach_cache_ms = (perf_counter_ns() - start)/1e6
            return self.reach_cache_ms

    def warm_reach(self, case):
        """Build only the fixed-model Reach operators and return the new build time in ms."""
        self._check(case)
        return self._warm_reach(case)

    def plan(self, case, method, gate=None):
        start = perf_counter_ns()
        self._check(case)
        if method not in ("full", "paces", "always", "adaptive"):
            raise ValueError(f"Unknown planning method {method}")
        gate_ms = 0.
        enabled = method == "always"
        if method == "adaptive":
            if gate is None:
                raise ValueError("The adaptive search requires a gate(case) callable")
            tick = perf_counter_ns()
            enabled = bool(gate(case))
            gate_ms = (perf_counter_ns()-tick)/1e6
        build = self._warm_reach(case) if enabled else 0.
        if enabled:
            result = common.plan(case, self.templates, self.platform, "reach",
                                 reach_factory=lambda observation: self._reach.floor(observation, self.platform))
        else:
            result = common.plan(case, self.templates, self.platform, "full" if method == "full" else "paces")
        result.update(reach_enabled=enabled, cache_hit=bool(enabled and build == 0.),
                      cache_build_ms=build, gate_ms=gate_ms)
        result["bound_ms"] += gate_ms + build
        result["latency_ms"] = (perf_counter_ns() - start)/1e6
        return result
