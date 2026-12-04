"""Paired constrained horizon searches on a stationary discrete prediction model."""

from dataclasses import dataclass
from time import perf_counter_ns

import clarabel
import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class Case:
    name: str
    x0: np.ndarray
    A: np.ndarray
    B: np.ndarray
    q: np.ndarray
    r: np.ndarray
    qf: np.ndarray
    umin: np.ndarray
    umax: np.ndarray
    xmin: np.ndarray
    xmax: np.ndarray
    dt: float
    first: int
    cap: int
    price: float


class HorizonQPs:
    """Common observation-independent sparse templates. Each query makes fresh QP solvers."""

    def __init__(self, case):
        n, m = case.B.shape
        self.tables = {}
        options = clarabel.DefaultSettings()
        options.verbose = False
        options.max_threads = 1
        options.tol_gap_abs = options.tol_gap_rel = options.tol_feas = 1e-10
        self.options = options
        for t in range(case.first, case.cap + 1):
            eye = sparse.eye(t, format="csc")
            shift = sparse.diags(np.ones(t - 1), -1, shape=(t, t), format="csc")
            state = sparse.eye(n*t) - sparse.kron(shift, case.A)
            dynamics = sparse.hstack((state, -sparse.kron(eye, case.B)), format="csc")
            low = np.r_[np.tile(case.xmin, t), np.tile(case.umin, t)]
            high = np.r_[np.tile(case.xmax, t), np.tile(case.umax, t)]
            ident = sparse.eye(t*(n+m), format="csr")
            lo, hi = np.isfinite(low), np.isfinite(high)
            matrix = sparse.vstack((dynamics, ident[hi], -ident[lo]), format="csc")
            bounds = np.r_[high[hi], -low[lo]]
            rhs = np.r_[np.zeros(n*t), bounds]
            cones = [clarabel.ZeroConeT(n*t), clarabel.NonnegativeConeT(len(bounds))]
            weights = np.r_[np.tile(case.q, t-1), case.qf, np.tile(case.r, t)]
            self.tables[t] = (sparse.diags(weights, format="csc"), np.zeros(t*(n+m)),
                              matrix, rhs, cones)

    def solve(self, case, t, first_state):
        n, m = case.B.shape
        quadratic, linear, matrix, rhs_template, cones = self.tables[t]
        rhs = rhs_template.copy()
        rhs[:n] = first_state
        solution = clarabel.DefaultSolver(quadratic, linear, matrix, rhs, cones, self.options).solve()
        if str(solution.status) not in {"Solved", "AlmostSolved"}:
            raise RuntimeError(f"{case.name}, horizon {t}: {solution.status}")
        controls = np.asarray(solution.x[n*t:]).reshape(t, m)
        # Zero input is feasible from every benchmark observation. A small
        # convex move toward it supplies an interior witness for the original
        # constraints when the numerical solution is at an actuator limit.
        controls *= 1.0 - 1e-8
        states = np.empty((t+1, n))
        states[0] = case.x0
        for k, control in enumerate(controls):
            states[k+1] = case.A @ states[k] + case.B @ control
        violation = max(0.0, np.max(case.xmin - states[1:]), np.max(states[1:] - case.xmax),
                        np.max(case.umin - controls), np.max(controls - case.umax))
        if violation > 0.:
            raise ArithmeticError(f"{case.name}, horizon {t}: constraint violation {violation}")
        cost = .5*(np.square(states[:-1]).sum(axis=0) @ case.q
                   + np.square(controls).sum(axis=0) @ case.r
                   + np.square(states[-1]) @ case.qf) + case.price*t
        if not np.isfinite(cost):
            raise ArithmeticError("nonfinite candidate")
        return float(cost), controls, states, float(violation)


class FreePrefix:
    """PACES free endpoint message, obtained by relaxing the actuator inequalities."""

    def __init__(self, case):
        self.mean = case.x0.copy()
        n = len(case.x0)
        self.root = np.zeros((n, n))
        self.free = 0.
        self.h = np.sqrt(case.q)
        self.joint = np.zeros((2*n, 2*n + len(case.r)))
        self.joint[:n, :n] = np.eye(n)
        self.joint[n:, 2*n:] = case.B / np.sqrt(case.r)

    def advance(self, case):
        n = len(self.mean)
        self.joint[:n, n:2*n] = self.h[:, None]*self.root
        self.joint[n:, n:2*n] = case.A @ self.root
        factor = np.linalg.qr(self.joint.T, mode="r").T
        innovation = np.linalg.solve(factor[:n, :n], -self.h*self.mean)
        self.free += .5*(innovation @ innovation)
        self.mean = case.A @ self.mean + factor[n:, :n] @ innovation
        self.root = factor[n:, n:]


class ReachFloor:
    def __init__(self, case, envelope, include_actuators, *, projected=None, actuator_curve=None):
        from .projected import Projected
        from .actuator_floor import floors
        lo, hi = envelope(case)
        distance = np.maximum(0., np.maximum(lo, -hi))
        stage = .5*np.square(distance) @ case.q
        terminal = .5*np.square(distance) @ case.qf
        self.cumulative = np.r_[0., np.cumsum(stage[:-1])]
        arrival = self.cumulative + terminal + np.arange(case.cap+1)*case.price
        self.tail = np.minimum.accumulate(arrival[::-1])[::-1]
        self.actuator_tail = None
        if include_actuators:
            if actuator_curve is None:
                _, actuator = floors(case, lo, hi)
            else:
                actuator = actuator_curve(case, lo, hi)
            self.actuator_tail = np.minimum.accumulate(actuator[::-1])[::-1]
        self.excess = 0.
        self.projected = Projected(case) if projected is None else projected

    def update(self, t, free):
        self.excess = max(self.excess, free-self.cumulative[t])

    def lower(self, t, msg, incumbent, guard):
        floor = self.excess + self.tail[t+1]
        if self.actuator_tail is not None:
            floor = max(floor, self.actuator_tail[t+1])
        if floor <= incumbent + guard:
            # Keep the full prefix message cost once when projecting the terminal error.
            projected = self.projected.lower(t, msg.mean, msg.root @ msg.root.T, msg.free)
            floor = max(floor, projected)
        return floor


def plan(case, templates, platform, policy, *, reach_factory=None):
    if policy not in {"full", "paces", "relaxed", "geometry", "reach"}:
        raise ValueError(policy)
    start = perf_counter_ns()
    # Count model-specific preprocessing, both applications of the bounds, every
    # numerical candidate solve and reintegration, and the selected control queue.
    bound_ns = 0
    msg = None
    reach = None
    relaxed_tail = None
    if policy != "full":
        tick = perf_counter_ns()
        msg = FreePrefix(case)
        if policy in {"geometry", "reach"}:
            if reach_factory is None:
                reach = ReachFloor(case, platform.envelope, include_actuators=policy == "reach")
            else:
                reach = reach_factory(case)
        elif policy == "relaxed":
            from .actuator_floor import floors
            relaxed, _ = floors(case)
            relaxed_tail = np.minimum.accumulate(relaxed[::-1])[::-1]
        bound_ns += perf_counter_ns() - tick
    first_state = case.A @ case.x0
    best = np.inf
    selected = None
    queue = None
    candidates, bounds = {}, {}
    max_violation = 0.
    for t in range(1, case.cap+1):
        if msg is not None:
            tick = perf_counter_ns()
            msg.advance(case)
            if reach is not None:
                reach.update(t, msg.free)
            bound_ns += perf_counter_ns() - tick
        if t < case.first:
            continue
        value, controls, states, violation = templates.solve(case, t, first_state)
        candidates[t] = value
        max_violation = max(max_violation, violation)
        if value < best:
            best, selected, queue, selected_states = value, t, controls, states
        if msg is None or t == case.cap:
            continue
        tick = perf_counter_ns()
        base = msg.free + (t+1)*case.price
        guard = 1e-7*max(1., abs(best))
        lower = base
        if relaxed_tail is not None:
            lower = max(base, relaxed_tail[t+1])
        if reach is not None and base <= best + guard:
            lower = max(base, reach.lower(t, msg, best, guard))
        bounds[t] = float(lower)
        bound_ns += perf_counter_ns() - tick
        if lower > best + guard:
            break
    queue = np.ascontiguousarray(platform.command_queue(case, queue, selected_states)).copy()
    elapsed = perf_counter_ns() - start
    return dict(T=selected, K=t, qps=len(candidates), J=best, queue=queue,
                latency_ms=elapsed/1e6, bound_ms=bound_ns/1e6, violation=max_violation,
                candidates=candidates, bounds=bounds)
