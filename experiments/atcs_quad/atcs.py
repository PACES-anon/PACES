"""Altitude specialization of Quartullo et al. (Automatica 179, 112465), Algorithm 1.

The three searches share the tightened LP of Eq. 9, its adaptive terminal set,
and its tie rule. The PACES arm adds only a certified lower bound to the search.
Displacements from hover thrust are in N. State is [altitude (m), climb rate (m/s)].
"""

from dataclasses import dataclass
from itertools import product
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, eye, hstack, lil_matrix


class InfeasiblePlan(RuntimeError):
    """No feasible plan under this finite horizon cap and terminal policy."""

    def __init__(self, solved_lps, message="No feasible altitude plan"):
        super().__init__(message)
        self.solved_lps = solved_lps


@dataclass(frozen=True)
class AltitudePlan:
    horizon: int
    objective: float
    states: np.ndarray
    nominal_offsets: np.ndarray
    thrusts: np.ndarray
    branch: str
    solved_lps: int
    time_skips: int
    prefix_skips: int
    terminal_generators: np.ndarray
    generation: int

    @property
    def qps(self):
        """Compatibility count for study loggers. The native problems are LPs."""
        return self.solved_lps


def _decrement_limit(closed_loop, disturbance, gain, state_weights, gamma_z, gamma_v):
    """Lower bound for Eq. 14. Sum at the four vertices, enclosing the infinite tail."""
    vertices = np.array(list(product((-1, 1), repeat=2))) * disturbance
    # For an L-step contraction in infinity norm, the geometric series bounds
    # every residual block. This also works for non-normal stable A_K.
    power = np.eye(2)
    block_cost = 0.0
    for _ in range(4096):
        block_cost += gamma_z * np.abs(state_weights[:, None] * power).sum()
        block_cost += gamma_v * np.abs(gain @ power).sum()
        power = closed_loop @ power
        contraction = np.linalg.norm(power, ord=np.inf)
        if contraction < 0.7:
            break
    else:
        raise ValueError("Could not bound the disturbance tail of A+BK")
    totals = np.zeros(len(vertices))
    tail = np.zeros(len(vertices))
    for _ in range(12000):
        totals += gamma_z * (np.abs(vertices) @ state_weights)
        totals += gamma_v * np.abs(vertices @ gain)
        vertices = vertices @ closed_loop.T
        tail = block_cost * abs(vertices).max(axis=1) / (1 - contraction)
        if max(tail) <= 1.0e-10:
            break
    return float(1 - (totals + tail).max() - 1.0e-12)


class _HorizonLP:
    """Constant sparse equality/epigraph matrices for one nominal horizon."""

    def __init__(self, n, controller):
        # Variables are states (including x0), thrust offsets, |tracking error|
        # from stage 1 through n, and |input|. Stage 0 has known cost.
        self.n = n
        u = 2 * (n + 1)
        e = u + n
        v = e + 2 * n
        size = v + n
        self.c = np.zeros(size)
        self.c[e:v] = np.tile(controller.gamma_z * controller.weights, n)
        self.c[v:] = controller.gamma_v
        ae = lil_matrix((2 * n + 2, size))
        for j in range(n):
            rows = slice(2 * j, 2 * j + 2)
            ae[rows, 2 * j : 2 * j + 2] = -controller.A
            ae[rows, 2 * j + 2 : 2 * j + 4] = np.eye(2)
            ae[rows, u + j] = -controller.B[:, None]
        ae[-2:, 2 * n : 2 * n + 2] = np.eye(2)
        self.ae = ae.tocsc()
        au = lil_matrix((6 * n, size))
        ident = eye(2 * n)
        au[: 2 * n, 2:u] = ident
        au[: 2 * n, e:v] = -ident
        au[2 * n : 4 * n, 2:u] = -ident
        au[2 * n : 4 * n, e:v] = -ident
        ident_u = eye(n)
        au[4 * n : 5 * n, u:e] = ident_u
        au[4 * n : 5 * n, v:] = -ident_u
        au[5 * n :, u:e] = -ident_u
        au[5 * n :, v:] = -ident_u
        self.au = au.tocsc()
        self.bounds = np.tile([-np.inf, np.inf], (size, 1))
        if n > 1:
            self.bounds[2 : 2 * n] = controller.state_boxes[1:n].reshape(-1, 2)
        self.bounds[u:e] = controller.input_boxes[:n]
        self.bounds[e:, 0] = 0.0
        self.empty = bool(np.any(self.bounds[:, 0] > self.bounds[:, 1]))

    def solve(self, x, ref, gens):
        n = self.n
        if self.empty:
            return None
        b_eq = np.zeros(2 * n + 2)
        b_eq[-2:] = ref[n]
        rt = ref[1 : n + 1].reshape(-1)
        b_ub = np.r_[rt, -rt, np.zeros(2 * n)]
        bounds = self.bounds.copy()
        bounds[:2] = x[:, None]
        c, ae, au = self.c, self.ae, self.au
        m = gens.shape[1]
        if m:
            # z_n - r_n = G beta, |beta| <= 1 is exact zonotope membership,
            # including lower-dimensional and rank-deficient terminal sets.
            ext = lil_matrix((2 * n + 2, m))
            ext[-2:] = -gens
            ae = hstack((ae, ext.tocsc()), format="csc")
            au = hstack((au, csc_matrix((au.shape[0], m))), format="csc")
            bounds = np.vstack((bounds, np.tile([-1.0, 1.0], (m, 1))))
            c = np.r_[c, np.zeros(m)]
        # SciPy forwards these two native HiGHS controls and emits a forwarding
        # notice. Solver/numerical warnings remain visible.
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=OptimizeWarning,
                message=r"Unrecognized options detected: .*threads.*parallel.*",
            )
            sol = linprog(
                c,
                A_ub=au,
                b_ub=b_ub,
                A_eq=ae,
                b_eq=b_eq,
                bounds=bounds,
                method="highs",
                options={
                    "threads": 1,
                    "parallel": False,
                    "primal_feasibility_tolerance": 1e-8,
                    "dual_feasibility_tolerance": 1e-8,
                },
            )
        if sol.status == 2:
            return None
        if not sol.success:
            raise RuntimeError(
                f"HiGHS did not certify LP at horizon {n}: {sol.message}"
            )
        u = 2 * (n + 1)
        return sol.x[:u].reshape(-1, 2), sol.x[u : u + n]


class AltitudeATCS:
    def __init__(
        self,
        *,
        dt=0.15,
        mass=1.0,
        gravity=9.81,
        thrust_bounds=(6.81, 12.81),
        state_bounds=((0.2, 3.2), (-1.8, 1.8)),
        disturbance=(0.002, 0.015),
        gain=(-2.4, -2.8),
        horizon_cap=36,
        gamma_z=0.7,
        gamma_v=0.25,
        decrement=None,
        state_weights=(1.0, 0.4),
        search="atcs",
    ):
        self.dt, self.mass, self.gravity = float(dt), float(mass), float(gravity)
        self.hover = self.mass * self.gravity
        self.horizon_cap = int(horizon_cap)
        self.search = search
        self.gamma_z, self.gamma_v = float(gamma_z), float(gamma_v)
        self.gain = np.asarray(gain, dtype=float).copy()
        self.weights = np.asarray(state_weights, dtype=float).copy()
        w = np.asarray(disturbance, dtype=float)
        limits = np.asarray(state_bounds, dtype=float)
        force = np.asarray(thrust_bounds, dtype=float)
        if (
            search not in ("exhaustive", "atcs", "paces")
            or dt <= 0
            or mass <= 0
            or gravity <= 0
            or self.horizon_cap != horizon_cap
            or self.horizon_cap < 1
            or self.gamma_z <= 0
            or self.gamma_v <= 0
            or self.gain.shape != (2,)
            or self.weights.shape != (2,)
            or np.any(self.weights <= 0)
            or w.shape != (2,)
            or np.any(w < 0)
            or limits.shape != (2, 2)
            or np.any(limits[:, 1] <= limits[:, 0])
            or force.shape != (2,)
            or force[1] <= force[0]
            or not np.isfinite(
                np.r_[
                    dt,
                    mass,
                    gravity,
                    self.gamma_z,
                    self.gamma_v,
                    self.weights,
                    self.gain,
                    w,
                    limits.ravel(),
                    force,
                ]
            ).all()
        ):
            raise ValueError("Invalid altitude ATCS parameters")
        self.A = np.array([[1.0, dt], [0.0, 1.0]])
        self.B = np.array([0.5 * dt * dt / mass, dt / mass])
        ak = self.A + np.outer(self.B, self.gain)
        if max(abs(np.linalg.eigvals(ak))) >= 1.0:
            raise ValueError("A+BK must be Schur stable")
        self.decrement_limit = _decrement_limit(
            ak, w, self.gain, self.weights, self.gamma_z, self.gamma_v
        )
        self.decrement = self.decrement_limit if decrement is None else float(decrement)
        if not 0 < self.decrement <= self.decrement_limit:
            raise ValueError(f"Eq. 14 requires 0 < decrement <= {self.decrement_limit}")
        self.disturbance_generators = []
        self.state_boxes = []
        self.input_boxes = []
        self.free_A = [np.eye(2)]
        self.reach_mid = [np.zeros(2)]
        self.reach_rad = [np.zeros(2)]
        propagated = np.diag(w)
        s_radius = np.zeros(2)
        k_radius = 0.0
        reach_generators = np.empty((2, 0))
        for j in range(self.horizon_cap + 1):
            self.disturbance_generators.append(propagated.copy())
            self.state_boxes.append(limits + np.column_stack((s_radius, -s_radius)))
            ubox = force - self.hover + np.array([k_radius, -k_radius])
            self.input_boxes.append(ubox)
            self.free_A.append(self.A @ self.free_A[-1])
            self.reach_mid.append(self.A @ self.reach_mid[-1] + self.B * ubox.mean())
            if self.search == "paces":
                # Exact support of each coordinate of the input-only nominal
                # reachable zonotope. Ignoring state/terminal constraints relaxes it.
                reach_generators = np.column_stack(
                    (
                        self.A @ reach_generators,
                        self.B * max(0.0, ubox[1] - ubox[0]) * 0.5,
                    )
                )
                self.reach_rad.append(np.sum(abs(reach_generators), axis=1))
            s_radius += abs(propagated).sum(axis=1)
            k_radius += abs(self.gain @ propagated).sum()
            propagated = ak @ propagated
        self.state_boxes = np.asarray(self.state_boxes)
        self.input_boxes = np.asarray(self.input_boxes)
        self.free_A = np.asarray(self.free_A[: self.horizon_cap + 1])
        self.reach_mid = np.asarray(self.reach_mid[: self.horizon_cap + 1])
        self.reach_rad = np.asarray(self.reach_rad[: self.horizon_cap + 1])
        self.problems = [_HorizonLP(n, self) for n in range(1, self.horizon_cap + 1)]
        self._generation = 0
        self._previous = None

    def reset(self):
        self._previous = None
        self._generation += 1

    def commit(self, plan):
        """Commit only the proposal installed on this physical control tick."""
        if plan.generation != self._generation:
            raise ValueError("Stale ATCS proposal")
        self._previous = plan
        self._generation += 1

    def plan(self, state, reference):
        x = np.asarray(state, dtype=float)
        ref = np.asarray(reference, dtype=float)
        if ref.shape == (2,):
            ref = np.repeat(ref[None, :], self.horizon_cap + 1, axis=0)
        if (
            x.shape != (2,)
            or ref.shape != (self.horizon_cap + 1, 2)
            or not np.isfinite(x).all()
            or not np.isfinite(ref).all()
        ):
            raise ValueError("Need finite x[2] and constant or cap+1 reference states")
        # Eq. 2 bounds the physical state at every instant. At j=0 in Eq. 9
        # it is measured, and thus cannot be repaired by this optimization.
        if np.any(x < self.state_boxes[0, :, 0]) or np.any(
            x > self.state_boxes[0, :, 1]
        ):
            raise InfeasiblePlan(0, "Measured state outside the physical state bounds")
        prev = self._previous
        if prev is not None and prev.horizon == 1:
            raise InfeasiblePlan(
                0, "ATCS maneuver complete; reset before starting another"
            )
        zero_gen = np.empty((2, 0))
        lower = np.zeros(self.horizon_cap + 1)
        if self.search == "paces":
            centers = self.free_A @ x + self.reach_mid
            d = np.maximum(abs(centers - ref) - self.reach_rad, 0.0)
            lower = np.cumsum(self.gamma_z * (d @ self.weights))
        counts = [0, 0, 0]

        def best_for(gens, cap):
            best = None
            upper = np.inf
            for n in range(1, cap + 1):
                # All T>=n incur T plus at least the prefix state cost through n.
                # Guard comparisons so that tiny solver errors cannot settle a tie.
                guard = 1e-7 * max(1.0, abs(upper)) if np.isfinite(upper) else 0.0
                if self.search != "exhaustive" and n + lower[n] > upper + guard:
                    waiting = np.arange(n, cap + 1)
                    time_only = int(np.sum(waiting > upper + guard))
                    counts[1] += time_only
                    counts[2] += len(waiting) - time_only
                    break
                counts[0] += 1
                result = self.problems[n - 1].solve(x, ref, gens)
                if result is None:
                    continue
                states, inputs = result
                cost = float(
                    n
                    + self.gamma_z
                    * (np.abs(states - ref[: n + 1]) @ self.weights).sum()
                    + self.gamma_v * np.abs(inputs).sum()
                )
                if cost < upper:
                    best = n, cost, states, inputs
                    upper = cost
            return best

        best = best_for(zero_gen, self.horizon_cap)
        gens = zero_gen
        branch = "C1"
        if prev is not None and (
            best is None or best[1] > prev.objective - self.decrement
        ):
            branch = "C2"
            addition = self.disturbance_generators[prev.horizon - 1]
            gens = np.column_stack((prev.terminal_generators, addition))
            # Drop exactly zero generators only; retain all nonparallel faces.
            gens = gens[:, np.any(gens != 0.0, axis=0)]
            best = best_for(gens, prev.horizon - 1)
        if best is None:
            raise InfeasiblePlan(counts[0])
        n, cost, states, inputs = best
        return AltitudePlan(
            n,
            cost,
            states,
            inputs,
            self.hover + inputs,
            branch,
            *counts,
            gens,
            self._generation,
        )
