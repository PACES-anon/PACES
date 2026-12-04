"""Finite-horizon ATCS LP and PACES bounds for box-constrained multi-input LTI predictors."""

from dataclasses import dataclass
from itertools import product
from types import SimpleNamespace
import warnings

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, eye, hstack, kron, lil_matrix

from ..atcs_quad.atcs import InfeasiblePlan


@dataclass(frozen=True)
class Plan:
    horizon: int
    objective: float
    states: np.ndarray
    inputs: np.ndarray
    branch: str
    generators: np.ndarray
    generation: int
    solved_lps: int
    unreachable: int
    cost_skips: int
    suffix_skips: int


def decrement_bound(ak, disturbance, gain, q, r):
    """Lower enclosure of Eq. 14 for weighted one-norms and a box W.

    The maximum of the finite convex sum over a box is attained at a vertex.
    Bound all remaining length-L blocks by an infinity-norm geometric series.
    """
    vertices = np.asarray(list(product((-1, 1), repeat=len(q)))) * disturbance
    power = np.eye(len(q))
    block_cost = 0.0
    for _ in range(4096):
        block_cost += float(
            q @ abs(power).sum(axis=1) + r @ abs(gain @ power).sum(axis=1)
        )
        power = ak @ power
        contraction = np.linalg.norm(power, np.inf)
        if contraction < 0.7:
            break
    else:
        raise ValueError("Unable to enclose the Schur tail")
    accumulated = np.zeros(len(vertices))
    for _ in range(12000):
        accumulated += abs(vertices) @ q + abs(vertices @ gain.T) @ r
        vertices = vertices @ ak.T
        tail = block_cost * np.max(abs(vertices), axis=1) / (1 - contraction)
        if tail.max() <= 1.0e-10:
            break
    return float(1 - np.max(accumulated + tail) - 1.0e-12)


class HorizonLP:
    """Cached sparse Eq. 9 matrices at one horizon, in physical model coordinates."""

    def __init__(self, horizon, planner):
        n, m = planner.B.shape
        h = self.horizon = horizon
        self.n, self.m = n, m
        ui = n * (h + 1)
        ei = ui + m * h
        vi = ei + n * h
        size = vi + m * h
        self.c = np.zeros(size)
        self.c[ei:vi] = np.tile(planner.q, h)
        self.c[vi:] = np.tile(planner.r, h)
        ae = lil_matrix(((h + 1) * n, size))
        identity = np.eye(n)
        for j in range(h):
            rows = slice(j * n, (j + 1) * n)
            ae[rows, j * n : (j + 1) * n] = -planner.A
            ae[rows, (j + 1) * n : (j + 2) * n] = identity
            ae[rows, ui + j * m : ui + (j + 1) * m] = -planner.B
        ae[-n:, h * n : ui] = identity
        self.ae = ae.tocsc()
        # Epigraphs for |x_j-r_j|, j=1..h, and |u_j|, j=0..h-1.
        nx, nu = h * n, h * m
        state_eye, input_eye = eye(nx), eye(nu)
        last = 2 * (nx + nu)
        channels = len(planner.C_u)
        au = lil_matrix((last + h * channels, size))
        au[:nx, n:ui] = state_eye
        au[:nx, ei:vi] = -state_eye
        au[nx : 2 * nx, n:ui] = -state_eye
        au[nx : 2 * nx, ei:vi] = -state_eye
        au[2 * nx : 2 * nx + nu, ui:ei] = input_eye
        au[2 * nx : 2 * nx + nu, vi:] = -input_eye
        au[2 * nx + nu : last, ui:ei] = -input_eye
        au[2 * nx + nu : last, vi:] = -input_eye
        if channels:
            au[last:, ui:ei] = kron(eye(h), planner.C_u)
        self.nonreference_rhs = np.r_[
            np.zeros(2 * nu), planner.row_bounds[:h].reshape(-1)
        ]
        self.au = au.tocsc()
        self.bounds = np.tile((-np.inf, np.inf), (size, 1))
        self.bounds[n : h * n] = planner.state_boxes[1:h].reshape(-1, 2)
        self.bounds[ui:ei] = planner.input_boxes[:h].reshape(-1, 2)
        self.bounds[ei:, 0] = 0.0
        self.empty = bool(np.any(self.bounds[:, 1] < self.bounds[:, 0]))

    def solve(self, x, ref, gens):
        h, n, m = self.horizon, self.n, self.m
        ui = n * (h + 1)
        bounds = self.bounds.copy()
        bounds[:n] = x[:, None]
        be = np.zeros(ui)
        be[-n:] = ref[h]
        reference = ref[1 : h + 1].reshape(-1)
        bu = np.r_[reference, -reference, self.nonreference_rhs]
        ae, au, c = self.ae, self.au, self.c
        k = gens.shape[1]
        if k:
            # The terminal vector lies in r_h + G[-1,1]^k, including singular G.
            extension = lil_matrix((ui, k))
            extension[-n:] = -gens
            ae = hstack([ae, extension.tocsc()], format="csc")
            au = hstack([au, csc_matrix((au.shape[0], k))], format="csc")
            c = np.r_[c, np.zeros(k)]
            bounds = np.vstack((bounds, np.tile((-1.0, 1.0), (k, 1))))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=OptimizeWarning,
                message=r"Unrecognized options detected: .*threads.*parallel.*",
            )
            result = linprog(
                c,
                A_ub=au,
                b_ub=bu,
                A_eq=ae,
                b_eq=be,
                bounds=bounds,
                method="highs",
                options={
                    "threads": 1,
                    "parallel": False,
                    "primal_feasibility_tolerance": 1.0e-8,
                    "dual_feasibility_tolerance": 1.0e-8,
                },
            )
        if result.status == 2:
            return None
        if not result.success:
            raise RuntimeError(f"HiGHS could not certify horizon {h}: {result.message}")
        return result.x[:ui].reshape(h + 1, n), result.x[ui : ui + h * m].reshape(h, m)


class Planner:
    """ATCS Alg. 1 with optional guarded horizon screens and explicit maneuver restart."""

    def __init__(self, model, mode="atcs"):
        if mode not in (
            "atcs",
            "screen",
            "recovery",
            "exhaustive",
            "exhaustive_recovery",
        ):
            raise ValueError(f"Unknown search mode {mode}")
        self.mode = mode
        self.A, self.B, self.K, self.W, self.q, self.r = [
            np.array(model[k], dtype=float, copy=True)
            for k in ("A", "B", "K", "W", "q", "r")
        ]
        self.cap = int(model["cap"])
        self.dt = float(model["dt"])
        states = np.asarray(model["state_bounds"], dtype=float)
        inputs = np.asarray(model["input_bounds"], dtype=float)
        n, m = self.B.shape
        if (
            self.A.shape != (n, n)
            or self.K.shape != (m, n)
            or self.W.shape != (n,)
            or self.q.shape != (n,)
            or self.r.shape != (m,)
            or states.shape != (n, 2)
            or inputs.shape != (m, 2)
            or np.any(self.W < 0)
            or np.any(self.q <= 0)
            or np.any(self.r <= 0)
            or self.cap != model["cap"]
            or self.cap < 1
            or self.dt <= 0
            or np.any(states[:, 0] >= states[:, 1])
            or np.any(inputs[:, 0] >= inputs[:, 1])
            or not all(
                np.isfinite(v).all()
                for v in (
                    self.A,
                    self.B,
                    self.K,
                    self.W,
                    self.q,
                    self.r,
                    states,
                    inputs,
                    self.dt,
                )
            )
        ):
            raise ValueError("Invalid cross-task forecast dimensions or weights")
        self.C_u = np.asarray(model.get("C_u", np.empty((0, m))), dtype=float).reshape(
            -1, m
        )
        d_u = np.asarray(model.get("d_u", []), dtype=float)
        if (
            d_u.shape != (len(self.C_u),)
            or not np.isfinite(self.C_u).all()
            or not np.isfinite(d_u).all()
        ):
            raise ValueError("Invalid coupled input inequalities C_u u <= d_u")
        ak = self.A + self.B @ self.K
        if max(abs(np.linalg.eigvals(ak))) >= 1:
            raise ValueError("Ancillary feedback A+BK must be Schur")
        limit = decrement_bound(ak, self.W, self.K, self.q, self.r)
        self.decrement = float(model.get("decrement", limit))
        if not 0 < self.decrement <= limit:
            raise ValueError(
                f"Model requires a positive certified Eq. 14 decrement, upper choice {limit}"
            )
        self.decrement_limit = limit
        self.generators = []
        self.state_boxes, self.input_boxes = [], []
        self.row_bounds = []
        sr = np.zeros(len(self.C_u))
        self.free = [np.eye(n)]
        tube = np.diag(self.W)
        sx, su = np.zeros(n), np.zeros(m)
        for j in range(self.cap + 1):
            self.row_bounds.append(d_u - sr)
            self.generators.append(tube)
            self.state_boxes.append(states + np.stack((sx, -sx), axis=1))
            self.input_boxes.append(inputs + np.stack((su, -su), axis=1))
            if j < self.cap:
                self.free.append(self.A @ self.free[-1])
            sx += abs(tube).sum(axis=1)
            su += abs(self.K @ tube).sum(axis=1)
            sr += abs((self.C_u @ self.K) @ tube).sum(axis=1)
            tube = ak @ tube
        self.state_boxes, self.input_boxes = (
            np.asarray(self.state_boxes),
            np.asarray(self.input_boxes),
        )
        self.row_bounds = np.asarray(self.row_bounds)
        self.free = np.asarray(self.free)
        if mode in ("screen", "recovery"):
            self._prepare_screen(model)
        self.problems = [HorizonLP(h, self) for h in range(1, self.cap + 1)]
        self._generation = 0
        self._previous = None

    def _prepare_screen(self, model):
        """Finite support directions provide necessary tests in any state dimension."""
        n, m = self.B.shape
        columns = self.free[:-1] @ self.B
        scale = 2 / (self.state_boxes[0, :, 1] - self.state_boxes[0, :, 0])
        directions = [*np.eye(n)]
        # Probe null and sensitive directions of short, normalized reachability
        # matrices. No assumption that this is a complete facet description.
        for h in sorted({1, 2, 3, 4, 8, 12, self.cap}):
            if h > self.cap:
                continue
            reach = columns[:h].transpose(1, 0, 2).reshape(n, -1)
            u = np.linalg.svd(
                scale[:, None] * reach, full_matrices=(reach.shape[1] < n)
            )[0]
            directions.extend(u.T * scale)
        directions.extend(model.get("directions", []))
        directions = np.asarray(directions, dtype=float)
        if (
            directions.ndim != 2
            or directions.shape[1] != n
            or not np.isfinite(directions).all()
        ):
            raise ValueError("Invalid support directions")
        norms = np.linalg.norm(directions, axis=1)
        directions = directions[norms > 1e-12] / norms[norms > 1e-12, None]
        self.directions = np.unique(np.round(directions, 12), axis=0)
        center = self.input_boxes.mean(axis=2)
        radius = np.maximum(0.0, np.diff(self.input_boxes, axis=2)[..., 0] / 2)
        coeff = abs(self.directions @ columns)  # (horizon, direction, input)
        self.mid = np.zeros((self.cap + 1, n))
        self.span = self.mid.copy()
        self.support = np.zeros((self.cap + 1, len(self.directions)))
        self.effect = self.support.copy()
        for h in range(1, self.cap + 1):
            rad = radius[:h][::-1]
            self.mid[h] = self.A @ self.mid[h - 1] + self.B @ center[h - 1]
            self.span[h] = np.einsum("hnm,hm->n", abs(columns[:h]), rad)
            self.support[h] = np.einsum("hdm,hm->d", coeff[:h], rad)
            self.effect[h] = np.max(coeff[:h] / self.r, axis=(0, 2))

    @property
    def previous(self):
        return self._previous

    def reset(self):
        self._previous = None
        self._generation += 1

    def restore(self, history):
        """Set a logged installed state for a same-input, untimed replay."""
        self.reset()
        if history is not None:
            n = len(self.q)
            generators = np.asarray(history["generators"], dtype=float).reshape(n, -1)
            self._previous = SimpleNamespace(
                horizon=int(history["horizon"]),
                objective=float(history["objective"]),
                generators=generators,
            )

    def commit(self, plan):
        if plan.generation != self._generation:
            raise ValueError("Stale ATCS proposal")
        self._previous = plan
        self._generation += 1

    def plan(self, x, ref):
        x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
        if ref.shape == x.shape:
            ref = np.repeat(ref[None, :], self.cap + 1, axis=0)
        n, m = self.B.shape
        if (
            x.shape != (n,)
            or ref.shape != (self.cap + 1, n)
            or not np.isfinite(x).all()
            or not np.isfinite(ref).all()
        ):
            raise ValueError("Invalid planning observation/reference")
        bounds = self.state_boxes[0]
        if np.any(x < bounds[:, 0]) or np.any(x > bounds[:, 1]):
            raise InfeasiblePlan(0, "State outside the common physical box")
        previous = self._previous
        if previous is not None and previous.horizon <= 1:
            raise InfeasiblePlan(0, "Completed maneuver requires reset")
        screened = self.mode in ("screen", "recovery")
        exhaustive = self.mode in ("exhaustive", "exhaustive_recovery")
        counts = dict(solved_lps=0, unreachable=0, cost_skips=0, suffix_skips=0)
        if screened:
            drift = self.free @ x
            mid = drift + self.mid
            floor = np.cumsum(np.maximum(abs(mid - ref) - self.span, 0.0) @ self.q)
            endpoint = (ref - mid) @ self.directions.T
            required = abs((ref - drift) @ self.directions.T)

        def best_for(gens, cap):
            if screened:
                f = np.sum(abs(self.directions @ gens), axis=1)
                support = self.support[: cap + 1] + f
                reach_guard = 1.0e-6 * (1 + abs(endpoint[: cap + 1]) + support)
                excluded = np.any(
                    abs(endpoint[: cap + 1]) > support + reach_guard, axis=1
                )
                demand = np.maximum(required[: cap + 1] - f - reach_guard, 0.0)
                effect = self.effect[: cap + 1]
                effort = np.max(
                    np.divide(
                        demand,
                        effect,
                        out=np.zeros_like(demand),
                        where=effect > 1.0e-12,
                    ),
                    axis=1,
                )
            best = None
            upper = np.inf
            for h in range(1, cap + 1):
                guard = 1.0e-7 * max(1.0, abs(upper)) if np.isfinite(upper) else 0.0
                low = h + floor[h] if screened else h
                if not exhaustive and low > upper + guard:
                    counts["suffix_skips"] += cap - h + 1
                    break
                problem = self.problems[h - 1]
                if problem.empty:
                    continue
                if screened and excluded[h]:
                    counts["unreachable"] += 1
                    continue
                if screened and low + effort[h] > upper + guard:
                    counts["cost_skips"] += 1
                    continue
                counts["solved_lps"] += 1
                result = problem.solve(x, ref, gens)
                if result is None:
                    continue
                states, controls = result
                value = float(
                    h
                    + np.sum(abs(states - ref[: h + 1]) @ self.q)
                    + np.sum(abs(controls) @ self.r)
                )
                if value < upper:
                    best = (h, value, states, controls)
                    upper = value
            return best

        empty = np.empty((n, 0))
        fresh = best_for(empty, self.cap)
        returned, gens, branch = fresh, empty, "C1"
        if previous is not None and (
            fresh is None or fresh[1] > previous.objective - self.decrement
        ):
            gens = np.column_stack(
                (previous.generators, self.generators[previous.horizon - 1])
            )
            gens = gens[:, np.any(gens != 0, axis=0)]
            returned = best_for(gens, previous.horizon - 1)
            branch = "C2"
            if (
                returned is None
                and fresh is not None
                and self.mode in ("recovery", "exhaustive_recovery")
            ):
                returned, gens, branch = fresh, empty, "restart"
        if returned is None:
            raise InfeasiblePlan(counts["solved_lps"], "No feasible cross-task horizon")
        h, value, states, controls = returned
        return Plan(
            h, value, states, controls, branch, gens, self._generation, **counts
        )
