"""Eq. (9) / Algorithm 1 of Quartullo et al., Automatica 179 (2025).

The orbit and moving docking-cone arrays are immutable benchmark inputs.  The
``screen`` mode changes only necessary-condition horizon tests: every candidate
that survives uses exactly the same HiGHS LP as ``atcs``.  No artificial state
box, terminal cone, recovery branch, or altered terminal set is introduced.
"""

import warnings
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, eye, hstack, lil_matrix, vstack

from ..atcs_quad.atcs import InfeasiblePlan
from ..cross_task.planner import decrement_bound


class SearchLimit(RuntimeError):
    """Forecast capacity exhausted before global horizon optimality was certified."""

    def __init__(self, message, **counts):
        super().__init__(message)
        for name, value in counts.items():
            setattr(self, name, value)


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
    certified_horizon_limit: int
    global_horizon_certified: bool = True


class HorizonLP:
    """One cached sparse LP; the time-varying cone is inserted at request time."""

    def __init__(self, h, planner):
        n, m = planner.B.shape
        self.h, self.n, self.m = h, n, m
        self.ui = ui = n * (h + 1)
        ei, vi = ui + m * h, ui + m * h + n * h
        self.size = size = vi + m * h
        self.c = np.zeros(size)
        self.c[ei:vi], self.c[vi:] = np.tile(planner.q, h), np.tile(planner.r, h)
        ae = lil_matrix(((h + 1) * n, size))
        for j in range(h):
            rr = slice(j * n, (j + 1) * n)
            ae[rr, j * n : (j + 1) * n] = -planner.A
            ae[rr, (j + 1) * n : (j + 2) * n] = np.eye(n)
            ae[rr, ui + j * m : ui + (j + 1) * m] = -planner.B
        ae[-n:, h * n : ui] = np.eye(n)
        self.ae = ae.tocsc()
        nx, nu = n * h, m * h
        ix, iu = eye(nx), eye(nu)
        au = lil_matrix((2 * (nx + nu), size))
        au[:nx, n:ui], au[:nx, ei:vi] = ix, -ix
        au[nx : 2 * nx, n:ui], au[nx : 2 * nx, ei:vi] = -ix, -ix
        au[2 * nx : 2 * nx + nu, ui:ei] = iu
        au[2 * nx : 2 * nx + nu, vi:] = -iu
        au[2 * nx + nu :, ui:ei], au[2 * nx + nu :, vi:] = -iu, -iu
        self.au = au.tocsc()
        self.bounds = np.tile((-np.inf, np.inf), (size, 1))
        self.bounds[ui:ei] = planner.input_boxes[:h].reshape(-1, 2)
        self.bounds[ei:, 0] = 0
        self.empty = bool(np.any(self.bounds[:, 1] < self.bounds[:, 0]))

    def solve(self, x, reference, cone_matrix, cone_rhs, facets, gens):
        h, n, m, ui = self.h, self.n, self.m, self.ui
        bounds = self.bounds.copy()
        bounds[:n] = x[:, None]
        be = np.zeros(ui)
        be[-n:] = reference[h]
        rr = reference[1 : h + 1].reshape(-1)
        bu = np.r_[rr, -rr, np.zeros(2 * h * m)]
        ae, au, c = self.ae, self.au, self.c
        if h > 1:
            # Eq. (9) applies X(k+j) minus S(j) only at j=1,...,N-1.
            cc = cone_matrix[: (h - 1) * facets, :ui]
            cc = hstack((cc, csc_matrix((cc.shape[0], self.size - ui))), format="csc")
            au = vstack((au, cc), format="csc")
            bu = np.r_[bu, cone_rhs[1:h].reshape(-1)]
        k = gens.shape[1]
        if k:
            extension = lil_matrix((ui, k))
            extension[-n:] = -gens
            ae = hstack((ae, extension.tocsc()), format="csc")
            au = hstack((au, csc_matrix((au.shape[0], k))), format="csc")
            c = np.r_[c, np.zeros(k)]
            bounds = np.vstack((bounds, np.tile((-1.0, 1.0), (k, 1))))
        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                category=OptimizeWarning,
                message=r"Unrecognized options detected: .*threads.*parallel.*",
            )
            answer = linprog(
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
                    "primal_feasibility_tolerance": 1e-9,
                    "dual_feasibility_tolerance": 1e-9,
                },
            )
        if answer.status == 2:
            return None
        if not answer.success:
            raise RuntimeError(f"HiGHS failed at orbital horizon {h}: {answer.message}")
        return answer.x[:ui].reshape(h + 1, n), answer.x[ui : ui + h * m].reshape(h, m)


class OrbitalPlanner:
    """Original ATCS with optional PACES horizon screens, no altered control law.

    ``cap`` allocates sparse templates and a reference preview.  It is *not* a
    postulated maximum optimal horizon.  A returned C1 answer must additionally
    exclude every horizon beyond it by a nonnegative-cost lower bound; otherwise
    SearchLimit asks the caller to enlarge the preview.  C2 has the published
    bound N <= N_previous-1.  ``exhaustive`` is an untimed audit mode.
    """

    def __init__(self, model, mode="atcs"):
        if mode not in ("atcs", "screen", "exhaustive"):
            raise ValueError(f"Unknown orbital mode: {mode}")
        self.mode = mode
        self.A, self.B, self.K, self.W, self.q, self.r = [
            np.array(model[k], dtype=float, copy=True)
            for k in ("A", "B", "K", "W", "q", "r")
        ]
        self.cap, self.dt = int(model["cap"]), float(model["dt"])
        n, m = self.B.shape
        inputs = np.asarray(model["input_bounds"], dtype=float)
        if (
            self.A.shape != (n, n)
            or self.K.shape != (m, n)
            or self.W.shape != (n,)
            or self.q.shape != (n,)
            or self.r.shape != (m,)
            or inputs.shape != (m, 2)
            or self.cap != model["cap"]
            or self.cap < 1
            or self.dt <= 0
            or np.any(self.W < 0)
            or np.any(self.q <= 0)
            or np.any(self.r <= 0)
            or np.any(inputs[:, 0] >= inputs[:, 1])
            or not all(
                np.isfinite(a).all()
                for a in (
                    self.A,
                    self.B,
                    self.K,
                    self.W,
                    self.q,
                    self.r,
                    inputs,
                    self.dt,
                )
            )
        ):
            raise ValueError("Invalid orbital prediction model")
        ak = self.A + self.B @ self.K
        if np.max(abs(np.linalg.eigvals(ak))) >= 1:
            raise ValueError("Ancillary A+BK must be Schur")
        self.decrement_limit = decrement_bound(ak, self.W, self.K, self.q, self.r)
        self.decrement = float(model.get("decrement", self.decrement_limit))
        if not 0 < self.decrement <= self.decrement_limit:
            raise ValueError(f"Eq. (14) requires 0 < lambda <= {self.decrement_limit}")
        generators, free, input_boxes, tube_sets = [], [np.eye(n)], [], []
        tube, input_margin = np.diag(self.W), np.zeros(m)
        for j in range(self.cap + 1):
            tube_sets.append(np.column_stack(generators) if j else np.empty((n, 0)))
            generators.append(tube)
            input_boxes.append(inputs + np.stack((input_margin, -input_margin), axis=1))
            input_margin += abs(self.K @ tube).sum(axis=1)
            tube = ak @ tube
            if j < self.cap:
                free.append(self.A @ free[-1])
        self.generators, self.tube_sets = generators, tube_sets
        self.free, self.input_boxes = np.asarray(free), np.asarray(input_boxes)
        if mode == "screen":
            self._prepare_screen(model)
        self.problems = [HorizonLP(h, self) for h in range(1, self.cap + 1)]
        self._generation, self._previous = 0, None

    def _prepare_screen(self, model):
        n, _m = self.B.shape
        columns = self.free[:-1] @ self.B
        directions = [*np.eye(n)]
        for h in sorted({1, 2, 3, 4, 8, 12, self.cap}):
            if h <= self.cap:
                reach = columns[:h].transpose(1, 0, 2).reshape(n, -1)
                directions.extend(
                    np.linalg.svd(reach, full_matrices=reach.shape[1] < n)[0].T
                )
        directions.extend(model.get("directions", []))
        directions = np.asarray(directions, dtype=float)
        if (
            directions.ndim != 2
            or directions.shape[1] != n
            or not np.isfinite(directions).all()
        ):
            raise ValueError("Invalid support direction")
        norm = np.linalg.norm(directions, axis=1)
        directions = directions[norm > 1e-12] / norm[norm > 1e-12, None]
        self.directions = np.unique(np.round(directions, 12), axis=0)
        centers = self.input_boxes.mean(axis=2)
        radii = np.maximum(0.0, np.diff(self.input_boxes, axis=2)[..., 0] / 2)
        coefficient = abs(self.directions @ columns)
        self.mid = np.zeros((self.cap + 1, n))
        self.span = self.mid.copy()
        self.support = np.zeros((self.cap + 1, len(self.directions)))
        self.effect = self.support.copy()
        for h in range(1, self.cap + 1):
            rad = radii[:h][::-1]
            self.mid[h] = self.A @ self.mid[h - 1] + self.B @ centers[h - 1]
            self.span[h] = np.einsum("hnm,hm->n", abs(columns[:h]), rad)
            self.support[h] = np.einsum("hdm,hm->d", coefficient[:h], rad)
            self.effect[h] = np.max(coefficient[:h] / self.r, axis=(0, 2))

    @property
    def previous(self):
        return self._previous

    def reset(self):
        self._previous = None
        self._generation += 1

    def restore(self, history):
        self.reset()
        if history is not None:
            h, value = int(history["horizon"]), float(history["objective"])
            generators = np.asarray(history["generators"], dtype=float).reshape(
                len(self.q), -1
            )
            if (
                h != history["horizon"]
                or not 1 <= h <= self.cap
                or not np.isfinite(value)
                or value < h
                or not np.isfinite(generators).all()
            ):
                raise ValueError("Invalid installed ATCS history")
            self._previous = SimpleNamespace(
                horizon=h, objective=value, generators=generators
            )

    def commit(self, plan):
        if plan.generation != self._generation:
            raise ValueError("Stale ATCS proposal")
        self._previous = plan
        self._generation += 1

    def _cone(self, rows, rhs):
        """Exact support-function tightening C_j z <= b_j - h_S(j)(C_j)."""
        n, f = len(self.q), rows.shape[1]
        tightened = rhs.copy()
        for j in range(1, self.cap):
            tightened[j] -= abs(rows[j] @ self.tube_sets[j]).sum(axis=1)
        # Store only the position-stage columns; LP controls/epigraphs appended later.
        jj = np.arange(1, self.cap)[:, None, None]
        ff = np.arange(f)[None, :, None]
        nn = np.arange(n)[None, None, :]
        ii = np.broadcast_to((jj - 1) * f + ff, (self.cap - 1, f, n)).ravel()
        cc = np.broadcast_to(jj * n + nn, (self.cap - 1, f, n)).ravel()
        matrix = csc_matrix(
            (rows[1 : self.cap].ravel(), (ii, cc)),
            shape=((self.cap - 1) * f, (self.cap + 1) * n),
        )
        return matrix, tightened

    def plan(self, x, ref, cone_rows, cone_rhs):
        x, ref = np.asarray(x, dtype=float), np.asarray(ref, dtype=float)
        rows, rhs = (
            np.asarray(cone_rows, dtype=float),
            np.asarray(cone_rhs, dtype=float),
        )
        n, _m = self.B.shape
        if (
            x.shape != (n,)
            or ref.shape != (self.cap + 1, n)
            or rows.ndim != 3
            or rows.shape[0] != self.cap + 1
            or rows.shape[2] != n
            or rhs.shape != rows.shape[:2]
            or not all(np.isfinite(a).all() for a in (x, ref, rows, rhs))
        ):
            raise ValueError("Invalid orbital observation, reference, or cone forecast")
        previous = self._previous
        if previous is not None and previous.horizon <= 1:
            raise InfeasiblePlan(0, "ATCS maneuver finished; explicit reset required")
        matrix, tight_rhs = self._cone(rows, rhs)
        screen, exhaustive = self.mode == "screen", self.mode == "exhaustive"
        counts = {"solved_lps": 0, "unreachable": 0, "cost_skips": 0, "suffix_skips": 0}
        initial_cost = float(abs(x - ref[0]) @ self.q)
        if screen:
            drift = self.free @ x
            mid = drift + self.mid
            # Outward rounding guards prevent a near-boundary HiGHS-feasible
            # candidate from being discarded by necessary-condition screening.
            deviation = np.maximum(abs(mid - ref) - self.span - 2e-8, 0.0)
            floor = np.cumsum(deviation @ self.q)
            endpoint = (ref - mid) @ self.directions.T
            required = abs((ref - drift) @ self.directions.T)

        def best_for(gens, cap, finite_cap, acceptance_ceiling=np.inf):
            if screen:
                terminal = abs(self.directions @ gens).sum(axis=1)
                support = self.support[: cap + 1] + terminal
                guard = 2e-8 * (1 + abs(endpoint[: cap + 1]) + support)
                excluded = np.any(abs(endpoint[: cap + 1]) > support + guard, axis=1)
                demand = np.maximum(required[: cap + 1] - terminal - guard, 0.0)
                effort = np.max(
                    np.divide(
                        demand,
                        self.effect[: cap + 1],
                        out=np.zeros_like(demand),
                        where=self.effect[: cap + 1] > 1e-14,
                    ),
                    axis=1,
                )
            best, upper, certificate = None, acceptance_ceiling, bool(finite_cap)
            certified_limit = cap if finite_cap else None
            if np.isfinite(acceptance_ceiling):
                certified_limit = max(
                    0,
                    int(
                        np.floor(
                            acceptance_ceiling
                            - initial_cost
                            + 2e-7 * max(1.0, abs(acceptance_ceiling))
                        )
                    ),
                )
            for h in range(1, cap + 1):
                if exhaustive and certified_limit is not None and h > certified_limit:
                    # Full enumeration covers the complete integer range derived
                    # from the first incumbent (or exact C1 acceptance ceiling),
                    # including candidates rendered inferior by later incumbents.
                    certificate = True
                    break
                guard = 2e-7 * max(1.0, abs(upper)) if np.isfinite(upper) else 0.0
                low = h + (floor[h] if screen else initial_cost)
                if not exhaustive and low > upper + guard:
                    # The prefix tracking lower bound is nondecreasing, hence
                    # certifies all remaining integer horizons, even beyond cap.
                    counts["suffix_skips"] += max(0, (certified_limit or cap) - h + 1)
                    certificate = True
                    break
                lp = self.problems[h - 1]
                if lp.empty or (screen and excluded[h]):
                    counts["unreachable"] += 1
                    continue
                if screen and low + effort[h] > upper + guard:
                    counts["cost_skips"] += 1
                    continue
                counts["solved_lps"] += 1
                result = lp.solve(x, ref, matrix, tight_rhs, rows.shape[1], gens)
                if result is None:
                    continue
                states, controls = result
                value = float(
                    h
                    + np.sum(abs(states - ref[: h + 1]) @ self.q)
                    + np.sum(abs(controls) @ self.r)
                )
                if best is None and np.isinf(acceptance_ceiling):
                    # This valid feasible cost supplies the first *derived*
                    # integer search cap; it does not change the feasible set.
                    derived = int(
                        np.floor(value - initial_cost + 2e-7 * max(1.0, abs(value)))
                    )
                    certified_limit = min(cap, derived) if finite_cap else derived
                if value <= acceptance_ceiling and (best is None or value < upper):
                    best, upper = (h, value, states, controls), value
            if np.isfinite(upper):
                beyond = cap + 1 + (floor[cap] if screen else initial_cost)
                certificate |= beyond > upper + 2e-7 * max(1.0, abs(upper))
            if not certificate:
                raise SearchLimit(
                    f"Orbital C1 needs forecast beyond {cap}; best cost {upper}. "
                    "Increase model cap; no global-optimality claim is made.",
                    **counts,
                )
            return best, int(certified_limit or cap)

        empty = np.empty((n, 0))
        # C1 only needs a solution at/below J_previous-lambda.  If no such
        # solution exists, Algorithm 1 necessarily selects C2.  The cost floor
        # certifies this decision over all integer horizons without falsely
        # declaring the equality-terminal problem globally infeasible.
        ceiling = np.inf if previous is None else previous.objective - self.decrement
        fresh, limit = best_for(empty, self.cap, False, ceiling)
        returned, gens, branch = fresh, empty, "C1"
        if previous is not None and (
            fresh is None or fresh[1] > previous.objective - self.decrement
        ):
            gens = np.column_stack(
                (previous.generators, self.generators[previous.horizon - 1])
            )
            gens = gens[:, np.any(gens != 0, axis=0)]
            returned, limit = best_for(gens, previous.horizon - 1, True)
            branch = "C2"
        if returned is None:
            failure = InfeasiblePlan(
                counts["solved_lps"], "No feasible original ATCS orbital horizon"
            )
            for name, value in counts.items():
                setattr(failure, name, value)
            raise failure
        h, value, states, controls = returned
        return Plan(
            h,
            value,
            states,
            controls,
            branch,
            gens,
            self._generation,
            **counts,
            certified_horizon_limit=limit,
        )


Planner = OrbitalPlanner
