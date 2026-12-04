"""Certified free-endpoint prefix lookahead for the unchanged orbital ATCS LP.

The native backend is shared by both modes. PACES adds only necessary-condition
screening and auxiliary prefix lower bounds. The winning queue is recovered by
the original LP implementation, with that solve included in request latency.
"""

from dataclasses import dataclass, field

import numpy as np

from ..atcs_orbital.planner import InfeasiblePlan, OrbitalPlanner, SearchLimit
from ..atcs_orbital.planner import Plan as OriginalPlan
from .backend import replace_backend
from .bounds import PrefixCertificates


@dataclass(frozen=True)
class Plan(OriginalPlan):
    diagnostics: dict = field(default_factory=dict)


class Planner(OrbitalPlanner):
    def __init__(self, model, mode="screen"):
        if mode not in ("atcs", "screen"):
            raise ValueError("Unknown optimized orbital mode")
        super().__init__(model, mode=mode)
        self._canonical = self.problems
        replace_backend(self)
        self._prefix = PrefixCertificates(self) if mode == "screen" else None

    def plan(self, x, ref, cone_rows, cone_rhs):
        self._prefix_bounds, self._last_probe = [], 0
        self._diagnostics = {
            "candidate_lps": 0,
            "auxiliary_lps": 0,
            "canonical_lps": 0,
            "prefixes": [],
        }
        try:
            plan = (
                super().plan(x, ref, cone_rows, cone_rhs)
                if self.mode == "atcs"
                else self._screen_plan(x, ref, cone_rows, cone_rhs)
            )
        except (InfeasiblePlan, SearchLimit) as exc:
            self._diagnostics["candidate_lps"] = (
                exc.solved_lps - self._diagnostics["auxiliary_lps"]
            )
            exc.diagnostics = self._diagnostics.copy()
            raise
        self._diagnostics["candidate_lps"] = (
            plan.solved_lps - self._diagnostics["auxiliary_lps"]
        )
        matrix, tightened = self._cone(np.asarray(cone_rows), np.asarray(cone_rhs))
        result = self._canonical[plan.horizon - 1].solve(
            np.asarray(x),
            np.asarray(ref),
            matrix,
            tightened,
            np.asarray(cone_rows).shape[1],
            plan.generators,
        )
        if result is None:
            raise RuntimeError(
                "Canonical queue recovery failed for a selected feasible horizon"
            )
        states, controls = result
        objective = float(
            plan.horizon
            + np.sum(abs(states - ref[: plan.horizon + 1]) @ self.q)
            + np.sum(abs(controls) @ self.r)
        )
        if abs(objective - plan.objective) > 1e-7 * max(1.0, abs(objective)):
            raise RuntimeError("Native and canonical objective differ")
        self._diagnostics["canonical_lps"] = 1
        values = {
            key: value for key, value in vars(plan).items() if key != "diagnostics"
        }
        values.update(
            states=states,
            inputs=controls,
            objective=objective,
            solved_lps=plan.solved_lps + 1,
            diagnostics=self._diagnostics.copy(),
        )
        return Plan(**values)

    def _screen_plan(self, x, ref, cone_rows, cone_rhs):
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
                for prefix in self._prefix_bounds:
                    if h >= prefix.horizon:
                        low = max(low, prefix.lower_for(h))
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
                # The exact prefix already includes input cost. Add the effort
                # bound only to the coordinate tracking bound, avoiding counting
                # the same input cost twice when the prefix is stronger.
                if screen and h + floor[h] + effort[h] > upper + guard:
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
                # A generic geometric lookahead learns a genuine free-endpoint
                # prefix cost once a feasible incumbent/ATCS ceiling exists.
                # Auxiliary solves count in the same online timing and LP total.
                last_probe = self._last_probe
                probe_h = min(cap, max(h + 1, int(np.ceil(1.5 * h))))
                worthwhile = (
                    screen
                    and np.isfinite(upper)
                    and probe_h > h
                    and probe_h + initial_cost <= upper
                    and len(self._diagnostics["prefixes"]) < 3
                    and (last_probe == 0 or h >= last_probe)
                )
                if worthwhile:
                    self._last_probe = probe_h
                    bound = self._prefix.evaluate(
                        probe_h, x, ref, matrix, tight_rhs, rows.shape[1]
                    )
                    counts["solved_lps"] += bound.solved_lps
                    self._diagnostics["auxiliary_lps"] += bound.solved_lps
                    self._diagnostics["prefixes"].append(
                        {
                            "horizon": probe_h,
                            "usable": bool(bound.usable),
                            "lower_cost": float(bound.prefix_cost_lower)
                            if bound.usable
                            else None,
                            "lower_objective": float(bound.objective_lower)
                            if bound.usable
                            else None,
                            "dual_scale": float(bound.dual_scale),
                            "max_dual_ratio": float(bound.max_dual_ratio),
                        }
                    )
                    if bound.usable:
                        self._prefix_bounds.append(bound)
            if np.isfinite(upper):
                beyond = cap + 1 + (floor[cap] if screen else initial_cost)
                for prefix in self._prefix_bounds:
                    if cap + 1 >= prefix.horizon:
                        beyond = max(beyond, prefix.lower_for(cap + 1))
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
