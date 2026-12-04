"""Exact endpoint screening and an explicit new-maneuver recovery for vertical ATCS."""

from dataclasses import dataclass, replace
import numpy as np

from ..atcs_quad.atcs import AltitudeATCS, AltitudePlan, InfeasiblePlan


@dataclass(frozen=True)
class ScreenedPlan(AltitudePlan):
    unreachable: int
    cost_skips: int


class RecoveryATCS(AltitudeATCS):
    """Common native LPs, optionally screened geometrically before each solve.

    optimized uses screening and a C1 restart after a failed inherited C2.
    screen_only keeps original C2 failure semantics. restart_only uses the
    previous PACES search plus recovery. exhaustive independently retries the
    original all-LP search with a fresh terminal equality if recovery is needed.
    """

    def __init__(self, *, search="optimized", **params):
        if search not in ("optimized", "exhaustive", "screen_only", "restart_only"):
            raise ValueError(f"Unsupported recovery search {search}")
        self.mode = search
        super().__init__(
            search="exhaustive" if search == "exhaustive" else "paces", **params
        )
        if search not in ("optimized", "screen_only"):
            return
        # For nominal horizon N, column A^j B multiplies input N-1-j.
        power = np.eye(2)
        columns = []
        for _ in range(self.horizon_cap):
            columns.append(power @ self.B)
            power = self.A @ power
        columns = np.array(columns)
        # Edges of a planar zonotope are parallel to its generators. Include
        # facet normals of every nominal and inherited terminal zonotope, plus
        # the coordinate axes for point-/line-valued sets.
        dirs = np.vstack([columns, *[g.T for g in self.disturbance_generators]])
        dirs = dirs[np.linalg.norm(dirs, axis=1) > 1.0e-14]
        self.normals = np.vstack(
            [
                np.eye(2),
                np.stack((-dirs[:, 1], dirs[:, 0]), axis=1)
                / np.linalg.norm(dirs, axis=1)[:, None],
            ]
        )
        coeff = np.abs(columns @ self.normals.T)
        radii = np.maximum(0.0, np.diff(self.input_boxes, axis=1).ravel() / 2)
        self.nominal_support = np.zeros((self.horizon_cap + 1, len(self.normals)))
        self.max_effect = self.nominal_support.copy()
        for n in range(1, self.horizon_cap + 1):
            self.nominal_support[n] = radii[:n][::-1] @ coeff[:n]
            self.max_effect[n] = np.max(coeff[:n], axis=0)

    def _reference_search(self, state, reference):
        try:
            return super().plan(state, reference)
        except InfeasiblePlan as failure:
            prev = self._previous
            if prev is None or prev.horizon <= 1 or failure.solved_lps == 0:
                raise
            # The original search already tried both terminal branches. A second,
            # independently enumerated equality search is used only in oracle and
            # isolation arms; it does not mutate the committed control history.
            try:
                self._previous = None
                fresh = super().plan(state, reference)
            except InfeasiblePlan as restart_failure:
                raise InfeasiblePlan(
                    failure.solved_lps + restart_failure.solved_lps
                ) from restart_failure
            finally:
                self._previous = prev
            return replace(
                fresh,
                branch="restart",
                solved_lps=failure.solved_lps + fresh.solved_lps,
            )

    def plan(self, state, reference):
        if self.mode in ("exhaustive", "restart_only"):
            return self._reference_search(state, reference)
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
            raise ValueError("Need finite state and constant or cap+1 reference states")
        if np.any(x < self.state_boxes[0, :, 0]) or np.any(
            x > self.state_boxes[0, :, 1]
        ):
            raise InfeasiblePlan(0, "Measured state outside the physical state bounds")
        prev = self._previous
        if prev is not None and prev.horizon == 1:
            raise InfeasiblePlan(
                0, "ATCS maneuver complete; reset before starting another"
            )
        drift = self.free_A @ x
        middle = drift + self.reach_mid
        floor = np.cumsum(
            self.gamma_z
            * (np.maximum(abs(middle - ref) - self.reach_rad, 0.0) @ self.weights)
        )
        endpoint = (ref - middle) @ self.normals.T
        required = abs((ref - drift) @ self.normals.T)
        counts = dict(lps=0, time=0, prefix=0, unreachable=0, cost=0)

        def search(gens, cap):
            f_support = (
                np.sum(abs(self.normals @ gens), axis=1) if gens.shape[1] else 0.0
            )
            limit = self.nominal_support[: cap + 1] + f_support
            # Expand the necessary support test conservatively past the native
            # acceptance tolerance. This boundary cannot remove a near-tie.
            reach_guard = 1.0e-6 * (1 + abs(endpoint[: cap + 1]) + limit)
            excluded = np.any(abs(endpoint[: cap + 1]) > limit + reach_guard, axis=1)
            # Generalized impulse lower bound from each support direction.
            # For an endpoint in r+F, sum |u_j| >= (|d.(r-A^n x)|-h_F(d)) / max |d.A^j B|.
            demand = np.maximum(required[: cap + 1] - f_support - reach_guard, 0.0)
            ratio = np.divide(
                demand,
                self.max_effect[: cap + 1],
                out=np.zeros_like(demand),
                where=self.max_effect[: cap + 1] > 1.0e-12,
            )
            effort = self.gamma_v * np.max(ratio, axis=1)
            best = None
            upper = np.inf
            for n in range(1, cap + 1):
                guard = 1.0e-7 * max(1.0, abs(upper)) if np.isfinite(upper) else 0.0
                prefix = n + floor[n]
                if prefix > upper + guard:
                    time = int(np.sum(np.arange(n, cap + 1) > upper + guard))
                    counts["time"] += time
                    counts["prefix"] += cap - n + 1 - time
                    break
                if excluded[n]:
                    counts["unreachable"] += 1
                    continue
                if prefix + effort[n] > upper + guard:
                    counts["cost"] += 1
                    continue
                counts["lps"] += 1
                result = self.problems[n - 1].solve(x, ref, gens)
                if result is None:
                    continue
                states, inputs = result
                value = float(
                    n
                    + self.gamma_z * (abs(states - ref[: n + 1]) @ self.weights).sum()
                    + self.gamma_v * abs(inputs).sum()
                )
                if value < upper:
                    best = (n, value, states, inputs)
                    upper = value
            return best

        empty = np.empty((2, 0))
        fresh = search(empty, self.horizon_cap)
        best, gens, branch = fresh, empty, "C1"
        if prev is not None and (
            fresh is None or fresh[1] > prev.objective - self.decrement
        ):
            gens = np.column_stack(
                (
                    prev.terminal_generators,
                    self.disturbance_generators[prev.horizon - 1],
                )
            )
            gens = gens[:, np.any(gens != 0.0, axis=0)]
            best = search(gens, prev.horizon - 1)
            branch = "C2"
            if best is None and fresh is not None and self.mode == "optimized":
                # Start a new ATCS maneuver with the previously computed feasible
                # equality proposal. No old-decrement or robust-handoff claim.
                best, gens, branch = fresh, empty, "restart"
        if best is None:
            raise InfeasiblePlan(counts["lps"])
        n, cost, states, inputs = best
        return ScreenedPlan(
            n,
            cost,
            states,
            inputs,
            self.hover + inputs,
            branch,
            counts["lps"],
            counts["time"],
            counts["prefix"],
            gens,
            self._generation,
            counts["unreachable"],
            counts["cost"],
        )
