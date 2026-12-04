"""Screen individual Scout prediction horizons with admissible cost lower bounds."""

from time import perf_counter_ns

import numpy as np

from experiments.adaptive_reach.planner import _ActuatorMaps
from experiments.scout_recovery.planner import RecoveryPrepared, _first_step, _Stats
from experiments.multistep_reach import scout


class ScreenPrepared(RecoveryPrepared):
    """Reorder exact candidate solves and eliminate dominated horizons.

    setup_ms includes sparse QP templates, unconstrained rollout maps, and all
    other fixed-model initialization. No trajectory, observation, or solution
    from an earlier request enters the screen. Each call starts a fresh search.
    """

    def __init__(self, case, platform=scout):
        start = perf_counter_ns()
        super().__init__(case, platform)
        if (case.first < 1 or case.first > case.cap or case.price < 0
                or np.any(case.q < 0) or np.any(case.qf < 0) or np.any(case.r <= 0)):
            raise ValueError("Expected a nonnegative quadratic cost and a valid horizon domain")
        self.maps = _ActuatorMaps(case)
        free = ~np.isfinite(case.xmin) & ~np.isfinite(case.xmax)
        self.dual_supported = np.all(case.q[free] > 0.) and np.all(case.qf[free] > 0.)
        self.horizons = np.arange(case.first, case.cap + 1)
        self.time_cost = self.horizons * case.price

        # Cost of the zero-acceleration trajectory through the first horizon.
        # This predicts whether checking the first horizon alone can suffice.
        state_map = np.eye(len(case.x0))
        zero_cost = np.zeros_like(case.A)
        for _ in range(case.first):
            zero_cost += state_map.T @ (case.q[:, None] * state_map)
            state_map = case.A @ state_map
        self.zero_cost = zero_cost + state_map.T @ (case.qf[:, None] * state_map)
        self.setup_ms = (perf_counter_ns() - start) / 1e6

    def _bounds(self, case, initial):
        lo, hi = self.platform.envelope(case)
        distances = np.maximum(0., np.maximum(lo, -hi))
        costs = .5 * np.square(distances)
        geometry = np.r_[0., np.cumsum(costs[:-1] @ case.q)] + costs @ case.qf
        geometry = geometry[self.horizons] + self.time_cost
        actuator = self.maps.lower(case, lo, hi)[self.horizons]
        lower = np.fmax(initial, np.fmax(actuator, geometry))
        return np.where(np.isfinite(lower), lower, initial), lo, hi

    def plan(self, case, method="screen", gate=None):
        if method not in ("screen", "screen_static"):
            return super().plan(case, method, gate)
        start = perf_counter_ns()
        self._check(case)
        if not np.isfinite(case.x0).all():
            raise ValueError("Nonfinite Scout observation")
        _first_step(case)
        stats = _Stats()
        token = self.templates.stats.set(stats)
        try:
            result = self._screen(case, method, stats)
        finally:
            self.templates.stats.reset(token)
        result["latency_ms"] = (perf_counter_ns() - start) / 1e6
        return result

    def _screen(self, case, method, stats):
        begin = perf_counter_ns()
        # These terms are paid by every trajectory. The zero-input value is
        # used only to decide which bound to try first; a solved candidate
        # always supplies the actual incumbent used to eliminate a horizon.
        initial = self.time_cost + .5 * np.square(case.x0) @ case.q
        zero_upper = case.first * case.price + .5 * case.x0 @ self.zero_cost @ case.x0
        small = len(initial) == 1 or initial[1] > zero_upper + 1e-7 * max(1., abs(zero_upper))
        lower = initial.copy()
        lo = hi = None
        if not small:
            lower, lo, hi = self._bounds(case, initial)
        available = np.ones(len(lower), dtype=bool)
        bound_ns = perf_counter_ns() - begin
        candidates = {}
        transfers = 0
        first_state = case.A @ case.x0
        selected = None
        best = np.inf
        guard = 0.
        while np.any(available):
            begin = perf_counter_ns()
            # A full-cap pivot supplies a dynamics multiplier at every stage.
            # Shorter horizons can reuse its initial segment without extrapolation.
            use_pivot = method == "screen" and self.dual_supported and not small and not candidates
            j = len(lower)-1 if use_pivot else int(np.argmin(np.where(available, lower, np.inf)))
            t = int(self.horizons[j])
            if lower[j] > best + guard:
                bound_ns += perf_counter_ns() - begin
                break
            available[j] = False
            bound_ns += perf_counter_ns() - begin
            raw = self.templates.raw_solution(case, t, first_state)
            value, controls, states, _ = self.templates.recover(case, t, raw)
            candidates[t] = value
            if value < best or (value == best and (selected is None or t < selected)):
                selected, best = t, value
                winner = (controls, states)
                guard = 1e-7 * max(1., abs(best))

            begin = perf_counter_ns()
            unresolved = available & (lower <= best + guard)
            if np.any(unresolved):
                if lo is None:
                    lower, lo, hi = self._bounds(case, initial)
                    unresolved = available & (lower <= best + guard)
                if (method == "screen" and self.dual_supported and transfers < 3
                        and np.count_nonzero(unresolved) > 2):
                    from .dual import transfer
                    dual = np.asarray(raw.z[:t*len(case.x0)]).reshape(t, -1)
                    strengthening = transfer(case, t, dual, lo, hi)[self.horizons]
                    valid = np.isfinite(strengthening)
                    lower[valid] = np.maximum(lower[valid], strengthening[valid])
                    transfers += 1
            bound_ns += perf_counter_ns() - begin

        queue = np.ascontiguousarray(self.platform.command_queue(case, *winner)).copy()
        v0 = case.x0[2:4]
        floors = dict(zip(map(int, self.horizons), map(float, lower)))
        return dict(T=selected, K=max(candidates), J=best, qps=len(candidates),
                    screened=len(lower)-len(candidates), dual_transfers=transfers,
                    candidates=candidates, horizon_lowers=floors, bounds={}, guard=guard,
                    queue=queue, violation=0., gate_ms=0., cache_build_ms=0.,
                    bound_ms=bound_ns/1e6, reach_enabled=lo is not None,
                    overspeed_mps=float(max(0., np.max(case.xmin[2:4]-v0),
                                            np.max(v0-case.xmax[2:4]))),
                    repaired_candidates=len(stats.repaired), selected_repaired=selected in stats.repaired,
                    max_control_correction=stats.max_control_correction,
                    max_repaired_cost_change=stats.max_repaired_cost_change)
