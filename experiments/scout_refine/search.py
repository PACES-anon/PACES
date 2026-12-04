"""Screen approach horizons using fresh evaluations of interpolated dual witnesses."""

from time import perf_counter_ns

import numpy as np

from experiments.multistep_reach import scout

from .duals import DualBank
from experiments.scout_screen.dual import transfer
from experiments.scout_screen.planner import ScreenPrepared


class FastPrepared(ScreenPrepared):
    def __init__(self, case, platform=scout):
        started = perf_counter_ns()
        super().__init__(case, platform)
        self.bank = DualBank(case)
        self.setup_ms = (perf_counter_ns() - started) / 1e6

    def _screen(self, case, method, stats):
        # This region chooses a search order; every omitted horizon must
        # independently fail the guarded incumbent test on the measured state.
        if (method != "screen" or self.bank.witnesses is None
                or case.x0[0] > -.5 or abs(case.x0[1]) > .8):
            return super()._screen(case, method, stats)

        started = perf_counter_ns()
        lower = self.time_cost + .5 * (np.square(case.x0) @ case.q)
        bank_floor = self.bank.lower(case)
        valid = np.isfinite(bank_floor)
        lower[valid] = np.maximum(lower[valid], bank_floor[valid])
        j = int(np.argmin(lower))
        available = np.ones(len(lower), dtype=bool)
        bound_ns = perf_counter_ns() - started
        candidates, transfers = {}, 0
        selected, best, guard = None, np.inf, 0.
        first_state = case.A @ case.x0
        while True:
            t = int(self.horizons[j])
            raw = self.templates.raw_solution(case, t, first_state)
            value, controls, states, _ = self.templates.recover(case, t, raw)
            candidates[t] = value
            if value < best or (value == best and (selected is None or t < selected)):
                selected, best = t, value
                winner = (controls, states)
                guard = 1e-7 * max(1., abs(best))

            started = perf_counter_ns()
            available[j] = False
            unresolved = available & (lower <= best + guard)
            if self.dual_supported and transfers < 3 and np.count_nonzero(unresolved) > 2:
                y = np.asarray(raw.z[:t*len(case.x0)]).reshape(t, -1)
                stronger = transfer(case, t, y)[self.horizons]
                valid = np.isfinite(stronger)
                lower[valid] = np.maximum(lower[valid], stronger[valid])
                transfers += 1
                unresolved = available & (lower <= best + guard)
            j = int(np.argmin(np.where(unresolved, lower, np.inf))) if np.any(unresolved) else None
            bound_ns += perf_counter_ns() - started
            if j is None:
                break

        queue = np.ascontiguousarray(self.platform.command_queue(case, *winner)).copy()
        v0 = case.x0[2:4]
        return dict(T=selected, K=max(candidates), J=best, qps=len(candidates),
                    screened=len(lower)-len(candidates), dual_transfers=transfers,
                    candidates=candidates, horizon_lowers=dict(zip(map(int, self.horizons), map(float, lower))),
                    bounds={}, guard=guard, queue=queue, violation=0., gate_ms=0., cache_build_ms=0.,
                    bound_ms=bound_ns/1e6, reach_enabled=True,
                    overspeed_mps=float(max(0., np.max(case.xmin[2:4]-v0), np.max(v0-case.xmax[2:4]))),
                    repaired_candidates=len(stats.repaired), selected_repaired=selected in stats.repaired,
                    max_control_correction=stats.max_control_correction,
                    max_repaired_cost_change=stats.max_repaired_cost_change)
