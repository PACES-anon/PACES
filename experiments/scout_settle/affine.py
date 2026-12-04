"""Certified envelope of offline affine dual cuts for the constrained Scout wheel QP."""
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from experiments.adaptive_reach.planner import model_key
from experiments.multistep_reach import scout
from experiments.scout_screen.dual import transfer
from experiments.scout_screen.planner import ScreenPrepared
from .affine_cuts import AffineEnvelope

PLANES = Path(__file__).with_name("planes.npz")
PACKAGED_DIGEST = "2d56be74a492ceff4a9f91cc8dbbda4d2d21f4c0410fb9735dd17da4db98a534"


def canonical(x):
    """Use exact global sign and differential-drive mirror symmetries."""
    x = -x if x[0] > 0. else x
    if x[1] < 0.:
        x = x[[0,1,3,2,5,4]]
        x[1] = -x[1]
    return x


def symmetric(case):
    p = np.eye(6)[[0,1,3,2,5,4]]
    p[1] *= -1.
    u = np.eye(2)[::-1]
    return (np.array_equal(p @ case.A, case.A @ p)
            and np.array_equal(p @ case.B, case.B @ u)
            and np.array_equal(case.xmin,-case.xmax)
            and np.array_equal(case.umin,-case.umax)
            and np.array_equal(case.xmax,case.xmax[[0,1,3,2,5,4]])
            and np.array_equal(case.umax,case.umax[::-1])
            and np.array_equal(case.q,case.q[[0,1,3,2,5,4]])
            and np.array_equal(case.qf,case.qf[[0,1,3,2,5,4]])
            and np.array_equal(case.r,case.r[::-1]))


class AffinePrepared(ScreenPrepared):
    def __init__(self, case, platform=scout):
        started = perf_counter_ns()
        super().__init__(case, platform)
        self.envelope = None
        if sha256(PLANES.read_bytes()).hexdigest() != PACKAGED_DIGEST:
            raise ValueError("Packaged dual coefficients differ from their offline fingerprint")
        with np.load(PLANES, allow_pickle=False) as data:
            if str(data["model_key"]) == model_key(case) and symmetric(case):
                self.envelope = AffineEnvelope(data["constants"],data["coefficients"])
        self.setup_ms = (perf_counter_ns()-started)/1e6

    def _screen(self, case, method, stats):
        if method != "screen" or self.envelope is None:
            return super()._screen(case, method, stats)
        started = perf_counter_ns()
        x = case.x0
        initial = self.time_cost + .5 * (np.square(x) @ case.q)
        zero_upper = case.first * case.price + .5 * x @ self.zero_cost @ x
        if len(initial) == 1 or initial[1] > zero_upper + 1e-7*max(1.,abs(zero_upper)):
            return super()._screen(case, method, stats)
        floors = self.envelope.lower(case, canonical(x))
        finite = np.isfinite(floors)
        lower = initial.copy()
        lower[finite] = np.maximum(initial[finite], floors[finite])
        available = np.ones(len(lower),dtype=bool)
        candidates = {}
        transfers = 0
        selected, best, guard = None, np.inf, 0.
        first_state = case.A @ x
        j = int(np.argmin(lower))
        bound_ns = perf_counter_ns()-started
        while True:
            t = int(self.horizons[j])
            raw = self.templates.raw_solution(case,t,first_state)
            cost, controls, states, _ = self.templates.recover(case,t,raw)
            candidates[t] = cost
            if cost < best or (cost == best and (selected is None or t < selected)):
                selected,best = t,cost
                winner = controls,states
                guard = 1e-7*max(1.,abs(best))
            started = perf_counter_ns()
            available[j] = False
            unresolved = available & (lower <= best+guard)
            if transfers < 3 and np.count_nonzero(unresolved) > 2:
                y = np.asarray(raw.z[:t*len(x)]).reshape(t,-1)
                strengthened = transfer(case,t,y)[self.horizons]
                good = np.isfinite(strengthened)
                lower[good] = np.maximum(lower[good],strengthened[good])
                transfers += 1
                unresolved = available & (lower <= best+guard)
            j = int(np.argmin(np.where(unresolved,lower,np.inf))) if np.any(unresolved) else None
            bound_ns += perf_counter_ns()-started
            if j is None:
                break
        queue = np.ascontiguousarray(self.platform.command_queue(case,*winner)).copy()
        v0 = x[2:4]
        return dict(T=selected,K=max(candidates),J=best,qps=len(candidates),
                    screened=len(lower)-len(candidates),dual_transfers=transfers,
                    candidates=candidates,horizon_lowers=dict(zip(map(int,self.horizons),map(float,lower))),
                    bounds={},guard=guard,queue=queue,violation=0.,gate_ms=0.,cache_build_ms=0.,
                    bound_ms=bound_ns/1e6,reach_enabled=True,
                    overspeed_mps=float(max(0.,np.max(case.xmin[2:4]-v0),np.max(v0-case.xmax[2:4]))),
                    repaired_candidates=len(stats.repaired),selected_repaired=selected in stats.repaired,
                    max_control_correction=stats.max_control_correction,
                    max_repaired_cost_change=stats.max_repaired_cost_change)
