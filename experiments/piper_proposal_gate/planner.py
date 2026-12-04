"""Schedule fresh PiPER prefix proposals using already evaluated candidate scores."""
from time import perf_counter_ns

import numpy as np

from experiments.piper_direct_fallback import frontend
from experiments.piper_direct_fallback.planner import GRID, THRESHOLD, _scan_prepared, solve_full
from experiments.piper_motion_tail import optimized, second
from experiments.piper_transfer import planner, screening


def defer_proposal(candidates, best, last_horizon, dt):
    """A scheduling hint only. No score trend is used as a bound on a future QP."""
    if len(candidates) < 2 or candidates[-1] is not best:
        return False
    last_improvement = candidates[-2].objective - best.objective
    remaining_time_charge = (last_horizon - best.horizon) * dt * planner.TIME_PRICE
    return last_improvement > remaining_time_charge


def _screen(native, horizons, args, gate_ns, moving):
    base, sensitivity, ref, bias, joint, torque, dt = args
    start = perf_counter_ns()
    times = optimized._time_floors(horizons, dt, planner.TIME_PRICE)
    estimates, floors = {}, {}
    supported = None
    candidates = []
    skipped = 0
    best = controls = upper = stop = lower_at_stop = upper_at_stop = None
    certificate_ns = gate_ns + perf_counter_ns() - start
    for n, time in zip(horizons, times, strict=True):
        if best is not None and supported is not False:
            start = perf_counter_ns()
            lower = time
            request_prefix = False
            if lower <= best.objective:
                k = 4 if n < 8 else 8
                if k not in estimates:
                    estimates[k] = native.estimate(k, base, ref)
                request_prefix = lower + dt * estimates[k] >= best.objective
                if (request_prefix and moving and k not in floors
                        and defer_proposal(candidates, best, horizons[-1], dt)):
                    # Continue enumeration for this prefix. The time floor is still
                    # checked for every later candidate, even when this hint fires.
                    estimates[k] = -np.inf
                    skipped += 1
                    request_prefix = False
            if request_prefix or lower > best.objective:
                if supported is None:
                    supported = native.supported(base, sensitivity, ref, bias, torque, dt)
                if supported and request_prefix:
                    if k not in floors:
                        floors[k] = second._floor(native, k, base, sensitivity, ref)
                    combined = (lower + dt * floors[k]) * (1. - screening._GAMMA) - screening._PAD
                    lower = max(lower, float(np.nextafter(combined, -np.inf)))
                if supported and lower > best.objective:
                    if upper is None:
                        upper = native.upper(best.horizon, dt, best.objective, controls, base,
                                             sensitivity, ref, bias, joint, torque)
                    if lower > upper:
                        stop, lower_at_stop, upper_at_stop = int(n), lower, upper
            certificate_ns += perf_counter_ns() - start
            if stop is not None:
                break
        candidate, commands = planner._solve_horizon(n, *args)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, controls, upper = candidate, commands, None
    plan = planner.Plan(best.horizon, best.objective, controls, tuple(candidates))
    return plan, dict(solved=len(candidates), certificate_ns=certificate_ns, stop_before=stop,
                      upper_at_stop=upper_at_stop, lower_at_stop=lower_at_stop, gate_open=True,
                      gate_ns=gate_ns, native_dispatch=True, dual_proposals=len(floors), proposal_skips=skipped)


def _dispatch(q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits,
              *, dt, horizons=planner.HORIZONS):
    # The archived full-scan frontend supplies the same validation and canonical
    # preparation. Keep its unsupported-input path and first-row effort rejection.
    start = perf_counter_ns()
    fields = (q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits)
    ratio = None
    fixed_grid = horizons is GRID or (type(horizons) in (tuple, list) and
                                      all(type(n) is int for n in horizons) and tuple(horizons) == GRID)
    if (fixed_grid and planner.JOINTS == 6 and type(dt) in (float, np.float64)
            and all(type(value) is np.ndarray for value in fields)):
        kernel = frontend.load()[0]
        try:
            ratio = kernel.validate(True, dt, *fields, THRESHOLD)
        except (BufferError, TypeError, ValueError):
            pass
    gate_open = ratio is not None and 0.0 <= ratio <= THRESHOLD and second._constants_match()
    gate_ns = perf_counter_ns() - start
    if ratio is None:
        plan = planner.scan(*fields, dt=dt, horizons=horizons)
    else:
        reference = np.column_stack((q_ref, dq_ref))
        a, b = planner.frozen_dynamics(mass, damping, dt)
        base, sensitivity = planner._prediction(np.r_[q, dq], a, b, GRID[-1])
        args = (base, sensitivity, reference, bias, joint_limits, torque_limits, dt)
        if gate_open:
            return _screen(second._load()[0], GRID, args, gate_ns, ratio > 0.)
        plan = _scan_prepared(GRID, args)
    return plan, dict(solved=len(plan.candidates), gate_open=False, native_dispatch=ratio is not None,
                      certificate_ns=gate_ns, gate_ns=gate_ns, stop_before=None,
                      upper_at_stop=None, lower_at_stop=None, dual_proposals=0, proposal_skips=0)


def solve(inputs):
    return _dispatch(**inputs)
