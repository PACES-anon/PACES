"""Schedule the original PiPER certificates when their relaxed prefix can pay off."""
from functools import lru_cache
from time import perf_counter_ns

import numpy as np

from experiments.piper_screening import gated
from experiments.piper_transfer import planner, screening


@lru_cache(maxsize=16)
def _time_floors(horizons, dt, time_price):
    # These depend only on the time price, horizon grid and control period.
    return tuple(float(np.nextafter(np.nextafter(n * time_price, -np.inf) * dt, -np.inf))
                 for n in horizons)


def _prefix_estimate(k, base, reference):
    """Zero relative torque is a trial primal point for the unconstrained prefix."""
    error = base[:k] - reference[:k]
    return float(np.sum(error * error * screening._W))


def _screen(horizons, args, gate_ns):
    base, sensitivity, reference, _, _, _, dt = args
    start = perf_counter_ns()
    times = _time_floors(horizons, dt, planner.TIME_PRICE)
    supported = None
    estimates = {}
    floors = {}
    candidates = []
    best = controls = upper = stop_before = lower_at_stop = upper_at_stop = None
    certificate_ns = gate_ns + perf_counter_ns() - start
    for n, time_floor in zip(horizons, times, strict=True):
        if best is not None and supported is not False:
            start = perf_counter_ns()
            k = 8 if n >= 8 else 4
            lower = time_floor
            if lower <= best.objective and n >= 4:
                if k not in estimates:
                    try:
                        estimates[k] = _prefix_estimate(k, base, reference)
                    except FloatingPointError:
                        estimates[k] = 0.0
                # This comparison can only defer a bound. An underestimate simply
                # causes an extra canonical solve. It never authorizes a stop.
                if lower + dt * estimates[k] >= best.objective:
                    if supported is None:
                        supported = bool(screening._supported(*args))
                    if supported:
                        if k not in floors:
                            try:
                                floors[k] = screening._prefix_floor(k, base, sensitivity, reference)
                            except (FloatingPointError, np.linalg.LinAlgError):
                                floors[k] = 0.0
                        combined = (lower + dt * floors[k]) * (1.0 - screening._GAMMA) - screening._PAD
                        lower = max(lower, float(np.nextafter(combined, -np.inf)))
            if lower > best.objective:
                if supported is None:
                    supported = bool(screening._supported(*args))
                if supported:
                    if upper is None:
                        upper = screening._upper(best, controls, *args)
                    if lower > upper:
                        stop_before, lower_at_stop, upper_at_stop = int(n), lower, upper
            certificate_ns += perf_counter_ns() - start
            if stop_before is not None:
                break
        candidate, commands = planner._solve_horizon(n, *args)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, controls, upper = candidate, commands, None
    plan = planner.Plan(best.horizon, best.objective, controls, tuple(candidates))
    return plan, dict(certificate_ns=certificate_ns, solved=len(candidates), stop_before=stop_before,
                      lower_at_stop=lower_at_stop, upper_at_stop=upper_at_stop, gate_ns=gate_ns, gate_open=True)


def solve(inputs):
    start = perf_counter_ns()
    try:
        gate_open = (isinstance(inputs["dt"], (float, np.float64))
                     and 0 <= gated.effort_ratio(inputs) <= gated.THRESHOLD)
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError, FloatingPointError):
        gate_open = False
    gate_ns = perf_counter_ns() - start
    if gate_open:
        return _screen(*screening._prepare(**inputs), gate_ns)
    plan = planner.scan(**inputs)
    return plan, dict(certificate_ns=gate_ns, solved=len(plan.candidates), stop_before=None,
                      lower_at_stop=None, upper_at_stop=None, gate_ns=gate_ns, gate_open=False)
