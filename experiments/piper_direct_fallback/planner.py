"""Share canonical input validation between the endpoint gate and full enumeration."""
from time import perf_counter_ns

import numpy as np

from experiments.piper_motion_tail import second
from experiments.piper_no_gain.planner import GRID, THRESHOLD
from experiments.piper_transfer import planner

from . import frontend


def _scan_prepared(horizons, args):
    candidates = []
    best = controls = None
    for n in horizons:
        candidate, commands = planner._solve_horizon(n, *args)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, controls = candidate, commands
    return planner.Plan(best.horizon, best.objective, controls, tuple(candidates))


def _dispatch(certify, reject_above, q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits,
              *, dt, horizons=planner.HORIZONS):
    start = perf_counter_ns() if certify else 0
    fields = (q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits)
    ratio = None
    fixed_grid = horizons is GRID or (type(horizons) in (tuple, list) and
                                      all(type(n) is int for n in horizons) and tuple(horizons) == GRID)
    if (fixed_grid and planner.JOINTS == 6 and type(dt) in (float, np.float64)
            and all(type(value) is np.ndarray for value in fields)):
        kernel = frontend.load()[0]
        try:
            ratio = kernel.validate(certify, dt, *fields, reject_above)
        except (BufferError, TypeError, ValueError):
            # Some NumPy dtypes can be converted by the canonical parser but do not
            # export a PEP 3118 buffer (for example datetime64).
            pass
    gate_open = certify and ratio is not None and 0.0 <= ratio <= THRESHOLD and second._constants_match()
    gate_ns = perf_counter_ns() - start if certify else 0
    if ratio is None:
        # Leave conversion of array-like inputs, alternative grids and invalid requests
        # to the same canonical parser that supplied the original fallback.
        plan = planner.scan(*fields, dt=dt, horizons=horizons)
    else:
        reference = np.column_stack((q_ref, dq_ref))
        a, b = planner.frozen_dynamics(mass, damping, dt)
        base, sensitivity = planner._prediction(np.r_[q, dq], a, b, GRID[-1])
        args = (base, sensitivity, reference, bias, joint_limits, torque_limits, dt)
        if gate_open:
            return second._screen(second._load()[0], GRID, args, gate_ns)
        plan = _scan_prepared(GRID, args)
    return plan, dict(solved=len(plan.candidates), gate_open=False, native_dispatch=ratio is not None,
                      certificate_ns=gate_ns, gate_ns=gate_ns, stop_before=None,
                      upper_at_stop=None, lower_at_stop=None)


def solve(inputs):
    return _dispatch(True, THRESHOLD, **inputs)


def solve_full(inputs):
    """Use the same validator and enumeration as solve(), with the effort feature omitted."""
    return _dispatch(False, THRESHOLD, **inputs)
