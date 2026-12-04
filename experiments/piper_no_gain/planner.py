"""Schedule the existing native PiPER certificate using the no-gain development criterion."""
from time import perf_counter_ns

import numpy as np

from experiments.piper_motion_tail import second
from experiments.piper_transfer import planner, screening


# Locked by selection.py against the archived development table before nominal timing.
THRESHOLD = 0.125
GRID = tuple(range(4, 13))


def solve(inputs):
    start = perf_counter_ns()
    native = second._load()[0]
    native_dispatch = False
    try:
        dt = inputs["dt"]
        ratio = native.effort(inputs["mass"], inputs["q_ref"], inputs["dq_ref"], dt)
        native_dispatch = True
        # Delay the numerical contract checks until a request can actually use a certificate.
        # An invalid or unsupported gate input always goes through the canonical scan.
        gate_open = (0.0 <= ratio <= THRESHOLD and isinstance(dt, (float, np.float64))
                     and isinstance((grid := inputs.get("horizons", planner.HORIZONS)), (tuple, list))
                     and tuple(grid) == GRID and second._constants_match())
    except (KeyError, TypeError, ValueError, BufferError, OverflowError):
        gate_open = False
    gate_ns = perf_counter_ns() - start
    if gate_open:
        return second._screen(native, *screening._prepare(**inputs), gate_ns)
    plan = planner.scan(**inputs)
    return plan, dict(solved=len(plan.candidates), certificate_ns=gate_ns, gate_ns=gate_ns,
                      stop_before=None, upper_at_stop=None, lower_at_stop=None,
                      gate_open=False, native_dispatch=native_dispatch)
