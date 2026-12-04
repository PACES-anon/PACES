"""Select whether to pay for the existing PiPER prefix certificate on this request."""
from time import perf_counter_ns

import numpy as np

from experiments.piper_transfer import planner, screening


# Frozen from the four non-nominal training trajectories by gate_development.py.
THRESHOLD = 0.25


def effort_ratio(inputs):
    """Estimate the cost of compressing the preview into the middle horizon.

    For constant mass and torque proportional to acceleration, a cubic Hermite
    trajectory minimizes integrated squared relative torque between the two
    reference endpoint states. Compare its weighted effort with the largest
    possible change in the horizon time charge. This is a scheduling feature.
    """
    horizons = inputs.get("horizons", planner.HORIZONS)
    if not isinstance(horizons, (tuple, list)) or tuple(horizons) != planner.HORIZONS:
        return float("inf")
    dt = inputs["dt"]
    if not 0. < dt <= 1.:
        return float("inf")
    q = np.asarray(inputs["q_ref"])
    dq = np.asarray(inputs["dq_ref"])
    mass = np.asarray(inputs["mass"])
    duration = 0.5 * (horizons[0] + horizons[-1]) * dt
    position = mass @ ((q[-1] - q[0]) - (duration * 0.5) * (dq[0] + dq[-1]))
    speed = mass @ (dq[-1] - dq[0])
    effort = planner.TORQUE_WEIGHT * (12. / duration**3 * (position @ position) + (speed @ speed) / duration)
    time_charge = (horizons[-1] - horizons[0]) * dt * planner.TIME_PRICE
    return float(effort / time_charge)


def solve(inputs):
    """Both branches run the original numerical planner through its normal entry point."""
    start = perf_counter_ns()
    try:
        ratio = effort_ratio(inputs)
        gate_open = bool(0 <= ratio <= THRESHOLD)
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, ZeroDivisionError, FloatingPointError):
        # Defer invalid/unsupported inputs to the canonical planner's checks.
        gate_open = False
    method = "paces" if gate_open else "full"
    gate_ns = perf_counter_ns() - start
    plan, diagnostics = screening.solve(method, inputs)
    diagnostics["certificate_ns"] += gate_ns
    diagnostics.update(gate_ns=gate_ns, gate_open=gate_open)
    diagnostics.setdefault("lower_at_stop", None)
    diagnostics.setdefault("upper_at_stop", None)
    return plan, diagnostics
