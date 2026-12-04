"""Rotor-constrained hover capture using the existing eight simulated flight starts."""

import numpy as np

from experiments.bounded_quad import bounded_quad as flight
from reproduction.quadrotor_derivatives import quad_jacobian

from .common import Case


def cases():
    """Use physical motor increments from hover as the four QP controls."""
    hover_wrench = np.array([flight.MASS * flight.GRAVITY, 0., 0., 0.])
    transition, wrench_gain = quad_jacobian(flight.GOAL, hover_wrench, flight.DT)
    motor_gain = wrench_gain @ flight.MIX
    running = np.array([5., 5., 5., 1., 1., 1., 20., 20., 10., 1., 1., 1.])
    # Linearizing f=MID(1+tanh(q)) at hover gives delta_f=MID*q.
    effort = np.diag(flight.R) / flight.MID**2
    rotor_lower = np.full(4, -flight.MID)
    rotor_upper = np.full(4, flight.MAX_MOTOR - flight.MID)
    return [
        Case(
            name=f"flight_{label}_w{price:g}",
            x0=state - flight.GOAL, A=transition, B=motor_gain,
            q=running, r=effort, qf=np.full(12, 300.),
            umin=rotor_lower, umax=rotor_upper,
            xmin=np.full(12, -np.inf), xmax=np.full(12, np.inf),
            dt=flight.DT, first=6, cap=60, price=price,
        )
        for label, state in flight.cases().items()
        for price in (flight.PRICE, 0.2)
    ]


def command_queue(case, controls, states):
    """Convert hover-relative controls to the dispatch queue of four motor thrusts in N."""
    increments = np.asarray(controls, dtype=float)
    if increments.ndim != 2 or increments.shape[1] != 4 or not np.isfinite(increments).all():
        raise ValueError("The flight command queue needs four finite thrusts per step.")
    motors = increments + flight.MID
    # Use the common QP feasibility tolerance before removing sub-tolerance overshoot.
    if np.any(motors < -1e-8) or np.any(motors > flight.MAX_MOTOR + 1e-8):
        raise ArithmeticError(f"{case.name} returned motor thrust outside the physical box")
    np.clip(motors, 0.0, flight.MAX_MOTOR, out=motors)
    wrench = motors @ flight.MIX.T
    wrench_lo = flight.MAX_MOTOR * np.minimum(flight.MIX, 0.0).sum(axis=1)
    wrench_hi = flight.MAX_MOTOR * np.maximum(flight.MIX, 0.0).sum(axis=1)
    rounding = 8 * np.finfo(float).eps * (1 + np.maximum(-wrench_lo, wrench_hi))
    if np.any(wrench < wrench_lo - rounding) or np.any(wrench > wrench_hi + rounding):
        raise ArithmeticError(f"{case.name} returned a wrench outside the projected motor box")
    return motors


def envelope(case):
    """Coordinate projections of the LTI reachable zonotope from this initial state.

    For symmetric motor limits |u_i| <= m_i, row l at step k has center
    l A^k x0 and radius sum_{j=0}^{k-1} |l A^j B| m. B already contains
    the *joint* four-rotor wrench mixer. All stages use the same known A,B.
    No endpoint QP solutions or controls from another search are used.
    """
    if not np.array_equal(-case.umin, case.umax):
        raise ValueError("The hover envelope requires symmetric physical thrust increments.")
    n = len(case.x0)
    lower = np.empty((case.cap + 1, n))
    upper = np.empty_like(lower)
    center = case.x0.copy()
    power = case.B.copy()
    radius = np.zeros(n)
    center_error = np.zeros(n)
    power_error = np.zeros_like(power)
    a_abs = np.abs(case.A)
    # Forward-error allowance for a dot product and the subsequent additions.
    # The +1 terms also cover tiny values. Inputs here have bounded magnitudes.
    eps = (8 * n + 32) * np.finfo(float).eps
    lower[0] = upper[0] = center
    for k in range(1, case.cap + 1):
        size = (np.abs(power) + power_error) @ case.umax
        radius = np.nextafter(radius + size + eps * (1 + radius + size), np.inf)
        growth = a_abs @ (np.abs(center) + center_error)
        center_error = a_abs @ center_error + eps * (1 + growth)
        center = case.A @ center
        half_width = (radius + center_error) * (1 + eps) + eps
        lower[k] = np.nextafter(center - half_width, -np.inf)
        upper[k] = np.nextafter(center + half_width, np.inf)
        growth = a_abs @ (np.abs(power) + power_error)
        power_error = a_abs @ power_error + eps * (1 + growth)
        power = case.A @ power
    return lower, upper


def audit_envelope():
    """Check all projected bounds against exact rational propagation of the stored floats."""
    from fractions import Fraction

    def rational(array):
        return np.vectorize(Fraction.from_float, otypes=[object])(array)

    unique_starts = cases()[::2]
    first = unique_starts[0]
    transition = rational(first.A)
    power = rational(first.B)
    maximum = rational(first.umax)
    # Every start has the same rotor limits and dynamics. Their radii are shared.
    radius = np.full(len(first.x0), Fraction(0), dtype=object)
    radii = [radius]
    for _ in range(first.cap):
        radius = radius + np.abs(power) @ maximum
        radii.append(radius)
        power = transition @ power
    largest_slack = Fraction(0)
    for case in unique_starts:
        lower, upper = map(rational, envelope(case))
        center = rational(case.x0)
        for k, radius in enumerate(radii):
            slack = np.r_[center - radius - lower[k], upper[k] - center - radius]
            if min(slack) < 0:
                raise ArithmeticError(f"Unenclosed exact flight projection at {case.name}, step {k}")
            largest_slack = max(largest_slack, max(slack))
            center = transition @ center
    return {
        "starts": len(unique_starts), "coordinate_intervals": len(unique_starts) * len(radii) * len(first.x0),
        "max_endpoint_padding": float(largest_slack),
    }


if __name__ == "__main__":
    import json

    print(json.dumps(audit_envelope(), indent=2))
