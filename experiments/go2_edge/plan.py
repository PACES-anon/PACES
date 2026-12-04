"""Horizon-optimal Go2 body-velocity queues for the 35 s open ground course.

Each candidate solves a three-variable, box-constrained convex QP. The body
velocity increases by a constant increment for four model steps and then
holds. Position is predicted in the measured body's frozen horizontal frame.
At execution the gait receives each velocity in the current body frame.

Only the input pose targets and the previous command are quantized (1e-6).
All QP coefficients, box constraints, minimizers, objectives and the PACES
pruning comparison use exact rational arithmetic. The controller interface
returns the nearest binary64 velocities. No robot communication is used.
"""
from fractions import Fraction
from math import atan2, cos, isfinite, pi, sin


HZ = 20
DT = 1.0 / HZ
HORIZONS = (4, 6, 8, 10, 12, 16, 20)
FIXED = 10
RAMP = 4
SCALE = 1_000_000
SCORE_UNIT = (HZ * SCALE) ** 2
SPEED_LIMIT = (650_000, 350_000, 1_100_000)  # microunits per second
ACCEL_LIMIT = (1_200_000, 900_000, 2_400_000)
TRACK_WEIGHT = (4, 4, 1)
TERMINAL_MULTIPLIER = 12
TIME_PRICE = Fraction(1, 2000)
PRICE_UNITS = SCORE_UNIT // TIME_PRICE.denominator
PERIOD = 35.0


def reference(t):
    """Fig. 1(c) planar course and tangent heading, including endpoint hold."""
    phase = max(0., min(1., t / PERIOD))
    x = 4.25 * phase - 2.125
    angle = 2 * pi * phase - .15 * pi
    y = .37 * x + 1.11 * sin(angle)
    yaw = atan2(.37 * 4.25 + 2 * pi * 1.11 * cos(angle), 4.25)
    return x, y, yaw


def _boxes(previous):
    # All registered horizons contain the complete ramp, so the same box
    # enforces both per-step acceleration and peak absolute velocity.
    return [(max(Fraction(-a, HZ), Fraction(-v - p, RAMP)),
             min(Fraction(a, HZ), Fraction(v - p, RAMP)))
            for p, v, a in zip(previous, SPEED_LIMIT, ACCEL_LIMIT)]


def _minimum(polys, bounds):
    """Exact axis-wise minimizer and sum for A*d^2 + 2*B*d + C."""
    increments = []
    total = Fraction(0)
    for (a, b, c), (lower, upper) in zip(polys, bounds):
        d = max(lower, min(upper, Fraction(-b, a)))
        total += (a * d + 2 * b) * d + c
        increments.append(d)
    return total, increments


def _ratio(value):
    scaled = value / SCORE_UNIT
    return [str(scaled.numerator), str(scaled.denominator)]


def plan(method, observation, t, previous=(0., 0., 0.)):
    """Return a locally consumed T x 3 body-frame velocity queue (m/s, m/s, rad/s).

    observation starts with world x, y and yaw. t is seconds after course
    release. previous is the most recently consumed body-velocity command.
    """
    if method not in ("full", "paces", "fixed"):
        raise ValueError("Unknown horizon policy")
    x, y, yaw = map(float, observation[:3])
    if len(previous) != 3 or not all(isfinite(v) for v in (x, y, yaw, t, *previous)):
        raise ValueError("Expected finite pose, time and previous three-axis command")
    p = [round(v * SCALE) for v in previous]
    if any(abs(v) > cap for v, cap in zip(p, SPEED_LIMIT)):
        raise ValueError("Previous body velocity is outside the registered box")
    bounds = _boxes(p)
    c, s = cos(yaw), sin(yaw)
    prefix = [[0, 0, 0] for _ in range(3)]
    grid = (FIXED,) if method == "fixed" else HORIZONS
    incumbent = None
    selected = None
    winner = None
    costs = {}
    prefix_solves = 0
    certificate = None
    integrated_ramp = 0
    for j in range(1, grid[-1] + 1):
        integrated_ramp += min(j, RAMP)
        rx, ry, ryaw = reference(t + j * DT)
        dx, dy = rx - x, ry - y
        target = [c * dx + s * dy, -s * dx + c * dy, atan2(sin(ryaw - yaw), cos(ryaw - yaw))]
        terminal = []
        for axis, goal in enumerate(target):
            # Predicted relative pose is (j*p + integrated_ramp*d)/(HZ*SCALE).
            # The squared tracking residual below is in SCORE_UNIT throughout.
            b0 = j * p[axis] - HZ * round(SCALE * goal)
            w = TRACK_WEIGHT[axis]
            a = w * integrated_ramp ** 2
            b = w * integrated_ramp * b0
            u = w * b0 ** 2
            poly = prefix[axis]
            # Every change in command adds a squared increment penalty of
            # (1/4) * (d/SCALE)^2. After the ramp the increment is zero.
            poly[0] += a + (HZ ** 2 // 4 if j <= RAMP else 0)
            poly[1] += b
            poly[2] += u
            if j in grid:
                terminal.append((poly[0] + TERMINAL_MULTIPLIER * a,
                                 poly[1] + TERMINAL_MULTIPLIER * b,
                                 poly[2] + TERMINAL_MULTIPLIER * u))
        if j not in grid:
            continue
        cost, increments = _minimum(terminal, bounds)
        cost += j * PRICE_UNITS
        costs[j] = float(cost / SCORE_UNIT)
        if incumbent is None or cost < incumbent:
            incumbent, selected, winner = cost, j, increments
        if method == "paces" and j != grid[-1]:
            next_horizon = grid[len(costs)]
            prefix_min, _ = _minimum(prefix, bounds)
            prefix_solves += 1
            lower = prefix_min + next_horizon * PRICE_UNITS
            # Future tracking, increment and terminal terms are nonnegative.
            # Every later candidate includes exactly this prefix and costs at
            # least the time price at next_horizon. Ties are never pruned.
            if lower > incumbent:
                certificate = dict(prefix_T=j, first_skipped_T=next_horizon,
                                   prefix_min=float(prefix_min / SCORE_UNIT),
                                   lower=float(lower / SCORE_UNIT), upper=float(incumbent / SCORE_UNIT),
                                   lower_ratio=_ratio(lower), upper_ratio=_ratio(incumbent))
                break
    queue = [[float((v + min(step, RAMP) * d) / SCALE) for v, d in zip(p, winner)]
             for step in range(1, selected + 1)]
    return dict(T=selected, J=float(incumbent / SCORE_UNIT), queue=queue,
                solved=len(costs), n_qp=len(costs), n_aux=prefix_solves,
                skipped=len(grid) - len(costs), certificate=certificate,
                candidate_costs=costs, objective_ratio=_ratio(incumbent))
