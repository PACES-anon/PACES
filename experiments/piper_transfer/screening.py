"""Horizon screening for the canonical PiPER torque planner."""
from time import perf_counter_ns

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import planner as p


def _prepare(q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits,
             *, dt, horizons=p.HORIZONS):
    # Follow the archived planner.scan exactly, up to its enumeration loop.
    horizons = tuple(horizons)
    if (not horizons or any(not isinstance(h, (int, np.integer)) or h < 1 for h in horizons)
            or any(b <= a for a, b in zip(horizons, horizons[1:]))):
        raise ValueError("Horizons must be strictly increasing positive integers")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    q, dq, bias, damping = [p._array(v, (p.JOINTS,), name) for v, name in
                            ((q, "q"), (dq, "dq"), (bias, "bias"), (damping, "damping"))]
    mass = p._array(mass, (p.JOINTS, p.JOINTS), "mass")
    if not np.allclose(mass, mass.T, rtol=0, atol=1e-12) or np.any(damping < 0):
        raise ValueError("Expected a symmetric mass matrix and nonnegative damping")
    joint_limits = p._array(joint_limits, (p.JOINTS, 2), "joint_limits")
    torque_limits = p._array(torque_limits, (p.JOINTS, 2), "torque_limits")
    if (np.any(joint_limits[:, 1] <= joint_limits[:, 0])
            or np.any(torque_limits[:, 1] <= torque_limits[:, 0])):
        raise ValueError("Each upper limit must exceed its lower limit")
    shape = (horizons[-1]+1, p.JOINTS)
    reference = np.column_stack([p._array(q_ref, shape, "q_ref"),
                                 p._array(dq_ref, shape, "dq_ref")])
    a, b = p.frozen_dynamics(mass, damping, dt)
    base, sensitivity = p._prediction(np.r_[q, dq], a, b, horizons[-1])
    return horizons, (base, sensitivity, reference, bias, joint_limits, torque_limits, dt)


def solve(method, inputs, *, fixed_horizon=None):
    """Use the same frontend and backend on all candidates, retaining the common goal."""
    if method == "full":
        plan = p.scan(**inputs)
    elif method == "fixed":
        horizons, args = _prepare(**inputs)
        if fixed_horizon not in horizons:
            raise ValueError("fixed_horizon must be a member of the complete candidate grid")
        candidate, commands = p._solve_horizon(fixed_horizon, *args)
        plan = p.Plan(candidate.horizon, candidate.objective, commands, (candidate,))
    elif method in ("time", "paces"):
        return _screen(method, *_prepare(**inputs))
    else:
        raise ValueError("Unknown PiPER horizon method: " + str(method))
    return plan, {"certificate_ns": 0, "solved": len(plan.candidates), "stop_before": None}


# For IEEE binary64 round-to-nearest, 2**-40 exceeds gamma_(2m+20)
# = (2m+20)u/(1-(2m+20)u), u=2**-53, for all reductions here (m<=144).
# PAD dominates additive subnormal errors, including divisions by the weights.
_GAMMA = 2.0**-40
_PAD = 2.0**-970
_STATE_ERR = 2.0**-27
_TORQUE_ERR = 2.0**-42
_W = np.repeat([p.POSITION_WEIGHT, p.VELOCITY_WEIGHT], p.JOINTS)
_WF = np.repeat([p.TERMINAL_POSITION_WEIGHT, p.TERMINAL_VELOCITY_WEIGHT], p.JOINTS)


def _supported(base, sensitivity, reference, bias, joint_limits, torque_limits, dt):
    # This proof is bounded to the published grid and the binary64 backend.
    # For a length-72 row, |S|<=8 and |u|<=129 imply sum|S_i*u_i|<=74304.
    # gamma_144 * 74304 < 1.2e-9. Adding base, subtracting the reference,
    # and replacing a representable bias-relative input by an exact torque
    # difference all fit in STATE_ERR (7.45e-9). The two torque operations
    # have total absolute rounding error below TORQUE_ERR (2.28e-13).
    return (len(base) <= 13 and dt <= 1.0 and np.max(np.abs(sensitivity)) <= 8
            and all(np.max(np.abs(v)) <= 64 for v in (base, reference, bias, torque_limits)))


def _lower_time(n, dt):
    return float(np.nextafter(np.nextafter(n * p.TIME_PRICE, -np.inf) * dt, -np.inf))


def _proposal(e, s, weights):
    # The free prefix is only a proposal. Its factorization/optimality is never
    # trusted by the certificate, which accepts any finite vector y.
    weighted = weights[:, None] * s
    normal = s.T @ weighted
    normal.flat[::len(normal)+1] += p.TORQUE_WEIGHT
    v = cho_solve(cho_factor(normal, lower=True), -(weighted.T @ e))
    return weights * (e + s @ v)


def _prefix_floor(k, base, sensitivity, reference):
    """Bound the non-time running cost of every suffix horizon N>=k.

    Write the common k-stage tracking error as e+S v (v is relative torque).
    Dropping terminal and later nonnegative terms and completing the squares
    gives 2*y'e - sum(y_i^2/w_i) - ||S'y||^2/r, for arbitrary y. This also
    holds with joint and motor constraints, since the relaxation removes both.
    Only the first k-1 inputs influence the k running states. For the canonical
    float64 score the independently bounded state/command errors require
    penalties 2*STATE_ERR*||y||_1 and 2*TORQUE_ERR*||S'y||_1.
    """
    e = (base[:k] - reference[:k]).ravel()
    s = sensitivity[:k, :, :p.JOINTS*(k-1)].reshape(len(e), -1)
    weights = np.tile(_W, k)
    y = _proposal(e, s, weights)
    if not np.isfinite(y).all() or np.max(np.abs(y)) > 2.0**20:
        return 0.0
    # Accumulation error of a dot is controlled by the magnitude dot, even
    # when its signed result suffers cancellation. GAMMA also covers rounding
    # in the magnitude dot itself (actual maximum length here is 96).
    absy = np.abs(y)
    mag_e = float(absy @ np.abs(e))
    h_ma = np.abs(s).T @ absy
    abs_h = np.nextafter(np.abs(s.T @ y) + (_GAMMA * h_ma + _PAD), np.inf)
    dot = float(y @ e)
    penalty = float((y * y) @ (1.0 / weights) + (abs_h @ abs_h) / p.TORQUE_WEIGHT
                    + 2.0 * _STATE_ERR * np.sum(absy)
                    + 2.0 * _TORQUE_ERR * np.sum(abs_h))
    # Covers evaluating the dot, the (nonnegative) penalty reductions and
    # final signed subtraction. The final factor encloses the separate
    # square/weight/sum rounding in planner.candidate_objective.
    guard = _GAMMA * (4.0 * mag_e + 2.0 * penalty) + _PAD
    result = (2.0 * dot - penalty - guard) * (1.0 - _GAMMA) - _PAD
    return max(0.0, result) if np.isfinite(result) else 0.0


def _upper(candidate, commands, base, sensitivity, reference, bias,
           joint_limits, torque_limits, dt):
    """Enclose the cost of the actual returned, feasible torque witness."""
    if np.any(commands < torque_limits[:, 0]) or np.any(commands > torque_limits[:, 1]):
        return np.inf
    n = candidate.horizon
    v = commands - bias
    s = sensitivity[:n+1, :, :p.JOINTS*n].reshape((n+1)*2*p.JOINTS, -1)
    x = base[:n+1] + (s @ v.ravel()).reshape(n+1, 2*p.JOINTS)
    q = x[1:, :p.JOINTS]
    if (np.any(np.nextafter(q - _STATE_ERR, -np.inf) < joint_limits[:, 0])
            or np.any(np.nextafter(q + _STATE_ERR, np.inf) > joint_limits[:, 1])):
        return np.inf
    mag = np.nextafter(np.abs(x[:-1] - reference[:n]) + _STATE_ERR, np.inf)
    end = np.nextafter(np.abs(x[-1] - reference[-1]) + _STATE_ERR, np.inf)
    effort = np.nextafter(np.abs(v) + _TORQUE_ERR, np.inf)
    running = np.sum(mag**2 * _W) + p.TORQUE_WEIGHT * np.sum(effort**2)
    score = dt * (n * p.TIME_PRICE + running) + np.sum(end**2 * _WF)
    upper = float(np.nextafter(score * (1.0 + _GAMMA) + _PAD, np.inf))
    return max(candidate.objective, upper) if np.isfinite(upper) else np.inf


def _screen(method, horizons, args):
    start = perf_counter_ns()
    supported = _supported(*args)
    base, sensitivity, reference, _, _, _, dt = args
    floors = {}
    upper = None
    certificate_ns = perf_counter_ns() - start
    candidates = []
    best = best_commands = stop = lower_at_stop = upper_at_stop = None
    for n in horizons:
        if best is not None and supported:
            start = perf_counter_ns()
            lower = _lower_time(n, dt)
            if method == "paces" and lower <= best.objective and n >= 4:
                # Reuse a four-stage floor, then an eight-stage floor, within
                # this request only. No state-dependent result crosses releases.
                k = 8 if n >= 8 else 4
                if k not in floors:
                    try:
                        floors[k] = _prefix_floor(k, base, sensitivity, reference)
                    except (FloatingPointError, np.linalg.LinAlgError):
                        floors[k] = 0.0
                # The canonical score multiplies (time + all running) by dt.
                # Enclose this rounded addition/multiplication as well.
                combined = (lower + dt*floors[k]) * (1.0 - _GAMMA) - _PAD
                lower = max(lower, float(np.nextafter(combined, -np.inf)))
            if lower > best.objective:
                if upper is None:
                    upper = _upper(best, best_commands, *args)
                if lower > upper:
                    stop, lower_at_stop, upper_at_stop = int(n), lower, upper
            certificate_ns += perf_counter_ns() - start
            if stop is not None:
                break
        candidate, commands = p._solve_horizon(n, *args)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, best_commands, upper = candidate, commands, None
    plan = p.Plan(best.horizon, best.objective, best_commands, tuple(candidates))
    return plan, {"certificate_ns": certificate_ns, "solved": len(candidates),
                  "stop_before": stop, "lower_at_stop": lower_at_stop,
                  "upper_at_stop": upper_at_stop}
