"""Exhaustive finite-horizon search and independent nonlinear refinement for hover."""
from functools import lru_cache

import casadi as ca
import numpy as np

HORIZONS = tuple(range(30, 61, 5))
DT = 0.05
MASS = 1.0
GRAVITY = 9.81
TRIM = MASS * GRAVITY / 4
ARM = 0.20 / np.sqrt(2)
MIX = np.array([[1, 1, 1, 1],
                [ARM, ARM, -ARM, -ARM],
                [-ARM, ARM, ARM, -ARM],
                [.016, -.016, .016, -.016]])
GOAL = np.zeros(12)
GOAL[2] = 1
Q = np.array([5., 5., 5., 1., 1., 1., 20., 20., 10., 1., 1., 1.])
R = .08 / TRIM**2
QF = 300.
HORIZON_PRICE = 1.


def _dynamics():
    """Forward-Euler step in position, velocity, Euler angles, body rates."""
    x, u = ca.SX.sym("x", 12), ca.SX.sym("u", 4)
    phi, theta, psi = x[6], x[7], x[8]
    p, q, r = x[9], x[10], x[11]
    sp, cp = ca.sin(phi), ca.cos(phi)
    st, ct = ca.sin(theta), ca.cos(theta)
    sy, cy = ca.sin(psi), ca.cos(psi)
    thrust, tx, ty, tz = ca.vertsplit(ca.DM(MIX) @ (u + TRIM))
    vertical = ca.vertcat(cy*st*cp + sy*sp, sy*st*cp - cy*sp, ct*cp)
    acc = vertical*thrust/MASS - ca.DM([0, 0, GRAVITY]) - .05*x[3:6]
    angles = ca.vertcat(p + sp*st/ct*q + cp*st/ct*r, cp*q - sp*r, (sp*q + cp*r)/ct)
    rates = ca.vertcat(tx/.02 - q*r, ty/.02 + p*r, tz/.04) - .01*x[9:12]
    successor = x + DT*ca.vertcat(x[3:6], acc, angles, rates)
    step = ca.Function("step", [x, u], [successor])

    y, v = ca.SX.sym("y", 12), ca.SX.sym("v", 4)
    affine = successor + ca.jacobian(successor, x) @ (y-x) + ca.jacobian(successor, u) @ (v-u)
    return step, ca.Function("linear_step", [y, v, x, u], [affine])


STEP, LINEAR_STEP = _dynamics()


def rollout(state, increments):
    values = np.empty((len(increments) + 1, 12))
    values[0] = state
    for k, u in enumerate(increments):
        values[k + 1] = np.asarray(STEP(values[k], u)).ravel()
    if not np.isfinite(values).all():
        raise ArithmeticError("Non-finite nonlinear trajectory")
    return values


def objective(states, increments):
    e = states - GOAL
    return float(HORIZON_PRICE*len(increments) + .5*(
        np.sum(e[:-1]**2 * Q) + R*np.sum(increments**2) + QF*np.sum(e[-1]**2)))


@lru_cache(maxsize=None)
def _solver(horizon, nonlinear):
    """Public IPOPT backend with sparse multiple-shooting dynamics."""
    n = horizon
    x = ca.MX.sym("states", 12, n+1)
    u = ca.MX.sym("controls", 4, n)
    x0 = ca.MX.sym("initial", 12)
    nominal_x = ca.MX.sym("nominal_x", 12, n)
    nominal_u = ca.MX.sym("nominal_u", 4, n)
    if nonlinear:
        predicted = STEP.map(n)(x[:, :-1], u)
        params = x0
    else:
        predicted = LINEAR_STEP.map(n)(x[:, :-1], u, nominal_x, nominal_u)
        params = ca.vertcat(x0, ca.vec(nominal_x), ca.vec(nominal_u))
    e = x - ca.repmat(ca.DM(GOAL), 1, n+1)
    cost = .5*(ca.dot(ca.vec(e[:, :-1]**2), ca.repmat(ca.DM(Q), n, 1))
               + R*ca.sumsqr(u) + QF*ca.sumsqr(e[:, -1])) + HORIZON_PRICE*n
    nlp = {"x": ca.vertcat(ca.vec(x), ca.vec(u)), "p": params, "f": cost,
           "g": ca.vertcat(x[:, 0] - x0, ca.vec(x[:, 1:] - predicted))}
    options = {"ipopt.print_level": 0, "ipopt.sb": "yes", "print_time": False,
               "ipopt.tol": 1e-10, "ipopt.bound_relax_factor": 0.,
               "ipopt.acceptable_iter": 0, "ipopt.max_iter": 150}
    solver = ca.nlpsol(f"{'nonlinear' if nonlinear else 'affine'}_{n}", "ipopt", nlp, options)
    upper = np.r_[np.full(12*(n+1), np.inf), np.full(4*n, TRIM)]
    return solver, upper


def _optimize(state, nominal_states, seed, nonlinear):
    n = len(seed)
    solver, upper = _solver(n, nonlinear)
    params = state if nonlinear else np.r_[state, nominal_states[:-1].ravel(), seed.ravel()]
    start = np.r_[nominal_states.ravel(), seed.ravel()]
    solution = solver(x0=start, p=params, lbx=-upper, ubx=upper, lbg=0, ubg=0)
    if not solver.stats()["success"]:
        raise ArithmeticError(f"Solver failed for N={n}: {solver.stats()['return_status']}")
    z = np.asarray(solution["x"]).ravel()
    increments = z[-4*n:].reshape(n, 4)
    if not np.isfinite(z).all() or np.max(np.abs(increments)) > TRIM + 1e-8:
        raise ArithmeticError(f"Infeasible solution for N={n}")
    return float(solution["f"]), np.clip(increments, -TRIM, TRIM)


def solve(state, previous_controls, elapsed_stages):
    """Compute a full decision from one observation and its recorded warm-start history."""
    x = np.asarray(state, dtype=float).copy()
    if x.shape != (12,) or not np.isfinite(x).all():
        raise ValueError("Expected 12 finite state components")
    x[6:9] = (x[6:9] + np.pi) % (2*np.pi) - np.pi
    if not isinstance(elapsed_stages, int) or elapsed_stages < 0:
        raise ValueError("Expected a nonnegative integer shift")
    nominal_u = np.zeros((HORIZONS[-1], 4))
    if previous_controls is not None:
        history = np.asarray(previous_controls, dtype=float)
        if history.ndim != 2 or history.shape[1] != 4 or not np.isfinite(history).all():
            raise ValueError("Expected finite four-motor history")
        remaining = history[elapsed_stages:elapsed_stages+len(nominal_u)]
        nominal_u[:len(remaining)] = remaining
    nominal_x = rollout(x, nominal_u)
    candidates = []
    for n in HORIZONS:
        score, increments = _optimize(x, nominal_x[:n+1], nominal_u[:n], False)
        candidates.append((score, n, increments))
    _, n, seed = min(candidates, key=lambda row: (row[0], row[1]))
    _, controls = _optimize(x, rollout(x, seed), seed, True)
    states = rollout(x, controls)
    return {"horizon": n, "objective": objective(states, controls),
            "motor_commands": (controls + TRIM).tolist()}
