"""Full horizon scan for the torque-driven PiPER-L transfer (SI units)."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_factor, cho_solve, expm, solve_triangular
from scipy.optimize import Bounds, LinearConstraint, minimize, nnls


HORIZONS = tuple(range(4, 13))
# Running terms are integrated over seconds; terminal terms apply once per plan.
POSITION_WEIGHT, VELOCITY_WEIGHT, TORQUE_WEIGHT = 80.0, 0.45, 0.003
TERMINAL_POSITION_WEIGHT, TERMINAL_VELOCITY_WEIGHT = 10.0, 0.06
TIME_PRICE = 0.02
PRIMAL_TOL = 1e-9
STATIONARITY_TOL = 1e-7
JOINTS = 6


@dataclass(frozen=True)
class Candidate:
    horizon: int
    objective: float
    status: str
    backend: str


@dataclass(frozen=True)
class Plan:
    horizon: int
    objective: float
    commands: np.ndarray
    candidates: tuple[Candidate, ...]


def _array(value, shape, name):
    value = np.asarray(value, dtype=float)
    if value.shape != shape or not np.isfinite(value).all():
        raise ValueError(f"{name} must be a finite array of shape {shape}")
    return value


def frozen_dynamics(mass, damping, dt):
    """Exact ZOH of M dv/dt = (torque - bias) - D v, with M, D, bias frozen."""
    n = JOINTS
    aug = np.zeros((3*n, 3*n))
    aug[:n, n:2*n] = np.eye(n)
    factor = cho_factor(mass, lower=True)
    aug[n:2*n, n:2*n] = -cho_solve(factor, np.diag(damping))
    aug[n:2*n, 2*n:] = cho_solve(factor, np.eye(n))
    discrete = expm(dt * aug)
    return discrete[:2*n, :2*n], discrete[:2*n, 2*n:]


def _prediction(x0, a, b, cap):
    """x[k] = baseline[k] + sensitivity[k] @ vec(torque[:k] - bias)."""
    nx, nu = b.shape
    baseline = np.empty((cap+1, nx))
    sensitivity = np.zeros((cap+1, nx, cap*nu))
    baseline[0] = x0
    for k in range(cap):
        baseline[k+1] = a @ baseline[k]
        sensitivity[k+1, :, :k*nu] = a @ sensitivity[k, :, :k*nu]
        sensitivity[k+1, :, k*nu:(k+1)*nu] = b
    return baseline, sensitivity


def candidate_objective(states, commands, bias, reference, dt):
    """Score a predicted trajectory; every horizon has the same terminal goal."""
    n = len(commands)
    error = states[:-1] - reference[:n]
    end = states[-1] - reference[-1]
    running = (POSITION_WEIGHT * np.sum(error[:, :JOINTS]**2)
               + VELOCITY_WEIGHT * np.sum(error[:, JOINTS:]**2)
               + TORQUE_WEIGHT * np.sum((commands - bias)**2))
    terminal = (TERMINAL_POSITION_WEIGHT * (end[:JOINTS] @ end[:JOINTS])
                + TERMINAL_VELOCITY_WEIGHT * (end[JOINTS:] @ end[JOINTS:]))
    return float(dt * (TIME_PRICE * n + running) + terminal)


def _constrained_minimum(hessian, linear, free, umin, umax, state_map, xmin, xmax):
    """Solve the identical QP on active bounds and verify first-order optimality."""
    def gradient(u):
        return hessian @ u + linear

    result = minimize(lambda u: 0.5 * (u @ (hessian @ u)) + linear @ u,
                      np.clip(free, umin, umax), jac=gradient, method="SLSQP",
                      bounds=Bounds(umin, umax),
                      constraints=LinearConstraint(state_map, xmin, xmax),
                      options={"maxiter": 300, "ftol": 1e-13})
    if not result.success:
        raise RuntimeError(f"Unresolved constrained candidate: {result.message}")
    identity = np.eye(len(free))
    inequalities = np.vstack([identity, -identity, state_map, -state_map])
    upper = np.concatenate([umax, -umin, xmax, -xmin])

    # SLSQP identifies the active face, but can stop on its objective-change
    # criterion before its tangential gradient is sufficiently small.
    slack = upper - inequalities @ result.x
    if np.min(slack) < -PRIMAL_TOL:
        raise RuntimeError("Candidate violates a joint or torque bound")
    active = slack <= PRIMAL_TOL
    u = free
    if np.any(active):
        # Project the free minimizer onto the face in the Hessian metric.
        # Least squares also handles linearly dependent active constraints.
        lower = cholesky(hessian, lower=True)
        face = inequalities[active]
        whitened = solve_triangular(lower, face.T, lower=True).T
        correction = np.linalg.lstsq(whitened, upper[active] - face @ free, rcond=None)[0]
        u = free + solve_triangular(lower.T, correction, lower=False)
    if np.any(u < umin - PRIMAL_TOL) or np.any(u > umax + PRIMAL_TOL):
        raise RuntimeError("Unresolved constrained candidate after face refinement")
    u = np.clip(u, umin, umax)
    slack = upper - inequalities @ u
    if np.min(slack) < -PRIMAL_TOL:
        raise RuntimeError("Candidate violates a joint or torque bound after refinement")
    normals = inequalities[slack <= PRIMAL_TOL]
    grad = gradient(u)
    projected = grad
    if len(normals):
        multiplier, _ = nnls(normals.T, -grad)
        projected = grad + normals.T @ multiplier
    if np.linalg.norm(projected, ord=np.inf) > STATIONARITY_TOL:
        raise RuntimeError("Unresolved constrained candidate stationarity")
    return u


def _solve_horizon(n, base, sensitivity, reference, bias, joint_limits, torque_limits, dt):
    nu = n*JOINTS
    state_map = sensitivity[:n+1, :, :nu].reshape(-1, nu)
    # For this horizon replace only the last stage target and weights.
    target = np.vstack([reference[:n], reference[-1]])
    error = (base[:n+1] - target).ravel()
    running = dt * np.repeat((POSITION_WEIGHT, VELOCITY_WEIGHT), JOINTS)
    terminal = np.repeat((TERMINAL_POSITION_WEIGHT, TERMINAL_VELOCITY_WEIGHT), JOINTS)
    weights = np.r_[np.tile(running, n), terminal]
    weighted = weights[:, None] * state_map
    hessian = state_map.T @ weighted
    hessian.flat[::nu+1] += dt*TORQUE_WEIGHT
    linear = weighted.T @ error
    free = cho_solve(cho_factor(hessian, lower=True), -linear)

    qmap = sensitivity[1:n+1, :JOINTS, :nu].reshape(nu, nu)
    xmin = (joint_limits[:, 0] - base[1:n+1, :JOINTS]).ravel()
    xmax = (joint_limits[:, 1] - base[1:n+1, :JOINTS]).ravel()
    umin = np.tile(torque_limits[:, 0] - bias, n)
    umax = np.tile(torque_limits[:, 1] - bias, n)
    predicted_shift = qmap @ free
    if (np.all(free >= umin) and np.all(free <= umax)
            and np.all(predicted_shift >= xmin) and np.all(predicted_shift <= xmax)):
        u, backend = free, "cholesky"
    else:
        u = _constrained_minimum(hessian, linear, free, umin, umax, qmap, xmin, xmax)
        backend = "slsqp"
    commands = bias + u.reshape(n, JOINTS)
    states = base[:n+1] + (state_map @ u).reshape(n+1, 2*JOINTS)
    score = candidate_objective(states, commands, bias, reference, dt)
    if not np.isfinite(score) or not np.isfinite(commands).all():
        raise RuntimeError(f"Nonfinite candidate at horizon {n}")
    return Candidate(n, score, "optimal", backend), commands


def scan(q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits, torque_limits, *,
         dt, horizons=HORIZONS):
    """Enumerate every candidate in increasing N; any unresolved solve aborts the scan."""
    horizons = tuple(horizons)
    if (not horizons or any(not isinstance(h, (int, np.integer)) or h < 1 for h in horizons)
            or any(b <= a for a, b in zip(horizons, horizons[1:]))):
        raise ValueError("Horizons must be strictly increasing positive integers")
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be positive and finite")
    q, dq, bias, damping = [_array(v, (JOINTS,), name) for v, name in
                            ((q, "q"), (dq, "dq"), (bias, "bias"), (damping, "damping"))]
    mass = _array(mass, (JOINTS, JOINTS), "mass")
    if not np.allclose(mass, mass.T, rtol=0, atol=1e-12) or np.any(damping < 0):
        raise ValueError("Expected a symmetric mass matrix and nonnegative damping")
    joint_limits = _array(joint_limits, (JOINTS, 2), "joint_limits")
    torque_limits = _array(torque_limits, (JOINTS, 2), "torque_limits")
    if np.any(joint_limits[:, 1] <= joint_limits[:, 0]) or np.any(torque_limits[:, 1] <= torque_limits[:, 0]):
        raise ValueError("Each upper limit must exceed its lower limit")
    shape = (horizons[-1]+1, JOINTS)
    reference = np.column_stack([_array(q_ref, shape, "q_ref"), _array(dq_ref, shape, "dq_ref")])
    a, b = frozen_dynamics(mass, damping, dt)
    base, sensitivity = _prediction(np.r_[q, dq], a, b, horizons[-1])
    candidates = []
    best = None
    best_commands = None
    for n in horizons:
        candidate, commands = _solve_horizon(n, base, sensitivity, reference, bias,
                                             joint_limits, torque_limits, dt)
        candidates.append(candidate)
        if best is None or candidate.objective < best.objective:
            best, best_commands = candidate, commands
    return Plan(best.horizon, best.objective, best_commands, tuple(candidates))
