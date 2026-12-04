"""Dual lower bounds for one common affine SQP subproblem family.

These are NOT lower bounds on the original nonlinear optimal-control problem.
The model, objective and motor boxes must be frozen across candidate horizons.
All validity statements concern real arithmetic; ``guarded`` is a conservative
floating-point heuristic, not a directed-rounding enclosure.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class LocalQuadraticModel:
    """Absolute-state, physical-input affine problem with diagonal costs.

    Dynamics are ``x[k+1] = A[k] @ x[k] + B[k] @ u[k] + d[k]``.
    The horizon-N cost is
    ``price*N + .5*sum((x[k]-goal)**2*q + u[k]**2*r)
      + .5*(x[N]-goal)**2*qf``.
    There are no state constraints and ``umin <= u[k] <= umax``. For rotors,
    u denotes the four physical motor increments about hover, not latent input.
    """

    A: np.ndarray
    B: np.ndarray
    d: np.ndarray
    x0: np.ndarray
    goal: np.ndarray
    q: np.ndarray
    r: np.ndarray
    qf: np.ndarray
    umin: np.ndarray
    umax: np.ndarray
    price: float = .05

    def __post_init__(self):
        # Own immutable arrays: accidental nominal mutation invalidates a
        # certificate, so do not retain writable views into an SQP workspace.
        for field in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax"):
            value = np.array(getattr(self, field), dtype=float, copy=True)
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite local-model field: {field}")
            value.flags.writeable = False
            object.__setattr__(self, field, value)
        if self.A.ndim != 3 or self.A.shape[0] == 0 or self.A.shape[1] != self.A.shape[2]:
            raise ValueError("Expected A with shape (cap, n, n)")
        cap, n, _ = self.A.shape
        if self.B.ndim != 3 or self.B.shape[:2] != (cap, n):
            raise ValueError("Expected B with shape (cap, n, m)")
        m = self.B.shape[2]
        shapes = {"d": (cap, n), "x0": (n,), "goal": (n,), "q": (n,),
                  "qf": (n,), "r": (m,), "umin": (m,), "umax": (m,)}
        if m == 0 or any(getattr(self, key).shape != shape for key, shape in shapes.items()):
            raise ValueError("Inconsistent local-model dimensions")
        if np.any(self.q <= 0) or np.any(self.qf <= 0) or np.any(self.r <= 0):
            raise ValueError("This conjugate implementation requires positive diagonal weights")
        if np.any(self.umin > self.umax):
            raise ValueError("Empty physical input box")
        if not np.isfinite(self.price) or self.price < 0:
            raise ValueError("Expected a finite nonnegative time price")

    @property
    def cap(self):
        return len(self.A)

    @property
    def prefix_endpoint(self):
        """Dominated by both the next running state cost and arrival penalty."""
        return np.minimum(self.q, self.qf)


def _horizon(model, horizon):
    if not isinstance(horizon, (int, np.integer)) or not 1 <= horizon <= model.cap:
        raise ValueError("Horizon outside the frozen common model")
    return int(horizon)


def _witness(model, multipliers):
    witness = np.asarray(multipliers, dtype=float)
    if (witness.ndim != 2 or witness.shape[1] != len(model.q)
            or not 1 <= len(witness) <= model.cap or not np.isfinite(witness).all()):
        raise ValueError("Expected finite dynamics multipliers with shape (h, n)")
    return witness


def rollout(model, controls):
    """Exact affine recurrence; this is deliberately not nonlinear rollout."""
    controls = np.asarray(controls, dtype=float)
    horizon = _horizon(model, len(controls))
    if controls.shape != (horizon, len(model.r)) or not np.isfinite(controls).all():
        raise ValueError("Invalid local-QP controls")
    states = np.empty((horizon + 1, len(model.q)))
    states[0] = model.x0
    for k in range(horizon):
        states[k + 1] = model.A[k] @ states[k] + model.B[k] @ controls[k] + model.d[k]
    return states


def primal_cost(model, states, controls, *, prefix=False):
    """Price a supplied trajectory; caller must separately check feasibility."""
    controls = np.asarray(controls, dtype=float)
    horizon = _horizon(model, len(controls))
    states = np.asarray(states, dtype=float)
    if (states.shape != (horizon + 1, len(model.q))
            or controls.shape != (horizon, len(model.r))
            or not np.isfinite(states).all() or not np.isfinite(controls).all()):
        raise ValueError("Invalid local-QP trajectory")
    error = states - model.goal
    end = model.prefix_endpoint if prefix else model.qf
    return float(model.price * horizon + .5 * (
        np.sum(error[:-1] ** 2 * model.q) + np.sum(controls ** 2 * model.r)
        + np.sum(error[-1] ** 2 * end)))


def adjoint_witness(model, states, *, prefix=False):
    """Propose multipliers without relying on a solver's dual sign convention.

    Uses the residual A*x+B*u+d-x_next. Any finite states give a valid witness;
    primal optimality only determines whether its bound is tight.
    """
    states = np.asarray(states, dtype=float)
    horizon = _horizon(model, len(states) - 1)
    if states.shape != (horizon + 1, len(model.q)) or not np.isfinite(states).all():
        raise ValueError("Invalid state trajectory for the adjoint witness")
    error = states - model.goal
    witness = np.empty((horizon, len(model.q)))
    witness[-1] = (model.prefix_endpoint if prefix else model.qf) * error[-1]
    for k in range(horizon - 1, 0, -1):
        witness[k - 1] = model.q * error[k] + model.A[k].T @ witness[k]
    return witness


def dual_curve(model, multipliers, *, prefix=False):
    """Evaluate every truncated witness in one O(cap*n*n) pass.

    Index h-1 returns the horizon-h dual objective, including its time charge.
    For prefix=True it uses endpoint W=min(Q,Qf), so value[h-1]+(N-h)*price
    also lower-bounds every candidate N>=h. Multiplier truncation or transfer
    needs no dual-feasibility test: all state conjugates are finite and the
    original input box is minimized exactly. Negative values remain valid.
    """
    y = _witness(model, multipliers)
    h = len(y)
    # Stagewise infimum over physical motor boxes.
    control_linear = np.einsum("knm,kn->km", model.B[:h], y)
    minimizing_u = np.clip(-control_linear / model.r, model.umin, model.umax)
    inputs = np.sum(.5 * model.r * minimizing_u ** 2 + control_linear * minimizing_u, axis=1)
    affine = np.sum(y * model.d[:h], axis=1)
    # Fixed x0 contributes its complete state cost and its first constraint.
    initial = .5 * np.sum((model.x0 - model.goal) ** 2 * model.q)
    initial += y[0] @ (model.A[0] @ model.x0)
    # Interior states: inf_x .5||x-g||_Q²+c'x = c'g-.5||c||_{Q^-1}².
    state_linear = np.einsum("knm,kn->km", model.A[1:h], y[1:]) - y[:-1]
    interiors = state_linear @ model.goal - .5 * np.sum(state_linear ** 2 / model.q, axis=1)
    interior_sum = np.r_[0., np.cumsum(interiors)]
    terminal_weight = model.prefix_endpoint if prefix else model.qf
    terminals = -y @ model.goal - .5 * np.sum(y ** 2 / terminal_weight, axis=1)
    values = (initial + np.cumsum(inputs + affine) + interior_sum + terminals
              + model.price * np.arange(1, h + 1))
    # Overflow is unusable, never evidence to exclude a horizon.
    return np.where(np.isfinite(values), values, -np.inf)


def horizon_dual(model, horizon, multipliers):
    horizon = _horizon(model, horizon)
    witness = _witness(model, multipliers)
    if len(witness) < horizon:
        raise ValueError("Witness does not cover this horizon")
    return float(dual_curve(model, witness[:horizon])[-1])


def prefix_dual(model, horizon, multipliers):
    horizon = _horizon(model, horizon)
    witness = _witness(model, multipliers)
    if len(witness) < horizon:
        raise ValueError("Witness does not cover this prefix")
    return float(dual_curve(model, witness[:horizon], prefix=True)[-1])


def trajectory_duals(model, states, horizons, *, prefix=False):
    """Recompute each target's own endpoint adjoint from one proposed trajectory.

    Returns one lower bound per supplied horizon, in the supplied order. The
    target endpoint is Qf (or W for prefix=True), never a simple truncation of
    the source horizon's costates. A seed trajectory may be continued with a
    bounded LQR tail. Neither feasibility nor optimality of the proposed X is
    required for validity: it only proposes arbitrary finite dual witnesses.
    Feasible affine controls and rollout remain necessary for an upper bound.
    """
    targets = [_horizon(model, h) for h in horizons]
    if not targets:
        return np.empty(0)
    states = np.asarray(states, dtype=float)
    if (states.ndim != 2 or states.shape[1] != len(model.q)
            or states.shape[0] < max(targets) + 1 or states.shape[0] > model.cap + 1
            or not np.isfinite(states).all()):
        raise ValueError("Proposed state trajectory does not cover target horizons")
    values = []
    for h in targets:
        witness = adjoint_witness(model, states[:h + 1], prefix=prefix)
        values.append(dual_curve(model, witness, prefix=prefix)[-1])
    return np.asarray(values)


def extend_prefix_floors(model, prefix_values):
    """Maximum of all covered prefix bounds, not their sum (no double count)."""
    values = np.asarray(prefix_values, dtype=float)
    if values.ndim != 1 or not 1 <= len(values) <= model.cap or np.isnan(values).any():
        raise ValueError("Expected one prefix bound per consecutive horizon")
    if np.isposinf(values).any():
        raise ValueError("An infinite prefix bound is not an infeasibility certificate")
    h = np.arange(1, len(values) + 1)
    prefix_floor = np.maximum.accumulate(values - model.price * h)
    result = np.full(model.cap, prefix_floor[-1])
    result[:len(values)] = prefix_floor
    return result + model.price * np.arange(1, model.cap + 1)


def guarded(values, relative_margin=1e-10):
    """Downward empirical guard; this does not certify floating-point error."""
    if not np.isfinite(relative_margin) or relative_margin < 0:
        raise ValueError("Expected a nonnegative numerical margin")
    values = np.asarray(values, dtype=float)
    finite = np.isfinite(values)
    result = np.full(values.shape, -np.inf)
    result[finite] = values[finite] - relative_margin * np.maximum(1., np.abs(values[finite]))
    return result
