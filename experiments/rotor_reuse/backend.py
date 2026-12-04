"""Reuse fixed-horizon Clarabel solvers between motor-limited hover observations."""
from threading import Lock

import clarabel
import numpy as np
from scipy import sparse

from experiments.multistep_reach.common import HorizonQPs


def recover(case, t, controls):
    """Apply the reference shrink, physical rollout and original objective."""
    controls = np.array(controls, dtype=float, copy=True)
    controls *= 1.0 - 1e-8
    states = np.empty((t + 1, len(case.x0)))
    states[0] = case.x0
    for k, control in enumerate(controls):
        states[k + 1] = case.A @ states[k] + case.B @ control
    violation = max(0.0, np.max(case.xmin - states[1:]), np.max(states[1:] - case.xmax),
                    np.max(case.umin - controls), np.max(controls - case.umax))
    if violation > 0. or not np.isfinite(controls).all() or not np.isfinite(states).all():
        raise ArithmeticError(f"{case.name}, horizon {t}: invalid trajectory, violation {violation}")
    cost = .5 * (np.square(states[:-1]).sum(axis=0) @ case.q
                 + np.square(controls).sum(axis=0) @ case.r
                 + np.square(states[-1]) @ case.qf) + case.price * t
    if not np.isfinite(cost):
        raise ArithmeticError("nonfinite candidate")
    return float(cost), controls, states, float(violation)


def solve_updated(solver, lock, case, t, **data):
    # update() and solve() consume a shared mutable numerical workspace.
    with lock:
        solver.update(**data)
        solution = solver.solve()
        if str(solution.status) not in {"Solved", "AlmostSolved"}:
            raise RuntimeError(f"{case.name}, horizon {t}: {solution.status}")
        return np.asarray(solution.x)


class PersistentHorizonQPs:
    """Fixed-model solver bank with one right-hand-side update per candidate."""

    def __init__(self, case):
        templates = HorizonQPs(case)
        self.solvers = {}
        self.rhs = {}
        self.locks = {}
        for t, (p, q, matrix, b, cones) in templates.tables.items():
            solver = clarabel.DefaultSolver(p, q, matrix, b, cones, templates.options)
            if not solver.is_data_update_allowed():
                raise ValueError(f"Clarabel cannot update horizon {t} for this model")
            self.solvers[t] = solver
            self.rhs[t] = b
            self.locks[t] = Lock()

    def solve(self, case, t, first_state):
        n, m = case.B.shape
        rhs = self.rhs[t].copy()
        rhs[:n] = first_state
        vector = solve_updated(self.solvers[t], self.locks[t], case, t, b=rhs)
        controls = vector[n*t:].reshape(t, m)
        return recover(case, t, controls)


def block_operators(case, length):
    """Eliminate internal states on a shooting interval of up to four steps.

    Each row block maps [initial state, local controls] to a running state.
    The endpoint row supplies the equality to the next retained knot.
    """
    n, m = case.B.shape
    width = n + length * m
    rows = np.zeros((length + 1, n, width))
    rows[0, :, :n] = np.eye(n)
    for j in range(length):
        rows[j + 1] = case.A @ rows[j]
        start = n + j * m
        rows[j + 1, :, start:start + m] += case.B
    running = rows[:-1].reshape(length * n, width)
    hessian = running.T @ (np.tile(case.q, length)[:, None] * running)
    hessian[n:, n:] += np.diag(np.tile(case.r, length))
    # The reference equality for x1 receives A @ x0 as a separate RHS.
    # At j>=1, its contribution to xj is A^(j-1) @ first_state.
    interior_inputs = rows[1:-1, :, n:].reshape((length - 1)*n, length*m)
    first_state_maps = rows[:length - 1, :, :n].reshape((length - 1)*n, n)
    linear_map = interior_inputs.T @ (np.tile(case.q, length - 1)[:, None] * first_state_maps)
    return hessian, rows[-1], linear_map, rows[length - 1, :, :n]


def add_block(entries, rows, columns, values):
    i, j = np.nonzero(values)
    entries.append((rows[i], columns[j], values[i, j]))


def sparse_blocks(entries, shape):
    i, j, values = map(np.concatenate, zip(*entries))
    return sparse.csc_matrix((values, (i, j)), shape=shape)


class CondensedHorizonQPs:
    """Retain every fourth shooting state and every motor box, then reuse each solver."""

    block_length = 4

    def __init__(self, case):
        if not (np.all(np.isneginf(case.xmin)) and np.all(np.isposinf(case.xmax))):
            raise ValueError("This rotor backend requires unbounded internal states")
        n, m = case.B.shape
        if not np.isfinite(case.umin).all() or not np.isfinite(case.umax).all():
            raise ValueError("This rotor backend requires finite motor limits")
        self.solvers = {}
        self.locks = {}
        self.layouts = {}
        operators = {k: block_operators(case, k) for k in range(1, self.block_length + 1)}
        options = clarabel.DefaultSettings()
        options.verbose = False
        options.max_threads = 1
        options.tol_gap_abs = options.tol_gap_rel = options.tol_feas = 1e-10
        for t in range(case.first, case.cap + 1):
            starts = range(0, t, self.block_length)
            knots = n * len(starts)
            total = knots + t * m
            costs, constraints = [], []
            for j, start in enumerate(starts):
                length = min(t - start, self.block_length)
                hessian, endpoint, _, _ = operators[length]
                controls = np.arange(knots + start*m, knots + (start + length)*m)
                knot = np.arange(j*n, (j + 1)*n)
                add_block(constraints, knot, knot, np.eye(n))
                if j == 0:
                    add_block(costs, controls, controls, hessian[n:, n:])
                    add_block(constraints, knot, controls, -endpoint[:, n:])
                else:
                    local = np.r_[knot - n, controls]
                    add_block(costs, local, local, hessian)
                    add_block(constraints, knot, local, -endpoint)
            terminal = np.arange(knots - n, knots)
            add_block(costs, terminal, terminal, np.diag(case.qf))
            p = sparse.triu(sparse_blocks(costs, (total, total)), format="csc")
            eq = sparse_blocks(constraints, (knots, total))
            select = sparse.hstack((sparse.csc_matrix((t*m, knots)), sparse.eye(t*m)), format="csc")
            matrix = sparse.vstack((eq, select, -select), format="csc")
            rhs = np.r_[np.zeros(knots), np.tile(case.umax, t), np.tile(-case.umin, t)]
            linear = np.zeros(total)
            cones = [clarabel.ZeroConeT(knots), clarabel.NonnegativeConeT(2*t*m)]
            solver = clarabel.DefaultSolver(p, linear, matrix, rhs, cones, options)
            if not solver.is_data_update_allowed():
                raise ValueError(f"Clarabel cannot update condensed horizon {t}")
            _, _, first_linear, first_endpoint = operators[min(t, self.block_length)]
            self.layouts[t] = (rhs, linear, knots, first_linear, first_endpoint)
            self.solvers[t] = solver
            self.locks[t] = Lock()

    def solve(self, case, t, first_state):
        rhs0, linear0, knots, cross, transition = self.layouts[t]
        rhs = rhs0.copy()
        linear = linear0.copy()
        # x0 is observed, so the first block's state-control cross term is linear.
        # Its purely state-dependent cost is restored by the physical rollout.
        linear[knots:knots + len(cross)] = cross @ first_state
        rhs[:len(case.x0)] = transition @ first_state
        vector = solve_updated(self.solvers[t], self.locks[t], case, t, q=linear, b=rhs)
        controls = vector[knots:].reshape(t, case.B.shape[1])
        return recover(case, t, controls)
