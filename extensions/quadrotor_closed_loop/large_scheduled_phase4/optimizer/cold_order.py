"""Order the first canonical solve by hover-equilibrium LQR costs.

Only constant plant Jacobians and objective weights enter preparation. The
first state's quadratic scores never enter a bound, credit, or exclusion.
"""
import numpy as np


def prepare(controller):
    case = getattr(getattr(controller, "native", None), "case", None)
    bounder = getattr(controller, "bounder", None)
    if case is None or bounder is None:
        return
    bounder.opi_hover_order = None
    horizons = tuple(controller.horizons)
    if (not horizons or not all(isinstance(h, int) and h >= 1 for h in horizons)
            or any(not hasattr(case, k) for k in ("A", "B", "q", "r", "qf"))):
        return
    a, b, q, r, terminal = (np.asarray(getattr(case, k), dtype=np.float64)
                            for k in ("A", "B", "q", "r", "qf"))
    if (q.ndim != 1 or r.ndim != 1 or a.shape != (len(q), len(q))
            or b.shape != (len(q), len(r)) or terminal.shape != q.shape):
        return
    solution = np.diag(terminal)
    state_cost, input_cost = np.diag(q), np.diag(r)
    tables = []
    try:
        for length in range(1, max(horizons)+1):
            left, right = a.T @ solution, b.T @ solution
            gain = np.linalg.solve(input_cost + right @ b, right @ a)
            solution = state_cost + left @ a - (left @ b) @ gain
            if length in horizons:
                tables.append(solution)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError):
        return
    tables = np.asarray(tables)
    if tuple(sorted(set(horizons))) == horizons and np.isfinite(tables).all():
        tables.flags.writeable = False
        bounder.opi_hover_order = horizons, tables
        controller.metadata["cold_order_hint"] = "hover-equilibrium LQR; ordering only"


def scores(bounder, model, horizons):
    prepared = getattr(bounder, "opi_hover_order", None)
    if prepared is None or prepared[0] != horizons:
        return None
    error = model.x0-model.goal
    matrices = prepared[1]
    if error.shape != (matrices.shape[-1],):
        return None
    values = 0.5*((error @ matrices) @ error) + model.price*np.asarray(horizons)
    if not np.isfinite(values).all():
        return None
    return {h:float(v) for h, v in zip(horizons, values)}


ANCHOR = """    next_horizon = fallback_horizon
    if frontloaded_cold:
"""
REPLACEMENT = """    next_horizon = fallback_horizon
    if frontloaded_cold:
        from optimizer import cold_order
        hint = cold_order.scores(bounder, model, horizons)
        if hint is not None:
            frontloaded_cold = False
            next_horizon = min(horizons, key=lambda k:(hint[k],k))
            cold_ordering.update(applied=False, first_horizon=next_horizon,
                selection="hover_equilibrium_lqr_order_only",
                equilibrium_hint_scores=hint, canonical_solves_before_bootstrap=None)
    if frontloaded_cold:
"""


def specialize(source):
    if source.count(ANCHOR) != 1:
        raise ValueError("Unrecognized cold-order search insertion point")
    return source.replace(ANCHOR, REPLACEMENT)
