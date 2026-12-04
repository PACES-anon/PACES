"""Dual certificates from a free-endpoint, cone-constrained orbital prefix.

A prefix has the shared input boxes and dynamics, state costs at 0..h, and
moving state cones at 1..h-1.  Every longer feasible arrival contains this
prefix.  The returned lower bound is recomputed from dual multipliers, rather
than treating an approximate primal objective as a certified lower bound.

The inequalities are valid in real arithmetic.  Interior dual scaling and a
value guard are numerical safeguards, not interval-arithmetic certification.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from scipy.optimize import OptimizeWarning, linprog
from scipy.sparse import csc_matrix, hstack, vstack


@dataclass(frozen=True)
class PrefixBound:
    horizon: int
    prefix_cost_lower: float
    objective_lower: float
    dual_scale: float
    max_dual_ratio: float
    primal_objective: float | None
    solved_lps: int = 1
    usable: bool = True
    reason: str | None = None

    def lower_for(self, horizon):
        if horizon < self.horizon:
            raise ValueError("A prefix certificate cannot certify an earlier arrival")
        return float(horizon + self.prefix_cost_lower)


def input_box_infimum(coefficients, weights, boxes):
    """Exact infimum of r|u|+c u on each finite interval, summed by stage."""
    lower, upper = boxes[..., 0], boxes[..., 1]
    zero = np.clip(0.0, lower, upper)
    return np.minimum.reduce(
        [weights * abs(v) + coefficients * v for v in (lower, upper, zero)]
    ).sum(axis=1)


def evaluate_prefix_dual(
    planner,
    h,
    x,
    reference,
    cone_matrix,
    tightened_rhs,
    facets,
    dynamics_marginals,
    cone_marginals,
    primal_value=None,
):
    """Evaluate a weak-duality lower bound with explicit l1 conjugate checks.

    SciPy/HiGHS row marginals use the opposite sign to the residual multipliers
    in f + y^T(z_next-Az-Bu) + mu^T(Cz-b).  Nonnegative cone multipliers and
    |alpha_j|<=q make every unbounded-state infimum finite.  Input boxes are
    minimized exactly, so their dual residuals do not require clipping.
    """
    n = len(planner.q)
    y = -np.asarray(dynamics_marginals, dtype=float).reshape(-1)[: h * n].reshape(h, n)
    mu = np.maximum(-np.asarray(cone_marginals, dtype=float), 0.0).reshape(-1)
    if (
        len(mu) != (h - 1) * facets
        or not np.isfinite(y).all()
        or not np.isfinite(mu).all()
    ):
        raise ValueError("Invalid prefix dual dimensions or nonfinite multipliers")
    cone = cone_matrix[: (h - 1) * facets, : (h + 1) * n]
    alpha = y.copy()
    if h > 1:
        alpha[:-1] -= y[1:] @ planner.A
        alpha[:-1] += np.asarray(cone.T @ mu).reshape(h + 1, n)[1:h]
    # The terminal state is free: alpha_h=y_h must also be within the l1 box.
    ratio = float(np.max(abs(alpha) / planner.q, initial=0.0))
    scale = min(1.0, 1.0 / ratio) if ratio > 0 else 1.0
    scale *= 1.0 - 1e-10
    y, mu, alpha = y * scale, mu * scale, alpha * scale
    repaired_ratio = float(np.max(abs(alpha) / planner.q, initial=0.0))
    if repaired_ratio > 1.0 or not np.isfinite(repaired_ratio):
        raise RuntimeError("Failed to form a finite free-prefix state dual")
    control = input_box_infimum(-y @ planner.B, planner.r, planner.input_boxes[:h])
    initial = float(abs(x - reference[0]) @ planner.q)
    cost = (
        initial
        - float(y[0] @ planner.A @ x)
        + float(np.sum(alpha * reference[1 : h + 1]))
        - float(mu @ tightened_rhs[1:h].reshape(-1))
        + float(np.sum(control))
    )
    # Round downward at a scale reflecting the summed terms, not only the result.
    magnitude = (
        1.0
        + abs(initial)
        + abs(float(y[0] @ planner.A @ x))
        + float(np.sum(abs(alpha * reference[1 : h + 1])))
        + float(np.sum(abs(mu * tightened_rhs[1:h].reshape(-1))))
        + float(np.sum(abs(control)))
    )
    cost -= 1e-10 * magnitude
    return PrefixBound(
        h,
        cost,
        h + cost,
        scale,
        repaired_ratio,
        None if primal_value is None else float(primal_value + initial + h),
    )


class PrefixCertificates:
    """One optional auxiliary LP, sharing fixed-horizon workspaces and engine.

    Construction performs no solves.  Callers count ``solved_lps`` separately
    from candidate solves and include this method inside the request timer.
    No answer or observed-state certificate is cached across requests.
    """

    def __init__(self, planner):
        self.planner = planner

    def evaluate(self, h, x, reference, cone_matrix, tightened_rhs, facets):
        p = self.planner
        h = int(h)
        if not 1 <= h <= p.cap:
            raise ValueError("Prefix horizon outside allocated preview")
        x = np.asarray(x, dtype=float)
        reference = np.asarray(reference, dtype=float)
        lp = p.problems[h - 1]
        if lp.empty:
            return PrefixBound(
                h,
                0.0,
                float(h),
                0.0,
                0.0,
                None,
                0,
                False,
                "empty tightened input box; no dual ray evaluated",
            )
        if hasattr(lp, "solve_prefix"):
            solution = lp.solve_prefix(x, reference, cone_matrix, tightened_rhs, facets)
            if solution is None:
                return PrefixBound(
                    h,
                    0.0,
                    float(h),
                    0.0,
                    0.0,
                    None,
                    1,
                    False,
                    "prefix infeasible; no dual ray evaluated",
                )
            answer = lp.last_result
        else:
            bounds = lp.bounds.copy()
            bounds[: lp.n] = x[:, None]
            rr = reference[1 : h + 1].reshape(-1)
            bu = np.r_[rr, -rr, np.zeros(2 * h * lp.m)]
            au = lp.au
            if h > 1:
                cone = cone_matrix[: (h - 1) * facets, : lp.ui]
                cone = hstack(
                    (cone, csc_matrix((cone.shape[0], lp.size - lp.ui))), format="csc"
                )
                au = vstack((au, cone), format="csc")
                bu = np.r_[bu, tightened_rhs[1:h].reshape(-1)]
            with warnings.catch_warnings():
                warnings.filterwarnings(
                    "ignore",
                    category=OptimizeWarning,
                    message=r"Unrecognized options detected: .*threads.*parallel.*",
                )
                answer = linprog(
                    lp.c,
                    A_ub=au,
                    b_ub=bu,
                    A_eq=lp.ae[: -lp.n],
                    b_eq=np.zeros(h * lp.n),
                    bounds=bounds,
                    method="highs",
                    options={
                        "threads": 1,
                        "parallel": False,
                        "primal_feasibility_tolerance": 1e-9,
                        "dual_feasibility_tolerance": 1e-9,
                    },
                )
            if answer.status == 2:
                return PrefixBound(
                    h,
                    0.0,
                    float(h),
                    0.0,
                    0.0,
                    None,
                    1,
                    False,
                    "prefix infeasible; no dual ray evaluated",
                )
            if not answer.success:
                raise RuntimeError(f"Prefix HiGHS failure at {h}: {answer.message}")
        return evaluate_prefix_dual(
            p,
            h,
            x,
            reference,
            cone_matrix,
            tightened_rhs,
            facets,
            answer.eqlin.marginals,
            answer.ineqlin.marginals[lp.au.shape[0] :],
            answer.fun,
        )
