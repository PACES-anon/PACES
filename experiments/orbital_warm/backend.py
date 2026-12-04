"""Same-horizon basis reuse on the frozen native orbital LP representation.

The matrix, row/column identities, tolerances and algorithm are unchanged.
passModel is followed by clearSolver and explicit setBasis: retaining a Python
solver object alone is not claimed as a warm start. Full and free-terminal LPs
have separate cache entries. No primal answer or lower bound is cached.

HiGHS documentation: https://ergo-code.github.io/HiGHS/dev/guide/further/#Hot-start
and https://ergo-code.github.io/HiGHS/dev/structures/structs/HighsBasis/.
"""

from collections import Counter
from types import SimpleNamespace

import numpy as np
from scipy.optimize._highspy import _core

from ..orbital_fast.backend import NativeHorizonLP


class BasisBank:
    """One independent bank per search arm, with per-request accounting."""

    def __init__(self, enabled=True):
        self.enabled = enabled
        self.entries = {}
        self.counts = Counter()
        self.events = []

    def begin_request(self):
        self.counts.clear()
        self.events.clear()

    def clear(self):
        self.entries.clear()
        self.begin_request()

    def diagnostics(self):
        keys = (
            "native_lp_calls",
            "solver_runs",
            "simplex_iterations",
            "basis_available",
            "basis_loaded",
            "basis_rejected",
            "cold_fallbacks",
            "basis_saved",
        )
        return {
            "enabled": self.enabled,
            **{key: int(self.counts[key]) for key in keys},
            "retained_bases": len(self.entries),
            "events": list(self.events),
        }


def checked_basis(saved, columns, rows):
    """Validate dimensions and basic-variable count before the native setter."""
    col, row = saved
    statuses = set(_core.HighsBasisStatus.__members__.values())
    if (
        len(col) != columns
        or len(row) != rows
        or any(v not in statuses for v in (*col, *row))
        or sum(v == _core.HighsBasisStatus.kBasic for v in (*col, *row)) != rows
    ):
        raise ValueError("Stored basis has invalid dimensions or basic-variable count")
    basis = _core.HighsBasis()
    basis.col_status, basis.row_status, basis.valid = list(col), list(row), True
    return basis


class WarmHorizonLP(NativeHorizonLP):
    def __init__(self, h, planner, bank, template):
        super().__init__(h, planner, template=template)
        self.bank = bank

    def _execute(self, arrays):
        cost, bounds, lhs, rhs, ptr, indices, data = arrays
        bank = self.bank
        role = "prefix" if np.isneginf(lhs[-self.n :]).all() else "full"
        key = (self.h, role, len(cost), len(rhs))
        lp = _core.HighsLp()
        lp.num_col_, lp.num_row_ = len(cost), len(rhs)
        lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = len(cost), len(rhs)
        lp.a_matrix_.format_ = _core.MatrixFormat.kColwise
        lp.col_cost_, lp.col_lower_, lp.col_upper_ = cost, bounds[:, 0], bounds[:, 1]
        lp.row_lower_, lp.row_upper_ = lhs, rhs
        lp.a_matrix_.start_, lp.a_matrix_.index_, lp.a_matrix_.value_ = (
            ptr,
            indices,
            data,
        )
        self._check(self.solver.passModel(lp), "passModel")
        self._check(self.solver.clearSolver(), "clearSolver")
        bank.counts["native_lp_calls"] += 1
        warm = False
        if bank.enabled and key in bank.entries:
            bank.counts["basis_available"] += 1
            basis = checked_basis(bank.entries[key], len(cost), len(rhs))
            status = self.solver.setBasis(basis)
            warm = status != _core.HighsStatus.kError and self.solver.getBasis().valid
            bank.counts["basis_loaded" if warm else "basis_rejected"] += 1
            if not warm:
                self._check(self.solver.clearSolver(), "rejected basis reset")
        event = {
            "horizon": self.h,
            "role": role,
            "columns": len(cost),
            "rows": len(rhs),
            "basis_loaded": bool(warm),
            "solver_runs": 0,
            "simplex_iterations": 0,
            "cold_fallback": False,
        }

        def optimize():
            status = self.solver.run()
            iterations = max(0, int(self.solver.getInfo().simplex_iteration_count))
            bank.counts["solver_runs"] += 1
            bank.counts["simplex_iterations"] += iterations
            event["solver_runs"] += 1
            event["simplex_iterations"] += iterations
            return status, self.solver.getModelStatus()

        status, model_status = optimize()
        allowed = (_core.HighsModelStatus.kOptimal, _core.HighsModelStatus.kInfeasible)
        if warm and (status == _core.HighsStatus.kError or model_status not in allowed):
            # Changed coefficients can make a formerly valid basis singular.
            # Retry the identical LP from the default start and charge both runs.
            bank.counts["cold_fallbacks"] += 1
            event["cold_fallback"] = True
            bank.entries.pop(key, None)
            self._check(self.solver.clearSolver(), "warm failure reset")
            status, model_status = optimize()
        self._check(status, "run")
        if model_status not in allowed:
            raise RuntimeError(
                f"HiGHS warm horizon {self.h}: {self.solver.modelStatusToString(model_status)}"
            )
        basis = self.solver.getBasis()
        if bank.enabled and basis.valid:
            saved = (tuple(basis.col_status), tuple(basis.row_status))
            checked_basis(saved, len(cost), len(rhs))
            bank.entries[key] = saved
            bank.counts["basis_saved"] += 1
        event["status"] = self.solver.modelStatusToString(model_status)
        bank.events.append(event)
        self.last_result = None
        if model_status == _core.HighsModelStatus.kInfeasible:
            return None
        solution = self.solver.getSolution()
        values = np.asarray(solution.col_value)
        row_duals = np.asarray(solution.row_dual)
        self.last_result = SimpleNamespace(
            x=values,
            fun=self.solver.getObjectiveValue(),
            ineqlin=SimpleNamespace(marginals=row_duals[: self.ineq_rows]),
            eqlin=SimpleNamespace(marginals=row_duals[self.ineq_rows :]),
            col_duals=np.asarray(solution.col_dual),
            native_iterations=event["simplex_iterations"],
        )
        return values[: self.ui].reshape(self.h + 1, self.n), values[
            self.ui : self.ui + self.h * self.m
        ].reshape(self.h, self.m)
