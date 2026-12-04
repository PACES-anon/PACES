"""Direct access to the *same* HiGHS engine bundled with pinned SciPy.

The fixed-horizon LP uses the original row/column ordering and tolerances.
Only CSC assembly and Python validation overhead are removed.  No solution or
basis is retained between calls: passModel starts each candidate from the same
backend state.  The native binding is private, hence SciPy 1.17.1 is pinned in
the reproduction environment; unsupported engine versions fail explicitly.

Sources: scipy/optimize/_linprog_highs.py and _highspy/_highs_wrapper.py,
SciPy v1.17.1; HiGHS Python API, https://ergo-code.github.io/HiGHS/.
"""

from types import SimpleNamespace

import numpy as np
from scipy.optimize._highspy import _core
from scipy.sparse import csc_matrix, vstack

from ..atcs_orbital.planner import HorizonLP


class NativeHorizonLP(HorizonLP):
    """Reuse immutable sparse structure; never reuse an answer or simplex basis."""

    def __init__(self, h, planner, facets=4, template=None):
        if template is None:
            super().__init__(h, planner)
        else:
            if (
                not isinstance(template, HorizonLP)
                or template.h != h
                or (template.n, template.m) != planner.B.shape
            ):
                raise ValueError("Native workspace needs the matching horizon template")
            # These are immutable model arrays. Request-time bounds and matrix
            # values are copied by arrays(); the canonical workspace is unchanged.
            for key in (
                "h",
                "n",
                "m",
                "ui",
                "size",
                "c",
                "ae",
                "au",
                "bounds",
                "empty",
            ):
                setattr(self, key, getattr(template, key))
        self.facets = facets
        self.terminal = True
        self.planner = planner
        self.au_rows = self.au.shape[0]
        nc = facets * (h - 1)
        jj, nn, ff = np.meshgrid(
            np.arange(1, h), np.arange(self.n), np.arange(facets), indexing="ij"
        )
        cr = ((jj - 1) * facets + ff).ravel()
        cc = (jj * self.n + nn).ravel()
        cone = csc_matrix((np.ones(len(cr)), (cr, cc)), shape=(nc, self.size))
        matrix = vstack((self.au, cone, self.ae), format="csc")
        self.matrix = matrix
        self.ineq_rows = self.au_rows + nc
        self.moving_indices = np.flatnonzero(
            (matrix.indices >= self.au_rows) & (matrix.indices < self.ineq_rows)
        )
        self.base_lhs = np.r_[np.full(self.ineq_rows, -np.inf), np.zeros(self.ui)]
        self.base_rhs = np.zeros(matrix.shape[0])
        self.last_result = None
        self.solver = _core._Highs()
        if self.solver.version() != "1.12.0":
            raise RuntimeError(
                "Native orbital backend requires the HiGHS 1.12.0 engine bundled with SciPy 1.17.1"
            )
        options = self.solver.getOptions()
        options.output_flag = False
        options.log_to_console = False
        options.presolve = "on"
        options.threads = 1
        options.parallel = "off"
        options.simplex_strategy = 1
        options.primal_feasibility_tolerance = 1e-9
        options.dual_feasibility_tolerance = 1e-9
        self._check(self.solver.passOptions(options), "options")

    @staticmethod
    def _check(status, operation):
        if status == _core.HighsStatus.kError:
            raise RuntimeError(f"HiGHS {operation} failed")

    def arrays(self, x, reference, cone_matrix, cone_rhs, facets, gens):
        if facets != self.facets:
            raise ValueError("Unexpected number of moving-cone facets")
        h, n, m = self.h, self.n, self.m
        bounds = self.bounds.copy()
        bounds[:n] = x[:, None]
        rhs = self.base_rhs.copy()
        nx, _nu = n * h, m * h
        rhs[:nx] = reference[1 : h + 1].ravel()
        rhs[nx : 2 * nx] = -rhs[:nx]
        rhs[self.au_rows : self.ineq_rows] = cone_rhs[1:h].ravel()
        if self.terminal:
            rhs[-n:] = reference[h]
        lhs = self.base_lhs.copy()
        lhs[self.ineq_rows :] = rhs[self.ineq_rows :]
        data = self.matrix.data.copy()
        # Original _cone CSC stores every coefficient, including numerical zeros,
        # in (stage, state-coordinate, facet) order. No dynamic sparse stack needed.
        moving = cone_matrix.data[: len(self.moving_indices)]
        if len(moving) != len(self.moving_indices):
            raise ValueError("Cone sparse layout differs from fixed benchmark contract")
        data[self.moving_indices] = moving
        indptr, indices, cost = self.matrix.indptr, self.matrix.indices, self.c
        g = gens.shape[1]
        if g and not self.terminal:
            raise ValueError("Free-endpoint prefix cannot use terminal generators")
        if g:
            gi, gj = np.nonzero(gens.T)
            order = np.lexsort((gj, gi))
            gi, gj = gi[order], gj[order]
            gd = -gens[gj, gi]
            counts = np.bincount(gi, minlength=g)
            indptr = np.r_[indptr, indptr[-1] + np.cumsum(counts)].astype(np.int32)
            indices = np.r_[indices, self.ineq_rows + n * h + gj].astype(np.int32)
            data = np.r_[data, gd]
            cost = np.r_[cost, np.zeros(g)]
            bounds = np.vstack((bounds, np.tile((-1.0, 1.0), (g, 1))))
        return cost, bounds, lhs, rhs, indptr, indices, data

    def solve(self, x, reference, cone_matrix, cone_rhs, facets, gens):
        arrays = self.arrays(x, reference, cone_matrix, cone_rhs, facets, gens)
        return self._execute(arrays)

    def solve_prefix(self, x, reference, cone_matrix, cone_rhs, facets):
        """Free terminal state; final equality rows remain as unbounded rows.

        Keeping those rows preserves all marginal indices. Their duals vanish.
        The call is a distinct auxiliary solve and must be counted and timed.
        """
        arrays = self.arrays(
            x, reference, cone_matrix, cone_rhs, facets, np.empty((self.n, 0))
        )
        arrays[2][-self.n :] = -np.inf
        arrays[3][-self.n :] = np.inf
        return self._execute(arrays)

    def _execute(self, arrays):
        cost, bounds, lhs, rhs, ptr, indices, data = arrays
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
        self._check(self.solver.run(), "run")
        status = self.solver.getModelStatus()
        self.last_result = None
        if status == _core.HighsModelStatus.kInfeasible:
            return None
        if status != _core.HighsModelStatus.kOptimal:
            raise RuntimeError(
                f"HiGHS horizon {self.h}: {self.solver.modelStatusToString(status)}"
            )
        solution = self.solver.getSolution()
        values = np.asarray(solution.col_value)
        row_duals = np.asarray(solution.row_dual)
        self.last_result = SimpleNamespace(
            x=values,
            fun=self.solver.getObjectiveValue(),
            ineqlin=SimpleNamespace(marginals=row_duals[: self.ineq_rows]),
            eqlin=SimpleNamespace(marginals=row_duals[self.ineq_rows :]),
            col_duals=np.asarray(solution.col_dual),
            native_iterations=self.solver.getInfo().simplex_iteration_count,
        )
        return values[: self.ui].reshape(self.h + 1, self.n), values[
            self.ui : self.ui + self.h * self.m
        ].reshape(self.h, self.m)


def replace_backend(planner):
    """Replace fixed-horizon workspaces without changing any horizon decisions."""
    planner.problems = [
        NativeHorizonLP(h, planner, template=template)
        for h, template in enumerate(planner.problems, 1)
    ]
    return planner
