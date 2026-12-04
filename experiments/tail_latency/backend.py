"""Prepared acados I/O with the frozen refinement algorithm and diagnostics.

Only immutable dimensions and ctypes dispatch are prepared. Every requested
reset, nonlinear rollout, native solve and residual recomputation is retained.
No numerical result, derivative, residual, warm start or witness is cached.
The same adapter wraps the exact solver and its existing GN fallback.
"""
import ctypes as ct

import numpy as np

from experiments.refinement_frontier.backend import Refiner as ReferenceRefiner


IO_MODES = ("reference", "prepared")
DP = ct.POINTER(ct.c_double)


def _pointer(array):
    return ct.cast(array.ctypes.data, DP)


class PreparedIO:
    """Pinned-acados adapter retaining ordinary output ownership semantics.

    The source revision is checked by ReferenceRefiner before construction.
    Unsupported fields still use the original interface. This object is serial
    like the wrapped solver and is never shared across controller instances.
    """

    def __init__(self, solver, horizon):
        self._solver = solver
        self._lib = solver._AcadosOcpSolver__acados_lib
        self._dimensions = {"x":(int(horizon)+1)*12, "u":int(horizon)*4}
        for field, expected in self._dimensions.items():
            actual = self._lib.ocp_nlp_dims_get_total_from_attr(
                solver.nlp_config, solver.nlp_dims, solver.nlp_out, field.encode())
            if actual != expected:
                raise ValueError(f"Unexpected prepared {field} dimension: {actual} != {expected}")
        for field in (b"lbx", b"ubx"):
            shape = np.zeros(2, dtype=np.intc)
            self._lib.ocp_nlp_constraint_dims_get_from_attr(
                solver.nlp_config, solver.nlp_dims, solver.nlp_out, 0, field,
                ct.cast(shape.ctypes.data, ct.POINTER(ct.c_int)))
            if tuple(shape) != (12,0):
                raise ValueError("Prepared initial-state constraint dimension differs")
        self._integer = ct.c_int()
        self._time = ct.c_double()

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def set_flat(self, field, value):
        if field not in self._dimensions:
            return self._solver.set_flat(field, value)
        value = np.asarray(value, dtype=np.float64, order="C")
        if value.shape != (self._dimensions[field],):
            raise ValueError(f"Unexpected prepared {field} input shape")
        self._lib.ocp_nlp_set_all(self._solver.nlp_solver, self._solver.nlp_in,
                                self._solver.nlp_out, field.encode(), _pointer(value))

    def get_flat(self, field):
        if field not in self._dimensions:
            return self._solver.get_flat(field)
        # A fresh owned array preserves the original API: callers may retain it
        # across later requests. Native extraction overwrites every element.
        value = np.empty(self._dimensions[field], dtype=np.float64)
        self._lib.ocp_nlp_get_all(self._solver.nlp_solver, self._solver.nlp_in,
                                self._solver.nlp_out, field.encode(), _pointer(value))
        return value

    def constraints_set(self, stage, field, value, api="warn"):
        if stage != 0 or field not in ("lbx", "ubx"):
            return self._solver.constraints_set(stage, field, value, api=api)
        value = np.asarray(value, dtype=np.float64, order="C")
        if not isinstance(stage, int) or value.shape != (12,):
            raise ValueError("Unexpected prepared initial-state constraint shape")
        self._lib.ocp_nlp_constraints_model_set(
            self._solver.nlp_config, self._solver.nlp_dims, self._solver.nlp_in,
            self._solver.nlp_out, 0, field.encode(), _pointer(value))

    def get_stats(self, field):
        if field == "sqp_iter":
            self._lib.ocp_nlp_get(self._solver.nlp_solver, b"sqp_iter", ct.byref(self._integer))
            return self._integer.value
        if field == "time_tot":
            self._lib.ocp_nlp_get(self._solver.nlp_solver, b"time_tot", ct.byref(self._time))
            return self._time.value
        return self._solver.get_stats(field)

    def get_residuals(self, recompute=False):
        if recompute:
            self._lib.ocp_nlp_eval_residuals(self._solver.nlp_solver,
                                           self._solver.nlp_in, self._solver.nlp_out)
        values = np.empty(4, dtype=np.float64)
        for index, field in enumerate((b"res_stat", b"res_eq", b"res_ineq", b"res_comp")):
            pointer = ct.cast(values.ctypes.data+index*values.itemsize, DP)
            self._lib.ocp_nlp_get(self._solver.nlp_solver, field, pointer)
        return values


class Refiner(ReferenceRefiner):
    """Reference request/fallback code, optionally using prepared I/O only."""

    def __init__(self, horizon=30, generated=None, native=None, config=None, *, io_mode="prepared"):
        if io_mode not in IO_MODES:
            raise ValueError("Unknown refinement I/O mode")
        super().__init__(horizon=horizon, generated=generated, native=native, config=config)
        self.io_mode = io_mode
        if io_mode == "prepared":
            self.solver = PreparedIO(self.solver, self.horizon)
            if self.fallback is not None:
                self.fallback.solver = PreparedIO(self.fallback.solver, self.horizon)
                self.fallback.metadata["prepared_io"] = True
        self.metadata["refinement_io"] = {
            "mode":io_mode,
            "prepared_data":"immutable dimensions and native API dispatch only",
            "reset":"original full primal/dual/QP reset, unchanged",
            "residuals":"original get_residuals(recompute=True), unchanged",
            "outputs":"new owned arrays; no cross-request output aliasing",
            "algorithm":"inherited frozen ReferenceRefiner request and fallback",
            "shared_with_fixed_anchor":True}
