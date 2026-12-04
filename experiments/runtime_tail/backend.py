"""Array-preserving recovery with the frozen exact-SQP and fallback policy.

Numerical arithmetic, solver resets, warm-start history, fresh residual checks,
acceptance and fallback are unchanged. The array path returns independent owned
storage instead of eagerly constructing nested Python lists that callers then
convert back to arrays. JSON conversion still belongs to the common archival
boundary, outside request timing for every arm.
"""
from time import perf_counter_ns

import numpy as np

from experiments.fixed_nmpc import backend as reference
from experiments.nonlinear_screen.backend import _array
from experiments.tail_latency.backend import Refiner as PreparedRefiner

OUTPUT_MODES = ("legacy", "arrays")


def array_request(self, state, elapsed_stages=4, seed_u=None, reset_memory=False):
    """Frozen FastNmpc request arithmetic with independent array outputs.

    `get_flat` from the prepared interface allocates fresh storage. Reshaping it
    retains that storage, never the solver's mutable memory. Returned raw and
    deliverable queues are separate arrays; history also retains its own copy.
    """
    started = perf_counter_ns()
    result = {"T": self.horizon, "qps": 0, "scheme": self.scheme,
              "elapsed_stages": int(elapsed_stages), "warm_started": self.previous is not None or seed_u is not None,
              "explicit_seed": seed_u is not None, "reset_memory": bool(reset_memory)}
    try:
        observed = reference.relative(_array(state, (12,)))+reference.GOAL
        if not isinstance(elapsed_stages, (int, np.integer)) or elapsed_stages < 0:
            raise ValueError("elapsed_stages must be a nonnegative integer")
        if reset_memory:
            self.solver.reset(reset_qp_solver_mem=1)
        guess_u = (reference.shifted_controls(self.previous, self.horizon, elapsed_stages)
                   if seed_u is None else _array(seed_u, (self.horizon, 4)).copy())
        result["warm_rollout_reset"] = False
        try:
            guess_x = self.native.rollout(observed, guess_u)
        except ArithmeticError:
            guess_u = np.zeros_like(guess_u)
            guess_x = self.native.rollout(observed, guess_u)
            result["warm_rollout_reset"] = True
        self.solver.set_flat("x", guess_x.ravel())
        self.solver.set_flat("u", guess_u.ravel())
        self.solver.constraints_set(0, "lbx", observed)
        self.solver.constraints_set(0, "ubx", observed)
        initialized = perf_counter_ns()
        status = int(self.solver.solve())
        solved = perf_counter_ns()
        raw_u = self.solver.get_flat("u").reshape(self.horizon, 4)
        raw_x = self.solver.get_flat("x").reshape(self.horizon+1, 12)
        residuals = np.asarray(self.solver.get_residuals(recompute=True))
        iterations = int(self.solver.get_stats("sqp_iter"))
        result.update(status=status, iterations=iterations, qps=iterations,
                      residuals=reference._safe_numbers(residuals),
                      solver_time_s=float(self.solver.get_stats("time_tot")), iteration_limit=status == 2,
                      converged=bool(status == 0 and np.isfinite(residuals).all() and np.max(residuals) <= reference.TOL))
        # Every actual returned iterate remains observable on failure too.
        raw_queue = raw_u+reference.MID
        result.update(raw_queue=raw_queue, raw_controls=raw_u, nominal_states=raw_x,
                      raw_control_nonfinite_count=int(np.count_nonzero(~np.isfinite(raw_u))),
                      raw_state_nonfinite_count=int(np.count_nonzero(~np.isfinite(raw_x))))
        if result["raw_control_nonfinite_count"] or result["raw_state_nonfinite_count"]:
            raise ArithmeticError("Nonfinite nonlinear solver iterate")
        violation = reference.motor_violation(raw_u)
        result["raw_box_violation"] = violation
        if status not in (0, 2):
            raise ArithmeticError(f"acados returned unusable status {status}")
        controls = np.clip(raw_u, self.case.umin, self.case.umax)
        self.previous = controls.copy() if violation <= reference.MAX_CORRECTION else None
        result.update(queue=raw_queue.copy(),
                      J=reference.objective(self.case, raw_x, raw_u), correction=0.,
                      initial_defect=float(np.max(np.abs(raw_x[0]-observed))))
        result["component_ns"] = {"initialize": initialized-started, "solve": solved-initialized,
                                  "recover": perf_counter_ns()-solved}
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        self.previous = None
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["wall_ns"] = perf_counter_ns()-started
    return result


class Refiner(PreparedRefiner):
    """The same exact and GN engines with selectable return representation."""
    def __init__(self, horizon=30, generated=None, native=None, config=None, *,
                 io_mode="prepared", pointer_mode="address", output_mode="arrays"):
        if io_mode != "prepared":
            raise ValueError("This study retains the preceding prepared I/O interface")
        if output_mode not in OUTPUT_MODES:
            raise ValueError("Unknown refinement output representation")
        if pointer_mode not in ("legacy", "address"):
            raise ValueError("Unknown native pointer representation")
        if native is None:
            from .native_backend import NativeFlight
            native = NativeFlight(generated, pointer_mode=pointer_mode, output_mode=output_mode)
        super().__init__(horizon=horizon, generated=generated, native=native,
                         config=config, io_mode=io_mode)
        self.output_mode = output_mode
        self.metadata["output_representation"] = {
            "mode":output_mode,
            "algorithm":"unchanged canonical exact-SQP attempt and original-seed GN fallback",
            "residuals":"fresh recomputation for every attempt, unchanged",
            "ownership":"new solver extraction storage, separate raw/returned queue and warm history",
            "serialization":"common safe_json archival boundary; numerical validation remains timed"}

    def request(self, state, elapsed_stages=4, seed_u=None, reset_memory=False):
        if self.output_mode == "legacy":
            return super().request(state, elapsed_stages=elapsed_stages,
                                   seed_u=seed_u, reset_memory=reset_memory)
        # This is the frozen ReferenceRefiner fallback wrapper, with only the
        # attempt function selecting array outputs. No failed iterate is reused.
        started = perf_counter_ns()
        prior_controls = None if self.previous is None else self.previous.copy()
        first = array_request(self, state, elapsed_stages=elapsed_stages,
                              seed_u=seed_u, reset_memory=reset_memory)
        used_fallback = self.fallback is not None and self._unusable(first)
        if used_fallback:
            self.solver.reset(reset_qp_solver_mem=1)
            self.fallback.reset()
            self.fallback.previous = prior_controls
            final = array_request(self.fallback, state, elapsed_stages=elapsed_stages,
                                  seed_u=seed_u, reset_memory=reset_memory)
            self.previous = None if self.fallback.previous is None else self.fallback.previous.copy()
            attempts = [self._attempt_summary(first, "EXACT"), self._attempt_summary(final, "GAUSS_NEWTON")]
            final["failed_refinement_attempt"] = first
            final["qps"] = sum(v["qps"] for v in attempts)
            final["iterations"] = sum(v["iterations"] or 0 for v in attempts)
            final["solver_time_s"] = sum(v["solver_time_s"] for v in attempts)
            components = [v.get("component_ns", {}) for v in (first, final)]
            final["component_ns"] = {key: sum(v.get(key, 0) for v in components)
                                      for key in ("initialize", "solve", "recover")}
            if self._unusable(final):
                self.previous = None
                final.setdefault("error", "Unusable GN refinement fallback")
        else:
            final = first
            attempts = [self._attempt_summary(first, self.config["hessian"])]
        final.update(refinement_fallback=used_fallback,
                     failed_exact_memory_reset=used_fallback,
                     refinement_attempts=attempts,
                     refinement_work_complete=all(v["work_recorded"] for v in attempts),
                     wall_ns=perf_counter_ns()-started)
        return final
