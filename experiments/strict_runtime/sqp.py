"""Fuse SQP output checks around the original public fresh-residual evaluator."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter_ns
from types import FunctionType

import numpy as np

from experiments.algorithm_confirmation.engineering import runtime_ocp
from experiments.dispatch_latency.backend import Refiner as CurrentRefiner
from experiments.first_tick import backend as original
from experiments.first_tick.native import BatchedIO
from experiments.fixed_nmpc import backend as reference
from experiments.nonlinear_screen.backend import _array

V = ct.c_void_p
SOURCE = Path(__file__).with_name("sqp_recovery.c")
FROZEN = "a74331798dfcaedcd438e831ea1a4d5e49c251185e63913dcf6c9679733fbbd1"


class RecoveryContext(ct.Structure):
    _fields_ = [(k, V) for k in ("batch", "get", "eval", "stat", "solver", "input", "output")] + [
        ("horizon", ct.c_int), ("mid", ct.c_double), ("max_motor", ct.c_double)]


class Diagnostics(ct.Structure):
    _fields_ = [("iterations", ct.c_int), ("bad_u", ct.c_int), ("bad_x", ct.c_int),
                ("solver_time", ct.c_double), ("violation", ct.c_double)]


def kernel(generated):
    compiler = os.environ.get("CC", "cc")
    version = subprocess.check_output([compiler, "--version"]).splitlines()[0]
    flags = ["-O3", "-std=c99", "-fPIC", "-fno-fast-math", "-ffp-contract=off",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    key = hashlib.sha256(SOURCE.read_bytes() + version + repr(flags).encode()).hexdigest()
    folder = Path(generated) / "sqp_recovery" / key
    folder.mkdir(parents=True, exist_ok=True)
    target = folder / ("kernel.dylib" if sys.platform == "darwin" else "kernel.so")
    if not target.exists():
        with tempfile.TemporaryDirectory(dir=folder) as tmp:
            built = Path(tmp) / target.name
            subprocess.run([compiler, *flags, str(SOURCE), "-o", str(built)], check=True)
            os.replace(built, target)
    lib = ct.CDLL(str(target))
    lib.sr_recover.restype = None
    lib.sr_recover.argtypes = [ct.POINTER(RecoveryContext), *([V]*7), ct.POINTER(Diagnostics)]
    return lib, hashlib.sha256(target.read_bytes()).hexdigest()


class Recovery:
    """Native input/output owners stay alive until the synchronous call returns."""

    def __init__(self, io, lib):
        self.lib = lib
        self.io = io
        self.horizon = io._horizon
        self.context = RecoveryContext(ct.cast(io.native.lib.ft_recover, V),
                                      *io._recover_arguments, self.horizon,
                                      reference.MID, reference.MAX_MOTOR)
        self.diagnostics = Diagnostics()
        self._arguments = ct.byref(self.context), ct.byref(self.diagnostics)

    def read(self, case):
        n = self.horizon
        u = np.empty((n, 4))
        x = np.empty((n+1, 12))
        residuals = np.empty(4)
        queue = np.empty_like(u)
        history = np.empty_like(u)
        ctx, out = self._arguments
        self.lib.sr_recover(ctx, u.ctypes.data, x.ctypes.data, residuals.ctypes.data,
                            queue.ctypes.data, history.ctypes.data,
                            case.umin.ctypes.data, case.umax.ctypes.data, out)
        return u, x, residuals, queue, history


def attempt(self, state, elapsed_stages=4, seed_u=None, reset_memory=False):
    """Same initialization, arithmetic, flags and error order as first_tick.array_request."""
    started = perf_counter_ns()
    result = {"T": self.horizon, "qps": 0, "scheme": self.scheme,
              "elapsed_stages": int(elapsed_stages), "warm_started": self.previous is not None or seed_u is not None,
              "explicit_seed": seed_u is not None, "reset_memory": bool(reset_memory)}
    try:
        observed = reference.relative(_array(state, (12,))) + reference.GOAL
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
        self.solver.initialize(guess_x, guess_u, observed)
        initialized = perf_counter_ns()
        status = int(self.solver.solve())
        solved = perf_counter_ns()
        raw_u, raw_x, residuals, raw_queue, history = self._strict_recovery.read(self.case)
        d = self._strict_recovery.diagnostics
        result.update(status=status, iterations=d.iterations, qps=d.iterations,
                      residuals=reference._safe_numbers(residuals), solver_time_s=d.solver_time,
                      iteration_limit=status == 2, converged=bool(status == 0 and
                          np.isfinite(residuals).all() and np.max(residuals) <= reference.TOL),
                      raw_queue=raw_queue, raw_controls=raw_u, nominal_states=raw_x,
                      raw_control_nonfinite_count=d.bad_u, raw_state_nonfinite_count=d.bad_x)
        if d.bad_u or d.bad_x:
            raise ArithmeticError("Nonfinite nonlinear solver iterate")
        result["raw_box_violation"] = d.violation
        if status not in (0, 2):
            raise ArithmeticError(f"acados returned unusable status {status}")
        self.previous = history if d.violation <= reference.MAX_CORRECTION else None
        result.update(queue=raw_queue.copy(), J=reference.objective(self.case, raw_x, raw_u),
                      correction=0., initial_defect=float(np.max(np.abs(raw_x[0]-observed))))
        result["component_ns"] = {"initialize": initialized-started, "solve": solved-initialized,
                                  "recover": perf_counter_ns()-solved}
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        self.previous = None
        result["error"] = f"{type(exc).__name__}: {exc}"
    result["wall_ns"] = perf_counter_ns()-started
    return result


# Retain the original fallback state machine, including both memory resets,
# original seed, failed raw iterate, status 2 handling and work records.
_request = original.Refiner.request


class FusedRefiner(CurrentRefiner):
    request = FunctionType(_request.__code__, {**_request.__globals__, "array_request": attempt},
                           _request.__name__, _request.__defaults__, _request.__closure__)


def install(controller, generated):
    if hashlib.sha256(Path(original.__file__).read_bytes()).hexdigest() != FROZEN:
        raise ValueError("Frozen SQP attempt and exact/GN fallback source changed")
    refs = list(controller.refiners.values()) if hasattr(controller, "refiners") else [controller]
    exacts = [r.original if "original" in vars(r) else r for r in refs]
    if any(type(ref) is not CurrentRefiner or ref.io_mode != "batched" or
           ref.output_mode != "arrays" or ref.fallback is None for ref in exacts):
        raise ValueError("Expected the registered exact SQP and its GN fallback")
    lib, library_digest = kernel(generated)
    prepared = []
    for ref in exacts:
        for solver in [ref, ref.fallback]:
            io = solver.solver
            if type(io) is not BatchedIO or not isinstance(io._solver, runtime_ocp.RuntimeSolver):
                raise ValueError("Expected the original compacted native owner and batched I/O")
            for bounds in (solver.case.umin, solver.case.umax):
                if not BatchedIO._ready(bounds, (4,)) or not np.all(np.isfinite(bounds)):
                    raise ValueError("Unexpected motor box shape, dtype or finite values")
            prepared.append((solver, Recovery(io, lib)))
    for solver, recovery in prepared:
        solver._strict_recovery = recovery
    for ref in exacts:
        ref.__class__ = FusedRefiner
    metadata = dict(frozen_backend_sha256=FROZEN, kernel_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
                    library_sha256=library_digest, exact_and_gn_owners=len(prepared),
                    scope="post-solve extraction and motor/state checks after original fresh residual evaluation")
    controller.metadata["strict_runtime_sqp"] = metadata
    return metadata
