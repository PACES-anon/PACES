"""One shared forward minimum-cost message pass for local-QP dual proposals.

No nonlinear global bound is claimed. Every candidate witness is repriced
against the original affine dynamics, objective and physical input boxes.
Compilation/dimension-only allocation are offline; evaluate includes all
model-dependent operations. A workspace is serial and deliberately not cached
across model objects or calls.
"""
import ctypes as ct
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds

SOURCE = Path(__file__).resolve().parents[1]/"tail_latency"/"screening_forward.c"
DP, IP = ct.POINTER(ct.c_double), ct.POINTER(ct.c_int)


def dp(value):
    return ct.cast(value.ctypes.data, DP)

def _legacy_dp(value):
    return value.ctypes.data_as(DP)


def ip(value):
    return ct.cast(value.ctypes.data, IP)

def _legacy_ip(value):
    return value.ctypes.data_as(IP)


class ForwardBounds:
    def __init__(self, generated, *, max_horizon=60, max_states=12, max_controls=4, pointer_mode="address"):
        if pointer_mode not in ("legacy", "address"):
            raise ValueError("Unknown native pointer mode")
        self.pointer_mode = pointer_mode
        self.dp = dp if pointer_mode == "address" else _legacy_dp
        self.ip = ip if pointer_mode == "address" else _legacy_ip
        self.capacity = (int(max_horizon), int(max_states), int(max_controls))
        if min(self.capacity) < 1:
            raise ValueError("Invalid forward-bound workspace capacity")
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("A C compiler is required for forward bounds")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()
        directory = Path(generated).resolve()/"forward_bounds"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/f"forward_{key[:20]}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        if not library.exists():
            temporary = library.with_name(f".{library.name}.{os.getpid()}.tmp")
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ct.CDLL(str(library))
        sizing = self.library.ns_forward_workspace_size
        sizing.argtypes, sizing.restype = [ct.c_int]*3, ct.c_size_t
        self.workspace = np.empty(sizing(*self.capacity), dtype=np.float64)
        self.function = self.library.ns_forward_bounds
        self.function.argtypes = [ct.c_int]*4+[IP]+[DP]*10+[ct.c_double]+[DP]*4+[IP, DP, ct.c_size_t]
        self.function.restype = ct.c_int
        self.metadata = {"pointer_mode":pointer_mode,
                         "pointer_lifetime":"synchronous call; local/model/output/workspace owners remain live", "engine": "shared forward Gaussian min-cost messages, per-target adjoint reconstruction",
                         "covariance_update": "Q^(-1/2) [I-(I+Q^(1/2) C Q^(1/2))^(-1)] Q^(-1/2)",
                         "scope": "same affine local-QP family; no nonlinear global-optimality claim",
                         "source_sha256": source_hash,
                         "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                         "compiler": compiler, "compiler_version": version, "flags": flags,
                         "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
                         "workspace_capacity": self.capacity, "thread_safe": False,
                         "numeric_guard": "empirical downward relative 1e-10; not directed rounding"}

    def evaluate(self, model, horizons):
        began = perf_counter_ns()
        if not isinstance(model, bounds.LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        targets = list(horizons)
        if not targets or any(not isinstance(h, (int, np.integer)) for h in targets):
            raise ValueError("Expected a nonempty integer horizon list")
        cap, n, m = model.cap, len(model.q), len(model.r)
        if (cap > self.capacity[0] or n > self.capacity[1] or m > self.capacity[2]
                or min(targets) < 1 or max(targets) > cap):
            raise ValueError("Model or target exceeds prepared workspace")
        hs = np.ascontiguousarray(targets, dtype=np.int32)
        arrays = [np.ascontiguousarray(getattr(model, key), dtype=np.float64)
                  for key in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")]
        free, boxed = np.empty(len(hs)), np.empty(len(hs))
        controls, multipliers = np.empty((len(hs), cap, m)), np.empty((len(hs), cap, n))
        status = np.empty(len(hs), dtype=np.int32)
        prepared = perf_counter_ns()
        rc = self.function(cap, n, m, len(hs), self.ip(hs), *map(self.dp, arrays), float(model.price),
                           self.dp(free), self.dp(boxed), self.dp(controls), self.dp(multipliers), self.ip(status),
                           self.dp(self.workspace), len(self.workspace))
        solved = perf_counter_ns()
        if rc:
            raise ArithmeticError(f"Forward-bound interface failed: {rc}")
        free_lower, box_dual = bounds.guarded(free), bounds.guarded(boxed)
        control_list = [controls[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        multiplier_list = [multipliers[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        values = np.maximum(free_lower, box_dual)
        done = perf_counter_ns()
        return {"horizons": hs, "raw_free_lower": free, "raw_box_dual": boxed,
                "free_lower": free_lower, "box_dual": box_dual, "values": values, "max_bound": values,
                "free_controls": control_list, "controls": control_list, "multipliers": multiplier_list,
                "packed_controls": controls, "packed_multipliers": multipliers, "status": status,
                "wall_ns": done-began, "native_ns": solved-prepared,
                "component_ns": {"prepare": prepared-began, "native": solved-prepared, "recover": done-solved},
                "counters": {"forward_passes": 1, "forward_stages": int(max(hs)),
                             "terminal_factorizations": len(hs), "backward_stages": int(np.sum(hs-1)),
                             "free_witnesses": int(np.count_nonzero(status == 0)),
                             "original_box_dual_evaluations": int(np.count_nonzero(status == 0))}}
