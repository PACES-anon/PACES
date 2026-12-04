"""Batch independent forward-solve columns without changing scalar arithmetic.

The inverse message uses the same Cholesky factor and the same ordered
subtractions/division for each entry. Only independent right-hand sides are
interleaved. No fast-math, approximate factor, or model-dependent offline work.
"""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.runtime_tail.native_forward import ForwardBounds as ReferenceForward
from experiments.runtime_tail.native_forward import SOURCE


FIELDS = ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")
OLD_COLUMNS = """        for(int j=0;j<n;j++) {
            for(int i=0;i<n;i++)v[i]=(i==j?1.:0.);
            solve(lk,v,n);
            for(int i=0;i<n;i++)P[i*n+j]=((i==j?1.:0.)-v[i])/(qh[i]*qh[j]);
        }"""
NEW_COLUMNS = """        for(int i=0;i<n;i++)for(int j=0;j<n;j++)W[i*n+j]=(i==j?1.:0.);
        solve_columns(lk,W,n);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++)
            P[i*n+j]=((i==j?1.:0.)-W[i*n+j])/(qh[i]*qh[j]);"""
COLUMN_SOLVE = """
/* Each matrix entry keeps the scalar solve's j order; independent columns
 * provide a contiguous SIMD dimension. a and V are disjoint workspace blocks. */
static void solve_columns(const double *restrict a,double *restrict V,int n) {
    for(int i=0;i<n;i++) {
        for(int j=0;j<i;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[i*n+j]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
    for(int i=n-1;i>=0;i--) {
        for(int j=i+1;j<n;j++)
            for(int c=0;c<n;c++)V[i*n+c]-=a[j*n+i]*V[j*n+c];
        for(int c=0;c<n;c++)V[i*n+c]/=a[i*n+i];
    }
}

"""


def source_text():
    original = SOURCE.read_text()
    if original.count(OLD_COLUMNS) != 1 or original.count("size_t ns_forward_workspace_size(") != 1:
        raise ValueError("Frozen scalar forward source does not match the registered transformation")
    return original.replace(OLD_COLUMNS, NEW_COLUMNS).replace(
        "size_t ns_forward_workspace_size(", COLUMN_SOLVE + "size_t ns_forward_workspace_size(")


def compile_kernel(generated):
    compiler = shutil.which(os.environ.get("CC", "cc"))
    if compiler is None:
        raise RuntimeError("A C compiler is required for multi-RHS forward bounds")
    version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
    flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fPIC",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    translation = source_text()
    translation_hash = hashlib.sha256(translation.encode()).hexdigest()
    key = hashlib.sha256((translation_hash + compiler + version + repr(flags)).encode()).hexdigest()
    directory = Path(generated).resolve() / "multirhs_forward" / key[:20]
    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "kernel.c"
    library = directory / ("kernel.dylib" if sys.platform == "darwin" else "kernel.so")
    if source.exists() and source.read_text() != translation:
        raise ValueError("Generated kernel changed at the same source fingerprint")
    if not source.exists():
        source.write_text(translation)
    if not library.exists():
        temporary = library.with_name(f".{library.name}.{os.getpid()}.tmp")
        try:
            subprocess.run([compiler, *flags, str(source), "-o", str(temporary), "-lm"],
                           check=True, capture_output=True, text=True)
            temporary.replace(library)
        finally:
            temporary.unlink(missing_ok=True)
    return ct.CDLL(str(library)), {
        "source_sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        "translation_sha256": translation_hash,
        "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "compiler": compiler, "compiler_version": version, "flags": flags,
        "arithmetic": "same factor and per-entry scalar reduction order; independent RHS columns interleaved",
        "scratch": "original unused W block; original workspace size unchanged",
    }


class ForwardBounds(ReferenceForward):
    def __init__(self, generated, **kwargs):
        super().__init__(generated, **kwargs)
        old_function = self.function
        self.library, kernel_metadata = compile_kernel(generated)
        self.function = self.library.ns_forward_bounds
        self.function.argtypes, self.function.restype = old_function.argtypes, old_function.restype
        self._model = None
        self._arrays = self._pointers = None
        self._workspace_pointer = self.dp(self.workspace)
        cap, n, _ = self.capacity
        self._multiplier_scratch = np.empty(cap * cap * n, dtype=np.float64)
        self._multiplier_pointer = self.dp(self._multiplier_scratch)
        self.metadata = self.metadata | kernel_metadata | {
            "implementation": "multirhs", "compact_recovery": "private raw path omits unused guarded arrays and multiplier views",
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "pointer_lifetime": "strong immutable-model owners and per-call output owners through synchronous C call",
        }

    def bind_model(self, model, arrays, pointers):
        """Share the bounder's validated contiguous model owners, never its outputs."""
        self._model, self._arrays, self._pointers = model, arrays, pointers

    def _model_data(self, model):
        if self._model is not model:
            arrays = tuple(np.ascontiguousarray(getattr(model, key), dtype=np.float64) for key in FIELDS)
            self.bind_model(model, arrays, tuple(map(self.dp, arrays)))
        return self._arrays, self._pointers

    def _evaluate(self, model, horizons, *, compact):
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
        owners, pointers = self._model_data(model)
        free, boxed = np.empty(len(hs)), np.empty(len(hs))
        controls = np.empty((len(hs), cap, m))
        if compact:
            needed = len(hs) * cap * n
            if needed > len(self._multiplier_scratch):
                # General API permits repeated horizons beyond cap targets.
                self._multiplier_scratch = np.empty(needed, dtype=np.float64)
                self._multiplier_pointer = self.dp(self._multiplier_scratch)
            multipliers = self._multiplier_scratch
            multiplier_pointer = self._multiplier_pointer
        else:
            multipliers = np.empty((len(hs), cap, n))
            multiplier_pointer = self.dp(multipliers)
        status = np.empty(len(hs), dtype=np.int32)
        prepared = perf_counter_ns()
        rc = self.function(cap, n, m, len(hs), self.ip(hs), *pointers, float(model.price),
                           self.dp(free), self.dp(boxed), self.dp(controls), multiplier_pointer,
                           self.ip(status), self._workspace_pointer, len(self.workspace))
        solved = perf_counter_ns()
        if rc:
            raise ArithmeticError(f"Forward-bound interface failed: {rc}")
        control_list = [controls[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        counters = {"forward_passes": 1, "forward_stages": int(max(hs)),
                    "terminal_factorizations": len(hs), "backward_stages": int(np.sum(hs - 1)),
                    "free_witnesses": int(np.count_nonzero(status == 0)),
                    "original_box_dual_evaluations": int(np.count_nonzero(status == 0))}
        if compact:
            # No borrowed multiplier or workspace storage escapes this private
            # path. Controls and their views still own fresh per-call storage.
            return {"raw_free_lower": free, "raw_box_dual": boxed, "free_controls": control_list,
                    "status": status, "counters": counters}
        free_lower, box_dual = bounds.guarded(free), bounds.guarded(boxed)
        multiplier_list = [multipliers[i, :h] if status[i] == 0 else None for i, h in enumerate(hs)]
        values = np.maximum(free_lower, box_dual)
        done = perf_counter_ns()
        return {"horizons": hs, "raw_free_lower": free, "raw_box_dual": boxed,
                "free_lower": free_lower, "box_dual": box_dual, "values": values, "max_bound": values,
                "free_controls": control_list, "controls": control_list, "multipliers": multiplier_list,
                "packed_controls": controls, "packed_multipliers": multipliers, "status": status,
                "wall_ns": done-began, "native_ns": solved-prepared,
                "component_ns": {"prepare": prepared-began, "native": solved-prepared, "recover": done-solved},
                "counters": counters}

    def evaluate(self, model, horizons):
        """Public API retains complete fresh witnesses and the original fields."""
        return self._evaluate(model, horizons, compact=False)

    def evaluate_raw(self, model, horizons):
        """Private bounder input, omitting only outputs that its caller discards."""
        return self._evaluate(model, horizons, compact=True)
