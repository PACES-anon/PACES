"""Verified enclosures for a frozen binary64 affine input-box QP.

``lower`` encloses the exact dual value of any finite dynamics witness;
``upper`` encloses the exact cost of a supplied input-feasible control sequence.
The input matrices, vectors, and controls denote their stored binary64 values
as exact real numbers. Model discrepancy, nonlinear dynamics, state constraints,
and the native optimizer's stopping error are outside this interface.

Call ``prepare(generated)`` before timing. All conversions, validation, interval
arithmetic, and result handling in ``lower``/``upper`` belong inside request
timing. An unusable result excludes nothing and does not prove infeasibility.
"""
from dataclasses import dataclass
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel


SOURCE = Path(__file__).with_suffix(".c")
DP = ct.POINTER(ct.c_double)
FIELDS = ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")
STATUS = {0: "verified", 1: "unsupported floating-point environment",
          2: "nonfinite interval arithmetic", 3: "input-infeasible controls",
          4: "workspace allocation failed"}


@dataclass(frozen=True)
class CertificateInterval:
    lower: float
    upper: float
    usable: bool
    reason: str

    @property
    def width(self):
        return self.upper-self.lower


class IntervalBounds:
    """Reentrant native evaluator; no online witness cache or solver state."""

    def __init__(self, generated):
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("A C compiler is required for interval certificates")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        flags = ["-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                 "-frounding-math", "-fPIC",
                 "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()
        directory = Path(generated).resolve()/"verified_intervals"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/f"interval_{key[:20]}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        if not library.exists():
            # Unique names also allow independent simultaneous constructors.
            fd, tmp = tempfile.mkstemp(prefix=f".{key[:12]}-", dir=directory)
            os.close(fd)
            temporary = Path(tmp)
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ct.CDLL(str(library))
        self.library.paces_interval_environment.argtypes = []
        self.library.paces_interval_environment.restype = ct.c_int
        for name in ("paces_interval_lower", "paces_interval_upper", "paces_interval_floor"):
            function = getattr(self.library, name)
            function.argtypes = [ct.c_int]*3+[DP]*10+[ct.c_double, DP, DP]
            function.restype = ct.c_int
        self.metadata = {
            "engine": "outward-rounded binary64 affine-QP interval certificates",
            "source_sha256": source_hash,
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "compiler": compiler, "compiler_version": version, "compiler_flags": flags,
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "scope": "exact real interpretation of stored binary64 frozen affine QP",
            "assumptions": ["positive diagonal running/input/terminal weights",
                            "input boxes only; no additional state or arrival constraints",
                            "IEEE binary64 round-to-nearest with gradual underflow",
                            "basic arithmetic correctly rounded; no contraction or fast math"],
            "numeric_guard": "outward nextafter enclosure after every elementary operation",
            "environment_supported": bool(self.library.paces_interval_environment()),
            "build_timing": "offline; invoke prepare before timing planner requests",
        }

    def _evaluate(self, model, values, horizon, kind):
        if not isinstance(model, LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_))
                or not 1 <= horizon <= model.cap or horizon > np.iinfo(np.int32).max):
            raise ValueError("Horizon outside the frozen model")
        n, m, h = len(model.q), len(model.r), int(horizon)
        if min(n,m) < 1 or max(h*n*n,h*n*m,h*n,h*m) > np.iinfo(np.int32).max:
            raise ValueError("Model dimensions exceed native interface")
        array = np.ascontiguousarray(values, dtype=np.float64)
        columns = n if kind == "lower" else m
        if (kind != "floor" and
                (array.ndim != 2 or array.shape[1] != columns or len(array) < h)):
            raise ValueError("Witness or controls do not cover the requested horizon")
        if not np.isfinite(array[:h]).all():
            return CertificateInterval(-np.inf,np.inf,False,"nonfinite witness or controls")
        # These immutable arrays already have C-order float64 storage; this
        # remains a no-copy operation for LocalQuadraticModel instances.
        arrays = [np.ascontiguousarray(getattr(model,key),dtype=np.float64) for key in FIELDS]
        out = np.empty(2,dtype=np.float64)
        # arrays/array/out remain strong local owners until the synchronous C
        # call returns. Avoid NumPy data_as owner cycles in timed requests.
        pointer = lambda a:ct.cast(a.ctypes.data,DP)
        status = getattr(self.library,f"paces_interval_{kind}")(
            h,n,m,*map(pointer,arrays),float(model.price),pointer(array),pointer(out))
        usable = status == 0 and np.isfinite(out).all() and out[0] <= out[1]
        if not usable:
            return CertificateInterval(-np.inf,np.inf,False,STATUS.get(status,"native failure"))
        return CertificateInterval(float(out[0]),float(out[1]),True,"verified")

    def lower(self, model, witness, horizon=None):
        """Enclose the exact original-box dual value; use .lower for exclusion."""
        h = len(witness) if horizon is None else horizon
        return self._evaluate(model,witness,h,"lower")

    def upper(self, model, controls):
        """Enclose exact affine cost after checking every input without clipping."""
        return self._evaluate(model,controls,len(controls),"upper")

    def floor(self, model, horizon):
        """Cheap zero-witness bound: initial cost, time, and minimum input effort."""
        return self._evaluate(model,np.empty(0,dtype=np.float64),horizon,"floor")


_DEFAULT = None


def prepare(generated=None):
    """Compile/load offline and select the module-level default evaluator."""
    global _DEFAULT
    if generated is None:
        generated = Path(__file__).resolve().parents[2]/"build"/"numerical_certification"
    _DEFAULT = IntervalBounds(generated)
    return _DEFAULT


def _engine():
    if _DEFAULT is None:
        raise RuntimeError("Call prepare(generated) outside request timing first")
    return _DEFAULT


def lower(model, witness, horizon=None):
    return _engine().lower(model,witness,horizon)


def upper(model, controls):
    return _engine().upper(model,controls)


def floor(model, horizon):
    return _engine().floor(model,horizon)
