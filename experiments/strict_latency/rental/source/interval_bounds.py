"""Identical interval endpoints using checked binary64 adjacent encodings.

``lower`` encloses the exact dual value of any finite dynamics witness;
``upper`` encloses the exact cost of a supplied input-feasible control sequence.
The input matrices, vectors, and controls denote their stored binary64 values
as exact real numbers. Model discrepancy, nonlinear dynamics, state constraints,
and the native optimizer's stopping error are outside this interface.

Call ``prepare(generated)`` before timing, then ``engine.bind(model)`` once
inside each request. Binding holds the frozen model and prepares its C-order
fields and pointers once; it caches no numerical bound and never transports a
certificate between models. All binding, conversions, validation, interval
arithmetic, and result handling belong inside request timing. Direct engine
lower/upper/floor calls remain compatible but bind separately on every call.
An unusable result excludes nothing and does not prove infeasibility.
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
INT_MAX = np.iinfo(np.int32).max
VARIANTS = ("neighbors", "neighbors_minmax")


def _pointer(array):
    # The synchronous call's caller keeps each array alive. Do not use
    # NumPy data_as: its _objects ownership graph can create delayed cycles.
    return ct.cast(array.ctypes.data, DP)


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
    """Reentrant evaluator; each explicit binding owns one immutable model."""

    def __init__(self, generated, *, variant="neighbors_minmax"):
        if variant not in VARIANTS:
            raise ValueError("Unknown endpoint-preserving interval variant")
        self.variant = variant
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("A C compiler is required for interval certificates")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        flags = ["-O2", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
                 "-frounding-math", "-fPIC",
                 "-DPACES_FINITE_MINMAX="+str(int(variant == "neighbors_minmax")),
                 "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()
        directory = Path(generated).resolve()/"verified_interval_neighbors"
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
            "engine": "outward-rounded binary64 with checked adjacent encodings",
            "variant": variant,
            "finite_minmax": ("ordered finite unequal comparisons; libc ties/nonfinite"
                              if variant == "neighbors_minmax" else "original libc calls"),
            "source_sha256": source_hash,
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "compiler": compiler, "compiler_version": version, "compiler_flags": flags,
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "scope": "exact real interpretation of stored binary64 frozen affine QP",
            "assumptions": ["positive diagonal running/input/terminal weights",
                            "input boxes only; no additional state or arrival constraints",
                            "IEEE binary64 round-to-nearest with gradual underflow",
                            "basic arithmetic correctly rounded; no contraction or fast math"],
            "numeric_guard": "same adjacent outward endpoints after every original elementary operation",
            "neighbor_implementation": "memcpy uint64 steps after runtime binary64-layout validation; libc for nonfinite",
            "reference_c_source_sha256": hashlib.sha256((Path(__file__).parents[1]/"certificate_reuse"/"interval_bounds.c").read_bytes()).hexdigest(),
            "floating_flags": "errno/exception flags are not certificate interface outputs; all original environment checks retained",
            "environment_supported": bool(self.library.paces_interval_environment()),
            "build_timing": "offline; invoke prepare before timing planner requests",
            "binding_timing": "online once per frozen request; never omit from planner latency",
            "model_reuse": "one explicit immutable model per binding; no cross-model cache",
            "arithmetic_reuse": "duplicate point products only; original reduction and widening order",
            "reference_endpoints": "must match certificate_reuse and numerical_certification endpoints bitwise",
        }

    def bind(self, model):
        """Prepare request-local owners/pointers inside the measured request.

        The LocalQuadraticModel contract requires its owned read-only arrays
        to remain frozen. A binding keeps strong owners, accepts only that
        exact descriptor object and does not cache witness-dependent values.
        Separate bindings are independent; all calls use local output buffers.
        """
        return BoundModel(self, model)

    def lower(self, model, witness, horizon=None):
        return self.bind(model).lower(model, witness, horizon)

    def upper(self, model, controls):
        return self.bind(model).upper(model, controls)

    def floor(self, model, horizon):
        return self.bind(model).floor(model, horizon)


class BoundModel:
    """No global cache: one immutable descriptor, reusable C arguments only."""

    __slots__ = ("_engine", "_model", "_arrays", "_fixed_args", "_functions",
                 "_empty", "_n", "_m", "_cap")

    def __init__(self, engine, model):
        if not isinstance(model, LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        self._engine = engine
        self._model = model
        self._n, self._m, self._cap = len(model.q), len(model.r), model.cap
        # C-contiguous fields stay zero-copy; Fortran-ordered validated fields
        # are converted once. The tuple is the strong owner of every pointer.
        self._arrays = tuple(np.ascontiguousarray(getattr(model, key), dtype=np.float64)
                             for key in FIELDS)
        for array in self._arrays:
            array.flags.writeable = False
        self._fixed_args = (self._n, self._m, *map(_pointer, self._arrays), float(model.price))
        self._functions = {kind: getattr(engine.library, f"paces_interval_{kind}")
                           for kind in ("lower", "upper", "floor")}
        self._empty = np.empty(0, dtype=np.float64)

    def _evaluate(self, model, values, horizon, kind):
        if model is not self._model:
            raise ValueError("Certificate binding belongs to a different frozen model")
        if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_))
                or not 1 <= horizon <= self._cap or horizon > INT_MAX):
            raise ValueError("Horizon outside the frozen model")
        n, m, h = self._n, self._m, int(horizon)
        if min(n,m) < 1 or max(h*n*n,h*n*m,h*n,h*m) > INT_MAX:
            raise ValueError("Model dimensions exceed native interface")
        array = np.ascontiguousarray(values, dtype=np.float64)
        columns = n if kind == "lower" else m
        if (kind != "floor" and
                (array.ndim != 2 or array.shape[1] != columns or len(array) < h)):
            raise ValueError("Witness or controls do not cover the requested horizon")
        if not np.isfinite(array[:h]).all():
            return CertificateInterval(-np.inf,np.inf,False,"nonfinite witness or controls")
        out = np.empty(2,dtype=np.float64)
        # Bound fields and array/out remain owned until the synchronous C call
        # returns. The native entry point still checks the calling thread's
        # rounding and underflow environment on EVERY evaluation.
        status = self._functions[kind](h, *self._fixed_args, _pointer(array), _pointer(out))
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
        return self._evaluate(model,self._empty,horizon,"floor")


_DEFAULT = None


def prepare(generated=None, *, variant="neighbors_minmax"):
    """Compile/load offline and select the module-level default evaluator."""
    global _DEFAULT
    if generated is None:
        generated = Path(__file__).resolve().parents[2]/"build"/"strict_latency"
    _DEFAULT = IntervalBounds(generated, variant=variant)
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
