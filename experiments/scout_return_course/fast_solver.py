"""On-demand stage reuse and fixed-size QR for the specified Scout return course.

Prepare the optional C99 kernel once, then keep a CourseSolver instance for one
immutable reference. It only caches model derivatives at indices visited by a
query; no gains, value functions, horizon choices or observations are cached.
Each independent benchmark arm should use its own instance.
"""
import ctypes
import hashlib
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import tempfile
import threading
import warnings

import numpy as np

from experiments.scout_mujoco import planner
from experiments.scout_return_course import run as course
from reproduction.prefix_lqr import Result


_FILL = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int)
_kernel = None


def prepare_native(directory):
    """Compile or load the optional kernel before timing. Return availability."""
    global _kernel
    if sys.platform not in ("darwin", "linux"):
        return False
    compiler = shlex.split(os.environ.get("CC") or "cc")
    flags = ["-std=c99", "-O3", "-fPIC", "-ffp-contract=off",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    src = Path(__file__).with_suffix(".c")
    signature = repr((sys.platform, platform.machine(), compiler, flags)).encode()
    key = hashlib.sha256(src.read_bytes() + signature).hexdigest()[:20]
    folder = Path(directory).resolve()
    path = folder / ("scout_qr_" + key + (".dylib" if sys.platform == "darwin" else ".so"))
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as tmp:
                output = Path(tmp) / path.name
                subprocess.run([*compiler, *flags, str(src), "-o", str(output), "-lm"],
                               check=True, capture_output=True, text=True)
                output.replace(path)
        kernel = ctypes.CDLL(str(path)).scout_solve
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        _kernel = None
        warnings.warn(f"Scout native QR unavailable: {getattr(exc, 'stderr', None) or exc}",
                      RuntimeWarning, stacklevel=2)
        return False
    ptr = ctypes.c_void_p
    kernel.argtypes = [ptr, ptr, _FILL, *([ctypes.c_int]*4), ctypes.c_double, *([ptr]*5)]
    kernel.restype = ctypes.c_int
    _kernel = kernel
    return True


class CourseSolver:
    """A single reference, with no evaluation of dynamics during setup."""

    def __init__(self, states, raw):
        states = self._states = np.array(states, dtype=float, order="C", copy=True)
        raw = self._raw = np.array(raw, dtype=float, order="C", copy=True)
        if (states.shape != (len(raw)+1, 5) or raw.shape != (len(raw), 2)
                or len(raw) < course.CAP):
            raise ValueError("Expected a five-state Scout reference with two side commands per step")
        states.setflags(write=False)
        raw.setflags(write=False)
        # One row is the C structure [A (5x5), B (5x2), affine offset (5)].
        model = self._model = np.empty((len(raw), 40), dtype=float)
        ready = self._ready = np.zeros(len(raw), dtype=np.uint8)
        self._error = []
        errors = self._error

        @_FILL
        def fill(idx):
            try:
                x, u = states[idx], raw[idx]
                a, b = planner.jacobian(planner.predict, x, u)
                model[idx, :25] = a.ravel()
                model[idx, 25:35] = b.ravel()
                model[idx, 35:] = planner.predict(x, u) - states[idx+1]
                ready[idx] = 1
                return 1
            except BaseException as exc:
                # ctypes callbacks cannot propagate Python exceptions through C.
                errors.append(exc)
                return 0

        self._fill = fill
        factors = (course.H, course.C, course.LR)
        if any(not np.array_equal(f, np.diag(f.diagonal())) for f in factors):
            raise ValueError("Scout native QR requires diagonal weight factors")
        self._factors = [np.ascontiguousarray(f.diagonal()) for f in factors]
        self._pointers = [f.ctypes.data for f in self._factors]
        self._model_ptr = model.ctypes.data
        self._ready_ptr = ready.ctypes.data
        self._lock = threading.Lock()
        self.fallback_calls = 0
        self._fallback_jacobians = 0

    @property
    def jacobians_formed(self):
        return int(self._ready.sum()) + self._fallback_jacobians

    def solve(self, observation, k, method):
        """Evaluate all visited candidates and return the original Result and wheel targets."""
        if method not in ("prefix", "full"):
            raise ValueError("method must be prefix or full")
        if not isinstance(k, (int, np.integer)) or k < 0 or k+course.CAP > len(self._raw):
            raise ValueError("Release index does not admit a complete prediction window")
        obs = np.asarray(observation, dtype=float)
        if obs.shape != (5,) or not np.isfinite(obs).all():
            raise ValueError("Expected one finite five-state observation")
        with self._lock:
            if _kernel is not None:
                error = np.ascontiguousarray(course.tracking_error(obs, self._states[k]))
                out = np.empty(7)
                status = _kernel(self._model_ptr, self._ready_ptr, self._fill,
                                 k, course.CAP, course.MINIMUM, method == "prefix", course.TIME_PRICE,
                                 error.ctypes.data, *self._pointers, out.ctypes.data)
                if status == -1:
                    raise self._error.pop()
                if status == 1:
                    result = Result(int(out[0]), float(out[1]), int(out[2]),
                                    float(out[3]), float(out[4]))
                    return result, planner.commands(self._raw[k] + out[5:])
            result, targets = course.solve(obs, self._states, self._raw, k, method)
            self._fallback_jacobians += result.scanned
            self.fallback_calls += 1
            return result, targets
