"""Optional C99 Riccati recursion for 4/2 and 12/4 state/input dimensions.

Call prepare_native(writable_build_directory) once before warmup or timing.
Unprepared processes and other dimensions use backward_fast.iLQR_backward_pass.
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
import warnings

import numpy as np

if __package__:
    from .backward_fast import iLQR_backward_pass as _fallback
else:
    from backward_fast import iLQR_backward_pass as _fallback


_kernel = None
_native_calls = 0
_fallback_calls = 0


def prepare_native(directory, *, cc=None):
    """Build/load the optional library outside a solve. Return whether it is ready."""
    global _kernel
    if sys.platform not in ("darwin", "linux"):
        _kernel = None
        return False
    compiler = shlex.split(cc or os.environ.get("CC") or "cc")
    source = Path(__file__).with_suffix(".c")
    flags = ["-std=c99", "-O3", "-fPIC", "-ffp-contract=off",
             "-dynamiclib" if sys.platform == "darwin" else "-shared"]
    signature = repr((sys.platform, platform.machine(), compiler, flags)).encode()
    key = hashlib.sha256(source.read_bytes() + signature).hexdigest()[:20]
    extension = ".dylib" if sys.platform == "darwin" else ".so"
    folder = Path(directory).resolve()
    path = folder / ("riccati_" + key + extension)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=folder) as work:
                output = Path(work) / path.name
                subprocess.run([*compiler, *flags, str(source), "-o", str(output), "-lm"],
                               check=True, capture_output=True, text=True)
                output.replace(path)
        kernel = ctypes.CDLL(str(path)).riccati_backward
    except (OSError, AttributeError, subprocess.CalledProcessError) as exc:
        _kernel = None
        warnings.warn(f"Native Riccati unavailable: {getattr(exc, 'stderr', None) or exc}",
                      RuntimeWarning, stacklevel=2)
        return False
    kernel.argtypes = [ctypes.c_int] * 3 + [ctypes.c_double] + [ctypes.c_void_p] * 9
    kernel.restype = ctypes.c_int
    _kernel = kernel
    return True


def native_ready():
    return _kernel is not None


def backend_counts():
    """Cumulative dispatch counts in this process, including numerical fallbacks."""
    return {"native": _native_calls, "scipy": _fallback_calls}


def _scipy(args):
    global _fallback_calls
    _fallback_calls += 1
    return _fallback(*args)


def iLQR_backward_pass(A_list, B_list, X, U, xg, u_ref, Q, R, alpha, T_star,
                       lm=1e-3, wrap_idx=None):
    """Use the prepared native recursion where supported; return both lists of gains."""
    global _native_calls
    n, m = X.shape[1], U.shape[1]
    args = (A_list, B_list, X, U, xg, u_ref, Q, R, alpha, T_star, lm, wrap_idx)
    kernel = _kernel
    if (kernel is None or (n, m) not in ((4, 2), (12, 4)) or
            X.dtype != np.float64 or U.dtype != np.float64 or
            not 0 < T_star <= min(len(X)-1, len(U), 2**31-1)):
        return _scipy(args)
    terminal = np.asarray(alpha, dtype=float)
    if terminal.ndim == 0:
        terminal = np.eye(n) * float(terminal)
    elif terminal.ndim == 1:
        terminal = np.diag(terminal)
    else:
        terminal = .5 * (terminal + terminal.T)
    # Keep angle arithmetic identical to the NumPy planner.
    errors = X[:T_star+1] - xg
    if wrap_idx:
        errors = np.asarray(errors, dtype=float)
        for j in wrap_idx:
            errors[:, j] = (errors[:, j] + np.pi) % (2*np.pi) - np.pi
    arrays = [np.ascontiguousarray(a, dtype=np.float64) for a in
              (A_list[:T_star], B_list[:T_star], errors, U[:T_star]-u_ref, Q, R, terminal)]
    expected = ((T_star,n,n), (T_star,n,m), (T_star+1,n), (T_star,m),
                (n,n), (m,m), (n,n))
    if any(a.shape != shape or not a.flags.aligned for a, shape in zip(arrays, expected)):
        return _scipy(args)
    steps = np.empty((T_star, m))
    gains = np.empty((T_star, m, n))
    code = kernel(n, m, T_star, lm, *(a.ctypes.data for a in (*arrays, steps, gains)))
    if code:
        # LAPACK and the original retry rule decide nonpositive or marginal pivots.
        return _scipy(args)
    _native_calls += 1
    return list(steps), list(gains), True
