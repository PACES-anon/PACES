"""PACES iLQR with an optional compiled streamed QR scan for diagonal weights.

Call prepare_native(build_directory) before measuring latency. Both the original
forward search and the original backward fallback remain available in every run.
"""
from hashlib import sha256
import importlib.util
from itertools import chain, tee
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
import warnings

import numpy as np

if __package__:
    from . import native_backward
    from .prefix_lqr import Result
    from .prefix_v3 import _solve, search as _reference_search
else:
    import native_backward
    from prefix_lqr import Result
    from prefix_v3 import _solve, search as _reference_search


_kernel = None
_counts = {"native": 0, "scipy": 0}


def prepare_native(directory, *, cc=None):
    """Prepare forward QR and backward Riccati before timing. Return both-ready status."""
    global _kernel
    backward_ready = native_backward.prepare_native(directory, cc=cc)
    if sys.platform not in ("darwin", "linux"):
        _kernel = None
        return False
    compiler = shlex.split(cc or os.environ.get("CC") or "cc")
    source = Path(__file__).with_name("compiled_scan.c")
    include = sysconfig.get_paths()["include"]
    flags = ["-O3", "-std=c11", "-fPIC", "-ffp-contract=off", "-I", include]
    flags += ["-bundle", "-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-shared"]
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    key = sha256(source.read_bytes() + repr((platform.machine(), compiler, flags, suffix)).encode())
    folder = Path(directory).resolve()
    path = folder / ("scan_" + key.hexdigest()[:20] + suffix)
    try:
        folder.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with TemporaryDirectory(dir=folder) as scratch:
                temporary = Path(scratch) / path.name
                subprocess.run([*compiler, *flags, str(source), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(path)
        spec = importlib.util.spec_from_file_location("_paces_scan", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _kernel = module.search
    except (OSError, ImportError, subprocess.CalledProcessError) as exc:
        _kernel = None
        warnings.warn(f"Compiled forward QR unavailable: {getattr(exc, 'stderr', None) or exc}",
                      RuntimeWarning, stacklevel=2)
        return False
    return backward_ready


def backend_counts():
    """Number of complete forward searches dispatched to each backend."""
    return _counts.copy()


def _search(x0, stages, min_horizon, price, stopping):
    # This private search only receives the constant H, C and Lr from _solve.
    # Keep consumed stages available until success in case a close decision
    # needs LAPACK/NumPy's reference arithmetic. tee never evaluates a stage twice.
    modes = {"prefix": 0, "time": 1, "off": 2}
    if (_kernel is not None and stopping in modes and min_horizon >= 1
            and min_horizon == int(min_horizon) and np.isfinite(price) and price >= 0):
        first = next(stages, None)
        if first is not None:
            stages = chain((first,), stages)
            n, m = first.B.shape
            if 0 < m <= n <= 16:
                factors = first.H, first.C, first.Lr
                diagonals = [np.ascontiguousarray(f.diagonal()) for f in factors]
                if all(np.array_equal(f, np.diag(d)) for f, d in zip(factors, diagonals)):
                    probe, stages = tee(stages)
                    result = _kernel(probe, x0, n, m, int(min_horizon), modes[stopping],
                                     float(price), *diagonals)
                    if result is not None:
                        _counts["native"] += 1
                        return Result(*result)
    _counts["scipy"] += 1
    return _reference_search(x0, stages, min_horizon, price, stopping=stopping)


def solve_prefix_compiled(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                          *, max_iter, wrap_idx, stopping="prefix", audit_pass=None):
    """Use the existing iLQR implementation with optional compiled forward QR."""
    return _solve(F, x0, goal, u_ref, Q, R, terminal, w, N, T_min, T_max,
                  max_iter=max_iter, wrap_idx=wrap_idx, stopping=stopping,
                  audit_pass=audit_pass, horizon_search=_search)
