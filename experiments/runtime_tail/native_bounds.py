"""Native Riccati proposals repriced as valid local-QP dual lower bounds.

Construct outside request timing. All model-dependent Riccati work, active-face
proposals and dual evaluation happen inside ``evaluate`` and must be timed.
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

SOURCE = Path(__file__).resolve().parents[1]/"tail_latency"/"screening_bounds.c"
DP = ct.POINTER(ct.c_double)
IP = ct.POINTER(ct.c_int)


def _double(array):
    return ct.cast(array.ctypes.data, DP)

def _legacy_double(array):
    return array.ctypes.data_as(DP)


def _integer(array):
    return ct.cast(array.ctypes.data, IP)

def _legacy_integer(array):
    return array.ctypes.data_as(IP)


class NativeBounds:
    """Serial workspace; online free witnesses survive only one model identity.

    Instances are deliberately not thread-safe. Never share a single workspace
    between concurrent planning calls. No archived query answers are stored.
    """

    def __init__(self, generated, *, face_passes=2, face_tolerance=2e-5,
                 max_horizon=60, max_states=12, max_controls=4, use_forward=True,
                 stop_on_exclusion=True, pointer_mode="address"):
        if pointer_mode not in ("legacy", "address"):
            raise ValueError("Unknown native pointer mode")
        self.pointer_mode = pointer_mode
        self._double = _double if pointer_mode == "address" else _legacy_double
        self._integer = _integer if pointer_mode == "address" else _legacy_integer
        if not isinstance(face_passes, int) or face_passes < 0:
            raise ValueError("face_passes must be a nonnegative integer")
        if not np.isfinite(face_tolerance) or face_tolerance < 0:
            raise ValueError("Invalid face-detection tolerance")
        self.face_passes, self.face_tolerance = face_passes, float(face_tolerance)
        self.stop_on_exclusion = bool(stop_on_exclusion)
        self.capacity = (int(max_horizon), int(max_states), int(max_controls))
        if min(self.capacity) < 1:
            raise ValueError("Invalid workspace capacity")
        cap, n, m = self.capacity
        size = ((cap+1)*n + cap*m + cap*m*n + cap*m + cap*n
                + 3*n*n + 3*m*n + m*m + 4*n + 3*m)
        self.workspace = np.empty(size, dtype=np.float64)
        self.iworkspace = np.empty(cap*m+m, dtype=np.int32)
        self._cache_model = None
        self._free_cache = {}
        self.forward = None
        if use_forward:
            from .native_forward import ForwardBounds
            self.forward = ForwardBounds(generated, max_horizon=max_horizon,
                                         max_states=max_states, max_controls=max_controls, pointer_mode=pointer_mode)
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise RuntimeError("A C compiler is required for the new bounds engine")
        version = subprocess.check_output([compiler, "--version"], text=True).splitlines()[0]
        flags = ["-O3", "-std=c11", "-ffp-contract=off", "-fPIC",
                 "-dynamiclib" if sys.platform == "darwin" else "-shared"]
        source_hash = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
        key = hashlib.sha256((source_hash+compiler+version+repr(flags)).encode()).hexdigest()
        directory = Path(generated).resolve()/"native_bounds"
        directory.mkdir(parents=True, exist_ok=True)
        library = directory/f"riccati_bounds_{key[:20]}{'.dylib' if sys.platform == 'darwin' else '.so'}"
        if not library.exists():
            temporary = library.with_name(f".{library.name}.{os.getpid()}.tmp")
            try:
                subprocess.run([compiler, *flags, str(SOURCE), "-o", str(temporary), "-lm"],
                               check=True, capture_output=True, text=True)
                temporary.replace(library)
            finally:
                temporary.unlink(missing_ok=True)
        self.library = ct.CDLL(str(library))
        self.function = self.library.ns_riccati_bounds
        self.function.argtypes = ([ct.c_int]*4 + [IP] + [DP]*10
                                  + [ct.c_double, ct.c_int, DP, ct.c_int, ct.c_double, ct.c_double]
                                  + [IP, DP] + [DP]*3 + [IP]*4
                                  + [DP, ct.c_size_t, IP, ct.c_size_t])
        self.function.restype = ct.c_int
        self.metadata = {"pointer_mode":pointer_mode,
                         "pointer_lifetime":"synchronous call; local/model/output/workspace owners remain live",
            "engine": "native LTV Riccati witnesses with original-box dual repricing",
            "scope": "one frozen affine SQP family; no global nonlinear bound",
            "source_sha256": source_hash,
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "compiler": compiler, "compiler_version": version, "compiler_flags": flags,
            "library_sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
            "face_passes": face_passes, "face_tolerance": face_tolerance,
            "stop_on_exclusion": self.stop_on_exclusion,
            "early_stop_exclusion_relative_margin": 1e-7,
            "early_stop_downward_relative_guard": 1e-10,
            "workspace_capacity": self.capacity,
            "cache_scope": "free witnesses computed online for this exact immutable model object only",
            "free_engine": None if self.forward is None else self.forward.metadata,
            "numeric_guard": "empirical downward 1e-10 relative; no interval enclosure",
        }

    def evaluate(self, model, horizons, seed_controls=None, *, face_passes=None, incumbent=None):
        began = perf_counter_ns()
        if not isinstance(model, bounds.LocalQuadraticModel):
            raise TypeError("Expected a validated immutable LocalQuadraticModel")
        passes = self.face_passes if face_passes is None else face_passes
        cutoff = np.inf
        if incumbent is not None:
            incumbent = float(incumbent)
            if not np.isfinite(incumbent):
                raise ValueError("Incumbent must be finite")
            if self.stop_on_exclusion:
                cutoff = incumbent+1e-7*max(1., abs(incumbent))
        if not isinstance(passes, int) or passes < 0:
            raise ValueError("face_passes must be a nonnegative integer")
        if self._cache_model is not model:
            self._cache_model = model
            self._free_cache.clear()
        targets = list(horizons)
        if not targets or any(not isinstance(h, (int, np.integer)) for h in targets):
            raise ValueError("Expected a nonempty integer horizon list")
        hs = np.ascontiguousarray(targets, dtype=np.int32)
        cap, n, m = model.cap, len(model.q), len(model.r)
        if (cap > self.capacity[0] or n > self.capacity[1] or m > self.capacity[2]
                or np.any(hs < 1) or np.any(hs > cap)):
            raise ValueError("Model or horizons exceed the prepared workspace")
        arrays = [np.ascontiguousarray(getattr(model, key), dtype=np.float64)
                  for key in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax")]
        if seed_controls is None:
            seed = np.empty((0, m), dtype=np.float64)
        else:
            seed = np.ascontiguousarray(seed_controls, dtype=np.float64)
            if (seed.ndim != 2 or seed.shape[1] != m or len(seed) > cap
                    or not np.isfinite(seed).all()):
                raise ValueError("Invalid active-face seed controls")
        prior_cache_hits = sum(int(h) in self._free_cache for h in hs)
        missing = sorted({int(h) for h in hs if int(h) not in self._free_cache})
        forward_counters, forward_error, forward_status, forward_ns = {}, None, [], 0
        if missing and self.forward is not None:
            tick = perf_counter_ns()
            try:
                forwarded = self.forward.evaluate(model, missing)
                forward_counters = forwarded["counters"]
                forward_status = forwarded["status"].tolist()
                for i, h in enumerate(missing):
                    if (forwarded["status"][i] == 0
                            and np.isfinite(forwarded["raw_free_lower"][i])
                            and np.isfinite(forwarded["raw_box_dual"][i])):
                        self._free_cache[h] = (float(forwarded["raw_free_lower"][i]),
                                               float(forwarded["raw_box_dual"][i]),
                                               forwarded["free_controls"][i].copy())
            except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
                # The separate Riccati proposal remains a usable fallback.
                forward_error = f"{type(exc).__name__}: {exc}"
            forward_ns = perf_counter_ns()-tick
        outputs = [np.empty(len(hs), dtype=np.float64) for _ in range(3)]
        status, counts = np.empty(len(hs), dtype=np.int32), np.empty(len(hs), dtype=np.int32)
        solves, stages = np.empty(len(hs), dtype=np.int32), np.empty(len(hs), dtype=np.int32)
        free_cached = np.zeros(len(hs), dtype=np.int32)
        free_controls = np.empty((len(hs), cap, m), dtype=np.float64)
        for i, h in enumerate(hs):
            if int(h) in self._free_cache:
                outputs[0][i], outputs[1][i], controls = self._free_cache[int(h)]
                free_controls[i, :h] = controls
                free_cached[i] = 1
        rc = self.function(cap, n, m, len(hs), self._integer(hs), *map(self._double, arrays),
                           float(model.price), len(seed), self._double(seed), passes,
                           self.face_tolerance, cutoff, self._integer(free_cached), self._double(free_controls),
                           *map(self._double, outputs), self._integer(status), self._integer(counts),
                           self._integer(solves), self._integer(stages),
                           self._double(self.workspace), len(self.workspace),
                           self._integer(self.iworkspace), len(self.iworkspace))
        if rc:
            raise ArithmeticError(f"Native lower-bound interface failed with status {rc}")
        for i, h in enumerate(hs):
            if not free_cached[i] and not status[i] & 1:
                self._free_cache[int(h)] = (float(outputs[0][i]), float(outputs[1][i]),
                                            free_controls[i, :h].copy())
        free, boxed, face = (bounds.guarded(value) for value in outputs)
        # Every retained item is one independently repriced Lagrangian, so use
        # maximum; these overlapping state/input costs must never be added.
        values = np.maximum.reduce([free, boxed, face])
        return {"horizons": hs, "values": values, "max_bound": values,
                "free_lower": free, "box_dual": boxed, "face_dual": face,
                "status": status, "active_faces": counts,
                "free_cache_hits": prior_cache_hits,
                "forward_seeded_horizons": int(np.sum(free_cached))-prior_cache_hits,
                "forward_counters": forward_counters,
                "forward_attempts": int(bool(missing) and self.forward is not None),
                "forward_error": forward_error, "forward_status": forward_status,
                "forward_ns": forward_ns,
                "riccati_solves_by_horizon": solves, "riccati_stages_by_horizon": stages,
                "riccati_solves": int(np.sum(solves)), "riccati_stages": int(np.sum(stages)),
                "wall_ns": perf_counter_ns()-began,
                "face_passes": passes}
