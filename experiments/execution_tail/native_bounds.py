"""Reference, prepared and dimension-specialized implementations of one bound.

The prepared free-only path skips data movement and face construction when all
requested free witnesses are valid. Failed forward proposals still take the
original Riccati fallback. No candidate, tolerance or guard is changed.
"""
import hashlib
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.nonlinear_screen import bounds
from experiments.runtime_tail.native_bounds import NativeBounds as ReferenceBounds
from experiments.runtime_tail.native_bounds import SOURCE
from .native_forward import ForwardBounds, compile_specialized

ENGINES = ('reference', 'prepared', 'specialized')


class NativeBounds(ReferenceBounds):
    def __new__(cls, generated, *, bound_engine='prepared', **kwargs):
        if bound_engine not in ENGINES:
            raise ValueError('Unknown bound implementation')
        if bound_engine == 'reference':
            kwargs.setdefault('stop_on_exclusion', False)
            instance = ReferenceBounds(generated, **kwargs)
            instance.metadata = instance.metadata | {'bound_engine':'reference'}
            return instance
        return super().__new__(cls)

    def __init__(self, generated, *, bound_engine='prepared', face_passes=2,
                 face_tolerance=2e-5, max_horizon=60, max_states=12, max_controls=4,
                 use_forward=True, stop_on_exclusion=False, pointer_mode='address'):
        super().__init__(generated, face_passes=face_passes, face_tolerance=face_tolerance,
                         max_horizon=max_horizon, max_states=max_states, max_controls=max_controls,
                         use_forward=False, stop_on_exclusion=stop_on_exclusion, pointer_mode=pointer_mode)
        self.bound_engine = bound_engine
        self.specialized_function = None
        self.specialized_library = None
        specialization = None
        if use_forward:
            self.forward = ForwardBounds(generated, max_horizon=max_horizon,
                                         max_states=max_states, max_controls=max_controls,
                                         pointer_mode=pointer_mode, specialized=bound_engine == 'specialized')
        if bound_engine == 'specialized':
            self.specialized_library, self.specialized_function, specialization = compile_specialized(
                SOURCE, 'ns_riccati_bounds', generated)
            self.specialized_function.argtypes = self.function.argtypes
            self.specialized_function.restype = self.function.restype
        self.metadata = self.metadata | {
            'bound_engine':bound_engine, 'specialization':specialization,
            'free_only_preparation':'skip C face initialization only when passes=0 and every requested free witness is valid',
            'free_engine':None if self.forward is None else self.forward.metadata,
            'python_source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}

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
        cached_free_only = passes == 0 and all(int(h) in self._free_cache for h in hs)
        if cached_free_only:
            # The original C call only copied U and initialized unused faces.
            # Outputs and all numerical work counters are exactly its result.
            for i, h in enumerate(hs):
                outputs[0][i], outputs[1][i], _ = self._free_cache[int(h)]
                free_cached[i] = 1
            outputs[2].fill(-np.inf)
            status.fill(0); counts.fill(0); solves.fill(0); stages.fill(0)
        else:
            free_controls = np.empty((len(hs), cap, m), dtype=np.float64)
            for i, h in enumerate(hs):
                if int(h) in self._free_cache:
                    outputs[0][i], outputs[1][i], controls = self._free_cache[int(h)]
                    free_controls[i, :h] = controls
                    free_cached[i] = 1
            function = (self.specialized_function if self.specialized_function is not None and (n,m) == (12,4)
                        else self.function)
            rc = function(cap, n, m, len(hs), self._integer(hs), *map(self._double, arrays),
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
