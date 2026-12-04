"""Reuse output storage for the serial request-local interval descriptor."""
import ctypes
import hashlib
import math
from pathlib import Path

import numpy as np

from experiments.strict_latency import interval_bounds as reference


class ReusableBound(reference.BoundModel):
    __slots__ = ("_output", "_output_pointer", "_sizes_fit")

    def __init__(self, source):
        for field in reference.BoundModel.__slots__:
            setattr(self, field, getattr(source, field))
        self._output = (ctypes.c_double * 2)()
        self._output_pointer = ctypes.cast(ctypes.addressof(self._output), reference.DP)
        n, m, h = self._n, self._m, self._cap
        self._sizes_fit = min(n, m) >= 1 and max(h*n*n, h*n*m, h*n, h*m) <= reference.INT_MAX

    def _evaluate(self, model, values, horizon, kind):
        if model is not self._model:
            raise ValueError("Certificate binding belongs to a different frozen model")
        if (not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_))
                or not 1 <= horizon <= self._cap or horizon > reference.INT_MAX):
            raise ValueError("Horizon outside the frozen model")
        h = int(horizon)
        if not self._sizes_fit:
            # Extremely large descriptors may still accept a small requested horizon.
            return super()._evaluate(model, values, horizon, kind)
        array = np.ascontiguousarray(values, dtype=np.float64)
        columns = self._n if kind == "lower" else self._m
        if kind != "floor" and (array.ndim != 2 or array.shape[1] != columns or len(array) < h):
            raise ValueError("Witness or controls do not cover the requested horizon")
        if not np.isfinite(array[:h]).all():
            return reference.CertificateInterval(-np.inf, np.inf, False, "nonfinite witness or controls")
        status = self._functions[kind](h, *self._fixed_args, reference._pointer(array), self._output_pointer)
        lower, upper = self._output
        if status or not (math.isfinite(lower) and math.isfinite(upper) and lower <= upper):
            return reference.CertificateInterval(-np.inf, np.inf, False, reference.STATUS.get(status, "native failure"))
        return reference.CertificateInterval(lower, upper, True, "verified")


class ReusableEngine:
    def __init__(self, source):
        self.source = source
        self.metadata = source.metadata | {
            "output_binding_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "output_binding_lifetime": "Serial immutable-model binding owned by one request",
        }

    def bind(self, model):
        return ReusableBound(self.source.bind(model))


def install(controller):
    controller.verifier.engine = ReusableEngine(controller.verifier.engine)
    controller.metadata["numerical_certificate"] = dict(controller.verifier.engine.metadata)
