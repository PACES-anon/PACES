"""Retain already-computed native dual proposals for strict validation.

The frozen forward kernel writes multipliers even on its compact path. This
adapter copies those outputs immediately, before its serial scratch can be
reused. It performs no additional solve, rollout or adjoint reconstruction.
The retained values are proposals only: the original-model interval verifier
must validate every lower bound before any candidate can be excluded.
"""
import hashlib
from pathlib import Path

import numpy as np

from experiments.first_tick.native_forward import ForwardBounds
from experiments.nonlinear_screen.bounds import LocalQuadraticModel


class _ForwardCapture:
    """Serial adapter; copies belong to one exact immutable model identity."""

    def __init__(self, forward):
        self.forward = forward
        self.engine = forward.engine
        self.metadata = dict(forward.metadata)
        self.metadata["strict_native_witness_reuse"] = {
            "python_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "source": "existing multirhs native multiplier output",
            "ownership": "independent read-only copies; same immutable model only",
            "certification": "none here; original-box outward interval check required",
            "extra_native_evaluations": 0,
        }
        self.clear()

    def clear(self):
        self.model = None
        self.multipliers = {}
        self.capture_error = None
        self.captured = self.hits = self.misses = 0

    def bind_model(self, model, arrays, pointers):
        self.forward.bind_model(model, arrays, pointers)

    def evaluate(self, model, horizons):
        # The original method validates dimensions and model types. A failed
        # native call must not leave a proposal from an earlier invocation.
        targets = list(horizons)
        if self.model is not model:
            self.clear()
            self.model = model
        for h in targets:
            self.multipliers.pop(int(h), None)
        result = self.forward.evaluate(model, targets)
        self.capture_error = None
        try:
            if not isinstance(model, LocalQuadraticModel):
                raise TypeError("Expected an immutable local quadratic model")
            cap, n = model.cap, len(model.q)
            expected = len(targets)*cap*n
            scratch = self.engine._multiplier_scratch
            status = np.asarray(result["status"])
            if scratch.ndim != 1 or len(scratch) < expected or status.shape != (len(targets),):
                raise ValueError("Native multiplier layout differs from the frozen interface")
            packed = scratch[:expected].reshape(len(targets), cap, n)
            for i, h in enumerate(targets):
                h = int(h)
                if status[i] != 0:
                    continue
                value = packed[i, :h]
                if value.shape != (h, n) or not np.isfinite(value).all():
                    continue
                owned = value.copy(order="C")
                owned.flags.writeable = False
                self.multipliers[h] = owned
                self.captured += 1
        except (ArithmeticError, AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            # Retention is optional. Keep the original free-controls result so
            # search can reconstruct a witness or simply enumerate candidates.
            for h in targets:
                self.multipliers.pop(int(h), None)
            self.capture_error = f"{type(exc).__name__}: {exc}"
        return result


def install_native_witnesses(bounder):
    """Install once at controller preparation; return whether supported.

    No kernel is compiled or numerically evaluated here. Unsupported bounders
    retain their original behavior; callers then use the legacy proposal path.
    """
    if bounder is None:
        return False
    forward = getattr(bounder, "forward", None)
    if isinstance(forward, _ForwardCapture):
        return True
    if not isinstance(getattr(forward, "engine", None), ForwardBounds):
        return False
    capture = _ForwardCapture(forward)
    bounder.forward = capture
    if isinstance(getattr(bounder, "metadata", None), dict):
        bounder.metadata = dict(bounder.metadata) | {
            "strict_native_witness_reuse": capture.metadata["strict_native_witness_reuse"]}
    return True


def free_witness(bounder, model, horizon):
    """Return an owned native proposal, or None for a safe legacy fallback.

    A matching free-control cache entry confirms that the original bounder
    accepted the forward result. This function never returns a lower bound.
    Its returned multiplier still requires strict interval verification.
    """
    if not isinstance(horizon, (int, np.integer)) or isinstance(horizon, (bool, np.bool_)):
        raise ValueError("Expected an integer horizon")
    capture = getattr(bounder, "forward", None)
    if not isinstance(capture, _ForwardCapture):
        return None
    if (capture.model is not model
            or getattr(bounder, "_cache_model", None) is not model
            or int(horizon) not in getattr(bounder, "_free_cache", {})):
        capture.misses += 1
        return None
    proposal = capture.multipliers.get(int(horizon))
    if proposal is None:
        capture.misses += 1
    else:
        capture.hits += 1
    return proposal


def release_native_witnesses(bounder):
    """Release request-local copies and return diagnostic counters.

    Call inside the complete request's finally/timing boundary. The adapter
    remains installed, while the next request receives no numerical cache.
    """
    capture = getattr(bounder, "forward", None)
    if not isinstance(capture, _ForwardCapture):
        return {"installed": False, "captured": 0, "hits": 0, "misses": 0}
    result = {"installed": True, "captured": capture.captured, "hits": capture.hits,
              "misses": capture.misses, "capture_error": capture.capture_error,
              "additional_native_solves": 0, "scope": "current immutable model/request"}
    capture.clear()
    return result
