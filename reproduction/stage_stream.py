"""On-demand Jacobian reuse for a single fixed deterministic dynamics model."""
from collections import OrderedDict
from operator import index

import numpy as np


class StageJacobianCache:
    """Memoize evaluate(x, u) -> (A, B) for one autonomous nonlinear solve.

    The derivative routine and its parameters (including a differencing step, if
    used) must remain fixed over this object's lifetime. Use a separate instance
    if a model depends on a stage index, time, or another context that changes.
    Requests match only when both vectors' types, shapes and component bits match.

    The returned matrices are read-only snapshots. Reuse of input or output
    buffers by the caller or derivative routine cannot modify stored entries.
    Capacity zero disables reuse. No model evaluation occurs until a request.
    """

    def __init__(self, evaluate, *, max_entries=256):
        self._evaluate = evaluate
        self._capacity = index(max_entries)
        if self._capacity < 0:
            raise ValueError("max_entries must be nonnegative")
        self._entries = OrderedDict()
        self.queries = 0
        self.evaluations = 0
        self.hits = 0

    @staticmethod
    def _vector_key(vector):
        return vector.dtype.str, vector.shape, vector.tobytes()

    @staticmethod
    def _snapshot(matrix, expected_shape):
        arr = np.asarray(matrix)
        if arr.shape != expected_shape or arr.dtype.kind not in "fiu":
            raise ValueError(f"Expected a real Jacobian with shape {expected_shape}")
        # bytes keeps the base immutable even if a caller tries setflags(write=True).
        return np.frombuffer(arr.tobytes(), dtype=arr.dtype).reshape(expected_shape)

    def __call__(self, x, u):
        x, u = np.asarray(x), np.asarray(u)
        if x.ndim != 1 or u.ndim != 1 or x.dtype.kind not in "fiu" or u.dtype.kind not in "fiu":
            raise ValueError("Expected real state and control vectors")
        self.queries += 1
        if self._capacity:
            key = self._vector_key(x), self._vector_key(u)
            cached = self._entries.get(key)
            if cached is not None:
                self._entries.move_to_end(key)
                self.hits += 1
                return cached

        self.evaluations += 1
        a, b = self._evaluate(x, u)
        jacobians = self._snapshot(a, (x.size, x.size)), self._snapshot(b, (x.size, u.size))
        if self._capacity:
            self._entries[key] = jacobians
            if len(self._entries) > self._capacity:
                self._entries.popitem(last=False)
        return jacobians
