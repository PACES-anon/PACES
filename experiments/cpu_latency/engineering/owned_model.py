"""Transfer a freshly allocated native linearization into its frozen model.

This private engineering entry point is called only immediately after the
frozen NativeFlight.linearize returns new A/B/d arrays. That implementation
allocates all three with np.empty on every call, retains none, and lends them
to C only synchronously. No writable view is handed to another consumer.

The other model fields still copy. All original validation and arithmetic
remain verbatim in the adopted path. Unexpected representation or aliasing
uses the complete original constructor, rather than weakening its contract.
"""
import itertools

import numpy as np

from experiments.nonlinear_screen.bounds import LocalQuadraticModel

OWNED_FIELDS = ("A", "B", "d")


def can_adopt_linearization(A, B, d, other_fields=()):
    arrays = (A, B, d)
    if not all(type(value) is np.ndarray and value.dtype == np.dtype(np.float64)
               and value.flags.owndata and value.base is None
               and value.flags.c_contiguous and value.flags.aligned
               and value.flags.writeable for value in arrays):
        return False
    if any(np.shares_memory(left, right)
           for left, right in itertools.combinations(arrays, 2)):
        return False
    if any(np.shares_memory(value, other)
           for value in arrays for other in other_fields
           if isinstance(other, np.ndarray)):
        return False
    return True


class _OwnedLinearizationModel(LocalQuadraticModel):
    def __post_init__(self):
        # Same field order, conversions, finite checks and validation as the
        # frozen parent; only the three newly owned arrays omit a copy.
        for field in ("A", "B", "d", "x0", "goal", "q", "r", "qf", "umin", "umax"):
            value = (getattr(self, field) if field in OWNED_FIELDS else
                     np.array(getattr(self, field), dtype=float, copy=True))
            if not np.isfinite(value).all():
                raise ValueError(f"Nonfinite local-model field: {field}")
            value.flags.writeable = False
            object.__setattr__(self, field, value)
        if self.A.ndim != 3 or self.A.shape[0] == 0 or self.A.shape[1] != self.A.shape[2]:
            raise ValueError("Expected A with shape (cap, n, n)")
        cap, n, _ = self.A.shape
        if self.B.ndim != 3 or self.B.shape[:2] != (cap, n):
            raise ValueError("Expected B with shape (cap, n, m)")
        m = self.B.shape[2]
        shapes = {"d": (cap, n), "x0": (n,), "goal": (n,), "q": (n,),
                  "qf": (n,), "r": (m,), "umin": (m,), "umax": (m,)}
        if m == 0 or any(getattr(self, key).shape != shape for key, shape in shapes.items()):
            raise ValueError("Inconsistent local-model dimensions")
        if np.any(self.q <= 0) or np.any(self.qf <= 0) or np.any(self.r <= 0):
            raise ValueError("This conjugate implementation requires positive diagonal weights")
        if np.any(self.umin > self.umax):
            raise ValueError("Empty physical input box")
        if not np.isfinite(self.price) or self.price < 0:
            raise ValueError("Expected a finite nonnegative time price")


def model_from_owned_linearization(A, B, d, x0, goal, q, r, qf, umin, umax, price=.05):
    """Consume fresh native A/B/d; fall back to copying every field otherwise.

    Callers must not retain or expose views of the native arrays before this
    transfer. A/B/d local names in Controller.request are never used again.
    Disjoint ownership is checked here; the call-site/source audit establishes
    their provenance. There is no cache and no cross-request mutable storage.
    """
    rest = (x0, goal, q, r, qf, umin, umax)
    cls = _OwnedLinearizationModel if can_adopt_linearization(A, B, d, rest) else LocalQuadraticModel
    return cls(A, B, d, *rest, price)
