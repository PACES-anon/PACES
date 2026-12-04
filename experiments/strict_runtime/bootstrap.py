"""Populate the search's free-witness cache without constructing unused public result fields."""

from hashlib import sha256
from pathlib import Path
from types import FunctionType, SimpleNamespace

import numpy as np

from experiments.strict_latency import search as frozen
from experiments.nonlinear_screen.bounds import LocalQuadraticModel
from experiments.shared_face.engineering.bounder import NativeBounds

EXPECTED_SEARCH = "395f6e5ecc4055df96e26b33657d9b4b4a420592612f7dc562c08b2ad760353f"


def populate(bounder, model, horizons):
    """Take the common native-success path. Delegate the general API and its Riccati fallback."""
    targets = tuple(horizons)
    if (
        type(bounder) is not NativeBounds
        or type(model) is not LocalQuadraticModel
        or not targets
        or any(type(h) is not int for h in targets)
        or list(targets) != sorted(set(targets))
        or not 1 <= targets[0] <= targets[-1] <= model.cap <= bounder.capacity[0]
        or len(model.q) > bounder.capacity[1]
        or len(model.r) > bounder.capacity[2]
        or bounder.forward is None
        or bounder._cache_model is model
    ):
        bounder.evaluate(model, targets, face_passes=0)
        return
    # The reference model is immutable throughout its serial request. Bind precisely
    # the same original arrays and pointers before the same forward operation.
    bounder._cache_model = model
    cache = bounder._free_cache
    cache.clear()
    bounder._model_arrays(model)
    try:
        raw = bounder.forward.evaluate(model, targets)
        for i, horizon in enumerate(targets):
            free = float(raw["raw_free_lower"][i])
            proxy = float(raw["raw_box_dual"][i])
            if not raw["status"][i] and np.isfinite(free) and np.isfinite(proxy):
                cache[horizon] = free, proxy, raw["free_controls"][i].copy()
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError):
        # The original public method also continues with valid cache entries.
        pass
    if len(cache) != len(targets):
        # The one original forward attempt just ran. Preserve its valid rows and
        # let the public method perform Riccati recovery for exactly the missing
        # rows. This instance is owned by one serialized worker.
        forward = bounder.forward
        bounder.forward = None
        try:
            bounder.evaluate(model, targets, face_passes=0)
        finally:
            bounder.forward = forward


class _FreeSearchView:
    """Private receiver of the search's free-only, side-effect-only evaluate call."""

    __slots__ = ("source",)

    def __init__(self, source):
        self.source = source

    def __getattr__(self, name):
        return getattr(self.source, name)

    def evaluate(self, model, targets, *, face_passes):
        if face_passes != 0:
            raise RuntimeError("Unreviewed use of private free-proposal view")
        populate(self.source, model, targets)


def _search(model, pool, horizons, seed, mode, gain, bounder, **options):
    return frozen.search(model, pool, horizons, seed, mode, gain, _FreeSearchView(bounder), **options)


def _request_code():
    original = frozen.Controller._request
    env = dict(original.__globals__, screening=SimpleNamespace(search=_search))
    request = FunctionType(
        original.__code__,
        env,
        original.__name__,
        original.__defaults__,
        original.__closure__,
    )
    request.__kwdefaults__ = original.__kwdefaults__
    return request


class LeanController(frozen.Controller):
    _request = _request_code()


def install(controller):
    if type(controller) is not frozen.Controller or type(controller.bounder) is not NativeBounds:
        raise ValueError("Unexpected strict PACES controller or bounder")
    if sha256(Path(frozen.__file__).read_bytes()).hexdigest() != EXPECTED_SEARCH:
        raise ValueError("The private free-only call sites need a new source review")
    # The subclass has the same instance layout and replaces only the class-bound
    # request dispatcher. Native capsule and OCP ownership remain with this object.
    controller.__class__ = LeanController
    controller.metadata["compact_free_proposals"] = dict(
        reviewed_search_sha256=EXPECTED_SEARCH,
        kernel="same multirhs forward, same original-box outward repricing",
        fallback="legacy Riccati path on failed native proposal",
        gc_policy_changed=False,
    )
