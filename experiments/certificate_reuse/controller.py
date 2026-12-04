"""Reuse model bindings inside the unchanged verified controller.

The parent owns the canonical QP, search order, witnesses, interval budgets,
SQP initialization, tolerances and recovery. Only its verifier is substituted.
Every binding is built lazily inside an existing floor/lower/upper timer and
released at request exit. No numerical bound or witness is cached across inputs.
"""
from copy import deepcopy
from time import perf_counter_ns

from experiments.numerical_certification import controller as reference
from . import interval_bounds


class RequestVerifier:
    """Serial request-local adapter; binding work remains inside certificate time."""

    def __init__(self, engine):
        self.engine = engine
        self.begin()

    def begin(self):
        self._model = self._bound = None
        self.bindings = self.calls = self.cache_hits = self.binding_ns = 0

    def _select(self, model):
        self.calls += 1
        if self._model is model and self._bound is not None:
            self.cache_hits += 1
            return self._bound
        # Do not retain a previous descriptor if construction of the next fails.
        self._model = self._bound = None
        tick = perf_counter_ns()
        try:
            bound = self.engine.bind(model)
        finally:
            self.binding_ns += perf_counter_ns()-tick
        self._model, self._bound = model, bound
        self.bindings += 1
        return bound

    def lower(self, model, witness, horizon=None):
        return self._select(model).lower(model, witness, horizon)

    def upper(self, model, controls):
        return self._select(model).upper(model, controls)

    def floor(self, model, horizon):
        return self._select(model).floor(model, horizon)

    def finish(self):
        diagnostic = {
            "model_bindings": self.bindings, "certificate_calls": self.calls,
            "binding_cache_hits": self.cache_hits, "binding_ns": self.binding_ns,
            "binding_timing": "nested inside the first certificate evaluation; not additive",
            "scope": "current request and exact immutable model identity only",
            "cross_request_bound_cache": False,
        }
        self._model = self._bound = None
        return diagnostic


class Controller(reference.Controller):
    def __init__(self, mode, config, generated):
        super().__init__(mode, config, generated)
        engine = interval_bounds.prepare(generated)
        self.verifier = RequestVerifier(engine)
        self.metadata.update(
            study="Endpoint-preserving strict certificate model reuse",
            numerical_certificate=deepcopy(engine.metadata),
            certificate_reuse={
                "binding_lifetime": "one request; created inside certificate timer",
                "numerical_cache": "none; no cross-input bound or witness reuse",
                "unchanged": ["canonical candidate calls", "horizon ordering",
                              "witness generation", "interval check budget",
                              "SQP initialization and solver settings", "recovery"],
            })

    def request(self, state, elapsed_stages=4):
        began = perf_counter_ns()
        self.verifier.begin()
        try:
            result = super().request(state, elapsed_stages)
        finally:
            diagnostic = self.verifier.finish()
        result["certificate_reuse"] = diagnostic
        for trace in result.get("search_trace", []):
            trace["certificate_engine"] = "outward_binary64_model_reuse"
        # Keep both the request timer and the outer complete-queue timer honest:
        # adapter reset, binding release and diagnostics are never subtracted.
        result["wall_ns"] = perf_counter_ns()-began
        return result


def make_controller(mode, config, generated):
    from pathlib import Path
    if mode not in ("full", "paces"):
        raise ValueError("Certificate reuse compares verified Full and PACES only")
    return Controller(mode, config, Path(generated)/"shared")
