"""Frozen first-tick bound API with a contiguous-column forward kernel."""
import hashlib
from pathlib import Path

from experiments.first_tick.native_bounds import NativeBounds as PreviousBounds, _CompactForward
from .column_forward import ForwardBounds


class NativeBounds(PreviousBounds):
    def __init__(self, generated, *, bound_engine="contiguous_columns", **kwargs):
        if bound_engine != "contiguous_columns":
            raise ValueError("The registered dispatch-latency engine is contiguous_columns")
        use_forward = kwargs.pop("use_forward", True)
        super().__init__(generated, bound_engine="multirhs", use_forward=False, **kwargs)
        self.bound_engine = bound_engine
        if use_forward:
            self.forward = _CompactForward(ForwardBounds(generated,
                max_horizon=self.capacity[0], max_states=self.capacity[1],
                max_controls=self.capacity[2], pointer_mode=kwargs.get("pointer_mode", "address")))
        self.metadata = self.metadata | {
            "bound_engine": bound_engine,
            "free_engine": None if self.forward is None else self.forward.metadata,
            "python_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "numerical_contract": "same full bound and witness outputs, fallback and scalar reduction order",
        }
