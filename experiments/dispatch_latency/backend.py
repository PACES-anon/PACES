"""Unchanged SQP policy in the attested, process-isolated AVX runtime.

The runtime target affects both proposal QPs and exact/GN refinement. All
compared current Full/PACES/fixed arms must use this same target. Previous
GENERIC results belong to another process and are audited numerically.
"""
from experiments.refinement_latency.backend import (
    COLD_OPTIONS, QP_WARM_START_CONTRACT, Refiner as ReferenceRefiner,
    verify_cold_contract, warm_options,
)
from .runtime import verify_runtime


class Refiner(ReferenceRefiner):
    def __init__(self, *args, **kwargs):
        verify_runtime("AVX", require_loaded=False)
        super().__init__(*args, **kwargs)
        attestation = verify_runtime("AVX", require_loaded=True)
        self.metadata["isolated_runtime"] = attestation
        self.metadata["compiled_generated_c"]["dependency_policy"] = (
            "pinned commits; HPIPM AVX auxiliary kernels in separate process; "
            "same current Full/PACES/fixed runtime")
        if self.fallback is not None:
            self.fallback.metadata["isolated_runtime"] = attestation
