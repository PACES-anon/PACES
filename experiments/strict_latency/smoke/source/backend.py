"""Static Python ownership compaction; no SQP arithmetic or option changes.

The reviewed adapter keeps every original native capsule, destructor and full
solver-options object. Only the construction-time Python formulation is released
after solver setup. This is not a GC policy intervention: no collection, freeze,
threshold change or off-clock per-request cleanup is performed.
"""
import gc
import hashlib
from pathlib import Path

from experiments.algorithm_confirmation.engineering import runtime_ocp


REVIEWED_SOURCE_SHA256 = "1058799e52890ec78858b4b08f944acb46a6afecb88b78502ecff8c951c85a00"


def source_binding():
    path = Path(runtime_ocp.__file__)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != REVIEWED_SOURCE_SHA256:
        raise ValueError("Reviewed runtime-ownership implementation changed")
    return {
        "reviewed_module": "experiments.algorithm_confirmation.engineering.runtime_ocp",
        "reviewed_source_sha256": digest,
        "adapter_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "pinned_solver_python_sha256": runtime_ocp.PINNED_SOLVER_SHA256,
    }


def install_runtime_ownership(controller):
    """Prepare a serial controller offline while retaining its native owners.

    All original owners are validated before mutation by the source-pinned
    implementation. Retain the same complete options *objects*, not reconstructed
    option dictionaries. The existing native request, reset, exact/GN retry and
    destructor paths are unchanged. Identity and fallback admission are separate
    recorded experiments; this function makes no latency claim.
    """
    binding = source_binding()
    if "strict_latency_ownership" in controller.metadata:
        raise ValueError("Runtime ownership is already installed")
    before_gc = (gc.isenabled(), gc.get_threshold())
    if not before_gc[0]:
        raise ValueError("The strict latency study requires ordinary enabled GC")
    interfaces = runtime_ocp.raw_interfaces(controller)
    owners = [(name, io, io._solver, io._solver.ocp.solver_options)
              for name, io in interfaces]
    # The reviewed implementation validates every exact and fallback owner
    # before detaching any formulation. It does not touch native memory.
    previous_metadata = runtime_ocp.compact_controller(controller)
    for name, io, owner, options in owners:
        if (not isinstance(io._solver, runtime_ocp.RuntimeSolver)
                or io._solver._owner is not owner
                or io._solver.ocp.solver_options is not options):
            raise RuntimeError("Original native owner/options not retained: " + name)
    if before_gc != (gc.isenabled(), gc.get_threshold()):
        raise RuntimeError("Static ownership preparation changed GC policy")
    metadata = {
        **binding,
        "owners": [name for name, _, _, _ in owners],
        "native_owner_and_options_identity_preserved": True,
        "prepared": "post-construction, before input-dependent requests",
        "preserved": previous_metadata["preserved"],
        "released": previous_metadata["released"],
        "request": previous_metadata["request"],
        "gc_policy_unchanged": True,
        "scope": "Python formulation lifetime only; complete native solve and validation remain timed",
        "admission": "Require independent same-input exact/GN identity and measured full-request timing",
    }
    controller.metadata["strict_latency_ownership"] = metadata
    return metadata
