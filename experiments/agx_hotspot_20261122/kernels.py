"""Declared kernel-only variants for the unchanged seven-horizon ARM replay.

Importing this module and obtaining bindings needs only the Python standard
library. Numerical modules and native libraries are loaded only by ``install``
inside controller preparation, before any measured request.
"""
from copy import deepcopy
import gc
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VARIANTS = ("reference", "interval", "proposal")
HORIZONS = (30, 35, 40, 45, 50, 55, 60)

# The historical numerical closure is separately checked by the replay. These
# are all files introduced by this adapter or additionally reused by its two
# candidates, including the C includes reached by the interval translation.
SOURCES = (
    "experiments/agx_hotspot_20261122/kernels.py",
    "experiments/agx_hotspot_20261122/worker.py",
    "experiments/hover_p95/backend.py",
    "experiments/hover_p95/interval.c",
    "experiments/hover_p95/forward.c",
    "experiments/hover_p95_acyclic/backend.py",
    "experiments/hover_p95_acyclic/binding.py",
    "experiments/hover_p95_acyclic/adjoints.c",
    "experiments/hover_p95_acyclic/inverse.c",
    "experiments/strict_runtime/paired_lower.c",
    "experiments/strict_latency/interval_bounds.c",
)


def _variant(value):
    if value not in VARIANTS:
        raise ValueError("Unknown AGX kernel variant: " + str(value))
    return value


def source_paths():
    """Absolute paths; no runtime discovery or numerical import is needed."""
    return tuple(ROOT / name for name in SOURCES)


def source_manifest():
    """Relative paths and current file hashes for the pre-run registration."""
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sorted(SOURCES)}


def source_identity():
    return source_manifest()


def binding(variant="reference"):
    """Portable declaration, also embedded in each candidate's setup metadata."""
    variant = _variant(variant)
    change = {
        "reference": "Unmodified registered native worker; no factory or kernel hook",
        "interval": "Four-coordinate outward lower/upper evaluator and acyclic request-local output buffer; original proposal kernel",
        "proposal": "Four-coordinate outward lower/upper evaluator, specialized batched-adjoint free proposals and acyclic request-local output buffer",
    }[variant]
    return {
        "schema": 1,
        "variant": variant,
        "sources": source_manifest(),
        "change": change,
        "candidate_horizons": list(HORIZONS),
        "worker": "experiments.gc_lifetime_confirmation.run._engine.worker",
        "timer": "experiments.first_tick.run.timed_request",
        "proof_scope": "Every exclusion still requires strict outward interval separation on the current frozen model; unresolved candidates retain canonical enumeration",
        "unchanged": ["full seven-horizon domain", "canonical candidate QP",
                      "verified feasible-upper ranking and ties", "SQP seeds and options",
                      "exact/Gauss-Newton fallback", "constraints and residual tolerance",
                      "complete motor-queue validation", "timer and post-reply cleanup",
                      "ordinary GC settings"],
        "proposal_roundoff": ("Only free multiplier proposals may differ at low-order bits; they are never accepted without the unchanged strict interval verification"
                              if variant == "proposal" else "Original proposal computation retained"),
        "cross_request_numerical_cache": False,
        "acceptance": "Require original numerical checks and bitwise horizon, objective and complete raw/recovered output identity against unmodified Full and PACES on every registered input",
    }


def install(controller, generated, variant):
    """Attach one candidate to a fresh strict PACES without changing policy.

    The reference variant is an exact no-op, including metadata. The worker
    does not call this function for reference processes. No acquisition or
    SecondReleaseController implementation is imported here.
    """
    variant = _variant(variant)
    if variant == "reference":
        return controller

    from experiments.strict_runtime.bootstrap import LeanController
    if type(controller) is not LeanController or controller.mode != "paces":
        raise ValueError("AGX kernel candidates require the original strict LeanController")
    if tuple(controller.horizons) != HORIZONS:
        raise ValueError("AGX kernel candidates must retain all seven registered horizons")
    if "agx_hotspot" in controller.metadata:
        raise ValueError("AGX kernel adapter already installed")

    before_gc = (gc.isenabled(), gc.get_threshold())
    if not before_gc[0]:
        raise ValueError("Ordinary garbage collection must remain enabled")
    config = deepcopy(controller.config)
    flags = (controller.verification_max_checks, controller.cold_bootstrap,
             controller.schedule_enabled, controller.native_witness)
    pool, native, bounder = controller.pool, controller.native, controller.bounder
    refiners = dict(controller.refiners)
    forward_function = controller.bounder.forward.engine.function
    generated = Path(generated)

    if variant == "interval":
        from experiments.certificate_reuse.controller import RequestVerifier
        from experiments.hover_p95.backend import FourBounds
        from experiments.hover_p95_acyclic.binding import install as install_binding
        engine = FourBounds(controller.verifier.engine, generated)
        controller.verifier = RequestVerifier(engine)
        install_binding(controller)
    else:
        from experiments.hover_p95_acyclic.backend import install as install_proposal
        replacement = install_proposal(controller, generated)
        if replacement is not controller:
            raise ValueError("Proposal adapter unexpectedly replaced controller ownership")

    if (type(controller) is not LeanController or controller.mode != "paces"
            or tuple(controller.horizons) != HORIZONS or controller.config != config
            or (controller.verification_max_checks, controller.cold_bootstrap,
                controller.schedule_enabled, controller.native_witness) != flags
            or controller.pool is not pool or controller.native is not native
            or controller.bounder is not bounder
            or set(controller.refiners) != set(refiners)
            or any(controller.refiners[n] is not ref for n, ref in refiners.items())):
        raise RuntimeError("Kernel adapter changed the frozen planner policy or solver owners")
    if variant == "interval" and controller.bounder.forward.engine.function is not forward_function:
        raise RuntimeError("Interval-only adapter changed the proposal kernel")
    if (gc.isenabled(), gc.get_threshold()) != before_gc:
        raise RuntimeError("Kernel preparation changed garbage-collection policy")
    controller.metadata["agx_hotspot"] = binding(variant)
    return controller
