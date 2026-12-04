"""Specialized free proposals with the original strict interval binding intact.

Bindings are standard-library-only. Native preparation changes exactly the
forward proposal library/function; all model-dependent work remains timed.
"""
from copy import deepcopy
import gc
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
VARIANTS = ("reference", "proposal_only")
HORIZONS = (30, 35, 40, 45, 50, 55, 60)
SOURCES = (
    "experiments/agx_proposal_only_20261122/kernels.py",
    "experiments/agx_proposal_only_20261122/worker.py",
    "experiments/hover_p95/backend.py",
    "experiments/hover_p95/forward.c",
    "experiments/hover_p95_acyclic/backend.py",
    "experiments/hover_p95_acyclic/adjoints.c",
    "experiments/hover_p95_acyclic/inverse.c",
    "experiments/first_tick/native_forward.py",
    "experiments/runtime_tail/native_forward.py",
    "experiments/tail_latency/screening_forward.c",
)


def _variant(value):
    if value not in VARIANTS:
        raise ValueError("Unknown AGX proposal variant: " + str(value))
    return value


def source_paths():
    return tuple(ROOT / name for name in SOURCES)


def source_manifest():
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in sorted(SOURCES)}


def source_identity():
    return source_manifest()


def binding(variant="reference"):
    variant = _variant(variant)
    return {
        "schema": 1,
        "variant": variant,
        "sources": source_manifest(),
        "change": ("Unmodified registered native worker; no factory or kernel hook"
                   if variant == "reference" else
                   "Specialized batched-adjoint free proposals only; original paired intervals, request verifier, binding and floor retained"),
        "candidate_horizons": list(HORIZONS),
        "worker": "experiments.gc_lifetime_confirmation.run._engine.worker",
        "timer": "experiments.first_tick.run.timed_request",
        "proof_scope": "Every exclusion still requires the original strict outward interval separation on the current frozen model; unresolved candidates retain canonical enumeration",
        "unchanged": ["full seven-horizon domain", "canonical candidate QP",
                      "verified feasible-upper ranking and ties", "SQP seeds and options",
                      "exact/Gauss-Newton fallback", "constraints and residual tolerance",
                      "complete motor-queue validation", "timer and post-reply cleanup",
                      "ordinary GC settings", "original paired interval binding and floor",
                      "original proposal workspace and model owners"],
        "proposal_roundoff": ("Only free multiplier proposals may differ at low-order bits; they are never accepted without the unchanged original strict interval verification"
                              if variant == "proposal_only" else "Original proposal computation retained"),
        "cross_request_numerical_cache": False,
        "acceptance": "Require original numerical checks and bitwise horizon, objective and complete raw/recovered output identity against unmodified Full and PACES on every registered input",
    }


def _install_forward(engine, paired, generated):
    """Compile the already checked translation without any interval installer."""
    import ctypes
    import os
    import platform
    import subprocess
    import tempfile
    from experiments.first_tick.native_forward import ForwardBounds
    from experiments.hover_p95_acyclic.backend import translation
    from experiments.strict_runtime.certificate import PairedBounds

    if type(engine) is not ForwardBounds or type(paired) is not PairedBounds:
        raise TypeError("Expected original forward and paired-certificate owners")
    text = translation()
    digest = hashlib.sha256(text.encode()).hexdigest()
    metadata = paired.metadata
    compiler = metadata["compiler"]
    flags = ["-O3", "-std=c11", "-fno-fast-math", "-ffp-contract=off",
             "-fno-math-errno", "-fPIC"]
    if platform.machine() in ("x86_64", "AMD64") and Path("/proc/cpuinfo").exists():
        if "avx2" in Path("/proc/cpuinfo").read_text().split("flags", 1)[-1].splitlines()[0].split():
            flags.append("-mavx2")
    flags.append("-dynamiclib" if platform.system() == "Darwin" else "-shared")
    key = hashlib.sha256(repr((digest, compiler, metadata["compiler_version"], flags)).encode()).hexdigest()[:24]
    folder = Path(generated) / "agx_proposal_only" / key
    folder.mkdir(parents=True, exist_ok=True)
    source = folder / "proposal.c"
    library_path = folder / ("proposal" + Path(engine.library._name).suffix)
    if source.exists() and source.read_text() != text:
        raise ValueError("Generated proposal translation changed at its source key")
    if not source.exists():
        source.write_text(text)
    if not library_path.exists():
        fd, name = tempfile.mkstemp(dir=folder, prefix=".proposal-")
        os.close(fd)
        temporary = Path(name)
        try:
            subprocess.run([compiler, *flags, str(source), "-lm", "-o", str(temporary)],
                           check=True)
            temporary.replace(library_path)
        finally:
            temporary.unlink(missing_ok=True)
    library = ctypes.CDLL(str(library_path))
    function = library.ns_forward_bounds
    function.argtypes, function.restype = engine.function.argtypes, engine.function.restype
    old = vars(engine).copy()
    engine.library, engine.function = library, function
    if set(vars(engine)) != set(old) or any(
            getattr(engine, key) is not value for key, value in old.items()
            if key not in ("library", "function")):
        raise RuntimeError("Proposal preparation changed original forward ownership")
    return {
        "translation_sha256": digest,
        "translation_file": str(source),
        "library_sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
        "compiler": compiler, "compiler_version": metadata["compiler_version"],
        "flags": flags,
        "scope": "Existing batched-adjoint proposal translation and original generic fallback; unchanged paired strict verifier",
        "only_replaced": ["forward.engine.library", "forward.engine.function"],
        "interval_binding_unchanged": True,
    }


def install(controller, generated, variant):
    variant = _variant(variant)
    if variant == "reference":
        return controller
    from experiments.certificate_reuse.controller import RequestVerifier
    from experiments.strict_runtime.bootstrap import LeanController
    from experiments.strict_runtime.certificate import PairedBounds

    if type(controller) is not LeanController or controller.mode != "paces":
        raise ValueError("Proposal candidate requires the original strict LeanController")
    if tuple(controller.horizons) != HORIZONS:
        raise ValueError("Proposal candidate must retain all seven registered horizons")
    if "agx_hotspot" in controller.metadata:
        raise ValueError("AGX proposal adapter already installed")
    verifier = controller.verifier
    paired = verifier.engine
    if type(verifier) is not RequestVerifier or type(paired) is not PairedBounds:
        raise TypeError("Proposal-only requires the unmodified strict request verifier")
    before_gc = (gc.isenabled(), gc.get_threshold())
    if not before_gc[0]:
        raise ValueError("Ordinary garbage collection must remain enabled")
    config = deepcopy(controller.config)
    flags = (controller.verification_max_checks, controller.cold_bootstrap,
             controller.schedule_enabled, controller.native_witness)
    pool, native, bounder = controller.pool, controller.native, controller.bounder
    forward, engine = bounder.forward, bounder.forward.engine
    refiners = dict(controller.refiners)
    verifier_state, paired_state = vars(verifier).copy(), vars(paired).copy()
    certificate_metadata = deepcopy(controller.metadata["numerical_certificate"])

    kernel = _install_forward(engine, paired, generated)

    if (type(controller) is not LeanController or controller.mode != "paces"
            or tuple(controller.horizons) != HORIZONS or controller.config != config
            or (controller.verification_max_checks, controller.cold_bootstrap,
                controller.schedule_enabled, controller.native_witness) != flags
            or controller.pool is not pool or controller.native is not native
            or controller.bounder is not bounder or bounder.forward is not forward
            or forward.engine is not engine or controller.verifier is not verifier
            or verifier.engine is not paired or set(controller.refiners) != set(refiners)
            or any(controller.refiners[n] is not ref for n, ref in refiners.items())
            or controller.metadata["numerical_certificate"] != certificate_metadata):
        raise RuntimeError("Proposal adapter changed the frozen planner or verifier")
    for owner, before in ((verifier, verifier_state), (paired, paired_state)):
        if set(vars(owner)) != set(before) or any(getattr(owner, key) is not value
                                                for key, value in before.items()):
            raise RuntimeError("Proposal adapter changed interval binding ownership")
    if (gc.isenabled(), gc.get_threshold()) != before_gc:
        raise RuntimeError("Proposal preparation changed garbage-collection policy")
    controller.metadata["agx_proposal_kernel"] = kernel
    controller.metadata["agx_hotspot"] = binding(variant)
    return controller
