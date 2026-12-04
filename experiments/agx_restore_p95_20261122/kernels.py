"""Accepted ARM PACES plus an independently qualified two-lane lower kernel."""
import hashlib
from pathlib import Path

from experiments.agx_arm_cert_20261122 import kernels as accepted

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VARIANTS = ("reference", "arm_cert", "restore_p95")
HORIZONS = accepted.HORIZONS
LOCAL_SOURCES = (
    "experiments/agx_restore_p95_20261122/kernels.py",
    "experiments/agx_restore_p95_20261122/arm_lower.c",
    "experiments/agx_arm_cert_20261122/arm_interval.c",
    "experiments/strict_runtime/paired_lower.c",
    "experiments/strict_latency/interval_bounds.c",
)


def source_manifest():
    return dict(sorted((accepted.source_manifest() | {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in LOCAL_SOURCES}).items()))


def source_paths():
    return tuple(ROOT / name for name in source_manifest())


def source_identity():
    return source_manifest()


def binding(variant="reference"):
    if variant not in VARIANTS:
        raise ValueError("Unknown restore optimization: " + str(variant))
    if variant != "restore_p95":
        return accepted.binding(variant)
    return {
        "schema": 1, "variant": variant, "sources": source_manifest(),
        "change": "Accepted ARM upper and proposal plus AArch64 two-lane lower coefficient and conjugate costs; original ordered scalar fold and Python binding",
        "candidate_horizons": list(HORIZONS),
        "worker": "experiments.gc_lifetime_confirmation.run._engine.worker",
        "timer": "experiments.first_tick.run.timed_request",
        "proof_scope": "Original outward binary64 endpoints; finite guarded two-lane evaluation; original paired lower fallback",
        "unchanged": ["seven-horizon search and strict admission", "canonical QP and SQP",
                      "constraints, tolerance, ranking and tie rules", "ARM upper and scalar floor",
                      "RequestVerifier and BoundModel lifetime", "complete motor queue checks",
                      "ordinary GC and timing boundary"],
        "cross_request_certificate_cache": False,
        "acceptance": "All native statuses and endpoint bytes equal; all selected horizons, objectives and complete raw/recovered queues bitwise equal",
    }


def compile_lower(paired, generated):
    import ctypes
    import os
    import platform
    import subprocess
    import tempfile
    from experiments.strict_runtime.certificate import PairedBounds

    if type(paired) is not PairedBounds or paired.reference.variant != "neighbors":
        raise TypeError("Expected original paired lower and scalar owner")
    reference = paired.reference
    compiler = reference.metadata["compiler"]
    flags = [*reference.metadata["compiler_flags"], "-O3"]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in LOCAL_SOURCES if name.endswith(".c")}
    key = hashlib.sha256(repr((hashes, compiler, reference.metadata["compiler_version"],
                               flags, platform.machine())).encode()).hexdigest()[:24]
    directory = Path(generated) / "agx_restore_lower" / key
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / ("lower" + Path(reference.library._name).suffix)
    if not target.exists():
        fd, name = tempfile.mkstemp(dir=directory, prefix=".lower-")
        os.close(fd)
        temporary = Path(name)
        try:
            subprocess.run([compiler, *flags, str(HERE / "arm_lower.c"), "-lm", "-o", str(temporary)],
                           check=True)
            temporary.replace(target)
        finally:
            temporary.unlink(missing_ok=True)
    library = ctypes.CDLL(str(target))
    for name in ("paces_restore_lower", "paces_restore_reference_lower", "paces_restore_lower_supported"):
        function = getattr(library, name)
        function.argtypes, function.restype = paired.function.argtypes, paired.function.restype
    lanes = library.paces_restore_lower_lane_count
    lanes.argtypes, lanes.restype = [], ctypes.c_int
    metadata = {
        "source_sha256": hashes, "compiler": compiler,
        "compiler_version": reference.metadata["compiler_version"], "flags": flags,
        "library_path": str(target), "library_sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
        "compiled_lanes": lanes(), "architecture": platform.machine(),
        "entry": "paces_restore_lower", "reference_entry": "paces_restore_reference_lower",
        "admission_entry": "paces_restore_lower_supported",
        "scope": "Independent two-coordinate coefficients and conjugate costs; original scalar fold; original paired fallback",
        "admission": "n=12,m=4,1<=h<=256, magnitude<=2^128, weights in [2^-20,2^20], ordered input boxes, original fenv",
        "original_binding_preserved": True, "upper_and_floor_unchanged": True,
        "timed_branch_counters": False,
    }
    return library, library.paces_restore_lower, metadata


def install(controller, generated, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown restore optimization: " + str(variant))
    if variant != "restore_p95":
        return accepted.install(controller, generated, variant)
    from experiments.certificate_reuse.controller import RequestVerifier
    from experiments.strict_runtime.certificate import PairedBounds
    from experiments.strict_latency.interval_bounds import BoundModel

    controller = accepted.install(controller, generated, "arm_cert")
    verifier, paired = controller.verifier, controller.verifier.engine
    if type(verifier) is not RequestVerifier or type(paired) is not PairedBounds:
        raise TypeError("Expected the unchanged request-local verifier")
    reference = paired.reference
    original_lower = paired.function
    upper, floor = reference.library.paces_interval_upper, reference.library.paces_interval_floor
    bind_code = (type(paired).bind, type(reference).bind, BoundModel.__init__, BoundModel._evaluate)
    library, lower, native = compile_lower(paired, generated)
    paired.function = lower
    paired.restore_lower_library = library
    paired.restore_lower_reference_function = original_lower
    if (controller.verifier is not verifier or verifier.engine is not paired
            or paired.reference is not reference
            or reference.library.paces_interval_upper is not upper
            or reference.library.paces_interval_floor is not floor
            or bind_code != (type(paired).bind, type(reference).bind, BoundModel.__init__, BoundModel._evaluate)):
        raise RuntimeError("Lower installation changed binding, upper or floor")
    controller.metadata["agx_restore_native"] = native
    controller.metadata["numerical_certificate"] = dict(controller.metadata["numerical_certificate"], arm_lower=native)
    controller.metadata["agx_restore_p95"] = binding(variant)
    return controller
