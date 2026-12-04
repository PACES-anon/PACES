"""ARM upper certificate on the frozen proposal-only planner and binding."""
import hashlib
from pathlib import Path

from experiments.agx_proposal_only_20261122 import kernels as proposal

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
VARIANTS = ("reference", "arm_cert")
HORIZONS = proposal.HORIZONS
LOCAL_SOURCES = (
    "experiments/agx_arm_cert_20261122/arm_interval.c",
    "experiments/agx_arm_cert_20261122/kernels.py",
    "experiments/strict_runtime/paired_lower.c",
    "experiments/strict_latency/interval_bounds.c",
)


def source_manifest():
    return dict(sorted((proposal.source_manifest() | {
        name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        for name in LOCAL_SOURCES
    }).items()))


def source_paths():
    return tuple(ROOT / name for name in source_manifest())


def source_identity():
    return source_manifest()


def binding(variant="reference"):
    if variant not in VARIANTS:
        raise ValueError("Unknown ARM certificate variant: " + str(variant))
    return {
        "schema": 1, "variant": variant, "sources": source_manifest(),
        "change": ("Original registered worker; no kernel or factory hook" if variant == "reference" else
                   "Accepted proposal-only translation plus AArch64 NEON two-coordinate upper certificate; original Python binding, lower and floor"),
        "candidate_horizons": list(HORIZONS),
        "worker": "experiments.gc_lifetime_confirmation.run._engine.worker",
        "timer": "experiments.first_tick.run.timed_request",
        "proof_scope": "Original outward binary64 endpoints and original ordered scalar total; original scalar upper fallback outside the guarded native domain",
        "native_scope": "Parallel independent upper state coordinates only; fixed 12-state stack workspace; no certificate cache, counter or additional wrapper in measured requests",
        "unchanged": ["all seven horizons", "paired lower and scalar floor",
                      "RequestVerifier and BoundModel binding path", "canonical QP and SQP",
                      "constraints and solver tolerance", "strict exclusion and ranking",
                      "complete motor queue checks", "ordinary GC and timing boundary"],
        "acceptance": "Native status and both endpoints bitwise equal; complete selected horizon, objective and raw/recovered motor queues bitwise equal to original Full/PACES on all frozen inputs",
    }


def compile_upper(reference, generated):
    """Return (CDLL, upper_function, metadata), without modifying reference.

    ``reference`` is the original strict_latency.IntervalBounds owner, normally
    controller.verifier.engine.reference. Diagnostic exports share the complete
    upper signature: paces_arm_reference_upper and paces_arm_upper_supported.
    The latter returns a Boolean and does not write the supplied output array.
    """
    import ctypes
    import os
    import platform
    import subprocess
    import tempfile
    from experiments.strict_latency.interval_bounds import IntervalBounds

    if type(reference) is not IntervalBounds or reference.variant != "neighbors":
        raise TypeError("Expected the original strict scalar interval owner")
    compiler = reference.metadata["compiler"]
    flags = [*reference.metadata["compiler_flags"], "-O3"]
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
              for name in LOCAL_SOURCES if name.endswith(".c")}
    key = hashlib.sha256(repr((hashes, compiler, reference.metadata["compiler_version"],
                               flags, platform.machine())).encode()).hexdigest()[:24]
    directory = Path(generated) / "agx_arm_upper" / key
    directory.mkdir(parents=True, exist_ok=True)
    library_path = directory / ("upper" + Path(reference.library._name).suffix)
    if not library_path.exists():
        fd, name = tempfile.mkstemp(dir=directory, prefix=".upper-")
        os.close(fd)
        temporary = Path(name)
        try:
            subprocess.run([compiler, *flags, str(HERE / "arm_interval.c"),
                            "-lm", "-o", str(temporary)], check=True)
            temporary.replace(library_path)
        finally:
            temporary.unlink(missing_ok=True)
    library = ctypes.CDLL(str(library_path))
    original = reference.library.paces_interval_upper
    for name in ("paces_arm_upper", "paces_arm_reference_upper", "paces_arm_upper_supported"):
        function = getattr(library, name)
        function.argtypes, function.restype = original.argtypes, original.restype
    lanes = library.paces_arm_upper_lane_count
    lanes.argtypes, lanes.restype = [], ctypes.c_int
    metadata = {
        "source_sha256": hashes, "compiler": compiler,
        "compiler_version": reference.metadata["compiler_version"], "flags": flags,
        "library_path": str(library_path),
        "library_sha256": hashlib.sha256(library_path.read_bytes()).hexdigest(),
        "compiled_lanes": lanes(), "architecture": platform.machine(),
        "entry": "paces_arm_upper", "reference_entry": "paces_arm_reference_upper",
        "admission_entry": "paces_arm_upper_supported",
        "scope": "Independent AArch64 binary64 two-coordinate upper; ordered scalar fold; original scalar fallback",
        "workspace": "Fixed 12-state stack arrays on admitted upper calls",
        "original_binding_preserved": True, "lower_and_floor_unchanged": True,
        "timed_branch_counters": False,
    }
    return library, library.paces_arm_upper, metadata


def install(controller, generated, variant):
    if variant not in VARIANTS:
        raise ValueError("Unknown ARM certificate variant: " + str(variant))
    if variant == "reference":
        return controller
    from experiments.certificate_reuse.controller import RequestVerifier
    from experiments.strict_runtime.certificate import PairedBounds
    from experiments.strict_latency.interval_bounds import BoundModel

    if "agx_arm_cert" in controller.metadata:
        raise ValueError("ARM certificate already installed")
    verifier = controller.verifier
    paired = verifier.engine
    if type(verifier) is not RequestVerifier or type(paired) is not PairedBounds:
        raise TypeError("ARM certificate requires the original request binding")
    scalar = paired.reference
    bind_code = (type(paired).bind, type(scalar).bind, BoundModel.__init__, BoundModel._evaluate)
    old_lower, old_floor = paired.function, scalar.library.paces_interval_floor
    old_upper = scalar.library.paces_interval_upper
    # This accepted adapter changes only the forward proposal library/function.
    proposal.install(controller, generated, "proposal_only")
    library, upper, native = compile_upper(scalar, generated)
    # BoundModel reads these functions from this controller-owned CDLL object.
    # No extra bind method, output-buffer class or per-request descriptor is used.
    scalar.library.paces_interval_upper = upper
    paired.arm_upper_library = library
    paired.arm_upper_reference_function = old_upper
    if (controller.verifier is not verifier or verifier.engine is not paired
            or paired.reference is not scalar or paired.function is not old_lower
            or scalar.library.paces_interval_floor is not old_floor
            or bind_code != (type(paired).bind, type(scalar).bind, BoundModel.__init__, BoundModel._evaluate)):
        raise RuntimeError("ARM installation changed original binding, lower or floor")
    controller.metadata["agx_arm_native"] = native
    controller.metadata["numerical_certificate"] = dict(controller.metadata["numerical_certificate"], arm_upper=native)
    controller.metadata["agx_arm_cert"] = binding(variant)
    return controller
