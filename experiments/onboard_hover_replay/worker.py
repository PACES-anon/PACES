"""ARM64-only target adapter around the unchanged, hash-bound strict worker.

The historical configuration contains the literal label ``AVX``. Only its
runtime attestation calls are translated to the actually loaded GENERIC ARM64
backend; this does not disable any library/source/manifest check.
"""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
REFERENCE = ROOT / "experiments/gc_lifetime_confirmation/rental/audit"
REFERENCE_REGISTRATION = "ecf2b03dcb107ab2c9c6e26bc542f2ce58ccd8f8bc95fbe786822c7599e579c0"
CALLERS = (
    "experiments/dispatch_latency/controller.py",
    "experiments/dispatch_latency/backend.py",
    "experiments/certificate_closed_loop/run.py",
)
PACKAGES = {"numpy": "2.4.4", "scipy": "1.17.1", "casadi": "3.7.2", "clarabel": "0.11.1"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frozen_sources():
    path = REFERENCE / "registration.json"
    if digest(path) != REFERENCE_REGISTRATION:
        raise ValueError("Historical registration changed")
    sources = json.loads(path.read_text())["provenance"]["sources"]
    for name in CALLERS:
        if digest(ROOT / name) != sources[name]:
            raise ValueError("Target adapter caller source changed: " + name)
    return sources


def validate_adapter(target, machine, record):
    if (target, machine) != ("GENERIC", 183):
        raise ValueError("This compatibility adapter only supports native ARM64 GENERIC")
    if record["dependencies"]["current"]["runtime"]["hpipm_target"] != target:
        raise ValueError("Adapter target disagrees with attested manifest")


def validate_software(python_version, packages):
    if tuple(python_version[:2]) != (3, 12) or packages != PACKAGES:
        raise ValueError("Require isolated Python 3.12 and the pinned numerical packages")


def software_attestation():
    from importlib.metadata import version
    packages = {name: version(name) for name in PACKAGES}
    validate_software(sys.version_info, packages)
    if sys.prefix == sys.base_prefix:
        raise ValueError("Run inside the project-owned native-reference venv")
    return {"python": sys.version, "executable": str(Path(sys.executable).absolute()),
            "prefix": sys.prefix, "packages": packages}


def binding():
    from experiments.gc_lifetime_confirmation import worker as original
    return {
        "historical_target_label": "AVX", "actual_native_target": "GENERIC",
        "native_elf_machine": 183,
        "caller_source_sha256": {name: frozen_sources()[name] for name in CALLERS},
        "unchanged_worker_prepared_sha256": hashlib.sha256(original.source().encode()).hexdigest(),
        "adapter_source_sha256": digest(__file__),
        "scope": "Target attestation routing only; historical algorithm configuration, canonical candidate/SQP solvers, tolerances, timer and post-reply reference cleanup unchanged",
    }


def install():
    from . import runtime
    from experiments.dispatch_latency import runtime as native

    target, machine = runtime.native_target()
    record = runtime.runtime_provenance()
    validate_adapter(target, machine, record)
    software = software_attestation()
    sources = frozen_sources()
    original = native.verify_runtime
    allowed = {str((ROOT / name).resolve()): sources[name] for name in CALLERS}
    worker_file = str((ROOT / CALLERS[-1]).resolve()) + "#arm-specific-reference-cleanup"

    def verify_native(requested="AVX", require_loaded=False):
        caller = sys._getframe(1).f_code.co_filename
        path = caller.split("#", 1)[0]
        if requested != "AVX" or path not in allowed or ("#" in caller and caller != worker_file):
            raise ValueError("Undeclared historical target call")
        if digest(path) != allowed[path]:
            raise ValueError("Historical runtime caller changed during initialization")
        # The original routine still checks the manifest, source revision,
        # actual loaded library paths, hashes and target. ELF64/AArch64 was
        # additionally checked by onboard runtime_provenance above.
        return original(target, require_loaded=require_loaded) | {"onboard_software": software}

    native.verify_runtime = verify_native
    return binding()


def main():
    install()
    from experiments.gc_lifetime_confirmation import run
    # Executing the exact registered function preserves the caller-code guard
    # in the canonical factory and the original reset/restore/timer boundary.
    run._engine.worker()


if __name__ == "__main__":
    main()
