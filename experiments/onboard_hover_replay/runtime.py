"""Build and attest a native, single-threaded Linux solver runtime for offline replay."""
import argparse
import ctypes
import json
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

from experiments.dispatch_latency import runtime as native
from experiments.fixed_nmpc.bootstrap import bootstrap

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def native_target():
    if platform.system() != "Linux":
        raise ValueError("Build and measure on the target's native 64-bit Linux installation")
    machine = platform.machine().lower()
    if machine in ("aarch64", "arm64"):
        return "GENERIC", 183  # ELF EM_AARCH64
    if machine in ("x86_64", "amd64"):
        flags = Path("/proc/cpuinfo").read_text().split()
        return ("AVX" if "avx" in flags else "GENERIC"), 62  # ELF EM_X86_64
    raise ValueError(f"No registered native build for {machine}")


def runtime_provenance(path=None):
    path = Path(path or os.environ["DISPATCH_WORKER_RUNTIMES"]).resolve()
    specification = json.loads(path.read_text())
    entry = specification["current"]
    env = entry["env"]
    runtime_file = Path(entry["runtime_manifest"]).resolve()
    dep_file = Path(entry["dependency_manifest"]).resolve()
    target, elf_machine = native_target()
    record = native._checked_manifest(str(runtime_file), target)
    source = Path(record["source"]).resolve()
    if (runtime_file != Path(env["DISPATCH_RUNTIME_MANIFEST"]).resolve()
            or dep_file != Path(env["FIXED_NMPC_DEPENDENCIES"]).resolve()
            or Path(env["ACADOS_SOURCE_DIR"]).resolve() != source
            or env["DISPATCH_HPIPM_TARGET"] != target
            or not Path(entry["python"]).is_file()
            or Path(entry["python"]).absolute() != Path(record["python"]).absolute()):
        raise ValueError("Native runtime specification, interpreter or target differs")
    for name in native.LIBRARIES:
        library = Path(record["library_paths"][name])
        with library.open("rb") as handle:
            elf = handle.read(20)
        if (library.resolve() != (source / "lib" / name).resolve() or len(elf) != 20
                or elf[:6] != b"\x7fELF\x02\x01" or int.from_bytes(elf[18:20], "little") != elf_machine):
            raise ValueError(f"{library} must be the declared native little-endian ELF64 binary")
    return {"schema": 1, "specification_sha256": native.sha256(path), "specification": {"current": entry},
            "dependencies": {"current": {"sha256": native.sha256(dep_file), "contents": json.loads(dep_file.read_text()),
                                         "runtime_sha256": native.sha256(runtime_file),
                                         "runtime": json.loads(runtime_file.read_text())}}}


def attest(path):
    """Runs inside the selected environment; validates both loaded libraries and interval arithmetic."""
    from importlib.metadata import version
    from tempfile import TemporaryDirectory
    from experiments.strict_latency.interval_bounds import prepare
    from experiments.strict_runtime.certificate import PairedBounds

    if sys.version_info[:2] != (3, 12) or sys.prefix == sys.base_prefix:
        raise ValueError("Use an isolated Python 3.12 environment, not system Python")
    spec = runtime_provenance(path)["specification"]["current"]
    pinned = {"numpy": "2.4.4", "scipy": "1.17.1", "casadi": "3.7.2"}
    for package, expected in pinned.items():
        if version(package) != expected:
            raise ValueError(f"Expected {package}=={expected}, found {version(package)}")
    source = Path(spec["env"]["ACADOS_SOURCE_DIR"])
    # Hold handles until the loader map has been checked. Load dependencies first.
    handles = [ctypes.CDLL(str(source / "lib" / name)) for name in reversed(native.LIBRARIES)]
    check = native.verify_runtime(native_target()[0], require_loaded=True)
    with TemporaryDirectory() as tmp:
        engine = PairedBounds(prepare(Path(tmp), variant="neighbors"), Path(tmp))
        if not engine.metadata["environment_supported"] or not engine.library.paces_interval_environment():
            raise ValueError("The strict interval kernels require binary64 nearest rounding and gradual underflow")
        return {"runtime": check, "packages": pinned, "python": sys.version,
                "certificate": engine.metadata, "loaded_library_count": len(handles)}


def build(root, jobs):
    target, _ = native_target()
    if jobs < 1:
        raise ValueError("Use a positive number of build jobs")
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    reference = root / "native-reference"
    python = reference / "env/bin/python"
    if not (reference / "dependency_manifest.json").exists():
        bootstrap(reference, jobs)
    # Uses the upstream default BLASFEO target for the host. HPIPM uses GENERIC on ARM.
    source = reference / "deps/acados"
    if target == "AVX":
        avx = root / "native-avx"
        if not (avx / "worker_runtimes.json").exists():
            native.build_runtime(reference, avx, jobs)
        entry = json.loads((avx / "worker_runtimes.json").read_text())["current"]
    else:
        record = native.runtime_record(source, reference / "deps/build-acados", target, python,
                                       native.checkout_identity(source))
        manifest = root / "native-runtime.json"
        manifest.write_text(json.dumps(record, indent=2) + "\n")
        entry = native.worker_entry(record, manifest, reference / "dependency_manifest.json")

    spec_path = root / "worker_runtimes.json"
    spec_path.write_text(json.dumps({"current": entry}, indent=2) + "\n")
    exports = entry["env"] | {"DISPATCH_WORKER_RUNTIMES": str(spec_path)}
    # Use the same HOP source as the archived Full reference. prepare_hop accepts
    # pre-staged clean checkouts and checks the exact upstream revision.
    env = os.environ.copy() | exports
    subprocess.run([python, "-B", ROOT / "scripts/prepare_hop.py", "--out", root / "hop"], cwd=ROOT, env=env, check=True)
    systems_sha256 = "300037af8cefede1699101232e204366ec41221ac74056f26753a49ee00aea52"
    if native.sha256(root / "hop/systems.py") != systems_sha256:
        raise ValueError("Pinned HOP dynamics source differs")
    result = subprocess.check_output([python, "-B", "-m", "experiments.onboard_hover_replay.runtime",
                                      "--check", spec_path], cwd=ROOT, env=env, text=True)
    attested = json.loads(result)
    (root / "native-preflight.json").write_text(json.dumps(attested, indent=2) + "\n")
    (root / "activate.sh").write_text("".join(f"export {key}={shlex.quote(value)}\n" for key, value in exports.items()))
    print(f"Verified {platform.machine()} {target} build. Runtime: {spec_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--root", type=Path, help="build or reuse pinned dependencies under this working directory")
    group.add_argument("--check", type=Path, help="check an activated native worker manifest")
    parser.add_argument("--jobs", type=int, default=2)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(attest(args.check), indent=2))
    else:
        build(args.root, args.jobs)


if __name__ == "__main__":
    main()
