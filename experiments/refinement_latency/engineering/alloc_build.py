"""Offline provenance for the conservative generated-C compilation candidate.

This module has no numerical dependencies. It neither rebuilds nor replaces
acados, HPIPM or BLASFEO. All compiler interrogation is constructor-time work.
"""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess

FLAGS = "-O3 -march=native -ffp-contract=off"
REFERENCE_FLAGS = "-O2"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _command(argv, **kwargs):
    return subprocess.check_output(argv, text=True, stderr=subprocess.STDOUT, **kwargs)


@lru_cache(maxsize=4)
def compiler_provenance(cc_environment=None, makeflags=None):
    """Record GNU make's actual CC and GCC's full effective target options.

    CC and MAKEFLAGS participate in the cache key. No solver is loaded and no
    source is executed. GCC's queries compile an empty input into /dev/null.
    The -march=native binary is deliberately machine specific: the expanded
    options, compiler version and artifact hash accompany every run.
    """
    database = _command(["make", "--no-print-directory", "-np", "-f", "-"],
                        input="alloc_compiler_probe:\n")
    matches = re.findall(r"^CC\s*[:?+]?=\s*(.+)$", database, re.MULTILINE)
    if len(matches) != 1:
        raise RuntimeError("Cannot identify the generated Makefile's C compiler")
    compiler = shlex.split(matches[0])
    if not compiler:
        raise RuntimeError("Empty C compiler command")
    result = {"command": compiler, "executable": shutil.which(compiler[0]),
              "version_full": _command(compiler+["--version"]),
              "dumpmachine": _command(compiler+["-dumpmachine"]).strip(),
              "make_version_full": _command(["make", "--version"]),
              "environment": {"CC": cc_environment, "MAKEFLAGS": makeflags},
              "flags": {}}
    for label, flags in (("reference", REFERENCE_FLAGS), ("candidate", FLAGS)):
        entry = {"requested": flags}
        for group in ("target", "optimizers"):
            command = compiler+shlex.split(flags)+["-Q", f"--help={group}",
                                                  "-x", "c", "-S", "-o", os.devnull, os.devnull]
            entry[group] = {"command": command, "stdout": _command(command)}
        result["flags"][label] = entry
    return result


def provenance():
    return compiler_provenance(os.environ.get("CC"), os.environ.get("MAKEFLAGS"))


def set_flags(ocp):
    """Change only the public external/generated C compiler option."""
    previous = ocp.code_gen_options.ext_fun_compile_flags
    if previous != REFERENCE_FLAGS:
        raise ValueError(f"Expected the pinned generated-C flags {REFERENCE_FLAGS!r}, got {previous!r}")
    ocp.code_gen_options.ext_fun_compile_flags = FLAGS
    return previous


def compiled_provenance(ocp, solver, compiler):
    """Archive byte hashes, commands and shared-dependency identity offline."""
    directory = Path(ocp.code_gen_options.code_export_directory).resolve()
    makefile = directory/"Makefile"
    text = makefile.read_text()
    cflags = re.findall(r"^CFLAGS\s*=\s*(.*)$", text, re.MULTILINE)
    expected = ["-fPIC", "-std=c99", *shlex.split(FLAGS)]
    if len(cflags) != 1 or shlex.split(cflags[0]) != expected:
        raise ValueError("Generated Makefile does not contain the declared conservative flags")
    commands = _command(["make", "--no-print-directory", "-n", "-B", "ocp_shared_lib"], cwd=directory)
    compile_lines = [shlex.split(line) for line in commands.splitlines() if " -c " in line]
    prefix = compiler["command"]+expected
    unsafe = {"-Ofast", "-ffast-math", "-fassociative-math", "-funsafe-math-optimizations",
              "-ffinite-math-only", "-freciprocal-math", "-fno-signed-zeros", "-fno-trapping-math",
              "-ffp-contract=fast", "-ffp-contract=on", "-fno-math-errno"}
    if not compile_lines or any(line[:len(prefix)] != prefix or unsafe.intersection(line)
                                or any(v.startswith("-O") and v != "-O3" for v in line)
                                for line in compile_lines):
        raise ValueError("Effective make compile command differs from the recorded compiler/flags")
    model_sources = {str(path.relative_to(directory)): sha256(path)
                     for path in sorted((directory/f"{ocp.model.name}_model").glob("*.c"))}
    if not model_sources:
        raise ValueError("No generated model C source available for identity audit")
    library = Path(solver.shared_lib_name).resolve()
    sdk_lib = Path(ocp.code_gen_options.acados_lib_path).resolve()
    dependencies = {name: {"path": str((sdk_lib/name).resolve()), "sha256": sha256(sdk_lib/name)}
                    for name in ("libacados.so", "libhpipm.so", "libblasfeo.so")}
    manifest = {"requested_flags": FLAGS, "reference_flags": REFERENCE_FLAGS,
                "compiler": compiler, "make_cflags": cflags[0],
                "makefile_sha256": sha256(makefile), "make_dry_run": commands,
                "model_name": ocp.model.name, "ocp_name": ocp.name,
                "generated_model_c_sha256": model_sources,
                "generated_solver_c_sha256": {
                    path.name: sha256(path) for path in sorted(directory.glob("acados_solver_*.c"))},
                "configuration_sha256": sha256(directory/"ocp.json"),
                "library_path": str(library), "library_sha256": sha256(library),
                "ldd": _command(["ldd", str(library)]), "dependencies": dependencies,
                "dependency_policy": "unchanged shared pinned acados/HPIPM/BLASFEO; generated C only",
                "load_policy": "pinned SDK ctypes.CDLL default RTLD_LOCAL; distinct generated library path",
                "equivalence": "not presumed; complete same-input numerical audit required before adoption"}
    target = directory/"compilation_provenance.json"
    target.write_text(json.dumps(manifest, indent=2, sort_keys=True)+"\n")
    return {"requested_flags": FLAGS, "reference_flags": REFERENCE_FLAGS,
            "compiler_version_full": compiler["version_full"],
            "provenance_path": str(target), "provenance_sha256": sha256(target),
            "model_name": ocp.model.name, "ocp_name": ocp.name,
            "generated_model_c_sha256": model_sources,
            "library_sha256": manifest["library_sha256"],
            "dependencies": dependencies}
