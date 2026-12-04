"""Build and attest isolated HPIPM targets without changing solver settings.

Builds are offline. Each target must run in a separate process because the
shared libraries deliberately retain their original SONAMEs. The same pinned
Python packages are reused; the SDK and libraries are selected explicitly.
"""
import argparse
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys

from experiments.fixed_nmpc.bootstrap import ACADOS_COMMIT, CASADI_VERSION

LIBRARIES = ("libacados.so", "libhpipm.so", "libblasfeo.so")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def command(argv, **kwargs):
    return subprocess.check_output([str(v) for v in argv], text=True, **kwargs).strip()


def run(argv):
    subprocess.run([str(v) for v in argv], check=True)


def cache_values(path):
    values = {}
    for line in Path(path).read_text().splitlines():
        if line.startswith(("#", "//")) or ":" not in line or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.split(":", 1)[0]] = value
    return values


def checkout_identity(source):
    source = Path(source).resolve()
    revision = command(["git", "-C", source, "rev-parse", "HEAD"])
    if revision != ACADOS_COMMIT:
        raise ValueError("Unexpected acados revision")
    if command(["git", "-C", source, "status", "--porcelain", "--untracked-files=no"]):
        raise ValueError("The pinned dependency checkout has tracked modifications")
    text = subprocess.check_output(["git", "-C", str(source), "submodule", "status", "--recursive"], text=True)
    modules = []
    for line in text.splitlines():
        if not line.startswith(" "):
            raise ValueError("Every dependency must match its initialized gitlink")
        fields = line[1:].split()
        modules.append({"commit": fields[0], "path": fields[1]})
    for module in modules:
        if command(["git", "-C", source/module["path"], "status", "--porcelain", "--untracked-files=no"]):
            raise ValueError("A pinned submodule has tracked modifications")
    return {"acados_commit": revision, "submodules": modules}


def clone_local(source, destination, identity):
    """Copy committed objects locally; no network and no writable hard links."""
    source, destination = Path(source), Path(destination)
    run(["git", "clone", "--quiet", "--no-hardlinks", "--local", source, destination])
    run(["git", "-C", destination, "checkout", "--quiet", "--detach", identity["acados_commit"]])
    for module in sorted(identity["submodules"], key=lambda v: (v["path"].count("/"), v["path"])):
        target = destination/module["path"]
        run(["git", "clone", "--quiet", "--no-hardlinks", "--local", source/module["path"], target])
        run(["git", "-C", target, "checkout", "--quiet", "--detach", module["commit"]])
    # Local clones populate worktrees but git also requires each parent to
    # register its submodules before status reports the initialized gitlink.
    # `submodule init` only writes local configuration; it performs no fetch.
    run(["git", "-C", destination, "submodule", "init"])
    for module in identity["submodules"]:
        run(["git", "-C", destination/module["path"], "submodule", "init"])
    if checkout_identity(destination) != identity:
        raise ValueError("Isolated source identity differs from the reference")
    renderer = source/"bin/t_renderer"
    if not renderer.is_file():
        raise ValueError("The pinned template renderer is missing")
    (destination/"bin").mkdir(exist_ok=True)
    shutil.copy2(renderer, destination/"bin/t_renderer")


def compare_builds(reference_source, reference_build, source, build):
    """Reject undeclared compiler/configuration changes beyond the AVX target."""
    reference_source,reference_build=Path(reference_source).resolve(),Path(reference_build).resolve()
    source,build=Path(source).resolve(),Path(build).resolve()
    def normalize(text,root,tree):
        return text.replace(str(tree),"<BUILD>").replace(str(root),"<SOURCE>")
    records={}
    for name,relative in (("acados","acados/CMakeFiles/acados.dir/flags.make"),
                          ("hpipm","external/hpipm/CMakeFiles/hpipm.dir/flags.make"),
                          ("blasfeo","external/blasfeo/CMakeFiles/blasfeo.dir/flags.make")):
        old_path,new_path=reference_build/relative,build/relative
        old,new=old_path.read_text(),new_path.read_text()
        def entries(text,root,tree,allow_target):
            result={}
            for line in normalize(text,root,tree).splitlines():
                if line.startswith(("C_DEFINES =", "C_INCLUDES =", "C_FLAGS =")):
                    key,value=line.split("=",1)
                    tokens=shlex.split(value)
                    if allow_target:
                        tokens=["-DTARGET_HPIPM" if v in ("-DTARGET_AVX","-DTARGET_GENERIC") else v
                                for v in tokens if v not in ("-m64","-mavx")]
                    result[key.strip()]=tokens
            if set(result)!={"C_DEFINES","C_INCLUDES","C_FLAGS"}:
                raise ValueError("Incomplete generated compiler flag record")
            return result
        left=entries(old,reference_source,reference_build,name=="hpipm")
        right=entries(new,source,build,name=="hpipm")
        records[name]={"reference_sha256":sha256(old_path),"candidate_sha256":sha256(new_path),
                       "reference":left,"candidate":right,"matched":left==right}
        if left != right:
            raise ValueError(f"Undeclared effective compiler change: {name}")
    old=cache_values(reference_build/"CMakeCache.txt")
    new=cache_values(build/"CMakeCache.txt")
    exact={"BUILD_SHARED_LIBS","CMAKE_BUILD_TYPE","CMAKE_C_COMPILER","CMAKE_C_FLAGS",
           "EXT_DEP","LA","MF","REF_BLAS","USE_C99_MATH"}
    keys=sorted(key for key in old.keys()|new.keys() if key in exact
                or key.startswith(("ACADOS_WITH_","BLASFEO_","HPIPM_","CMAKE_C_FLAGS_")))
    keys=[key for key in keys if key!="HPIPM_TARGET"]
    compared={key:{"reference":normalize(old.get(key,"<missing>"),reference_source,reference_build),
                   "candidate":normalize(new.get(key,"<missing>"),source,build)} for key in keys}
    differences={key:value for key,value in compared.items() if value["reference"]!=value["candidate"]}
    if differences:
        raise ValueError(f"Undeclared CMake configuration changes: {differences}")
    return {"flags":records,"cmake_options":compared,"all_matched":True,
            "allowed_difference":"HPIPM_TARGET/TARGET GENERIC to AVX; HPIPM TARGET macro and -m64 -mavx"}


def runtime_record(source, build, target, python, identity):
    source, build = Path(source).resolve(), Path(build).resolve()
    cache = build/"CMakeCache.txt"
    flags = build/"external/hpipm/CMakeFiles/hpipm.dir/flags.make"
    values = cache_values(cache)
    if values.get("HPIPM_TARGET") != target or values.get("TARGET") != target:
        raise ValueError("The configured HPIPM target is not the declared target")
    if values.get("ACADOS_WITH_OPENMP") != "OFF":
        raise ValueError("The common runtime must remain serial")
    text = flags.read_text()
    if f"-DTARGET_{target}" not in text or "-DRUNTIME_CHECKS" not in text:
        raise ValueError("HPIPM target or runtime checks are missing from effective flags")
    if target == "AVX" and "-mavx" not in text:
        raise ValueError("AVX compilation flag missing")
    if any(flag in text for flag in ("-ffast-math", "-Ofast", "-funsafe-math-optimizations")):
        raise ValueError("Unsafe floating-point compiler options are not admitted")
    return {"schema": 1, "hpipm_target": target, **identity,
            "casadi_version": CASADI_VERSION, "python": str(Path(python).absolute()),
            "source": str(source), "build": str(build), "openmp": False,
            "library_hashes": {name: sha256(source/"lib"/name) for name in LIBRARIES},
            "library_paths": {name: str((source/"lib"/name).resolve()) for name in LIBRARIES},
            "cache_sha256": sha256(cache), "hpipm_flags_sha256": sha256(flags),
            "hpipm_flags": text, "cmake_cache": values,
            "renderer_sha256": sha256(source/"bin/t_renderer"),
            "platform": platform.platform(), "builder_sha256": sha256(__file__),
            "algorithm": "unchanged model, objective, cold QP initialization, tolerances and iteration caps",
            "scope": "HPIPM auxiliary-kernel target; full and screened searches and fixed SQP share this runtime",
            "equivalence": "cross-target numerical agreement must be measured; no bitwise assumption"}


def worker_entry(record, manifest, dependency_manifest):
    source = Path(record["source"])
    return {"python": record["python"], "dependency_manifest": str(Path(dependency_manifest).resolve()),
            "runtime_manifest": str(Path(manifest).resolve()),
            "env": {"ACADOS_SOURCE_DIR": str(source),
                    "LD_LIBRARY_PATH": str(source/"lib"),
                    "PYTHONPATH": str(source/"interfaces/acados_template"),
                    "FIXED_NMPC_DEPENDENCIES": str(Path(dependency_manifest).resolve()),
                    "DISPATCH_RUNTIME_MANIFEST": str(Path(manifest).resolve()),
                    "DISPATCH_HPIPM_TARGET": record["hpipm_target"],
                    "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}}


def build_runtime(reference_root, output, jobs=4):
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "AMD64"):
        raise ValueError("This controlled target comparison requires x86-64 Linux")
    if " avx " not in " "+Path("/proc/cpuinfo").read_text().replace("\n", " ")+" ":
        raise ValueError("The host does not advertise AVX")
    if jobs < 1:
        raise ValueError("jobs must be positive")
    reference_root, output = Path(reference_root).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError("Use a new output directory; never overwrite a runtime")
    source = reference_root/"deps/acados"
    original_build = reference_root/"deps/build-acados"
    python = reference_root/"env/bin/python"
    if not python.is_file():
        raise ValueError("Pinned reference Python is missing")
    identity = checkout_identity(source)
    reference_record = runtime_record(source, original_build, "GENERIC", python, identity)
    original_manifest = reference_root/"dependency_manifest.json"
    if not original_manifest.is_file():
        raise ValueError("Reference dependency manifest missing")
    output.mkdir(parents=True)
    candidate = output/"deps/acados"
    candidate.parent.mkdir()
    clone_local(source, candidate, identity)
    build = output/"deps/build-acados"
    configure = ["cmake", "-S", candidate, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
                 f"-DCMAKE_INSTALL_PREFIX={candidate}", f"-DCMAKE_INSTALL_RPATH={candidate/'lib'}",
                 "-DACADOS_WITH_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON", "-DHPIPM_TARGET=AVX"]
    run(configure)
    run(["cmake", "--build", build, "--parallel", jobs])
    run(["cmake", "--install", build])
    candidate_record = runtime_record(candidate, build, "AVX", python, identity)
    if candidate_record["renderer_sha256"] != reference_record["renderer_sha256"]:
        raise ValueError("The template renderer changed")
    # Automatic BLASFEO target selection must resolve to the same kernel family.
    original_blas = (original_build/"external/blasfeo/CMakeFiles/blasfeo.dir/flags.make").read_text()
    candidate_blas = (build/"external/blasfeo/CMakeFiles/blasfeo.dir/flags.make").read_text()
    extract = lambda text: sorted(v for v in text.split() if v.startswith("-DTARGET_"))
    if extract(original_blas) != extract(candidate_blas):
        raise ValueError("The BLASFEO kernel target changed")
    build_comparison=compare_builds(source,original_build,candidate,build)
    candidate_record.update(reference_runtime=reference_record,build_comparison=build_comparison,
                            configure_command=[str(v) for v in configure],
                            python_package_policy="same pinned interpreter and packages; isolated SDK via PYTHONPATH",
                            blasfeo_target_flags=extract(candidate_blas))
    dependency = output/"dependency_manifest.json"
    dependency.write_text(json.dumps(candidate_record, indent=2, sort_keys=True)+"\n")
    reference_manifest = output/"reference_runtime.json"
    reference_manifest.write_text(json.dumps(reference_record, indent=2, sort_keys=True)+"\n")
    workers = {"current": worker_entry(candidate_record, dependency, dependency),
               "previous": worker_entry(reference_record, reference_manifest, original_manifest)}
    (output/"worker_runtimes.json").write_text(json.dumps(workers, indent=2, sort_keys=True)+"\n")
    exports = workers["current"]["env"] | {"DISPATCH_WORKER_RUNTIMES": str(output/"worker_runtimes.json")}
    (output/"activate.sh").write_text("\n".join(f"export {k}={shlex.quote(v)}" for k,v in exports.items())+"\n")
    unchanged=all(sha256(source/"lib"/name)==reference_record["library_hashes"][name] for name in LIBRARIES)
    if not unchanged:
        raise RuntimeError("Reference solver libraries changed during isolated construction")
    return {"runtime":str(output),"worker_runtimes":str(output/"worker_runtimes.json"),
            "candidate_manifest_sha256":sha256(dependency),"reference_library_hashes_unchanged":True}


def loaded_libraries(maps=None):
    """Linux loader mappings, including absolute paths for every solver SONAME."""
    text = Path("/proc/self/maps").read_text() if maps is None else maps
    result = {name: set() for name in LIBRARIES}
    for line in text.splitlines():
        fields = line.split(None, 5)
        if len(fields) != 6:
            continue
        path = fields[5].removesuffix(" (deleted)")
        for name in LIBRARIES:
            if Path(path).name == name or Path(path).name.startswith(name+"."):
                result[name].add(str(Path(path).resolve()))
    return {name: sorted(paths) for name,paths in result.items()}


@lru_cache(maxsize=4)
def _checked_manifest(path, target):
    manifest = Path(path).resolve()
    value = json.loads(manifest.read_text())
    if value.get("schema") != 1 or value.get("hpipm_target") != target:
        raise ValueError("Unexpected isolated runtime manifest or target")
    if value.get("acados_commit") != ACADOS_COMMIT or value.get("casadi_version") != CASADI_VERSION:
        raise ValueError("The pinned dependency revisions changed")
    if value.get("openmp") is not False:
        raise ValueError("Parallel dependency build is not admitted")
    for name in LIBRARIES:
        library = Path(value["library_paths"][name])
        if sha256(library) != value["library_hashes"][name]:
            raise ValueError(f"Runtime library hash mismatch: {name}")
    return value | {"manifest_path": str(manifest), "manifest_sha256": sha256(manifest)}


def verify_runtime(target="AVX", require_loaded=False):
    path = os.environ.get("DISPATCH_RUNTIME_MANIFEST")
    if not path:
        raise ValueError("Set DISPATCH_RUNTIME_MANIFEST to the isolated runtime manifest")
    value = _checked_manifest(path, target)
    source = Path(value["source"]).resolve()
    if Path(os.environ.get("ACADOS_SOURCE_DIR", "")).resolve() != source:
        raise ValueError("ACADOS_SOURCE_DIR does not select the declared isolated runtime")
    mapped = loaded_libraries()
    for name, paths in mapped.items():
        expected = str(Path(value["library_paths"][name]).resolve())
        if paths and paths != [expected]:
            raise RuntimeError(f"Mixed solver runtimes in one process: {name}: {paths}")
        if require_loaded and not paths:
            raise RuntimeError(f"Declared solver dependency has not loaded: {name}")
    return {"target": target, "manifest_path": value["manifest_path"],
            "manifest_sha256": value["manifest_sha256"], "libraries": mapped,
            "library_hashes": value["library_hashes"], "source": str(source),
            "process_id": os.getpid(), "process_isolation": True}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    print(json.dumps(build_runtime(args.reference_root, args.output, args.jobs), indent=2))


if __name__ == "__main__":
    main()
