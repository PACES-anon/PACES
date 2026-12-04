"""Build pinned acados in an isolated experiment directory (never during timing)."""
import argparse
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

ACADOS_COMMIT = "503364817c872d474ab5bed219c26760ac267769"
CASADI_VERSION = "3.7.2"


def run(args, **kw):
    subprocess.run([str(a) for a in args], check=True, **kw)


def bootstrap(root, jobs=4):
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = root / "deps" / "acados"
    source.parent.mkdir(exist_ok=True)
    if not source.exists():
        run(["git", "clone", "--branch", "v0.6.0", "--depth", "1",
             "https://github.com/acados/acados.git", source])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if revision != ACADOS_COMMIT:
        raise ValueError(f"Unexpected acados commit: {revision}")
    run(["git", "-C", source, "submodule", "update", "--init", "--recursive", "--depth", "1"])
    submodules = subprocess.check_output(
        ["git", "-C", str(source), "submodule", "status", "--recursive"], text=True)
    if any(line[:1] != " " for line in submodules.splitlines()):
        raise RuntimeError("A dependency is not at the recorded gitlink commit")
    environment = root / "env"
    if not environment.exists():
        run([sys.executable, "-m", "venv", environment])
    elif "include-system-site-packages = true" in (environment / "pyvenv.cfg").read_text():
        raise ValueError("Use an isolated venv without inherited site packages")
    python = environment / "bin" / "python"
    run([python, "-m", "pip", "install", "setuptools==80.9.0", "setuptools_scm==8.3.1", "wheel==0.45.1",
         "numpy==2.4.4", "scipy==1.17.1", "clarabel==0.11.1", "matplotlib==3.10.9",
         "mujoco==3.10.0", f"casadi=={CASADI_VERSION}"])
    build = root / "deps" / "build-acados"
    run(["cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
         f"-DCMAKE_INSTALL_PREFIX={source}", f"-DCMAKE_INSTALL_RPATH={source / 'lib'}",
         "-DACADOS_WITH_OPENMP=OFF", "-DBUILD_SHARED_LIBS=ON"])
    run(["cmake", "--build", build, "--parallel", str(jobs)])
    run(["cmake", "--install", build])
    run([python, "-m", "pip", "install", "-e", source / "interfaces" / "acados_template"])
    env = dict(os.environ, ACADOS_SOURCE_DIR=str(source))
    # Pin and record the template renderer before the first code-generation call.
    run([python, "-c", "from acados_template.utils import get_tera; print(get_tera(tera_version='0.2.1'))"], env=env)
    binaries = {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted((source / "lib").glob("*.so*")) if p.is_file()}
    renderer = source / "bin" / "t_renderer"
    if renderer.is_file():
        binaries[str(renderer.relative_to(root))] = hashlib.sha256(renderer.read_bytes()).hexdigest()
    manifest = {"acados_commit": revision, "submodules": submodules.splitlines(),
                    "casadi_version": CASADI_VERSION, "python": str(python),
                    "platform": platform.platform(), "library_hashes": binaries,
                    "source": str(source), "build": str(build), "openmp": False,
                    "pip_freeze": subprocess.check_output([str(python), "-m", "pip", "freeze"], text=True).splitlines()}
    (root / "dependency_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    exports = {"ACADOS_SOURCE_DIR": str(source), "FIXED_NMPC_DEPENDENCIES": str(root / "dependency_manifest.json")}
    lines = [f"export {key}={shlex.quote(value)}" for key, value in exports.items()]
    lines += [f"export LD_LIBRARY_PATH={shlex.quote(str(source / 'lib'))}:${{LD_LIBRARY_PATH:-}}",
              "export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1"]
    (root / "activate.sh").write_text("\n".join(lines) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    print(json.dumps(bootstrap(args.root, args.jobs), indent=2))
