#!/usr/bin/env bash
# Source, numerical inputs and native dependencies are verified before building.
# This command prepares the instance. It does not start any timed experiment.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: install_rental.sh ABSOLUTE_INSTALL_ROOT [BUILD_JOBS]" >&2
    exit 2
fi
root=$(realpath -m "$1")
jobs=${2:-4}
kit=$(cd "$(dirname "$0")" && pwd)
[[ "$root" != "/" && "$root" != "$kit" && "$(uname -sm)" == "Linux x86_64" ]]
[[ "$jobs" =~ ^[1-9][0-9]*$ ]]
for cmd in git cc c++ make sha256sum tar; do command -v "$cmd" >/dev/null; done
if ! grep -q -w avx /proc/cpuinfo; then echo "Native AVX is required" >&2; exit 1; fi
mkdir -p "$root"
cd "$kit"
sha256sum --quiet -c SHA256SUMS
if [[ -e "$root/deployment-ready.json" ]]; then
    echo "Existing verified deployment; choose a new destination to build again." >&2
    exit 1
fi
if [[ ! -x "$root/python/bin/python3.12" ]]; then tar --no-same-owner -xzf cpython312-linux.tar.gz -C "$root"; fi
py="$root/python/bin/python3.12"
"$py" -c 'import platform,sys; assert sys.version_info[:3] == (3,12,12) and platform.machine() == "x86_64"'
if [[ ! -x "$root/toolchain/cmake/data/bin/cmake" ]]; then
    "$py" -m pip install --disable-pip-version-check --no-deps --no-index --target "$root/toolchain" "$kit"/cmake-3.24.0-*.whl
fi
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_NO_BUILD_ISOLATION=1
export PIP_FIND_LINKS="$kit/linux-wheels"
export GIT_ALLOW_PROTOCOL=file
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
if [[ -e "$root/repo" ]]; then
    (cd "$root/repo" && sha256sum --quiet -c "$kit/repo.SHA256SUMS")
else
    mkdir -p "$root/repo"
    tar --no-same-owner -xzf repo-source.tar.gz -C "$root/repo"
    (cd "$root/repo" && sha256sum --quiet -c "$kit/repo.SHA256SUMS")
fi
if [[ ! -e "$root/hop" ]]; then git clone --quiet --no-checkout "$kit/hop.bundle" "$root/hop"; fi
git -C "$root/hop" checkout --quiet --detach 6efd35e2b468b1e4e07f1c177b15129a9d56516f
test -z "$(git -C "$root/hop" status --porcelain --untracked-files=no)"
(cd "$root/hop" && echo '300037af8cefede1699101232e204366ec41221ac74056f26753a49ee00aea52  systems.py' | sha256sum -c -)
src="$root/native-reference/deps/acados"
if [[ ! -e "$src" ]]; then
    mkdir -p "$src"
    tar --no-same-owner -xzf "$kit/acados-source.tar.gz" -C "$src" --strip-components=1
fi
test "$(git -C "$src" rev-parse HEAD)" = 503364817c872d474ab5bed219c26760ac267769
install -Dm755 "$kit/t_renderer" "$src/bin/t_renderer"
cd "$root/repo"
if [[ ! -e "$root/native-reference/dependency_manifest.json" ]]; then
    "$py" -B -m experiments.fixed_nmpc.bootstrap --root "$root/native-reference" --jobs "$jobs"
fi
runner="$root/native-reference/env/bin/python"
if [[ ! -e "$root/native-avx/worker_runtimes.json" ]]; then
    if [[ -e "$root/native-avx" ]]; then
        mv "$root/native-avx" "$(mktemp -d "$root/failed-native-avx.XXXXXXXX")/partial"
    fi
    "$runner" -B -m experiments.dispatch_latency.runtime --reference-root "$root/native-reference" --output "$root/native-avx" --jobs "$jobs"
fi
source "$root/native-avx/activate.sh"
"$runner" -B - "$root" "$kit" <<'PY'
import ctypes
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path
from experiments.strict_runtime import run
from experiments.strict_runtime.gc_probe import DEFAULT_DATA, load_incident
from experiments.dispatch_latency.runtime import verify_runtime
from acados_template import AcadosOcpSolver
root, kit = map(Path, sys.argv[1:])
for target in ("blasfeo", "hpipm", "acados"):
    ctypes.CDLL(str(root / f"native-avx/deps/acados/lib/lib{target}.so"))
runtime = verify_runtime("AVX", require_loaded=True)
stored = json.loads((kit / "numerical_sources.json").read_text())
assert run.source_map() == stored
assert run.declaration()["factory"] == "experiments.strict_runtime.factory:make_controller"
_, _, _, incident = load_incident(DEFAULT_DATA)
report = dict(python=sys.version, compiler=subprocess.check_output(["cc","--version"], text=True).splitlines()[0],
              cmake=subprocess.check_output(["cmake","--version"], text=True).splitlines()[0],
              kernel=platform.release(), machine=platform.machine(), runtime=runtime,
              registered_sources=len(stored), incident_shard=incident["sha256"],
              package_checksums=hashlib.sha256((kit / "SHA256SUMS").read_bytes()).hexdigest())
with (root / "deployment-ready.json").open("x") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print("Verified native rental deployment:", root / "deployment-ready.json")
PY
