#!/usr/bin/env bash
# AGX-only deployment adapter; numerical sources remain frozen.
# Derived from the archived installer; only the destination guard differs.
# No sudo or system changes.
set -euo pipefail
[[ $# -ge 2 && $# -le 3 ]] || { echo 'Usage: install_offline.sh KIT RUNTIME_ROOT [JOBS]' >&2; exit 2; }
kit=$(realpath "$1")
root=$(realpath -m "$2")
jobs=${3:-4}
[[ "$(uname -sm)" == 'Linux aarch64' && "$(id -u)" != 0 ]]
[[ "$root" == /home/zzxnb/paces-onboard/*/runtime && "$jobs" =~ ^[1-9][0-9]*$ ]]
[[ ! -e "$root/deployment-ready.json" ]] || { echo 'Already installed; choose a new runtime directory.' >&2; exit 1; }
system_before=$(/usr/bin/python3 --version)
system_link_before=$(readlink -f /usr/bin/python3)
(cd "$kit" && sha256sum --quiet -c SHA256SUMS)
mkdir -p "$root"
if [[ ! -x "$root/python/bin/python3.12" ]]; then
  tar --no-same-owner -xzf "$kit/python-aarch64.tar.gz" -C "$root"
fi
py="$root/python/bin/python3.12"
"$py" -c 'import platform,sys; assert platform.machine()=="aarch64" and sys.version_info[:3]==(3,12,15)'
if [[ ! -x "$root/toolchain/cmake/data/bin/cmake" ]]; then
  "$py" -m pip install --no-index --no-deps --disable-pip-version-check --target "$root/toolchain" "$kit"/wheels/cmake-3.24.0-*.whl
fi
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PIP_NO_INDEX=1 PIP_NO_BUILD_ISOLATION=1
export PIP_FIND_LINKS="$kit/wheels" GIT_ALLOW_PROTOCOL=file
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ ! -d "$root/repo" ]]; then
  mkdir "$root/repo"
  tar --no-same-owner -xzf "$kit/repo-source.tar.gz" -C "$root/repo"
fi
(cd "$root/repo" && sha256sum --quiet -c "$kit/repo.SHA256SUMS")
if [[ ! -d "$root/hop" ]]; then
  git init --quiet "$root/hop"
  git -C "$root/hop" bundle unbundle "$kit/hop.bundle"
  printf '%s\n' 6efd35e2b468b1e4e07f1c177b15129a9d56516f > "$root/hop/.git/shallow"
fi
git -C "$root/hop" checkout --quiet --detach 6efd35e2b468b1e4e07f1c177b15129a9d56516f
[[ -z "$(git -C "$root/hop" status --porcelain --untracked-files=no)" ]]
source_dir="$root/native-reference/deps/acados"
if [[ ! -d "$source_dir" ]]; then
  mkdir -p "$source_dir"
  tar --no-same-owner -xzf "$kit/acados-source.tar.gz" --strip-components=1 -C "$source_dir"
fi
[[ "$(git -C "$source_dir" rev-parse HEAD)" == 503364817c872d474ab5bed219c26760ac267769 ]]
mkdir -p "$source_dir/bin/renderer-compat"
tar --touch --no-same-owner -xzf "$kit/renderer-compat.tar.gz" -C "$source_dir/bin/renderer-compat"
install -Dm755 "$kit/t_renderer" "$source_dir/bin/t_renderer.bin"
cat > "$source_dir/bin/t_renderer" <<'RENDERER'
#!/bin/sh
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
lib="$here/renderer-compat/lib/aarch64-linux-gnu"
exec "$lib/ld-linux-aarch64.so.1" --library-path "$lib" "$here/t_renderer.bin" "$@"
RENDERER
chmod 755 "$source_dir/bin/t_renderer"
"$source_dir/bin/t_renderer" --version
cd "$root/repo"
"$py" -B -m experiments.onboard_hover_replay.runtime --root "$root" --jobs "$jobs"
runner="$root/native-reference/env/bin/python"
"$runner" -m pip install --no-index --no-deps threadpoolctl==3.8.0
"$runner" -m pip check
[[ "$(/usr/bin/python3 --version)" == "$system_before" && "$(readlink -f /usr/bin/python3)" == "$system_link_before" ]]
"$runner" -B - "$root" "$kit" "$system_before" "$system_link_before" <<'PY'
import hashlib,json,platform,subprocess,sys
from pathlib import Path
root,kit=map(Path,sys.argv[1:3])
record={'schema':1,'python':sys.version,'system_python':sys.argv[3], 'system_python_link':sys.argv[4],
 'platform':platform.platform(),'machine':platform.machine(),
 'kit_checksums_sha256':hashlib.sha256((kit/'SHA256SUMS').read_bytes()).hexdigest(),
 'compiler':subprocess.check_output(['cc','--version'],text=True).splitlines()[0],
 'cmake':subprocess.check_output(['cmake','--version'],text=True).splitlines()[0],
 'native_preflight':json.loads((root/'native-preflight.json').read_text()),
 'pip_freeze':subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines()}
(root/'deployment-ready.json').write_text(json.dumps(record,indent=2)+'\n')
print('Verified isolated native environment:',root/'deployment-ready.json')
PY
