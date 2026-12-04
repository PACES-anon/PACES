#!/usr/bin/env bash
set -euo pipefail
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:-"$kit/equivalence"}
if [[ "$out" != /* ]]; then out="$PWD/$out"; fi
runtime=/home/orangepi/paces-onboard/20261122/runtime
test "$(hostname -s)" = orangepi5max
cd "$kit"
sha256sum --quiet -c SHA256SUMS
source "$runtime/activate.sh"
export PATH="$runtime/toolchain/cmake/data/bin:$PATH" PYTHONPATH="$kit:$runtime/repo" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PACES_OPI_PROBE_DIR
if [[ ${PACES_REPLAY_SHADOW:-0} == 1 ]]; then
    test -f "$kit/optimizer/shadow.py"
    export PACES_OPI_PROBE_DIR="$out/shadow"
fi
cd "$runtime/repo"
"$runtime/native-reference/env/bin/python" -B "$kit/replay.py" "$kit" "$runtime" "$out"
