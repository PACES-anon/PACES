#!/usr/bin/env bash
set -euo pipefail
base=/home/zzxnb/paces-onboard/20261122
root="$base/runtime"
stage="${1:?stage required}"
case "$stage" in smoke-proposal|smoke-interval|formal-proposal|formal-interval) ;; *) exit 2;; esac
variant="${stage#*-}"
run="$base/hotspot-$stage-01"
test ! -e "$run"
mkdir "$run"
source "$root/activate.sh"
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$root/repo"
/usr/bin/python3 "$base/observe_board.py" > "$run/hardware-before.json"
smoke=()
if [[ "$stage" == smoke-* ]]; then smoke=(--smoke); fi
set +e
taskset -c 4 "$root/native-reference/env/bin/python" -B -m experiments.agx_hotspot_20261122.replay measure --variant "$variant" "${smoke[@]}" --runtimes "$root/worker_runtimes.json" --hop "$root/hop" --generated "$run/generated" --out "$run/results" > "$run/replay.log" 2>&1
code=$?
set -e
/usr/bin/python3 "$base/observe_board.py" > "$run/hardware-after.json"
printf '%s\n' "$code" > "$run/exit-code.txt"
if [[ "$code" -eq 0 ]]; then
 "$root/native-reference/env/bin/python" -B -m experiments.agx_hotspot_20261122.replay verify --out "$run/results" > "$run/reverify.log" 2>&1
fi
exit "$code"
