#!/usr/bin/env bash
# Usage: bash run_board.sh [output-directory]; accepts the same directory to resume.
set -euo pipefail
kit_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=${1:-"$kit_dir/measure"}
mkdir -p -- "$out"
out=$(cd -- "$out" && pwd)
cd -- "$kit_dir"
sha256sum --quiet -c SHA256SUMS
test "$(hostname -s)" = orangepi5max
test "$(uname -m)" = aarch64
runtime=/home/orangepi/paces-onboard/20261122/runtime
test -s "$runtime/deployment-ready.json"
test -s "$runtime/worker_runtimes.json"
test -x "$runtime/native-reference/env/bin/python"
test -f "$runtime/hop/systems.py"

snapshot() {
  {
    uname -a
    tr -d '\000' < /proc/device-tree/model
    printf '\n'
    if command -v findmnt >/dev/null; then findmnt -no SOURCE,FSTYPE /; fi
    cat /proc/sys/kernel/random/boot_id /proc/loadavg
    for path in /sys/devices/system/cpu/cpu{4,5}/cpufreq/{scaling_governor,scaling_min_freq,scaling_max_freq} /sys/class/thermal/thermal_zone*/temp; do
      if [[ -r "$path" ]]; then printf '%s ' "$path"; cat "$path"; fi
    done
  } > "$1"
}

if [[ ! -e "$out/host-before.txt" ]]; then snapshot "$out/host-before.txt"; fi
trap 'snapshot "$out/host-after.txt"' EXIT
# Activate the same Python, native dependencies and compiler tools used by formal-48.
source "$runtime/activate.sh"
export PATH="$runtime/toolchain/cmake/data/bin:$PATH"
export PYTHONPATH="$kit_dir:$runtime/repo" PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd -- "$runtime/repo"
"$runtime/native-reference/env/bin/python" -B "$kit_dir/trial.py" \
  --runtime "$runtime" --out "$out"
