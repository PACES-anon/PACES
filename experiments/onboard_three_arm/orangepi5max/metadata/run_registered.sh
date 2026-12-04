#!/usr/bin/env bash
set -euo pipefail
base=/home/orangepi/paces-onboard/20261122
root="$base/runtime"
run="$base/three-arm-01"
test -f "$root/deployment-ready.json"
test ! -e "$run"
mkdir "$run"
/usr/bin/python3 "$base/observe_board.py" > "$run/hardware-before.json"
source "$root/activate.sh"
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
cd "$root/repo"
set +e
taskset -c 4 "$root/native-reference/env/bin/python" -B -m experiments.onboard_three_arm.replay measure --runtimes "$root/worker_runtimes.json" --hop "$root/hop" --generated "$run/generated" --out "$run/results" > "$run/replay.log" 2>&1
code=$?
set -e
/usr/bin/python3 "$base/observe_board.py" > "$run/hardware-after.json"
printf '%s\n' "$code" > "$run/exit-code.txt"
if [[ "$code" -eq 0 ]]; then
  "$root/native-reference/env/bin/python" -B -m experiments.onboard_three_arm.replay verify --out "$run/results" > "$run/reverify.log" 2>&1
fi
exit "$code"
