#!/usr/bin/env bash
set -euo pipefail
b=$(realpath "$1")
root="$b/install"
name=soar-hover-7965wx
cpu=23
export LC_ALL=C PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
# This is a shared workstation. PID isolation supplies the same preflight scope
# as the two rental containers. Start/end snapshots record the actual host CPUs.
while [[ ! -s "$b/build.exit" ]]; do sleep 2; done
test "$(cat "$b/build.exit")" = 0
test -e "$root/deployment-ready.json"
date -u +"%FT%TZ" > "$b/formal.started"
grep -E '^cpu(23|47) ' /proc/stat > "$b/workstation-cpu-before.txt"
hostname > "$b/workstation-model.txt"
lscpu >> "$b/workstation-model.txt"
taskset -pc $$ >> "$b/workstation-model.txt"
cat /proc/self/cgroup >> "$b/workstation-model.txt"
unshare --user --map-current-user --mount-proc --pid --fork -- bash "$b/kit/run-confirmation.sh" "$root" "$cpu" "$name"
grep -E '^cpu(23|47) ' /proc/stat > "$b/workstation-cpu-after.txt"
cd "$root/repo"
p="$root/native-reference/env/bin/python"
source "$root/native-avx/activate.sh"
export PYTHONPATH="$root/repo"
out="$root/campaigns/$name"
"$p" -B "$b/frozen_inputs.py" compare --reference "$b/historical-audit" --current "$out/audit" --out "$b/input-comparison.json"
taskset -c "$cpu" "$p" -u -B "$b/frozen_inputs.py" replay --reference "$b/historical-audit" --current "$out/audit" --out "$b/frozen-comparison" --runtimes "$root/native-avx/worker_runtimes.json" --hop "$root/hop" --generated "$root/generated/historical-frozen"
"$p" -B "$b/frozen_inputs.py" verify --reference "$b/historical-audit" --current "$out/audit" --out "$b/frozen-comparison"
date -u +"%FT%TZ" > "$b/formal.finished"
