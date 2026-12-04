#!/usr/bin/env bash
set -euo pipefail
base=/home/zzxnb/paces-onboard/20261122
root="$base/runtime"
stage="${1:?stage required}"
case "$stage" in preflight|smoke|formal) ;; *) exit 2 ;; esac
run="$base/restore-p95-$stage-01"
preflight="$base/restore-p95-preflight-01"
smoke_run="$base/restore-p95-smoke-01"
test ! -e "$run"
mkdir "$run"

finish() {
    local final_code=$?
    trap - EXIT
    set +e
    /usr/bin/python3 "$base/observe_board.py" > "$run/hardware-after.json" 2> "$run/hardware-after.log"
    local observe_code=$?
    printf '%s\n' "$observe_code" > "$run/hardware-after-exit-code.txt"
    if [[ "$final_code" -eq 0 && "$observe_code" -ne 0 ]]; then final_code=$observe_code; fi
    # A zero here means prerequisites, the stage, its separate re-verification,
    # and both hardware snapshots have all completed successfully.
    printf '%s\n' "$final_code" > "$run/exit-code.txt"
    exit "$final_code"
}
trap finish EXIT

source "$root/activate.sh"
export PATH="$root/toolchain/cmake/data/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$root/repo"
python="$root/native-reference/env/bin/python"
set +e
/usr/bin/python3 "$base/observe_board.py" > "$run/hardware-before.json" 2> "$run/hardware-before.log"
observe_code=$?
set -e
printf '%s\n' "$observe_code" > "$run/hardware-before-exit-code.txt"
if [[ "$observe_code" -ne 0 ]]; then exit "$observe_code"; fi

if [[ "$stage" != preflight ]]; then
    "$python" -B - "$preflight" "$smoke_run" "$stage" > "$run/prerequisite.log" 2>&1 <<'PY'
from pathlib import Path
import json
import sys
from experiments.agx_restore_p95_20261122 import replay

preflight, smoke, stage = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
def completed(path):
    for name in ("stage-exit-code.txt", "reverify-exit-code.txt", "exit-code.txt"):
        if not (path / name).is_file() or (path / name).read_text().strip() != "0":
            raise ValueError("Prerequisite has not completed: " + str(path / name))
completed(preflight)
replay.validate_preflight(json.loads((preflight / "probe.json").read_text()), replay.source_manifest())
if stage == "formal":
    completed(smoke)
    result = smoke / "results"
    summary = json.loads((result / "summary.json").read_text())
    completion = json.loads((result / "completion.json").read_text())
    registration = json.loads((result / "registration.json").read_text())
    if (summary.get("smoke") is not True or summary.get("verified_within_board") is not True
            or summary.get("protocol_complete") is not True
            or summary.get("paired_groups") != 9 or summary.get("returns") != 36
            or summary.get("check_failures")
            or completion.get("verified_within_board") is not True
            or completion.get("summary_sha256") != replay.digest(result / "summary.json")
            or registration.get("sources") != replay.source_manifest()
            or registration.get("kernel_preflight_sha256") != replay.digest(preflight / "probe.json")):
        raise ValueError("Smoke is not an accepted same-source nine-input prerequisite")
print("Accepted prerequisites for", stage)
PY
fi

set +e
if [[ "$stage" == preflight ]]; then
    taskset -c 4 "$python" -B -m experiments.agx_restore_p95_20261122.native_probe \
        --out "$run/probe.json" --generated "$run/generated" \
        --runtimes "$root/worker_runtimes.json" --hop "$root/hop" > "$run/replay.log" 2>&1
else
    smoke_args=()
    if [[ "$stage" == smoke ]]; then smoke_args=(--smoke); fi
    taskset -c 4 "$python" -B -m experiments.agx_restore_p95_20261122.replay measure \
        --variant restore_p95 "${smoke_args[@]}" --kernel-preflight "$preflight/probe.json" \
        --runtimes "$root/worker_runtimes.json" --hop "$root/hop" \
        --generated "$run/generated" --out "$run/results" > "$run/replay.log" 2>&1
fi
stage_code=$?
set -e
printf '%s\n' "$stage_code" > "$run/stage-exit-code.txt"
if [[ "$stage_code" -ne 0 ]]; then exit "$stage_code"; fi

set +e
if [[ "$stage" == preflight ]]; then
    "$python" -B - "$run/probe.json" > "$run/reverify.log" 2>&1 <<'PY'
from pathlib import Path
import json
import sys
from experiments.agx_restore_p95_20261122 import replay
path = Path(sys.argv[1])
record = json.loads(path.read_text())
replay.validate_preflight(record, replay.source_manifest())
print(json.dumps({"passed": True, "records": record["records"],
                  "endpoint_count": record["endpoint_count"], "sha256": replay.digest(path)}))
PY
else
    "$python" -B -m experiments.agx_restore_p95_20261122.replay verify \
        --out "$run/results" > "$run/reverify.log" 2>&1
fi
verify_code=$?
set -e
printf '%s\n' "$verify_code" > "$run/reverify-exit-code.txt"
exit "$verify_code"
