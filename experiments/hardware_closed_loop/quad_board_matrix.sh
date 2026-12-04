#!/usr/bin/env bash
# Onboard timing runs and post-run checks for the log-only quadrotor loop.
set -euo pipefail

if (( $# < 2 )); then
    echo "Usage: bash quad_board_matrix.sh RUNTIME NEW_OUTPUT [PRIOR_TRACE ...]" >&2
    exit 2
fi
runtime=$(realpath "$1")
output=$(realpath -m "$2")
sources=$(cd "$(dirname "$0")" && pwd)
shift 2
prior=()
for trace in "$@"; do
    prior+=("$(realpath -e "$trace")")
done
test "$(hostname -s)" = orangepi5max
test "$(uname -m)" = aarch64
test -s "$runtime/deployment-ready.json"
mkdir "$output"
cd "$output"
printf '%s\n' \
    'registered 50 release_age'     'registered 50 fixed_activation' \
    'near_hover 100 fixed_activation' 'near_hover 100 release_age' \
    'registered 100 fixed_activation' 'registered 100 release_age' \
    'near_hover 50 release_age'      'near_hover 50 fixed_activation' > conditions.txt
sha256sum "$sources"/quad_{board_loop,prefix_audit,full_audit,board_report}.py \
          "$sources/quad_board_matrix.sh" > sources.sha256
uname -a > board.txt
tr -d '\0' < /proc/device-tree/model >> board.txt
df -h . > disk-before.txt
source "$runtime/activate.sh"
export PATH="$runtime/toolchain/cmake/data/bin:$PATH"
export PYTHONPATH="$runtime/repo${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python="$runtime/native-reference/env/bin/python"

traces=()
status=0
while read -r start deadline timing; do
    run="$output/${start}-${deadline}ms-${timing}"
    printf 'Measuring %s\n' "$run"
    code=0
    "$python" -B "$sources/quad_board_loop.py" --runtime "$runtime" \
        --out "$run" --initial "$start" --deadline-ms "$deadline" --queue-timing "$timing" \
        --planner-cpu 4 --control-cpu 5 </dev/null > "$run.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$run.exit"
    if [[ -s "$run/trace.json.gz" && -s "$run/setup.json" && -s "$run/close.json" ]]; then
        traces+=("$run/trace.json.gz")
        "$python" -B "$sources/quad_prefix_audit.py" "$run/trace.json.gz" --hop "$runtime/hop" \
            > "$run/verification-orange-pi.json" || status=1
        if (( code != 0 )); then
            # A verified ground exit is a measured adverse result. An execution
            # or verifier error is an incomplete experiment and must surface.
            "$python" -B -c 'import json,sys; a=json.load(open(sys.argv[1])); sys.exit(0 if a.get("domain_exit")=="ground" and "software plant left supported domain" in (a.get("execution_error") or "") else 1)' \
                "$run/verification-orange-pi.json" || status=1
        fi
    else
        status=1
    fi
done < conditions.txt
if (( ${#traces[@]} > 0 )); then
    "$python" -B "$sources/quad_board_report.py" --hop "$runtime/hop" "${traces[@]}" \
        > timing-capture.json || status=1
    "$python" -B "$sources/quad_full_audit.py" --runtime "$runtime" --out "$output/full-check" \
        "${traces[@]}" "${prior[@]}" > full-check.log 2>&1 || status=1
fi
sha256sum -c sources.sha256 > source-check.log || status=1
df -h . > disk-after.txt
printf '%s\n' "$status" > suite.exit
exit "$status"
