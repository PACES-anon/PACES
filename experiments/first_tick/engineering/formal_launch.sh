#!/usr/bin/env bash
set -euo pipefail
study=/home/aa/.cache/paces-simulation/first-tick.pD2FH0gh
runtime=/home/aa/.cache/paces-simulation/fixed-nmpc.wZUxU2pS
trap 'result=$?; printf "%s\n" "$result" > "$study/exit_code"' EXIT
cd "$study/repo"
. "$runtime/activate.sh"
export FIRST_TICK_TEST_GENERATED="$study/test-generated"
make first-tick NMPC_ENV="$runtime" HOP_SOURCE="$runtime/hop" NMPC_CPU=23 FIRST_TICK_GENERATED="$study/generated" FIRST_TICK_OUT="$study/data"
make first-tick-check NMPC_ENV="$runtime" HOP_SOURCE="$runtime/hop" FIRST_TICK_DATA="$study/data" FIRST_TICK_AUDIT="$study/reproduction" > "$study/reproduction.log" 2>&1
