#!/usr/bin/env bash
set -euo pipefail
cd /home/aa/.cache/paces-simulation/scout-fixed-20261114-3a2802e
scout_python=/home/aa/.cache/paces-simulation/fixed-nmpc.wZUxU2pS/env/bin/python
scout_model="$PWD/model"
scout_study="$PWD/study"
export TZ=Asia/Shanghai
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
step() {
    local name="$1"
    shift
    date -Is > "$scout_study/${name}.started"
    printf '%s\n' "$name" > "$scout_study/current_step"
    if "$@" > "$scout_study/${name}.log" 2>&1; then
        date -Is > "$scout_study/${name}.completed"
    else
        local code=$?
        printf '%s %s\n' "$name" "$code" > "$scout_study/FAILED"
        exit "$code"
    fi
}
step development taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run measure --phase development --model "$scout_model" --shared-host-confirmed --out "$scout_study/development"
step development_verify taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run verify --model "$scout_model" --data "$scout_study/development"
step selection taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run select --data "$scout_study/development" --out "$scout_study/selection.json"
step development_report "$scout_python" -B -m experiments.scout_fixed_mpc.run report --data "$scout_study/development" --out "$scout_study/development/report"
step immediate taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run measure --phase immediate --model "$scout_model" --shared-host-confirmed --selection "$scout_study/selection.json" --out "$scout_study/immediate"
step measured taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run measure --phase measured --model "$scout_model" --shared-host-confirmed --selection "$scout_study/selection.json" --out "$scout_study/measured"
for phase in immediate measured; do
    step "${phase}_verify" taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run verify --model "$scout_model" --data "$scout_study/$phase"
    step "${phase}_audit" taskset -c 23 "$scout_python" -B -m experiments.scout_fixed_mpc.run audit --data "$scout_study/$phase"
    step "${phase}_report" "$scout_python" -B -m experiments.scout_fixed_mpc.run report --data "$scout_study/$phase" --out "$scout_study/$phase/report"
done
date -Is > "$scout_study/COMPLETE"
printf '%s\n' complete > "$scout_study/current_step"
