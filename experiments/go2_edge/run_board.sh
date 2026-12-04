#!/bin/sh
# Invoke once from the deployed kit. The standalone heat block (if any) should finish first.
set -eu
R=$(pwd -P)
OUT=$R/evidence
EDGE=$R/experiments/go2_edge
PY=/usr/bin/python3
test -d "$OUT"
test ! -e "$OUT/campaign"
isolate() { sh "$EDGE/isolated.sh" "$R" "$OUT" "$@"; }

{
    date -u
    cat /proc/device-tree/model | tr -d '\000'
    echo
    uname -a
    head -1 /etc/nv_tegra_release
    cat /proc/sys/kernel/random/boot_id
    grep -E 'MemTotal|MemAvailable' /proc/meminfo
    grep Cpus_allowed_list /proc/self/status
    nvpmodel -q 2>&1 || true
    for policy in /sys/devices/system/cpu/cpufreq/policy*; do
        echo "$policy"; cat "$policy/related_cpus" "$policy/scaling_governor" "$policy/scaling_min_freq" "$policy/scaling_max_freq"
    done
    isolate -c 'import sys,numpy,scipy,mujoco; print(sys.version, numpy.__version__,scipy.__version__,mujoco.__version__)'
} > "$OUT/board.txt"
isolate -c 'import json,os,socket; n=[n for _,n in socket.if_nameindex()]; d=sorted(os.listdir("/dev")); assert n==["lo"] and not os.path.exists("/run/jtop.sock") and not any(s.startswith(("ttyTHS","ttyUSB","ttyACM","spidev","i2c-","gpiochip","can")) for s in d);print(json.dumps(dict(interfaces=n,devices=d,robot_output=False,sink="MuJoCo mjData.ctrl",solver_cpu=5,physics_cpu=4)))' > "$OUT/isolation.json"
(cd "$R" && sha256sum -c --quiet sources.sha256 && cd model && sha256sum -c --quiet SHA256SUMS)
isolate -m experiments.go2_edge.course_run --model /bench/model --out /out/preflight --case-id development-preflight \
    --method paces --offset-world-x .018 --offset-world-y -.025 --offset-yaw .018 --duration-s 1 --physics-cpu 4 --planner-cpu 5 > "$OUT/preflight.log" 2>&1
isolate -m experiments.go2_edge.course_run --model /bench/model --replay /out/preflight >> "$OUT/preflight.log" 2>&1
isolate -m experiments.go2_edge.verify_plans /out/preflight --out /out/preflight/verify_plans.json >> "$OUT/preflight.log" 2>&1

# The host monitoring process reads sensors. The isolated planner cannot see the monitoring socket.
taskset -c 1 "$PY" "$EDGE/telemetry.py" --out "$OUT/campaign-thermal" --seconds 6000 \
    --stop-file "$OUT/timing.finished" > "$OUT/campaign-thermal.log" 2>&1 &
sensor=$!
trap 'touch "$OUT/timing.finished"' EXIT
isolate -m experiments.go2_edge.collect run --model /bench/model --out /out/campaign --physics-cpu 4 --planner-cpu 5 > "$OUT/campaign.log" 2>&1
touch "$OUT/timing.finished"
wait "$sensor"
trap - EXIT
isolate -m experiments.go2_edge.report /out/campaign --out /out/report > "$OUT/report.log" 2>&1
date -u > "$OUT/metrics.ready"

# All reconstruction takes place after the timed runs have ended.
isolate -m experiments.go2_edge.verify_plans /out/campaign --out /out/verify_plans.json > "$OUT/verify-plans.log" 2>&1 &
planner_audit=$!
ls -d "$OUT"/campaign/go2_*/trial.json | xargs -P 3 -n 1 sh -ec '
    trial=$(basename "$(dirname "$1")")
    taskset -c 4-7 sh experiments/go2_edge/isolated.sh "$PWD" "$PWD/evidence" \
      -m experiments.go2_edge.course_run --model /bench/model --replay "/out/campaign/$trial" \
      > "$PWD/evidence/campaign/$trial/verify_plant.log" 2>&1
' audit
wait "$planner_audit"
date -u > "$OUT/audit.finished"
