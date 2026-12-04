# Reproduce the next measured-service P95 comparison

The [protocol](PROTOCOL.md) fixes the aircraft model, numerical conditions, timing boundary, paired starts, and reporting rules. The simulated aircraft executes the queue at 5-ms ticks. Each method plans every 200 ms. The two delivery deadlines are 50 and 100 ms.

## Score the archived measurements

From the checkout root, use Python with NumPy. The local report reads the verified episode and request tables and rejects mismatched registration, manifest or verifier hashes. The second command compares the two second-only policies at matching measured inputs and installation schedules.

```sh
p=experiments/hover_p95_next
out=$(mktemp -d)
python -Bm experiments.hover_p95_next.report --data "$p/data" --out "$out/results.json"
python -Bm experiments.hover_p95_next.paired_outputs --data "$p/data" --out "$out/paired-outputs.json"
cmp "$out/results.json" "$p/data/results.json"
cmp "$out/paired-outputs.json" "$p/data/paired-outputs.json"
```

## Repeat the closed-loop acquisition

Run Bash from the checkout root on `soar` using the [registered AMD deployment](../hover_install_tick/RUN.md). The commands below reproduce the campaign's cache preparation. Each measured arm and each offline reference has a private writable copy of the generated solvers. The optimized workers compile the two additional kernels during initialization. All controllers start each flight with freshly reset planning history. State prediction, policy dispatch, all attempted candidates and certificates, SQP, recovery and queue validation are charged. Workers execute serially with ordinary GC enabled.

```bash
set -e
install=/home/aa/paces-hover-7965wx-20261120.qjHkru/install
campaign="$install/campaigns/soar-hover-7965wx"
source "$install/native-avx/activate.sh"
export PYTHONPATH="$PWD"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
py="$install/native-reference/env/bin/python"
out=$(mktemp -d)
prior=/home/aa/paces-p95-hVU7EPu7
mkdir -p "$out/generated" "$out/validation-cache"
for mode in paces second_30 fixed_refined; do
  cp -a --reflink=auto "$prior/generated/$mode" "$out/generated/$mode"
done
cp -a --reflink=auto "$prior/generated/optimized" "$out/generated/optimized"
for mode in full singleton fixed_refined; do
  cp -a --reflink=auto "$prior/validation-cache/$mode" "$out/validation-cache/$mode"
done
for mode in second_30 optimized; do
  cp -a --reflink=auto "$prior/generated/optimized" "$out/validation-cache/peer-$mode"
done
starts=experiments/hover_handoff_value/data/registration.json
p=experiments/hover_p95_next
common=(--campaign "$campaign" --starts "$starts" --hop "$install/hop")
taskset -c 23 "$py" -Bu -m experiments.hover_p95_next.acquire measure --smoke \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/smoke"
taskset -c 5 "$py" -Bu -m experiments.hover_p95_next.verify \
  "${common[@]}" --data "$out/smoke" --generated "$out/validation-cache" --out "$out/smoke-audit"
taskset -c 0 "$py" -B experiments/rental_hover_repeat/workstation/watch_cpu.py "$out" >"$out/monitor.log" 2>&1 &
monitor_pid=$!
taskset -c 23 "$py" -Bu -m experiments.hover_p95_next.acquire measure \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/flights"
taskset -c 5 "$py" -Bu -m experiments.hover_p95_next.verify \
  "${common[@]}" --data "$out/flights" --generated "$out/validation-cache" --out "$out/audit"
touch "$out/stop-monitor"
wait "$monitor_pid"
cp "$out/core-stats.csv" "$out/audit/core-stats.csv"
for name in manifest registration setup close; do
  cp "$out/flights/$name.json" "$out/audit/flight-$name.json"
done
"$py" -Bm experiments.hover_p95_next.report --data "$out/audit" --out "$out/results.json"
"$py" -Bm experiments.hover_p95_next.paired_outputs --data "$out/audit" --out "$out/paired-outputs.json"
```

The arm named `second_30` installs the previous `hover_p95.backend` optimization. The arm named `optimized` installs `hover_p95_next.backend`. Both restrict only the second scheduled release to horizon 30. The unrestricted `paces` arm and standalone `fixed_refined` arm are the registered numerical references.

The smoke test uses one separate development case, four flights and 80 requests. The formal run has 768 flights. The offline verifier replays the simulated plant at every tick and solves every submitted request independently. For each flight measured with a second-only policy, an additional worker runs the other version on the same predicted states in chronological order. It reconstructs the previous controls from its own returns and compares the input, horizon domain, objective and complete control sequence.

## Recorded acquisition

The native archive is on `soar` at `/home/aa/paces-p95-next-x77kc29g`. The recorded flight-window endpoints are Unix nanoseconds `1795252835981259370` and `1795252993430240374`. The source checkout, native caches, compressed flight shards, independent verification and host samples are stored there. The full four-arm campaign follows `smoke-final` and `smoke-final-audit`, which are bound to the final implementation. The earlier `smoke` records a preceding development checkpoint.

## Recheck the implementation probes

The first probe covers 160 complete native proposal pairs and 14 edge or generic-fallback cases. Proposal numbers may differ at final binary64 digits. Their admissibility for pruning still comes from the registered strict interval evaluator. The second probe checks request-local output storage, numerical endpoints, malformed inputs and fallback cases. Run these outside timed flight acquisition.

```bash
taskset -c 5 "$py" -Bm experiments.hover_p95_next.kernel_probe \
  --generated "$out/kernel-probe" --out "$out/kernel-probe.json"
taskset -c 5 "$py" -Bm experiments.hover_p95_next.binding_probe \
  --generated "$out/binding-probe" --out "$out/binding-probe.json"
```
