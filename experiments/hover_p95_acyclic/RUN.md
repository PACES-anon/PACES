# Reproduce the acyclic measured-service P95 comparison

The [protocol](PROTOCOL.md) fixes the aircraft model, numerical conditions, timing boundary, paired starts, and reporting rules. The simulated aircraft executes the queue at 5-ms ticks. Each method plans every 200 ms. The two delivery deadlines are 50 and 100 ms.

## Score the archived measurements

From the checkout root, use Python with NumPy. The local report reads the verified episode and request tables and rejects mismatched registration, manifest or verifier hashes. The second command compares the two second-only policies at matching measured inputs and installation schedules.

```sh
p=experiments/hover_p95_acyclic
out=$(mktemp -d)
python -Bm experiments.hover_p95_acyclic.report --data "$p/data" --out "$out/results.json"
python -Bm experiments.hover_p95_acyclic.paired_outputs --data "$p/data" --out "$out/paired-outputs.json"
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
p=experiments/hover_p95_acyclic
common=(--campaign "$campaign" --starts "$starts" --hop "$install/hop")
taskset -c 23 "$py" -Bu -m experiments.hover_p95_acyclic.acquire measure --smoke \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/smoke"
taskset -c 5 "$py" -Bu -m experiments.hover_p95_acyclic.verify \
  "${common[@]}" --data "$out/smoke" --generated "$out/validation-cache" --out "$out/smoke-audit"
taskset -c 0 "$py" -B experiments/hover_p95_acyclic/watch_cpu.py "$out" >"$out/monitor.log" 2>&1 &
monitor_pid=$!
taskset -c 23 "$py" -Bu -m experiments.hover_p95_acyclic.acquire measure \
  "${common[@]}" --protocol "$p/PROTOCOL.md" --generated "$out/generated" --out "$out/flights"
taskset -c 5 "$py" -Bu -m experiments.hover_p95_acyclic.verify \
  "${common[@]}" --data "$out/flights" --generated "$out/validation-cache" --out "$out/audit"
touch "$out/stop-monitor"
wait "$monitor_pid"
cp "$out/core-stats.csv" "$out/audit/core-stats.csv"
cp "$out/host-stats.jsonl" "$out/audit/host-stats.jsonl"
cp "$out/flights/host-context.json" "$out/audit/host-context.json"
for name in manifest registration setup close; do
  cp "$out/flights/$name.json" "$out/audit/flight-$name.json"
done
"$py" -Bm experiments.hover_p95_acyclic.report --data "$out/audit" --out "$out/results.json"
"$py" -Bm experiments.hover_p95_acyclic.paired_outputs --data "$out/audit" --out "$out/paired-outputs.json"
"$py" -Bm experiments.hover_p95_acyclic.tail_event --data "$out/audit" \
  --archive "$out/flights" --mode optimized --out "$out/tail-event.json"
```

The arm named `second_30` installs the previous `hover_p95.backend` optimization. The arm named `optimized` installs `hover_p95_acyclic.backend`. Both restrict only the second scheduled release to horizon 30. The unrestricted `paces` arm and standalone `fixed_refined` arm are the registered numerical references.

The smoke test uses one separate development case, four flights and 80 requests. The formal run has 768 flights. The offline verifier replays the simulated plant at every tick and solves every submitted request independently. For each flight measured with a second-only policy, an additional worker runs the other version on the same predicted states in chronological order. It reconstructs the previous controls from its own returns and compares the input, horizon domain, objective and complete control sequence.

The monitor runs at 1 Hz on CPU 0 in the acquisition shell. It records full `/proc/stat`, the reported frequencies of CPUs 23 and 47, and available CPU accounting and quota files for its cgroup and ancestors. Before measurement, `host-context.json` records the parent and four workers' cgroup membership. Its SHA-256 is bound by `host_context_sha256` in the flight manifest; the verifier checks that all four workers share the parent's cgroup. These counters describe low-frequency host conditions, not the cause of an individual microsecond latency fluctuation.

## Recorded acquisition

The native archive is `/home/aa/paces-p95-acyclic-XEjgSizR` on `soar`. This correction has its own generated solvers, smoke data, formal data and offline audit; the preceding attempted optimization remains archived separately at `/home/aa/paces-p95-next-x77kc29g`. Neither campaign overwrites the other.

The single formal capture completed 768 flights and 15,360 requests. The offline audit verified 66,432 exclusions, 3,840 counterpart requests in each direction, every returned horizon/objective/control sequence, and exact plant replay. All 17 bound production-source hashes and all registered numerical/runtime settings passed validation. The 1-Hz observer was stopped after validation; the workstation remains running.

`tail_event.py` reads the verified request table, selects the largest request for the chosen arm, verifies its registered archive SHA, and extracts the raw per-generation GC counters and nested timing fields. Its output includes matching request rows from the other arms. On this campaign it selects `handoff_00_gust`, reverse 100 ms, cycle 9: the 22.595750-ms request contains one 21.409147-ms generation-2 collection.

The final development probe covered 216 three-way proposal batches, 14 edge cases, and 64 output-buffer lifetime checks. It compares the previous accepted implementation, the preceding attempted implementation, and this correction. Run probes separately from the formal latency acquisition:

```bash
taskset -c 5 "$py" -Bm experiments.hover_p95_acyclic.kernel_probe \
  --generated "$out/kernel-probe" --out "$out/kernel-probe.json"
```

