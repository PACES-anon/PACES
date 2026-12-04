# Scout Mini settling with measured planner delivery

This run compares Full, PACES and the fixed horizon selected on the guarded Scout development set. All three use the same MuJoCo plant, wheel guard, costs, guidance, solver settings and timing wrapper. The 50 and 100 ms values are **delivery deadlines**. Planning requests arrive every 200 ms in both conditions. The 2 ms low-level governor has priority. Its measured service and the measured planner service determine which plan the simulated robot actually executes.

The fixed horizon comes from the [archived development sweep](../task_value/data/guard_selection/selection.json). The [measurement protocol](protocol.json) pins this selection, the 48-start design and the guarded execution registration by SHA-256. There are 576 eight-second episodes. Each method runs on each start and deadline in both the original counterbalanced order and its exact reverse. See the [guarded plant documentation](../scout_execution_guard/README.md) for the success thresholds and physical constraints.

## Check the published data

The [summary](data/summary.json) gives settling time, success counts, request P95, execution cost and paired intervals for each order and deadline. The [measurement manifest](data/raw/protocol.json) records the timing environment and the raw archive checksum. To recompute these results from all 576 episode records and their replay proofs, run from the repository root with Python and NumPy.

```sh
study=experiments/task_value_measured/data
python -B -m experiments.task_value_measured.verify summary \
  --data "$study/raw" --proof "$study/proof" --out "$study/summary.json" --check
python -B -m experiments.task_value.report --check
```

## Reproduce the measurement

From the repository root, use a Python environment with the project's numerical dependencies and MuJoCo 3.10.0, and supply the [registered Scout plant](../scout_mujoco/README.md). Set `PYTHON` to the interpreter, `MODEL` to the directory containing the prepared `model.xml`, `CPU` to an available logical CPU, and `OUT` to a new output directory.

```sh
taskset -c "$CPU" "$PYTHON" -B -m experiments.task_value_measured.runner measure \
  --model "$MODEL" --out "$OUT"
```

A timing run uses one Linux CPU and one thread per numerical library. The recorded environment includes CPU affinity, available cgroup accounting and native module hashes. Physical host exclusivity is unverified. For a six-episode installation check, replace `measure` with `smoke` and choose a separate output directory. Smoke results carry a distinct marker and cannot be loaded as a full campaign.

The runner writes one compressed checkpoint per start and order under `parts/`. After an interruption, repeat the measurement command with `--resume` on the same instance and CPU. Only a partially written six-episode group is repeated. The result includes the complete archive `episodes.jsonl.gz`, an environment and hash manifest in `protocol.json`, and a record of any resumed sessions. Per-release records retain the planning input, selected horizon, objective, complete two-sided wheel reference queue, planning and reference service times, and delivery status. Per-episode records retain settling, execution cost, constraint counters, control service times and trajectory and command hashes.

## Verify the measurement and recompute the paired results

After the serial timing run finishes, use the same numerical environment for the offline replay. Each worker loads its own MuJoCo plant and solver. Set `PROOF` to an output directory separate from the raw measurement and choose the available number of worker processes.

```sh
"$PYTHON" -B -m experiments.task_value_measured.verify audit \
  --data "$OUT" --model "$MODEL" --proof "$PROOF" --workers 4
"$PYTHON" -B -m experiments.task_value_measured.verify summary \
  --data "$OUT" --proof "$PROOF" --out "$PROOF/summary.json"
```

The numerical replay solves Full, PACES, fixed N=10 and an independent N=10 exhaustive candidate on every attempted input. It compares the horizon, objective and each entry of the complete two-sided wheel-reference queue. The physical replay reconstructs the timed release events and checks the applied four-wheel commands and state trajectories across every 2 ms tick. The compressed files in `$PROOF/episodes/` retain the per-input numerical records and per-episode physical proofs. Repeating the audit command resumes at the remaining episodes.

The summary checks the numerical records and physical proofs against the raw archive. For each deadline and order it reports failure-inclusive settling, cost, success, release counts, measured planning-service P95, modeled delivery P95 and sampled wheel-limit excursions. Paired intervals use 2,000 resamples of whole starts within each of the 12 design strata. Run the summary command again with `--check` to verify an existing result. The raw `episodes.jsonl.gz`, its `protocol.json`, and the proof directory suffice to check the result on another machine with Python and NumPy.

The summary regenerates the 576-job execution order from the frozen design. A busy release counts in the scheduled denominator. A dispatched request whose guidance fails before producing a solver input counts as attempted and is reported separately from the numerical replay census. Each percentage change is computed from the ratio of the two means on the paired starts. The cost interval describes the full eight-second task score, including failed starts. The eight-second cap applies to settling time.
