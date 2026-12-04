# First-command delivery and GC tails in nonlinear hover

The experiment couples a 5 ms simulated plant clock to measured planning latency. Every new command must come from a complete validated queue. Full scans the horizon grid. Scalar PACES reconstructs the previous strict controller. PACES evaluates independent interval columns in pairs, retains only the free proposals needed by the certificate and uses the shared SQP recovery adapter. Full and fixed-horizon SQP use the same recovery adapter. Fixed SQP retains the development-selected horizon 30.

The [protocol](protocol.md) fixes the starts, disturbances, actuator limits, solver accuracy, ordinary garbage collection and measurement order. [The archived GC incident](engineering/gc_replay.md) identifies a warm request and quantifies its overlap with a dual-proposal batch.

## Reproduce

Use Linux x86-64 with AVX, a pinned CPU, the [pinned HOP checkout and solver bootstrap](../certificate_reuse/rental_retest/README.md), and single-threaded numerical libraries. The four arms load the same verified native libraries. Setup and solver generation are recorded separately. The timed planning call includes all state-dependent certification, candidate solves, fresh SQP residuals, fallback, recovery and whole-queue validation. JSON encoding of diagnostic traces for storage follows that timer.

Run these commands from the repository root. Use fresh output directories. The first command checks the original eight development starts. It compares all variable-horizon outputs with Full before evaluation. The formal launcher executes the two budget orders serially, followed by the same-input audit.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
py="$RENTAL_ROOT/native-reference/env/bin/python"
"$py" -B -m experiments.strict_runtime.development \
  --root "$RENTAL_ROOT" --name development --cpu "$PINNED_CPU" --passes 6
"$py" -B -m experiments.strict_runtime.campaign \
  --root "$RENTAL_ROOT" --name formal --cpu "$PINNED_CPU"
out="$RENTAL_ROOT/campaigns/formal"
"$py" -B -m experiments.strict_runtime.report --data "$out/data" \
  --identity-audit "$out/audit" --supplemental-validation "$out/supplemental" \
  --hop "$RENTAL_ROOT/hop" --out "$out/report"
"$py" -B -m experiments.strict_runtime.figure --report "$out/report" --out "$out/figures"
```

Each budget and measurement order contains 48 simulated flights per method. The matched-input audit restores states, elapsed stages and entire previous command histories at releases 0, 7 and 19 of 48 immediate-delivery flights. Six passes supply 864 input groups. The report requires complete raw files, unchanged registered sources and runtime, whole-queue and trajectory replay, and decision identity for every group. A late first queue counts as a miss even if a held control was available. Execution cost uses only full-duration matched pairs and reports exclusions.

For component checks, run `python -B -m unittest discover -s tests -p 'test_strict_runtime*.py'`. Individual engineering probes and the separate report preserve their own source and data identities.
