# End-to-end prefix solver performance

[The frozen protocol](PROTOCOL.md) specifies the two algorithms, input selection, ordering, timing and correctness checks. The input is identical within each A/B pair. Flight uses every archived motor-bounded start. Docking uses 48 frozen observations from 12 seeds, not independently evolving vehicles.

Run from the repository root, supplying the pinned HOP checkout and a fresh result directory:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python3 experiments/solver_performance/benchmark.py --hop ./upstream_hop --out ./rerun/solver_performance
```

The driver first measures flight and docking. After closing the timing log, it rebuilds every reference outer-pass model for a separate full-horizon local audit. The audit enumerates each complete common stage stream, checks that reference and accelerated prefix selected the full sweep's optimal computed horizon, compares their local objective and lower bound, and enforces the strict stopping margin whenever a suffix was skipped. The original and accelerated horizon selector are both applied to exactly the same reference local model. Matched end-to-end histories and nonlinear controls are checked separately from the audit.

- `attempts.jsonl.gz` stores one row per call with monotonic wall and process CPU time in ns, method position within the pair, callback counts, attempted and accepted horizons, scanned stages, returned executed controls/states, reconstructed cost and physical bound checks.
- `local_audit.csv` records selection, true full sweep's local objective and both prospective lower bounds at every outer pass.
- `per_input.csv` lists the per-input medians over three measurements and ratios (reference divided by fast).
- `paired_checks.csv` compares each of the three within-input pairs, including stage counts, horizons, commands, rollouts and cost.
- `summary.json` aggregates speed and incidence of mismatches. Its wall-time P95 is over input-level medians. `metadata.json` records anonymous system and library versions, file hashes, thread counts, raw benchmark load snapshots and warm-up status.

To regenerate summaries from an archived result without timing either solver, run:

```sh
PYTHONDONTWRITEBYTECODE=1 python3 experiments/solver_performance/summarize_performance.py \
  --data experiments/solver_performance/data --out ./build/audit/solver_performance
```

## Frozen results

| Group | Inputs × repeats × methods | Faster input medians | Median paired wall speedup [range] | Reference / fast median (ms) | Reference / fast P95 (ms) |
|---|---:|---:|---:|---:|---:|
| Four-motor flight | 8 × 3 × 2 | 8/8 | 1.537× [1.350, 1.593] | 502.86 / 327.86 | 574.58 / 362.05 |
| Fixed docking query | 48 × 3 × 2 | 48/48 | 1.171× [1.026, 1.347] | 4.970 / 4.239 | 13.297 / 10.168 |

Each paired ratio uses the two three-repeat medians for identical input. The corresponding median paired CPU ratios are 1.537× and 1.172×. Absolute times concern this single shared host and its observed load. The docking comparison uses four specified queries from each of 12 trajectories. It reports solver response times on fixed observations.

Across one run per input, counted dynamics evaluations fell from 47,355 to 27,518 for flight and from 40,851 to 38,213 for docking. The stage Jacobians stayed at 6,395 and 1,247, respectively. In all 168 paired solver calls, every attempted horizon, accepted horizon, scan depth, returned executed command and state, and reconstructed cost agreed exactly. No numerical failures or inputs outside the actuator bounds occurred. The largest independent flight state replay discrepancy was 2.05e−14. On all 224 reference outer-pass models, the two prefix selectors agreed with the full sweep and met the strict stopping margin. The largest absolute difference in selected local value and future bound between the two selectors was 1.14e−13.

## Closed-loop feedback

The two prefix implementations also drove independently timed vehicles in two 50 ms / 160-stage batches. Request P95 fell from 11.79 to 8.86 ms and from 11.66 to 9.13 ms. Every plan arrived on time. Reference and optimized solvers docked 7/12 and 7/12 times in batch one, and 8/12 and 7/12 times in batch two. All 48 trajectories pass the original independent plant and queue replay. [Protocol and commands](FEEDBACK.md) · [Summary](feedback_data/summary.csv) · [Paired differences](feedback_data/paired.csv)
