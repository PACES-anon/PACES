# Six-pass declared-candidate development timing

Use the complete, explicitly supplied `development_candidates` registry. There
is no default candidate or automatic winner. The same registry is frozen before
timing and checked again afterward. Its five declared candidates plus actual
historical shared-face PACES produce 3,456 timed requests: 96 original
development labels, six passes, six arms. No retained formal start is used.
The 96 labels retain all original 8 starts, 2 conditions and cycles
`0,1,2,7,8,19`, including repeated complete inputs (72 distinct inputs in the
registered source). Repeated inputs are not deduplicated or filtered.

For pass pair j, rotate the sorted candidate-plus-historical order by
`(fixture_index+j) % arm_count`. The odd pass uses original fixture order; the
even pass reverses both fixture order and each corresponding arm order. Thus
every same-fixture arm pair is measured in each relative order three times.
The three pass pairs shift the rotation. Exact schedule and complete per-pass
census are rechecked from raw files. Each worker is serial, uses the same
registered AVX runtime, normal GC and the externally selected single CPU.
Resource reservation and closed-loop execution are orchestrated externally;
this module neither adjusts masks nor claims exclusive hardware.

All timed workers are built before requests and have no observer. Before every
request the original controller reset restores the complete source previous
controls; state and actual elapsed shift are passed unchanged. The original
within-worker `timed_request` covers observation copy, nominal rollout,
linearization, model construction, all certificates, all QPs, SQP initialization,
failed/recovered refinement and complete common queue validation. Offline
fixture reset/restoration, process IPC, model compilation and JSON serialization
are outside that same original timer; RPC elapsed time is archived separately.
No time, first request, failure, GC event or outlier is subtracted or removed.

After every timed worker closes, independently construct one Full validation
worker for each candidate and solve every 96 inputs (480 Full requests for five
candidates). Only these validation workers capture an owned copy of each
selected canonical QP pi. Every timed return is compared with its corresponding
Full output: horizon, objective, complete raw/repaired motor controls and
states, initial controls/costates, fresh residuals, refinement work and recovery
branches. Every exclusion is checked against the complete Full candidate family
using the original strict guard and feasible-cost audit tolerance. Historical
returns must reproduce the complete archived source output. Old/new numerical
differences are fully retained as diagnostics when costate policy changes.

Costate triggering is checked per request using the actual selected N and
restored cold/warm status. A seeded timed request must have the exact pi
captured from the same input's independent Full selected QP; skipped requests
must not contain seed values or a seed-policy marker. Every Full request must
meet the original acceptance and native 1e-6 convergence contract and replay
the nonlinear queue. Timing candidates cannot lose source/historical native
convergence. The six repeats of each complete input/arm must produce identical
non-timing outputs. All runtime hashes and every actual EXACT/GN option are
compared across workers and against their before/after records. Timed workers
must never have an observer.

Keep the original development timing gates: in each of all six passes both
overall and first-request P95 must be no greater than same-pass historical
PACES, and the count of first requests above 5 ms must not increase. Report
each pass separately; a favorable pooled P95 cannot override a failed pass.
Candidate QP counts, refinement QP counts, complete certificate work and CPU
components remain available alongside every raw record. Missing measurements
remain explicitly unknown and invalidate complete-population gates.

All source files, the registry, input archive/registration/completion, runtime
and raw outputs are hash-bound. Partial setup, request, shutdown and validation
failures retain their artifacts and yield rejecting gates. `timing_passed` is a
development diagnostic list; `selected_candidate_id` stays null and no formal
admission or physical success/cost claim is made. Closed-loop development is a
separate sequential run with its unchanged cost and actual-installation gates.

```sh
python -m experiments.algorithm_latency.engineering.causal_timing \
  --candidates experiments/algorithm_latency/engineering/causal_costate_candidates.json \
  --fixtures experiments/algorithm_latency/engineering/initial_grid/probe \
  --runtimes RUNTIME/worker_runtimes.json --hop HOP_CHECKOUT \
  --out FRESH_TIMING_OUTPUT --generated FRESH_GENERATED_TREE
```

`--summarize OUTPUT` rechecks archived evidence without solving or measuring.
It requires the registered source code to remain byte-identical.
