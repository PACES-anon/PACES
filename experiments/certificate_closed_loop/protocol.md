# Strict certification in the delayed nonlinear quadrotor loop

This additive study connects the already frozen certificate-budget controller
to the existing nonlinear hover executor. It introduces no controller tuning,
changed actuator constraint, solver tolerance, success criterion or disturbance.
The previous 655-source certificate-budget closure remains unchanged. Numerical
integration code for this study is frozen before formal measurement. Any launch
or integration failure is archived separately; it cannot remove a formal task.

## Four arms and unchanged contracts

| Key | Method | Search |
| --- | --- | --- |
| `full` | Strict full scan | Cached verified interface, all seven canonical candidates |
| `previous_paces` | Prior strict PACES | The preceding cached free/face certificate schedule |
| `paces` | Budgeted strict PACES | Benefit-aware budget, canonical enumeration fallback and native multiplier reuse |
| `fixed_refined` | Fixed SQP | Original development-selected N=30 anchor |

The three variable-horizon arms use the frozen certificate-budget declaration,
candidate grid 30, 35, 40, 45, 50, 55, 60, verified feasible-upper ranking and
earliest-horizon tie handling. They share the original box constraints, native
QP solver, initialization, exact-curvature/GN recovery, precision and complete
motor-queue validation. The fixed anchor shares the nonlinear plant, motor
limits, SQP precision, native AVX runtime and execution interface. Its horizon
is not selected again on these outcomes. Candidate-wise native options are
recorded and compared at initialization and close.

Approximate bounds and measured benefit affect optional-work admission only.
Only outward-verified lower/upper separation may exclude a horizon. Failed or
budget-declined lower checks retain it for canonical enumeration. Failed
mandatory feasibility checks remain unresolved; no hidden fallback is added.
Certification guarantees concern the frozen local QP and canonical numerical
reference, not global nonlinear optimality or asynchronous trajectory equality.

## Inputs and census

Use the unchanged `experiments/shared_face/inputs.json` and
`shared_face.design.schedule`, including all 24 retained starts, nominal/gust
conditions, and the original deterministic disturbance time series. These
starts have been observed previously; this is a retained-task retest, not a
new holdout or a tuning exercise.

- Immediate validation: 48 start/condition cases, four arms, one primary order:
  192 episodes and 3,840 scheduled releases.
- Measured-delay execution: the same 48 cases, four arms, 50/100 ms budgets and
  primary/reverse orders: 768 episodes and 15,360 scheduled releases.
- Total: 960 episodes and 19,200 scheduled releases.

One separate integration smoke run may use the first two original development
starts, both disturbances, both budgets and four arms in primary order (32
episodes). Smoke results are never pooled with formal results and never select
controller parameters. Formal execution retains both budgets and both orders
even if one of them shows a regression. No result-dependent reselection,
successful-only subset, matched-prefix comparison or changed threshold is used.

## Causal execution and timing

Reuse the existing physical simulator, complete-horizon executed cost and
success definitions byte-for-byte. A worker executes an entire episode;
worker IPC/serialization never occurs between a planning release and command
installation. All arms run sequentially on the same pinned CPU, with normal
Python GC and single-threaded BLAS. Build/setup and independent replay stay
outside request timing. Initialization, optional proposals, strict lower/upper
validation, budget scheduling, copied multipliers, all solver attempts, SQP,
fallback, recovery, request cleanup and common queue validation remain inside.

The original executor uses the measured complete request wall time to determine
availability and installs valid commands only at its original 5 ms ticks.
Until installation, the old queue/initial fallback remains active. An over-budget
result cannot count as delivered. Busy scheduled releases stay in denominators.
The immediate cohort is a zero-delivery-delay control for correctness, not an
end-to-end latency result. No speculative first command, pre-solved queue or
unverified prefix is introduced to improve the first-tick statistic.

The cold-start P95 measured offline previously exceeded 5 ms. This protocol
does not assume that strict certification reaches the first tick; report the
actual first-request latency and installation tick separately from 50/100 ms
planning deadlines. Kernel initialization is setup, as in every retained arm;
the first request starts with no preceding control sequence.

The launcher records the container's allocation, affinity, quota, frequency,
pressure, activity, throttling counters and native/library identities before
and after the run. The user-reserved rented instance is not evidence of an
exclusive physical host. Resource interruptions remain disclosed.

## Independent replay and same-input verification

Independently replay every stored physical episode using recorded requests and
measured availability, checking states, commands, installation events, costs,
termination, violations and success. A failed physical or numerical integrity
check prevents publication readiness; a poor performance outcome does not.

From the new complete immediate `paces` archive, select all 48 cases at cycles
0, 7 and 19 without filtering (144 complete input observations). Bind state,
previous full control sequence and elapsed-stage shift to their source episode.
Run six balanced serial passes of Full, prior strict PACES and budgeted strict
PACES: 864 groups and 2,592 timed returns. Restore the exact complete input and
canonical state for each call. Compare horizon, objective, local verified
score, all raw/recovered motor controls, full predicted states, solver status,
residuals and refinement seeds. Check every exclusion against Full and verify
the recorded scheduling/timer accounting. Source-output replay is a separate
identity check, never replaced by matching just the first motor command.

The fixed horizon need not choose the same horizon or queue as the variable
search. Equality is required between the three variable-horizon methods on the
same input; delayed closed-loop trajectories may diverge because timing changes
later states and warm starts. Their execution costs remain directly measured.

## Primary comparisons and statistics

Report every method separately in each of four measured order/budget groups:

1. Complete-request P95, median and maximum, plus first-request P95.
2. Valid on-time deliveries over all scheduled releases; distinguish invalid,
   late and busy releases and disclose KKT convergence/status-2 returns.
3. Hover successes over all attempted episodes using the unchanged threshold.
4. Complete executed cost, with incomplete/failed episodes explicitly retained
   or separately enumerated under the existing estimator's semantics.
5. First queue installed by 5 ms, its full installation-tick distribution and
   failed/missing first returns. Immediate installation is not a 5 ms success.
6. Raw/applied motor violations, ground contacts/exits and final state errors.

Primary contrasts are budgeted strict PACES versus strict Full, prior strict
PACES and fixed SQP. Reuse the unchanged 1,000-draw paired start-cluster bootstrap,
stratified by the original cohort/quadrant; keep disturbance/order repeats in
their start blocks. Report all contrasts and both timing orders, including
regressions. Do not add component P95s or combine timing populations from the
previous workstation or offline study. Raw records, source/native manifests,
smoke/failed launches, replay proofs, CSV statistics and figure provenance are
part of the reproducibility archive.
