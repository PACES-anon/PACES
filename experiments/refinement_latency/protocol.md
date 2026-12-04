# Refinement latency and first-command installation protocol

This protocol fixes the retest population and the compiler-only implementation.
The engineering dual/slack-reuse candidate failed its predeclared admission
gate, so the registered fallback is compiler-only. Its complete raw records,
gate failures and Full/PACES checks remain in `engineering/qp_dual_results/`,
under the separately frozen `engineering/qp_dual_protocol.md`; they are not
formal closed-loop results. Before the first formal request, complete `REFINEMENT_CONFIG`,
per-arm configurations, input artifact, dependency manifest and all numerical
sources must be registered. One implementation is tested; formal results cannot
select another configuration, alter a threshold or revise this schedule.

## Fixed task and comparisons

Copy the preceding first-tick input artifact exactly: eight original development
starts for post-freeze confirmation, 24 retained starts for retesting, original
nominal/gust conditions and 50/100 ms planning budgets. The other archived starts
remain provenance only. All these states have been observed before; neither
cohort is a fresh holdout. The 12-state nonlinear plant keeps 5 ms physical ticks,
50 ms motor slots, 200 ms releases and twenty scheduled releases over four
seconds. The x-axis gust is +0.35 m/s² on [1,2) s.

Four arms are mandatory: `fixed_refined`, `previous_paces`, `full`, `paces`.
Fixed N=30 SQP, Full and PACES share the new refinement backend. The preceding
arm directly constructs
`first_tick.controller.Controller("paces", first_tick.controller.FIRST_TICK_CONFIG, ...)`.
It must not call the first-tick factory's `previous_paces` branch, which would
select an older implementation. `PREVIOUS_CONFIG` is an exact copy of the full
first-tick configuration. Every arm owns separate opaque solver state and
resets at episode boundaries; dimension-only generated code may be shared.

The complete new implementation is declared by `controller.REFINEMENT_CONFIG`:
`refinement_codegen="native"`, `refinement_qp_warm_start=0`, with the preceding
first-tick settings unchanged. It compiles the generated refinement functions
with `-O3 -march=native -ffp-contract=off` instead of the preceding generated-C
flags. Model C sources, solver options, reset order, fresh residual evaluation,
full recovery and fallback arithmetic remain unchanged. No fast math,
floating-point reassociation, manual derivative change or residual cache is
introduced. Compiler flags alone do not prove numerical identity; all registered
bitwise gates below are mandatory. Fixed SQP receives the same compilation.
Optimization is confined to execution of the existing numerical problem.
The motor box [0,4.905] N, stage/terminal weights, physical
rho=0.05, planner rho=1, N=30:5:60 grid, canonical initialization and exact
computed-objective/earliest-horizon ordering remain fixed. Candidate QPs retain
condensing horizon 10 and 1e-7 tolerance. Exact-curvature SQP retains condensing
horizon 5, 1e-6 residual tolerance, 20 iterations per attempt, original-seed GN
fallback and 1e-4 N repair cap. Complete raw/delivered controls, states, statuses,
residuals and refinement branches remain available for comparison.

The formal comparison policy is strict implementation identity: old/new must
also match bitwise. New Full, PACES and fixed SQP register matching
`qp_warm_start_contract` metadata: `first_qp=false`, `from_nlp=false`, `EXACT=0`,
`GAUSS_NEWTON=0`, `scope="within-request"`. Both exact and fallback QPs retain
the original cold initialization. The separately tested policy helper supports
explicit level 2 backend-change diagnostics for the rejected engineering
candidate, but the complete formal configuration rejects that value. No formal
outcome can enable it or waive an old/new mismatch after registration.

Endpoint thresholds remain 0.10 m position, 0.15 m/s speed, 0.15 rad attitude and
0.25 rad/s rate. Strict success also requires all four physical seconds, no
invalid planning request and no applied actuator violation. Exact raw motor
excursions, material excursions above 1e-6 N, applied violations and discarded
failed-attempt excursions are separate counts. Missing diagnostics are unknown.

## Physical schedule and independent confirmation

Run confirmation first: eight starts × two conditions × two budgets × two
orders × four arms = 256 episodes. Preserve the rotating within-case arm order
and the exact reversed task sequence. Then run 24 retained starts × two
conditions × four arms with immediate installation = 192 episodes, followed by
both budgets and orders = 768 measured-delay episodes. Total: 1,216 physical
episodes and 24,320 scheduled releases. Physical exits may prevent submission;
unsubmitted releases do not acquire fictitious zero latencies.

Confirmation compares PACES separately against preceding PACES and shared fixed
SQP in every order × budget group. Report quality/safety no worse; complete
four-second cost sum ≤1.0001 times the anchor; no more first requests strictly
above 5 ms; first-request P95 no worse; all-request P95 no worse. Timing ties
allow 1e-6 ms. Archive each raw value, individual flag and joint flag. A failed
gate does not stop retained tests, reselect the implementation or suppress the
fixed-SQP comparison. Incomplete cost pairs are explicitly excluded and counted;
partial trajectories cannot imply a cost improvement.

Measured complete request latency governs occupancy, stale controls and actual
installation. The unchanged executor rounds valid on-time delivery upward to
the next 5 ms tick, skips busy releases and anchors motor slots to observation
time. First request always means cycle 0 at release 0, including a failed or
missing first request. A later success cannot replace it. Report P50/P95/P99/max,
first >5 ms, first validity/on-time status, scheduled installation and actual
installation separately. A scheduled queue that is never installed is not an
installation success. Missing the first 5 ms tick is distinct from missing a
50/100 ms planning deadline.

All method/order/budget groups retain P50/P95/P99/max, >50/>100 ms counts,
effective valid delivery over every scheduled release, strict success, ground
contact/boundary exits, motor diagnostics, endpoint error and executed cost.
Previous/new and fixed/new contrasts use the unchanged paired start-cluster
statistics. Actual-delay trajectories may differ across arms or orders; no
cross-arm closed-loop identity is required.

## Runtime and source boundary

Use the pinned environment and one numerical thread on soar CPU 23. Its sibling
is CPU 47. The workstation is shared; affinity is not exclusive ownership.
Archive host/runtime, affinity, before/after process snapshots and loads. Root
coordinates serial measurement; no engineering timing or report computation
overlaps formal timing. Machine frequency/governor observations describe the
host and do not establish a causal explanation for an outlier.

The complete request wrapper is directly delegated to the immutable first-tick
implementation. Observation copying, warm shifting, model formation, bounds,
candidate solves, refinement, recovery/repair and common nonlinear validation
remain timed. Only dimension-only setup, fixture restoration and serialization
are outside timing. Normal GC stays enabled, is never forced outside the timer
and is never subtracted. Preserve wall/thread CPU, signed wall-minus-CPU,
per-thread switches, GC generations/time/object counts and component coverage
for every return, including failures and interrupted or slow calls.

`run.sources()` inherits all 129 frozen first-tick numerical sources unchanged
and adds this study's top-level numerical modules and protocol. `report.py` and
nested engineering postprocessing are excluded from the numerical registry;
reports record local, inherited first-tick and shared reporting source hashes.
Inputs and full configurations are separately hashed. Source, task, config or
dependency drift invalidates acceptance. Earlier files are never edited to
accommodate the new implementation.

## Six balanced identical-input passes

Select cycles 0,4,10 from the immediate primary PACES episodes for all 48 retained
start-condition cases: 144 observations, preserving state, complete previous
controls and elapsed-stage shift. Sort the complete fixture registry by
`(case_id, cycle)`, keeping missing slots. Six passes alternate forward/reverse
sample sequence: P1,R1,P2,R2,P3,R3. For complete registry index i and pass index p,
use permutation `(i//3+i%3+p)%6` of
`itertools.permutations((full,paces,previous_paces))`; reverse passes do not
additionally reverse arm order.

Each pass/cycle has all six permutations eight times, and each observation sees
all six once. Repeated complete-input hashes retain multiplicity. Missing
physical-exit cycles remain unresolved, with no replacement or renumbering.
Complete fixtures yield 864 Full/new pairs, 864 previous/new pairs and 2,592
timed offline requests; these are not new independent starts or physical trials.

Reset and restore each complete fixture before every request. Compare the
selected horizon, objectives, complete raw/delivered controls and states,
statuses, residuals and refinement branches bitwise for new Full/PACES and
the source replay. Compare each arm's non-timing output hashes across all
six passes, including the old arm independently. Previous/new must also agree
bitwise in this formal compiler-only study. The unchanged old comparator
retains actual zero/nonzero differences, bitwise counts and every full-vector
error; no mismatch is relabelled as a match. The unused level-2 diagnostic
helper cannot waive this formal identity gate. Audit every excluded candidate against the Full feasible objective
and margin; report actual check counts and all failures. This is an empirical
floating-point audit, not a formal interval proof.

Main verification requires all registered observations and order balance,
new Full/PACES and source bitwise identity, all three arms' cross-pass identity,
every certificate check and each arm's original acceptance contract. Errors
and missing diagnostics cannot pass. Recompute finite complete arrays, the
original 1e-4 N raw repair cap, exact applied motor boxes and native convergence
labels. Status 2 remains usable under the original rules; it is reported as
not converged. Status-0 convergence retains the original finite-residual 1e-6
threshold. No shooting-defect or predicted-ground rejection rule is added.
The read-only verifier also replays every complete queue through the unchanged
independent Python validator with the original rtol=2e-11/atol=5e-10 checks.
This independent audit is outside request timing; the original native queue
validation remains inside every timed request. Report old-to-new KKT convergence
regressions and improvements per pass, not only usable-return counts. Report
closed-loop native convergence with all submitted requests in its denominator;
those actual-delay inputs may differ across arms.

Register the exact schedule before its first timed request. Stream complete
three-arm rows to gzip outside timing and retain only compact hashes/statistics
in memory. Read-only verification reconstructs provenance, schedule and every
comparison without solving. Report every pass, first-cycle >5 ms and all tails.
Use the existing fixed-seed 1,000-draw paired start-block helper for Full/new and
previous/new wall/CPU/certificate P95 differences, retaining both conditions and
all selected cycles in each block. List every old/new P95 regression above the
1e-6 ms tie. These intervals concern input heterogeneity, not uncertainty from
machine scheduling; no pooled estimate replaces an unfavorable pass.

## Reproduction entry points

`make refinement-latency` runs the complete pipeline and read-only publication
extractor; `make refinement-latency-check` runs implementation/framework tests,
replays the full physical campaign and paired archive, checks local/inherited/
shared reporting source hashes and regenerates all CSV/TeX plus the publication
metrics JSON for bytewise comparison. Use `REFINEMENT_LATENCY_OUT`,
`REFINEMENT_LATENCY_DATA`, `REFINEMENT_LATENCY_GENERATED` and
`REFINEMENT_LATENCY_AUDIT` to choose fresh output paths. Metric extraction copies
formal estimates and intervals unchanged and checks the preceding arm against
the complete archived first-tick configuration; it does not invoke a solver.

`python -m experiments.refinement_latency.pipeline` takes `--hop`, `--generated`
and a fresh `--out`; `--config` optionally supplies the complete canonical new
configuration. The pipeline registers it, runs confirmation and both retained
populations, independently replays them, then runs/verifies all six paired passes
and emits reports. `python -m experiments.refinement_latency.run verify-campaign`
replays all physical histories and confirmation flags. The `audit verify` and
`report` module CLIs verify complete paired data and regenerate the reports.
Numerical integration tests are separate from these no-solver replay commands.
