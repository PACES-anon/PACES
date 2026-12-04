# Algorithm engineering probe and conditional admission

This protocol is fixed before the new engineering run. It reclassifies the
preceding `cpu_latency/data/confirmation` archive as development data for this
new algorithm study. Only the original eight development starts are used.
None of the 24 retained starts may inform candidate selection.

The registered population is the PACES primary 50 ms episodes, with nominal
and gust conditions and cycles 0, 1, 2, 7, 8, 19: 96 labeled complete inputs.
`native_profile.select` restores each archived state, previous control queue
and actual elapsed shift. Inputs are never replaced by adjacent cycles. The
registration records distinct complete input hashes separately from labels.
The selected archived population contains 72 distinct complete inputs within
those 96 labels; duplicated early nominal/gust observations remain in the
schedule. Neither these duplicates nor repeated passes are independent samples.

All 12 configurations from `algorithm_latency.controller.candidates()` run:
free/face scheduling thresholds (3,3), (1,3), (1,1), crossed with costate
seeding false/true and zero/feedback nominal continuation. The reference is
`free3_face3_pi0_zero`. Original models, objectives, motor constraints,
solver tolerances, caps, cold HPIPM settings and fresh postsolve checks stay
fixed. Full and PACES use the same candidate algorithm; Full disables only
screening. The fixed-horizon comparator is evaluated in the later closed loop.

## Ordering and measurement

Six passes retain all 12 × 96 × 6 = 6,912 performance requests. Fixture order
alternates forward/reverse. For each fixture, three candidate cyclic orders
(offsets 0, 4, 8 plus the fixture index, modulo 12) are paired with their
reversals. Every pair of configurations therefore precedes the other exactly
three times for every fixture. Across the 96 inputs in each pass, every
candidate occupies each of 12 positions eight times. The 16 cycle-zero
observations also have balanced cumulative positions over the six passes.
This is not twelve-position balance for each individual fixture in six passes.

Each configuration has a separate persistent AVX worker and separate generated
directory. Requests run serially on the same pinned core with normal GC and
one numerical thread. The complete original `first_tick.run.timed_request`
is used. Solver setup, fixture restoration, JSON and postrequest diagnostic
getters remain outside that timer, matching earlier measurement boundaries.
The reference ID dispatches the actual frozen shared-face factory; it does not
time the new unified controller with disabled switches. The new no-op Full
family is audited against that historical PACES reference after measurement.
Every first request, failure, failed fallback attempt and tail is retained.
RPC envelope and getter overhead are separately archived, never subtracted.

## Independent costate preflight

Before creating any performance worker, use separate Full workers for the two
nominal policies, with costate seeding enabled. Evaluate all 96 inputs for each
policy. An instance-local proposal observer checks the actual QP costates:
`q*(x_k-goal)+A_k.T*pi_k-pi_(k-1)` and terminal
`qf*(x_N-goal)-pi_(N-1)`. The maximum must be <= 1e-6; record all residuals,
the opposite-sign residual, all solved horizons, and input/seed hashes. Check
that the selected actual pi equals the exact initializer bytes. This is an
engineering diagnostic, not a changed solver tolerance or a performance sample.
All 192 responses and runtime attestations remain archived. A failed preflight
prevents timed candidate admission; it is never repaired by flipping signs
or selecting a new tolerance. Preflight workers are closed before timed workers.

## Complete numerical audits

After performance measurement and closing all timed workers, run four separate
Full audits: zero/feedback × pi false/true, 96 inputs each. Full ignores schedule
thresholds, so the (3,3) representative supplies each family's complete seven-
horizon enumeration. Every performance return is compared to its own matching
Full family: horizon, objective, full raw/delivered control sequences, predicted
and replayed states, fresh residuals, convergence and complete failed-attempt
records must be bitwise identical. Every screened exclusion is independently
checked against that Full candidate's recorded feasible objective under the
unchanged audit tolerance. This is an empirical consistency audit, not an
interval-proof claim.

Within each configuration, all six repeats must preserve the complete non-
timing output. The reference must replay the archived source decision and full
controls bitwise. New algorithms may differ from the old reference; retain all
differences in horizons, objectives, whole controls, states, residuals and
iteration counts. Every original finite-queue/motor-repair/status contract and
independent nonlinear queue replay must pass. No newly invalid return or loss
of original status-zero/fresh-KKT <= 1e-6 convergence is admitted. Runtime,
source, input, configuration and solver options are checked before and after.

## Conditional shortlist, never final freeze

For each nonreference candidate, every one of the six passes must have both
all-request and cycle-zero P95 no greater than the reference, and no increase
in cycle-zero observations above 5 ms. There is no relaxed tie tolerance or
discarded warm-up. Missing timing or a failed numerical/provenance gate rejects
admission. Preserve all 12 candidates even when they fail. A candidate's strict
quality and latency gates, raw diagnostics and per-pass values are reported.
The compact summary binds a lossless deterministic `diagnostics.json.gz` with
all per-request quality records, numerical differences, repeat hashes and
Full/exclusion audits; compression never drops unfavorable observations.

The provisional `admission_candidates` list is sorted by the minimum value of
the worst all-request P95 over six passes, breaking an exactly equal float tie
by candidate identifier alphabetically. The reference is recorded separately,
not promoted as an algorithm improvement. An empty shortlist is a valid
negative result. No final `engineering_selection` file is generated here.
The shortlist still requires a separately declared eight-development-start
closed-loop execution-cost/quality check before any algorithm is frozen for
retained evaluation. Performance from this reused development population is
not an independent confirmation or universal deadline guarantee.
