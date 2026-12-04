# Verified numerical interface: retained-input experiment

This protocol is frozen before the complete six-pass measurements. A three-input
engineering smoke test first verified all numerical outputs and found an
overstrict cross-process PID comparison in the harness. It also exposed the
initial implementation's omission of existing face-witness proposals. The final
interface retains one bounded face proposal and independently verifies its
original-box dual; its floating bound is never trusted. The smoke archive and
its failed harness verdict are retained separately. There is no selection using
the complete six-pass outcomes. The 144 retained observations from the completed
algorithm-confirmation audit are reused, with their complete state, previous
control queue and elapsed-stage shift. They are not a new holdout population.

Four arms use the same attested AVX acados/HPIPM runtime, model, physical motor
box, candidate grid, cost weights, solver tolerances, iteration caps, canonical
QP initialization and selected nonlinear refinement. The arms are historical
Full, historical PACES, verified Full and verified PACES. The historical code
and archives remain unchanged. The two new arms rank candidates using the
outward-rounded upper endpoint of the feasible canonical control sequence's
affine objective. They retain the historical floating objective for comparison.
This changes numerical ranking arithmetic, not the mathematical objective.

Only verified PACES excludes candidates. Every exclusion must use a validated
lower endpoint strictly greater than the current verified upper score. Bounds
cover the exact real affine QP represented by stored binary64 coefficients;
they do not enclose nonlinear-model approximation or sensor uncertainty. Input
boxes are the only path constraints of this local QP. Arbitrary finite proposed
costates are evaluated on the original box; historical floating bound values
are never exclusion evidence. Invalid bounds retain candidates. An unresolved
canonical solve or unverified feasible upper endpoint returns unresolved, not
infeasible. At most one free-witness and one face-witness construction pass are
allowed, with at most two face updates per target and at most 2H+1 lower-bound
calls for H candidates. Budget exhaustion stops auxiliary work and enumerates
candidates. Both arms verify at most H feasible upper scores.

Each input is evaluated in six passes, alternating forward/reverse fixture
order. Arm order rotates by fixture and pass, reversing on odd passes. Workers
are persistent separate processes; requests run serially on one specified CPU.
Normal GC stays enabled. All request-dependent witness construction, interval
evaluation, ranking, fallback, SQP refinement and complete nonlinear queue
validation are inside the request timer. IPC, archive serialization, code
generation, dimension-only setup and independent replay checks are outside it
and are disclosed separately. No outlier or GC time is removed.

Record wall/CPU latency and certificate time, candidate solves, interval call
counts and budget exhaustion. Report each pass and the pooled distributions,
with all tails retained. Compare exact horizon and complete output array bytes,
including objective, all motor commands, states, residuals and refinement seeds.
Verify every exclusion against the corresponding exhaustive verified score.
Historical/new identity is checked separately from new Full/PACES identity.
Deadline counts at 50 and 100 ms are offline request completion diagnostics,
not fresh delayed closed-loop success or hardware deadline guarantees.

Run on the available pinned soar CPU 23. Record affinity and runtime identity;
do not label a shared affinity-only measurement exclusive. This experiment does
not renew or replace historical physical closed-loop evidence, including its
two retained reverse-order P95 regressions.
