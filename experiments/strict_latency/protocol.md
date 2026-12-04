# Strict latency optimization in nonlinear hover

This additive study keeps the previous 661-source numerical closure unchanged.
The new sources and the explicit private-module routing are frozen before the
first formal request. The inherited physical simulator, release clock, timer,
success criterion, actuator constraints, solver precision and source inputs
remain unchanged. Performance outcomes never decide whether a record is kept.

The source-bound `selection.json` records implementation development separately
from control-parameter tuning. The checked-neighbor variant was selected using
the rented CPU's standalone interval microbenchmark. Cold ordering was admitted
after all eight existing development starts in six balanced passes retained
bitwise decisions and improved cold P95 relative to the preceding controller.
All alternatives and development returns remain archived. These choices precede
the formal retained-task run; no model or controller parameter is fitted.

## Arms and identity contract

| Raw arm | Role |
| --- | --- |
| `full` | Exhaustive scan with the same new exact implementation as PACES |
| `previous_paces` | Previous budgeted strict PACES, unmodified |
| `paces` | Exact implementation optimizations with strict certified exclusions |
| `fixed_refined` | Fixed N=30 SQP; the same exact common optimizations if applicable |

No model, cost, time price, horizon grid, per-horizon primal/costate seed, tolerance, iteration cap,
constraint, repair limit or convergence criterion is retuned. The new Full and
PACES must preserve the same-input horizon, objective and complete raw/recovered
motor sequence of the preceding controller. Only verified interval separation
can discard a horizon. Unknown bounds and optional-work budget expiration retain
candidates for exhaustive enumeration. Native option snapshots are compared.

The source-frozen `factory.COLD_ORDERING_ENABLED` flag declares whether the
additional cold schedule is used. If enabled, the already paid free-witness
bootstrap runs before the first canonical QP; its minimum finite proxy orders
that first candidate, with earliest-horizon tie handling and the original seed
as fallback. Approximate proxies never exclude a candidate or rank final
solutions. A verified incumbent permits the optional face proposal after one
cold canonical solve. Warm scheduling is unchanged. The original certificate
work cap, budget credit formulas, mandatory verified uppers and full enumeration
fallback remain in force. Raw ordering/face-incumbent snapshots are checked in
addition to every original interval, partition, numerical and timer audit.

## Complete population

Use the same 24 retained starts with nominal and gust disturbances: 48 cases.
Immediate validation contains 192 episodes (four arms, one order). Delayed
execution contains 768 episodes (four arms, 50/100 ms, primary/reverse orders).
The total is 960 episodes and 19,200 scheduled planning releases. Previously
observed starts remain a retained-task retest, not a new holdout. A separate
32-episode smoke run tests integration; it is not pooled with formal statistics.

Each arm runs serially on the same pinned CPU in the rented instance, with
single-thread BLAS and normal Python GC. The assigned container and host-visible
resource counters are recorded; physical-host exclusivity is not assumed.

## Timing and execution cost

The common complete-request timer includes state-dependent initialization,
linearization, candidate solves, certification, budget decisions, SQP, fallback,
queue recovery, cleanup and common validation. Native builds and parameter-free
workspace allocation remain setup for all arms. No input-dependent solution is
prepared before the request. Recorded component times supplement complete wall
time; component quantiles are not added. Failed attempts retain their latency.

The measured full request determines command availability at the unchanged
5 ms control ticks. Until a valid complete queue is available, the previous
queue or initial fallback executes. No speculative prefix or uncertified
first motor instruction is counted. Report the actual first installed queue
at or before 5 ms separately from the 50/100 ms planning deadline.

Execution cost uses the same full physical episode and fixed reference. Every
early exit and missing release is retained. Shortened failed trajectories are
not credited as lower complete execution cost. Since the policy and numerical
outputs are unchanged, any cost improvement in measured-delay execution is
attributed to timing, not to a newly improved zero-delay control objective.

## Independent integrity checks

Preserve the original accumulated Python prediction audit and its verdict.
Predeclare the supplementary native bitwise queue replay, independent Python
single-step model checks, and complete physical replay already reviewed in the
preceding study. Their unchanged tolerances and separate verdicts are retained;
supplementary acceptance never relabels an original mismatch as a pass.

For all 48 immediate PACES cases at cycles 0, 7 and 19, run six balanced serial
passes of Full, prior PACES and new PACES: 144 frozen observations, 864 groups
and 2,592 returns. Restore the full state, previous controls and actual elapsed
shift. Compare horizon, objective, verified local upper score, all motor
commands, states, seeds, solver status and residuals bitwise. Verify each
exclusion against Full, and retain cross-pass numerical identity checks.

Only the three necessary input fields enter each offline worker. Every arm
uses this identical minimal payload; the full source plan stays in the parent
archive and remains available for independent source-output comparison. This
prevents irrelevant archival objects from expanding the worker's GC graph.
Do not pool these timings with the previous source-plan-heavy offline audit.
Physical closed-loop workers already receive the same minimal episode inputs.

## Reported comparisons

Report each budget and order separately: complete-request median/P95/maximum,
cold-first P95 and warm P95, valid on-time delivery over all scheduled releases,
hover success over all attempted episodes, full executed cost, first installed
queue tick, raw/applied motor violations, and ground contacts. Keep failed,
unconverged, busy, late and unissued-after-exit outcomes visible. Reuse the
unchanged 1,000 paired start-cluster bootstrap draws. Preserve both orders and
all regressions. Raw archives, source/runtime bindings, validation ledgers,
statistics and figure provenance form the reproducibility package.
