# Scout Mini guarded execution study

This is a new, separately registered simulation campaign. The two preceding
campaigns and every recorded violation remain intact. The new execution layer
addresses their observed predicted-unsafe updated commands; it does not change
the high-level PACES certificate or turn the earlier results into safe trials.
Engineering selection is complete and retained below. No formal measurement
may precede registration of this protocol and the selected implementation.

## Fixed comparison and cohort

Full, PACES and Fixed share the unchanged original six-state QP, predictor,
guidance, cost, numerical recovery, candidate horizons 3--60, Clarabel tolerances
and complete two-side control-queue semantics. Fixed retains N=12 from the
original development selection; this is not a new search for the best fixed
horizon under the guarded executor. All three methods use the same guard.

The physical model, contacts, actuator gains and torque limits are unchanged.
Actual command and wheel limits remain 0.75 m/s; side-average and individual
sampled wheel acceleration limits remain 1 m/s². The 2 ms integration timestep,
0.005 m/s² internal acceleration reserve, 1e-7 m/s inverse residual tolerance,
1e-4 m/s finite difference and maximum
12 Newton iterations are retained. No actual state is clipped or projected.
The guard may reject an inverse proposal; it cannot redefine residual
convergence or the measured physical limits.

The only reference-speed margin selection compares the inherited 0.05 m/s
reserve with the physically derived reserve `r F / k_v`. For the unchanged
official model, `r=0.0809952900 m`, `k_v=20`, gear=1 and force limits ±20 Nm,
the latter reserve is approximately 0.08099529 m/s (registration stores full
precision). At wheel speeds within this internal reference cap, it retains
the full signed actuator-force range within the unchanged command box. This is an internal, shared reference
margin, not a relaxation of physical or QP limits and not a continuous-time
safety guarantee. Do not search an unconstrained margin grid. Compare the two
specified choices on the engineering inputs and original 24 development starts.
The selected reserve is 0.08099529002966979 m/s, computed from the actual model
with policy `actuator_full_force_headroom` (`reference_speed_reserve=None`).
The original 0.05 m/s comparator and both outcomes remain archived.

Reuse the same original `scout_fixed_mpc/inputs.json` population: 24 development
starts with Fixed N=12, 48 test starts with three methods and immediate delivery
(144 episodes), then 48 starts × three methods × 50/100 ms × two orders
(576 episodes). Only the common feedback interface is run. These 744 episodes
reuse already observed starts and are repeated validation, not a new holdout.
Every episode has 40 releases, 4,000 physical ticks and 8 s of simulation.
Original success and settling thresholds, failure denominators, complete
physics requirement and exact reverse schedule are unchanged.

## Proposal, bounded restoration and explicit failure

The inherited reused-Jacobian inverse supplies a proposal. Record its original
predicted feasibility and convergence independently from the final command.
Each unique command is freshly evaluated by complete-state shadow integration
and raw sampled speed/acceleration checks at the original bounds. Repeated
checks of the exactly identical command may reuse that evaluation within the
same invocation and unchanged physical input. No prediction from a different
physical state or previous invocation can admit a command.
An unconverged but feasible result remains explicitly unconverged according
to the original desired wheel vector and 1e-7 m/s residual test.

On rejection, the governor performs only its selected finite set of restoration
attempts. Engineering evidence selects the one-step guard (`hold_steps=1`) with
at most six restoration Newton iterations; the three-step candidate is retained
as an unsuccessful engineering comparison. For
the three-step guard, every accepted command must satisfy the original raw boxes
at all three sampled steps under the constant command. Preserve the raw
one-step proposal status separately from its complete hold-feasibility status.
The hold check does not certify an arbitrary-duration hold: report its checked
length and actual held-command violations. If no acceptable new command is
found, return the currently applied four commands as an explicitly unaccepted
held fallback (`final_accepted=False`). Recompute and report its predicted
feasibility, even when false. This fallback is not a safe control certificate.
All shadow steps, final validation, cache operations and restoration work are
inside the same timed governor invocation. No solver precision is reduced.

Preserve proposal infeasibility/nonconvergence, guard rejection, restoration
attempt/success, exhaustion, unaccepted hold, final feasibility/nonconvergence
and the corresponding actually applied statuses. Computed-call counters include
commands later discarded by the scheduler. Applied counters include only fresh
results passed to physical integration. Scheduler holds have no fresh applied
inverse result. Count every actual sampled violation without an added tolerance.

## Unchanged sampled scheduler and latency meaning

Use the identical `scout_actuation.run.episode` function, continuous references,
release aging, queue exhaustion, task cost, physical sampling and success logic.
Dev and immediate phases impose zero high-level delay. Measured phases use the
same virtual single-core scheduler: actual measured planner plus reference wall
service competes with measured priority control service every 2 ms. A control
overrun discards its new command, holds the previous four commands and accrues
debt. Subsequent debt ticks skip control until paid. Busy, late, error and
unfinished requests remain in the archive and all relevant denominators.

Measure on the same explicitly shared-host configuration, one physical core
and one numerical-library thread, with serial controller comparisons in both
orders. Retain raw planner, outer service and control wall/CPU time separately
from modeled completion/delivery time. An in-budget sampled control call is
assumed usable during that sampled interval. This is not actual OS preemption,
sub-2-ms continuous-time execution or a hardware deadline guarantee. Earlier
campaigns are historical comparisons, not simultaneously paired latency data.

## Development selection and complete evidence

The guard is motivated by failures in the preceding, now observed validation
cohort. Engineering inputs and every tested candidate, including failures,
must be retained. Record the selection rule and chosen parameters before the
744-episode campaign, then bind them and all source dependencies in a new
registration. Do not alter old registered source files or old evidence.
Registration requires the actual model (`register --model ...`), constructs a
governor and checks its realized margin and policy against the selection. Bind
the model manifest and actual parameters, including any model-derived margin,
in registration and every phase protocol. Measurement rejects a differing
model or realized governor configuration. Report admission remains portable:
it checks these frozen bindings rather than requiring a new local simulation.
Development admission must retain all 24 starts and expose nonconvergence,
fallbacks and raw physical violations. Selection evidence is not a new held-out
generalization claim.

The retained 96 development episodes compare the two reference margins on the
24 original development starts with immediate execution and with a fixed 2.1 ms
imposed-miss mechanism profile. Both margins succeed on all 24 immediate runs
with zero measured physical violations. The selected analytic margin increases
mean execution cost by about 1.39% and mean settling time by 0.216 s relative to
the inherited margin; retain these penalties. Under imposed misses it still has
439 individual-wheel acceleration violation ticks and 283 side-average
acceleration violation ticks. The three-step guard increases work and exhausted
uncertified holds and is not selected. These engineering observations motivate
the selected common executor; they are neither formal soar latency results nor
a claim of safe operation during arbitrary held-command intervals.

After measurement ends, replay every episode using archived service durations
and the original scheduler. Recompute complete physical and four-command trace
hashes and all task, violation and guard counters. Every non-skipped feedback
call must independently copy the full physical state and complete pre-call
governor cache, then compare all four commands, desired/predicted speeds,
statuses, work counts, full diagnostic fields and post-call cache exactly.
Timers are excluded from identity; cache and diagnostic identities are not.
Keep live-state mutation and independently integrated next-step checks.

Use the same exhaustive numerical audit for every attempted high-level input:
Full and PACES must select identical horizons, objective values and complete
two-side queues; Fixed must match its canonical N=12 candidate. Preserve requests
without an input as explicit skipped/busy/error/unfinished census entries.
This retains the historical numerical guards, not a newly proved interval
certificate. Parallelism is allowed only for untimed audit after measurement.
Keep all worker records, ordered merges, source/native/model manifests and
proofs bound to the measured archives.

Report success, restricted settling time, execution cost, raw and modeled P95,
delivery/error/unfinished status, exact numerical identity and guard status
census. Attribute physical violations to updated versus scheduler-held ticks,
including every raw peak. Any benefit from the guard belongs to this common
execution layer; PACES' contribution remains avoiding candidate solves while
preserving the chosen high-level numerical plan.
