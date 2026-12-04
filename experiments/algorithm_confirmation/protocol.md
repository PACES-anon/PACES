# Predeclared selection and independent formal retest

This protocol is written before inspecting the new explicit-registry closed-loop
development outcomes. It introduces no controller, numerical option or tuning
choice. The measured numerical source closure remains unchanged.

## Admission and cost-first ranking

Only a candidate declared identically in the completed `costate_development`
and `causal_timing` registries can qualify. Independently reconstruct both
summaries from their complete archived records in scratch directories. Require
every common gate and every candidate quality gate in both studies to pass.
Require all existing closed-loop cost/latency gates, including each of the four
measured order/budget groups, and all six same-input timing passes to pass.
No pooled statistic, favorable first-request result or usable unconverged
return overrides an original failed gate. All candidates, failed attempts,
timing observations and original summaries remain in the evidence bundle.

Rank the intersection of passing candidates in ascending lexicographic order:

1. Sum of the four measured groups' complete executed costs.
2. Maximum complete-request P95 among those same four groups.
3. Candidate ID in ordinary string order.

Costs and P95 must be finite. Use recorded full-precision values, with no
rounding, added equality band or post hoc statistical tie-break. This is the
existing cost-first objective; six-pass timing is an admission gate, not an
alternative ranking objective. A human/operator must explicitly name the first
eligible ID when sealing the selection. Naming another candidate is an error.
If the intersection is empty, no selection or formal run is permitted. The
selector must never read retained-data outcomes or select a fallback from them.

The selection binds both complete evidence trees, registries, summaries,
criteria, registered original and engineering sources, and this ranking
protocol. Source conflicts between stages reject selection. Formal registration
reconstructs both summaries and checks the winner again; later phases recheck
the immutable seal. Confirmation cannot change or reselect the controller.

## Four-arm formal schedule

Current Full and PACES use the selected registry factory and exactly the same
complete configuration. Historical PACES calls the original shared-face PACES
factory directly; fixed SQP is the original N=30 anchor. Full differs from
PACES only in certificate screening. All four use the same attested AVX runtime,
normal GC, original solver tolerances/caps and one externally assigned CPU.
Actual exact/GN native options are compared at each horizon with the historical
arm before/after execution. Each physical episode executes entirely inside its
dedicated worker, so no request-to-installation IPC is introduced. Original
timers include initialization, certificates, unsuccessful attempts, fallback,
queue validation and repair. No observer is attached to a physical worker.

Reuse `shared_face.design.schedule` and its immutable inputs without filtering:

- Post-freeze confirmation: eight original development starts, nominal/gust,
  50/100 ms, primary/reverse, four arms: 256 episodes.
- Immediate retained replay: 24 previously observed retained starts,
  nominal/gust, one immediate primary order, four arms: 192 episodes.
- Measured retained replay: the same 24 starts, nominal/gust, 50/100 ms,
  primary/reverse, four arms: 768 episodes.

The total is 1,216 episodes and 24,320 scheduled releases. Confirmation failure
is reported and retained; it does not suppress the immediate or measured
cohorts or authorize reselection. Interrupted runs preserve all partial raw
archives, worker logs and failure metadata; none may be represented as complete.

Independent replay uses the unchanged physical simulator, actuator validation,
actual installation logic, state/queue tolerances and common full-duration cost.
The original fixed-arm branch is preserved, without requiring its record to
contain a variable-horizon planning price. Current Full/PACES and source/replay
must preserve complete same-input horizons, objectives, controls, states,
initializations and fresh residuals; previous/current outputs may change and
are reported as outcomes. No matching-prefix comparison is an identity check.

The immediate current-PACES archive supplies the existing 144-observation
schedule (48 cases, cycles 0/7/19) for a separate six-pass same-input audit. All
full previous queues and elapsed shifts are restored. That audit retains every
exclusion against Full and per-request costate triggers; it is required before
publication but is separate from the physical runner. Its original 864-pair
population and timing order must not be replaced by the 96-input engineering
grid. This runner cannot claim a completed same-input formal audit on its own.

Resource reservation remains externally owned. The run records actual affinity
and runtime evidence and changes no process masks, governor or PMU settings.
The resource label is the documented current-user affinity reservation, not
whole-machine exclusivity or hardware isolation. All confirmation, retained,
negative and uncertainty results must remain visible in publication.
