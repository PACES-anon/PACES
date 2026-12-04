# Execution-tick and repeated-tail protocol

This study changes certificate implementation only. The previous `runtime_tail` sources and observations remain immutable. New numerical sources, input/configuration registry, schedule and this protocol are frozen before development. Profiling and retained-case observations cannot select or revise a configuration.

## Fixed physical and numerical problem

`inputs.json` preserves exactly the original eight development, 48 archived and 24 retained starts, their identifiers, coordinates, physical task and disturbances. The 24 retained starts have been observed previously and are not a fresh holdout. Confirmation reuses the original eight development starts after selection and cannot change its result.

The nonlinear 12-state plant uses 5 ms ticks, 50 ms motor slots, 200 ms planning releases and 20 releases over four seconds. Nominal and the unchanged +0.35 m/s² x-gust during [1,2) s are fixed. Motor limits [0,4.905] N, state/input/terminal weights, residual tolerance 1e-6, QP tolerance 1e-7 and 1e-4 N repair cap remain fixed. Exact-curvature SQP has 20 iterations per attempt; an unusable exact return can trigger one original-seed GN fallback, with all attempts, resets, fresh residuals and failed raw iterates retained. Proposal-QP condensing horizon 10 and refinement condensing horizon 5 are unchanged.

Endpoint thresholds remain 0.10 m position, 0.15 m/s speed, 0.15 rad attitude and 0.25 rad/s rate. Strict success also requires all four physical seconds, no invalid request and no applied actuator violation. Every failure, late/busy return, physical exit and unknown diagnostic stays in its denominator. Exact raw excursions, excursions above 1e-6 N, applied violations and discarded failed-attempt excursions are separate quantities.

The candidate grid remains N=30:5:60 with exact computed-objective/earliest-horizon ordering. Variable-horizon arms use the frozen planner price rho=1; physical evaluation uses the original rho=0.05 and complete four-second cost with terminal charge. The fixed N=30 comparator keeps its original fixed-horizon objective, whose time charge is constant in controls. No tolerance, weight, candidate grid, refinement policy, canonical initialization or executor change is permitted.

All new variants retain the previously selected address pointers, owned arrays, lazy screening, forward free-bound preparation and prepared refinement I/O. The source-frozen registry varies `bound_engine` in {reference, prepared, specialized}, crossed with `stop_on_exclusion` in {False, True}, in that order. `candidate_00` through `candidate_05` map exactly to `controller.DEVELOPMENT_CONFIGS`. Certificate construction may stop only after its validated exclusion margin; unusable bounds exclude nothing and retain the original fallback behavior. Every original motor box remains in dual repricing.

## Interleaved development and fixed selection

A single development campaign interleaves all six candidate modes and the two independent anchors `fixed_refined` and `previous_paces`. The old PACES arm directly constructs the frozen `runtime_tail.controller.Controller("paces", PREVIOUS_CONFIG, ...)`, with the complete selected address/arrays configuration. It never resolves the older implementation through a factory's `previous_paces` branch. Fixed SQP, Full and new PACES share all applicable numerical interfaces and refinement implementations; opaque solver objects and episode memories are distinct and reset.

Eight starts × two conditions × two budgets (50/100 ms) × two orders × eight modes give 512 development episodes, 64 per arm. Within each original case/budget block modes rotate by the frozen schedule; alternating blocks reverse the mode order. The second complete order reverses the full task sequence. Configurations never run as separate unbalanced long campaigns. Nominal/gust first observations share numerical initial states; they remain repeated measurements of eight distinct starts.

Development uses actual complete planning latency and the unchanged physical executor, including tick rounding and stale-queue execution. Its primary/reverse trajectories can differ and are not required to agree. Horizon/objective/complete-control preservation is checked separately on restored identical inputs.

Selection first maximizes strict successes, then minimizes physical exits, applied-violation episodes and invalid requests lexicographically over all 64 episodes. Among the best-quality candidates retain finite complete-duration physical cost sums at most 1.0001 times the minimum (0.01%). Then minimize the largest first-request >5 ms count among the four order × budget groups. Among tied counts minimize worst-group first-request P95, then worst-group all-request P95, P99 and maximum. At each real-valued step a numeric tie means within 1e-6 times max(1, absolute best value), with time in milliseconds; remaining ties use frozen registry order. All six candidates remain visible even when they fail a gate. Neither anchor is selectable.

The first request is cycle 0 at release tick 0, including failed returns; a missing first observation is never replaced by a later successful return. The 5 ms threshold comes from the physical executor: installation rounds up to a tick, so a valid first request above 5 ms cannot reach the first nonzero installation tick. This is distinct from missing the 50/100 ms planning deadline. All-request tails and every first-request statistic, coverage, valid/on-time count and installation tick are archived. No additional threshold is tuned from retained data.

## Independent confirmation and retained-case retest

After selection is written and source hashed, the winner runs independently on the same eight development starts, both conditions, budgets and orders with four formal arms: fixed SQP, frozen preceding PACES, Full and PACES. This yields 256 confirmation episodes. No confirmation timing or physical outcome enters selection or replaces its winner.

For each of the fixed-SQP and preceding-PACES anchors, confirmation reports every order × budget group separately: quality/safety no worse; complete four-second cost at most 1.0001 times the anchor; no more first requests above 5 ms; first-request P95 no worse; and all-request P95 no worse. Timing equality allows an absolute 1e-6 ms tie. The joint flag requires every dimension in every group. Raw values and individual flags remain visible. A failed confirmation gate does not prevent the registered retained retest, hide outcomes or select another configuration.

The original 24 retained starts × two conditions yield 192 immediate-delivery episodes over the four formal arms. At 50/100 ms with primary/reverse orders there are 768 measured-delay episodes. Development, confirmation and retained tests total 1,728 physical episodes. No retained case or arm can be filtered. Immediate trajectories are separate decision/physical diagnostics; they cannot stand in for the execution-cost experiment.

The unchanged executor uses actual request wall time for occupancy and valid on-time installation, rounds installation upward to a 5 ms tick, skips busy releases and anchors motor slots to observation time. The raw installation events, episode release cycles and delivered motors are retained and independently replayed.

## Timing, normal GC and complete observations

One numerical thread is pinned sequentially to the declared physical core on soar. Affinity, sibling threads, process/load snapshots and dependency hashes are recorded. Pinning does not itself prove host exclusivity. All observations remain included regardless of interruptions, GC, failures or deadline misses.

Observation copying, warm shifting, model formation, all certificates, candidate solves, nonlinear refinement, command recovery/repair and complete nonlinear queue validation remain inside each wall timer. Only dimension-only preparation, fixture restoration and archival serialization are outside. No observation-specific preparation or relaxed validation is permitted. Returned owned arrays are serialized only at the existing shared archival boundary.

Each request retains wall/thread-CPU clocks, signed wall-minus-CPU residual, per-thread voluntary/involuntary context switches and normal GC generation counts/durations/object counts. Unsupported counters are None, not fabricated zeros. No GC disabling, forced off-timer collection or subtraction of GC/switch time is permitted. Component coverage stays explicit; quantiles cannot be added to reconstruct end-to-end P95. CPU and scheduling diagnostics alone do not establish an unmeasured cache/frequency cause.

## Frozen identical-input audit

The audit samples immediate primary PACES cycles 0,4,10 from all 48 retained start-condition cases: 144 archived observations. It reports distinct hashes of the complete (state, previous controls, elapsed shift), separately from repeated observations. Four passes `primary_1`, `reverse_1`, `primary_2`, `reverse_2` give 576 Full/PACES pairs and 576 preceding/new PACES pairs, 1,728 timed calls total.

Every three-arm comparison resets the controller and restores the complete archived input. Primary passes use the frozen sample sequence and all six permutations of (Full, PACES, preceding PACES), indexed by sample index modulo six; primary_2 adds a fixed offset of three. Reverse passes reverse both the sample sequence and the corresponding primary arm permutation. Thus all six orders are balanced within each pass; the schedule never depends on observed timings.

All new Full/PACES and old/new PACES pairs must preserve the selected horizon, objectives, complete raw/delivered controls and states, statuses, residuals and refinement branches bitwise. Source replay and within-arm cross-pass output hashes must match. Timing, GC and context-switch fields are excluded from numerical hashes. Missing cycles or failed returns stay unresolved; none is replaced by a convenient neighboring input. Each exclusion is checked against its matching full feasible objective and recorded strict margin. The number of checks is measured, not forced to match a previous experiment. Zero failed exclusions are required; these are floating-point empirical audits, not interval proofs.

Raw rows stream to gzip outside request timing after each three-arm comparison. Only compact comparisons, hashes, timing and work counts accumulate; the complete sample fixture set remains resident. Normal GC stays enabled. Per-pass reports retain P50/P95/P99/maximum, strict >50/>100 ms counts, first-cycle >5 ms observations, components, counters and solver work. Paired start-cluster intervals retain conditions/cycles and describe input heterogeneity; repeated passes are not new independent starts or uncertainty bounds over workstation scheduling. Any regressed registered pass remains explicit.

## Provenance and reproducibility

`run.sources()` includes all 109 frozen prior numerical sources plus new numerical modules and this protocol. Reports and nested engineering helpers are outside the numerical registry and have their own output provenance. Inputs, complete per-mode configurations, source snapshots, dependencies, raw shards, selection and confirmation are hashed. Replay reconstructs every state, motor, tick, failure and cost without a solver. Recomputed selection uses only the single interleaved development archive; confirmation is verified independently. Raw same-input verification regenerates all comparisons and summary statistics. Stale/missing evidence blocks acceptance, while an honestly recorded failed competitive gate remains publishable.
