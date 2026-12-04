# Runtime-profile retest of the frozen shared-face campaign

## Question and scope

This experiment tests whether reducing observed same-user CPU competition
changes first-command and tail latency of the existing implementation. It
introduces **no numerical candidate**. The original shared-face Full, PACES,
dispatch PACES and fixed-horizon SQP implementations, all on the same AVX
runtime, are reused without changes. The rejected owned-model construction
experiment remains a negative engineering result and is not used here.

The recorded environment is **user-affinity-reserved shared host**. The user
has authorized moving competing tasks belonging to the current user away from
the selected SMT/L3 group. The launcher does not claim administrator cpuset
isolation, exclusive cores or a dedicated host. System daemons, other users,
interrupts and kernel activity can still interfere.

The engineering PMU study and this formal retest are distinct. PMU counters
are diagnostic and inclusive when nested; their labels must not be added into
a purported total. Generic cache-miss events are not L1-miss measurements.
Matching iterations or a few work counters alone does not establish identical
machine work. Instrumented timings cannot be corrected by subtracting a
measured overhead to claim a deployed 5 ms result.

## Unchanged numerical experiment

The launcher calls `experiments.shared_face.pipeline.reproduce` directly with
fresh generated-library and data directories. It does not copy the numerical
harness, substitute factories or monkeypatch an earlier module. The frozen
160-source registration, exact input file and configuration are verified
against `experiments/shared_face/data/registration.json` before measurement.
The new registration produced by that pipeline must retain the same factory,
configuration, input hash, numerical sources, per-arm configurations and
comparison policy. Runtime-library provenance is independently checked by the
existing worker implementation.

The four arms retain their original meaning:

| Arm | Implementation | Backend |
| --- | --- | --- |
| Full | Complete shared-face candidate scan | AVX |
| PACES | Shared-face certified early stop | Same AVX |
| Previous PACES | Frozen dispatch certificate implementation | Same AVX |
| Fixed SQP | Frozen fixed-horizon refinement policy | Same AVX |

The original [shared-face protocol](../shared_face/protocol.md) remains the
numerical and statistical authority. In particular, the 80 archived start
records remain unchanged; formal measurement uses the same 24 retained starts,
with the same disturbances, actuator/state constraints, objective, success
thresholds, solver tolerances, iteration caps and acceptance rules. The eight
original development starts are used for post-freeze confirmation. These starts
have already been observed and are not called held-out evidence.

The full population is preserved: 256 confirmation episodes, 192 immediate
reference episodes and 768 measured episodes; 1,216 episodes and 24,320 scheduled
requests in total. Measured episodes retain the two 50/100 ms budgets and both
balanced orders. The six registered same-input passes retain 144 observations
per pass and 864 comparisons on each route: Full/PACES, previous/current PACES,
and replay of the original saved source decision. Every route requires exact
horizon, objective, complete control sequence and decision-state identity under
the unchanged bitwise policy. There are 2,592 timed requests in the same-input
audit; its untimed reference replay remains separate.

The physical simulator, asynchronous availability logic, control tick and all
request clocks stay unchanged. A 5 ms claim concerns the first command actually
installed by the original closed-loop scheduler, including the measured request
duration. Same-input component timings must remain labeled as such. Episode
initialization and native code generation retain their previous timing scope.
No PMU hook is added to the formal numerical request path.

## Runtime profile and reversible ownership

The registered target is logical CPU 23, its SMT sibling is 47 and the L3 group
is CPUs 18–23 and 42–47. Competing tasks belonging to the reservation owner are
moved by the external `user_reservation` helper to the intersection of their
original affinity with housekeeping CPUs 0–17 and 24–41. This may reduce task
parallelism; no process is stopped or terminated. The helper records every
planned mask change before applying it and records the observed result. It
must not expand an originally restricted mask. Unresolved task identities,
permission failures or an empty intersection prevent admission.

A single external launcher owns `apply` and a `finally`/shell-trap `restore`.
It may run the separate PMU repeat before the formal pipeline under the same
reservation. All these steps must remain under the same outer process session;
a new SSH session is not automatically excluded from the reservation. This
wrapper performs neither operation. Restoration writes a
separate report and must not append to or rewrite the completed application
journal. The wrapper copies and seals that application journal before invoking
the numerical pipeline, so later restoration does not change premeasurement
evidence. Restoration must respect task identity and any intervening mask
changes; it must not blindly overwrite a task or administrator's newer choice.

Preflight requires an already-completed, hash-verified application journal,
successful live verification by the helper and actual launcher affinity `{23}`.
The observed SMT/L3 topology must match the registered group. A user statement,
an idle sample or a historical successful application is insufficient. The
helper distinguishes deliberately excluded launcher/ancestor processes from
unresolved competing current-user threads and retains that evidence. Remaining
system-task eligibility is archived, not relabeled as exclusivity.

The wrapper snapshots the topology, thread inventory, current cpuset and short
per-CPU activity sample before and after the entire pipeline. Its snapshots do
not prove that every moment between them was free of competition. The original
application journal must remain byte-identical while the pipeline runs. Live
postflight verification, source identity and exact numerical-registration
identity are mandatory to report the retest as completing under this profile.
If any fails, completed measurements are retained and the profile is marked
invalid; the measurements must not be silently discarded or called reserved.

## Registration and artifacts

Use separate fresh trees for data, generated libraries and runtime-profile
evidence. The profile addendum is written before numerical measurement and
contains the original frozen registration/config/input hashes, all 160
numerical source hashes, the unchanged pipeline identifier, full population,
actual host, invocation and paths, journal hash, preflight inventory and
verification hashes. The new wrapper, protocol and reservation helpers are
registered as a separate source map. They must never be presented as part of
the preceding 160-file numerical registration.

The immutable profile directory contains:

- `applied_reservation.jsonl`: sealed copy of the completed application journal;
- `pre_inventory.json` and `pre_verification.json`: observed preflight conditions;
- `addendum.json`: source/profile declaration written before pipeline launch;
- `post_inventory.json` and `post_verification.json`: observed postflight conditions;
- `completion.json`: completion/failure state and hashes binding postflight and
  the new numerical registration.

Each file is created with exclusive creation; existing evidence is not
rewritten. Failed preflight creates no numerical output. Pipeline exceptions
and failed postflight retain every available artifact and do not erase raw
measurements. The caller must still execute restoration after any failure.
`verify-profile` performs an offline provenance check, separate from the original
numerical replays and report checks. Copying the data and profile directory to
another host is supported with an explicit `--data` path; no replayed process
or live reservation is required for this offline check.

## Outcomes and interpretation fixed before timing

Retain all 50/100 ms requests, repetitions, invalid returns, failed tasks,
first-tick misses and tail outliers. Do not stop a pass early because of a bad
P95, reorder methods after viewing results, remove a slow pass or change the
success/violation definitions. Report all six same-input passes, not only
pooled P95. The original paired/bootstrap estimators and multiplicity choices
remain unchanged, including uncertainty intervals that cross zero.

Primary outcomes are actual first-command installation by 5 ms, request P95,
effective on-time delivery, success, pre-limiting violations and executed cost
relative to fixed SQP. Preserve every complete numerical identity gate. Count
all certificate work, including failed shared trials and original fallbacks.

This is an environment retest, not evidence of a new algorithmic gain. Within
the retest, same-runtime Full/PACES and previous/current PACES contrasts can
still quantify the existing screening improvements. Cross-run comparison to
the previous shared-host study is observational and may include other temporal
host changes. Separately rerunning the registered engineering program under
both recorded profiles is useful mechanism evidence but does not replace the
formal closed-loop results or establish universal causality.
