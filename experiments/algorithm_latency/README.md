# Algorithm initialization and certificate scheduling

This campaign separates changes to the algorithm from the preceding CPU-resource
experiment. It tests three predeclared certificate schedules, optional selected-QP
dynamics-costate initialization, and zero versus causal saturated-feedback
nominal continuation: twelve engineering configurations. Every configuration
retains the existing constraints, objective weights, horizon grid, solver
precision, iteration caps and AVX libraries. A candidate is eligible for formal
measurement only after independent reconstruction of both engineering stages.
The initial twelve-configuration grid was rejected. Subsequent prepared-costate and causal-scheduling experiments admitted a different candidate; its completed 1,216-episode and 864-pair formal study is documented in [algorithm confirmation](../algorithm_confirmation/README.md). The initial-grid registration and failures remain unchanged.

The four formal arms are Full and PACES with the same selected initialization,
the preceding frozen **shared-face PACES**, and fixed N=30 SQP. Full versus current
PACES isolates certificate screening. Previous versus current PACES measures the
combined initialization/scheduling change and can legitimately change the chosen
horizon or controls. Those complete differences are reported, not relabeled as
identity matches. All arms use the same resource reservation and separate
workers; a complete physical episode runs inside its worker with no IPC between
request release and motor installation.

## Completed initial grid: no candidate admitted

The source-aligned six-pass probe retains all 6,912 timed requests and 384 Full
checks. Selected-QP costates with zero nominal continuation passed its quality
and latency gates. The registered representative then completed 240 closed-loop
episodes (4,800 requests), including the actual historical PACES and fixed SQP.
Its four measured P95 values regressed by 0.55–4.44% even though SQP work fell
from 704 to 529 iterations per group. All 64 measured first commands installed
at tick 1. The executed-cost difference from historical PACES is numerical
roundoff; the gap above fixed SQP remains 0.0832%. No candidate was selected from this initial grid, and its legacy formal commands below intentionally refuse to run without an admitted seal. The later candidate uses the separate [algorithm-confirmation selection](../algorithm_confirmation/selection/selection.json) and reproduction targets.

[Complete initial-grid evidence](engineering/initial_grid/) includes the failed
original replay summary and its independent fixed-arm-aware replay: all 240
physical trajectories pass, without changing the four failed P95 gates.
[The source alignment incident](engineering/source_mismatch/) retains the first
probe and the exact stale reporting helper; the whole probe was rerun after
alignment. No threshold, sample or failed outcome was removed.

The [subsequent mechanism protocol](engineering/costate_mechanism_protocol.md)
separately tests prepared public costate transfer, two causal activation rules,
and nonlinear-trajectory costates. It cannot choose a formal winner. Every new
candidate still needs complete-input Full/PACES validation and independent
50/100 ms closed-loop development before promotion.

## Subsequent candidate experiments

The complete [seven-arm mechanism evidence](engineering/mechanism/README.md)
retains nonlinear-adjoint convergence losses as well as the prepared-transfer
comparisons. The [native causal-pilot probe](engineering/causal_native_evidence/README.md)
confirms that one difficult restored input needs one candidate QP instead of two,
with complete canonical returns unchanged; its instrumented clocks are not
performance observations.

A separately declared [five-candidate registry](engineering/causal_costate_candidates.json)
and [closed-loop protocol](engineering/costate_development_protocol.md) combine
three prepared-costate policies with causal search alone and its skip-cold
combination. The executable entry point is:

```sh
python -m experiments.algorithm_latency.engineering.costate_development \
  --candidates experiments/algorithm_latency/engineering/causal_costate_candidates.json \
  --mechanism experiments/algorithm_latency/engineering/mechanism/data \
  --runtimes RUNTIME/worker_runtimes.json --hop HOP_SOURCE \
  --out FRESH_CLOSED_LOOP_OUTPUT --generated FRESH_GENERATED_TREE
```

Activate the pinned AVX runtime and run this command on the reserved single CPU
inside the same outer reservation owner described below. Five candidates and
two anchors produce 560 complete episodes. All input audits, physical failures,
actual first-tick installation, native convergence and executed-cost outcomes
remain in the archive. The report does not silently select a formal winner.
The completed [560-episode evidence](engineering/candidate_development/data/summary.json)
passes every shared integrity and physical replay check. Only the causal search
plus skip-minimum-cold initializer passes all four closed-loop P95 groups; its
P95 falls 1.39–3.28% against same-run historical PACES, with 64/64 actual first
queues at tick 1. The fixed-SQP executed-cost gap remains approximately 0.0832%.
The subsequent six-pass timing stage and independent gate intersection admitted this combination. The [completed formal study](../algorithm_confirmation/README.md) retains both reverse-order closed-loop P95 regressions as well as six improved same-input wall-P95 passes; development gains are not substituted for formal results.

## Initial-grid admission and freezing

Read [protocol.md](protocol.md), the [probe protocol](engineering/probe_protocol.md)
and [closed-loop development protocol](engineering/development_protocol.md).
The engineering probe uses only the original eight development starts. It retains
all twelve configurations and six balanced timing passes. At most one qualifying
schedule per costate/tail family enters closed-loop development, chosen by the
predeclared worst-pass P95 rule. Development includes all 16 start-condition cases
at immediate delivery and 50/100 ms measured-delay budgets in both orders.

A candidate must pass every original quality and safety contract, preserve native
KKT convergence and delivery rates, install every measured first command at the
actual first 5 ms tick, and have no worse measured-group P95 or executed cost.
The sole winner follows the declared cost-first ranking. If none qualifies, no
candidate is selected and formal measurement remains disabled. The original
24 retained starts cannot change this decision.

The portable selection bundle copies complete probe/development artifacts and
binds their raw archives, registration/completion records, derived diagnostics,
summaries and source hashes. Both summaries are independently rebuilt in scratch
space. No scratch artifact is hard-linked to a sealed source file.

```sh
python -m experiments.algorithm_latency.run plan
python -m experiments.algorithm_latency.selection seal \
  --probe PROBE_OUTPUT --development DEVELOPMENT_OUTPUT \
  --out experiments/algorithm_latency/engineering/selection
python -m experiments.algorithm_latency.selection verify \
  --selection experiments/algorithm_latency/engineering/selection/selection.json
```

`seal` needs a fresh output directory and refuses a missing or rejected winner.
Keep every rejected candidate and failed/partial stage. The `plan` command is
read-only and does not import the candidate controller or load a solver.

## Legacy initial-grid formal reproduction

These commands belong to the rejected initial grid. For the measured admitted candidate, use the [`algorithm-confirmation-*` targets](../algorithm_confirmation/README.md#reproduce).

Use the pinned Linux x86-64 runtime built by the existing
`make fixed-nmpc-bootstrap` and `make shared-face-bootstrap` targets. An existing
attested installation can be reused. `SHARED_FACE_RUNTIME/worker_runtimes.json`
must retain the builder's full manifest; only its AVX entry is loaded by these
four arms. `ALGORITHM_LATENCY_WORKER_RUNTIMES` and
`ALGORITHM_LATENCY_SELECTION` provide explicit relocated paths.

An outer session owns the existing reversible user-affinity reservation. It must
apply the reservation, run the following measurement in that same session, and
restore the original masks in a `finally`/trap handler. The launcher does not
apply or restore affinities itself. Use the interfaces and scope described in
[the reservation instructions](../cpu_latency/reservation_readme.md).
System/root tasks remain unconstrained; the label is **user-affinity-reserved
shared host**, not whole-host exclusivity or an administrative cpuset.

```sh
make algorithm-latency-plan
make algorithm-latency NMPC_CPU=23 \
  ALGORITHM_LATENCY_SELECTION=experiments/algorithm_latency/engineering/selection/selection.json \
  ALGORITHM_LATENCY_RESERVATION_JOURNAL=APPLIED_JOURNAL \
  ALGORITHM_LATENCY_OUT=rerun/algorithm_latency \
  ALGORITHM_LATENCY_GENERATED=FRESH_GENERATED_TREE
make algorithm-latency-check \
  ALGORITHM_LATENCY_DATA=rerun/algorithm_latency \
  ALGORITHM_LATENCY_PROFILE=rerun/algorithm_latency_runtime_profile \
  ALGORITHM_LATENCY_AUDIT=FRESH_AUDIT_TREE
```

The default selection path above can be overridden on every command. Input,
output, generated-code and profile directories must not overlap. Measurement
requires fresh trees. Pre/post runtime evidence seals the applied journal, CPU
23/SMT47/L3 topology, current-user reservation checks and all wrapper sources.
Normal GC, its thresholds, affinity, thread limits and loaded AVX dependencies
are also recorded at worker startup and shutdown. Compilation/setup stay outside
request timing; all state-dependent work, failed SQP attempts, initialization,
certificates and queue validation remain inside it.

## Required evidence

The frozen four-arm schedule includes 256 post-selection confirmation episodes,
192 immediate episodes and 768 measured episodes: 1,216 episodes and 24,320
scheduled requests. The original eight/24 development/retained starts, nominal
and gust disturbances, success thresholds, 50/100 ms budgets and balanced orders
are unchanged. A failed confirmation is reported and cannot reselect a candidate
or suppress retained measurements.

The independent physical replay checks the full motor trace, actual installation
events, trajectory, endpoint outcome, violations and four-second executed cost.
The immediate current-PACES traces supply the complete 144-observation,
six-pass same-input audit: 864 comparisons per route and 2,592 timed requests.
Current Full/PACES and saved-current/current-replay require bitwise equality of
horizon, objective, full control/state sequences, declared initialization and
fresh residuals. Every arm also requires repeat identity across passes, and every
certificate exclusion is checked against the exhaustive solved candidate.

Previous/current differences retain full array shapes, native KKT gains and
regressions, selected horizons and objective changes. They are diagnostic
algorithm outcomes; they are not required to be bitwise equal. The legacy
three-route identity field remains diagnostic. The current-only identity fields
and mandatory verification gates identify the actual certificate guarantee.

All timings, failures, slow passes, missed first ticks and confidence intervals
remain in the reports. P95 is calculated over every submitted request, with
unknown timing coverage explicit. Compare actual first-command installation,
effective deadline delivery, success, raw/applied motor violations and the common
four-second executed cost against fixed SQP. Own-horizon planning values are not
substituted for that execution cost. The check target performs independent
physical replay and reproduces CSV/TeX/publication metrics byte for byte.
