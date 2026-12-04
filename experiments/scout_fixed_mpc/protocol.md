# Scout Mini: task value of horizon selection and cost of its search

Status: prepared protocol and executable entry points; no formal development,
selected horizon, test outcome, or latency result is reported here. All robot
execution in this study is simulation. Hardware integration is outside scope.

Resource amendment, 2026-11-14: after direct sampling found active competing
training tasks, the operator explicitly authorized a shared-host campaign.
Use `--shared-host-confirmed`, never `--idle-confirmed`, for that campaign.
Every phase records the shared-host condition; no exclusive-host P95 claim is
permitted. The original idle-host preparation is retained under
`engineering/prepared_idle/`. The input grid, tuning rule, solver, predictor,
guidance, constraints and precision are unchanged. Runtime-imported dependency
sources and historical template inputs are additionally fingerprinted before
measurement; no experimental outcome informed this amendment.

## Questions and shared controls

This study separates two comparisons. Full versus PACES asks whether screening
preserves a variable-horizon decision and reduces its actual computation cost.
Variable-horizon versus a development-selected fixed horizon asks whether
choosing the horizon changes docking success, settling time, or executed cost
across a predeclared task range. A smaller candidate count alone does not answer
the second question.

The three arms use the same standard Scout Mini contact plant, six-state wheel
QP, Clarabel settings and tolerances, `SettlingGuidance`, observation mapping,
numerical recovery, queue validation, timing boundaries, and delayed executor.
The QP retains the existing 0.1 s step, horizons 3 through 60, 0.75 m/s wheel and
motor-target bounds, 1 m/s² acceleration bounds, effective track of 0.98 m,
0.10 s nominal wheel response, weights, and arrival price. Full enumerates the
original candidate set. PACES uses `TailPrepared` and its existing model-bound
dual witnesses. Fixed solves exactly one original candidate at the selected N;
it does not change the candidate's objective, constraints, solver, or recovery.
No other controller parameter is tuned in this comparison. These are the
existing simulated-model calibration values, not measurements of a real car.

The retained Scout screens use numerical guards. They do not use the separate
strict outward-rounded quadrotor motor-box verifier; the Scout state constraints
are not silently covered by that verifier. The experiment tests numerical
decision agreement and closed-loop outcomes under the declared model.

## Outcome-independent design and exact census

`design.py` fixes 72 new case identifiers before any outcomes: 24 development
and 48 test starts. Twelve strata cross two longitudinal-distance bands, two
turn directions, and three initial speeds. Development has two starts per
stratum; test has four. Near and far mean `|x|` in [0.45, 0.85] and [1.4, 2.0] m;
the radial distance is slightly larger because `|y/x|` lies in [0.05, 0.15].
Heading magnitudes lie in [0.35, 0.85] rad. Speeds are 0, 0.2, and 0.4 m/s.
No start is removed based on feasibility or outcome. Stored coordinates,
metadata, and seeds are immutable execution inputs; regeneration validates
their provenance rather than substituting new values.

| Phase | Cases and arms | Episodes | Scheduled releases |
| --- | --- | ---: | ---: |
| Development | 24 starts × every fixed N in 3–60 | 1,392 | 55,680 |
| Immediate diagnostic | 48 test starts × Full/PACES/selected Fixed | 144 | 5,760 |
| Measured delay | 48 test starts × 3 arms × 50/100 ms × primary/reverse order | 576 | 23,040 |

There are 58 fixed-horizon choices, evaluated without grid pruning. Each phase
uses 40 scheduled requests over 8 s. Reversed measurement order repeats the same
48 test starts; it is not an additional independent test cohort. Method order
rotates through all six permutations; budget order alternates. The reverse
campaign is the exact reversal of the primary episode sequence. The study has
2,112 scheduled episodes overall; unattempted requests after a physical failure
remain in the scheduled-release denominator.

## Fixed-horizon selection

Development and the immediate diagnostic impose zero command-delivery delay,
while retaining measured request wall/CPU times in the archive. `budget_ms=0`
labels this diagnostic and is not a zero-duration solve deadline. Development
uses all 1,392 fixed-controller episodes. After independent physical replay,
select one N for every test start and both budgets by the following lexicographic
rule:

1. Maximize successful development episodes.
2. Minimize mean restricted settling time; a failed episode contributes 8 s.
3. Minimize mean executed cost, assigning infinite cost if any episode at that
   N is physically incomplete.
4. Select the smaller N if all preceding terms tie.

Neither latency nor any test outcome enters selection. The selector rejects
missing or duplicate case/horizon pairs, changed stratum metadata, test cases,
and nondevelopment or nonimmediate records. JSON encodes an infinite penalty as
`null` plus `execution_cost_penalized=true`; finite recorded partial costs remain
diagnostic. A physically incomplete development campaign also fails the current
replay admission gate, so it cannot authorize subsequent testing before the
failure is diagnosed. The complete 58-row frontier, rejected choices, and their
outcomes remain in the selection record.

## Moving starts and causal queue execution

The settled contact configuration is reset to the registered pose. The base's
initial world-frame linear velocity is `[v cos(yaw), v sin(yaw), 0]`, its initial
angular velocity is zero, and all four wheel hinge speeds are initialized to
the corresponding registered left/right rim speeds divided by wheel radius.
Both sides equal v in this design. The initial actuator targets match those
speeds. No additional settling integration occurs after velocity installation.
The initial `qpos`, `qvel`, `ctrl`, and observation are retained and checked.

All arms start with the same two-slot, 200 ms pre-existing queue holding the
registered wheel speeds. Requests are released every 200 ms; queue commands
have 100 ms slots; MuJoCo advances every 2 ms. During computation the previous
queue remains active. An eligible result is installed at the first physics
tick at or after completion, with queue age indexed from its observation's
release. A return exceeding the 50 or 100 ms deadline is discarded. A release
while computation is busy is skipped. Queue exhaustion applies zero. The
initial hold therefore does not extend indefinitely if the first plan is late.

The request timer covers guidance, QP-state construction, screening, native
solves, shared recovery, and complete queue validation. Wall and process-CPU
times are recorded. Setup, simulation integration, audit solves, and archive
serialization are outside the request timer. The measured phase applies the
recorded wall time, including errors, to its executor; no time is subtracted.

Every `measure` invocation, including development and the immediate diagnostic,
requires an explicit operator resource declaration and single-CPU Linux
affinity. Formal commands pin CPU 23 and use one numerical-library thread.
`--idle-confirmed` records an operator declaration; it does not establish OS-level
isolation or prove that no other process ran. The amended shared-host run uses
`--shared-host-confirmed` and records `idle_declaration=false`.
Runtime, affinity, load, dependencies,
source hashes, and model manifest are recorded. Builds, transfers, or competing
numerical jobs must not overlap a formal measurement. There is no automatic
measurement launch on a reminder or solely because a prepared script exists.
Development and test also require identical recorded Python/package versions
and hashes of selected Clarabel, NumPy, SciPy and MuJoCo extensions/libraries.
These fingerprints do not attest every transitively linked BLAS/system library.

## Outcomes and independent physical evaluation

Success at 8 s requires position error ≤0.12 m, absolute wrapped heading error
≤0.15 rad, physical horizontal speed ≤0.15 m/s, absolute physical yaw rate
≤0.15 rad/s, a complete episode, and no planning error. Late/busy releases are
not themselves automatic docking failures. The same thresholds are evaluated
on every 2 ms physical sample. Settling is the earliest sample after which all
four remain satisfied through the 8 s endpoint, with no planning error. It is a
sampled, finite-window property, not a guarantee between samples or beyond 8 s.
Failed episodes receive 8 s in restricted settling summaries.

`plant.py` computes a common physical execution score at each 2 ms left endpoint:

```text
J_exec = sum_k 0.002 × 0.5 × [
    2 (x_k² + y_k²) + 0.4 wrap(yaw_k)²
    + 0.05 (v_left,k² + v_right,k²)
    + 0.035 (command_left,k² + command_right,k²)] .
```

This is a fixed weighted task-evaluation cost, not electrical energy and not
the local QP objective J used to select a horizon. It includes the complete
8 s execution, including waits and the initial hold. A complete docking miss
retains its finite full-duration cost. Incomplete physical execution receives
the explicit infinite selection penalty and remains visible in all denominators.
Cost component units are weighted by the declared coefficients; no joule claim
is made.

Report position/heading errors, success count, restricted settling, and common
executed cost, with primary/reverse and 50/100 ms groups kept separate. Report
P50/P95/max over **every attempted request**, including errors and late returns.
Useful delivery is valid on-time queues divided by **all scheduled releases**,
including busy and unreleased slots. Report raw returned queue excess, applied
command excess, physical wheel-speed excess above 0.75 m/s, and physical finite-
difference acceleration excess above 1 m/s² separately. Contact dynamics can
violate physical speed/acceleration envelopes even when the QP prediction and
returned queue pass their checks; these are different measured quantities.

## Identity audits, replay, and failure retention

For every attempted frozen QP input available in immediate and measured logs,
re-solve Full, PACES, and Fixed outside timing. Full/PACES must agree in horizon,
objective, and the entire selected wheel-target queue. Fixed is compared with
the original Full candidate at its same N, including cost and complete queue;
it is not required to equal the variable-horizon winner. Full candidate-domain,
earliest-winner, reconstruction, and physical queue checks are retained. Audit
failure or unavailable inputs cannot be silently converted to matches.
All available PACES lower scores and excluded candidates are also checked
against exhaustive recovered costs using the original numerical allowance.
If all four calls (Full, PACES, Fixed and its canonical candidate) reproduce
the identical unresolved exception, record `matching_unresolved` separately;
this asserts failure-status agreement only, not queue equality or infeasibility.
Mixed success/failure, different exceptions, or an archived return that cannot
be reproduced fail the gate. Task failures remain failures in every report.

Independent physical replay reconstructs the sorted release, completion,
installation, and command-slot event list without the online `advance()` helper
or any solver calls. It checks initial state, every release observation, guidance
states, complete physical/command trace digests, all endpoints, cost, settlement,
and final physical state. The complete test report requires both replay and
same-input audits to pass. Raw logs and explicit failure lists remain available
if either gate fails; a failed gate is not permission to omit bad episodes.

Freeze registration only after design, protocol, and executable source are
stable. Registration binds the exact input file and its semantic digest, source
files, original QP model key, and packaged witness files. Completed archives bind
registration, model, runtime, and raw-data digests. Selection binds the verified
development archive and is recomputed before use. Modified sources, parameters,
model, input bytes, missing/reordered records, or mismatched hashes reject reuse.
Retain the old registration, raw archive, failed validation/traceback, and
corresponding source revision; a correction gets a new registration and fresh
output paths. Never overwrite a failed run with a successful rerun.

Expected artifacts are `inputs.json`, `registration.json`, one development
`selection.json` with 58 frontier rows, and, for each phase,
`episodes.jsonl.gz`, `protocol.json`, and `verification.json`. Immediate and
measured phases additionally produce `same_input.jsonl.gz` and
`same_input_check.json`. Each admitted report contains `summary.csv`,
`per_episode.csv`, `stratified.csv`, and `report.json`. Prepared files and unit
tests do not populate this result census or establish an experimental outcome.
