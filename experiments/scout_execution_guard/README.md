# Scout Mini: common guarded execution

This separately registered follow-up addresses a confirmed defect in the
[retained execution-reuse campaign](../scout_execution_reuse/README.md): timely
inverse proposals could be physically installed even when their current-step
feasibility flag was false. Its complete raw logs, failed tasks, unsafe applied
proposals, physical proofs and timing results remain unchanged.

Full scan, PACES and Fixed MPC share the new low-level executor. A proposal
receives a fresh copied-state physical prediction and the registered finite-step
hold-admission check. Rejected proposals enter bounded restoration. If no
candidate is admitted, the existing command persists as an **explicitly
uncertified fallback**, with all failures retained. The high-level QP, guidance,
PACES cuts, physical limits (0.75 m/s and 1 m/s²), inverse residual tolerance
(1e-7 m/s), task thresholds and sampled scheduler are unchanged. Internal
reference margins remain distinct from the actual evaluated constraints.

The engineering selection is complete and registered: **L=1**, at most **six
restoration iterations**, and the `actuator_full_force_headroom` reference
policy. The exact internal reserve is **0.08099529002966979 m/s**, giving a
reference cap of **0.6690047099703302 m/s**, rather than the inherited 0.7 m/s
cap. The actual physical and QP limits remain unchanged. This cap is common to
all planners. The [selection](development_evidence/selection.json) is bound to
the original 24 development starts, declared step/turn/stop tests and preserved
source hashes. All three registered phases have now completed measurement
and independent physical, cache, guard, event and numerical verification. See the [protocol](protocol.md), [controller](actuator.py) and
[report admission](report.py).

The development task comparison keeps both tradeoffs: immediate delivery gives
24/24 successes and zero wheel-acceleration violating samples for both margins,
but the selected analytic reserve increases mean settling by **0.21608 s** and
execution cost by **1.39%**. Under the imposed 2.1 ms miss pattern, acceleration
violations are **439 versus 431 samples**. Thus the reserve supports conditional
full actuator authority; it was not selected for lower task cost or arbitrary
hold safety. The failed L=3 candidate is also retained: it produced 2,681
violating samples and 4,882 exhausted calls even with immediate delivery in the
six-input mechanism study. These local engineering results are not formal soar
latency results. See the [complete development evidence](development_evidence/README.md).

PACES' main contribution remains the net computational benefit of excluding
candidate solves while preserving the selected high-level plan. Any physical
constraint benefit or task penalty of this common execution correction is
reported separately from that contribution.

## Completed registered results

All **744 episodes** passed physical/cache/guard/event replay with zero maximum
observation discrepancy. All **28,782 attempted test requests** passed the
same-input horizon, objective and complete-queue audit: 5,760 immediate and
23,022 measured requests. The measured phase retains **18 busy releases with
no new input** in its 23,040-release denominator. All **48 immediate Full/PACES
pairs** match the complete 8 s execution, initial/final state, four-wheel and
physics hashes, all high-level returns and guard counters exactly.

The [formal results](../../presentation/supplementary/scout_execution_guard/RESULTS.md),
[figures and complete interpretation](../../presentation/supplementary/scout_execution_guard/README.md)
and [paired comparison CSV](../../presentation/supplementary/scout_execution_guard/paces_comparisons.csv)
retain every budget/order group and all failures. In the measured campaign,
PACES and Fixed each succeed on 192/192 episodes and deliver 7,680/7,680 plans
within budget; Full succeeds on 62/192 and delivers 1,843/7,680 within budget.
PACES' planner-plus-reference service P95 is 4.769–5.468 ms versus Full's
111.614–120.424 ms, a 95.44–95.73% reduction including screening and reference
work. Fixed remains faster at 1.119–1.226 ms. These closed-loop service
comparisons use delivery-dependent inputs; same-input identity is checked
separately and is not a same-input timing result.

Against retained Fixed N=12, PACES reduces mean restricted settling by
4.736–6.627%. Mean full-episode cost differs by only −0.009% to −0.542%; the
primary 50 ms group is effectively tied in average cost. Individual gains are
not universal: 39–43/48 starts have lower cost and 42–45/48 settle faster.
The near/right/high-initial-speed stratum has worse mean cost in all four
groups; primary 50 ms also has two strata with worse mean settling. These
adverse results remain in the [stratified table](../../presentation/supplementary/scout_execution_guard/task_strata.csv).

Same-input audit work falls from **1,669,356 Full candidate solves to 58,931
PACES solves**, avoiding 1,610,425 (96.4698%) over 28,782 requests. Immediate
and measured reductions are 97.2180% and 96.2826%, respectively. Requests may
repeat an input and include all three source-controller trajectories; these
are offline audit counts, not independent starts or latency measurements.
The inherited numerical screening diagnostics are retained; this is not a new
strict interval-certificate implementation.

Physical constraints remain a separate outcome. No updated-command speed or
acceleration violations occur in this sampled campaign, and no final or
applied inverse result is flagged infeasible. Two nominal PACES proposals are
rejected and restored; no guard search exhausts or returns an uncertified
fallback. Nevertheless, scheduler-held commands produce **112/56/132**
individual-wheel acceleration-violating samples for Full/PACES/Fixed. All speed
violation counts are zero. PACES' 56 samples exceed the preceding reuse study's
13; the studies are separately measured and this is not a causal attribution
to one change or its overhead. The known in-budget infeasible-return defect
is addressed, while acceleration violations under command holds remain.

## Frozen population and timing

Fixed MPC retains **N=12**, chosen by the original settling-first development
ranking. N is not retuned for this execution change. The 48 test starts have
already been observed and are repeated validation cases, not a new holdout.

| Phase | Population | Episodes | Scheduled releases |
| --- | --- | ---: | ---: |
| Development | 24 original development starts × fixed N=12 | 24 | 960 |
| Immediate | 48 retained starts × Full/PACES/Fixed | 144 | 5,760 |
| Measured | 48 starts × 3 planners × 50/100 ms × primary/reverse order | 576 | 23,040 |
| Total | Feedback interface only; 8 s and 4,000 physics ticks per episode | 744 | 29,760 |

The measured phase retains the frozen virtual single-core scheduler: measured
planner/reference wall service receives capacity left by each 2 ms control
call. An overrun holds the previous physical command and creates control debt;
subsequent calls are skipped until that debt clears. Cache history must follow
the actual call/skip history, including computed commands discarded on overrun.
An in-budget control call is assumed usable during its current sampled interval.

Keep measured planner/service P95 and **modeled delivery P95** distinct. This is
shared-host timing coupled to a sampled scheduling model, not a concurrent OS
deadline trace or continuous-time safety guarantee. Development and immediate
phases impose zero high-level delivery delay. Reversed order repeats the same
physical starts and does not enlarge the independent population.

## Reproduce from the repository root

Use the pinned numerical environment and original Scout plant described in
[scout_mujoco](../scout_mujoco/README.md). Keep all predecessor registrations,
the original `scout_fixed_mpc/inputs.json`, its N=12 selection evidence and all
registered dependencies unchanged. Choose a fresh directory for every attempt.

```sh
set -eu
PYTHON=/absolute/path/to/pinned/environment/bin/python
MODEL=/absolute/path/to/scout_plant
STUDY=/absolute/path/to/new/scout_execution_guard_study
MODULE=experiments.scout_execution_guard.run
mkdir -p "$STUDY"

"$PYTHON" -B -m "$MODULE" register --model "$MODEL" \
  --registration "$STUDY/registration.json"

taskset -c 23 "$PYTHON" -B -m "$MODULE" measure \
  --phase development --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/development"
```

The resource flag declares the authorized shared-host condition; it does not
reserve or isolate a processor. Formal measurement requires Linux and exactly
one allowed CPU. Use the assigned core, one numerical-library thread, and run
this study's phases serially without overlapping audit or other study workloads.
Registration requires the actual official model. Its model manifest and
instantiated controller policy/margin must match the declared development
selection, and measurement checks the model again. The inherited 0.05 m/s and
model-derived approximately 0.08099529 m/s reference margins are internal
engineering alternatives, not changes to the actual 0.75 m/s speed limit.
Any registered source or declared model change requires a new registration and run.

Verify development before continuing. The verifier runs outside measurement
and writes to a separate evidence directory. Its independently spawned workers
recompute every command with the full physical state and full pre-call governor
cache. Use only CPUs assigned for this untimed work.

```sh
mkdir -p "$STUDY/replays"
"$PYTHON" -B scripts/scout_actuation_verify.py \
  --study-module "$MODULE" --data "$STUDY/development" \
  --out "$STUDY/replays/development" --registration "$STUDY/registration.json" \
  --model "$MODEL" --workers 8 --cores 0,1,2,3,4,5,6,7
cp -n "$STUDY/replays/development/verification.json" "$STUDY/development/"

"$PYTHON" -B -m experiments.scout_execution_guard.report \
  --data "$STUDY/development" --out "$STUDY/development/report" \
  --registration "$STUDY/registration.json"
```

Development is engineering admission, not a new fixed-horizon selection.
Retain and inspect nonconvergence, infeasibility, actual violations and deadline
misses. Do not continue the same registration with changed code after a failed
admission. Once ready, run both test phases serially:

```sh
taskset -c 23 "$PYTHON" -B -m "$MODULE" measure \
  --phase immediate --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/immediate"

taskset -c 23 "$PYTHON" -B -m "$MODULE" measure \
  --phase measured --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/measured"
```

## Complete physical and numerical verification

After all timing ends, replay each archive and audit every attempted high-level
input. Neither parallelism nor replay overhead is a performance result. Both
generic scripts must receive `--study-module "$MODULE"`; their default selects
the preceding study and cannot admit this study's archive.

```sh
mkdir -p "$STUDY/audits"
for PHASE in immediate measured; do
  "$PYTHON" -B scripts/scout_actuation_verify.py \
    --study-module "$MODULE" --data "$STUDY/$PHASE" \
    --out "$STUDY/replays/$PHASE" --registration "$STUDY/registration.json" \
    --model "$MODEL" --workers 8 --cores 0,1,2,3,4,5,6,7
  cp -n "$STUDY/replays/$PHASE/verification.json" "$STUDY/$PHASE/"

  "$PYTHON" -B scripts/scout_actuation_audit.py \
    --study-module "$MODULE" --data "$STUDY/$PHASE" \
    --out "$STUDY/audits/$PHASE" --registration "$STUDY/registration.json" \
    --workers 8 --cores 0,1,2,3,4,5,6,7
  cp -n "$STUDY/audits/$PHASE/same_input.jsonl.gz" "$STUDY/$PHASE/"
  cp -n "$STUDY/audits/$PHASE/same_input_check.json" "$STUDY/$PHASE/"

  "$PYTHON" -B -m experiments.scout_execution_guard.report \
    --data "$STUDY/$PHASE" --out "$STUDY/$PHASE/report" \
    --registration "$STUDY/registration.json"
done
```

Keep the complete replay and numerical-audit directories. The copied admission
files do not replace launch manifests, worker evidence, per-episode records or
failed attempts. All files bind to the registered source, original archive,
native runtime and model. A failed command must stop the sequence; partial
census or mismatches cannot produce positive verification.
The replay `verification.json` also contains `attribution_groups`, grouped by
phase, order, budget, interface and planner. It carries the complete tick
denominators, physical violation counts/maxima, applied inverse-status counts
and cache-audit census into `report.json` through `provenance.physics`.
Report admission requires these groups for every phase and checks their full
population, raw counts, peaks and updated/held denominators against the archive.
Cache checks must cover every non-skipped feedback call. A basic serial replay
file without these final proof fields cannot substitute for this verifier.
The detailed proof remains under `$STUDY/replays/PHASE/`: retain
`physical_replay.jsonl.gz`, `launch_manifest.json`, `manifest.json` and `shards/`
alongside the copied admission file.

The numerical audit checks Full/PACES horizons, objective values and complete
two-side command queues on the same input. Fixed is checked against Full's
canonical N=12 candidate. Physical replay separately checks actual four-wheel
commands, full physical traces, endpoint/task metrics and violation counts.
For the guarded controller, every eligible feedback call must additionally pass
full input/output cache and guard-diagnostics identity checks. Its original
proposal, complete registered L-step admission, restoration result and final
fallback status are independently reconstructed. The original sampled event log is
checked by a separate reconstruction from archived service times.

`physical_replay.jsonl.gz` retains each episode's execution audit and
`violation_attribution`. Every actual physics tick is classified as
`feedback_updated` or `feedback_held` (the shared script also supports
`legacy_step`). Each category retains four physical violation counts, raw peak
excesses, and applied fresh inverse infeasibility/nonconvergence counts. The
categories must sum exactly to the original raw violation record. Held commands
have no fresh prediction status; they are not relabelled safe or infeasible.
This is attribution by actual execution mode, not a counterfactual causal test.

Reports preserve budget/order groups, all failures, success, restricted settling,
full-episode execution cost, raw service tails, modeled delivery and physical
excursions. Closed-loop latency uses delivery-dependent inputs, while the
same-input audit is untimed. The physical score is a weighted task score, not
electrical energy. A sampled zero-violation result is not a hardware safety proof.

## Guard-status interpretation

Reports retain the following distinct counters for every group and episode:

| Counter family | Meaning |
|---|---|
| `computed_calls` | Every executed inverse call, including work discarded on a modeled overrun. |
| `proposal_infeasible_calls` | Nominal proposal fails the original one-step raw physical test. |
| `proposal_hold_infeasible_calls` | Nominal proposal fails the entire registered L-step admission check. |
| `proposal_unconverged_calls` | Nominal inverse residual exceeds the unchanged tolerance; this is separate from feasibility. |
| `rejected_calls`, `restoration_attempted_calls`, `restoration_succeeded_calls` | Proposal admission and bounded recovery outcomes. |
| `exhausted_calls`, `failed_hold_calls` | No admitted candidate was found; an uncertified guard fallback persists. |
| `held_fallback_infeasible_calls`, `final_infeasible_calls` | Final current-step raw physical test fails. These are not L-step guarantees. |
| `final_unconverged_calls` | Final command does not meet the nominal inverse residual tolerance. |
| `applied_*` | Fresh returned results actually installed; excludes commands discarded on scheduler overrun. |

A three-step failed fallback can be feasible for its first step. Therefore
`final_infeasible_calls == 0` does not imply all calls were admitted or safe:
`failed_hold_calls` must also be read. A guard fallback carries a fresh prediction
and appears under `feedback_updated`; it is not the scheduler's
`feedback_held` category. The latter contains old commands held on an overrun or
skip, with no fresh inverse status. Both modes remain in the main population.
All actual speed and acceleration violations are reported separately as episode
counts, 2 ms sample counts and peak excesses, regardless of task success.

The full physical proof replays every eligible call with its full state and
cache, and compares guard diagnostics exactly. Report admission requires guard
identity checks equal to the complete computed-call census and group counters
identical to raw records. Applied inverse statuses must match the independently
reconstructed updated-command attribution. Immediate Full/PACES identity also
checks guard counts in addition to every high-level plan, physical command
hash, complete trajectory, endpoint and task outcome. These checks establish
sampled-model reproduction, not a continuous-time or hardware safety guarantee.

## Final archive release and publication

A phase report is not permission to discard unsuccessful episodes or replace
prior campaigns. Preserve complete raw archives, source registrations,
physical replay workers, numerical audit workers and original downloaded
reports. Run the release check after all timing and audits have ended. The
following command checks **this new guard reproduction in `$STUDY`**, together
with the two complete predecessor archives retained in the repository as
historical evidence. It does not substitute the repository's guard archive for
the new run:

```sh
ACTUATION_ARCHIVE=experiments/scout_actuation/data
ACTUATION_REGISTRY=experiments/scout_actuation/registration.json
REUSE_ARCHIVE=experiments/scout_execution_reuse/data
REUSE_REGISTRY=experiments/scout_execution_reuse/registration.json

"$PYTHON" -B scripts/scout_execution_release_check.py \
  --study all --include-guard \
  --actuation-data "$ACTUATION_ARCHIVE" --actuation-registration "$ACTUATION_REGISTRY" \
  --reuse-data "$REUSE_ARCHIVE" --reuse-registration "$REUSE_REGISTRY" \
  --guard-data "$STUDY" --guard-registration "$STUDY/registration.json" \
  --out "$STUDY/release_check.json"
```

If reproducing all three studies into fresh directories, set `ACTUATION_ARCHIVE`
and `REUSE_ARCHIVE` to those new complete archive roots, and set their registry
variables to the matching registration files. Each root must retain all three
phase directories, `replays/PHASE/` and the complete numerical-audit shards.
Keep the original historical archives separately; do not combine old and new
timing records. The explicit path arguments above determine which runs are
checked. Use a new output filename for any subsequent release check.

Only complete three-phase evidence for all three studies can report full
`release_ready`. A development-only check must also select the new run:

```sh
"$PYTHON" -B scripts/scout_execution_release_check.py \
  --study guard --phase development \
  --guard-data "$STUDY" --guard-registration "$STUDY/registration.json" \
  --out "$STUDY/development_release_check.json"
```

This is an engineering checkpoint, not a completed campaign. Publication must use
this study's admitted report and keep the 12 measured groups separately; prior
studies may be shown only as explicitly separate physical diagnostic campaigns.
Report fields retain actual planner-plus-reference P95, separately modeled
delivery P95, success, restricted settling, complete-episode execution cost,
all statuses, guard counters and physical violations. Fixed N=12 is not retuned
and previous inputs have been seen; neither becomes a newly optimized baseline
or new holdout by changing the execution controller.

## Automatically produce reviewer metrics

Only after complete phase admission, generate the twelve-group figures, complete
execution/guard tables and eight PACES comparisons with Full and Fixed:

```sh
MPLCONFIGDIR=/absolute/path/to/writable/matplotlib-cache \
  "$PYTHON" -B figure_source/publication/scout_execution_guard.py \
  --data "$STUDY" --registration "$STUDY/registration.json" \
  --out "$STUDY/publication"
```

`paces_comparisons.csv` and `RESULTS.md` contain success differences, mean
restricted-settling and full-episode cost differences, actual service P95 and
separately modeled delivery P95. All 48 matched starts and 12 strata remain;
per-start improved/tied/worse counts are exact, with no post-hoc significance
claim. The candidate-work totals are automatically reproduced in
`same_input_candidate_savings.csv` and `RESULTS.md`, with source hashes in
`same_input_candidate_provenance.json`. Complete guard census and proof checks
appear in `guard_integrity.csv`,
`guard_episode_metrics.csv`, the three guard LaTeX tables and `RESULTS.md`.
The script rechecks group/episode/proof counters, configuration, cache and guard
identity counts before creating any output. It rejects incomplete costs,
missing or mismatched cases and missing physical/numerical proof.

An optional `--prior-data /path/to/scout_execution_reuse/data` adds a clearly
separate physical-only historical table. It never pools the preceding study's
timings into this controller comparison. The previously published reuse study,
including unsafe applied proposals, remains intact.

## Local reporting checks

```sh
"$PYTHON" -B -m unittest tests.test_scout_execution_guard_reporting
```

These synthetic regressions test admission and status handling, including a
one-step-feasible but uncertified multi-step fallback, tampered proof rejection
and immediate guard-count mismatches. They do not constitute formal experiment
results. Additional plant/controller and independent audit checks are maintained
with their respective modules.
