# Scout Mini: common execution-interface correction

This experiment keeps the Full, PACES and fixed-horizon QP, guidance,
constraints and numerical precision unchanged. It compares the original
piecewise-constant servo queue (`step`) with a continuous queue-derived
reference and a shared four-wheel sampled feedback controller (`feedback`).
The question is whether this execution change reduces the previously observed
physical wheel excursions while retaining docking performance. A completed,
admitted campaign is required before reporting an improvement.

Fixed MPC retains **N=12**, selected in the preceding development study by
the settling-first ranking. This experiment does not tune N again or claim
that N=12 is optimal for the new execution interface. The original 48 test
starts are repeated validation cases, not a new holdout.

The [frozen protocol](protocol.md) defines the comparison. The internal
reference-speed reserve is 0.05 m/s and the acceleration reserve is
0.005 m/s². These common controller margins do not change the QP or the
physical evaluation limits of 0.75 m/s and 1 m/s². Side-average and individual
wheel violations are recorded separately at the original 2 ms sampling rate.
An unconverged or infeasible inverse remains visible; this is a numerical
simulation controller, not a strict physical-safety certificate.

## Timing and population

The formal measured phase uses a **virtual single-core scheduler coupled to
the trajectory**. It consumes the measured outer planner/reference wall time
as pending work. Each 2 ms control call has priority; the planner receives
the residual interval. A control overrun holds the previous command and
creates debt that skips subsequent control calls until cleared. Accepted plans
install at the next eligible 2 ms boundary and retain their original release
age. Control calls completed within 2 ms are assumed usable for the current
sampled integration interval.

Report raw planner P95, complete planner/reference service P95 and **modeled
delivery P95** separately. These are not measurements of a concurrent OS
schedule or sub-2 ms continuous actuation delay. Timing is collected on the
authorized shared host with one CPU affinity and one numerical-library thread;
external contention remains part of the recorded condition.

| Phase | Population | Episodes | Scheduled releases |
| --- | --- | ---: | ---: |
| Development | 24 original development starts × fixed N=12 × 2 interfaces | 48 | 1,920 |
| Immediate | 48 starts × 3 planners × 2 interfaces | 288 | 11,520 |
| Measured | 48 starts × 3 planners × 2 interfaces × 50/100 ms × primary/reverse order | 1,152 | 46,080 |
| Total | Every episode runs 8 s with 40 releases | 1,488 | 59,520 |

Development and immediate phases impose zero high-level delivery delay; their
timings are retained, but the virtual scheduler is inactive. The measured
reverse block reverses the entire primary schedule; it introduces no new starts.

## Reproduce from the repository root

Use the pinned numerical environment and the original official-model
conversion described in [scout_mujoco](../scout_mujoco/README.md). Keep the
bundled `scout_fixed_mpc/inputs.json`, `registration.json` and
`data/selection.json`, all imported registered source files, and the model
provenance files unchanged. The new registration checks those dependencies.
Use a new output directory for every attempt, including failed attempts.

```sh
set -eu
PYTHON=/absolute/path/to/pinned/environment/bin/python
MODEL=/absolute/path/to/scout_plant
STUDY=/absolute/path/to/new/scout_actuation_study
mkdir -p "$STUDY"

"$PYTHON" -B -m experiments.scout_actuation.run register \
  --registration "$STUDY/registration.json"
```

Register only after code and protocol are final. An implementation or protocol
change requires a new registration and measurement. This README, the report
module and untimed audit script are outside the frozen measurement registry;
their hashes are retained in their own outputs where applicable.

The commands below declare shared-host timing. They require Linux and exactly
one allowed CPU; use the CPU assigned to this study. Run the phases serially,
without overlapping this study's audits, rendering, transfers or other
numerical work. The declaration does not reserve a processor or make it idle.

```sh
taskset -c 23 "$PYTHON" -B -m experiments.scout_actuation.run measure \
  --phase development --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/development"

mkdir -p "$STUDY/replays"
"$PYTHON" -B scripts/scout_actuation_verify.py \
  --data "$STUDY/development" --out "$STUDY/replays/development" \
  --registration "$STUDY/registration.json" --model "$MODEL" \
  --workers 8 --cores 0,1,2,3,4,5,6,7
cp -n "$STUDY/replays/development/verification.json" "$STUDY/development/"
"$PYTHON" -B -m experiments.scout_actuation.report \
  --registration "$STUDY/registration.json" \
  --data "$STUDY/development" --out "$STUDY/development/report"
```

Development checks the frozen interface on the original 24 starts. It does
not select a new horizon. Inspect all failures and physical excesses before
proceeding. If they motivate a code change, retain this attempt and start a
new registration rather than continuing the same campaign with changed code.

```sh
taskset -c 23 "$PYTHON" -B -m experiments.scout_actuation.run measure \
  --phase immediate --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/immediate"

taskset -c 23 "$PYTHON" -B -m experiments.scout_actuation.run measure \
  --phase measured --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/measured"
```

The measured command runs both budgets and both orders. Each complete phase
writes `episodes.jsonl.gz` and its hash-bound `protocol.json`. An interrupted
phase is retained as partial evidence and cannot pass the complete-census gate.

## Replay, same-input audit and reports

After timing finishes, deterministically replay both physical archives. Replay
uses archived service durations for scheduling and recomputes reference ages,
four-wheel commands and dynamics; it does not run new planner solves or use
new timer values to change the recorded trajectory. The frozen runner's basic
serial replay remains an engineering diagnostic; it does not provide the final
execution-attribution proof required by the report's admission checks.

Use the following complete physical verifier after all timing is finished.
Every spawned worker owns its own
plant and reuses the unchanged registered replay logic. It additionally clones
the same complete MuJoCo state for independent four-wheel governor checks and
uses a separate pure-function event reconstruction to check completion,
installation, busy, late, overrun and debt events from the stored timers.

```sh
mkdir -p "$STUDY/replays"
for PHASE in immediate measured; do
  "$PYTHON" -B scripts/scout_actuation_verify.py \
    --data "$STUDY/$PHASE" --out "$STUDY/replays/$PHASE" \
    --registration "$STUDY/registration.json" --model "$MODEL" \
    --workers 8 --cores 0,1,2,3,4,5,6,7
  cp -n "$STUDY/replays/$PHASE/verification.json" "$STUDY/$PHASE/"
done
```

The verifier checks the complete registered episode census, original archive
hash, native numerical runtime and plant manifest. It preserves ordered
per-episode records in `physical_replay.jsonl.gz`, including physical and
four-wheel command hashes, observation discrepancy and execution audit
results. Keep its launch/worker/final manifests and all failures. Its
`verification.json` retains the basic replay fields and adds the mandatory
`attribution_groups` by phase/order/budget/interface/
planner: complete physics-tick denominators, per-mode violation counts and raw
peaks, and applied fresh inverse-status counts. Each physical tick belongs to
`legacy_step`, `feedback_updated` or `feedback_held`; sums and maxima must
exactly reproduce the original raw episode diagnostics. The per-episode proof
and all manifests remain in the replay output directory.
Replay is untimed verification; neither process parallelism nor audit overhead
is a planner performance result. Assign only CPUs available for this untimed
work. The development commands above use the same complete verifier.

Both parallel scripts default to `experiments.scout_actuation.run`. For a
separately registered execution-reuse study, add
`--study-module experiments.scout_execution_reuse.run` to both script commands
and use that study's own archive and registration paths. These are the only
two accepted modules. The selected module and its source hash are recorded;
the new study must explicitly provide its audited Probe and pass complete
per-call cache-identity checks as well as the same physical replay checks.
This option does not change the original study or combine its evidence with
the reuse candidate.

Run the untimed audit on the same native numerical environment. It creates
independent spawned workers, checks a serial prefix, audits every attempted
`requested_x0`, restores the complete original order, and binds its result
to the source archive and registry. The output must be separate from the
source phase directory. The following eight audit CPUs are an example; assign
only CPUs available for this untimed audit. Audit wall times are not latency
measurements.

```sh
mkdir -p "$STUDY/audits"
for PHASE in immediate measured; do
  "$PYTHON" -B scripts/scout_actuation_audit.py \
    --data "$STUDY/$PHASE" --out "$STUDY/audits/$PHASE" \
    --registration "$STUDY/registration.json" \
    --workers 8 --cores 0,1,2,3,4,5,6,7

  cp -n "$STUDY/audits/$PHASE/same_input.jsonl.gz" "$STUDY/$PHASE/"
  cp -n "$STUDY/audits/$PHASE/same_input_check.json" "$STUDY/$PHASE/"
  "$PYTHON" -B -m experiments.scout_actuation.report \
    --registration "$STUDY/registration.json" \
    --data "$STUDY/$PHASE" --out "$STUDY/$PHASE/report"
done
```

Keep the entire audit directory, including worker and prefix evidence. The
copies above expose the successful hash-bound audit to the report's admission
check; they do not replace its provenance. A failed command must stop this
sequence. Do not copy or report an audit that failed, and do not replace old
evidence to force admission.

Full and PACES must match the horizon, objective and complete original two-side
queue on identical inputs. Fixed must match the canonical Full candidate at
N=12, not the potentially different variable-horizon winner. These untimed
identity checks are distinct from closed-loop latency comparisons, whose
trajectories and therefore later planning inputs can differ. Four-wheel
execution equality requires the same complete physical state and reference
age; comparing different controller trajectories is not such an audit.

Admitted reports contain `summary.csv`, `per_episode.csv`, `stratified.csv` and
`report.json`. Preserve interface, budget and order groups. Effective on-time
delivery uses all 40 scheduled releases per episode, including busy and
unfinished requests. Raw planner/service quantiles use actual attempted
computations; modeled completion quantiles do not manufacture zero latency
for a missing completion. Low-level service quantiles exclude zero-work
skipped ticks, whose counts remain explicit. Report overruns, skips, inverse
failures and physical excesses alongside success, restricted settling and
the common complete-episode execution score. The score is not electrical
energy, and zero sampled excess does not imply continuous-time safety.

## Local regression tests

```sh
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuator.py'
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuation_runner.py'
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuation_audit.py'
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuation_verify.py'
"$PYTHON" -B -m unittest experiments.scout_actuation.test_report
```

Physical regression tests require the pinned model at the path declared in
their fixtures and report skips when it is unavailable. Synthetic scheduler
and report tests are engineering checks, not evidence of robot performance.
