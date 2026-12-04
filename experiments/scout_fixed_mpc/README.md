# Scout Mini: fixed-horizon baseline on the shared constrained backend

**Measured and verified, shared host.** The 2026-11-14 soar campaign completed
1,392 development, 144 immediate-delivery and 576 measured-delay episodes. All
2,112 episodes independently replay with zero observation discrepancy. The
fixed horizon is **N=12 (1.2 s)**. All 58 development choices succeeded on all
24 starts; N=12 was selected by the predeclared settling-first ranking. It is
not the fixed horizon with the lowest development cost (that was N=4).

On all 28,800 attempted test inputs, Full/PACES selected horizons, objectives
and complete wheel-command queues agree exactly. Fixed MPC matches the full
backend's canonical candidate at N=12. There are no unresolved or mismatched
returns. On the 23,040 measured-phase inputs, candidate solves decrease from
1,336,320 to 43,888 (96.72%); the 5,760 immediate inputs reduce them from
334,080 to 8,581 (97.43%). This is the Scout numerical-guard audit, not the
separate outward-rounded quadrotor implementation.

PACES and fixed MPC both capture 48/48 starts and deliver 1,920/1,920 requests
in each budget/order group. PACES lowers mean settling by 4.51–5.09% and mean
physical execution cost by 1.97–2.08% versus the development-selected fixed
baseline. Fixed MPC remains 2.45–2.77 ms faster at P95. Full scan captures none
at 50 ms and 42/48 or 45/48 at 100 ms. Closed-loop P95 uses each controller's
delivery-dependent inputs; the separate same-input audit is untimed.

The operator explicitly authorized shared-host measurement after competing
jobs were observed. Planning ran on CPU 23 with one numerical-library thread;
no exclusive-host or hard-real-time claim is made. Simulation only. Original
preparation is retained under `engineering/prepared_idle/` and the resource
amendment/audit provenance under `engineering/shared_host/`.

The study asks whether choosing a terminal horizon improves docking across
distance, turn direction, and initial momentum, as well as whether PACES can
accelerate that choice. Full, PACES, and Fixed share the current Scout model,
guidance, Clarabel settings, constraints, numerical recovery, and executor.
Only the horizon policy changes. The Scout screen retains its numerical guards;
it is not the strict quadrotor interval-verification implementation.

The [protocol](protocol.md) specifies all comparisons and denominators.
[Design](design.py) freezes 24 development and 48 test starts across 12 strata.
Every fixed N from 3 to 60 is evaluated on all development starts: 1,392 episodes.
One N is selected by successes, restricted settling, failure-penalized executed
cost, then smaller N, without consulting latency or test outcomes. The test phase
has 144 immediate-delivery episodes and 576 measured-delay episodes across
50/100 ms and both timing orders. Each episode has 40 planned releases over 8 s.

Moving starts initialize both body and wheel speeds and a common two-slot
200 ms prior queue. The [plant wrapper](plant.py) scores every 2 ms sample.
Its executed cost is a common physical task score, not energy or the local QP
objective. Physical wheel-speed/acceleration excursions remain separate from
predicted constraint and returned-command checks. Failed episodes remain in
success, delivery, and restricted-settling denominators.

## Retained measured-delay results

| Order / budget | Method | Success | Mean settle (s) | Mean cost | P95 (ms) | Effective delivery |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| primary / 50 ms | Full scan | 0/48 | 8.0000 | 13.89781 | 119.771 | 0/1920 |
| primary / 50 ms | PACES | 48/48 | 3.6984 | 2.49322 | 3.845 | 1920/1920 |
| primary / 50 ms | Fixed MPC (N=12) | 48/48 | 3.8731 | 2.54498 | 1.115 | 1920/1920 |
| primary / 100 ms | Full scan | 42/48 | 4.3599 | 3.68800 | 111.615 | 1613/1920 |
| primary / 100 ms | PACES | 48/48 | 3.6759 | 2.49445 | 3.894 | 1920/1920 |
| primary / 100 ms | Fixed MPC (N=12) | 48/48 | 3.8731 | 2.54498 | 1.120 | 1920/1920 |
| reverse / 50 ms | Full scan | 0/48 | 8.0000 | 13.89781 | 103.449 | 0/1920 |
| reverse / 50 ms | PACES | 48/48 | 3.6980 | 2.49493 | 3.518 | 1920/1920 |
| reverse / 50 ms | Fixed MPC (N=12) | 48/48 | 3.8731 | 2.54498 | 1.058 | 1920/1920 |
| reverse / 100 ms | Full scan | 45/48 | 4.2285 | 3.25731 | 107.755 | 1721/1920 |
| reverse / 100 ms | PACES | 48/48 | 3.6766 | 2.49205 | 3.531 | 1920/1920 |
| reverse / 100 ms | Fixed MPC (N=12) | 48/48 | 3.8731 | 2.54498 | 1.082 | 1920/1920 |

All starts, failures and attempted-request tails are retained. Settling assigns
failed tasks 8 s; the common 8-s physical execution score is not electrical
energy or the local horizon-dependent QP objective. Reversed order reuses the
same 48 starts. The [raw data](data/), [selection frontier](data/selection.json)
and [complete figures/statistics](../../presentation/supplementary/scout_fixed_mpc/README.md)
include every group.

With immediate delivery, Full/PACES have identical physical traces and 48/48
successes, with 3.71% faster mean settling and 2.00% lower mean execution cost
than fixed MPC. The measured settling benefit concentrates at near targets:
near means improve 11.74–11.99%, while far means are 1.40–2.54% slower. Average
cost improves for both distance classes, but not every stratum or start.

Returned and applied command bounds are satisfied. Actual wheel speed and
acceleration are separate physical diagnostics: every PACES and fixed-MPC
measured episode exceeds the 1 m/s² acceleration threshold; maximum excesses
are 14.286 and 14.605 m/s². PACES' maximum physical wheel-speed excess is
0.001797 m/s. The experiment therefore does not establish physical constraint
invariance. These excursions were retained without retuning the controller.

In the frozen `per_episode.csv`, `speed_mps` is the **terminal** body-speed
endpoint. Initial speeds are in `inputs.json` and the raw episode metadata;
`stratified.csv` groups on those registered initial values. The publication
paired CSV names initial and terminal speeds separately. A post-processing
name collision was corrected without changing the controller, raw data or
frozen report implementation.

## Reproduce from the repository root

Use the pinned numerical environment and the official model prepared under
[scout_mujoco](../scout_mujoco/README.md). Replace the absolute-path placeholders
below. Choose a new study directory and preserve it after any failed attempt.
The commands use one registration throughout; register only after the source
and protocol are final. A source change requires a fresh registration and run.

```sh
PYTHON=/absolute/path/to/pinned/environment/bin/python
MODEL=/absolute/path/to/scout_plant
STUDY=/absolute/path/to/new/scout_fixed_study
mkdir -p "$STUDY"

"$PYTHON" -B -m experiments.scout_fixed_mpc.design --out "$STUDY/inputs.json"
"$PYTHON" -B -m experiments.scout_fixed_mpc.run register \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
```

The following `measure` commands are for an explicitly confirmed idle soar
allocation. Do not supply `--idle-confirmed` before that confirmation. CPU 23
affinity is required for this protocol; the runner also checks that only one
Linux CPU is allowed. The declaration does not itself establish OS isolation.
Builds, copies, audits, and other numerical workloads must not overlap timing.
For the separately authorized shared-host campaign, replace each
`--idle-confirmed` below with `--shared-host-confirmed`; never set both flags.
External competing tasks remain and their resource condition is disclosed.

```sh
taskset -c 23 "$PYTHON" -B -m experiments.scout_fixed_mpc.run measure \
  --phase development --model "$MODEL" --idle-confirmed \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json" \
  --out "$STUDY/development"

"$PYTHON" -B -m experiments.scout_fixed_mpc.run verify \
  --model "$MODEL" --data "$STUDY/development" \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
"$PYTHON" -B -m experiments.scout_fixed_mpc.run select \
  --data "$STUDY/development" --out "$STUDY/selection.json" \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
"$PYTHON" -B -m experiments.scout_fixed_mpc.run report \
  --data "$STUDY/development" --out "$STUDY/development/report" \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
```

Development imposes immediate delivery to select N on task quality. It still
performs actual solver calls, records their times, and requires the same explicit
resource declaration. `budget_ms=0` is its phase label, not a compute deadline.
After successful verification and selection, perform each test phase serially:

```sh
taskset -c 23 "$PYTHON" -B -m experiments.scout_fixed_mpc.run measure \
  --phase immediate --model "$MODEL" --idle-confirmed \
  --selection "$STUDY/selection.json" --out "$STUDY/immediate" \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"

taskset -c 23 "$PYTHON" -B -m experiments.scout_fixed_mpc.run measure \
  --phase measured --model "$MODEL" --idle-confirmed \
  --selection "$STUDY/selection.json" --out "$STUDY/measured" \
  --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
```

The measured action includes both budgets and the full reverse-order repeat.
After all timing is finished, verify and audit both archives. An audit is an
untimed re-solve; its durations are not performance data.

```sh
for PHASE in immediate measured; do
  "$PYTHON" -B -m experiments.scout_fixed_mpc.run verify \
    --model "$MODEL" --data "$STUDY/$PHASE" \
    --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
  "$PYTHON" -B -m experiments.scout_fixed_mpc.run audit \
    --data "$STUDY/$PHASE" \
    --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
  "$PYTHON" -B -m experiments.scout_fixed_mpc.run report \
    --data "$STUDY/$PHASE" --out "$STUDY/$PHASE/report" \
    --design "$STUDY/inputs.json" --registration "$STUDY/registration.json"
done
```

Full/PACES audits compare the selected horizon, objective, and complete queue.
Fixed compares with the canonical Full candidate at the **same fixed N**, not
with Full's potentially different winning horizon. Independent physical replay
checks delivery events, recorded observations, trace hashes, and task metrics.
Report admission requires the declared complete population and passing audits.

Each phase retains `episodes.jsonl.gz`, `protocol.json`, and `verification.json`.
The two test phases also retain `same_input.jsonl.gz` and `same_input_check.json`.
Reports contain `summary.csv`, `per_episode.csv`, `stratified.csv`, and
`report.json`; the selection file retains all 58 development choices. Primary
and reverse orders, both budgets, failures, and all attempted-request tails
remain visible. A failed source, census, replay, or identity check is retained
with its exact source revision and raw archive; it must not be overwritten or
described as a passed run.

Pure design and report checks use synthetic records and require no simulation:

```sh
"$PYTHON" -B -m unittest experiments.scout_fixed_mpc.test_design \
  experiments.scout_fixed_mpc.test_report
```

Backend and scheduler tests are engineering validation, not substitutes for the
formal frozen-input comparison or an idle-host latency measurement.

```sh
make scout-fixed-test PYTHON="$PYTHON" SCOUT_FIXED_TEST_MODEL="$MODEL"
```

This additionally checks the initial decisions for all 12 development strata
and runs a short three-arm moving-start replay. It does not run the test cohort,
select a horizon, or report robot performance. The bundled `inputs.json` and
`registration.json` provide the measured snapshot; the explicit registration
commands above support a separately located reproducible campaign.

If a copied archive changes the absolute development-directory location saved
in the selection, use `--development-data /absolute/path/to/copied/development`
on the gated runner command that loads it. This overrides only the location;
the development raw-data digest, verification, complete selection frontier,
and registration must still match. It does not authorize retuning or replacing
the development archive.

## Rebuild the publication outputs

After both test archives pass physics replay and the complete same-input audit,
the following command rebuilds all measured groups, their figures, the main-text
matrix and the paired task analysis. Point `SCOUT_FIXED_OUT` at your new study to
render your own run. To inspect the retained campaign, use
`SCOUT_FIXED_OUT=experiments/scout_fixed_mpc/data`.

```sh
make scout-fixed-publication PYTHON="$PYTHON" \
  SCOUT_FIXED_OUT="$STUDY" SCOUT_FIXED_FIGURES="$STUDY/figures"
```

The publication entry points reject incomplete populations, changed registered
sources, failed audits or stale report statistics. Task intervals use 20,000
post-hoc paired bootstrap samples within the 12 fixed task strata, with the
48 starts as sampling units; budgets and timing orders remain separate. They
are unadjusted descriptive intervals and did not select the fixed horizon.

The optional [parallel audit](../../scripts/scout_fixed_audit_parallel.py)
accelerates only untimed verification after measurement. It invokes the frozen
audit routine in independent spawned processes, checks a complete serial prefix,
preserves every request in order and writes to a separate directory. Its worker
durations must never be used as planner latency. The retained campaign records
this procedure under [shared-host engineering](engineering/shared_host/README.md).
