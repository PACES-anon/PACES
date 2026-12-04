# Scout Mini: validated reuse in the common execution controller

This separately registered study reduces the work of the common four-wheel
feedback controller while keeping the original horizon QP, guidance,
constraints, solver precision, plant and task thresholds unchanged. Full,
PACES and fixed MPC all use the same execution controller. PACES' contribution
remains avoiding candidate solves while preserving the selected numerical
plan; physical tracking changes belong to the shared execution layer.

The controller reuses a local Jacobian and the previous observed wheel speeds
as numerical initial guesses. Every proposed command still receives a copied
current-state physics prediction. Poor contraction triggers a fresh Jacobian;
stagnation remains an explicit nonconverged result. The inverse residual
tolerance remains 1e-7 m/s, and the physical limits remain 0.75 m/s and 1 m/s².
The inherited 0.05 m/s reference-speed and 0.005 m/s² acceleration reserves are
internal controller margins. See the [protocol](protocol.md),
[implementation](actuator.py) and retained [development evidence](development_evidence/README.md).

The registered campaign is complete: all **744 episodes** passed physical,
cache and sampled-event replay, **28,800 attempted test inputs** passed the
Full/PACES horizon/objective/complete-queue check, and all **48 immediate
Full/PACES pairs** matched throughout the complete 8 s execution with zero
numerical difference. See the [admitted results](../../presentation/supplementary/scout_execution_reuse/RESULTS.md),
[complete tables and figures](../../presentation/supplementary/scout_execution_reuse/README.md)
and [physical findings](diagnostic_data/PHYSICAL_FINDINGS.md).

This is a retained historical comparison, including a confirmed execution
interface defect: an in-budget inverse proposal could be applied despite its
infeasibility flag. The measured Full/PACES/Fixed arms respectively contain
17/5/0 acceleration-violating fresh-command samples and 1/8/3 held-command
samples. All speed-violation counts are zero, but task success does not establish
physical constraint satisfaction. The separately registered
[guarded execution study](../scout_execution_guard/README.md) addresses proposal
admission and recovery; it must not overwrite these results.

The preceding [execution-interface study](../scout_actuation/README.md) likewise
retains its original sources, overruns, violations and failures. Timings from
separate campaigns are not pooled as simultaneous or identical-input controls.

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
[scout_mujoco](../scout_mujoco/README.md). Keep both predecessor registrations,
the original `scout_fixed_mpc/inputs.json`, its N=12 selection evidence and all
registered dependencies unchanged. Choose a fresh directory for every attempt.

```sh
set -eu
PYTHON=/absolute/path/to/pinned/environment/bin/python
MODEL=/absolute/path/to/scout_plant
STUDY=/absolute/path/to/new/scout_execution_reuse_study
MODULE=experiments.scout_execution_reuse.run
mkdir -p "$STUDY"

"$PYTHON" -B -m "$MODULE" register \
  --registration "$STUDY/registration.json"

taskset -c 23 "$PYTHON" -B -m "$MODULE" measure \
  --phase development --model "$MODEL" --shared-host-confirmed \
  --registration "$STUDY/registration.json" --out "$STUDY/development"
```

The resource flag declares the authorized shared-host condition; it does not
reserve or isolate a processor. Formal measurement requires Linux and exactly
one allowed CPU. Use the assigned core, one numerical-library thread, and run
this study's phases serially without overlapping audit or other study workloads.
Any registered source change requires a new registration and run.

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

"$PYTHON" -B -m experiments.scout_execution_reuse.report \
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

  "$PYTHON" -B -m experiments.scout_execution_reuse.report \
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
For the reuse controller, every eligible feedback call must additionally pass
full input/output cache identity checks. The original sampled event log is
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

## Automatically reproduce the comparison metrics

After both test phases pass the complete admission checks above, generate the
three plots, complete CSV/LaTeX tables, eight PACES-versus-Full/Fixed comparisons,
and a short results summary:

```sh
MPLCONFIGDIR=/absolute/path/to/writable/matplotlib-cache \
  "$PYTHON" -B figure_source/publication/scout_execution_reuse.py \
  --data "$STUDY" --registration "$STUDY/registration.json" \
  --out "$STUDY/publication"
```

`paces_comparisons.csv` and `RESULTS.md` retain all four budget/order groups,
48 paired starts per group, success-rate differences, mean restricted-settling
and full-episode cost differences, measured service P95, and separately modeled
delivery P95. Per-start improvement/tie/worsening counts use exact recorded
values; no post-hoc significance tests or confidence intervals are added.
The timing comparisons use different delivery-dependent closed-loop inputs.
`execution_integrity.csv` and `execution_attribution.csv` retain all release
states, computed/applied inverse statuses, cache checks and updated/held
physical violations. Missing or mismatched cases, incomplete costs or missing
proofs reject publication instead of silently reducing the population.

In the archived campaign, PACES and Fixed both succeed on 192/192 measured
episodes and deliver all 7,680 plans on time. PACES reduces mean settling by
7.14–7.65% and cost by 0.81–0.90% relative to retained N=12, while its measured
service P95 is 4.275–4.700 ms versus Fixed's 1.069–1.162 ms. PACES reduces service
P95 by 95.80–95.94% against Full; Full succeeds on 68/192 episodes. These are
full-population task and timing results, not claims of zero physical violations.
Each group's 43–44 cost improvements and 44–45 settling improvements out of 48
also show that the gains are not universal across starts.

## Engineering regression checks

```sh
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_execution_reuse.py'
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuation_audit.py'
"$PYTHON" -B -m unittest discover -s tests -p 'test_scout_actuation_verify.py'
```

The physical tests require the pinned model at their declared fixture path.
The new-module spawn regression optionally reads the two-episode local smoke
under `build/scout-actuation/reuse-runner-smoke`; it explicitly rejects that
subset as formal development admission. Set `SCOUT_REUSE_REPLAY_PROOF_DIR` to
a new directory to retain its serial/spawn proof. These checks verify code and
evidence handling, not the full 24/144/576-episode campaign.
