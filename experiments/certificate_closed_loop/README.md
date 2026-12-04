# Strict certification in delayed nonlinear hover

This study connects the source-frozen budgeted strict controller to the existing
nonlinear quadrotor simulator. The model, motor limits, solver tolerances,
execution rule, retained starts, gusts and success thresholds are unchanged.
The [preregistered protocol](protocol.md) defines the complete experiment.

**Measurement status:** all 960 formal episodes, the additive physical replay
and the six-pass same-input audit are complete. The formal report independently
reconstructed both audits before publication. The original accumulated
nonlinear forecast check remains failed and unchanged; its 15 disagreements
are disclosed with the separate supplemental verdict. Integration smoke
evidence remains separate.

## Measured outcome

Across all four primary/reverse and 50/100 ms groups:

| Method | Request P95 range (ms) | Success per 48 cases | First command by 5 ms, all 192 episodes |
| --- | ---: | ---: | ---: |
| Strict Full | 27.910–29.850 | 30–34 | 0/192 |
| Cached strict PACES | 27.083–31.230 | 30–32 | 0/192 |
| Budgeted strict PACES | 10.112–10.302 | 48 | 0/192 |
| Fixed SQP | 3.886–3.896 | 48 | 191/192 |

PACES and Fixed SQP achieve 100% effective valid delivery at the 50/100 ms
planning budgets. PACES has zero raw/applied motor violations and zero ground
contacts, with complete raw coverage. Fixed SQP remains faster and has lower
executed cost: PACES is **1.735–2.101% above Fixed SQP**, using all 48 complete
pairs per group. The 5 ms first-command target is not solved. Full/Cached PACES
have early exits; their whole-population cost is unavailable, and their
conditional complete-pair costs and exclusion counts remain in the full report.

All four methods succeed on all 48 zero-delay cases. The separate same-input
audit retains 864 comparison groups and 2,592 returns: selected horizons,
objectives and complete motor sequences match bitwise. PACES reduces candidate
solves from 6,048 to 1,172 (80.6%). Its retained 52.758 ms cold tail means valid
50 ms audit delivery is **863/864**, while 100 ms delivery is 864/864; the offline
audit is distinct from measured closed-loop delivery.

[Figures and complete results](../../presentation/supplementary/certificate_closed_loop/RESULTS.md)
include every order, failed episode, convergence count and incomplete-cost
exclusion. [The formal report](rental/report/all.json) and
[publication manifest](rental/report/publication.json) provide unrounded values
and both validation verdicts.

## Comparisons and population

| Raw arm | Display name | Role |
| --- | --- | --- |
| `full` | Strict full scan | Cached strict verifier and all canonical horizons |
| `previous_paces` | Prior strict PACES | Preceding cached strict certificate schedule |
| `paces` | Budgeted strict PACES | Paid bootstrap, benefit-aware admission, fallback and reused native multipliers |
| `fixed_refined` | Fixed SQP | Previously development-selected N=30 nonlinear anchor |

All 24 retained starts are tested under nominal/gust conditions. Immediate
validation contains 192 episodes. Measured-delay execution contains 768
episodes: four arms × 48 start/condition cases × 50/100 ms × primary/reverse
orders. Every episode schedules 20 releases, giving **960 episodes and 19,200
scheduled releases**. These previously observed starts are not a new holdout.
No controller is retuned from the results.

## What is reported

- Complete-request median/P95/maximum, including initialization, certificates,
  scheduling, copied multipliers, solver attempts, SQP, recovery and cleanup.
  Failed attempted requests remain in latency statistics; busy releases have
  no new solve and remain in delivery denominators.
- Effective valid delivery over every scheduled release, with late, invalid,
  busy and unissued-after-exit outcomes retained.
- Hover success over all attempted episodes, with ground contacts, exits and
  endpoint errors. Shared starts and disturbances can still yield different
  feedback inputs because measured computation delays affect execution.
- Full-duration executed cost. A truncated failure's shorter accumulated cost
  is never treated as a complete-episode improvement. Whole-group cost is
  unavailable if any episode terminates early; paired complete-cost contrasts
  explicitly report complete and incomplete pair counts.
- Actual first queue installed by the 5 ms control tick, separately from
  first-request latency and 50/100 ms planning deadlines. Zero-delay immediate
  installation is not counted as proof of a 5 ms measured delivery.
- Raw and applied motor-bound violations, unknown raw coverage, discarded
  failed-attempt excursions, native KKT convergence and usable status-2 returns.

The report directly reuses `first_tick.report.compact`, `grouped`, `paired`,
and `cost_contrasts`. Confidence intervals use the unchanged **1,000 paired
start-cluster bootstrap draws**, stratified by original cohort/quadrant and
retaining disturbance/order repeats in each start block. The latency contrast
is a difference of pooled request P95s. Cost change is the ratio of paired
complete cost sums, not the mean of episode-wise percentages. Both orders and
all regressions are reported; point estimates are not hard-deadline guarantees.

## Reproduction

Use the pinned numerical/runtime deployment described in the protocol. The
runner checks frozen sources and the previously selected configuration before
starting workers. A read-only planning census is available with:

```sh
python -B -m experiments.certificate_closed_loop.run plan
```

The repository Make targets expose the same steps without changing the
protocol. Run them sequentially, without `make -j` during timing:

```sh
make certificate-loop-test certificate-loop-plan
make certificate-loop-measure certificate-loop-verify \
  certificate-loop-audit certificate-loop-audit-verify \
  certificate-loop-report certificate-loop-figure \
  LOOP_OUT=CAMPAIGN LOOP_CPU=PINNED_CPU \
  LOOP_RUNTIMES=RUNTIME/worker_runtimes.json HOP_SOURCE=HOP_CHECKOUT
```

`LOOP_DATA`, `LOOP_AUDIT`, `LOOP_REPORT`, `LOOP_SUPPLEMENTAL` and `LOOP_FIGURES` default to the
corresponding subdirectories of `LOOP_OUT`. `LOOP_GENERATED` selects scratch
storage, and `PYTHON` selects the pinned reporting/launcher environment. Build
the formal report on the measurement runtime so the independently reconstructed
physical diagnostics use the same floating-point library; the verified report
can then be rendered on another computer.

In a new output directory on the same pinned CPU, run the formal campaign:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
taskset -c PINNED_CPU python -B -m experiments.certificate_closed_loop.workflow \
  --runtimes RUNTIME/worker_runtimes.json --hop HOP_CHECKOUT \
  --generated GENERATED --data CAMPAIGN/data --supplemental CAMPAIGN/supplemental
```

The wrapper calls the unchanged measurement runner. If completed acquisition
fails the original accumulated-rollout comparison, its exception and failed
verdict are retained before the explicitly requested supplemental audit runs.
Partial execution or changed source/runtime evidence cannot continue. The
original runner's independent `--smoke` invocation uses a separate output
directory and does not contribute to formal statistics. Resource reservation, CPU affinity and
native identities are recorded by the surrounding campaign launcher. An idle
allocated container is not evidence that the physical host is exclusive.

The formal evidence layout is:

```text
CAMPAIGN/data/
  registration.json          # inputs, source hashes, settings and all schedules
  completion.json            # execution/source/runtime bindings
  validation.json            # independent complete physical replay
  immediate/                 # 192 episodes, raw shards and replay proof
  measured/                  # 768 episodes, raw shards and replay proof
CAMPAIGN/audit/               # six-pass restored-input numerical audit
CAMPAIGN/supplemental/        # separately registered post-hoc replay, preserving old failure
REPORT/                      # regenerated statistics, CSV and complete tables
FIGURES/                     # PDF/SVG/PNG, unrounded CSV and provenance
```

After the separate same-input audit is complete, rebuild reporting without
editing original measurements:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
python -B -m experiments.certificate_closed_loop.report \
  --data CAMPAIGN/data --out REPORT \
  --identity-audit CAMPAIGN/audit --hop HOP_CHECKOUT \
  --supplemental-validation CAMPAIGN/supplemental
python -B -m experiments.certificate_closed_loop.figure \
  --report REPORT --out FIGURES
```

The report replays stored physical evidence and independently reconstructs the
same-input audit before allowing publication figures. Numerical fidelity is
checked between strict Full, prior strict PACES and budgeted strict PACES on
the same restored state, previous queue and elapsed-stage shift. Fixed SQP has
a different horizon-selection policy and need not return the same queue.
Delayed trajectories are evaluated on their own causally generated inputs.

The original `data/validation.json` and existing `verification.json` files are
immutable evidence, including the failed forecast comparison. An explicit
`--supplemental-validation DIR` reporting route is reserved for a separately
reviewed post-hoc audit: exact native full-queue replay, independent Python
one-step checks using the original `rtol=2e-11, atol=5e-10`, and the unchanged
complete physical execution replay. The supplemental validator and its sources
have their own hashes; they do not replace the 661 frozen numerical sources or
relabel the original failed verdict. The route independently reconstructs all
supplemental checks before admitting publication. Omitting the argument retains the original
strict gate and therefore fails on the original failed validation.
The [postmeasurement verification addendum](verification_addendum.md) records
the diagnosis, added checks and their limits; the
[independent review](validation/supplemental_review.md) distinguishes local
model agreement from the failed accumulated-rollout comparison.

Every report and rendering binds its source and artifact hashes separately
from the frozen numerical controller. CSV files retain full precision; figures
never add component quantiles or pool timings from another host or campaign.
Failed integrity checks prevent publication readiness. Poor performance does
not: failures, tail regressions and incomplete-cost coverage remain visible.

## Outputs

`REPORT/{immediate,measured}/` contains episode rows, condition-specific and
all-condition groups, all pairwise PACES contrasts, cost contrasts versus fixed
SQP, and separate latency/cost and validity/violation tables. `plot_data.json`
retains all four order/budget groups and all four methods.
The root `paper_table.tex` contains eight rows (50/100 ms × four methods),
with primary/reverse P95, success counts and effective delivery kept separate;
it is bound by the same publication artifact manifest.

`certificate_closed_loop.pdf` reports latency, delivery, success, first-tick
installation, paired executed cost and motor violations. The companion
`certificate_closed_loop_paper.pdf` focuses on P95, first-command delivery and
PACES cost relative to fixed SQP on a 7.15 × 2.15 inch canvas with 8 pt axis labels.
Its cost panel explicitly compares these two methods; costs for all four arms
remain in the full companion figure and tables. Unknown
cost/violation coverage is shown explicitly rather than
silently converted to zero; incomplete cost pairs use open markers.
