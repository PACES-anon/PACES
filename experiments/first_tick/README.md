# First-command installation and repeated tail latency

This study targets the first 5 ms execution tick and repeated-input P95 while
preserving the complete canonical planning decision. It tests one implementation
declared before formal measurement. There is no formal candidate-selection
campaign. Engineering replay preserves all 2,560 archived outputs bitwise;
the completed formal study preserves all 864 Full/PACES and 864 preceding/new
comparisons bitwise. PACES is faster than Full, but the first-tick and uniform
previous-method P95 targets are not met. Fixed SQP remains faster and has lower
executed cost in this task.

The [protocol](protocol.md) and [input registry](inputs.json) fix the comparisons,
populations, timing boundary and verification rules. Earlier numerical sources
and data remain immutable. This is simulation and implementation evidence within
the existing PACES/exact-SQP stack, not an additional external baseline family.

## Implementation

The new implementation combines two changes:

- **Multi-right-hand-side forward certificates.** The Cholesky message inverse
  processes independent columns together. Each matrix entry retains the scalar
  solve's subtraction and division order; factorization, dual repricing,
  finite-value guards and `-ffp-contract=off` remain unchanged. The existing
  unused workspace block supplies scratch storage. A private recovery path
  omits guarded arrays and multiplier views that the bounder immediately
  discards; all multiplier arithmetic still executes. Strong model owners and
  native pointer objects are reused only for the same immutable model.
- **Batched refinement I/O.** One public-acados dispatch writes the original
  state/control guesses and initial-state bounds in the same order. Another
  extracts complete controls/states, freshly evaluates residuals, and retrieves
  residuals, iteration count and solver time in the original order. It does not
  change solver arithmetic or inspect opaque acados memory. Outputs retain
  fresh independent storage, including failed raw iterates.

Prepared free-only handling, partial/complete forward failure fallback, face
passes, exclusion stopping and numerical guards retain the preceding contract.
No model-dependent result is prepared off the clock. The controller inherits
the original request and search schedule. Candidate QPs retain condensing
horizon 10 and tolerance 1e-7; exact-curvature refinement retains condensing
horizon 5, tolerance 1e-6, 20 iterations per attempt, original-seed GN fallback
and the 1e-4 N repair cap. Objective weights, motor boxes and the N=30:5:60
candidate grid remain fixed. Full nonlinear queue validation remains timed.

Four formal arms are required: shared-backend fixed N=30 SQP, preceding PACES,
Full and PACES. Fixed SQP receives the same new refinement interface as Full
and PACES. Preceding PACES directly constructs the frozen execution-tail
controller with that study's complete selected configuration. Each controller
owns separate solver state and resets at episode boundaries.

## Reproduce

Use Linux, Python 3.13, Git, CMake and a C/C++ compiler. From the repository root:

```sh
make fixed-nmpc-bootstrap PYTHON=python3.13
make first-tick NMPC_CPU=0 FIRST_TICK_OUT=rerun/first_tick
make first-tick-check FIRST_TICK_DATA=rerun/first_tick \
  FIRST_TICK_AUDIT=build/audit/first_tick-rerun
```

Choose an available physical core with `NMPC_CPU`; affinity does not establish
exclusive use. The pipeline refuses an existing output directory. `NMPC_ENV`,
`HOP_SOURCE` and `FIRST_TICK_GENERATED` control the pinned dependencies and
dimension-only solver preparation. `frozen_config.json` and `registration.json`
record the full implementation and its source/input/dependency hashes before
the first formal request. Checks replay physical histories without solving,
recompute confirmation flags, verify every paired comparison, and regenerate
report CSV/TeX artifacts.

## Registered populations

| Stage | Inputs and arms | Registered size |
| --- | --- | ---: |
| Confirmation | Original eight starts, two conditions, 50/100 ms, two orders and four arms | 256 episodes |
| Immediate delivery | 24 retained starts, two conditions and four arms | 192 episodes |
| Measured delay | Same retained starts and conditions, 50/100 ms, two orders and four arms | 768 episodes |
| Identical input | 144 archived observations, three arms, six balanced passes | 864 Full/PACES and 864 preceding/new PACES pairs |

The physical campaign contains 1,216 episodes and 24,320 scheduled releases.
An early physical exit can prevent submission; scheduled releases are not
silently relabelled as submitted requests. Both start sets have previously been
observed and are not fresh holdouts. The fixed nominal/gust conditions, four-second
duration, success thresholds and common physical cost evaluator are unchanged.

Confirmation reports quality/safety, cost within 0.01% of each anchor, first
requests over 5 ms, first-request P95 and all-request P95 separately for each
budget and order. A failed joint gate remains visible and does not revise the
implementation or stop the retained retest.

The separate identical-input audit restores state, full previous controls and
elapsed-stage shift at cycles 0, 4 and 10. In every pass/cycle, each of six arm
permutations occurs eight times; each archived observation traverses every
permutation once over six passes. With complete fixtures, this gives 2,592 timed
requests, separately from the physical campaign. Missing cycles are unresolved
and never replaced. Complete horizons, objectives, raw/delivered motor and state
arrays, statuses, residuals and refinement branches must agree bitwise; every
exclusion is checked against its matching Full feasible objective.

## Timing and interpretation

Actual complete request wall time affects occupancy, busy releases, stale queue
execution and valid command installation. Installation rounds upward to a
5 ms physical tick. The first request means cycle 0, including failure or a
missing record; it cannot be replaced by a later success. Report scheduled and
actual installation separately. Crossing 5 ms is distinct from missing the
50/100 ms planning deadline.

Normal GC remains enabled. All observation-dependent copying, warm shifting,
model/bound construction, candidate solving, refinement, recovery, repair and
common validation remain inside timing. Only dimension-only preparation,
fixture restoration and serialization are outside. Wall/thread CPU, signed
wall-minus-CPU residual, context switches, GC generations/durations and component
coverage retain every return. No interrupted, slow or GC-containing request is
removed or has its time subtracted.

Report P50/P95/P99/maximum, deadline counts, effective delivery, success,
actuator violations, endpoint errors and executed cost for every formal group.
Report all six identical-input passes and both Full and preceding-PACES paired
start-cluster intervals. Repeated passes are not independent starts or bounds
on workstation scheduling variation. A favorable pooled statistic cannot
replace an unfavorable pass or establish a sub-5-ms worst-case guarantee.

## Registered results

The numerical freeze is commit `a646404`, with 129 registered sources. The
completed campaign contains 1,216 simulated episodes and 24,320 submitted
requests. Independent physical replay verified all three campaigns. Every
episode succeeded, every return met its own planning budget, and no invalid
return, raw motor-box excursion or applied motor violation was recorded.
These counts do not imply first-tick delivery or native SQP convergence on
every attempt. The [publication metrics](data/publication_metrics.json) retain
all counts, original estimates and intervals.

The pinned-environment reproduction checks pass **72 tests**: 67
implementation/campaign tests and five publication-extraction tests. All
**1,216 physical traces replay exactly**, all complete-input checks pass,
and the 63 report CSV/TeX files and publication-metrics JSON regenerate
byte-identically. The [final check record](data/reproduction/publication_check.json)
records this campaign's checks separately from earlier studies.

### Actual-delay closed loop

Each method/group includes 24 retained starts × two conditions: 48 episodes
and 960 requests. Every group attained 48/48 success and 960/960 effective
on-time delivery. P/R denote primary/reverse order; 50/100 denote the planning
budget in milliseconds. First-request latency is cycle 0; installation counts
come from actual command-install events, with every first request retained in
the denominator. Cost is the ratio of paired complete four-second cost sums
relative to fixed SQP; brackets are 95% start-cluster intervals, with no
incomplete pairs in this campaign. [Measured report](data/measured/report/all.json).

| Group | Method | First P95 (ms) | Actual tick-1 installs | All-request P95 (ms) | Cost vs fixed SQP (%) [95% CI] |
| --- | --- | ---: | ---: | ---: | ---: |
| P50 | Fixed SQP | 2.420 | 48/48 | 1.783 | +0.0000 [+0.0000, +0.0000] |
| P50 | Previous PACES | 4.570 | 46/48 | 3.397 | +0.0991 [+0.0167, +0.1872] |
| P50 | Full scan | 7.341 | 19/48 | 5.076 | +0.3252 [+0.1961, +0.4399] |
| P50 | PACES | 5.234 | 45/48 | 3.438 | +0.0993 [+0.0166, +0.1812] |
| P100 | Fixed SQP | 2.620 | 48/48 | 1.716 | +0.0000 [+0.0000, +0.0000] |
| P100 | Previous PACES | 6.046 | 44/48 | 3.526 | +0.1085 [+0.0204, +0.1917] |
| P100 | Full scan | 7.613 | 22/48 | 4.976 | +0.3164 [+0.2050, +0.4218] |
| P100 | PACES | 5.792 | 41/48 | 3.519 | +0.1392 [+0.0291, +0.2492] |
| R50 | Fixed SQP | 2.240 | 48/48 | 1.698 | +0.0000 [+0.0000, +0.0000] |
| R50 | Previous PACES | 5.243 | 44/48 | 3.491 | +0.1103 [+0.0195, +0.1998] |
| R50 | Full scan | 7.329 | 20/48 | 4.961 | +0.3273 [+0.2209, +0.4308] |
| R50 | PACES | 5.503 | 44/48 | 3.505 | +0.1038 [+0.0270, +0.1825] |
| R100 | Fixed SQP | 2.346 | 48/48 | 1.823 | +0.0000 [+0.0000, +0.0000] |
| R100 | Previous PACES | 5.159 | 44/48 | 3.525 | +0.1134 [+0.0130, +0.2085] |
| R100 | Full scan | 6.758 | 17/48 | 4.942 | +0.3446 [+0.2137, +0.4833] |
| R100 | PACES | 4.077 | 47/48 | 3.321 | +0.0892 [+0.0061, +0.1694] |

PACES reduces all-request P95 by 29.28–32.80% relative to Full in this same
campaign; all four paired latency intervals favor PACES. Actual tick-1
installation is 177/192 for PACES, 178/192 for previous PACES, 192/192 for
fixed SQP and 78/192 for Full. The new implementation therefore does not
improve the aggregate first-tick installation count over its predecessor.
The previous/new contrasts are:

| Group | PACES P95 change vs previous | ΔP95 95% CI (ms) | Executed-cost change vs previous (%) [95% CI] |
| --- | ---: | ---: | ---: |
| P50 | +1.185% | [-0.176, +0.420] | +0.0003% [-0.0234, +0.0217] |
| P100 | -0.201% | [-0.126, +0.196] | +0.0306% [-0.0276, +0.0894] |
| R50 | +0.399% | [-0.147, +0.210] | -0.0065% [-0.0412, +0.0259] |
| R100 | -5.784% | [-0.611, +0.025] | -0.0241% [-0.0715, +0.0114] |

All four previous/new latency intervals and all four cost intervals cross
zero. Fixed SQP remains 1.498–1.807 ms faster at all-request P95, and PACES
has 0.0892–0.1392% higher executed cost, with all four fixed-comparator cost
intervals above zero. This study does not establish a closed-loop improvement
over previous PACES or close the fixed-SQP execution-cost gap.

Normal GC remains in the timing boundary. Full has one 60.146 ms request in
the 100 ms primary group, including a recorded 55.576 ms generation-2
collection; its command installs at delay tick 13 and still meets its 100 ms
budget. No request is removed or corrected. The
[formal diagnosis](engineering/formal_diagnosis.md) shows that 167/192
previous/new episode pairs have identical actual installation schedules and
bitwise-identical physical outputs and costs. Of the remaining 25 pairs,
24 differ only at the first installation and one has a later difference.
This is observed cost accounting, not a causal latency intervention.

### Six-pass identical-input audit

All 864 Full/PACES comparisons, all 864 preceding/new comparisons and all
864 source replays agree bitwise on the full canonical output, including
horizon, objective and complete motor sequence. All 4,860 excluded-candidate
checks pass; there are no unresolved or missing cycles. The separate audit
contains 2,592 timed requests over 144 archived observations from 24 starts
(96 distinct input hashes). Each pass/cycle balances all six arm permutations
eight times. [Raw summary](data/same_input/summary.json).

The table retains every pass. Changes compare PACES with the named comparator;
intervals are paired start-cluster intervals for the P95 difference in ms.
P1/R1/P2/R2/P3/R3 are repeated measurements of the same inputs.

| Pass | P95 ms: Full / previous / PACES | Change vs previous | Δprevious 95% CI (ms) | Change vs Full | ΔFull 95% CI (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| P1 | 7.156 / 5.244 / 5.702 | +8.745% | [-0.339, +1.641] | -20.313% | [-2.538, -0.514] |
| R1 | 5.038 / 3.801 / 3.618 | -4.792% | [-0.272, +0.004] | -28.181% | [-1.547, -1.174] |
| P2 | 5.116 / 3.872 / 3.696 | -4.538% | [-0.279, -0.041] | -27.744% | [-1.697, -1.231] |
| R2 | 5.070 / 3.798 / 3.678 | -3.166% | [-0.205, -0.043] | -27.456% | [-1.581, -1.297] |
| P3 | 5.305 / 3.881 / 3.740 | -3.632% | [-0.296, -0.013] | -29.507% | [-1.757, -1.360] |
| R3 | 5.635 / 5.433 / 5.128 | -5.614% | [-1.154, +0.940] | -9.002% | [-2.213, -0.125] |

PACES beats Full in all six P95 point estimates and intervals. Against
previous PACES, five point estimates improve by 3.166–5.614%, but P1 regresses
8.745%; only P2, R2 and P3 have intervals fully below zero. First requests over
5 ms total 24/288 for PACES, 19/288 for previous PACES and 108/288 for Full.
The P1 regression's new-PACES P95-supporting requests have recorded GC time
zero, no involuntary switches, and thread CPU close to wall time. It cannot
be explained solely by observed GC or preemption. A sub-5-ms guarantee and
uniform same-input tail improvement remain unestablished.

### Post-freeze confirmation

The original eight development starts supply 16 episodes per anchor/group.
The predeclared joint confirmation fails overall: previous-PACES checks pass
jointly in 2/4 groups, fixed-SQP checks in 0/4. The frozen implementation is
retained and no unfavorable formal group is dropped. The columns below list
all registered checks; the cost tolerance is 0.01% relative to the anchor.
[Confirmation record](data/confirmation/confirmation.json).

| Anchor | Group | Quality/safety | Cost ≤0.01% | First >5 ms count | First P95 | All P95 | Joint gate |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed SQP | P50 | Pass | Fail | Pass | Fail | Fail | Fail |
| Fixed SQP | P100 | Pass | Fail | Pass | Fail | Fail | Fail |
| Fixed SQP | R50 | Pass | Fail | Fail | Fail | Fail | Fail |
| Fixed SQP | R100 | Pass | Fail | Pass | Fail | Fail | Fail |
| Previous PACES | P50 | Pass | Pass | Pass | Pass | Fail | Fail |
| Previous PACES | P100 | Pass | Pass | Pass | Pass | Pass | Pass |
| Previous PACES | R50 | Pass | Fail | Fail | Fail | Fail | Fail |
| Previous PACES | R100 | Pass | Pass | Pass | Pass | Pass | Pass |

The [compact paper figure](../../presentation/supplementary/first_tick_paper.pdf)
and [supplementary figure](../../presentation/supplementary/first_tick.pdf)
share the [exact plotted CSV](../../presentation/supplementary/first_tick.csv),
[caption](../../presentation/supplementary/first_tick.caption.txt) and
[hash provenance](../../presentation/supplementary/first_tick.provenance.json).
Both layouts have been checked for readable lettering and nonoverlapping
labels; their PDF font is embedded.

## Evidence destinations

The completed artifacts are under `data/`. A fresh reproduction writes the
same paths under `FIRST_TICK_OUT`:

| Artifact | Evidence |
| --- | --- |
| `frozen_config.json`, `registration.json` | Single implementation and pre-measurement hashes |
| `confirmation/confirmation.json`, `confirmation/report/all.json` | Independent per-anchor checks, including failed gates |
| `immediate/report/all.json` | Immediate-delivery physical and decision diagnostics |
| `measured/report/all.json`, `measured/report/first_request_stats.csv` | Actual-delay results and first-request/install statistics |
| `same_input/summary.json`, `same_input/manifest.json`, `same_input/pairs.jsonl.gz` | Complete six-pass identity, exclusion and timing evidence |

The separate [engineering probe](engineering/probe.py) uses only the original
eight development starts. Four arms isolate preceding implementation, batched
I/O, multi-RHS bounds and their combination across 320 archived observations
in two orders. Its [summary](engineering/ablation/summary.json) records 2,560
bitwise source-replay matches out of 2,560 requests. These engineering
measurements attribute implementation cost; they cannot tune the numerical
problem, select a different formal controller, or overlap formal timing on
the measurement host. They precede the final protocol wording and are separate
from the registered formal source freeze and its results.

## First-tick figure

After the complete formal pipeline and verification, the
[publication figure script](engineering/figure.py) reads the measured report,
its CSV exports and the separate identical-input summary. It creates three
panels for all four methods and all four order/budget groups: first-request
P95 with a 5 ms reference, actual first-command installation at tick 1, and
complete four-second executed cost relative to fixed SQP with the archived
paired 95% start-cluster interval. Tick-1 proportions use the actual recorded
first-request denominator, including failures and noninstallation. Cost
exclusions remain counted in the exported CSV. No quantile or confidence
interval is recomputed by the plotting script.

```sh
python -m experiments.first_tick.engineering.figure \
  --data rerun/first_tick --check-only
python -m experiments.first_tick.engineering.figure \
  --data rerun/first_tick --out presentation/supplementary/first_tick --paper
```

PDF, PNG, the exact plotted CSV, a caption and SHA-256 provenance are written
outside the formal data archive; `--svg` also exports SVG. The script rejects
missing or inconsistent evidence instead of inserting values. Both figure
layouts above were generated from the complete verified formal reports.

The optional `--paper` flag additionally writes `first_tick_paper.pdf` and
`first_tick_paper.png` at 7.1 × 2.05 inches, retaining the original 7.1 × 2.85
inch supplement. Both layouts use the same plotted points, intervals, CSV
and provenance. The compact layout retains 7–8 pt lettering and moves the
two explanatory footnotes into the shared caption for a two-column paper.
