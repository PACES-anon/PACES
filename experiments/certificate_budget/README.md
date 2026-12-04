# Strict certification budgets and native multiplier reuse

This study addresses optional certification work that does not save candidate
solves, particularly on cold starts. It adds benefit-aware certificate
scheduling and retains dual multipliers already produced by the native forward
kernel. The original actuator constraints, solve precision, candidate problems,
canonical upper-score ranking, tie rule and post-selection SQP remain fixed.

The [formal rented-instance archive](rental/data/summary.json) is complete:
192 inputs, five arms and six balanced passes, with all decision and trace
checks passing. Combined removes the observed cold-start P95 regression
against Full in every pass and retains the continuing-replanning advantage.
[Complete results](../../presentation/supplementary/certificate_budget_rental/RESULTS.md)
and [five-arm figure](../../presentation/supplementary/certificate_budget_rental/certificate_budget.pdf)
retain every pass and ablation. Engineering and smoke timings remain separate.

## Formal measured results

Each entry below is the **range of six per-pass complete-request P95 values**,
in milliseconds, not a confidence interval or a pooled-cohort quantile.

| Method | Frozen cold, 48 inputs | Frozen warm, 96 inputs | New cold, 48 inputs |
| --- | ---: | ---: | ---: |
| Full | 14.435–14.563 | 10.040–10.174 | 14.832–15.173 |
| PACES | 21.068–21.423 | 8.051–8.116 | 20.763–20.904 |
| Budget | 11.021–11.445 | 8.180–8.240 | 12.128–12.368 |
| Reused multipliers | 19.743–20.129 | 6.674–6.707 | 19.440–19.574 |
| Combined | **10.737–11.447** | **6.776–6.826** | **12.257–12.391** |

Paired within each pass, Combined lowers frozen-cold P95 **20.70–25.92%**
against Full and **46.57–49.17%** against PACES. On the prospective cold
inputs, the corresponding reductions are **16.88–18.69%** and
**40.62–41.32%**. Frozen-warm P95 is **15.52–16.40%** lower than PACES and
**32.51–32.91%** lower than Full. These gains include all online scheduling,
strict verification, multiplier retention, fallback and complete-queue work.

The ablations show a tradeoff rather than uniform dominance. Reused multipliers
alone is **1.07–1.95% faster than Combined** at warm P95 in all six passes.
Budget alone is slightly faster on the new cold cohort in five of six passes;
Combined is faster in the remaining pass. Budget alone also has a small warm
P95 regression against PACES. Combined achieves gains across all three cohorts
against both principal references, but it is not the fastest ablation in
every cohort or pass.

All **1,152 comparison groups and 5,760 returns** remain. The **4,608**
arm-to-Full comparisons preserve the selected horizon, objective and complete
motor sequence bitwise, including cross-pass output stability and complete
nonlinear queue replay. Candidate solves total **8,064 / 2,844 / 1,859 /
2,844 / 1,842** for Full / PACES / Budget / Reused multipliers / Combined.
Combined retains 98 / 96 / 113 solves per pass on frozen cold / frozen warm /
new cold, respectively, and never scans all seven candidates. Its recorded
fallbacks keep unresolved candidates; fallback does not imply a full scan.

Every arm has **1,152/1,152 valid offline completions at both 50 and 100 ms**,
with zero invalid returns. There is therefore no delivery-rate improvement to
claim at these budgets in this population. This is a same-input planning
comparison, not a new closed-loop success, execution-cost or first-command
delivery experiment.

All methods run sequentially on the rented Xeon Gold 6248, pinned to CPU 23,
with an 8-CPU cgroup quota and normal GC. The campaign records zero changes in
throttled-period and throttled-microsecond counters. Physical-host isolation
remains unverified, and the data are not pooled with historical soar runs.
The end-to-end timer is common to all arms. Budget/Combined additionally assign
scheduler and search-trace bookkeeping to their certificate component;
certificate-component-only differences therefore are not comparisons under
an identical decomposition. The total wall-time comparison includes all costs.

## Five-arm comparison

| Arm | Certificate scheduling | Free dual witness | Reference |
| --- | --- | --- | --- |
| Full | Exhaustive candidate enumeration | None needed | Previous strict cache-reuse implementation |
| PACES | Previous free/face schedule | Reconstructed rollout and adjoint | Previous strict cache-reuse implementation |
| Budget | Benefit-aware budget and enumeration fallback | Reconstructed rollout and adjoint | Same candidate solver and verifier |
| Reused multipliers | Previous free/face schedule | Existing native multiplier output | Same candidate solver and verifier |
| Combined | Benefit-aware budget and enumeration fallback | Existing native multiplier output | Same candidate solver and verifier |

The machine-readable arm keys are `full`, `paces`, `budget`, `witness` and
`combined`. All arms use the same frozen controller configuration, horizons
30, 35, 40, 45, 50, 55 and 60, and native backend. The new files are additive;
the earlier numerical source and supplemental import manifests remain intact.

## Certification and fallback

After obtaining a canonical candidate and strictly verified feasible upper
bound, the scheduler considers optional free and face certificates. A floating
dual estimate may rank a proposed check or decline its computation. It never
authorizes a candidate exclusion. Every exclusion still requires a finite,
outward-rounded lower endpoint strictly greater than the incumbent upper
endpoint. Ties and unresolved candidates remain for canonical enumeration.

The scheduler estimates one candidate's cost `c0` from the first candidate
solve and mandatory upper validation. For a positive registered budget
fraction `beta`, strict-check credit starts at
`max(c0, beta * c0 * (number_of_horizons - 1))`. The actual, fully timed cost
of one free-proposal bootstrap is charged separately to the initial allowance;
proposal preparation therefore cannot consume the first strict check's credit.
Each actual certified exclusion earns another `c0` of optional-work credit.
A witness's construction and strict validation form one admitted atomic action.

Protocol clarification: the frozen protocol's statement that `rho=0` disables
exploration means it disables the **initial credit**. A certified exclusion
from the initial floor can still earn credit and admit exploration. The formal
campaign uses `rho=0.10`; this boundary-case wording does not affect its results.
Checks stop when their budget or work-count cap is reached. Already solved
candidates are retained, so fallback does not restart the scan.
The optional face batch is considered after at least two candidate solves.
Its admission estimate is
`ceil(free_bootstrap_cost * remaining_face_targets / initial_free_targets)`;
later multiplier reconstruction and strict-validation costs do not inflate
this forecast. This estimate decides whether to attempt the batch, not whether
to exclude a horizon, and it is not a certified native-runtime upper bound.
The final source registration fixes the policy and budget parameters before
prospective measurements. Lower-bound failure disables the corresponding
exclusion; an unresolved mandatory upper validation remains an invalid return.

The native-witness adapter retains a read-only copy of the multiplier output
already written by the frozen C forward call. It adds no native solve, rollout
or adjoint reconstruction. Ownership is limited to the exact immutable request
model, and cleanup is timed. Missing, nonfinite or failed native output uses
the original witness construction or candidate enumeration. The multiplier is
always strictly repriced against the original model and actuator box.

The required guarantee is preservation of the canonical selected horizon,
objective and complete motor/control/state outputs. Certificate endpoints,
visit order and excluded sets may differ from the preceding implementation.
The [preservation and work argument](theory.md) explicitly accounts for a final
nonpreemptive certificate call exceeding a checked budget. This is a work
accounting guarantee, not a hard wall-clock or P95 deadline theorem.

## Inputs and measurement boundary

The [protocol](protocol.md) retains the original 144 inputs verbatim: 48 cold
requests without a prior control sequence and 96 warm requests with one. They
are development/diagnostic and regression observations. An outcome-blind
generator adds 48 prospective cold inputs as 24 opposite-direction pairs,
combining displacement, outward velocity and nonzero attitude within the
original coordinate envelope. The new inputs are registered before measuring
their outcomes; no failed input is removed.

The formal census is 192 inputs × six balanced passes × five arms. All arms
run sequentially on the same pinned CPU with the same recorded AVX runtime,
normal GC and single-thread numerical settings. Setup and before/after
resources record affinity, quota, throttling, topology, frequency, pressure
and native identities. An idle allocated instance does not prove isolation
from the physical host. This campaign is not pooled with soar timing.

Complete-request timing includes initialization, linearization, multiplier
retention, rigorous verification, scheduling, fallback bookkeeping, candidate
solves, SQP, recovery, request-local cache cleanup and complete nonlinear
motor-queue validation. RPC/serialization and an additional independent replay
are outside that timer. Reported component quantiles are never added.

Every same-input arm is checked against Full for horizon, original objective,
local QP objective, verified selected score, all raw/recovered motor commands,
full states, residuals, solver status, refinement count and seeds. The audit
also checks every exclusion, candidate partition, work budget, timer nesting,
full-queue replay, solver options and cross-pass output stability.

## Retained engineering history

Three engineering passes each evaluate all 144 retained inputs in the five
arms, once: 144 comparison groups and 720 returns per candidate. Their
decision, replay, source and work/timer checks pass, while their formal-census
flags are false. None of these passes measures the 48 prospective inputs.
Each row below compares methods within its own engineering pass; the rows
are not pooled into a formal result.

| Engineering candidate | Retained cohort | Full P95 (ms) | PACES P95 (ms) | Combined P95 (ms) | Combined candidate solves |
| --- | --- | ---: | ---: | ---: | ---: |
| Initial allowance | Cold, 48 inputs | 14.339 | 21.359 | 15.651 | 336 |
| Initial allowance | Warm, 96 inputs | 10.002 | 8.096 | 11.467 | 384 |
| Paid bootstrap | Cold, 48 inputs | 14.453 | 21.397 | 15.625 | 282 |
| Paid bootstrap | Warm, 96 inputs | 10.132 | 8.170 | 6.844 | 96 |
| Face-cost estimate | Cold, 48 inputs | 14.442 | 21.455 | 10.963 | 98 |
| Face-cost estimate | Warm, 96 inputs | 10.036 | 8.054 | 6.839 | 96 |

The [initial allowance](development/data/summary.json) fails the performance
objective. It reduces cold P95 relative
to PACES but remains slower than Full, and it loses the warm-start tail
advantage. The initial allowance was 10% of the estimated remaining scan cost.
On 48 of the 96 warm inputs, the shared free-proposal batch exhausted this
allowance before a useful strict check, causing all seven horizons to be
solved. Combined also scans every candidate on all 48 cold inputs. All these
returns and source registrations are retained; they are not pooled into the
formal result or omitted as outliers.

The [paid-bootstrap revision](bootstrap_development/data/summary.json)
explicitly charges the free-proposal batch and reserves at least one
candidate-cost credit for an atomic construction-plus-strict-check operation.
It restores the warm benefit, retaining one candidate solve per warm request.
Cold P95 still exceeds Full, with 26 of the 48 cold requests scanning all
seven candidates. This remains an unsuccessful cold-tail development result.

The [face-cost-estimate revision](face_development/data/summary.json) removes
an inflated face-admission forecast that included accumulated witness work.
It estimates the remaining batch from the initial free-batch cost and target
ratio. Combined now solves 98 cold candidates with no complete cold scans,
while retaining 96 candidates for the 96 warm inputs. This candidate satisfies
the retained-development objective; its one-pass gains are not prospective or
six-pass evidence. The formal campaign above was launched only after freezing
this candidate; its complete results are reported separately.

Each engineering archive belongs to its own source registration. Numerical
snapshots are retained in `development/source/`,
`bootstrap_development/source/` and `face_development/source/`. To recompute a
historical audit, restore that archive's recorded sources in a separate
checkout and run its recorded runner. The current candidate correctly rejects
superseded manifests; running new source code against an old archive is not a
valid reproduction. Saved raw outputs, summaries and source snapshots remain
inspectable without rerunning the solver. The formal `rental/data/` archive
corresponds to the final registered candidate and can be audited directly
with the commands below.

## Reproduction

Use the existing [rented-instance native deployment](../certificate_reuse/rental_retest/README.md)
or an equivalent pinned Linux runtime with a valid `worker_runtimes.json`.
Run these commands from the repository root. Numerical measurements require
Linux CPU affinity; the read-only report and publication run locally with the
project's Python dependencies and Matplotlib.

Audit the committed formal campaign and regenerate its figures without running
any solver:

```sh
python -B -m experiments.certificate_budget.run audit \
  --out experiments/certificate_budget/rental/data
python -B scripts/publish_certificate_budget.py \
  --data experiments/certificate_budget/rental/data \
  --out rerun/certificate_budget/published_reproduction
```

Prepare a fresh registered plan after the numerical candidate is finalized:

```sh
python -B -m experiments.certificate_budget.run prepare \
  --out rerun/certificate_budget/plan
python -B -m experiments.certificate_budget.run freeze \
  --out rerun/certificate_budget/plan
```

If conducting development, use only retained inputs and separate immutable
engineering plans and output directories. Never edit a frozen source manifest
or mix development rows into the prospective comparison.

Run the complete comparison on the reserved instance:

```sh
taskset -c 23 python -B -m experiments.certificate_budget.run measure \
  --plan rerun/certificate_budget/plan \
  --out rerun/certificate_budget/data \
  --runtimes /absolute/path/to/native-avx/worker_runtimes.json \
  --generated /absolute/path/to/generated/certificate_budget \
  --passes 6 --idle-confirmed \
  --idle-note 'Reserved allocated instance; physical-host isolation unverified'
```

The flag records the actual resource declaration. Use it only when the
allocated instance is reserved and quiet. The runner checks observed activity
inside the instance; it neither stops processes nor changes host settings.
Existing output directories are rejected, including unsuccessful preparations.
Raw requests are stored as six per-pass files, `pairs-000.jsonl.gz` through
`pairs-005.jsonl.gz`. Their exact census and individual SHA256 values are
registered, and an aggregate digest binds the sorted filename-to-hash map.
The reader also recognizes historical single-file archives, but rejects
mixed, missing or extra raw layouts.

Reconstruct and audit all retained raw outputs, then generate publication
artifacts into a separate fresh directory:

```sh
python -B -m experiments.certificate_budget.run report \
  --out rerun/certificate_budget/data
python -B -m experiments.certificate_budget.run audit \
  --out rerun/certificate_budget/data
python -B scripts/publish_certificate_budget.py \
  --data rerun/certificate_budget/data \
  --out rerun/certificate_budget/figures
```

`audit` is read-only. The publisher independently reruns it and requires exact
agreement with the saved summary and complete source/input bindings before
creating figures. Four-panel five-arm ablations and a compact two-panel main
figure are exported as PDF/SVG/PNG together with all unrounded per-pass CSV
statistics, full tables, captions, `RESULTS.md` and provenance hashes. Every raw
pass file is included in the publication bindings.

Equivalent Make targets are `certificate-budget-prepare`,
`certificate-budget-freeze`, `certificate-budget-measure`,
`certificate-budget-report`, `certificate-budget-audit` and
`certificate-budget-publication`. Override `PYTHON`, `BUDGET_RUNTIMES`,
`BUDGET_GENERATED`, `BUDGET_PLAN`, `BUDGET_OUT`, `BUDGET_DATA`,
`BUDGET_FIGURES` and `BUDGET_CPU` as appropriate. Measurement additionally
requires `BUDGET_IDLE_CONFIRMED=1`; the default never assumes a reservation.

The native/ownership, exact-rational containment, scheduling, runner and
publication gates are available through:

```sh
make certificate-budget-test PYTHON=/absolute/path/to/project/python
```

The final [publication binding](validation/publication.json) links the frozen
study, independent audits, figures and eight-page manuscript. Platform evidence
can be checked separately, without running a timing experiment:

```sh
python -B scripts/check_certificate_budget_platform.py \
  --campaign experiments/certificate_budget/rental \
  --out rerun/certificate_budget/platform.json
```

After visually inspecting all eight pages of the published PDF, rerun
`scripts/check_certificate_budget_release.py --out
rerun/certificate_budget/publication.json --reviewed-pages 1 2 3 4 5 6 7 8`.
This checks the current committed publication and historical gate bindings;
`--check-build` additionally requires the local build PDF to match the published
artifact. PDF creation timestamps can change on a fresh rebuild. This does not
replace the numerical audit or a fresh native timing run.

The 50/100 ms outputs are valid **offline** completions with every attempted
request in the denominator. They do not establish new closed-loop success,
hold-induced actuator safety or 5 ms first-command delivery.
