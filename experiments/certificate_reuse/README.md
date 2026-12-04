# Strict certificate reuse

Status updated: 2026-11-16. The four-arm, six-pass native retest is complete on
the rented Xeon Gold 6248 instance. **PACES complete-request P95 falls
9.73–12.17%** against reference PACES, with certification preparation and checks
included. All 864 comparison groups preserve horizons, objectives, complete
motor sequences, verified interval endpoints and screening decisions. Reuse
PACES still has **21.81–28.02% higher P95 than reuse Full**.

| Strict implementation | Complete-request P95 across six passes (ms) | Certificate P95 (ms) | Candidate QPs per pass |
| --- | ---: | ---: | ---: |
| Full reference | 15.02–15.23 | 3.67–3.70 | 1,008 |
| PACES reference | 19.83–20.23 | 11.74–11.80 | 270 |
| Full reuse | 14.03–14.41 | 2.70–2.72 | 1,008 |
| PACES reuse | 17.53–17.97 | 9.39–9.46 | 270 |

The campaign keeps all 144 retained observations, six balanced passes and four
arms (**3,456 requests**). All 4,428 exclusions pass exhaustive-score checks;
all returns converge and pass independent complete-queue replay. Independent
numerical/timing and platform audits pass with zero failures. Every arm has
864/864 valid offline completions at both 50 and 100 ms. Candidate savings
remain 73.21%; this optimization changes verifier cost without changing pruning.
These are repeated offline inputs, not new closed-loop or 5-ms installation
measurements.

The user-reserved gpufree container has an 8-CPU quota and `cpuset=0–79`; all
numerical work uses CPU 23, one thread and normal GC. Physical-host isolation
is unverified. The [platform addendum](rental_retest/evidence/platform_addendum.json)
replaces only the original protocol's soar-specific resource paragraph and
binds the new native runtime and before/after resource snapshots. Historical
soar timings stay separate; this cross-host change does not establish what
caused earlier contention. The previously published strict archive and all
197 numerical source files remain unchanged.

[Raw summary](rental_retest/evidence/data/summary.json)
· [Complete evidence directory](rental_retest/evidence)
· [Deployment and reproduction](rental_retest/README.md)
· [Six-pass figure](../../presentation/supplementary/certificate_reuse_rental/certificate_reuse.pdf)
· [Results and tables](../../presentation/supplementary/certificate_reuse_rental/RESULTS.md).

## Evidence and chosen changes

The [retained-log analysis](analysis/README.md) identifies dual interval
validation as 49.14% of strict PACES certificate time, followed by free-witness
generation at 30.40%. Certificate work accounts for 53.89% of accumulated
complete-request wall time. All 48 requests at or above their pass's P95 are
cold inputs; 33 still solve all seven horizons. These shares are sums over
recorded durations, not additions of marginal quantiles. Shared-host timing
does not isolate algorithm work from cache, frequency or resource contention.

The measured implementation changes only the verifier:

* Bind the same frozen model's ten fields and C pointers once per request.
  C-contiguous arrays stay zero-copy; other valid layouts are converted once.
  Strong owners keep storage alive through every synchronous native call.
* In scalar interval multiplication, compute duplicate point products once:
  point-by-point uses one product rather than four; point-by-interval uses two.
  Preserve each outward widening and the original accumulation order.

There is no cross-request cache of bounds, costs or witnesses. No actuator
constraint, objective weight, grid, solver tolerance, iteration cap, candidate
ordering, proposed witness, SQP seed, refinement or recovery policy changes.
The controller delegates to the frozen strict controller and replaces only
its verifier. Model binding happens lazily inside the existing certificate
timers; binding cleanup and adapter bookkeeping also remain inside total
request time. `binding_ns` is nested diagnostic time, not an additive component.

The redundant free-witness rollout/adjoint path is a separate future candidate:
using a different native multiplier may change witness bits and pruning. It is
not part of this endpoint-preserving optimization. Initial-state interval
precomputation and upper-rollout workspace reuse are also not implemented here.

## Preservation argument

Assume the same supported IEEE binary64 environment, compiler restrictions and
frozen affine motor-box descriptor as the original strict interface. For point
intervals, the four original products are repetitions of the same rounded
product. For a point and a general interval, there are only two distinct
rounded products. Removing duplicates leaves the minimum and maximum unchanged;
the same `nextafter` calls then return the same endpoint bits. The existing
zero, nonfinite and overflow checks remain. Signed-zero cases produce the same
outward neighbors. All other arithmetic nodes and accumulation order are
unchanged, so induction gives identical lower, upper and floor enclosures on
the supported finite domain, with the same unusable results on rejected paths.

Binding retains exactly the original model values and accepts only the same
descriptor object. The model's read-only arrays must remain frozen; explicitly
undoing that immutability contract is unsupported. Every native call still
checks the calling thread's rounding mode and gradual underflow. Neither a
previous environment check nor a previous bound is cached as evidence.

Therefore the old strict search sees the same certified values. With its same
canonical candidate outputs, it makes the same comparisons, chooses the same
horizon and supplies the same complete seed to unchanged refinement. The
existing layered decision-preservation conditions continue to apply. This is
conditional implementation equivalence, not a new claim of global nonlinear
optimality, asynchronous trajectory equivalence or hardware deadlines.

Each controller adapter is serial, as are its existing native solver pools.
Independent bindings use their own output arrays and may be evaluated on
separate threads. Request exit releases the binding even if planning fails.
Invalid lower certificates retain candidates; unverifiable upper returns stay
unresolved. The same `2H+1` lower-check and `H` upper-check limits remain.

## Local verification

```sh
make certificate-reuse-test PYTHON=YOUR_PROJECT_PYTHON
```

The tests compare interval endpoints/status bitwise with the frozen evaluator
and use an independent exact-rational oracle. They cover cancellation, wide
exponents, subnormals, signed zeros, active faces, one-ulp input violations,
environment changes, owner lifetimes and model isolation. Small search-contract
fixtures verify horizons, objectives, complete candidate controls/states and
pruning decisions. Synthetic report fixtures are deleted after tests; they are
not robot performance data. The completed native replay above is separate from
these local checks; all 70 regression tests pass, including the new resource
and provenance audit tests.

## Reproduce the measured comparison

The original [protocol](protocol.md) and [candidate manifest](candidate_manifest.json)
freeze the numerical experiment: strict reference Full/PACES versus reuse
Full/PACES, six balanced passes and 144 unchanged observations. Their archived
premeasurement wording is retained. The [rental deployment instructions](rental_retest/README.md)
provide the new-host build, resource addendum and fresh-directory launch.
Use the same pinned AVX acados/HPIPM runtime for all four arms. The resource
flag is an operator declaration about the allocated instance, not proof of
physical-host exclusivity.

Recheck the committed evidence without running a solver:

```sh
make certificate-reuse-audit PYTHON=YOUR_PROJECT_PYTHON \
  REUSE_DATA=experiments/certificate_reuse/rental_retest/evidence/data \
  REUSE_AUDIT=rerun/certificate_reuse_work_audit.json
make certificate-reuse-platform-audit PYTHON=YOUR_PROJECT_PYTHON \
  REUSE_CAMPAIGN=experiments/certificate_reuse/rental_retest/evidence \
  REUSE_PLATFORM_AUDIT=rerun/certificate_reuse_platform_audit.json
make certificate-reuse-publication PYTHON=YOUR_PROJECT_PYTHON \
  REUSE_DATA=experiments/certificate_reuse/rental_retest/evidence/data \
  REUSE_FIGURES=rerun/certificate_reuse_figures
```

Use fresh audit/figure output paths. Reports retain every latency tail,
complete queue, candidate interval, objective, residual and 50/100-ms offline
completion count. Binding, interval validation, witnesses, refinement, fallback
and full queue validation remain timed. RPC and serialization are outside the
request timer and separately recorded. No smoke measurements enter the formal
six-pass comparison, and no source-level operation count is substituted for
measured planner latency.

## Publication admission

The read-only `validate` module checks all four arms against the recorded work
budgets, complete-decision identities and exhaustive verified scores. It also
requires nonnegative, consistently nested request/certificate timers and
recomputes every pass's statistics, deadline counts and paired P95 differences
from the raw records. A failed check is preserved in its JSON output and makes
the command fail; no failed request or latency tail is removed.

The `publication` module additionally requires a complete six-pass run, all
144 observations, all four arms, a verified completion record and unchanged
raw/report hashes. It rejects smoke runs and detached or inconsistent summaries.
It writes a new output directory containing PDF/PNG/SVG figures, an unrounded
CSV, a LaTeX table, a caption and artifact provenance. The panels show complete
request P95, certification P95 and candidate work. All methods use strict
certification; reference/reuse labels identify the implementation comparison
without version numbers. The 50/100 ms counts describe valid offline request
completion, not a new closed-loop or physical deadline experiment.

Tests use temporary synthetic archives only to exercise rejection and export
paths. Their images and numbers are never stored as experimental evidence.
Measured publication artifacts are generated only after the complete campaign
passes these checks; the historical source-level proof review retains its
original preparation-only scope.
