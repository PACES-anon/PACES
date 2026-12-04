# Strict certification: cold requests and delayed hover

This additive study keeps the previous 661 numerical sources intact. It changes
the implementation of outward neighbors, the lifetime of Python construction
objects, and the order of cold candidate solves. It keeps the model, motor
constraints, objective, grid, per-horizon primal/costate seeds, canonical resets,
SQP tolerances, iteration limits and complete queue validation unchanged.

The [protocol](protocol.md) and [implementation selection](selection.json) were
frozen before formal measurement. Eight existing development starts, six
balanced passes and a separate Linux interval microbenchmark determine the
implementation; the 24 retained evaluation starts do not tune it. The same
retained starts were observed in earlier studies and are not a new holdout.

## Implementation

- `interval_bounds`: checked binary64 adjacent encodings give the same interval
  endpoints as the original evaluator. Rounding, gradual-underflow and layout
  checks remain active. The selected `neighbors` variant leaves min/max calls
  unchanged; the alternative remains available for reproduction.
- `backend`: release the Python OCP formulation after native construction while
  retaining every original native owner/destructor and complete options object.
  GC stays enabled with its original thresholds; no collection is moved outside
  a request or subtracted from latency.
- `search`: pay for the existing free-proposal batch before the first cold
  canonical solve and use finite proposals to order that solve. Proposals never
  exclude candidates. Strict bounds alone authorize exclusion; unknown bounds
  retain enumeration. The earlier face admission and complete bootstrap cost
  are included in the original budget ledger. Warm scheduling is unchanged.

The [decision-preservation contract](../../docs/strict_latency_design.md)
states assumptions, proof, failure semantics and worst-case work. Numerical
preservation concerns the complete frozen reference output, not global nonlinear
optimality or a hard 5 ms bound. All requests wait for full queue validation.

## Arms and measurements

| Arm | Definition |
| --- | --- |
| `full` | Exhaustive scan, optimized endpoint implementation and shared runtime ownership |
| `previous_paces` | Preceding budgeted strict PACES, unchanged |
| `paces` | Optimized strict PACES with the declared cold ordering |
| `fixed_refined` | Original development-selected N=30 SQP, shared runtime ownership |

The complete design contains 192 immediate and 768 measured-delay episodes:
24 starts, nominal/gust conditions, 50/100 ms budgets and primary/reverse orders.
Every episode schedules 20 requests. The independent audit uses all 48 immediate
PACES cases at cycles 0, 7 and 19 in six balanced passes: 864 groups and 2,592
returns. All arms receive the same minimal complete input payload; old full
source plans remain in the parent evidence archive. Do not pool these timings
with the preceding source-plan-heavy offline audit.

Report complete-request P95, effective valid delivery over every scheduled
release, successes over every episode, full-duration executed cost, actual first
installation by 5 ms, all motor violations, and cold/later/native-SQP timing.
Keep failed attempts, missing requests after exit, conditional-cost exclusions
and every tail. Component quantiles are descriptive and must not be added.

## Reproduce

Use the pinned AVX runtime and HOP source documented by the preceding strict
study. Run on one pinned CPU with single-thread BLAS and ordinary GC. Record
resource allocation and interference; an allocated container does not establish
exclusive ownership of its physical host. Native builds are setup, and every
state-dependent certificate, solve, recovery and queue check is timed.

```sh
make strict-latency-test strict-latency-plan
make strict-latency-measure strict-latency-verify \
  strict-latency-audit strict-latency-audit-verify \
  strict-latency-report strict-latency-figure \
  PYTHON=PINNED_ENV/bin/python STRICT_OUT=NEW_CAMPAIGN \
  STRICT_CPU=PINNED_CPU STRICT_RUNTIMES=RUNTIME/worker_runtimes.json \
  HOP_SOURCE=HOP_CHECKOUT
```

Do not use `make -j` during timing. Build the report on the measurement runtime
so its independent native and physical replay uses the same numerical library.
The audited report can then be rendered elsewhere. The rented-host launcher
also records resource counters, frozen sources and runtime identities:

```sh
python -B -m experiments.strict_latency.campaign \
  --root DEPLOYMENT_ROOT --cpu PINNED_CPU --name NEW_CAMPAIGN_NAME
```

The original accumulated Python forecast verdict is always retained. A
predeclared supplemental route checks bitwise native queues, independent
single-step transitions at the original tolerances, and complete physical
execution. It does not relabel a failed original verdict. Both physical and
same-input integrity gates must pass before publication.

`engineering/` retains development evidence; `validation/ownership_native/`
contains before/after native identity, natural EXACT-to-GN retries and a clearly
labelled synthetic-status GN probe. These are separate from formal performance
statistics. `rental/` holds the verified formal archive; `smoke/` is never pooled with it.

## Verified results

All 960 episodes and 864 same-input groups are retained. The optimized method
preserves every reference horizon, objective and full motor queue. Candidate
solves fall from Full's 6,048 and prior PACES's 1,168 to 876. Every same-input
pass improves P95 over prior PACES; pooled cold/warm P95 changes
11.30/4.40 → 9.43/4.05 ms. Warm median and maximum regressions remain explicit.

| Method | Delayed-loop P95, ms | Success per 48 | First installed ≤5 ms |
| --- | ---: | ---: | ---: |
| Full | 25.83–27.59 | 33–34 | 0/192 |
| Prior budgeted PACES | 10.06–10.50 | 47–48 | 0/192 |
| PACES | 8.32–8.64 | 48 | 0/192 |
| Fixed SQP | 3.85–3.89 | 48 | 190/192 |

PACES delivers every scheduled measured release on time, with zero returned/
applied motor-bound violations and no ground contact. Its complete execution
cost is 0.767–0.849% above fixed SQP on all 48 pairs per group. Prior failures
and incomplete-cost pairs remain in the report. Cold search median falls about
6.64 → 4.95 ms, while cold SQP refinement remains about 3.04 ms/four QPs;
there is no demonstrated reduction in native cold SQP work. The 5 ms target
remains unmet. A 50.574 ms request in the 100 ms group includes 42.832 ms of
generation-2 GC and is not filtered out.

[Complete tables, intervals and plots](../../presentation/supplementary/strict_latency/RESULTS.md)
· [Same-input tail diagnosis](validation/same_input_tail_diagnostic.md)
· [Closed-loop diagnosis](validation/closed_loop_tail_diagnostic.md)
· [Independent platform proof](validation/platform.json)
· [Independent statistics](validation/statistics.json).

The original eight accumulated forecast mismatches remain archived. The
predeclared native/local/physical route passes all 960 trajectories at unchanged
tolerances. Recheck the downloaded evidence independently without remeasuring:

```sh
python -B scripts/check_strict_latency_platform.py \
  --campaign experiments/strict_latency/rental \
  --supplemental-validation experiments/strict_latency/rental/supplemental \
  --hop HOP_CHECKOUT --out NEW_VALIDATION/platform.json
python -B scripts/check_strict_latency_statistics.py \
  --data experiments/strict_latency/rental/data \
  --report experiments/strict_latency/rental/report \
  --audit experiments/strict_latency/rental/audit \
  --supplemental experiments/strict_latency/rental/supplemental \
  --out NEW_VALIDATION/statistics.json
```
