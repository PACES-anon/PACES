# Orbital ATCS with persistent simplex bases

This additional component benchmark strengthens the ATCS solver baseline. It
does not modify the frozen orbital predictor, constraints, cost, ATCS terminal
policy, disturbances, or existing numerical sources. It uses the union of the
immediate-delivery and fresh-dispatch archives: 2,216 submitted records reduce
to 501 different `(slot, observation, delivered history)` inputs, including
477 with valid plans and 24 without a valid return. The immediate archive alone
contains 218 distinct inputs. These are previously observed inputs, not new
physical episodes or an independent holdout.

## What changes

| Arm | Horizon search | Native simplex initialization |
| --- | --- | --- |
| `cold_atcs` | Original ATCS time-charge stopping | Default start on each LP |
| `warm_atcs` | Same original ATCS search | Retained basis at the same horizon |
| `warm_envelope` | Previous coordinate/effort envelope screening | Same retained-basis backend |
| `warm_prefix` | PACES cone-constrained prefix relaxation | Same retained-basis backend |

All arms use the same SciPy 1.17.1 / HiGHS 1.12.0 engine, LP row and column
ordering, tolerances, presolve setting and simplex strategy. Each winning
horizon is recovered with the original LP implementation from a cold solver
start, including that solve in every arm's request timer. This makes comparison
of complete canonical controls
possible even when two optimal bases give different primal representatives.
Candidate, auxiliary and canonical-recovery LPs remain separate counters.

The warm arms explicitly call `getBasis`, retain the column/row status vectors,
validate dimensions and the number of basic variables, and call `setBasis`
after `passModel` and `clearSolver`. A reused Python solver object is not itself
counted as a warm start. Bases are kept independently per arm and keyed by
horizon, full versus free-terminal prefix role, and row/column counts. The
terminal-generator columns therefore cannot be confused with a C1 equality
LP. Basis reuse is permitted after a valid optimal or infeasible LP basis;
the next problem is always solved again. No primal answer, objective, observed
certificate, or benchmark-specific horizon is cached.

This is **same-horizon basis reuse across requests**, not adjacent-horizon
factorization reuse. The factorization is reconstructed from the supplied
basis after passing the updated LP. HiGHS uses the simplex basis without
presolve when a valid basis is supplied, as its documented hot-start policy
specifies. A failed warm solve retries the identical LP from the default start;
the extra solver run and its time are counted. The raw log records whether
each basis was loaded and the actual simplex iteration count.

Primary sources: [HiGHS hot-start policy](https://ergo-code.github.io/HiGHS/dev/guide/further/#Hot-start)
and [basis data structure](https://ergo-code.github.io/HiGHS/dev/structures/structs/HighsBasis/).
Availability checks found no `gurobipy` module on the development machine or
the selected soar environment, and no `gurobi_cl`, `GUROBI_HOME` or
`GRB_LICENSE_FILE` setting in that remote environment. No Gurobi comparison is
claimed.

## Protocol and reproduction

Run sequentially on one assigned CPU. Four arms receive the same ordered
inputs. Their order rotates within each input, followed by the exact reverse
of the entire first schedule. The complete campaign has 4,008 timed requests.
Before each timing order, all basis banks are empty. One separately recorded
runtime warmup per arm occurs before measurement, and its bases are discarded.
Within an order, each arm retains only bases obtained from its preceding solves.
The deduplicated sequence crosses episode boundaries; its reversed order is
noncausal replay. These measurements isolate computation on matched inputs,
and are not evidence about a naturally evolving warm-started closed loop.

The timer is the frozen `orbital_fast.run.propose` timer: state copy, reading
history, preview assembly, search, basis load/save, prefix LPs and dual checks,
canonical recovery, common nominal validation, and serialization of the
returned queue. Frozen-history restoration, setup, warmup, disk writes and
cross-arm/archive verification are outside it. Setup, warmup and actual
allocation evidence are reported separately. An allocation claim requires the
same evidence as the original runner; pinning alone is not called exclusivity.

```sh
python -m unittest tests.test_orbital_warm
taskset -c 23 python -m experiments.orbital_warm.run \
  --data experiments/orbital_fast/data/immediate experiments/orbital_fast/data/dispatch \
  --out rerun/orbital_warm --cpu 23
python -m experiments.orbital_warm.run --action verify \
  --data experiments/orbital_fast/data/immediate experiments/orbital_fast/data/dispatch \
  --out rerun/orbital_warm
```

Use a fresh result directory. Add `--allocation path/to/allocation.json` when
valid allocation evidence exists. The runner verifies both source archives,
including the fresh-dispatch execution-policy wrapper. It records numerical
source hashes and input hashes, complete output queues, native LP iterations,
basis use, all LP counts, timings and allocation probes. `summary.json`,
`summary.csv` and the original archived `paper_table.tex` are generated only
after all outputs agree with their archived reference and with the other arms,
at the original objective/control/state
tolerances. The rare distinction between `SearchLimit` and infeasibility is
accepted only with the existing independent all-integer-horizon infeasibility
witness, and is counted explicitly.

P95 is measured over the same distinct queries in every arm and separately by
timing order, pooling the synchronous and delayed-dispatch source archives.
It is not episode-weighted P95 and does not establish a new
closed-loop success rate. The audit includes the full returned control queue,
not merely the first command. Actual raw timings, including regressions from
warm starting or certificate overhead, are retained.

## Measured results and actual solver calls

The final clean-source campaign is in [data](data/). All 4,008 returns match
their archived reference and the other arms over all 501 distinct inputs.
Each order includes 477 canonical control recoveries. Values below are
primary/reverse order; **actual calls include failed warm attempts and their
cold retries**.

| Method | P50 (ms) | P95 (ms) | Logical LPs | Actual solver calls | Cold retries |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATCS, default start | 13.09 / 12.85 | 207.66 / 203.28 | 10,024 / 10,024 | 10,024 / 10,024 | 0 / 0 |
| ATCS, basis reuse | 12.33 / 14.61 | 268.50 / 273.91 | 10,024 / 10,024 | 10,588 / 10,344 | 564 / 320 |
| Envelope, basis reuse | 8.35 / 9.53 | 252.86 / 254.82 | 7,090 / 7,090 | 7,583 / 7,350 | 493 / 260 |
| PACES, basis reuse | 7.04 / 7.07 | 17.69 / 18.77 | 4,303 / 4,303 | 4,327 / 4,318 | 24 / 15 |

Basis reuse is real but **does not improve the ATCS tail latency in this
campaign**. It reduces ATCS simplex iterations from 2,000,377 to
704,272/599,538, while P95 becomes worse in both orders. Its P50 improvement
also changes sign across orders. Warm PACES remains faster than both the
default-start and basis-reusing ATCS arms. The basis-loading, validation,
factorization and retry costs are all included; fewer iterations alone are
not a claim of lower elapsed time.

The frozen `total_lps` field counts candidate, auxiliary and canonical LP
**problems**, not native retry attempts. Its original generated table caption
calling this count "all solves" is imprecise and is retained for provenance;
the manuscript uses the separately rebuilt
[actual-call table](../../presentation/supplementary/baseline_strengthening/orbital_warm_paper_table.tex).
Actual calls equal `solver_runs + canonical_lps`, or equivalently
`total_lps + cold_fallbacks`. The independent
[report script](../../figure_source/publication/warm_report.py) reconstructs
both counts from every native event and leaves the frozen results unchanged.

Retries concentrate on failed planning inputs. For warm ATCS, 507/564 primary
and 297/320 reverse retries occur in requests returning `SearchLimit`; these
failed requests have empty delivered histories at slot 2. Warm envelope has
470/493 and 245/260 retries in those requests. All retry events concern full
candidate LPs; no auxiliary prefix LP retries occur. Warm PACES has 24/15
retries, mostly among accepted requests. The final cold attempt reports
infeasibility for 557/564 and 319/320 ATCS retry events. The raw log preserves
that final status but not the preceding warm-failure status, so these data
locate the concentration without establishing its precise numerical cause.
[Per-request and per-horizon diagnosis](../../presentation/supplementary/baseline_strengthening/retry_diagnosis.json)

```sh
python figure_source/publication/warm_report.py \
  --data experiments/orbital_warm/data \
  --out presentation/supplementary/baseline_strengthening
python figure_source/publication/baseline_strengthening.py \
  --data experiments/orbital_warm/data \
  --out presentation/supplementary/orbital_warm
```

The earlier [transfer-metadata trial](transfer_metadata_trial/README.md) is
preserved separately. Four macOS `._*.py` sidecars were accidentally included
in that remote source manifest. The four actual numerical Python files had
identical hashes. The clean campaign was rerun in full after removing only
those sidecars, with unchanged numerical code, input order and LP work counts.
Its timings are reported separately; the two campaigns are not pooled or
selected by whichever timing was more favorable.
