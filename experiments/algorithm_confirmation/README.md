# Selected PACES algorithm confirmation

The admitted controller combines causal horizon scheduling with prepared QP costates, skipping costate initialization on a cold request that selects the minimum horizon. It is frozen before the formal study. The earlier initial-grid candidate remains rejected and archived under `experiments/algorithm_latency/engineering/initial_grid`; that registration is not the selection used here.

The complete study contains 1,216 episodes and 24,320 scheduled releases. Post-freeze confirmation passed. The independent retained-input audit verifies 864/864 current Full/PACES pairs and 864/864 current-source replays, including complete controls, states, initializations and residuals; separate selected-QP costate validation also passes. Previous/current outputs are allowed to differ and remain reported. In the six retained-input passes, current wall P95 is 6.20–7.46% lower than previous PACES; every paired start-cluster P95-difference interval is below zero. These replay passes use the same 24 starts, not six independent populations.

## Complete measured results

| Order | Budget (ms) | Previous PACES P95 (ms) | Current PACES P95 (ms) | Current / previous change | First commands at tick 1 |
|---|---:|---:|---:|---:|---:|
| Primary | 50 | 2.816525 | 2.552193 | -9.385% | 48/48 |
| Primary | 100 | 2.827043 | 2.605432 | -7.839% | 48/48 |
| Reverse | 50 | 2.750708 | 3.084921 | +12.150% | 48/48 |
| Reverse | 100 | 2.739051 | 3.063593 | +11.849% | 48/48 |

Across the four measured groups, current PACES installs the first command at the first 5-ms tick in 192/192 episodes, versus 146/192 for Full and 192/192 for previous PACES and fixed SQP.

Current four-second execution cost is 0.08135–0.08147% above fixed SQP. Using the exact `methods.paces.cost_vs_fixed` intervals drawn in the main figure, reverse/50 ms has a positive 95% interval [+0.00466%, +0.16154%]; the other three cross zero. The original paired-comparison helper uses a different deterministic bootstrap seed, so its separately retained intervals all cross zero. Both 1,000-draw estimators remain unchanged; the figure and this statement use the same cost-contrast field.

Both reverse-order P95 regressions remain in the published statistics. The exact rank-912/913 support of each 960-request group changes when one late-cycle request enters the first-request latency band. The two responsible requests are:

| Reverse group | Request | Primary → reverse wall time | Recorded generation-2 GC | Actual installation |
|---|---|---:|---:|---:|
| 50 ms | `new_18_nominal`, cycle 18 | 0.709402 → 21.695024 ms | 20.662740 ms | tick 721 → 725 |
| 100 ms | `new_01_gust`, cycle 15 | 0.783624 → 22.173346 ms | 0 recorded | tick 601 → 605 |

For each of these pairs, the complete input, complete output arrays and all recorded work signatures match bitwise: N=30, one proposal QP and one refinement SQP step. The 100-ms case records 1.040340 ms inside the controller/backend but 22.173346 ms overall, with matching thread CPU and no context switches. Its unaccounted outer CPU time is not yet attributed. A GC-observation blind spot is a hypothesis, not a confirmed explanation. No request is removed and no GC duration is subtracted from P95.

Across each measured group, current refinement uses 1,683 recorded exact-SQP iterations versus 2,304 previously, and 1,139 proposal solves versus 1,205. The native refinement IPM iteration trace was not recorded, so equal SQP counts alone are not treated as a complete work identity. See [order diagnostics](diagnosis/README.md) and the independent [refinement diagnosis](diagnosis/refinement_work_diagnosis.md).

## Reproduce

The sealed [selection](selection/selection.json), [protocol](protocol.md), [physical archive](data/), and [same-input audit](same_input/) are distinct from the rejected initial-grid study. Use the project Python environment. Read-only planning and seal verification need no new measurement:

```sh
make algorithm-confirmation-plan PYTHON=YOUR_PROJECT_PYTHON
make algorithm-confirmation-selection-check PYTHON=YOUR_PROJECT_PYTHON
```

Fresh measurements use the existing pinned acados/HPIPM AVX runtime. Keep the same outer reservation session across both stages, then restore its original masks. The resource scope is a current-user affinity reservation on a shared host, not hardware or whole-machine exclusivity. Supply fresh output/generated directories:

```sh
make algorithm-confirmation algorithm-confirmation-audit \
  NMPC_CPU=23 \
  ALGORITHM_CONFIRMATION_RESERVATION_JOURNAL=APPLIED_JOURNAL.jsonl \
  ALGORITHM_CONFIRMATION_OUT=rerun/algorithm_confirmation \
  ALGORITHM_CONFIRMATION_GENERATED=FRESH_GENERATED_DIRECTORY
```

Rebuild reports and figures from the committed archive without rerunning the optimizer:

```sh
make algorithm-confirmation-report PYTHON=YOUR_PROJECT_PYTHON
make algorithm-confirmation-figure PYTHON=YOUR_PROJECT_PYTHON
```

For a fresh campaign, override `ALGORITHM_CONFIRMATION_DATA` and `ALGORITHM_CONFIRMATION_IDENTITY` with its physical and audit directories. Report outputs must be fresh. The report retains all four measured order/budget groups, all four methods, confirmation outcomes, first-command events, native KKT results, violations and common four-second costs. It uses the unchanged 1,000-draw paired start-cluster estimator. `publication_ready` remains false until the separate 144-input, six-pass audit and selected-pi checks pass.

`make algorithm-confirmation-check PYTHON=YOUR_PROJECT_PYTHON HOP_SOURCE=HOP_CHECKOUT` runs the tests, verifies the seal, replays copied physical/audit archives, reconstructs the report, and compares it with the archived report. It leaves the committed measurements unchanged. Set `ALGORITHM_CONFIRMATION_REFERENCE_REPORT` if the verified report is stored elsewhere.

## Further engineering candidate

The separate [runtime-ownership preflight](engineering/lifetime_evidence/README.md) validates complete outputs before/after releasing construction-time formulation objects. It has no formal timing result and no native GN fallback coverage; it is not part of the admitted controller or paper claims.
