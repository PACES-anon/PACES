# Strong prefix certificates for the original orbital ATCS task

This campaign keeps the [original public-parameter reconstruction](../atcs_orbital/README.md) unchanged. The initial state, target trajectory, 11.7 s sample period, moving cone, actuator/disturbance bounds, feedback gain, ATCS terminal/decrease rule and strict success metric are identical. Twelve previously used disturbance streams and twelve new streams are frozen in [inputs/design.json](inputs/design.json). The new streams change disturbances, not the initial state or task geometry.

## What changes

The earlier coordinate-envelope bound was too loose: the first solution has horizon 8, yet the screened search still solved 32 candidates. The new search solves a free-endpoint prefix LP with the same dynamics, intermediate cones and tightened input boxes. An explicitly checked dual witness gives a lower bound for every longer horizon. After finding a candidate at horizon `h`, the search may probe `ceil(1.5*h)` (at most three prefix queries per request). A failed or unusable certificate falls back to candidate enumeration; it does not assert infeasibility.

The prefix includes state **and input** costs. Its bound is combined by a maximum with the coordinate-envelope-plus-effort bound, never by adding input effort twice. [Derivation and numerical limitations](prefix_bounds.md)

Both updated searches share a direct interface to the same HiGHS 1.12.0 engine bundled in SciPy 1.17.1, with the same matrices, row/column ordering, tolerances and a cleared solver state on every call. Fixed sparse structures are cached; no solution, basis or answer-dependent certificate is reused across requests. The winning horizon is solved once more through the original implementation to recover its canonical full control queue. All auxiliary solves, dual checks and this recovery are inside the measured planning time. Startup and warmup are reported separately. An empty command queue at simulation start remains part of the deadline experiment.

## Controlled comparisons

| Internal identifier | Display name | Candidate search | LP interface |
| --- | --- | --- | --- |
| `legacy_atcs` | ATCS | Original time-cost stopping | Original SciPy path |
| `legacy_screen` | ATCS + envelope bounds | Earlier PACES bounds | Original SciPy path |
| `atcs` | Native ATCS | Original time-cost stopping | Direct interface, canonical recovery |
| `screen` | PACES + prefix LP | Envelope bounds plus strong prefix certificate | Same direct interface and canonical recovery |

The comparison between Native ATCS and PACES + prefix LP isolates screening on a shared backend. Comparing the original and native ATCS isolates interface changes (with canonical recovery explicitly included). Comparing the earlier screen and the new screen measures the complete implementation change; it is not labelled a pure certificate ablation.

The campaign contains 96 immediate-delivery runs (24 streams × four methods) and 384 measured-delay runs (24 streams × four methods × two budgets × two orders). A separate 192-run validation applies the same repaired executor to native ATCS and PACES. The second order exactly reverses the first. It is a timing repeat, not another independent set of initial conditions. Frozen histories, whole-queue audit and exact state replay follow the original protocol. Every submitted input—including late and failed requests—is audited against the original ATCS and exhaustive oracle. Solve counts are separated into candidate, auxiliary certificate and canonical-recovery LPs.

## Measured results and component ablation

On identical immediate-delivery trajectories, native ATCS and PACES have original-set P95 **252.20 → 13.82 ms** and additional-set P95 **252.16 → 13.69 ms**. Both complete 24/24 maneuvers; strict success is 10/12 on the original streams and 12/12 on the additional streams. The same two terminal-cone failures remain under both searches. For the original set, candidate solves fall from 2,005 to 313; adding 123 auxiliary and 121 canonical solves gives **2,126 → 557 total LPs**. These totals count all 121 original-set planning requests, including the shared initial query repeated once per episode.

To isolate the **new prefix certificate**, `prefix_ablation.py` also runs the previous envelope search on the same native backend and canonical recovery path. It deduplicates the synchronous archive into 218 distinct state/preview/history inputs, then measures all three arms in both orders (1,308 requests):

| Same-input native backend | Candidate / auxiliary / recovery LPs per order | P95 primary / reverse (ms) | P50 primary / reverse (ms) |
| --- | ---: | ---: | ---: |
| ATCS | 3,069 / 0 / 218 | 206.61 / 204.99 | 12.74 / 12.31 |
| Envelope screening | 1,811 / 0 / 218 | 176.00 / 176.71 | 5.01 / 4.25 |
| Prefix LP screening | 518 / 223 / 218 | 17.13 / 14.54 | 6.65 / 5.26 |

The new prefix lowers P95 by **90.3% / 91.8%** relative to the native envelope search, with 71.4% fewer candidate solves and 52.7% fewer total LPs. Its auxiliary work **increases median latency** on easy inputs. Every horizon, objective and full control/state/terminal-generator array agrees exactly on this same-host ablation. Its percentile population differs from the episode-weighted synchronous table: the shared initial query appears once. [Raw records and summaries](data/prefix_ablation)

## Delayed execution and its separate repair

The original 384-run campaign achieves 100% PACES delivery and maneuver completion, but **zero strict success**: the executor adds delay feedback to a freshly delivered, already saturated nominal command. The report reconstructs every requested and applied command and exports 272 pre-limit violating segments across all orders/budgets/cohorts. Physical clipping still produces zero applied-input violations. These failures remain archived in `data/measured`; they are not replaced by the improved results. [Cause and fixed-delay ablation](dispatch_policy.md) · [Measured violation diagnosis](data/raw_input_diagnosis.csv)

`dispatch_run.py` changes only the shared executor: apply a fresh queue's nominal first command directly and keep the old queue's original feedback during computation. Both searches retain the same LPs, constraints, success threshold and actual latency timer. On the same 24 streams, the 192-run validation gives:

| Set / deadline | Native ATCS → PACES P95 (ms), primary | Effective delivery | Strict success | PACES raw-input violations |
| --- | ---: | ---: | ---: | ---: |
| Original / 50 ms | 351.0 → 13.9 | 0% → 100% | 0/12 → 10/12 | 0 |
| Original / 100 ms | 351.0 → 13.9 | 0% → 100% | 0/12 → 10/12 | 0 |
| Additional / 50 ms | 350.2 → 13.9 | 0% → 100% | 0/12 → 12/12 | 0 |
| Additional / 100 ms | 350.9 → 13.9 | 0% → 100% | 0/12 → 12/12 | 0 |

Delivery, success and violation counts agree in reverse order. Both cohorts share **one** initial state. All 24 streams had been observed before this execution validation, so this is not independent holdout evidence for the executor repair. ATCS receives no timely plan, then reaches the preview resource limit; its later feedback inputs differ from PACES. Consequently closed-loop all-request P95 is not a paired same-input timing statistic; use the synchronous and component studies for that claim. The dispatch repair is not a PACES certificate and proves no delayed recursive feasibility. Two original terminal-cone failures remain under the unchanged strict metric.

## Verification and timing scope

The full audit covers **4,574 submitted records / 756 distinct inputs**, including the old archive, all new immediate/delayed runs and repaired dispatch. All five searches agree on horizons, ATCS branch, objectives and complete three-axis acceleration queues; 732 distinct inputs are feasible and 24 share the resource-limit status. Maximum cross-platform control discrepancy is `1.04e-13` normalized (`2.08e-15 m/s²`); the objective discrepancy is `7.82e-14`. The exhaustive oracle, terminal membership, tightened cone/input constraints and recomputed objective are checked independently. [Audit](data/audit/audit_summary.json)

All **672 physical episodes** replay exactly on the measurement host, with unchanged source/input hashes. The raw records retain actual planning delays. Measurements run serially on `soar`, CPU 23, with one BLAS/HiGHS thread. No renewed exclusive allocation is evidenced, so protocols say **pinned/unverified**, not enforced exclusive. CPU/sibling activity is recorded, including non-idle sibling activity in the component study. Template construction and one common warmup are outside request latency and separately logged; deadline episodes start with an empty queue and warmed solvers. The preliminary immediate run overlapping source transfer was excluded before reporting, then the full immediate campaign was repeated after transfer completed without changing numerical source. Floating-point guards are not formal interval certificates, and these reconstructed simulation results do not establish hardware or general SOTA dominance.

## Reproduce

Use the repository's pinned Python dependencies, including SciPy 1.17.1. The native adapter checks the bundled HiGHS version and fails explicitly on a different engine.

```sh
make orbital-prefix-check PYTHON=python3.13
make orbital-prefix PYTHON=python3.13 ORBITAL_PREFIX_OUT=rerun/orbital_prefix
```

On Linux add `ORBITAL_PREFIX_CPU=23` to pin the campaign. An allocation record may be supplied through `ORBITAL_PREFIX_ALLOCATION`; absent such evidence, output is labelled pinned/unverified, not enforced exclusive. Timing must run serially. Replay checks recorded delays and does not substitute for fresh timing. Use an empty output directory for measurement.

The reproduction target runs the four-arm synchronous/delayed study, the shared-dispatch validation and the same-input native-envelope ablation in sequence, then verifies traces, all candidate outputs and regenerated tables. `prefix_ablation.py --action verify` rebuilds its summary from recorded results; the separate exhaustive audit recomputes optimization solutions. The fixed-15-ms diagnostic (`dispatch_ablation.py`) is explicitly injected-delay development analysis, not a runtime measurement.
