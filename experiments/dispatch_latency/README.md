# PACES first-command dispatch study

The isolated HPIPM runtime retest improves actual first-tick installation to
**185/192**, against **177/192** for the concurrently rerun GENERIC PACES and
**192/192** for fixed SQP. PACES retains the same decision as exhaustive search
while reducing its closed-loop P95 **29.01–31.52%**. The remaining fixed-SQP
latency and executed-cost gaps, seven missed first ticks, and uncertainty in
the incremental timing gain remain explicit.

## Frozen comparison

Freeze `5f5bd67` registers 149 numerical sources; the preceding 138 remain
unchanged. Full, PACES and fixed N=30 SQP share AVX HPIPM kernels. The prior arm
runs the complete frozen `refinement_latency` PACES with GENERIC HPIPM kernels.
The original `multirhs` certificate, optimization model, actuator constraints,
precision, iteration caps, cold-QP initialization, fallback and validation stay
fixed. Column-layout engineering candidates were not adopted. Shared-face
prototypes were excluded from this campaign and contribute none of its results.

Read [protocol.md](protocol.md) for the exact contract. The run contains 256
confirmation, 192 immediate and 768 measured-delay simulated episodes: **1,216
episodes and 24,320 scheduled requests**. It reuses eight original development
starts and 24 retained starts, nominal/gust disturbances, 50/100 ms budgets and
primary/reverse execution orders. These are previously observed cases, not new
holdouts. Timing uses shared soar CPU 23, one numerical thread and normal GC;
CPU affinity does not establish exclusive allocation.

All four arms have separate persistent processes and per-arm generated-code
directories. Each physical episode runs entirely inside its worker, with no
IPC between a physical release and motor installation. Complete request wall
time drives simulated occupancy and actual installation ticks. Offline
same-input requests separately record worker round-trip overhead; that overhead
is not presented as deployed closed-loop latency.

## Results

Every measured arm/order/budget group has **48/48 strict successes and 960/960
valid on-time deliveries**, with no ground contacts, physical exits or returned
raw/material/applied motor violations.

| Order / budget | Fixed SQP P95 (ms) | GENERIC PACES P95 (ms) | Full P95 (ms) | AVX PACES P95 (ms) | PACES cost change vs GENERIC / fixed (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Primary / 50 ms | 1.703 | 3.479 | 4.842 | 3.369 | -0.0089 / +0.0998 |
| Primary / 100 ms | 1.707 | 3.431 | 4.751 | 3.372 | -0.0229 / +0.0974 |
| Reverse / 50 ms | 1.735 | 3.386 | 4.810 | 3.376 | -0.0220 / +0.0864 |
| Reverse / 100 ms | 1.702 | 3.429 | 4.881 | 3.343 | -0.0115 / +0.0948 |

Relative to shared-runtime Full, PACES lowers complete four-second executed
cost **0.113–0.166%** as well as P95; all four paired start-cluster intervals
support each improvement. Relative to concurrently rerun GENERIC PACES,
closed-loop P95 improves **0.27–3.15%**, with two of four intervals below zero.
Incremental executed-cost changes are small; two of four intervals include
zero. Fixed SQP remains **1.641–1.667 ms faster** and PACES retains a
**0.086–0.100%** executed-cost excess; all four difference intervals support
these remaining gaps.

Actual first-tick installation is 185/192 for PACES, 177/192 for GENERIC PACES,
120/192 for Full and 192/192 for fixed SQP. Thus 50/100 ms delivery success does
not imply that every first motor command reaches the 5 ms tick. The longest
measured PACES request is 5.977 ms; Full reaches 23.180 ms, including a 20.565 ms
generation-2 GC pause, and installs at tick 5. No tail observation was removed.

Both PACES arms and Full reach the unchanged native KKT tolerance on all
3,840 measured requests per arm. Fixed SQP converges on 3,704/3,840; its 136
usable unconverged returns are retained separately from physical success.
Independent confirmation passes the complete condition in 1/4 groups against
GENERIC PACES and 0/4 against fixed SQP. Both joint conditions fail; the
implementation was not reselected.

## Same-input correctness and tail uncertainty

Six balanced passes reuse 144 archived observations, comprising 96 distinct
numerical inputs from 24 starts. **864/864 new Full/PACES pairs and 864/864
source replays agree bitwise** in horizon, objective and complete motor/state
outputs; all 4,860 excluded-candidate checks pass. Every arm retains its own
output identity across timing passes. Candidate QPs fall from **1,008 to 198
per pass (80.36%)**, while both search arms perform 492 refinement QPs. The
native kernel change does not reduce these counts further.

GENERIC/AVX PACES outputs match bitwise in **0/864** comparisons. All horizons
agree, original acceptance rules pass, and no native KKT convergence is lost.
Maximum absolute differences are 2.274e-13 in returned objective, 1.581e-13 N
in the complete motor queue and 4.510e-14 in state entries. These are retained
roundoff differences, not relabelled exact matches.

The six same-input P95 estimates improve **1.62–3.75%** against GENERIC PACES,
but only **one of six** incremental intervals excludes zero. Earlier
engineering passes showed **four of eight** P95 regressions; those results
remain in the [engineering diagnosis](engineering/soar_diagnosis.md).
Consequently this retest does not establish elimination of P95 regression.
Against Full, all six P95 reductions of **25.29–27.37%** have favorable
intervals. Repeated passes do not add independent starts, and the intervals
describe input heterogeneity rather than future workstation scheduling.

The [formal diagnosis](engineering/formal_diagnosis.md) accounts for all 192
new/previous physical pairs: 176 have the same actual installation schedule;
16 differ only at their first installation. Equal-schedule cross-runtime
trajectories are not bitwise equal, although their maximum absolute complete
cost difference is 2.843e-13. This observed accounting is not a fixed-queue
latency intervention.

[Publication metrics and source hashes](data/publication_metrics.json) ·
[same-input audit](data/same_input/summary.json) ·
[confirmation](data/confirmation/confirmation.json) ·
[closed-loop figure](../../presentation/supplementary/dispatch_latency.pdf) ·
[same-input figure](../../presentation/supplementary/dispatch_latency_same_input.pdf)

## Reproduction

Use Linux x86-64 with AVX support, Python 3.13, Git and the compiler/build
dependencies described by the [fixed-NMPC setup](../fixed_nmpc/README.md).
Run from the repository root; choose an available CPU instead of assuming
CPU 23 exists locally. The builders install pinned dependencies and create
isolated GENERIC/AVX SDKs before any measurement.

```sh
make fixed-nmpc-bootstrap PYTHON=python3.13
make dispatch-latency-bootstrap
make dispatch-latency NMPC_CPU=23 DISPATCH_LATENCY_OUT=rerun/dispatch_latency
make dispatch-latency-check DISPATCH_LATENCY_DATA=rerun/dispatch_latency
```

Use fresh output/audit directories on each run. Override `NMPC_ENV`,
`HOP_SOURCE`, `DISPATCH_LATENCY_RUNTIME`, `DISPATCH_LATENCY_GENERATED`,
`DISPATCH_LATENCY_OUT`, `DISPATCH_LATENCY_DATA` and `DISPATCH_LATENCY_AUDIT`
as needed. Runtime activation selects `worker_runtimes.json`; the runner
verifies loaded library paths and hashes, automatically isolating the prior
arm. Never load both native targets into one process.

The run freezes all runtime/source/configuration manifests, executes all
physical groups and the six-pass audit, and writes fresh metrics. The check
target runs native/framework tests, independently replays every physical
episode and same-input row, and regenerates reports without solving.
The archived campaign passed **43 native/framework tests and seven figure
tests**. All 1,216 physical replays have zero state discrepancy, and independent
regeneration reproduces **72 CSV/TeX artifacts plus the publication JSON
byte for byte**. Reproduction checks correctness and the accounting of
measured latency; a different host need not reproduce the same timing values.
