# AGX Orin certification-kernel retest

This engineering follow-up localizes the PACES overhead on the completed AGX three-arm replay, then tests a kernel-only optimization on the same 144 frozen records. The [original attribution](analysis/README.md) reconstructs the actual P95 gap without summing component percentiles. Raw historical acquisitions remain unchanged.

The candidate retains the full seven-horizon domain (30 through 60, step 5), canonical candidate QPs, SQP initialization/precision, constraints, strict outward verification, exact/Gauss–Newton fallback, complete motor-queue checks and the original timer. It uses four-coordinate interval evaluation, the existing specialized batched-adjoint proposal kernel and an acyclic request-local output buffer. Proposals are not certificates; no model-dependent bound is carried across requests. Ordinary GC and the existing AGX power/frequency policy remain unchanged.

The [predeclared protocol](PROTOCOL.md) uses four persistent arms: Full, original PACES, optimized PACES and fixed N=30 SQP. Eight Williams-balanced passes yield 1,152 matched groups and 4,608 returns: 384 first and 768 history-restored requests per arm. The earlier six-pass observations and nine-input smoke checks are separate. These reused inputs support an engineering comparison, not independent generalization.

## Completed combined-kernel result

All 1,152 Full/original-PACES/optimized comparisons match bitwise in horizon, objective and complete raw/recovered commands. All unchanged strict certificate, seed, residual and queue checks pass. Independent verification passes on the AGX and Mac; all 37 transferred evidence files pass SHA-256. [Raw acquisition](raw/formal/results), [report](data/proposal_20261122/report.json), [detailed attribution](analysis/combined_kernel_results.md).

| Request | Method | P50 (ms) | P95 (ms) | Valid complete return within 5 ms |
|---|---|---:|---:|---:|
| First | Full | 26.966 | 29.335 | 0/384 |
| First | Original PACES | 15.116 | 16.087 | 0/384 |
| First | Combined-kernel PACES | 14.979 | 16.010 | 0/384 |
| First | Fixed N=30 SQP | 7.226 | 8.581 | 0/384 |
| History restored | Full | 15.088 | 16.175 | 0/768 |
| History restored | Original PACES | 5.095 | 6.676 | 384/768 |
| History restored | Combined-kernel PACES | 5.093 | 6.646 | 384/768 |
| History restored | Fixed N=30 SQP | 3.033 | 3.330 | 768/768 |

The optimized-minus-original P95 differences are -0.0775 ms for first requests (95% paired start-cluster interval [-0.2933, -0.0592]) and -0.0297 ms for restored history ([-0.0529, -0.0112]). These small aggregate improvements do not improve the 5-ms rate. The cycle-19 subgroup regresses by 0.0548 ms in P95 ([0.0316, 0.0838]); it receives no proposal-generation benefit. Every request pays about 0.106 ms of additional interval-model binding, offsetting much of the faster proposal work. The scalar floor function itself was not changed.

This combined variant is retained as a measured engineering trial. A separate [proposal-only follow-up](../agx_proposal_only_20261122/README.md) keeps the original interval verifier/binding and only changes the proposal kernel. Neither its timings nor this run are pooled with the historical three-arm acquisition. No in-timer GC collection occurred in this finite run; it does not establish a hard deadline or exclude future interpreter pauses.

## Reproduction

Use the existing isolated Python 3.12.15 and native runtime described in the [board setup](../onboard_three_arm/README.md). The [source manifest](deployment/source-manifest.json) binds 761 files, retaining all 742 historical numerical files unchanged. The native endpoint/proposal/buffer preflight is archived in [native-probe.json](deployment/native-probe.json); [its invocation record](deployment/native-probe-invocation.json) distinguishes the actual CPU-4 command from a legacy helper description.

After activating the runtime, keep one BLAS/OpenMP/MKL thread and CPU 4 affinity. Use fresh output and generated directories for every run:

```sh
python -B -m experiments.agx_hotspot_20261122.replay manifest
python -B -m unittest experiments.agx_hotspot_20261122.test_replay

taskset -c 4 python -B -m experiments.agx_hotspot_20261122.native_probe \
  --generated "$RUN/probe-generated" --out "$RUN/native-probe.json"

taskset -c 4 python -B -m experiments.agx_hotspot_20261122.replay measure \
  --variant proposal --smoke --runtimes "$RUNTIME/worker_runtimes.json" \
  --hop "$RUNTIME/hop" --generated "$RUN/smoke-generated" --out "$RUN/smoke"

taskset -c 4 python -B -m experiments.agx_hotspot_20261122.replay measure \
  --variant proposal --runtimes "$RUNTIME/worker_runtimes.json" \
  --hop "$RUNTIME/hop" --generated "$RUN/formal-generated" --out "$RUN/formal"

python -B -m experiments.agx_hotspot_20261122.replay verify --out "$RUN/formal"

python -B -m experiments.agx_hotspot_20261122.report \
  --source "$RUN/formal" --out "$RUN/report"
```

`RUNTIME` and `RUN` denote the installed runtime and a fresh task-owned result directory. The [acquisition script](deployment/run_stage.sh) records hardware endpoints, exit status and an independent re-verification. No physical commands are issued. The board stays powered on.

## Timing and numerical scope

All online search, certification, candidate solves, SQP, recovery and complete queue validation remain timed. Native setup, reset/history restoration, RPC, independent post-return audit and the identical original post-reply cleanup retain their original outside-timer boundary. First requests are not process cold boots; restored-history inputs are not an uninterrupted closed loop. The 5-ms statistic measures complete planning returns, not actuator publication.

Full/original PACES/optimized must match bitwise in horizon, objective and complete raw/recovered motor commands on every input, with the original trace/seed/residual/queue checks also passing. Fixed N=30 differences are retained separately, including unequal queue lengths and all unmatched suffixes. Raw fixed and variable-horizon objective fields have different meanings; uniform repricing is only an offline descriptive calculation.
