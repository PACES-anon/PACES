# AGX Orin proposal-only follow-up

The preceding [combined-kernel experiment](../agx_hotspot_20261122/README.md) reduced aggregate P95 slightly, but increased cycle-19 latency. Its request-local interval wrapper added about 106 microseconds to model binding on every request. The scalar floor function was unchanged. This follow-up retains the original paired interval verifier, binding and output ownership, and replaces only the free-proposal C library/function with the already checked batched-adjoint implementation.

All seven horizons (30, 35, 40, 45, 50, 55, 60), candidate QPs, SQP seeds and stopping criteria, constraints, strict outward verification, complete command checks, GC policy and timing boundaries are unchanged. Proposal values are never certificates: every exclusion still needs the original strict verifier on the current model. The installer asserts that verifier and solver ownership are unchanged; no state-dependent bound is reused between requests.

The [registered protocol](PROTOCOL.md) preserves the previous 761 numerical sources and all earlier raw evidence. Full, original PACES, proposal-only PACES and fixed N=30 SQP use eight Williams-balanced passes through the same 144 frozen records. This yields 1,152 four-arm groups and 4,608 complete returns, with 384 first requests and 768 independently restored-history requests per arm. The nine-record smoke run is separate. This is a follow-up on reused inputs after observing the earlier binding overhead, not a new generalization cohort.

## Measured result

Full, original PACES and proposal-only PACES match bitwise in horizon, objective and complete raw/recovered commands in all 1,152 groups. All unchanged strict certificate, canonical-seed, residual and complete-queue checks pass. The board verifies the campaign twice; independent verification on the Mac also passes. The full transfer archive and all 35 evidence files pass SHA-256. [Raw evidence](raw/formal/results), [complete report](data/proposal_only_20261122/report.json), [component and binding analysis](analysis/results.md).

| Request | Method | P50 (ms) | P95 (ms) | Valid complete return within 5 ms |
|---|---|---:|---:|---:|
| First | Full | 26.943 | 29.232 | 0/384 |
| First | Original PACES | 15.117 | 15.984 | 0/384 |
| First | Proposal-only PACES | 14.901 | 15.795 | 0/384 |
| First | Fixed N=30 SQP | 7.221 | 8.553 | 0/384 |
| History restored | Full | 15.102 | 16.189 | 0/768 |
| History restored | Original PACES | 5.070 | 6.681 | 384/768 |
| History restored | Proposal-only PACES | 5.059 | 6.582 | 384/768 |
| History restored | Fixed N=30 SQP | 3.030 | 3.330 | 768/768 |

Relative to the **concurrent original PACES**, the first-request P95 difference is -0.188912 ms (95% paired start-cluster interval [-0.306878, -0.144536]); restored-history P95 differs by -0.098655 ms ([-0.133373, -0.068130]). These are modest reductions, approximately 1.18% and 1.48%. Five-ms attainment is unchanged. The remaining P95 gaps to fixed SQP are 7.242 ms first and 3.252 ms restored; this trial does not establish parity with fixed SQP.

Cycle 7 P95 improves by 0.105579 ms (interval for new minus original [-0.171313, -0.074551]). Cycle 19 differs by +0.007229 ms ([-0.032444, +0.032681]); the interval includes zero and does not establish equivalence. The earlier combined variant's resolved approximately 55-microsecond cycle-19 regression is no longer observed. Same-input model-binding means differ by only +0.162 microseconds first and +0.223 microseconds restored, both with intervals including zero, compared with the combined trial's approximately 106-microsecond penalty. Timing cohorts and acquisition variants remain separate.

Fixed SQP retains different first decisions (30 versus 40 stages) and a mean uniformly repriced feasible rollout score 2.568% higher than Full/PACES. Later scores agree within 6.395e-14, while complete motor commands differ by up to 4.5474e-7. Complete unequal-length queues and unmatched suffixes are retained in the report; fixed SQP is not labeled numerically identical. These predicted scores are not executed task costs.

No in-timer GC collection occurred in this finite acquisition. CPU temperature endpoints were 43.718 and 44.000 C; exposed cgroup throttling counters remained zero. These endpoint observations do not establish exclusive scheduling or a hard deadline. The existing MODE_50W, schedutil governor, 1.4976-GHz cap, CPU-4 affinity and single-thread numerical libraries were retained.

## Reproduction

Use the existing isolated Python 3.12.15 native environment from the [board experiment](../onboard_three_arm/README.md). The [acquisition script](deployment/run_stage.sh) keeps CPU 4, one numerical-library thread, the existing 50-W mode and frequency policy, and records hardware endpoints and independent verification.

The [manifest](deployment/source-manifest.json) binds 766 files, including all 761 preceding sources unchanged. The [local installation check](deployment/local-installation-probe.json) verifies owner/function identity only; it is not a controller or latency experiment. The existing [AGX native preflight](../agx_hotspot_20261122/deployment/native-probe.json) covers the identical C translation. Actual controller integration is checked separately by the nine-input smoke and the full replay below. Use new result/build directories for every acquisition:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B -m unittest experiments.agx_proposal_only_20261122.test_replay
python -B -m experiments.agx_proposal_only_20261122.replay manifest

taskset -c 4 python -B -m experiments.agx_proposal_only_20261122.replay measure \
  --variant proposal_only --smoke --runtimes "$RUNTIME/worker_runtimes.json" \
  --hop "$RUNTIME/hop" --generated "$RUN/smoke-generated" --out "$RUN/smoke"

taskset -c 4 python -B -m experiments.agx_proposal_only_20261122.replay measure \
  --variant proposal_only --runtimes "$RUNTIME/worker_runtimes.json" \
  --hop "$RUNTIME/hop" --generated "$RUN/formal-generated" --out "$RUN/formal"

python -B -m experiments.agx_proposal_only_20261122.replay verify --out "$RUN/formal"
python -B -m experiments.agx_proposal_only_20261122.report \
  --source "$RUN/formal" --out "$RUN/report"
```

`RUNTIME` denotes the installed environment; `RUN` is a fresh task-owned result directory. Offline reports use 2,000 paired bootstrap draws over the 24 original start IDs, keeping disturbances, cycles and all repetitions paired. Complete arrays and unequal fixed-SQP suffixes are retained. Do not interpret a prediction score as executed cost or add marginal component P95 values.

All online search, certification, candidate solves, SQP, recovery and complete queue checks are timed. Native setup, reset/history restoration, RPC, independent audit and the original post-reply cleanup retain their original boundaries. First requests follow native initialization; they are not process cold boots. History-restored replay is not an uninterrupted closed loop. The 5-ms metric is a valid full planning return, not actuator publication. The replay issues no physical commands, and the AGX remains powered on.
