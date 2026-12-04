# Verified numerical certificates

This implementation connects the mathematical certificate to the actual
floating-point horizon search. It is separate from the historical empirical
guard implementation and does not relabel its measurements as rigorous
floating-point certification.

## Measured result

The complete shared-soar CPU-23 audit passes all 15 checks: **864/864** verified
Full/PACES pairs preserve the horizon, original objectives and complete motor
queues bitwise, and match the historical full-scan outputs. All **4,428**
exclusions pass exhaustive-score checks. Every return meets the native solver
convergence criteria and its complete nonlinear queue independently replays.

| Method | Candidate QPs per 144 requests | Median latency across six passes (ms) | P95 across six passes (ms) |
| --- | ---: | ---: | ---: |
| Full, original score | 1,008 | 3.430–3.546 | 5.273–6.560 |
| PACES, empirical guards | 198 | 1.755–1.828 | 3.722–4.576 |
| Full, verified score | 1,008 | 4.742–4.939 | 6.546–8.029 |
| PACES, verified bounds | 270 | 3.880–3.918 | 8.361–10.440 |

Verified screening removes **73.21%** of candidate solves and lowers median
latency relative to verified Full, but raises paired P95 by **23.33–40.36%**.
Its certificate component has P95 4.519–5.853 ms; component quantiles are not
additive. All 864 requests per method complete
within both 50 and 100 ms. These retained-input measurements do not establish
5-ms first-command installation or new physical closed-loop success.

The strict implementation is an explicitly selectable audited mode; the
historical faster controller remains intact. This result establishes the
numerical interface and exposes its tail-cost bottleneck. It is not promoted
as a latency improvement over the empirical-guard controller.

Because the host was shared, this audit does not isolate the contribution of
resource contention to the P95 increase. Repeat the frozen protocol on idle,
dedicated soar before attributing the full increase to certificate computation;
retain and report both resource conditions.

[Raw archive and checks](data/) · [Summary](data/summary.json) ·
[Six-pass figure](../../presentation/supplementary/numerical_certification/numerical_certification.pdf)

## Numerical contract

`interval_bounds.prepare(generated)` compiles the native evaluator offline.
Its `lower(model, witness)` encloses the exact Lagrangian dual value on the
original motor box. Its `upper(model, controls)` checks every input and encloses
the exact affine-rollout objective of that binary64 control sequence. The
lower endpoint of this **trajectory-cost** interval is not a lower bound on the
optimal value. Only the separately evaluated dual lower endpoint is used to
exclude an unresolved candidate.

The represented problem is the exact real affine QP defined by the stored
binary64 matrices and vectors. Positive diagonal weights, input boxes and no
additional state/arrival constraints are required. Nonlinear model error and
physical uncertainty are outside this certification scope. Each native call
checks round-to-nearest and gradual underflow. Compilation disables fast math
and floating-point contraction; overflow or unsupported arithmetic supplies no
certificate.

Both verified Full and PACES rank candidates by their certified feasible-cost
upper endpoint and earliest horizon. This explicitly replaces historical
floating-point ranking arithmetic, while preserving the mathematical weights,
constraints, candidate grid and solver tolerances. Original objectives remain
in each trace. Strict separation is required for pruning; ties remain visited.
Canonical QPs use the same cold initialization. Nonlinear refinement retains
the original seeds, stopping rules and recovery, so the numerical-reference
preservation theorem applies conditionally on resolved candidate calls.

At most one free-witness and one shared-face proposal are constructed per
request. For H horizons, at most 2H+1 lower checks and H upper checks are allowed.
Every auxiliary operation is timed. Invalid lower bounds retain candidates;
budget exhaustion enumerates remaining candidates; failure to verify a
candidate's feasible upper score returns unresolved, never infeasible. See the
[complete assumptions and proofs](../../docs/numerical_certificate_theory.md)
and the [declared protocol](protocol.md).

## Reproduce

Run the arithmetic, search and report tests without acados:

```sh
make certification-test PYTHON=YOUR_PROJECT_PYTHON
```

Tests use an independent exact-rational oracle for interval endpoints, including
cancellation, active input faces, subnormals, one-ulp input violations, invalid
arithmetic and changes of rounding mode. Search tests cover exact ties, hostile
unverified bounds, whole-queue identity, failed witnesses and exhausted budgets.

Fresh four-arm native measurements use the existing pinned acados/HPIPM AVX
runtime. Set the runtime JSON to the file produced by the repository's
`shared-face-bootstrap` workflow. Compilation and dimension-only solver setup
occur before the measured requests. Use a fresh output directory:

```sh
make certification NMPC_CPU=23 \
  CERTIFICATION_RUNTIMES=/path/to/worker_runtimes.json \
  CERTIFICATION_OUT=rerun/numerical_certification \
  CERTIFICATION_GENERATED=/path/to/fresh/generated
```

The default protocol restores all 144 retained observations for six balanced
passes. It checks the complete causal input, horizon, physical and local
objectives, every motor command, states, residuals and refinement seed. Every
excluded horizon is additionally checked against the exhaustive verified
reference's score. Measurements include interval validation, witness generation,
fallback, SQP and complete nonlinear queue validation. IPC and serialization are
recorded separately from the complete planner-request time. Normal GC and all
latency tails are retained.

Reconstruct reports and figures from an existing raw archive:

```sh
make certification-report PYTHON=YOUR_PROJECT_PYTHON \
  CERTIFICATION_DATA=experiments/numerical_certification/data
make certification-figure PYTHON=YOUR_PROJECT_PYTHON \
  CERTIFICATION_DATA=experiments/numerical_certification/data
make certification-audit PYTHON=YOUR_PROJECT_PYTHON \
  CERTIFICATION_DATA=experiments/numerical_certification/data \
  CERTIFICATION_AUDIT=rerun/numerical_certification_work.json
```

The independent archive audit checks every recorded work budget, candidate
partition, strict exclusion and nested timing interval. Its published
[report](validation/work.json) covers 1,728 verified-mode requests with zero
failures. It does not replace the exact-rational arithmetic tests or rerun a
native optimizer.

The 50/100-ms counts in this audit describe offline request completion. They do
not constitute new delayed closed-loop success rates or a hardware deadline
guarantee. The historical first-tick and reverse-order tail results remain in
the [physical confirmation study](../algorithm_confirmation/README.md).
