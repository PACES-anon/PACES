# AGX Orin ARM upper certificate follow-up

This completed experiment preserves exact Full/PACES decisions and modestly lowers request P95. Only the `arm_cert_paces` arm combines the preceding proposal optimization with a new ARM upper certificate implementation: two independent state lanes and stack workspace. Lower, floor and original model binding remain unchanged. Full, original PACES and fixed N=30 SQP retain their original implementation and common runtime settings.

All seven candidate horizons, constraints, canonical candidate solves, SQP initialization and stopping rules, acceptance checks, strict outward certificates, complete output comparisons, and inherited timing boundaries remain fixed. The [registered protocol](PROTOCOL.md) and [775-file manifest](deployment/source-manifest.json) preserve all 766 predecessor sources unchanged. Offline reports, this README and ordinary `analysis/` are excluded from that frozen numerical closure. Earlier acquisitions and raw data are retained separately.

## Measured result

Eight Williams-balanced passes through 144 frozen records yield 1,152 four-arm groups and 4,608 complete returns. Full/original PACES, Full/new PACES and original/new PACES each match bitwise in horizon, objectives and complete numeric decision arrays in **1,152/1,152 groups**. All unchanged strict certificate, seed, residual and full-queue checks pass. The board's audit and separate re-verification pass; [independent Mac verification](deployment/local-reverify.log) also passes. The complete transfer and 69 retrieved evidence files pass their SHA-256 checks.

| Request | Method | P50 (ms) | P95 (ms) | Valid complete return within 5 ms |
|---|---|---:|---:|---:|
| First | Full | 27.064 | 29.315 | 0/384 |
| First | Original PACES | 15.127 | 16.114 | 0/384 |
| First | Proposal + ARM upper PACES | 14.897 | 15.785 | 0/384 |
| First | Fixed N=30 SQP | 7.224 | 8.566 | 0/384 |
| History restored | Full | 15.102 | 16.270 | 0/768 |
| History restored | Original PACES | 5.112 | 6.690 | 384/768 |
| History restored | Proposal + ARM upper PACES | 5.042 | 6.568 | 384/768 |
| History restored | Fixed N=30 SQP | 3.039 | 3.350 | 768/768 |

Relative to concurrent original PACES, first-request P95 changes by **-0.328765 ms** (2.040%; 95% paired start-cluster interval [-0.375221, -0.229505] ms); restored-history P95 changes by **-0.122615 ms** (1.833%; [-0.148898, -0.094037] ms). Five-ms attainment is unchanged. New PACES still exceeds fixed-SQP P95 by **7.219 ms first and 3.218 ms restored**; this does not establish parity with fixed SQP.

Cycle 7 P95 changes by -0.099631 ms ([-0.153200, -0.080516]); cycle 19 changes by -0.037480 ms ([-0.068472, +0.004748]). The latter interval includes zero and establishes neither strict improvement nor equivalence. Cycle 7 has 0/384 valid returns within 5 ms and cycle 19 has 384/384 for both PACES arms.

The actual upper-validation clock improves from **321.250 to 260.536 us first** (18.899%, paired mean difference interval [-66.895, -57.053] us), and from **258.299 to 205.851 us restored** (20.305%, [-53.207, -51.761] us). These correspond to approximately 1.23x/1.25x ratios of means, not the roughly 2.4x dense native-call microbenchmark ratio. The larger first-request clock saving is in the included proposal implementation: witness generation saves 244.392 us first and 64.257 us at cycle 7. No proposal runs at cycle 19. Binding increases by a small 3.262/3.529 us first/restored, and total floor time increases by 9.105/9.979 us, partially offsetting savings; these unchanged-path timing increases are retained in the report.

**Attribution:** the new arm contains proposal and ARM upper changes together. There is no concurrent proposal-only arm. Overall request differences are combined implementation effects; witness/bootstrap and upper clocks are reported separately, with dual/floor as unchanged-path diagnostics. Neither separate-acquisition subtraction nor native microbenchmarks isolate the ARM change's complete-request benefit. Marginal component P95 values are not additive.

Fixed SQP selects 30 stages versus Full/PACES's 40 on every first request; its mean uniformly repriced predicted score is 2.568% higher. Complete unequal-length motor queues, their ten-stage suffixes and common-prefix differences are retained. All restored horizons are 30, but fixed/Full scores differ by up to 6.395e-14 and recovered motor queues by up to 4.5474e-7. Fixed SQP is not labeled numerically identical; these predicted scores are not executed task costs.

[Full analysis](analysis/results.md) · [accepted report](data/arm_cert_20261122/report.json) · [all request clocks](data/arm_cert_20261122/request_components.csv) · [binding diagnostics](data/arm_cert_20261122/binding_report.json) · [raw evidence](raw/formal/results)

## Qualification and recorded environment

The separate [native endpoint preflight](raw/formal/results/kernel-preflight.json) passes 84 synthetic cases and shadows 634 actual calls from all 144 inputs (144 floor, 344 lower, 146 upper). Status and both interval endpoints agree byte for byte; all 146 upper calls satisfy the optimized path's admission predicate. Preflight is hash-bound into both smoke and formal registration. Formal requests have no additional branch counters: these are diagnostic shadow counts, not in-timer path counts. The nine-record smoke is separate from formal timing.

The acquisition retains the AGX Orin Developer Kit 64 GB's existing isolated CPython 3.12.15 runtime, CPU-4 affinity, one BLAS/OpenMP/MKL thread, normal enabled GC, pinned solver libraries, MODE_50W and `schedutil` policy with a 1.4976-GHz cap. CPU temperatures at the two endpoints are 43.656/44.312 C; exposed cgroup throttling counters stay zero. No in-timer GC collection occurs. Desktop/system services remain active, and unavailable counters remain explicit read errors. These observations do not imply an exclusive core or fixed frequency; the cap is not a fixed clock. Hardware and source records accompany the raw data.

The records cover 24 original starts, nominal/gust conditions and cycles 0/7/19, with 120 distinct complete-input hashes. The report uses 2,000 paired bootstrap draws of the 24 starts, retaining all conditions, relevant cycles, eight passes and paired methods within each selected cluster. This reused cohort is not new generalization evidence, and repetitions are not additional independent starts.

## Board reproduction

Use the checksum-verified isolated runtime described in the [AGX installation instructions](../onboard_three_arm/README.md#deployment-and-hardware-observations) and [offline installer](../onboard_three_arm/install_agx_offline.sh). It leaves system Python unchanged. Do not rebuild shared solver dependencies, change power/governor settings or disable GC for this comparison. The archived [stage script](deployment/run_stage.sh) enforces endpoint preflight, separate smoke, formal timing, repeated verification and before/after hardware snapshots; its recorded `*-01` destinations intentionally reject overwrite.

For a new acquisition, select fresh project-owned paths. From the installed repository, the equivalent sequence is:

```sh
set -euo pipefail
base=/home/zzxnb/paces-onboard/20261122
runtime_root="$base/runtime"
run_root="$base/arm-cert-reproduce-02"
test ! -e "$run_root"
mkdir -p "$run_root/metadata"
source "$runtime_root/activate.sh"
export PATH="$runtime_root/toolchain/cmake/data/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
native_python="$runtime_root/native-reference/env/bin/python"
cd "$runtime_root/repo"

"$native_python" -B -m unittest experiments.agx_arm_cert_20261122.test_replay
"$native_python" -B -m experiments.agx_arm_cert_20261122.replay manifest > "$run_root/source-manifest.json"
/usr/bin/python3 "$base/observe_board.py" > "$run_root/metadata/hardware-before.json"

# Qualify exact endpoints first. Diagnostic timing is never pooled with replay.
taskset -c 4 "$native_python" -B -m experiments.agx_arm_cert_20261122.native_probe   --out "$run_root/preflight/probe.json" --generated "$run_root/preflight/generated"   --runtimes "$runtime_root/worker_runtimes.json" --hop "$runtime_root/hop"

# Separate nine-input smoke, followed by independent verification.
taskset -c 4 "$native_python" -B -m experiments.agx_arm_cert_20261122.replay measure   --variant arm_cert --smoke --kernel-preflight "$run_root/preflight/probe.json"   --runtimes "$runtime_root/worker_runtimes.json" --hop "$runtime_root/hop"   --generated "$run_root/smoke-generated" --out "$run_root/smoke"
"$native_python" -B -m experiments.agx_arm_cert_20261122.replay verify --out "$run_root/smoke"

# Continue only after preflight and smoke pass; retain any failed attempts.
taskset -c 4 "$native_python" -B -m experiments.agx_arm_cert_20261122.replay measure   --variant arm_cert --kernel-preflight "$run_root/preflight/probe.json"   --runtimes "$runtime_root/worker_runtimes.json" --hop "$runtime_root/hop"   --generated "$run_root/formal-generated" --out "$run_root/formal"
"$native_python" -B -m experiments.agx_arm_cert_20261122.replay verify --out "$run_root/formal"
/usr/bin/python3 "$base/observe_board.py" > "$run_root/metadata/hardware-after.json"
```

Run these sequentially with shell error checking (`set -euo pipefail`) or use the stage script with fresh destinations; a failed qualification/smoke must not proceed to formal timing. All workers keep ordinary GC enabled with the inherited thresholds and cleanup. Preserve the complete raw returns and checksums before transferring them; leave the board powered on.

## Offline report reproduction

These commands read the accepted archived acquisition only; they do not start a solver or issue physical commands. The reporter rechecks the registration, exact source closure, preflight, full outputs, balanced schedule and recorded statistics before computing intervals and attribution.

```sh
build/multistep/venv/bin/python -B -m experiments.agx_arm_cert_20261122.report   --source experiments/agx_arm_cert_20261122/raw/formal/results   --out experiments/agx_arm_cert_20261122/data/arm_cert_20261122

build/multistep/venv/bin/python -B -m experiments.agx_arm_cert_20261122.report   --source experiments/agx_arm_cert_20261122/raw/formal/results   --out experiments/agx_arm_cert_20261122/data/arm_cert_20261122 --check

build/multistep/venv/bin/python -B -m experiments.agx_arm_cert_20261122.analysis.binding_analysis   --source experiments/agx_arm_cert_20261122/raw/formal/results   --out experiments/agx_arm_cert_20261122/data/arm_cert_20261122
```

All online model work, planning, proposal/certification, candidate QPs, SQP, recovery and complete-queue checks are timed. Native setup, reset/history restoration, RPC, independent audit and original post-reply cleanup retain their outside-timer boundaries. First requests are initialized requests, not process cold boots; independently restored history is not uninterrupted closed-loop execution. Five-ms attainment refers to a valid complete planner return, not actuator publication. The replay sends no physical motor commands.
