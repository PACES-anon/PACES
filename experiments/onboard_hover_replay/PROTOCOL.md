# Orange Pi native frozen-input replay

This protocol is declared before board measurements. It evaluates an offline planner on the Orange Pi 5 Max; it does not fly a robot, advance a plant, publish motor commands, or establish closed-loop stability.

## Immutable source and input

Use `experiments/gc_lifetime_confirmation/rental/audit/inputs.json` (SHA-256 `85acef3138c776946287042c0de056690bf6329954ee8b1ca5b5be9d72697901`) and `registration.json` (`ecf2b03dcb107ab2c9c6e26bc542f2ce58ccd8f8bc95fbe786822c7599e579c0`). Keep all 144 registered records, 120 unique state/history hashes, 48 first and 96 later/history-restored records. The original input selection is retained, not reconstructed from new physical simulations. Each request contains the recorded state, complete previous motor-control sequence, and elapsed-stage shift.

The source manifest checks the original registration's entire 721-file numerical closure. It additionally binds these onboard adapters, dependencies, original inputs and their registration. Native binaries must be built on ARM64; do not reuse x86 or macOS libraries. Runtime attestation checks the pinned acados source, submodule revisions, compiler flags, library hashes and actual loader paths, plus ELF64 `EM_AARCH64=183`.

## Native target adapter

The canonical configuration retains its historical `hpipm_target=AVX` label to preserve all frozen configuration validators. This is **not** the actual platform target. On this board the registered actual native target is **GENERIC**, and the result stores both labels explicitly.

Only calls from three hash-locked historical files (`dispatch_latency/controller.py`, `dispatch_latency/backend.py`, and the original `certificate_closed_loop/run.py` worker function) may translate the historical target request. Each still invokes the original complete runtime verifier with GENERIC. Wrong architecture, target, caller source or runtime manifest is rejected. No solver code, horizon, constraint, tolerance, QP/SQP policy, interval operation or refinement initialization is replaced. The worker executes the exact historical post-reply-cleanup function, preserving the canonical factory's caller-code check.

## Measurement

Use isolated Python 3.12 and the pinned numerical dependencies. Pin the parent and workers to one permitted large core (for example CPU 4 after checking availability), and use one BLAS/OpenMP/MKL thread. Record the board, kernel, CPU governor and thermal/frequency context. Do not disable GC, freeze the heap, alter GC thresholds or collect at convenient boundaries. Native compilation, solver initialization and imports finish before requests begin.

Run two persistent isolated workers: Full and the published strict PACES with explicit post-reply reference cleanup. Both use that cleanup. There are six passes. Fixture order alternates ascending/descending; each fixture sees Full/PACES and PACES/Full three times each. This gives 864 paired groups and 1,728 returns, with 288 first and 576 later returns per arm.

Every call uses the unchanged `first_tick.run.timed_request`. Online certificate binding, all certificate/scheduling work, candidate solves, SQP refinement, complete nonlinear queue validation, and GC that occurs inside that timer remain included. Resetting controller state and restoring the recorded previous queue occur before the timer, exactly as in the source offline audit. Worker reply serialization/RPC, independent Python queue replay, and explicit post-reply reference cleanup are outside it for both arms. RPC round-trip times are saved separately and never substituted for planner times.

“First” means no prior control queue; the interpreter and native libraries are already loaded. “Later/history-restored” means independently restored recorded history, not actual continuous closed-loop execution. The 5 ms count means a valid **complete planned queue** is available within 5 ms, not measured actuator publication or flight-controller delivery.

## Validation and reporting

Require within-board Full/PACES bitwise equality for horizon, objectives, all raw/recovered controls and queue samples, states, seeds, residuals, and verified upper score. Reuse the original strict trace checks, canonical seed checks, cold-ordering accounting and independent complete queue replay. Record every request and failure; do not truncate unequal queues or discard slow/GC requests. Across-pass identity, fixed source hashes, actual runtime/library identity, unchanged options, normal GC and affinity are checked separately.

Cross-architecture comparison against the archived x86 source is descriptive: retain exact horizon/shape and bitwise flags, per-field full-array maximum absolute errors, and the predeclared `atol=rtol=1e-8` closeness diagnostic. This tolerance never replaces within-board bitwise identity, changes solver accuracy, or becomes an admission gate. No cross-architecture identity is assumed.

Report first and later/history-restored complete-request P50/P95/P99 and maximum separately, with all samples retained, per-pass summaries, valid complete-queue counts within 5 ms, certificate time and GC time. These are repeated replays of the same 144 records, not 864 independent inputs. No 50/100 ms physical closed-loop result is inferred from this offline experiment.

## Commands

After the separately registered native runtime is built, from the deployed repository root:

```bash
source "$runtime_root/activate.sh"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
taskset -c 4 "$runtime_root/native-reference/env/bin/python" -B \
  -m experiments.onboard_hover_replay.replay measure \
  --runtimes "$runtime_root/worker_runtimes.json" \
  --hop "$runtime_root/hop" --generated "$run_root/generated" --out "$run_root/results"
"$runtime_root/native-reference/env/bin/python" -B \
  -m experiments.onboard_hover_replay.replay verify --out "$run_root/results"
```

`run_root/results` and `run_root/generated` must be new directories. Retain `registration.json`, exact input bytes, per-pass `pairs-*.jsonl.gz`, worker setup/close metadata and logs, every raw output and timing, `comparisons.jsonl.gz`, `timing.csv`, `summary.json`, and `completion.json`. A failed check is saved and reported, not repaired by narrowing the sample set. The board may have a stale calendar clock; monotonic request clocks remain the duration reference, and off-board receipt times should label the transfer.
