# AGX Orin CUDA lower-evaluator probe

The binary64 CUDA prototype preserves the tested certificate endpoints, but it is slower than both CPU lower evaluators on this AGX configuration. It is **not installed into PACES**. The accepted planner improvement remains the separately verified [ARM lower implementation](../agx_restore_p95_20261122/README.md).

This is a diagnostic of an already-bound lower evaluator, not a new Full/PACES/fixed-SQP planner benchmark. All 144 complete planner outputs checked during capture were produced by accepted CPU PACES. There is no GPU-backed 144-request planner audit or GPU 5-ms success-rate claim.

## Evidence and timing boundary

- The same 144 frozen planning inputs were replayed with accepted CPU PACES; all selected horizons, objective values and complete motor-control arrays matched archived Full bitwise. Original certificate, seed and queue audits passed. Capturing witnesses is diagnostic and its planner clocks are excluded from performance claims.
- Capture produced 344 lower calls, matching the preceding endpoint census: 286 calls from 48/48 first-request fixtures and 58 from 47/96 history-restored fixtures. The other 49 history fixtures had no lower calls. Active-request lower sums exclude those 49; zero-inclusive sums are separately labeled and still are not full planning latency.
- Before primary timing, 92 synthetic cases / 108 evaluations passed exact status and 16-byte endpoint checks, including 77 GPU and 31 guarded CPU-fallback evaluations. Non-default floating-point environments were restored. Qualification prewarmed the runtime: “first request” does not mean a process-cold GPU or the first CUDA invocation.
- Four balanced passes compared accepted CPU, new ARM CPU, CUDA full model copy and CUDA request-local model residency. All 1,376 four-arm groups matched captured endpoints exactly. The 5,504 primary measurements contain no CUDA event instrumentation. No requests were batched together.
- CPU wall includes witness conversion, output allocation, ctypes arguments/pointers and native evaluation. GPU wall includes the original admission guard, packing, transfers, both launches, result copies and synchronization. Common immutable-model binding, initial reusable-workspace allocation and compilation are outside these lower-call clocks. CUDA context initialization was 129 ms and compile/load was 592 ms, recorded separately rather than treated as per-request costs.
- The resident arm uploads its model on first use in each request and uploads witnesses afterward. Exact immutable owner identity is required; model residency is cleared between requests. Its workspace is separate from the full-copy arm.

## Measured lower-call latency

Values are µs; each row is P50 / P95. These are individual lower evaluations, not the complete planner.

| Evaluator | First-request calls (286 × 4) | History-restored calls (58 × 4) |
|---|---:|---:|
| Accepted CPU paired lower | 389 / 478 | 326 / 363 |
| New ARM lower | 315 / 387 | 268 / 302 |
| CUDA, model copied each call | 2,028 / 3,000 | 1,600 / 2,551 |
| CUDA, request-local model resident | 1,893 / 3,028 | 1,600 / 3,175 |

The blocking result-copy/synchronization interval accounts for 79.8–85.1% of summed primary CUDA wall time. It includes waiting for device execution and must not be described as pure transfer cost. Separate post-primary two-event diagnostics measured a combined kernel span with P50 1,495 µs for first-request calls and 1,203 µs for history calls.

A further isolated run inserted three stream events around the unchanged terms and ordered-fold kernels. All 344 endpoints still matched. Its P50 terms/fold spans were 162 / 1,355 µs for first requests and 163 / 1,042 µs for history requests. The serial ordered fold dominates median device cost. Terms also exhibited an unexplained tail (P95 about 1.11 ms); the events include possible host-enqueue gaps and shared-device scheduling. These diagnostic spans do not replace primary whole-call timing. A fused launch alone would not address the measured median fold cost, and a reduction tree would require a new outward-rounding proof and qualification rather than an unverified reassociation of interval arithmetic.

The board remained in MODE_50W with the existing schedutil CPU policy and desktop processes. Primary observations recorded temperatures and CPU state, **not GPU clock samples**. The later split-only run recorded eight GPU snapshots at 306 MHz, with 306–816 MHz policy limits and `nvhost_podgov`; these cannot be used to fill in missing frequency information for the primary run. No power, clock, affinity policy, system service or baseline source was changed. The diagnostic process was pinned to CPU 4 and the board remains on.

## Reproduce and verify

Use the existing ARM64 Python 3.12 runtime and frozen 783-source closure from the ARM campaign. CUDA 12.6 driver and NVRTC are loaded through ctypes; nvcc is not required. The complete method and ABI are in [design.md](analysis/design.md) and [kernel_contract.md](analysis/kernel_contract.md). Five CPU-only mock tests cover transport offsets and request-local residency:

```bash
python -B -m unittest experiments.agx_cuda_probe_20261122.test_transport
```

Run each stage serially, with ordinary GC enabled, BLAS/OMP/MKL threads set to one, and fresh output/generated directories. `runtimes` and `hop` use the existing board runtime. This acquisition binds `reference` to the preceding four-arm ARM-upper campaign's 144-fixture archive, preserved locally at `experiments/agx_arm_cert_20261122/raw/formal/results`; its Full/fixed outputs provide the capture comparison. The exact reference registration hash is recorded in the capture completion record.

```bash
taskset -c 4 python -B -m experiments.agx_cuda_probe_20261122.acquire capture \
  --runtimes "$runtimes" --hop "$hop" --reference "$reference" \
  --out "$capture" --generated "$capture_generated"

taskset -c 4 python -B -m experiments.agx_cuda_probe_20261122.acquire benchmark \
  --capture "$capture" --out "$benchmark" --generated "$benchmark_generated"

taskset -c 4 python -B -m experiments.agx_cuda_probe_20261122.analysis.split_device \
  --capture "$capture" --primary "$benchmark" \
  --out "$split" --generated "$split_generated"
```

The split stage checks that its complete numerical source manifest exactly matches the primary run. It adds only event observation; neither kernel is rewritten. Unsupported inputs use the original CPU fallback. A failed compile, qualification or endpoint comparison stops acquisition and must be retained in a new run directory, never silently skipped.

For the preserved run, perform local evidence checks and regenerate the decomposition without accessing the board:

```bash
python -B experiments/agx_cuda_probe_20261122/analysis/summarize.py
```

This verifies all 23 primary/capture payload files and 9 split payload files against their transfer manifests, all 1,376 four-arm groups against captured endpoints, the 144 CPU output audit flags, and the 344 split assertions. [analysis/results.json](analysis/results.json) holds exact statistics and [analysis/receipt.json](analysis/receipt.json) binds both received archives.

Raw capture arrays, planner outputs, every micro measurement, qualification cases, setup/source hashes, hardware observations, exit codes and logs are under [raw/](raw/). Source package 01, used for CPU capture, and package 02, used for GPU timing, are both retained; the only intervening change was reporting scope/census in `acquire.py`. There were no failed execution attempts. The superseded reporting source is preserved explicitly. The primary archive SHA-256 is `81e35ed18de50ddcb0610351e01ee456a6074eb5b9ca71a5026629154f9a60a8`; the split archive SHA-256 is `eb167665671052c6a9c270a3c0e7954b3f76acf78ff4123f075b2eaa064ba08b`.
