# Acyclic ownership and active-target proposal evaluation

This correction fixed the output-buffer ownership cycle and sped up local proposal batches, but it did **not** establish a stable reduction in overall request P95 versus the accepted optimized second-only PACES. Two point estimates fell and two rose; every paired 95% interval crossed zero. Keep [the accepted implementation](../hover_p95/README.md) as the latency baseline. The new implementation remains a measured experimental candidate. The [preceding unsuccessful candidate](../hover_p95_next/README.md) and all of its results are preserved separately.

The corrected second-only policy retained its four-second execution-cost advantage over original PACES and fixed N=30 SQP in all four comparisons. All 192 first complete queues installed by 5 ms. One generation-2 collection still caused a 22.596-ms later request, so the buffer fix is not a solution to every interpreter pause.

## Closed-loop results

The campaign ran on the shared AMD Threadripper PRO 7965WX in soar, using the same 24 starts, nominal/gust disturbances, 4-second flights, 200-ms releases and 5-ms motor ticks. The 50/100-ms conditions are return deadlines, not replanning periods. Timed service includes prediction, dispatch, all candidate and certificate computation, nonlinear refinement, recovery and queue checks. Both second-only policies search all seven registered horizons except the scheduled second release, whose domain stays {30}. This is the same previously observed cohort, not new held-out evidence.

All 768 flights completed and captured the target; all 15,360 scheduled requests returned within their deadlines. Raw and applied motor-limit violations were zero. First-tick delivery was 192/192 for the corrected policy, previous optimized policy and fixed SQP, and 190/192 for original unrestricted PACES. Fixed SQP used its unchanged validated fallback on 120 requests; these requests remain in all statistics.

| Deadline and order | Original PACES P95, ms | Previous optimized P95, ms | Corrected P95, ms | Fixed SQP P95, ms | Corrected − previous, ms [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| 50 ms primary | 3.102 | 2.478 | 2.380 | 1.633 | -0.098 [-0.150, +0.146] |
| 100 ms primary | 2.998 | 2.662 | 2.316 | 1.573 | -0.346 [-0.549, +0.071] |
| 50 ms reverse | 3.038 | 2.266 | 2.506 | 1.650 | +0.240 [-0.068, +0.522] |
| 100 ms reverse | 3.005 | 2.376 | 2.643 | 1.636 | +0.268 [-0.110, +0.572] |

The observed overall gap to fixed SQP remains **0.743–1.007 ms**. The intervals use 1,000 paired start-cluster draws, stratified within quadrant, carrying both disturbances and every request. Two orders are reported separately. [Complete estimates, components and uncertainty](data/results.json) · [Per-request records](data/requests.csv)

Cold below means the first request after each flight's controller reset, with native compilation already completed. Every row has 48 first requests and 912 subsequent requests per method.

| Deadline and order | Previous first P50 / P95, ms | Corrected first P50 / P95, ms | Previous later P50 / P95, ms | Corrected later P50 / P95, ms |
| --- | --- | --- | --- | --- |
| 50 ms primary | 3.178 / 3.766 | 3.079 / 3.516 | 0.859 / 1.666 | 0.869 / 1.620 |
| 100 ms primary | 3.092 / 3.653 | 3.026 / 3.494 | 0.860 / 1.632 | 0.872 / 1.587 |
| 50 ms reverse | 3.098 / 3.633 | 3.081 / 3.698 | 0.858 / 1.627 | 0.872 / 1.654 |
| 100 ms reverse | 3.066 / 3.685 | 3.029 / 3.498 | 0.853 / 1.612 | 0.866 / 1.594 |

The corrected first-request median fell in all four groups. Later-request medians rose by about 10–13 µs. In reverse 100 ms, first P95 and later P95 both fell, while their pooled P95 rose: the mixed distribution's quantile was determined by different requests. This is why the component contribution at each actual P95 rank and the first/later populations are reported separately. A component's marginal P95 cannot be added to another component's P95.

## Executed cost and complete numerical checks

| Deadline and order | Previous / corrected mean four-second cost | Corrected vs original PACES, % [95% interval] | Corrected vs fixed SQP, % [95% interval] |
| --- | --- | --- | --- |
| 50 ms primary | 393.535906 / 393.535906 | -0.16353 [-0.21518, -0.11204] | -0.10488 [-0.15618, -0.04797] |
| 100 ms primary | 393.535906 / 393.535906 | -0.15608 [-0.20408, -0.10828] | -0.10410 [-0.15505, -0.04797] |
| 50 ms reverse | 393.535906 / 393.535906 | -0.15595 [-0.20396, -0.10815] | -0.10426 [-0.15618, -0.04797] |
| 100 ms reverse | 393.535906 / 393.540495 | -0.17252 [-0.22868, -0.11886] | -0.10309 [-0.15551, -0.04642] |

Both cost-advantage intervals remain below zero in every group. Relative to the accepted previous implementation, the first three groups have identical executed cost; reverse 100 ms increases by 0.001166%, associated with two delayed later installations.

Independent exhaustive replay checked all 15,360 requests and 66,432 exclusions. Each new second-only return matched the canonical horizon, objective and full raw/recovered motor queue within its applicable domain: 3,648 seven-horizon decisions and 192 singleton decisions. The two second-only implementations also replayed one another's 3,840 actual inputs in each direction, giving 7,680 identical complete decisions. Reconstructed physical trajectories had zero error. [Numerical audit](data/verification.json)

Of 192 directly paired flights, 190 had identical installation schedules, motor traces, states and four-second costs. Two reverse-100-ms flights installed a later queue four ticks later. Their next 24 inputs differ legitimately; both histories passed the independent and counterpart checks. [Paired input/output verification](data/paired-outputs.json) · [Episode table](data/episodes.csv)

## Remaining GC tail and host observations

The maximum corrected return was at reverse 100 ms, `handoff_00_gust`, cycle 9: 22.595750 ms, including one 21.409147-ms generation-2 collection. It occurred within request-local certificate model binding (21.484593 ms), nested in the floor check. Native candidate QP time was 0.283476 ms and SQP solve time 0.290758 ms. Thread CPU time was 22.586800 ms, with no voluntary or involuntary context switches. The callback recorded seven collected objects and zero uncollectable objects. The queue installed at tick 365 instead of 361. These clocks directly locate a GC pause; they do not identify every object or allocation that caused its trigger. [Source-bound event](data/tail-event.json)

A second corrected later request, `handoff_11_nominal`, cycle 5 in reverse 100 ms, took 20.805810 ms with 19.151078 ms of GC, shifting installation from tick 201 to 205. Both returned within 100 ms. No corrected first request missed 5 ms. The corrected buffer's immediate release is verified separately, but ordinary interpreter GC remains enabled and its long tail remains unresolved.

The 156.60-second flight window contains 157 one-second host samples. CPU 23 reported 4.779–5.067 GHz; SMT sibling 47 was busy for 2.69% of accounted ticks. Both recorded zero steal increments. The observer, parent and all four workers shared one cgroup, verified against the manifest-bound host context. Exposed ancestor throttling counters had zero increments. Missing cgroup limit fields, sampling frequency and other tenants prevent treating these observations as physical exclusivity or as a unique explanation for an individual request's latency. [CPU counters](data/core-stats.csv) · [Full host observations](data/host-stats.jsonl) · [Worker context](data/host-context.json)

[Predeclared protocol](PROTOCOL.md) · [Reproduction commands](RUN.md)

## Implementation and numerical boundary

The new backend retains the accepted `hover_p95` four-coordinate interval evaluator. It batches independent horizon adjoints, builds a covariance inverse through a triangular inverse and symmetric product, and reuses a two-double output buffer within each immutable request binding. Every exclusion still passes the original outward interval checks. Native proposals may differ from the accepted baseline at low-order bits; the canonical primal solver, nonlinear SQP tolerances and full queue checks keep their registered definitions.

The first candidate left a ctypes array/dictionary cycle by casting the array itself. The corrected binding casts its numeric address while retaining the array as a strong owner for the entire synchronous call. No GC mode, threshold, collection or cleanup boundary is changed. Active target indices are collected once per stage. Only their independent adjoints are updated, keeping the original row-wise subtraction and division order and mapping each result back to its target. Capacity, dimension and numerical failures retain the original fallback.

The final development probe covered 216 three-way batches across target counts 1–9, 14 edge cases and 64 actual binding-lifetime checks. Corrected and preceding-candidate output digests agreed in all 216 comparisons; all 64 buffers were released immediately without explicit collection. At six targets, proposal medians were 237.1 µs for the accepted baseline, 212.2 µs for the first candidate and 201.2 µs after correction. At seven targets they were 245.0, 217.1 and 203.9 µs. These are local proposal timings, not complete-request P95 results. More than eight targets uses the slower generic fallback; this registered study uses at most seven. [Probe data](data/kernel-probe.json) · [Probe source](kernel_probe.py) · [Native adjoints](adjoints.c) · [Output binding](binding.py)
