# Further P95 reduction for the second-release policy

This candidate did **not** establish a repeatable improvement over the previous optimized implementation. Two overall P95 estimates increased and two decreased. The reverse 50-ms increase was resolved by its paired interval. The candidate also missed two first 5-ms installations. Retain the preceding implementation as the accepted latency baseline. This complete acquisition is preserved, including its unfavorable outcomes.

The baseline in this experiment is the optimized second-only implementation from [the preceding experiment](../hover_p95/README.md). Both versions allow horizons 30, 35, 40, 45, 50, 55 and 60 at every scheduled release except the second, whose domain is {30}. The four-arm measurement also includes unrestricted original PACES and standalone N=30 SQP. The paired starts, disturbances, actual service clock, prediction, ordinary garbage collection and solver settings follow the [protocol](PROTOCOL.md).

## Complete closed-loop outcome

All 768 flights completed and met the capture condition. All 15,360 scheduled releases delivered within their 50- or 100-ms deadline; raw and applied motor-limit violations were zero. Ordinary GC, actual measured service, 5-ms execution ticks and every numerical setting were retained. Each row contains 48 flights and 960 requests per arm.

| Deadline and order | Original PACES P95, ms | Previous optimized P95, ms | Candidate P95, ms | Fixed SQP P95, ms | Candidate − previous, ms [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| 50 ms primary | 3.169 | 2.269 | 2.587 | 1.636 | +0.318 [−0.028, +0.631] |
| 100 ms primary | 3.002 | 2.543 | 2.504 | 1.564 | −0.039 [−0.193, +0.443] |
| 50 ms reverse | 3.107 | 2.278 | 2.722 | 1.606 | +0.444 [+0.069, +0.671] |
| 100 ms reverse | 2.994 | 2.660 | 2.502 | 1.610 | −0.158 [−0.328, +0.401] |

Candidate first-installation hits were 190/192, versus 192/192 for both previous optimized PACES and fixed SQP, and 188/192 for original PACES. Four-second mean candidate costs were 393.535906, 393.537100, 393.722387 and 393.537026 in row order. The previous optimized arm cost 393.535906 in each group. The candidate's measured advantage over fixed SQP was 0.058–0.105%, but the reverse 50-ms cost interval crossed zero. The candidate therefore did not meet the registered four-group criterion for preserving that advantage. Cold and subsequent P50/P95, all costs, every missed first tick and paired cluster intervals are in [the complete report](data/results.json).

Independent exhaustive replay matched each applicable horizon, objective and complete raw/recovered motor queue. It checked all 15,360 requests, 66,435 exclusions and 7,680 bidirectional comparisons of the two second-only implementations on identical inputs. Reconstructed plant error was zero. Of 192 directly paired flights, 188 had identical queue installation schedules, commands, states and costs; four had different installation ticks and therefore different subsequent inputs. [Numerical audit](data/verification.json) · [Direct timeline pairing](data/paired-outputs.json) · [Reproduce](RUN.md)

The two candidate first misses occurred in reverse 50 ms at `handoff_09_gust` (5.447306 ms) and `handoff_09_nominal` (5.000176 ms). Both had zero measured collection time, one involuntary context switch, horizon 45 and four refinement iterations. Wall-minus-thread-CPU time was only about 21–23 µs. Candidate solve and unchanged SQP work slowed alongside certification; these records do not establish a unique frequency or scheduling cause. [Component records](data/miss-diagnosis.json). The primary 50-ms P95 is also affected by non-CPU time at its quantile rank, so its whole increase cannot be assigned to certificate computation.

Separate ownership inspection found that casting a ctypes array directly to a pointer creates a self-referential `_objects` graph. The request-local output buffer therefore left an array/dictionary cycle for ordinary GC. This defect is distinct from the two GC-free first misses. The acquisition above remains bound to the original source. A separately registered [follow-up](../hover_p95_acyclic/README.md) removes that cycle and examines unused target lanes; it does not overwrite or discard this result.

The candidate also had two later requests with long GC pauses: primary 100 ms, `handoff_06_nominal`, cycle 5 took 20.377054 ms including 18.713813 ms of collection; reverse 100 ms, `handoff_11_nominal`, cycle 5 took 20.355936 ms including 18.698066 ms of collection. These are separate from the GC-free first misses. Long collection events also occurred in other arms, so identifying the new ownership cycle does not establish it as the unique cause of every pause.

## Residual latency diagnosis

At the preceding experiment's P95 ranks, the new policy had the following excess over fixed SQP. Component differences use each arm's two requests bracketing its P95 and their interpolation weights. SQP and certification columns are additive envelope contributions. They are distinct from each component's marginal P95.

| Deadline and order | Wall-time gap, ms | Certification, ms | Candidate QP, ms | SQP refinement, ms |
| --- | ---: | ---: | ---: | ---: |
| 50 ms primary | 0.665 | 0.796 | 0.382 | −0.615 |
| 100 ms primary | 1.053 | 0.904 | 0.432 | −0.451 |
| 50 ms reverse | 0.625 | 0.633 | 0.532 | −0.570 |
| 100 ms reverse | 0.638 | 0.632 | 0.534 | −0.571 |

The neighborhood around P95 includes first requests and early replans. In inspected early-replan records, five or six lower evaluations successfully exclude all remaining candidates. Their cost motivates accelerating valid certificate computation. The interval arithmetic continues to reprice each proposed witness on the current model before exclusion. [Rank-by-rank decomposition](data/profile.json) · [Reproduce the decomposition](profile.py)

## Request-local output buffer

The binding adapter owns one two-double output buffer for a serial immutable-model binding. Each call retains model identity, horizon, input shape, input finiteness, native environment and interval validity checks. It copies endpoint values into the immutable result before the next call. The lifetime ends inside the request timer. Shape-limit checks precomputed from the maximum horizon use the original path when that maximum exceeds the native interface's range. [Binding implementation](binding.py)

The regression probe compares 111 interval results and checks error behavior, alternating failed and successful calls and noncontiguous inputs. Its timing includes a floor, an upper and six lower evaluations per batch. [Probe and paired microtimings](data/binding-probe.json) · [Probe implementation](binding_probe.py)


## Batched horizon proposals

The proposal kernel traverses each stage once while advancing independent adjoints for up to eight candidate horizons. It keeps the subtraction and division order within each triangular solve. The covariance inverse is formed from a triangular inverse through a symmetric product. Reciprocal scaling and the symmetric product can change low-order bits of proposed multipliers. These are proposals to the existing outward-rounded verifier. The verified objective ranking, canonical primal solutions and nonlinear SQP precision retain the registered definitions.

Unsupported dimensions, larger batches and native construction failures use the original generic proposal implementation. The final closed-loop verifier checks each returned motor queue against its own exhaustive reference, and each second-only implementation replays the other's complete sequence of actual inputs. [Native entry point](backend.py) · [Batched adjoints](adjoints.c) · [Inverse construction](inverse.c)

The final development probe compares 160 pairs of full proposal outputs with the preceding implementation, using the existing proposal comparison tolerances. Fourteen edge cases exercise eight and nine targets, out-of-order and duplicate horizons, subnormals, dimension and overflow fallback, and invalid horizons. The proposal timings are separate from the complete-request statistics. [Probe outcomes](data/kernel-probe.json) · [Reproduction entry point](kernel_probe.py)
