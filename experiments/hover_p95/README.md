# Tail latency of second-release PACES on the simulated quadrotor

The optimized second-only policy reduced overall request P95 by 0.284–0.403 ms against the same policy before optimization. All 192 optimized flights installed their first complete motor queue within 5 ms. Its four-second executed cost stayed below both unrestricted PACES and standalone fixed SQP in all four paired comparisons. Fixed SQP retained the lowest observed overall P95 in each group.

## Closed-loop results on soar

Twenty planning requests were scheduled in each four-second simulated flight. Each method flew 24 starts under two disturbances, in each deadline and order. All per-request comparisons charge measured prediction, planning, certification, SQP, recovery and queue checks. These are the original study starts, with fresh service measurements. Each cell lists unrestricted PACES / previous second-only PACES / optimized second-only PACES / fixed N=30 SQP. Cost is the mean per complete flight. A first-tick hit requires installation of the complete queue by 5 ms. [Full metrics and paired bootstrap intervals](data/results.json)

| Deadline and order | Overall P95 (ms) | First-tick hits (of 48) | Mean four-second executed cost |
| --- | --- | --- | --- |
| 50 ms, primary | 3.038 / 2.671 / 2.317 / 1.651 | 47 / 48 / 48 / 48 | 394.178 / 393.536 / 393.536 / 393.949 |
| 100 ms, primary | 2.981 / 2.932 / 2.648 / 1.595 | 48 / 47 / 48 / 48 | 394.151 / 393.586 / 393.536 / 393.949 |
| 50 ms, reverse | 2.970 / 2.567 / 2.258 / 1.632 | 48 / 48 / 48 / 48 | 394.151 / 393.536 / 393.536 / 393.949 |
| 100 ms, reverse | 2.949 / 2.661 / 2.258 / 1.620 | 48 / 48 / 48 / 48 | 394.149 / 393.536 / 393.536 / 393.949 |

The P95 decrease against the previous second-only policy was 9.7–15.2%. In the primary 100-ms group the paired interval includes zero. The other three intervals are entirely below zero. Considering subsequent requests alone, P95 fell in all four groups, with all paired intervals below zero. The gap to fixed SQP's observed overall P95 remains 0.625–1.053 ms. The optimized arm's four-second cost advantage over each baseline below is supported in all four groups. The intervals resample 24 paired starts within their quadrants and retain both disturbances and all their requests.

| Deadline and order | P95 change vs previous second-only, ms [95% interval] | Cost vs unrestricted PACES, % [95% interval] | Cost vs fixed SQP, % [95% interval] |
| --- | --- | --- | --- |
| 50 ms, primary | −0.354 [−0.426, −0.120] | −0.1629 [−0.2157, −0.1095] | −0.1050 [−0.1563, −0.0480] |
| 100 ms, primary | −0.284 [−0.880, 0.190] | −0.1561 [−0.2041, −0.1083] | −0.1049 [−0.1562, −0.0480] |
| 50 ms, reverse | −0.310 [−0.340, −0.294] | −0.1559 [−0.2040, −0.1081] | −0.1049 [−0.1562, −0.0480] |
| 100 ms, reverse | −0.403 [−0.416, −0.286] | −0.1556 [−0.2033, −0.1076] | −0.1049 [−0.1562, −0.0480] |

On the original missed case (`handoff_20_gust`, reverse 100 ms) the optimized request took 3.042 ms, of which 0.926 ms was certification. Two baseline first queues missed 5 ms in this acquisition, both at `handoff_22_nominal`. Unrestricted PACES took 5.483 ms in primary 50 ms and previous second-only PACES took 5.359 ms in primary 100 ms. Both returned within their planning deadlines. The optimized arm took 3.117 and 3.471 ms on the corresponding first requests. The observed 192/192 is an empirical count on this shared workstation. [Per-request records](data/requests.csv)

## Numerical and scheduling checks

All 768 simulated flights met the capture condition. All 15,360 scheduled requests returned within their respective deadlines. Returned and applied motor-limit violations totaled zero. In the optimized arm, exhaustive seven-horizon checks matched all 3,648 unrestricted decisions, and 192 restricted decisions matched the canonical 30-stage candidate and an independent nonlinear refinement at 30. The verifier checked 21,840 exclusions in the optimized arm and reproduced the executed state trajectory exactly. It also checked the 3,840 fixed-SQP returns. Fixed SQP met its ordinary convergence criterion on 3,720 requests and its configured fallback returned a validated queue on the other 120. All are included. [Numerical audit](data/verification.json)

Each second-only implementation independently replayed the other's full timeline, including its own planning history. All 7,680 same-input comparisons matched on horizon, objective and complete raw/recovered motor commands. In the timed runs, 191 of 192 flight pairs had identical installation schedules, motor traces, states and four-second cost. On primary 100 ms at `handoff_22_nominal`, the optimized first queue installed one tick earlier. Its cost fell from 396.440 to 394.021, and the following 19 inputs differed. Both implementations were checked independently on those input histories. [Direct pairing and affected release](data/paired-outputs.json) · [Per-flight costs](data/episodes.csv)

The single-thread timed workers ran serially on CPU 23 of the shared Ryzen Threadripper PRO 7965WX. Sixteen samples fell inside the measured flight window. Between the first and last samples SMT sibling 47 was busy for 1.29% of accounted ticks. Both logical CPUs recorded zero steal ticks. [Host samples](data/core-stats.csv)

## Where the previous P95 gap came from

In the earlier [free-first comparison](../hover_free_first/README.md), the second-only policy gave the first release all seven horizons and restricted just the 200-ms release to 30. The table attributes each arm's pooled P95 to the two measured requests that bracket it. Entries below are second-only PACES minus fixed SQP in milliseconds. Each component uses the same two observations and interpolation weights as its arm's overall P95. The two arms can reach their P95 on different requests.

| Deadline and run order | Total gap | Certification | Canonical candidate QP | SQP refinement envelope | Other request work |
| --- | ---: | ---: | ---: | ---: | ---: |
| 50 ms, primary | 1.109 | 1.379 | 0.338 | −0.803 | 0.194 |
| 100 ms, primary | 1.063 | 0.954 | 0.579 | −0.531 | 0.061 |
| 50 ms, reverse | 1.327 | 1.167 | 0.403 | −0.389 | 0.145 |
| 100 ms, reverse | 1.335 | 1.238 | 0.398 | −0.513 | 0.212 |

Across the 20 observations nearest P95 (P94–P96) in each group, mean certification time was 1.076–1.128 ms. At the P95 rank, generating proposals plus validating dual bounds took 0.687–1.094 ms. The residual column includes the state forecast, model construction, queue checks and remaining dispatch. The fixed SQP backend time is the fixed arm's refinement envelope. [Per-request component and rank data](data/profile.json)

The previous reverse-order 100-ms run missed the first tick for the second-only policy at `handoff_20_gust`. Wall time was 5.179182 ms and thread CPU time was 5.169953 ms. Search took 2.567 ms, including 1.865 ms of certification and 0.669 ms of candidate QP. The subsequent SQP refinement took 1.983 ms. It solved one candidate at horizon 40 with four SQP iterations and no fallback. The other three repeats of this input did the same work in 3.275–3.360 ms. GC callbacks recorded zero collection time in the missed request. The adjacent fixed-SQP first request also took longer than its other three repeats. These measurements locate the excess in CPU execution across several stages. They do not identify CPU frequency or shared-host interference as a unique cause.

## Optimized computation

The certificate kernel evaluates four independent coordinates together. Each coordinate retains the scalar operation order, outward binary64 widening, zero handling and the final ordered scalar sum. It checks its numerical environment and magnitude limits and falls back to the registered evaluator outside its supported domain. A separate proposal kernel computes one triangle of the symmetric covariance and inverse before reflecting it. Each proposed multiplier still requires an independently verified lower bound on the current affine model before an exclusion. The canonical candidate solver, nonlinear SQP, motor constraints and queue checks are shared with the previous second-only implementation. [Certificate and proposal implementation](backend.py) · [Predeclared protocol](PROTOCOL.md) · [Reproduction](RUN.md)

The native regression probe compared 74 interval checks with the registered evaluator, including numerical endpoints, status and fallback behavior. It also checked proposal outputs across 48 inputs, including the generic fallback. [Probe results](data/kernel-probe.json) · [Probe code](kernel_probe.py)

## Subsequent attempts

Two separately archived attempts added batched target adjoints and a reusable interval output buffer. The [first candidate](../hover_p95_next/README.md) did not preserve first-tick delivery and introduced a ctypes ownership cycle. The [corrected candidate](../hover_p95_acyclic/README.md) removes that cycle and inactive target work, preserves the four-second cost advantage and reaches 192/192 first-tick deliveries in its new campaign. Its overall P95 changes versus this implementation are −0.098, −0.346, +0.240 and +0.268 ms, with every paired interval crossing zero. Two later requests still contain long GC pauses. This implementation remains the accepted latency baseline; both complete attempts, including unfavorable results, are available for reproduction.
