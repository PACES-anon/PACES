# Buying a PiPER prefix certificate only when it is likely to save work

One of the 147 registered unproductive motion inputs passed the previous gate, paid for a dual proposal and still required all nine candidates. This experiment asks whether the planner can detect that situation from scores it has already computed, and whether the resulting service-time P95 is equivalent to full scan on the same input frontend. The outcome of this historical request was known during diagnosis. The performance tests use fresh timings and a margin fixed before the runs. [Preregistered protocol](protocol.json) · [Previous comparison](../piper_direct_fallback/README.md)

## Proposal decision and safety

Suppose the last solved candidate, horizon `h`, has just improved the incumbent. Before paying for a new prefix proposal, compare the last observed score improvement with the time charge from `h` to the largest candidate horizon. When the improvement strictly exceeds that charge, decline the new proposal for this prefix length on this request. The comparison uses two stored scores, the horizon indices, the time price and the timestep. It applies when the existing endpoint-effort feature is positive. The time-only lower bound and any already evaluated prefix bound remain available. Enumeration continues until the grid is exhausted or the original certificate validates a strict separation. A tie, an adverse score trend or an unavailable proof cannot eliminate a candidate. [Planner](planner.py) · [Numerical contract](../piper_motion_tail/native_certificate.md)

On frozen release 66 the score fell from 0.013194 at horizon 6 to 0.010964 at horizon 7. The improvement of 0.002230 exceeded the remaining time charge of 0.002000. The previous implementation generated a dual proposal before solving horizon 8. Its bound still fell short of the incumbent at horizon 12. The new planner skipped that proposal. Both solved all nine candidates and selected horizon 11 with objective 0.0071276073 and identical 11 × 6 torque queues. Across the 147 inputs, actual proposal calls fell from one to zero. [Per-request evidence and all nine candidate scores](data/mechanism/summary.json)

On the full 400-input transfer, motion candidate solves stayed at 2,191, motion early stops at 145 and hold candidate solves at 103 with all 100 hold requests stopping early. An independent audit also used four development transfers with varied initial states and speeds. Both fast cases retained all candidate savings. In each slow case one moving request gave up a productive stop and solved one additional candidate. The original and new methods matched the exhaustive decision and every entry of the selected queue on all 2,000 inputs, comprising 98,298 torque scalars. This audit counts actual calls to the proposal routine outside the latency experiments. [Mechanism audit, traces and input hashes](data/mechanism)

## Registered latency endpoints

The prespecified tolerance is **±10 µs**, or 1% of a nominal one-millisecond request. The estimand is the new PACES P95 less the same-frontend full-scan P95. Both limits of the paired 95% interval must fall strictly inside the band. The 147 frozen inputs and the live no-gain groups at 50 and 100 ms are three separate endpoints. All three must pass for a joint equivalence claim. We report whole-motion latency, hold stopping work, releases and task outcomes separately.

All methods use the same candidate backend, tolerances, actuator and state constraints, and deterministic tie order. The full scan and both PACES implementations use the same native input validator. The new gate, all certification, every evaluated QP and validating and copying the returned queue are inside the timer. The frozen test runs 96 sweeps of 400 inputs in all six method orders. Each closed-loop budget runs 72 interleaved rounds with independent MuJoCo plants, injecting each planner's own measured delay at the 20 ms replan and 2 ms control intervals. Timings use single-threaded numerical libraries, ordinary GC and CPU 23 of shared `soar`. Physical-host exclusivity was unverified. [Frozen runner](frozen.py) · [Closed-loop runner](closed_loop.py)

For the live no-gain group, the original ungated PACES is rerun offline on the observed state. A comparison requires the same full input hash for all three methods in the same round and at the same release, and the ungated planner must require all nine candidates. The interval resamples whole paired rounds (2,000 draws). Zero-match rounds remain in the resampling frame. The minimum coverage for each live budget is 1,000 matched releases in at least 36 nonempty rounds. [Endpoint and coverage definitions](protocol.json)

## Results on the shared workstation

| Registered no-gain group | Full / previous PACES / new PACES P95 (ms) | New minus full (µs) | Paired 95% interval (µs) | Equivalence |
| --- | --- | ---: | --- | --- |
| 147 frozen inputs, 96 sweeps | 1.78634 / 1.78757 / 1.78754 | +1.20 | [−4.71, +8.80] | Passed |
| Live, 50 ms budget | 1.35282 / 1.34300 / 1.34534 | −7.49 | Insufficient coverage | Inconclusive (28/72 nonempty rounds) |
| Live, 100 ms budget | 1.25508 / 1.26373 / 1.26439 | +9.32 | Insufficient coverage | Inconclusive (23/72 nonempty rounds) |

The frozen group met the registered equivalence criterion. The new and previous gates differed by −0.03 µs on the full group (95% interval −7.86 to +6.63 µs). On the single former failed proposal, new versus previous P95 fell from 1.91624 to 1.81633 ms (difference −99.91 µs, interval −233.40 to −9.19 µs). On the other 146 direct fallbacks, new minus full was +1.03 µs [−5.06, +8.52]. The unchanged entry gate still opened on one of the 147. The new inner rule suppressed its dual proposal, and the full grid was solved in every case. [Frozen results](data/frozen/summary.json) · [Joint decision and guardrails](data/results.json)

The two live groups contained 3,403 and 3,072 matched requests, respectively. Both fell short of the required 36 nonempty rounds. In all 44/49 zero-match rounds, the plants first installed a bitwise-identical plan on different control ticks. Their subsequent observations diverged by the first unproductive input. All 13,220 three-way matched moving observations across both budgets agreed on the selected horizon, objective and torque queue. A separate audit reconstructed the live input on which the previous gate opened unproductively: 28 matched visits at 50 ms and 23 at 100 ms, all to one distinct input. In these visits the old solver bought 51 proposals and the new solver bought zero. [Coverage and release-level audit](data/coverage.json) · [Previous and new proposal call sites](data/live_mechanism.json)

| Budget | Whole-motion P95 (ms), full / previous / new | New minus full (µs, 95% interval) | Hold P95 (ms), full / new | Optimized plans installed / scheduled |
| --- | --- | --- | --- | ---: |
| 50 ms | 2.2291 / 2.1460 / 2.1397 | −89.36 [−109.05, −66.91] | 2.2165 / 0.7711 | 28,800 / 28,800 |
| 100 ms | 2.2259 / 2.1573 / 2.1593 | −66.57 [−89.76, −48.61] | 2.2124 / 0.7639 | 28,799 / 28,800 |

All 144 optimized transfers settled with zero violation ticks and median confirmed settling time of 6.102 s at each budget. All 14,400 hold requests stopped early. New versus previous whole-motion P95 changed by −6.30 µs [−15.81, +6.86] at 50 ms and +2.05 µs [−9.09, +12.17] at 100 ms. In round 38 of the 100 ms condition, the new planner took 22.172 ms on a direct fallback. This occupied the worker at the next 20 ms launch; the existing queue continued executing. The late-returning plan installed within its 100 ms budget. It attempted zero dual proposals, with 8.713 µs in the recorded gate/certificate interval. The other two workers observed different inputs, and the trace contains no per-request GC or scheduler clocks that could attribute the remaining time. [Round timings and status counts](data/closed_loop_reports/summary.json)

All 115,200 frozen returns passed the canonical horizon, objective, full-queue, and candidate-prefix/suffix checks. Independent physical replay covered 432 plant episodes and 1,728,000 control ticks. A fresh canonical full scan matched all 57,599 launched optimized requests and all 2,858,562 torque scalars bitwise. The original ungated certificate reproduced the stopping candidate and work of every optimized hold request on its actual input. [Independent replay](data/verification.json) · [Complete compressed campaign](data/closed_loop.tar.xz)

## Reproduce

Run from the repository root with the pinned reviewer dependencies and a C11 compiler with headers for the active interpreter. Choose an available logical CPU and substitute its ID for 23. Run timing campaigns sequentially. Separate workers can accelerate the independent physical replay after timing.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m experiments.piper_motion_tail.second --build-native
python -B -m experiments.piper_direct_fallback.frontend
python -B -m unittest discover -s tests -p 'test_piper*.py'
pkg=experiments.piper_proposal_gate
out=rerun/piper-proposal
python -B -m "$pkg.mechanism" --out "$out/mechanism"
python -B -m "$pkg.closed_loop" run --rounds 72 --cpu 23 --out "$out/closed_loop"
python -B -m "$pkg.frozen" run --rounds 96 --cpu 23 --out "$out/frozen"
python -B -m "$pkg.frozen" verify --data "$out/frozen"
python -B -m "$pkg.closed_loop" verify --data "$out/closed_loop" --workers 6 --out "$out/verification.json"
python -B -m "$pkg.coverage" --data "$out/closed_loop" --out "$out/coverage.json"
python -B -m "$pkg.live_mechanism" --data "$out/closed_loop" --out "$out/live_mechanism.json"
python -B -m "$pkg.report" --frozen "$out/frozen" --loop "$out/closed_loop" --verification "$out/verification.json" --out "$out/results.json"
```

To inspect individual releases from the published run, unpack the closed-loop archive into a fresh directory. The archive restores the original filenames, gzip streams and checksums. Exact independent physics replay uses the producer's numerical environment. The numerical and physical verification report is included with the archive.

```sh
python -B -m experiments.piper_proposal_gate.archive unpack --archive experiments/piper_proposal_gate/data/closed_loop.tar.xz --out rerun/piper-proposal-archive
```
