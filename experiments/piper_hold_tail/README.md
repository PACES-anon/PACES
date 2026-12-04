# PiPER hold latency and missed planning releases

In the original 50 ms gated-PACES run, two requests in the final hold occupied the planning worker across three subsequent 20 ms release slots. These are separate events from exceeding the 50 ms delivery budget. The arm has a 2 ms actuator tick and continues to execute its installed queue while the planner is busy. [Original release-interleaved archive](../piper_gate/data/interleaved)

## Trace the two incidents

| Archived episode | Hold request | Service | Certification including gate | QPs solved | Blocked release times |
| --- | ---: | ---: | ---: | ---: | --- |
| Round 3, 50 ms, gated | 7.10 s | 44.102 ms | 0.232 ms | 1 | 7.12 and 7.14 s |
| Round 4, 50 ms, gated | 7.28 s | 27.158 ms | 0.194 ms | 1 | 7.30 s |

Both requests chose horizon 4 and stopped before solving horizon 5. The archived worker recorded wall time. It had no GC timestamps, per-stage thread clocks or Linux run-queue measurements. An individual attribution for either historical request is therefore unavailable.

We replayed each original input and its two nearest issued neighbors 64 times on CPU 23 of the shared workstation `soar`. Replay reconstructs the original observation from the six-axis execution history, checks its SHA-256 digest, and compares the selected horizon, objective and complete command array to the archived decision. All 384 decisions matched. The two incident inputs had P95 service times of 0.490 and 0.490 ms, with maxima of 0.574 and 0.513 ms. The standalone replay reproduced their numerical work. It did not reproduce the tens-of-milliseconds delay. [Per-input results and digests](data/diagnostics/comparison.json)

## Account for long returns during complete episodes

Separate diagnostic processes recorded wall and thread CPU clocks for the canonical QP, prefix checks, queue validation and other planner stages. A GC callback records the interrupted stage and charges the pause to GC once. Linux thread run-queue wait, context switches and page faults bracket each request. Cgroup throttling counters bracket the campaign. Probe overhead is present in these diagnostic numbers. [Clock definitions and raw logs](data/diagnostics/lifecycle)

| Fresh hold return with original recorder | Service | Gen-2 GC wall time | QP thread CPU excluding GC, all 9 solves | Linux run-queue wait |
| --- | ---: | ---: | ---: | ---: |
| Full scan, 100 ms, round 1, 6.18 s | 31.405 ms | 29.965 ms | 1.160 ms | 0 ms |
| Full scan, 100 ms, round 6, 6.18 s | 28.619 ms | 27.169 ms | 1.165 ms | 0 ms |

Both collections began inside a canonical QP call and collected zero objects. Neither interval included a thread context switch or a page fault. The visible cgroup throttling counters held steady throughout the run. Across six rounds the original recorder saw two gen-2 collections during requests and another two outside them (57.134 and 48.852 ms total wall time, respectively). These events identify live-heap traversal as the dominant cost in the two newly instrumented returns.

The original simulation retained a dictionary and multiple Python lists for each 2 ms physics observation until the end of each episode. The common recorder now copies the same values into episode-sized numeric arrays as soon as each observation arrives. Both layouts record on the same physics step. Automatic GC runs with its normal thresholds. The candidate gate, witness validation, QP solver, actuator constraints, tolerances, queue installation and planner timing boundaries are shared by both layouts. [Numeric recorder](optimized.py) · [Shared simulation and release scheduler](confirm.py)

A single-arm storage replay on macOS verified that all 23 channels had the same shapes, dtypes and bytes. At the two historical ticks the old recorder retained 24,858 and 25,488 GC-tracked objects, versus two at each tick with the numeric recorder. At the last tick its owned storage fell from 9.32 to 1.31 MB. These figures measure the recorder's reachable objects, excluding the rest of the process. In the matching instrumented run on `soar`, all 14,400 requests finished within one 20 ms release interval, and zero gen-2 collections occurred anywhere in the six rounds. [Recorder footprint](data/trace_footprint.json) · [Paired diagnostic results](data/diagnostics/comparison.json)

## Release-interleaved confirmation

Measurements use an unloaded gripper on the published nominal curved transfer. Both layouts run in separate persistent CPython interpreters, pinned to logical CPU 23 of the shared workstation. At every 20 ms release, full scan, original PACES and gated PACES run one at a time, in rotating order, on their own MuJoCo plants. Each arm incurs its own measured observation-to-validated-queue time, including the gate and all certification. Both layouts use single-threaded linear algebra. We alternate which layout runs first by round and budget. Twelve rounds give each method order twice at every release index and budget. The formal timings use the original service timer without the diagnostic callbacks.

| Budget | Phase | Full scan P95 | Original PACES P95 | Gated PACES P95 | Gated holds, maximum |
| --- | --- | ---: | ---: | ---: | ---: |
| 50 ms | Motion | 1.283 ms | 1.406 ms | 1.301 ms | — |
| 50 ms | Hold | 1.319 ms | 0.566 ms | 0.577 ms | 0.811 ms |
| 100 ms | Motion | 1.246 ms | 1.375 ms | 1.287 ms | — |
| 100 ms | Hold | 1.197 ms | 0.551 ms | 0.560 ms | 0.907 ms |

With the numeric recorder, gated PACES installed 4,800/4,800 scheduled plans at each budget, including all three previously missed release times in all 12 rounds. The nominal start and reference match across episodes. The observed closed-loop states can differ because delivery timing affects the plant. Full scan and original PACES also installed every plan. The original recorder in the paired timing campaign had zero misses as well. Thus the three missed slots did not recur, while this timing comparison alone cannot quantify a reduction in rare-event probability. All 144 episodes across both layouts settled, with zero joint, torque, contact or clearance violation ticks. The numeric-layout gated controller had median confirmed settling time 6.102 s and median final tool position error 0.305 mm at each budget. [Per-release archives and per-round P95](data/paired)

Relative to original PACES on the numeric recorder, the gate reduced motion P95 by 7.4% and 6.5% (12/12 rounds at each budget). Full scan had the lowest pooled motion P95. In the hold, all 1,200 requests per budget stopped early, reducing the candidate solves from 10,800 to 1,344. Gated hold P95 was 56.3% and 53.2% below full scan, and 11 and 9 µs higher than original PACES. The numeric recorder itself reduced the gated hold P95 by 5.5 and 2.1 µs relative to the original recorder in the same campaign. Raw maxima varied in the opposite direction within this already short-latency campaign. The strongest evidence for the recorder change is the measured reduction in live objects and long GC pauses. [Paired outcomes and historic slot checks](data/outcomes.json) · [Producer-side bitwise verification](data/verification.json)

Full-scan replay on the numeric recorder reproduced all 9,600 gated decisions bitwise, including every objective and all 476,352 six-axis torque scalars. Original PACES matched the first unsolved horizon and number of candidates on all 2,400 gated hold inputs. Across both layouts the verifier reconstructed 576,000 physics steps, audited 19,200 gated decisions and found zero maximum absolute objective or torque discrepancy.

The motion-phase follow-up profiles the residual gap to full scan on the same frozen inputs, retains this physics recorder, and measures certification changes with the same release-level crossover. [Motion tail diagnosis and reproduction](../piper_motion_tail/README.md)

## Reproduce

Use CPython 3.13 under Linux and choose an available logical CPU. The following commands use CPU 23 as on the measurement host. Run from the repository root, use fresh output paths, and run the campaigns sequentially. Frozen-input and bitwise physics replay use the producer's numerical environment. The clock probes require Linux procfs.

```sh
python -m pip install -r requirements_reviewer.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -B -m unittest discover -s tests -p 'test_piper*.py'

python -B -m experiments.piper_hold_tail.diagnose exact --cpu 23 --repeats 64 --out rerun/tail-diag/exact
python -B -m experiments.piper_hold_tail.diagnose lifecycle --cpu 23 --rounds 6 --out rerun/tail-diag/lifecycle
python -B -m experiments.piper_hold_tail.array_diagnostic lifecycle --cpu 23 --rounds 6 --out rerun/tail-diag/array
python -B -m experiments.piper_hold_tail.diagnostic_report --data rerun/tail-diag --out rerun/tail-diag/comparison.json
python -B -m experiments.piper_hold_tail.trace_footprint --out rerun/tail-footprint.json

python -B -m experiments.piper_hold_tail.confirm run-pair --cpu 23 --rounds 12 --out rerun/tail-pair
python -B -m experiments.piper_hold_tail.confirm verify --data rerun/tail-pair --require-bitwise --out rerun/tail-replay.json
python -B -m experiments.piper_hold_tail.outcomes --data rerun/tail-pair --verification rerun/tail-replay.json --out rerun/tail-outcomes.json
```

For a standalone simulation with the numeric recorder, use `python -B -m experiments.piper_hold_tail.confirm run --storage array --cpu 23 --rounds 6 --out rerun/tail-array`. The compact archives retain the selected six-axis queues and each observation's digest. The verifier reconstructs the physical trajectory, queue ownership and complete input, then calls full scan on each launched gated request and original PACES on every gated hold request.
