# Motor-limited quadrotor horizon screening

[Prespecified comparison and sampling protocol](protocol.md)

## Reproduce the measurements

From the repository root with the experiment requirements installed, run `make flight-affine PYTHON=python`. This writes fresh timings, raw costs, queue hashes, startup measurements and the summary to `rerun/flight_affine`. Run `make flight-affine-check PYTHON=python` to validate the published archive without timing again. Set single-threaded BLAS and avoid overlapping timing runs as in the root reproduction instructions.

| Search | Candidate QPs on 48 inputs | Median (ms) | P95 (ms) |
| --- | ---: | ---: | ---: |
| Exhaustive | 2,640 | 218.66 | 258.19 |
| Prefix PACES | 2,263 | 194.25 | 263.12 |
| Actuator bounds | 732 | 95.33 | 177.55 |
| Affine cuts | 1,732 | 181.26 | 210.72 |
| Actuator bounds and affine cuts | 721 | 99.91 | 168.73 |

The 11 additional exclusions all occurred in the demanding cases. Aggregating per-input timings over both orders, the combined screen lowered tail latency and increased median latency relative to the actuator screen. Offline compilation took 10.81 s for 2,750 anchor QPs on the recorded host. All 480 timed decisions matched the exhaustive solver. We replayed 48 reference motor queues on the local linear model and checked 15,840 individual floating-point bounds against exhaustively recovered feasible costs, counting repeated evaluations. The actuator calculations use binary64 with a guarded stopping comparison. The audit checks the recorded inputs. [Grouped results](data/summary.csv) · [Verification](data/verification.json)
