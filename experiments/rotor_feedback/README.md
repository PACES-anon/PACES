# Deadline-aware nonlinear quadrotor feedback

The [prespecified protocol](protocol.md) gives the cases, initial state ranges, physical/cost model and success criteria. The primary cohort contains twelve paired starts at each of two deadlines. The reverse-order cohort repeats the same twelve starts only at 50 ms. Each controller drives its own trajectory. The dispatch reconstruction uses the original candidate solver at the winning horizon and is included in measured planning latency.

With the experiment requirements installed and the pinned HOP source at the path supplied to `--hop`, run from the repository root:

```sh
python -m experiments.rotor_feedback.run measure --hop upstream_hop --out rerun/rotor_feedback
python -m experiments.rotor_feedback.run verify --hop upstream_hop --data experiments/rotor_feedback/data --out build/audit/rotor_feedback
```

The first command writes a new timed archive and replays it. The second reconstructs the published trajectories without new timings. Both validate the upstream commit and plant file hash. Per-release archives include measured nanoseconds, the observed 12-state vector, the selected horizon and all returned motor queues, including late returns. The first delivery time measures from episode start to physical installation. The first timely request time measures service duration on the first installed request. Medians for these two metrics exclude episodes with no delivery; the denominator is recoverable from the reported count. Endpoint errors include all completed episodes. Hover success includes every start. Request percentiles pool actual attempts and exclude busy releases. Run new timings on an otherwise idle host; hardware and background load affect which plans arrive in time.

## Measured physical outcomes

Each row pair uses the same twelve starts. “Ground exits” counts episodes whose simulated altitude first fell below zero before 4 s. The number of observed releases decreases when an episode ends early. “No delivery” counts episodes without an installed queue.

| Cohort and budget | Solver | Strict hover /12 | Ground exits | No delivery | Timely / releases | Request P95 (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Primary, 50 ms | Fresh | 5 | 1 | 6 | 102/226 | 81.11 |
| Primary, 50 ms | Condensed + fresh dispatch | 7 | 3 | 0 | 180/199 | 63.80 |
| Primary, 100 ms | Fresh | 6 | 6 | 0 | 150/160 | 101.71 |
| Primary, 100 ms | Condensed + fresh dispatch | 6 | 0 | 0 | 240/240 | 48.47 |
| Reverse, 50 ms | Fresh | 6 | 0 | 6 | 120/240 | 84.02 |
| Reverse, 50 ms | Condensed + fresh dispatch | 6 | 5 | 0 | 150/187 | 94.52 |

At 50 ms the fresh controller never delivered a queue on any of the six demanding starts in either timing order. The condensed controller delivered at least one queue on all six in both orders. At 100 ms its demanding episodes received all 120 plans and stayed above ground, but final position errors ranged from 3.49 to 6.53 m and none reached strict hover. All twelve mild 100 ms episodes across the two methods reached hover. These results measure the joint effect of feedback on the nonlinear plant and observation-to-actuation delay. Attributing the demanding failures to model error or residual delay would require a matched-delay control. The reverse cohort qualifies the first batch's timing and success gains. [Family breakdown and endpoint metrics](data/summary.csv) · [Episode-level results](data/per_episode.csv)

Independent verification reconstructed all 1,252 release observations across 72 episodes with zero maximum discrepancy. All 1,251 returned queues (including late ones) and objectives exactly matched a fresh original solve at the recorded observation and selected horizon. One busy release did not launch a planner. [Replay verification](data/verification.json)
