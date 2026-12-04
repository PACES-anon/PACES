# Local selection of Scout horizon bounds

During braking and position capture, wheel speeds can still be high when the position and heading errors are small. The previous affine bank covered many steady approach states. We added dual witnesses at states along the transition from translation to alignment. The search evaluates the 16 nearest witnesses for a covered state and reverts to the previous bank when the nearest normalized distance exceeds 0.75. Both searches use the same wheel QP and feasible command recovery. [Planner](planner.py)

For horizon $T$, every finite dynamics multiplier sequence $y$ gives a global lower bound by minimizing the Lagrangian over the original boxes. Once compiled, the dependence on the measured state is $D_T(x)=\frac12 x^\top Qx+c_T-y_1^\top Ax$. Each queried witness supplies this bound over the entire feasible domain. Selecting 16 nearby witnesses and taking their maximum preserves the bound independently of which 16 are selected, including equidistant points. Distance controls computation and tightness. The original guarded comparison solves any remaining horizon that can still improve the incumbent or tie it. The new screen inherits the offline and online downward numerical allowances of the earlier affine bank. [Compilation and numerical treatment](../scout_settle/affine_cuts.py) · [Original derivation](../scout_settle/search.md)

## Construction

Use the 50 ms combined-controller archive of the earlier 64-start Scout study. Within each turn direction, sort the 32 seeds and use alternating entries for training and validation, yielding 32 training and 32 validation starts. Apply the verified sign and left/right symmetry, then scale longitudinal displacement, heading error and the two physical wheel speeds by 0.35 m, 1 rad and 0.75 m/s per wheel. The last two target-speed coordinates contribute neither to $Ax$ nor to the fixed initial cost in this particular QP. Select farthest-first covers of 96 acquisition, 48 approach and 24 alignment states. Each anchor supplies dynamics multipliers from 58 candidate QPs, for 9,744 additional offline solves. Average the multiplier sequences on each undirected edge of the four-nearest-neighbor graph. The 168 anchors and 441 midpoints yield 609 global witnesses per horizon. The additional compiled artifact occupies 1,807,006 bytes (1.72 MiB). Both setup and the preparation cost are separate from online planning time. [Offline generator](generate.py) · [Original training archive](../scout_settle/heldout/protocol.json)

Development used all 1,280 requests from the other 32 historical starts. Using all 609 new and 1,609 previous witnesses reduced acquisition solves from 528 to 168 across 146 requests. Using all 609 new witnesses alone took 176. Selecting 16 nearby witnesses took 182. Across all phases the localized screen solved 1,414 candidates versus 2,557 previously. Every chosen horizon, recovered cost and wheel queue matched. The fresh cohort and its actual closed-loop timing are defined in the prospective protocol. [Development counts](development.csv) · [Held-out protocol](protocol.md)

Regenerate the compiled asset or replay the development split from the repository root.

```sh
python -m experiments.scout_tail.generate --out /tmp/scout_capture.npz
cmp /tmp/scout_capture.npz experiments/scout_tail/capture.npz
python -m experiments.scout_tail.development --out /tmp/scout_capture_development.csv
cmp /tmp/scout_capture_development.csv experiments/scout_tail/development.csv
```

## Closed-loop results

The supplementary figure shows the 50 ms deadline experiment. Each latency marker is the 99th percentile across all attempted requests in that method and order. The labels beneath the order give request counts, with the global and localized search counts shown separately when they differ. All 64 starts docked with either search in both orders. During capture, P99 fell from 36.73 to 8.38 ms in the primary order and from 22.10 to 6.33 ms in reverse. Across all requests it fell from 23.09 to 9.63 ms and from 15.35 to 4.57 ms.

Panel (c) pairs identical starting poses and compares sampled physical settling times. Earlier, same and later refer to localized search relative to global affine search. The primary and reverse cohorts reuse the same 64 poses. Of the seven historical diagnostic starts, six had identical sampled settling times. Seed 13185 settled 0.8 s earlier. The wheel controller and tolerance criteria were identical in the two arms. [Supplementary figure](../../presentation/supplementary/scout_tail.pdf) · [Per-phase latencies](data/by_phase.csv) · [Paired physical results](data/paired.csv)

```sh
python -m experiments.scout_tail.figure --data experiments/scout_tail/data --out /tmp/scout_tail.pdf
```
