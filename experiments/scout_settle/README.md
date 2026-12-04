# Scout Mini wheel-speed allocation and affine horizon screening

The comparison starts from the [braking preview and interpolated-dual search](../scout_refine/README.md). It tests wheel-speed allocation during approach, offline affine horizon bounds, and the combination on 64 new turning starts. The two historical left turns used for diagnosis and the 64 starts used for fixed-delay development remain separate. [Frozen protocol](protocol.md) · [Starting poses](starts.json)

## Reproduce

From the repository root, use Python 3.13 and the pinned simulation and solver dependencies. The preparation command obtains the official AgileX robot description and builds the MuJoCo contact plant.

```sh
python -m pip install -r requirements_reviewer.txt -r requirements_experiments.txt
python experiments/scout_mujoco/model/prepare.py --source build/reviewer-dependencies/scout/source --out build/reviewer-dependencies/scout/plant
make settle-check PYTHON=python
make settle-replay PYTHON=python
make settle PYTHON=python
```

Use `SCOUT_MODEL=/path/to/prepared/plant` with the simulation and replay commands for an existing conversion. The check target verifies the published decisions and tabulation. Replay uses the recorded wall times to check physical trajectories and guidance. A new timed measurement uses current elapsed planning times; request deadlines and final docking can therefore depend on host load.

## Controller and horizon bounds

**Wheel-speed allocation.** During approach, the original braking preview supplies a desired heading. For a nominal rest-to-rest turn, the controller estimates the peak yaw rate required to close that heading error. It reserves the corresponding wheel-speed differential, then limits the longitudinal reference using the common speed left for forward motion and its stopping distance. The wheel QP computes every actuator command. Radial handover, capture hysteresis, final yaw alignment, wheel constraints and the 8 s endpoint are identical across both controllers. [Equations and historical failures](control.md) · [Implementation](guidance.py)

**Affine screening.** Relaxing the dynamics equalities of a fixed horizon yields a lower bound for any multiplier sequence. With fixed boxes, each witness gives a common initial-state quadratic, a constant and a linear function of the measured initial state. These terms can be computed offline. At run time the solver takes the largest valid witness bound for each horizon and compares it with an eligible incumbent. Real-time wheel commands come from the solved candidates. The archive includes generation code and model-specific coefficients. [Affine search](affine.py) · [Coefficient construction](affine_cuts.py) · [Offline generator](generate.py)

## Paired measurements

The four arms use the previous controller and solver (`reference`), change the guidance only (`control`), change the search only (`search`), or use both changes (`both`). Every arm receives the same starts and budgets but drives its own closed-loop trajectory. The primary cohort comprises 32 left and 32 right starts with 50 and 100 ms deadlines. The 20 ms deadline tests sensitivity to actual computation delays. An independently timed reverse-order repeat uses the same 64 seeds and the reference and combined methods at 20 ms. Each 200 ms release measures guidance through screening, solving, recovery and queue validation. The previous queue executes until an eligible result is installed on a 2 ms plant tick. An over-budget response is discarded, a busy release is skipped, and an expired queue holds zero command.

Strict success at 8 s requires a position error ≤12 cm, absolute heading ≤0.15 rad, speed ≤0.15 m/s, absolute yaw rate ≤0.15 rad/s and zero planning errors. Endpoint distributions include all starts. Request latency includes every attempted request, including late returns. Counts of on-time, late, busy and erroneous releases are separate. [Scheduling, recording and verification](run.py)

Independent closed-loop arms can have different observations due to timing. The same-input audit solves one prespecified recorded state per primary episode with both searches. For a second audit, the full-scan solver evaluates all 58 horizons at releases 0 and 20 of each 50 ms combined-controller rollout. This compares 128 requests and 7,424 candidate horizons. It checks the selected horizon, objective, earliest tie, all wheel commands, the guard on every exclusion and the recovered candidate cost at every visited horizon. A relative numerical allowance of 1e-8 is used when comparing each floor to its independently solved objective. Exact-rational wheel/target speed and acceleration checks and a separate physical-coordinate objective reconstruction evaluate each winning queue. [Exhaustive audit](oracle.py)

At 50 ms the previous, allocation-only, cuts-only and combined arms docked on 62, 64, 63 and 64 of the 64 new starts. Their planning P95 values were 10.25, 7.60, 7.06 and 4.30 ms. They settled by 6 s on 38, 64, 38 and 64 starts. Only two discordant terminal success pairs separate the previous and combined arms at 50 ms (two-sided exact paired probability 0.50). In the separately timed 20 ms reverse-order repeat, the previous and combined methods returned 2,559 versus 2,560 of 2,560 queues on time. [Primary ablation](heldout/aggregate.csv) · [Paired outcomes](heldout/paired_contrasts.csv) · [Reverse-order stress test](repeat_data/aggregate.csv)

All 36,800 releases across the main, repeat and diagnostic cohorts replayed with zero observed discrepancy. Crossed search replay on a fixed input per primary episode matched the archive 768/768 times. On 128 prespecified requests from the 50 ms combined-controller episodes, the optimized search was checked against full scanning. The combined method solved 240 of 7,424 candidate QPs. All 128 selected horizons, costs and wheel queues matched. [Same-state replay](heldout/same_state.json) · [Exhaustive audit](heldout/oracle.json) · [Per-horizon evidence](heldout/oracle_horizons.csv)

## Development controls

On the 64 previous starts, the fixed-delay development comparison changed only the approach longitudinal reference. At both 6 and 14 ms simulated installation delays, the previous guidance docked on 63/64 and wheel-speed allocation on 64/64. At 6 ms, the median remaining angle at final alignment fell from 60.9° to 16.1°, and median final position error from 1.14 cm to 0.66 cm. These are development observations. [Per-start outputs](development.csv) · [Development runner](development.py) · [Historical residual replay](residuals.csv)

## Paired time to settle

This secondary analysis was added after measurement. It pairs the combined method with the reference at each seed and budget. A positive saving is the reference time minus the combined time. On the 0.2 s observation grid, settlement requires meeting all four limits at every remaining observation through 8 s. An episode that fails the strict endpoint contributes 8 s to this restricted comparison. A tie at the 8 s cap can therefore include an unobserved settlement.

| Cohort | Budget | Earlier / tied / later | Median saving (s) | Rank interval (s) |
| --- | ---: | ---: | ---: | ---: |
| Primary | 50 ms | 55 / 2 / 7 | 1.7 | [0.6, 2.4] |
| Primary | 100 ms | 54 / 3 / 7 | 1.7 | [1.0, 2.2] |
| Stress | 20 ms | 54 / 4 / 6 | 1.7 | [1.0, 2.4] |
| Reverse-order stress repeat | 20 ms | 55 / 3 / 6 | 1.6 | [0.6, 2.2] |

Each interval uses ranks 24 and 41 of the 64 signed pair differences, including ties. These ranks give at least 96.72% marginal coverage for a population median under independent, identically distributed sampling (a nominal 95% binomial interval). Here the starts form a fixed, direction-balanced design. The intervals describe sensitivity across those starts. The CSV also reports a two-sided exact sign-test reference probability among non-tied pairs, assuming independent equally likely signs and without adjustment across comparisons. The repeat reuses the same seeds. [Primary and stress pairs](heldout/paired_settling.csv) · [Reverse-order repeat](repeat_data/paired_settling.csv)

Regenerate these outputs using only Python's standard library and the replayed settling times.

```sh
for cohort in heldout repeat_data; do
  python -m experiments.scout_settle.paired_settling \
    --data experiments/scout_settle/$cohort --out build/settling-pairs/$cohort
  cmp experiments/scout_settle/$cohort/paired_settling.csv build/settling-pairs/$cohort/paired_settling.csv
done
```
