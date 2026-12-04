# Scout Mini turning and capture

A paired 2 × 2 ablation on the official Scout Mini contact model in MuJoCo. The two interventions are a wheel-limited circular approach reference and a phased terminal controller. Each drives the same screened PACES wheel QP. All four arms run independently from every start, including the original guidance. [Frozen protocol](protocol.md) · [Initial poses](starts.json) · [Three earlier misses](failure_analysis.md)

## Reproduce

From the repository root, use Python 3.13 and the pinned packages. The preparation step fetches the official AgileX assets and builds the contact plant. For an already prepared plant, pass its directory as `SCOUT_MODEL` to the replay and timing commands.

```sh
python -m pip install -r requirements_reviewer.txt -r requirements_experiments.txt
python experiments/scout_mujoco/model/prepare.py --source build/reviewer-dependencies/scout/source --out build/reviewer-dependencies/scout/plant
make turn-check PYTHON=python
make turn-replay PYTHON=python
make turn PYTHON=python TURN_OUT=rerun/scout_turn
```

- `turn-check` regenerates the archived failure traces, factorial statistics and manuscript table. It also checks the arc geometry, terminal state machine, trial order and compatibility of baseline guidance with historical observations.
- `turn-replay` feeds the recorded queues to the contact plant on their recorded installation ticks. It verifies each attempted guidance input and terminal state, and reconstructs the three wheel-command limits.
- `turn` measures a fresh batch, replays it and produces per-start and grouped CSVs, paired gains and losses, the LaTeX table and the figure. Choose a new output directory for each batch. Timing and strictly thresholded physical outcomes can vary with hardware and host load. Replay checks the published batch using its recorded timing.

## What changes in each arm

With the dock at the origin and its yaw zero, original guidance uses the measured displacement along the chassis and the bearing to the dock. Between 35 and 12 cm it blends the bearing into final yaw.

**Arc** fits a forward or reverse circular arc ending tangent to the dock. If the signed chord bearing is β and the dock distance is r, the starting tangent is 2β and the signed arc length is s = ±r/sinc(β), with sinc(β) = sin(β)/β. Its curvature is κ = −2β/s. A 0.6 s preview limits requested progress to 0.6 × 0.75/(1 + 0.98|κ|/2) metres, where 0.98 m is the effective turn width of the existing predictor. Progress tapers with the squared positive cosine of the measured tangent error. The QP receives progress and heading errors along with the same wheel measurements as before. The arc and this speed-limited preview form one experimental factor. [Equations and implementation](predictor.py)

**Capture** acquires position inside 35 cm and switches to dock-heading alignment within 8 cm. Leaving the 12 cm band triggers reacquisition. Near the target it caps requested progress, chooses reversal for near-antipodal approach directions, and uses measured wheel speed to damp translation during acquisition and alignment. The search computes all wheel commands. Capture operates with either projection. [Terminal controller](guidance.py)

## Measurement

The 32 prespecified starts comprise 16 left and 16 right approaches. Each of the four controllers runs from rest on every new start at 50 and 100 ms, with counterbalanced order. The three earlier misses form a separate development cohort. Their reruns are excluded from the primary rates. The terminal state is measured at 8 s. Strict success requires position ≤12 cm, absolute heading ≤0.15 rad (8.59°), speed ≤0.15 m/s, absolute yaw rate ≤0.15 rad/s, and zero planning errors.

Every 200 ms the benchmark times observation-to-QP guidance, horizon screening, numerical solve, command recovery and validation. At 2 ms resolution the contact plant follows the preceding queue through the measured solve time and rejects late results. Latency percentiles pool attempted requests, while terminal errors and paired successes use starts as the unit. Numerical setup and warmup are reported separately in each cohort's manifest. [Held-out episodes](heldout/per_episode.csv) · [Stratified metrics](heldout/aggregate.csv) · [Paired effects](heldout/paired_contrasts.csv) · [Development cohort](diagnostic/aggregate.csv)


## Measured turning performance

| Guidance | Docked at 50 / 100 ms | Median position (cm), 50 / 100 | Median heading (deg), 50 / 100 | Request P50 (ms), 50 / 100 | Request P95 (ms), 50 / 100 |
| --- | --- | --- | --- | --- | --- |
| Original | 14 / 14 | 13.65 / 13.73 | 12.80 / 11.35 | 5.69 / 5.55 | 21.06 / 20.66 |
| Arc | 12 / 12 | 14.04 / 13.42 | 8.84 / 6.09 | 0.84 / 0.76 | 8.19 / 8.03 |
| Capture | 30 / 30 | 4.10 / 3.97 | 0.30 / 0.32 | 6.84 / 6.82 | 21.09 / 21.19 |
| Arc + capture | 23 / 23 | 3.40 / 3.44 | 0.46 / 0.47 | 6.56 / 6.51 | 10.78 / 10.91 |

Every success count is out of 32. For strict 8 s docking, use `Guidance(curved=False, capture=True)` with a new instance for each start. This configuration recovered 16 paired starts, retained all original successes and reached 16/16 left and 14/16 right at each budget. Its two remaining misses (11118, 11126) were inside the position band but exceeded the yaw-rate limit at the endpoint. With arc and capture, nine exceeded the yaw-rate limit at each budget; all 32 were within 12 cm. All 10,240 held-out requests finished on time. Success and latency here describe this MuJoCo plant and the measured host.

On the three previously failed development starts at each budget, the numbers docked were 0/3 (original), 1/3 (arc), 3/3 (capture), and 2/3 (both). All 280 archived episodes reproduced their physical states exactly on the measurement stack. [Turning ablation figure](../../presentation/supplementary/scout_turn.pdf) · [Held-out replay](heldout/verification.json) · [Diagnostic replay](diagnostic/verification.json)
