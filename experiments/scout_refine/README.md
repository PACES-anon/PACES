# Scout Mini docking under measured planning delay

This experiment tests two independent changes to PACES on the AgileX Scout Mini contact model in MuJoCo. One changes the heading and longitudinal references supplied to the wheel QP. The other changes how the solver searches the same integer horizons. The closed-loop comparison crosses both factors on 32 new turning starts. [Prespecified protocol](protocol.md) · [Frozen starts](starts.json)

## Reproduce from a clean checkout

From the repository root, install the pinned dependencies in a Python 3.13 environment and prepare the official AgileX model.

```sh
python -m pip install -r requirements_reviewer.txt -r requirements_experiments.txt
python experiments/scout_mujoco/model/prepare.py --source build/reviewer-dependencies/scout/source --out build/reviewer-dependencies/scout/plant
make refine-check PYTHON=python
make refine-replay PYTHON=python
make refine PYTHON=python REFINE_OUT=rerun/scout_refine
```

Use `refine-check` to verify the archived statistics and numerical checks, `refine-replay` to reconstruct measured trajectories, and `refine` for a fresh timed comparison. Choose a new output directory for each timing batch. Set `SCOUT_MODEL=/path/to/plant` if the converted model already exists elsewhere. Timing depends on the host. Physics replay applies each recorded queue at its recorded installation tick.

## Paired comparison

| Arm | Guidance | Horizon search |
| --- | --- | --- |
| Capture | Phased capture | Original transferred-dual screen |
| Guidance | Braking preview and wheel-lag damping | Original transferred-dual screen |
| Search | Phased capture | Refined screen |
| Both | Braking preview and wheel-lag damping | Refined screen |

The 16 left and 16 right starts are disjoint from development. Every arm drives its own 8 s rollout at each of three budgets. The primary budgets are 50 and 100 ms. A separate 20 ms stress condition tests sensitivity to missed deadlines near the earlier controller's measured 21 ms P95. All 384 episodes use the same target, initial wheel state, six-state QP, objective, wheel limits, horizon interval of 3–60 steps, and simulator. The run order counterbalances budgets and arms within turn direction.

Every 200 ms the runner measures guidance, screening, candidate solves, command recovery and queue validation. A command takes effect on the first 2 ms tick on or after eligible delivery. The plant executes the preceding queue during computation. Late results are discarded and a busy planner skips the release. Strict docking requires position error ≤12 cm, absolute heading error ≤0.15 rad, speed ≤0.15 m/s, absolute yaw rate ≤0.15 rad/s and zero planner errors at 8 s. Terminal errors include failed starts. Latency percentiles pool attempted requests. The archive also records actual candidate QP counts and the status of every release. [Closed-loop runner](run.py)

## Held-out results

Every row summarizes 32 starts and 1,280 releases. Position and heading columns report medians over all terminal states. Latency includes all attempted requests. The 20 ms rows are the stress test.

| Budget (ms) | Arm | Docked /32 | Position (cm) | Heading (deg) | Latency P50 / P95 (ms) | Late /1,280 | QPs |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 50 | Capture | 27 | 4.24 | 0.36 | 6.63 / 19.78 | 0 | 4,271 |
| 50 | Guidance | 31 | 1.34 | 0.20 | 5.95 / 20.09 | 0 | 3,929 |
| 50 | Search | 29 | 4.12 | 0.38 | 6.19 / 14.73 | 1 | 3,551 |
| 50 | Both | 32 | 1.29 | 0.20 | 5.58 / 13.89 | 0 | 3,225 |
| 100 | Capture | 27 | 3.78 | 0.37 | 6.59 / 19.36 | 0 | 4,241 |
| 100 | Guidance | 30 | 1.27 | 0.19 | 6.04 / 19.94 | 0 | 3,930 |
| 100 | Search | 27 | 4.31 | 0.36 | 6.10 / 14.24 | 0 | 3,562 |
| 100 | Both | 30 | 1.23 | 0.19 | 5.60 / 13.80 | 0 | 3,236 |
| 20 | Capture | 23 | 3.83 | 0.39 | 8.19 / 26.14 | 234 | 4,802 |
| 20 | Guidance | 24 | 1.70 | 0.20 | 6.37 / 25.16 | 204 | 4,417 |
| 20 | Search | 27 | 4.35 | 0.35 | 6.15 / 14.35 | 4 | 3,535 |
| 20 | Both | 30 | 1.05 | 0.18 | 5.63 / 14.18 | 5 | 3,248 |

The combined controller gained five strict dockings over capture at 50 ms, three at 100 ms and seven at 20 ms. It retained every capture success within each budget. Its two misses at 100 and 20 ms were left turns, seeds 12105 and 12141. Both met the position tolerance but exceeded the final yaw-rate limit. At 20 ms, seed 12105 also exceeded the heading tolerance. The same controller delivered every request at 50 and 100 ms, with different measured installation ticks across independent rollouts. On the two earlier diagnostic starts, the combined controller docked 2/2 at every budget. [All outcomes by turn direction](heldout/aggregate.csv) · [Paired gains and losses](heldout/paired_contrasts.csv) · [Earlier diagnostic starts](diagnostic/aggregate.csv) · [Supplementary figure](../../presentation/supplementary/scout_refine.pdf)

## Guidance

The dock lies at the origin with heading zero. Let $(x,y,\psi)$ be the measured chassis pose, $v=(v_L+v_R)/2$ the mean wheel-rim speed, and $h=(\cos\psi,\sin\psi)$ the chassis forward direction. On approach, predict signed forward travel over one release, one nominal wheel lag, and nominal braking.

$$
d=(\Delta+\tau)v+\frac{v|v|}{2a},\qquad p_b=(x,y)+d h.
$$

Here $\Delta=0.20$ s, $\tau=0.10$ s, and $a=1.0$ m/s² is the wheel-acceleration limit. If the dock remains ahead of the projected point ($p_b^\top h<0$), aim along $-p_b$. Otherwise use the original bearing. The signed braking prediction provides a steering reference on this contact plant. Once the robot enters the 35 cm acquisition region, it uses the existing position-acquisition controller. At 8 cm it switches to final yaw alignment and returns to acquisition if it moves beyond 12 cm. During alignment, supply longitudinal error $(x,y)^\top h+\tau v$ to the QP. The previous controller used a 0.35 s velocity lead in this phase. Both controllers use the same measured wheel state and the QP computes every command. [Guidance implementation](guidance.py)

## Development evidence

Development used all 32 starts of the [earlier turning experiment](../scout_turn/README.md). To isolate controller behavior, both arms used a fixed 6 ms installation delay and the original screened search. The preview controller docked on 32/32 and the prior controller on 30/32. Median time to begin final yaw alignment moved from 4.6 to 3.6 s, with median absolute heading error at this switch decreasing from 105.9° to 67.7°. Median terminal position error fell from 4.00 to 1.11 cm, and median terminal speed from 3.38 to 0.02 cm/s.

Under this fixed delay, seed 11118 already passed with capture and a final yaw rate of 0.136 rad/s. Capture missed seeds 11126 and 11158. The corresponding earlier measured-delay study had missed 11118 and 11126. On 11126 the preview advanced the start of final alignment from 6.2 to 5.0 s and reduced its remaining heading change from 153° to 104°. These prior starts were used to develop the controller and are excluded from the primary rates. [Per-start development results](development.csv)

```sh
python -m experiments.scout_refine.development --model build/reviewer-dependencies/scout/plant --out rerun/scout_refine_development.csv
```

### Which guidance change helped?

The single-component runs use the same 32 prior starts, fixed 6 ms delay, original screen and 8 s endpoint. Each run evaluates the two frozen guidance functions on the same five measured quantities. During approach, the preview arm takes the refined steering target. During alignment, the damping arm takes the refined longitudinal reference. All other phase decisions, thresholds and inputs come from the existing capture logic. The two missing arms require 64 additional rollouts. The two endpoint arms reuse the exact per-start rows from the development comparison above.

| Guidance components | Docked /32 | First alignment (s) | Yaw at first alignment (deg) | Final distance (cm) | Final speed (cm/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Neither | 30 | 4.6 | 105.9 | 4.00 | 3.38 |
| Braking preview only | 32 | 3.6 | 67.7 | 1.23 | 7.34 |
| Shorter alignment damping only | 31 | 4.6 | 105.9 | 4.01 | 0.098 |
| Both | 32 | 3.6 | 67.7 | 1.11 | 0.020 |

Times, angles, distances and speeds are medians. On these development starts the preview advanced alignment and recovered seed 11126. Damping alone recovered 11158 and reduced residual speed. With the preview enabled, reducing the damping lead also reduced final speed while the success count stayed at 32. The held-out factorial tests guidance as a whole. [Per-start component measurements](guidance_attribution.csv)

```sh
python -m experiments.scout_refine.attribution --model build/reviewer-dependencies/scout/plant --out rerun/scout_guidance_attribution.csv
```

## Search

The refined search stores dynamics-equality multipliers from 80 synthetic combinations of longitudinal distance, yaw error and wheel speed. All 58 candidate horizons are solved offline for each combination, totaling 4,640 QPs and a 3.04 MB packaged bank for this wheel model. For eligible approach states the search interpolates the multipliers and evaluates the corresponding Lagrangian lower bound on each horizon using the current QP state and bounds. It solves the smallest remaining floor first and transfers any further dual information from the solved candidate. The feasible incumbent, lower bounds and numerical guard determine which horizons can be skipped. The original screen handles other states and model keys. [Derivation and bank reproduction](search.md)

On 256 fixed inputs from the previous turning cohort, the solvers matched every horizon, objective and wheel-target queue. Across the 192 approach inputs the original and refined searches solved 1,127 and 574 QPs, respectively. For the 64 later controls each solved 136. P95 over the per-input median of two timings fell from 22.09 to 11.64 ms across all 256 inputs. These inputs were held fixed across both methods. [Fixed-input summary](fixed_data/summary.csv)

## Decision and replay checks

Independent closed-loop arms can observe different states after their first delayed plan. For a same-input comparison, the protocol selects one release per start, arm and budget using a fixed cyclic rule. The checker re-solves its recorded QP with both implementations and compares the chosen horizon, objective and complete wheel-target queue with the recorded decision. A separate full-scan oracle checks the combined controller at releases 0 and 20 in every 50 ms rollout. It solves all 58 horizons, tests the lower bound against the solved cost of each horizon, and checks the exclusion of skipped horizons against the incumbent. Missing or failed requests are counted. [Paired comparison](run.py) · [Full-scan oracle](oracle.py)

All 384 held-out episodes and 24 diagnostic episodes reproduced their trajectories on the recorded physics stack with zero maximum state discrepancy. The same-state comparison checked all 384 sampled requests, with exact agreement in horizon, objective and wheel targets. The exhaustive audit matched all 64 requested solutions and tested 3,712 horizon bounds. [Same-state audit](heldout/same_state.json) · [Physics replay](heldout/verification.json) · [Exhaustive comparison](heldout/oracle.json)

## Reverse-order timing repeat

The first primary-budget outcomes differed even though all combined-controller requests at both budgets returned within 23 ms. We therefore repeated the reference and combined configurations on the same 32 starts with all parameters frozen, reversing the order of the 192 selected episodes. This follow-up adds timing executions on the original seeds. Each entry below is reference → combined. [Repeat protocol](repeat_protocol.md) · [Paired outcomes](repeat_data/paired.csv) · [All repeat metrics](repeat_data/summary.csv)

| Budget | Strict dockings /32 | Request P95 (ms) | On-time releases /1,280 |
| --- | --- | --- | --- |
| 50 ms | 27 → 31 | 25.93 → 17.80 | 1,280 → 1,277 |
| 100 ms | 28 → 31 | 24.84 → 17.90 | 1,280 → 1,280 |
| 20 ms, stress | 13 → 28 | 32.94 → 18.57 | 547 → 1,237 |

The one-minute host load average was 8.72 at the beginning and 8.76 at the end of the primary batch on ten logical CPUs. It rose from 9.14 to 25.28 over the repeat. At 50 ms one combined request in the repeat lasted over 200 ms and the next release was busy. The 20 ms stress counts and request timings are sensitive to the host. Across the two primary budgets in the first batch the paired gain/loss counts were 5/0 and 3/0 (two-sided exact McNemar p = 0.0625 and 0.25, unadjusted). All 192 repeat trajectories replayed with zero maximum state discrepancy. Run `make refine-repeat PYTHON=python` for a new timing batch, or `make refine-replay PYTHON=python` to replay the archives. [Repeat manifest](repeat_data/protocol.json) · [Replay check](repeat_data/verification.json)

The packaged dual bank was independently rebuilt from the synthetic grid on the pinned stack. The model key and all stored multipliers matched exactly.

## Use the combined controller

Prepare the fixed wheel model once and keep one guidance instance per docking episode. The measured benchmark uses the same two components with its deadline-aware queue installer.

```python
from dataclasses import replace
from experiments.scout_turn.closed_loop import make_template
from experiments.scout_refine.guidance import RefinedGuidance
from experiments.scout_refine.search import FastPrepared

template = make_template()
search = FastPrepared(template)
guidance = RefinedGuidance()
# Each request starts from (dock-frame x, y, yaw, left speed, right speed).
observation = (-1.2, 0.35, -0.2, 0.0, 0.0)
decision = search.plan(replace(template, x0=guidance(observation)), "screen")
horizon, wheel_targets = decision["T"], decision["queue"]
```
