# Candidate-wise horizon screening on Scout Mini

Four starts in the preceding 50 ms docking experiment received no command for the entire eight seconds. The recovery-enabled adaptive search returned valid plans, but each request required 52–58 constrained QPs. Across these starts the per-episode median request latency ranged from 57.8 to 78.1 ms. Their selected initial horizons were 28–32. The current experiment changes the horizon search while keeping the recovered QP solver, state estimator input, physical wheel limits, target, docking tolerances and queue installation policy fixed. [Source observations and per-start timings](frozen/previous_starts.csv) · [Closed-loop protocol](protocol.md)

## Reproduce

Run from the repository root with the pinned experiment and simulation dependencies. On the measurement host the experiments used Python 3.13, single-thread numerical libraries and the official, converted Scout Mini MuJoCo model. The two timing commands use a fresh output directory for each new batch. Model construction and warmup are reported separately from per-request and first-installation latency.

~~~sh
python -m pip install -r requirements_experiments.txt -r requirements_reviewer.txt
make screen-check PYTHON=python
make screen PYTHON=python SCREEN_OUT=rerun/scout_screen
python experiments/scout_mujoco/model/prepare.py --source build/reviewer-dependencies/scout/source --out build/reviewer-dependencies/scout/plant
make screen-loop PYTHON=python SCREEN_OUT=rerun/scout_screen SCOUT_MODEL=build/reviewer-dependencies/scout/plant
make screen-replay PYTHON=python SCOUT_MODEL=build/reviewer-dependencies/scout/plant
~~~

The planner is available as `ScreenPrepared(case, scout).plan(case, "screen")`. The reported `qps` counts candidate QPs actually solved. The search visits horizons out of order. The maximum visited index `K` can equal the cap even when very few QPs were required. [Implementation](planner.py)

## How one QP can rule out other horizons

All searches use the same feasible incumbent and command validation procedure for each QP they solve. For a given horizon, temporarily retain the physical boxes and fixed initial state and relax its dynamics equalities. Adding the equality residuals times any multiplier vector leaves the objective unchanged on every dynamically feasible trajectory. Minimizing this Lagrangian over the boxes therefore gives a lower bound. With diagonal running, input and terminal weights the minimization separates by step and coordinate. A shorter horizon can use a prefix or a terminal segment of the multiplier sequence from an already solved horizon. A longer horizon can pad the sequence. The first state remains the current measured state in every bound. [Dual evaluation](dual.py)

The screen starts at the shortest horizon if a cheap time-cost test suggests it can settle the search. Otherwise it solves the maximum horizon first to obtain a full-length multiplier sequence. It combines the transferred dual bounds with the static reachable-set bounds, solves an unresolved candidate with lowest bound, and stops when every challenger is excluded. It performs up to three multiplier transfers and applies a floating-point comparison margin. Ties are resolved in favor of the earliest horizon. The full selected queue is checked before delivery. The fixed-model tables are reusable but each request starts its horizon search from the new observation. Numerical agreement on the full input bank and exact rational certification on selected starts are reported separately below.

## Evaluation design

The paired test uses 237 distinct model and state pairs. It includes 161 distinct previous rejection inputs, 68 ordinary Scout controls and eight prior release-zero cases. Four rotations put each of the four methods in every timing slot on each input. The static screen uses per-candidate bounds and visits the smallest-bound candidate first. The transferred screen also uses the long-horizon pivot. A separate work-count replay disables transfers while retaining the same first pivot, to measure how many QPs the multipliers remove independently of pivot selection. All timing measurements count the full request, including screening, solver execution, numerical recovery and command validation. [Fixed-input protocol](paired_protocol.md) · [Frozen inputs](frozen/inputs.csv)

The closed-loop benchmark compared the recovered full scan, recovered adaptive PACES and PACES with candidate-wise screening. The 50 ms deadline was the primary condition, and 100 ms the secondary one. The 8 diagnostic starts and 16 prospective starts were kept separate. The first window begins after controller preparation. A plan completed in time is installed on the next 2 ms physics tick. A late plan is discarded while the previous command queue continues to drive the plant. At 8 s, strict docking requires zero planning errors and position, heading, body speed and yaw rate within 0.12 m, 0.15 rad, 0.15 m/s and 0.15 rad/s, respectively.

## Results on the same observations

All four searches matched the exhaustive horizon, objective and physical motor queue on 237/237 inputs (3,792 timed requests). For each input, take the median of its four times, then summarize the 237 medians. The QP count sums each input once. Warm request latency includes calculation of all lower bounds. [Per-input comparisons](paired_data/paired.csv) · [Construction and first query](paired_data/setup.csv) · [Raw request times](paired_data/requests.csv)

| Method | Total QPs | Median QPs | Latency P50 / P95 (ms) |
|---|---:|---:|---:|
| Recovered full scan | 13,746 | 58 | 183.67 / 226.85 |
| Recovered adaptive PACES | 8,136 | 32 | 63.74 / 233.94 |
| Static candidate bounds | 3,833 | 16 | 36.06 / 160.34 |
| Candidate bounds and transferred duals | 1,207 | 6 | 19.01 / 30.32 |

Of the 13,746 candidate horizons, screening eliminated 12,539. Against recovered adaptive PACES it saved 85.2% of QPs, and 209/237 inputs had lower median measured latency. The median of the within-input latency savings was 45.29 ms. In the same-pivot ablation, static bounds required 4,044 QPs and transferred duals required 1,207. The offline ablation reports work counts. The static screen's 3,833 in the measured comparison includes its own minimum-bound-first pivot choice. Every returned queue was independently replayed from measured wheel speeds with zero physical bound excess. [Same-pivot ablation](paired_data/ablation.json) · [Numerical audit](paired_data/summary.json)

The floating-point online test uses comparison guards. For each of the four previous no-delivery starts an offline exact rational audit checked the fixed binary64 predictor. It reconstructed a feasible upper bound from the returned queue without any command adjustment and a strictly larger lower bound for every rival. The audit recomputes multipliers only at visited QP horizons. It may also use the fixed-model Riccati maps, exact reachable boxes and transferred multipliers at unsolved horizons. The smallest rival margin across these four checks exceeds 0.00219 in objective units. [Exact certificates](paired_data/certificates.json) · [Independent rational calculation](certify.py)

| Diagnostic seed | Horizon selected | QPs solved out of 58 | Strictly excluded rivals |
|---|---:|---:|---:|
| 9900 | 29 | 6 | 57 / 57 |
| 9901 | 32 | 6 | 57 / 57 |
| 9904 | 28 | 6 | 57 / 57 |
| 9906 | 31 | 5 | 57 / 57 |

## Measured delivery and strict docking

Each row reports the 16 fresh starts. Every method was independently retimed and controlled its own copy of the plant. The first-release count requires completing within budget and installing the queue at the eligible physics tick; the 50 ms and 100 ms boundaries are both on a tick. The whole-episode latency percentiles include every timed request. The fixed-input and closed-loop batches ran at different times on a shared development machine and cover different state distributions. Compare methods within a batch. [All 144 episode outcomes](closed_loop_data/per_episode.csv) · [Times and outcomes by approach family](closed_loop_data/families.csv)

| Deadline | Method | First release on time | Strict docking | On time / releases | First-request P50 (ms) | All-request P95 (ms) | Final position median (cm) |
|---|---|---:|---:|---:|---:|---:|---:|
| 50 ms | Adaptive PACES | 6/16 | 6/16 | 235/640 | 60.85 | 85.98 | 151.59 |
| 50 ms | Full scan | 1/16 | 3/16 | 95/640 | 64.11 | 81.15 | 152.82 |
| 50 ms | Screened | 16/16 | 13/16 | 640/640 | 8.45 | 8.22 | 4.21 |
| 100 ms | Adaptive PACES | 16/16 | 13/16 | 640/640 | 60.00 | 70.12 | 3.88 |
| 100 ms | Full scan | 16/16 | 13/16 | 638/640 | 66.32 | 74.07 | 3.30 |
| 100 ms | Screened | 16/16 | 13/16 | 640/640 | 8.27 | 8.13 | 4.38 |

With a 50 ms deadline, ten previously missed first releases and seven additional strict successes were gained on matched fresh starts against adaptive PACES. No previously successful start lost strict success. The median time to installation of the first queue with screening was 10 ms, measured from the initial planning observation after startup. Its controller took 36.27 ms to construct and its two warmup requests took 7.52 and 2.30 ms. Ten of the 16 baseline episodes received no plan over their full eight seconds. [Timing and startup manifest](closed_loop_data/protocol.json) · [Seed-paired figure](../../presentation/supplementary/scout_screen.pdf)

The remaining three 50 ms failures (10102, 10106 and 10109) each received 40/40 plans on time. At the endpoint their position errors were 22.26, 19.42 and 21.43 cm and heading errors were 1.255, 0.758 and 1.076 rad. They were two right and one left approach. At 100 ms each method achieved 13/16 strict successes. These observations locate a residual turning and capture problem in the common predictor/controller. Independent event replay recovered the 144 trajectories and all 5,760 releases with zero maximum state discrepancy on the pinned software stack. Endpoint errors concern the simulated contact plant. Onboard compute and physical docking remain untested. [Grouped results](closed_loop_data/summary.csv) · [Replay check](closed_loop_data/verification.json)
