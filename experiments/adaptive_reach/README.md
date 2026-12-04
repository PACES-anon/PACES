# Selecting when to evaluate the multi-step reach bound

At each planning request, adaptive PACES either uses the ordinary PACES certificate or also evaluates the actuator-aware reach bound. Both branches optimize the same constrained horizon problem. The practical question is whether a stronger lower bound saves enough constrained QP solves to repay its evaluation cost.

## Reproduce the comparisons

Run these commands from the repository root. The fixed-input experiment needs NumPy, SciPy and Clarabel. The Scout plant additionally needs MuJoCo and the converted official robot model.

~~~sh
python -m pip install -r requirements_experiments.txt -r requirements_reviewer.txt
make adaptive-check PYTHON=python
make adaptive PYTHON=python ADAPTIVE_OUT=rerun/adaptive_reach
~~~

`adaptive-check` checks the cache, regenerates the held-out inputs and reproduces the paired table and summary from archived timings. The fixed-input runner uses five methods, counterbalances their order, and writes fresh request timings and a figure to `ADAPTIVE_OUT/heldout`. Supply a fresh output root to start another timing batch. To compare the numerical inputs in a completed run with the observations and recompute the published gate counts, run the following lightweight audit.

~~~sh
python -m experiments.adaptive_reach.input_audit --inputs rerun/adaptive_reach/heldout/inputs.npz
~~~

To prepare the Scout model and run delay-coupled docking, use the commands below. `ADAPTIVE_OUT` defaults to `rerun/adaptive_reach` and `SCOUT_MODEL` to `build/reviewer-dependencies/scout/plant`. The model preparation command downloads the pinned upstream files on first use. An existing model that passes the manifest checks can be supplied directly. [Model provenance and conversion](../scout_mujoco/model/README.md)

~~~sh
python experiments/scout_mujoco/model/prepare.py --source build/reviewer-dependencies/scout/source --out build/reviewer-dependencies/scout/plant
make adaptive-loop PYTHON=python ADAPTIVE_OUT=rerun/adaptive_reach SCOUT_MODEL=build/reviewer-dependencies/scout/plant
make adaptive-replay PYTHON=python SCOUT_MODEL=build/reviewer-dependencies/scout/plant
~~~

The new docking run writes and verifies its own episodes in `ADAPTIVE_OUT/closed_loop`. The `adaptive-replay` target independently verifies the published docking episodes and both fixed-input source routes on the supplied plant. To regenerate the **fixed-input** study's two source trajectories and 24 parking observations, run the following commands. The second command independently applies the recorded wheel commands from reset and checks the observed state at every control release.

~~~sh
python -m experiments.adaptive_reach.generate_observations --model build/reviewer-dependencies/scout/plant --out rerun/adaptive_observations
python -m experiments.adaptive_reach.input_audit --observations rerun/adaptive_observations --model build/reviewer-dependencies/scout/plant
~~~

## Results on identical planning inputs

Eight quadrotor starts each use two time prices. Twenty-four new Scout parking starts each use two acceleration limits. Two further complete simulated Scout routes each contribute five moving observations at both acceleration limits. These give 42 distinct observed states and 84 planning inputs. All five searches selected the full-scan horizon on every input. Across the 2,100 recorded requests the maximum observed differences in objective and physical command queue and the maximum measured constraint violation were all zero. [Input bank](data/inputs.npz) · [Raw requests](data/requests.csv) · [Gate and held-out design](design.md)

| Task | Inputs | Gate enabled | Stages, full | Stages, PACES | Stages, always-on reach | Stages, adaptive | Paired adaptive saving over PACES (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Flight to hover | 16 | 0 | 960 | 834 | 808 | 834 | +0.27 |
| Scout parking | 48 | 22 | 2,880 | 2,651 | 2,361 | 2,379 | +0.72 |
| Scout moving | 20 | 0 | 1,200 | 186 | 159 | 186 | +0.07 |
| All | 84 | 22 | 5,040 | 3,671 | 3,328 | 3,399 | +0.20 |

For parking, adaptive PACES retained 272 of the 290 extra stage savings available from always-on reach (93.8%). It was faster than ordinary PACES on 35/48 inputs. Within the 22 inputs where the frozen gate enabled the extra bound, 21 were faster and the paired median saving was 14.88 ms. Across **all 48** parking inputs the paired median was 0.72 ms, with a start-cluster bootstrap 95% interval of [0.27, 11.53] ms. The gate used ordinary PACES for all 16 flight and 20 moving inputs, so their timing differences occurred on identical scan depths. The flight interval was [−0.25, 0.67] ms. The moving inputs came from two complete routes and support a descriptive comparison. [Per-input counts and timings](data/paired.csv) · [Summary and intervals](data/summary.json) · [Source observations](observations/protocol.json)

## Bound evaluation and first-use cost

The two always-on implementations both scanned 3,328 stages. The cached implementation stores model-dependent trajectory, adjoint and projection operators. It rebuilds observation-dependent bounds at every request. Each cached model has its own predictor, cost, actuator limits and horizon range. [Prepared planner](planner.py) · [Actuator-bound implementation](../multistep_reach/actuator_floor.py)

| Five-way comparison, 84 inputs | Total stages | Planning P50 (ms) | Planning P95 (ms) | Bound P50 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Full scan | 5,040 | 65.76 | 115.06 | 0.00 |
| PACES | 3,671 | 64.04 | 105.51 | 1.11 |
| Always-on reach, uncached | 3,328 | 52.22 | 110.19 | 5.50 |
| Always-on reach, cached | 3,328 | 49.78 | 107.96 | 4.14 |
| Adaptive PACES, cached | 3,399 | 53.50 | 103.36 | 1.15 |

For always-on reach, the median **within-input** saving from caching was 1.49 ms for bound evaluation and 1.44 ms for the entire request. The adaptive gate itself took a median of 3.21 µs. In a separate cold-start experiment, the first always-on query built the reach cache in 2.65 ms. Including that build, its median bound time was 7.60 ms and its total request time was 68.87 ms. The immediate repeat on the same model and state took 5.05 ms for the bound and 67.99 ms overall. The common sparse QP template setup took 40.84 ms once per prepared instance and preceded both request timers. These cold-start figures are medians across three first/repeat pairs for each of four model configurations. [Cold and warm requests](data/cold.csv)

The request timer starts with a prepared planning input and ends after recovery and validation of the physical control queue. Gate execution, bound evaluations, constrained solves and reintegration all count. Common template setup and disjoint warmup precede the fixed-input timing rotations. The benchmark used one numerical thread on arm64 macOS. Every method occupied each of the five execution slots once per input. First take the median over the five timings of a method on one input, then summarize these 84 medians for the table. A paired saving subtracts adaptive from PACES on each input before taking the group median. The bootstrap resamples whole starts, keeping both settings together, for 10,000 draws. The archive also reports the P95 over individual requests. Stage counts sum the last stage scanned, once per input. The number of constrained QPs on an input is its last scanned stage minus its first candidate horizon plus one. [Timing protocol](data/protocol.json) · [Aggregation code](summarize.py)

## Gate and closed-loop scope

The extra bound is enabled for the six-state Scout stop predictor when wheel speeds are at most 20% of their limit, the smaller of the translation and rotation wheel travel demands is at most 7.5% of the larger, and estimated rest-to-rest travel time falls within 25–65% of the prediction window. These thresholds were fixed on the original 82 development inputs before generating the new observations. The timing advantage measured for predominantly straight or rotational docking requests depends on this model, input distribution and runtime. The certificate in either branch applies to the stated stationary constrained planning problem. [Frozen decision rule](gate.py) · [Development diagnostics and input protocol](design.md)

The separate closed-loop experiment issues requests every 200 ms, uses 50 and 100 ms deadlines, and tests eight further starts. The plant continues with the preceding queue while each planner computes. Late results are discarded. Consequently even methods that return identical commands on an identical observation can follow different closed-loop trajectories. The archived outcomes include per-budget docking success, final displacement and heading error, and the latency and delivery status of individual requests. [Closed-loop protocol](closed_loop_protocol.md) · [Closed-loop summary](closed_loop_data/summary.csv) · [Per-episode outcomes](closed_loop_data/per_episode.csv)

## Deadline-coupled docking outcomes

Each row covers eight new starts and 320 releases. Terminal acceptance requires position within 0.12 m, heading within 0.15 rad, body speed within 0.15 m/s and yaw rate within 0.15 rad/s. Strict success also requires zero planning errors during the episode. The simulator continues moving while the planner is running. All four methods use the same limits and delivery policy.

| Budget | Search | On time / late / error | Request P50 / P95 (ms) | Final position (cm) / heading (rad), medians | Terminal / strict successes |
|---|---|---:|---:|---:|---:|
| 50 ms | Full scan | 38 / 282 / 0 | 64.74 / 89.44 | 149.81 / 0.2082 | 1 / 1 |
| 50 ms | PACES | 80 / 240 / 0 | 63.51 / 106.36 | 149.81 / 0.0892 | 2 / 2 |
| 50 ms | Always-on cached Reach | 149 / 160 / 11 | 48.77 / 106.00 | 82.49 / 0.0050 | 4 / 2 |
| 50 ms | Adaptive Reach | 146 / 165 / 9 | 50.93 / 93.49 | 83.12 / 0.0052 | 4 / 2 |
| 100 ms | Full scan | 282 / 0 / 38 | 40.31 / 62.00 | 5.95 / 0.0021 | 7 / 2 |
| 100 ms | PACES | 277 / 2 / 41 | 0.20 / 62.16 | 5.54 / 0.0015 | 7 / 2 |
| 100 ms | Always-on cached Reach | 282 / 0 / 38 | 0.62 / 29.04 | 5.52 / 0.0016 | 7 / 2 |
| 100 ms | Adaptive Reach | 283 / 0 / 37 | 0.20 / 47.08 | 5.84 / 0.0015 | 7 / 2 |

All releases found the preceding planner idle. At 50 ms, adaptive Reach delivered 66 more plans than PACES and reduced median final displacement from 1.50 to 0.83 m. Both met the strict success criterion on two starts. At 100 ms, all four methods met terminal tolerances on seven starts, and six episodes per method encountered a rejected request. The logged request latencies include the time to return errors. They are specific to this host and the states each controller visited. Individual releases on a trajectory are correlated. [Per-episode outcomes](closed_loop_data/per_episode.csv) · [Request and endpoint replay](closed_loop_data/verification.json)

Of 174 rejected requests, 46 were explicit initial wheel-speed domain rejections and 128 were strict numerical checks on reintegrated candidate controls or states. Measured initial wheel speed exceeded 0.75 m/s on 159 of these requests, including 113 numerical rejections. The other 15 numerical rejections occurred with measured speeds inside the limit. Across the numerical rejections the reported deviations ranged from 2.44e−13 to 1.61e−10. The largest measured wheel speed on a rejected request was 0.75671 m/s. Episode logs retain the observed states, exceptions, installation times and delivered commands. Independent event-list replay exactly reproduced all 2,560 release states and the 64 endpoints on the recorded software stack. [Failure diagnostics](closed_loop_data/diagnostics.json) · [Archived events](closed_loop_data/episodes.jsonl.gz)
