# Multi-step reachable costs for constrained horizon selection

This experiment asks whether the actuator limits in a robot predictor let PACES stop before its ordinary free-prefix test, and whether the saved fixed-horizon solves repay the time spent on the bound. Each policy receives the same frozen observation, predictor, cost, time price, horizon range, and hard constraints. All selected plans are reintegrated against the original limits and converted to physical command queues.

The flight task uses eight existing hover-transfer starts at each of two time prices. The stationary 12-state predictor uses four individually bounded rotors and the original wrench mixer. The Scout Mini task uses the 24 original MuJoCo docking starts and nine prespecified moving observations from the return course, each with two wheel acceleration limits. The local parking predictor controls longitudinal displacement, heading and side-wheel speeds. The acceleration limits are experimental controller settings. These are 82 paired optimization inputs from 41 starts or observations; timing repetitions reuse the same inputs. These runs measure planning on fixed inputs. The original nonlinear flight and contact-simulation closed loops are separate experiments. [Flight model and physical limits](flight.md) · [Scout Mini model and physical limits](scout.md)

## Three requested searches and two ablations

| Search | Computation available before the next constrained arrival solve |
| --- | --- |
| Full | Solves every fixed-horizon constrained QP. |
| PACES | Uses the minimum unconstrained free-prefix cost and the earliest unseen time charge. |
| Reach | Adds multi-step reach bounds from the actuator box, physical state enclosures, and the free-prefix message. |
| Relaxed preview | Adds the optimal costs for all remaining horizons of the known model with all inequalities removed. |
| Geometry only | Uses the physical state boxes and projections of the free-prefix message. Omits the distance from the unconstrained horizon optimum to the physical sets. |

Every method that stops scans in ascending order and tests a lower bound on the minimum of the entire unread suffix. Each compares against the best reintegrated feasible cost with a strict relative guard of 1e-7 times max(1, absolute incumbent cost). The QP minimizes the same objective under the same inequalities for every method. We move its numerical control 1e-8 of the way towards the feasible zero-input trajectory and reintegrate it. The runner checks feasibility before accepting the cost and compares the selected physical queues to 1e-9. Exact-arithmetic guarantees apply to the stated linear quadratic problems. The QP solver and the online tests operate in binary64.

## Paired results

Across 82 inputs the five policies selected the same horizons and physical queues within the comparison tolerance. Full, PACES and Reach scanned 4,920, 3,635 and 3,309 stages, respectively. All statistics below use the same 41 starts or observations at two settings each.

| Task | Paired inputs | Extra stages saved by Reach over PACES | Paired median latency saving (ms) | Inputs faster with Reach |
| --- | ---: | ---: | ---: | ---: |
| Quadrotor hover capture | 16 | 23 | −8.60 | 5 |
| Scout from docking starts | 48 | 276 | +2.80 | 26 |
| Scout from moving observations | 18 | 27 | −3.21 | 0 |

The preview of every unconstrained optimal cost used 3,586 stages. Reach saved 277 further constrained solves on 31 inputs, including 272 solves on docking starts. The two previews stopped at the same stage on all 18 moving inputs. Geometry alone used 3,372 stages. Its docking P50 was 116.96 ms, versus 119.60 ms for the full Reach method, illustrating the price of the additional lower-bound calculation. The overall paired median latency saving versus PACES was −2.87 ms. [Raw requests](data/requests.csv) · [Aggregate timings](data/summary.json) · [Per-input counts and timings](data/paired.csv) · [Ablations](data/ablation.json) · [Paired figure](../../presentation/supplementary/multistep_reach.pdf)

## How the multi-step bound is obtained

For each horizon T obtain a nominal trajectory from the unconstrained stationary Riccati recursion. At its optimum the first-order term in a control perturbation vanishes. Thus the cost of **every** feasible trajectory equals the relaxed optimum plus half the sum of squared deviations of its states, controls and terminal state from the nominal trajectory, weighted by their respective objective matrices. Each deviation is at least the squared distance from the nominal point to an enclosing reachable box. We can add these individual lower bounds even when their closest points belong to different trajectories. The implementation computes a lower correction for the first-order residual of the numerical rollout by minimizing the inner product of its control gradient with the control displacement over the actuator box. [Cost expansion and implementation](actuator_floor.py)

For flight, each state projection after k steps has motor contribution with radius proportional to the sum of the one-norms of the rows of B, AB, …, A^(k−1)B. B includes the joint thrust and torque mixer. For the vehicle, the integrated speed intervals of the two wheels bound longitudinal motion and heading. Intersecting with the wheel-speed limits at each step incorporates both speed and acceleration. The fixed-model platform checks validate all 5,856 flight and 24,156 Scout coordinate intervals against independent rational arithmetic. [Flight check](flight.py) · [Scout check](scout.py)

Two additional bounds use the same enclosures. Let c_k and p_k be lower bounds on running and terminal state costs obtained from the initial-state reach boxes, C_k be the accumulated c through step k−1, and b_j the PACES free-prefix lower bound. For any cut j≤t and any arrival T>t, the running cost is at least b_j+C_T−C_j. Maximizing the prefix term over the available cuts gives the floor max_{j≤t}(b_j−C_j)+min_{T>t}(C_T+p_T+wT). Disjoint pieces of the trajectory pay each term once.

Alternatively, start from the current message x_t=μ+Sz with prefix cost at least b_t+‖z‖²/2. For each remaining arrival horizon, map the possible future input contributions into boxes for its weighted running and terminal residuals. At z=0 let e_i be the vector from the origin to the nearest point in residual box i, put D=Σ‖e_i‖² and h=Σ e_iᵀH_iA^i, with H_i the corresponding running or terminal factor. The projection inequality gives Σ e_iᵀresidual_i≥D+hSz. Cauchy–Schwarz and minimizing over z give an excess of D²/[2(D+hSSᵀhᵀ)], interpreted as zero when D=0. The joint projection and the terminal-only projection supply separate lower bounds; we take the larger for each horizon. Bounds paying overlapping portions of the cost are combined by taking their maximum. [Projected bound](projected.py) · [Independent least-squares comparisons](test_projected.py)

## Timing and reproduction

Use the pinned experiment dependencies from the repository root.

~~~sh
python -m pip install -r requirements_experiments.txt
make reach PYTHON=python
~~~

The Make target uses the frozen binary64 model coefficients in `data/inputs.npz`, with an input hash for every request. To rebuild all 82 inputs from the original observations and model code, run `python -B -m experiments.multistep_reach.run --out rerun/reach_from_logs` without the input-bank option. Both paths build and solve fresh optimization problems.

The runner performs five rotations on every input, placing each of the five methods in each timing slot exactly once. Each rotation shuffles the case order with a recorded seed rule. BLAS and Clarabel are single-threaded. All methods use the same observation-independent sparse matrix templates. The timer starts at the prepared predictor input and ends with the verified physical command queue. It includes per-request reach enclosures and any all-horizon model preview, QR updates, every new Clarabel solver instance, numerical QP solve, and control reintegration. Reading the input archives, initializing the common fixed-model templates, and the disjoint warmup are outside the timer. No fitted costs, previous sparse numeric factorization, or solved future candidate are imported into another request. These workstation timings exclude sensing, network delay, actuator delivery, and physics simulation.

K is the last constrained scan stage. The number of solved constrained QPs is K−T_min+1. Full-model lookahead performs additional inexpensive model computations through the cap, all charged to latency. K therefore measures how far the constrained scan goes; it is not a count of all model operations. Per-input medians across rotations precede all reported group percentiles. The difference of two group medians and the median of within-input latency differences answer different questions.

The archive contains the settings, all request timings and input hashes, the full candidate curves, the lower bounds evaluated by each policy, the paired reductions, and the ablations. Run `make reach-check PYTHON=python` for the independent oracle tests, reach enclosures and archived stopping decisions. The individual checks and figure renderer are available below.

~~~sh
python -B -m experiments.multistep_reach.ablation --data experiments/multistep_reach/data --out rerun/reach_checks
python -B -m unittest experiments.multistep_reach.test_projected experiments.multistep_reach.test_actuator_floor
python -B -m experiments.multistep_reach.flight
python -B -c 'from experiments.multistep_reach import scout; print(scout.audit_envelope())'
python -B -m experiments.multistep_reach.figure --data experiments/multistep_reach/data --out rerun/reach_figure
~~~
