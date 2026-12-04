# Motor-bounded closed-loop flight on an inclined figure eight

This deterministic simulation accompanies Fig. 1. A four-motor quadrotor follows one time-indexed reference lap and settles to hover. Each controller replans every 0.20 s using the current simulated position, velocity, attitude and body rates. A lateral acceleration of 0.35 m/s² between 3 and 4 s acts on the execution plant and is absent from all planning models. The simulator applies each plan immediately. The experiment measures model evaluations and tracking in simulated time.

## Reference, dynamics and controller

For time in seconds, let $u=\mathrm{clip}(t/10,0,1)$ and $\phi=2\pi(10u^3-15u^4+6u^5)$. The reference position in metres is

$$
x=-3\cos\phi,\qquad y=1.5\sin(2\phi),\qquad
z=2.25+0.4x+0.55\sin\phi .
$$

The reference velocity is the analytic derivative. Both endpoints have zero velocity. The reference returns to the initial position at 10.0 s and remains there for 0.8 s. Its two central branches cross in horizontal projection at different altitudes. All three simulations start at rest in the same position. There are no obstacles.

The physical plant is the pinned HOP tutorial's 12-state nonlinear quadrotor discretized at 0.05 s. The thrust on each rotor is $mg(1+\tanh u_i)/4$, bounded between 0 and 4.905 N. The motor mixer, masses, drag and gravity are shared with the [motor-limited flight experiment](../bounded_quad/README.txt). At each release the controller shifts to a tracking-error coordinate: its state is the physical state minus the reference state, augmented by a clock measured relative to a preview time 1.5 s ahead (capped at the end of the reference lap). The clock has deterministic dynamics. An extra terminal weight on it penalizes endings far from the preview time. The planner scans integer horizons 6 through 60, using four nonlinear iLQR passes, a time price of 0.2 per stage, and a fresh hover-input initialization. Only the first four commands are applied, then the simulator sends a new observation.

PACES and Full QR use the repository's same QR-iLQR routine, toggling only its stopping rule. Full HOP independently calls the original upstream `ddp.solve_hop`, including its LFT horizon search and line search. All methods share the motor-bounded dynamics and Jacobian routine. The 12-state body and motor derivatives are analytic. A symmetric difference computes the time derivative of the known reference for the extra clock column. A wrapper records upstream search and line-search results without modifying them. The physical plant is independently rolled out under each controller, including the lateral disturbance. Each release verifies that the number of linearizations actually requested equals the sum of observed scan lengths. Solver latency, hardware and collision avoidance are outside this experiment.

## Recorded results

| Quantity | PACES | Full QR | Full HOP |
| --- | ---: | ---: | ---: |
| Feedback releases | 54 | 54 | 54 |
| Actual model Jacobian pairs | 5,940 | 12,960 | 12,960 |
| Position tracking RMS (cm) | 2.69 | 2.69 | 2.69 |
| Displacement from start at 10.0 s (mm) | 2.435 | 2.435 | 2.435 |
| Displacement from start at 10.8 s (mm) | 0.962 | 0.962 | 0.962 |

The independently executed states, commands, and selected horizons agreed on this machine. At 5.0 s, the midpoint of the scheduled lap, the last accepted local solve chose 27 steps, certified the choice after 29 steps and left 31 longer candidates unread. The cost curves are for this local tracking subproblem. Independent backward Riccati solves and forward rollouts for all 55 candidate horizons agreed with the archived QR endpoint costs to $7.11\times10^{-15}$. The physical flight continues after certification.

The trajectory covered 19.05 m and attained 4.44 m/s. Altitude rose from 1.05 m at the left-hand start to 3.45 m at the rightmost point. Linear interpolation of the recorded segments places the horizontal crossing at $(0.010,0.030)$ m at 3.597 and 6.405 s, with altitudes 2.809 and 1.706 m, respectively. Individual motor thrusts ranged from 1.94 to 3.32 N. The position tracking error in the pose tables is the Euclidean distance to the time-matched reference.

## Reproduce

From the repository root, install its experiment dependencies and supply the HOP checkout pinned to commit `6efd35e2b468b1e4e07f1c177b15129a9d56516f`.

```sh
python -B experiments/inclined_flight/run.py --hop upstream_hop --out rerun/inclined_flight
```

Each of the three pose CSVs in [data](data/) contains 217 executed observations, 216 applied four-motor commands and thrusts, time-matched reference coordinates, and the applied lateral disturbance. The final observation has no subsequent command. `prefix.csv`, `full.csv` and `hop.csv` denote PACES, Full QR and Full HOP. Each controller has a release log with its attempted and accepted horizons, actual Jacobian counts and selected nonlinear cost. [certificate.csv](data/certificate.csv) contains the independent full scan of the plotted fixed local model. [summary.json](data/summary.json) records geometry, tracking, all objective weights and cross-method checks. The executable also replays the entire physical trajectory from its applied motor commands and cross-checks sampled derivative matrices against finite differences.
