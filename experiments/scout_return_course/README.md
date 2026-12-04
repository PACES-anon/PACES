# Scout Mini slalom and return to dock

One simulated standard-wheel AgileX Scout Mini follows a closed planar course from rest. The outbound lane changes curvature through an S-bend, the vehicle turns back at the right-hand end, then approaches its original dock through a separate return lane. The route is an open-floor tracking task. Its geometry is prescribed, with no obstacles, gates or contact-avoidance requirements. Results concern this one deterministic course and the specified MuJoCo model.

## Model and feedback

The four-wheel contact simulation uses the same pinned AgileX geometry, inertial model, wheel drives, ground contact parameters and 2 ms physics step as the [Scout Mini docking benchmark](../scout_mujoco/model/README.md). The release script checks the compiled MJCF and mesh hashes against the project manifest. The contact simulator supplies chassis position, orientation, velocity and wheel encoder rates. Simulated observations are noiseless.

A periodic cubic spline interpolates the 19 route knots (plus the repeated start) listed in [run.py](run.py). Its tangent supplies yaw. The time law slows the reference in high curvature and imposes acceleration-limited launch and capture. A finite-duration reference lap takes 50.5 s, followed by 4.0 s at the start pose with zero reference speed. Both controllers receive the same reference, and their predicted chassis uses the calibrated 0.98 m effective steering width and 0.10 s wheel lag from the docking protocol.

At each 0.10 s release the controller measures the five-component state, computes its tracking error in a locally unwrapped heading chart, and linearizes the existing nonlinear predictor around the upcoming nominal states and feedforward controls. The affine tracking model includes the discrete nominal dynamics residual. The stage, terminal, control and time weights and horizons 6–60 are shared. Both methods use the same forward square-root horizon evaluator and recover the selected local control by a backward Riccati pass. Only the stopping rule changes. The tanh motor-command map enforces the same 0.75 m/s side-wheel target limit in execution. Each sampler requests stage Jacobians on demand.

PACES and Full QR drive fresh copies of the contact plant from the same reset, holding the first wheel command to the next release. This experiment installs each new command at its release and isolates search work and trajectory tracking. For computation and queueing delay coupled to robot motion see the [timed paired docking experiment](../scout_mujoco/PROTOCOL.md).

## Archive

| Single-run quantity | Full QR | PACES |
| --- | ---: | ---: |
| Replans | 545 | 545 |
| Requested stage Jacobian pairs | 32,700 | 9,333 |
| Position tracking RMS, including terminal hold | 2.75 cm | 2.75 cm |
| Final displacement from starting dock | 2.735 cm | 2.735 cm |
| Final absolute heading error | 0.0157° | 0.0157° |
| Final planar speed | 0.00000469 m/s | 0.00000469 m/s |

The two runs agreed on all selected horizons and first commands. Their actual paths were identical on this host. Search work fell by 71.46%. At the release nearest the first half of the course from below, 25.2 s, both selected 19 steps and PACES read 29 of the 60 stages. Each candidate cost at this release was independently checked by backward gains and forward rollout. No timing speedup is inferred from stage counts.

The executed route covered 21.89 m. The vehicle passed the rightmost turn at 26.5 s traveling at 0.367 m/s, compared with a peak of 0.584 m/s on the route. Final absolute yaw rate was 0.000154 rad/s. Both runs satisfied the same position, heading, chassis speed and yaw-rate thresholds used in the docking protocol at their 54.5 s endpoint.

- [PACES poses](data/prefix.csv) and [full-scan poses](data/full.csv) record each chassis position and roll, pitch and yaw at 0.05 s intervals, the four wheel angles, the time-matched reference, and physical velocity. Length is the sum of the 1,090 planar segment lengths. Terminal displacement is relative to the prescribed starting dock.
- [PACES replans](data/prefix_queries.csv) and [full scans](data/full_queries.csv) record each selected integer horizon, number of visited stages, objective and first wheel commands. A fresh contact-plant replay verifies the saved command sequence and observations.
- [Mid-course certificate](data/certificate.csv) and [summary](data/summary.json) provide the 55 time-indexed candidate costs for that release and the whole-run aggregates.

The accompanying [pose figure](../../figures/scout_return_course.pdf) samples the recorded chassis positions and headings by distance. Its 64° orthographic camera uses the official Scout Mini geometry, settled ride height and fixed wheel phase. The pose CSVs retain the dynamic chassis tilt and individual wheel rotations.

## Reproduce

From the repository root, use the [official model preparation instructions](../scout_mujoco/README.md#reproduction) and the experiment Python dependencies.

```sh
python -m pip install -r requirements_experiments.txt mujoco==3.10.0
python -B experiments/scout_mujoco/model/prepare.py --source build/scout_source --out build/scout_plant
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
python -B experiments/scout_return_course/run.py --model build/scout_plant --out rerun/scout_return_course
```
