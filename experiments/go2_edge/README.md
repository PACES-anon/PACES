# Go2 companion-computer course experiment

The Jetson Orin NX runs the planner, validates each queue and installs it for a local 5 ms consumer. The consumer drives a 12-joint MuJoCo model at a 2 ms physics step. The live robot's actuator interface is disabled. The isolated process has a private network namespace, synthetic device nodes and no ROS, DDS, CAN or serial connection. Read-only Jetson telemetry runs separately on the host.

## Tasks and methods

[The protocol](protocol.json) lists ten paired initial poses, the method order and the route gates. Full, PACES and fixed N=10 each run the same 35 s S course ten times, with one request every 200 ms. The controller must visit eight gates in order, end within 0.20 m of the target and stay upright. Geometric cross-track RMS uses the closest point on the course polyline at each sample. Each unsuccessful trial retains its final segment and reason.

The Go2 planner selects a queue of body-frame longitudinal, lateral and angular velocities. The finite horizon grid is 4, 6, 8, 10, 12, 16 and 20 steps at 50 ms per step. Each candidate uses the same box-constrained, three-variable tracking QP with a four-step velocity ramp. Full evaluates every candidate. PACES minimizes the common prefix cost and adds the smallest unvisited horizon's time penalty. A strict bound above the best feasible cost certifies stopping. Candidate solves and auxiliary prefix solves are counted separately. [Planner](plan.py)

The queue drives both the gait's body target and its foot-placement targets. A [shared gait adapter](GAIT.md) shapes the three command axes. Every 2 ms record includes the consumer command, gait target, joint commands, resulting torques and observed state. The model's joint and torque limits are checked during analysis.

## Reproduce the run

Use the registered [Go2 model manifest](../../figure_source/platforms/go2_assets.json), [gait source](../../figure_source/platforms/go2_contact.py) and the frozen code hashes distributed with the result archive. The tested runtime is aarch64 CPython 3.12.15, MuJoCo 3.10.0, NumPy 2.4.4 and SciPy 1.17.1. The package URLs and checksums are in the [ARM runtime manifest](../onboard_three_arm/agx_orin64gb/deployment/download-origins.json).

The board kit root contains `python/bin/python3`, `model/` with the registered MJCF and assets, `figure_source/platforms/`, `experiments/go2_edge/`, `sources.sha256`, and a writable `evidence/` directory. The experiment uses CPU 4 for the physics/consumer and CPU 5 for planning. Start from the kit root in a fresh results directory.

```sh
sh experiments/go2_edge/run_board.sh
```

The driver checks the dataset hashes, validates isolation, performs a one-second instrumentation check, runs the registered trials in order, records telemetry, and replays the measured logs after timing finishes. The numerical audit independently solves each recorded input against the entire grid and checks each complete queue. The physics replay reconstructs queue selection, all twelve applied joint torques, velocities and positions from the logged installation and consumption times.

`evidence/report/requests.csv` contains the monotonic state, planner, validation, installation and consumption timestamps. The 5 ms installation hit rate includes every scheduled release. Installation and first use have distinct timestamps. `evidence/report/runs.csv` gives the task metrics and failures. `evidence/campaign/` retains per-run JSONL requests, complete velocity queues, and NPZ physics and controller traces.

For a separate thermal measurement, run `thermal_load.py` as a module in the same isolation with the registered `go2_trace.npz`, and start `telemetry.py` on the host for 600 s during the load. This uses archived Go2 states to drive PACES at 5 Hz. The 30 timed task trials have their own telemetry record.

To recover the phase relative to the previous *actual* software consumer tick from a result archive, run the following from the repository root. The elapsed time can exceed 5 ms when the consumer is late. Requests before the first consumer tick have an empty elapsed-time field.

```sh
python -B -m experiments.go2_edge.tick_phase --report "$RESULTS/evidence/report" \
  --raw "$RESULTS/go2-results.tar.gz" --archive-root evidence/campaign \
  --out "$RESULTS/evidence/report/requests_with_tick_phase.csv"
```
