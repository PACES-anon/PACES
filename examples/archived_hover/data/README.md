# Frozen quadrotor requests

Each JSON file contains an array of 144 records. Match the three files by integer `id` (0–143). The records come from a simulation fixture replayed on an Orange Pi 5 Max (16 GB). Each record was evaluated six times per method. The two output files retain one return per method and input after verifying all six passes. Both methods produced identical numerical payloads, so their exported files also have identical hashes.

| File | Contents |
| --- | --- |
| `inputs.json` | Initial state, previous control history and number of elapsed stages |
| `full_outputs.json` | Horizon, objective and complete command queue from the recorded exhaustive scan |
| `paces_outputs.json` | The same fields from the separately recorded PACES run |

## States and commands

The 12 state components are position `x, y, z` (m), velocity `vx, vy, vz` (m/s), roll, pitch and yaw (rad), and body rates `p, q, r` (rad/s). The hover goal is at (0, 0, 1) m with zero velocity, attitude and angular rate.

On 48 first requests, `previous_controls` is null and `elapsed_stages` is zero. The other 96 requests restore a 30 × 4 history shifted forward by four stages. Some inputs recur across the benchmark. Excluding IDs leaves 120 distinct combinations of state, history and shift.

**History and returned commands use different origins.** Each entry of `previous_controls` is a thrust increment relative to hover trim (2.4525 N per motor). Each entry of `motor_commands` is absolute thrust in N, in the same motor order. A queue has one row per selected stage and four columns. Each stage lasts 50 ms and each rotor is bounded to [0, 4.905] N.

## What the objective measures

The exhaustive scan evaluates the seven horizons 30, 35, …, 60 on the same locally linearized model. The selected horizon is refined with nonlinear dynamics. The exported `objective` is the cost of rolling out that refined queue, including the time charge of 1 per stage. The weights, physical parameters, discretization and tie rule for the independent solve are in [baseline.py](../baseline.py).

The first requests select 40 stages and the restored requests select 30. This gives (48 × 40 + 96 × 30) × 4 = 19,200 scalar motor commands in a complete comparison.

The quadrotor benchmark follows the rigid-body model in the [HOP tutorial](https://github.com/rap-lab-org/public_HOP_horizon_optimal_tutorial). The portable full-scan solver is implemented independently in this repository.
