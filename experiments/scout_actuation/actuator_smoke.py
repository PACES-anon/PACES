"""Development-only actuator headroom census, separate from test starts.

Run with the registered model and record all reserves, including failed ones:
python -m experiments.scout_actuation.actuator_smoke --output build/scout-actuation/actuator_development.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments.scout_actuation.actuator import SampledWheelGovernor
from experiments.scout_mujoco.plant import Plant


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--model", type=Path,
                        default=Path("build/reviewer-live-deps/scout/plant"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    robot = Plant(args.model)
    rows = []
    for reserve in (.01, .025, .05):
        for speed in (0., .2, .4):
            for side in (-1, 1):
                robot.reset(0., 0., 0.)
                robot.data.qvel[0] = speed
                robot.data.qvel[robot._wheels] = speed/robot.radius
                robot.data.ctrl[robot._drives] = speed/robot.radius
                mujoco.mj_forward(robot.model, robot.data)
                governor = SampledWheelGovernor(robot, reference_speed_reserve=reserve)
                walls, cpus, calls = [], [], []
                max_acceleration = max_speed = max_command = max_prediction_error = 0.
                violation_ticks = infeasible_ticks = unconverged_ticks = 0
                first_failure = None
                trace = hashlib.sha256()
                for tick in range(2500):
                    if tick < 100:
                        target = np.array([speed, speed])
                    elif tick < 1100:
                        target = np.array([.75, .4])
                    elif tick < 1800:
                        target = np.array([-.3, .6])
                    else:
                        target = np.zeros(2)
                    if side < 0:
                        target = target[::-1]
                    before = robot.data.qvel[robot._wheels].copy()*robot.radius
                    result = governor.command(robot, target)
                    robot.data.ctrl[robot._drives] = result.motor_targets_mps/robot.radius
                    mujoco.mj_step(robot.model, robot.data)
                    mujoco.mj_forward(robot.model, robot.data)
                    after = robot.data.qvel[robot._wheels].copy()*robot.radius
                    acceleration = float(np.max(abs(after-before))/robot.dt)
                    physical_speed = float(np.max(abs(after)))
                    excess = acceleration > 1.+1e-8 or physical_speed > .75+1e-8
                    if (excess or not result.feasible) and first_failure is None:
                        first_failure = dict(tick=tick, before=before.tolist(),
                                             after=after.tolist(),
                                             motor_targets_mps=result.motor_targets_mps.tolist())
                    violation_ticks += int(excess)
                    infeasible_ticks += int(not result.feasible)
                    unconverged_ticks += int(not result.converged)
                    max_acceleration = max(max_acceleration, acceleration)
                    max_speed = max(max_speed, physical_speed)
                    max_command = max(max_command, float(np.max(abs(result.motor_targets_mps))))
                    max_prediction_error = max(max_prediction_error,
                        float(np.max(abs(after-result.predicted_wheel_speeds_mps))))
                    walls.append(result.wall_seconds*1000)
                    cpus.append(result.cpu_seconds*1000)
                    calls.append(result.prediction_steps)
                    trace.update(np.r_[result.motor_targets_mps, after].astype('<f8').tobytes())
                row = dict(reference_speed_reserve_mps=reserve, initial_speed_mps=speed,
                    turn_side=side, ticks=2500, violation_ticks=violation_ticks,
                    infeasible_ticks=infeasible_ticks, unconverged_ticks=unconverged_ticks,
                    max_acceleration_mps2=max_acceleration, max_speed_mps=max_speed,
                    max_command_mps=max_command, maximum_prediction_error=max_prediction_error,
                    governor_wall_p50_ms=float(np.median(walls)),
                    governor_wall_p95_ms=float(np.percentile(walls,95)),
                    governor_cpu_p95_ms=float(np.percentile(cpus,95)),
                    mean_prediction_steps=float(np.mean(calls)),
                    p95_prediction_steps=float(np.percentile(calls,95)),
                    trace_sha256=trace.hexdigest(), first_failure=first_failure)
                rows.append(row)
                print(json.dumps(row), flush=True)
    eligible = [r for r in (.01, .025, .05) if all(
        not row["violation_ticks"] and not row["infeasible_ticks"] for row in rows
        if row["reference_speed_reserve_mps"] == r)]
    report = dict(scope="Local development step/hold/turn/reversal/exhaustion inputs, not held-out task metrics",
                  selection_rule="smallest tested reference reserve with zero sampled physical violations and zero infeasible predictions",
                  selected_reference_speed_reserve_mps=min(eligible) if eligible else None,
                  model_manifest=robot.manifest, mujoco_version=mujoco.__version__, rows=rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    main()
