# Go2 body-velocity execution

The planner publishes a body-frame velocity queue. A software consumer runs every 5 ms and selects the sample corresponding to the age of the plan. It emits zero when the queue expires. A private process pipe carries numerical plans to the consumer. Only MuJoCo receives torque commands. A separate 2 ms model step applies the last consumed velocity and advances the free base from joint torque, gravity and ground contact.

## Shared gait adapter

Full, PACES and fixed N=10 use the same adapter. It runs the pinned twelve-joint gait from Fig. 1(c) with its stance and swing targets constructed from the current body-velocity reference. It accepts the measured model pose and the consumed velocity. It has no access to the course coordinates or waypoints.

1. The adapter bounds forward, lateral and yaw velocity to ±0.28 m/s, ±0.015 m/s and ±0.42 rad/s. These caps define a slow forward-walking envelope for this gait. A first-order filter with a 0.46 s time constant smooths changes within one 0.72 s stride, including zero commands at queue expiration.
2. It integrates the filtered twist over the 2 ms model step. The current horizontal position reference stays within 0.40 m of the observed base and the heading reference within 0.55 rad of its observed yaw, preventing indefinite target drift during tracking errors. Swing targets use the same twist extrapolated to the next touchdown. The horizontal distance from the reference hip to the touchdown target is capped at 0.27 m at a nominal 0.30 m stance height.
3. The unchanged gait controller tracks that reference using leg inverse kinematics, support forces and joint torque feedback. Each trial saves the raw consumed velocity in `body_velocity`, the filtered twist in `gait_velocity`, its world-frame reference pose in `gait_pose`, and all twelve motor commands and torques. Independent replay checks every sample.

## Development checks

An early wall-clock integration pilot with no shared gait adapter installed 175/175 plans yet fell during the first turn. It reached 0/8 gates and ended 4.317 m from the endpoint. The trial was retained as a failed development run. Adapter alternatives were subsequently evaluated at one development-only initial offset of (+0.018 m, −0.025 m, +0.018 rad). A faster candidate that reached the endpoint with immediate plans fell at 15.978 s when a 4 ms software publication delay was applied. The final constants were selected on this development offset before board measurement.

The following checks use a deterministic 4 ms installation delay, a 5 ms queue consumer and a 35 s course. All three runs completed without falling, nonfoot floor contact, or sampled joint and torque limit violations. The zero-input control overrides all consumed velocity samples with zero. The stepping gait drifted up to 0.199 m in that run.

| Development condition | Gates reached | Endpoint error | RMS cross-track error |
|---|---:|---:|---:|
| PACES | 8/8 | 0.0372 m | 0.0685 m |
| Fixed N=10 | 8/8 | 0.0405 m | 0.0628 m |
| All consumed velocities zero | 0/8 | 4.6824 m | 0.2025 m |

Run these software checks from the repository root with an isolated Python environment containing MuJoCo 3.10.0, NumPy and SciPy. The model directory must contain the XML and meshes in `figure_source/platforms/go2_assets.json`.

```sh
python -B -m experiments.go2_edge.check_gait --model "$MODEL" --method paces --out paces-developer.json
python -B -m experiments.go2_edge.check_gait --model "$MODEL" --method fixed --out fixed-developer.json
python -B -m experiments.go2_edge.check_gait --model "$MODEL" --zero --out zero-developer.json
```
