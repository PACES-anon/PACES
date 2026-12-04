"""Re-solve frozen PiPER requests and replay the installed torques in MuJoCo."""

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from . import planner
from .plant import PHYSICS_DT, Plant
from .run import protocol as local_protocol


OBJECTIVE_ATOL = 1e-9
TORQUE_ATOL = 1e-8
PHYSICS_ATOL = 1e-9


def compare(label, observed, expected, *, atol):
    """Check shape and finiteness before comparing; return maximum absolute error."""
    observed = np.asarray(observed)
    expected = np.asarray(expected)
    if observed.shape != expected.shape:
        raise ValueError(f"{label}: expected {expected.shape}, got {observed.shape}")
    if not (np.isfinite(observed).all() and np.isfinite(expected).all()):
        raise ValueError(f"{label}: nonfinite value")
    error = float(np.max(np.abs(observed.astype(float) - expected.astype(float)), initial=0.))
    if error > atol:
        raise ValueError(f"{label}: maximum absolute error {error:.12g} exceeds {atol:g}")
    return error


def verify_prediction(q, dq, mass, bias, damping, q_ref, dq_ref, joint_limits,
                      torque_limits, dt, commands, score):
    """Roll the selected raw torques through the frozen model and check its constraints."""
    a, b = planner.frozen_dynamics(mass, damping, dt)
    state = np.concatenate((q, dq))
    states = [state]
    for torque in commands:
        if np.any(torque < torque_limits[:, 0] - planner.PRIMAL_TOL) or np.any(
                torque > torque_limits[:, 1] + planner.PRIMAL_TOL):
            raise ValueError("Selected sequence exceeds a motor torque bound")
        state = a @ state + b @ (torque - bias)
        angle = state[:6]
        if np.any(angle < joint_limits[:, 0] - planner.PRIMAL_TOL) or np.any(
                angle > joint_limits[:, 1] + planner.PRIMAL_TOL):
            raise ValueError("Selected sequence exceeds a predicted joint bound")
        states.append(state)
    value = planner.candidate_objective(np.asarray(states), commands, bias,
                                        np.column_stack((q_ref, dq_ref)), dt)
    return compare("selected objective from a stage-wise rollout", value, score, atol=OBJECTIVE_ATOL)


def verify_decision(inputs, horizon, objective, commands, candidates):
    """Solve all candidates from only the on-disk query, including every unused queue row."""
    plan = planner.scan(**inputs)
    if [c["horizon"] for c in candidates] != list(planner.HORIZONS):
        raise ValueError("A replan must contain every registered candidate in order")
    best = min(candidates, key=lambda c: c["objective"])
    if best["horizon"] != horizon or best["objective"] != objective or plan.horizon != horizon:
        raise ValueError("Selected horizon, score or tie rule disagrees with the full scan")
    if np.shape(commands) != (horizon, planner.JOINTS):
        raise ValueError("Selected queue has the wrong number of rows or axes")
    discrepancies = []
    for c, original in zip(plan.candidates, candidates, strict=True):
        if (c.status, c.backend) != (original["status"], original["backend"]):
            raise ValueError(f"Candidate {c.horizon}: solver status/backend mismatch")
        discrepancies.append(compare("candidate objective", c.objective, original["objective"], atol=OBJECTIVE_ATOL))
    queue_error = compare("complete joint-torque queue", plan.commands, commands, atol=TORQUE_ATOL)
    prediction_error = verify_prediction(**{k:v for k,v in inputs.items() if k != "horizons"},
                                         commands=commands, score=objective)
    exact_queue = (np.asarray(plan.commands, dtype="<f8").tobytes()
                   == np.asarray(commands, dtype="<f8").tobytes())
    exact_score = np.float64(plan.objective).tobytes() == np.float64(objective).tobytes()
    return max(discrepancies), queue_error, prediction_error, exact_score, exact_queue


def check_release(record, slot, tick, plant, dt, horizons, previous):
    """Tie the serialized numerical input to the physical state and reference at this release."""
    if record["release"] != slot or record["tick"] != tick:
        raise ValueError(f"Invalid release index or physical tick at release {slot}")
    t = tick * PHYSICS_DT
    compare("release time", record["time_s"], t, atol=1e-12)
    compare("previous motor input", record["previous_torque_nm"], previous, atol=PHYSICS_ATOL)
    q, dq = plant.observe()
    mass, bias, damping = plant.frozen_dynamics()
    stride = round(dt / PHYSICS_DT)
    preview_ticks = tick + stride * np.arange(horizons[-1] + 1)
    q_ref, dq_ref = plant.reference(preview_ticks * PHYSICS_DT)
    expected = dict(q=q, dq=dq, mass=mass, bias=bias, damping=damping, q_ref=q_ref,
                    dq_ref=dq_ref, joint_limits=plant.joint_limits, torque_limits=plant.torque_limits)
    raw = record["input"]
    if set(raw) != set(expected) | {"horizons", "dt"}:
        raise ValueError("Frozen planning input fields differ from schema")
    if raw["dt"] != dt or raw["horizons"] != list(horizons):
        raise ValueError("Frozen timestep or candidate grid changed")
    inputs = {k: np.asarray(raw[k], dtype=float) for k in expected}
    max_error = max(compare("frozen " + k, inputs[k], v, atol=PHYSICS_ATOL)
                    for k, v in expected.items())
    return inputs | dict(dt=dt, horizons=horizons), max_error


def summarize_replay(samples, protocol, horizons):
    """Determine a sustained arrival from all physical samples, including the terminal hold."""
    tol = protocol["settling"]
    inside = ((samples["goal_error_m"] <= tol["position_m"])
              & (samples["orientation_error_rad"] <= tol["orientation_rad"])
              & (samples["tcp_speed_m_s"] <= tol["tcp_speed_m_s"])
              & (samples["max_joint_speed_rad_s"] <= tol["joint_speed_rad_s"]))
    outside = np.flatnonzero(~inside)
    entry = int(outside[-1] + 1) if len(outside) else 0
    duration = protocol["episode_duration_s"]
    dt = protocol["physics_dt_s"]
    dwell = tol["dwell_s"]
    settled = bool(entry < len(inside) and entry * dt + dwell <= duration + 1e-12)
    flags = [k for k, v in samples.items() if v.dtype == np.bool_]
    violations = {k: int(np.count_nonzero(samples[k][1:])) for k in flags}
    counts = Counter(horizons)
    error = samples["tracking_error_m"][1:]
    movement_steps = round(protocol["reference_duration_s"] / dt)
    return dict(physics_steps=len(error),
                transfer_tracking_rms_m=float(np.sqrt(np.mean(error[:movement_steps]**2))),
                peak_tracking_error_m=float(np.max(error)),
                final_orientation_error_rad=float(samples["orientation_error_rad"][-1]),
                final_tcp_speed_m_s=float(samples["tcp_speed_m_s"][-1]),
                target_world_m=samples["target_world_m"][-1].tolist(),
                final_tcp_world_m=samples["tcp_world_m"][-1].tolist(),
                min_table_clearance_m=float(samples["table_clearance_m"][1:].min()),
                min_pad_plane_clearance_m=float(samples["pad_plane_clearance_m"][1:].min()),
                settle_entry_s=entry*dt if settled else None,
                settle_confirmed_s=entry*dt + dwell if settled else None,
                final_goal_error_m=float(samples["goal_error_m"][-1]),
                tracking_rms_m=float(np.sqrt(np.mean(samples["tracking_error_m"][1:]**2))),
                violation_ticks=violations,
                horizon_counts={str(k): counts[k] for k in protocol["horizons"]},
                candidate_solves=len(horizons) * len(protocol["horizons"]),
                replans=len(horizons), success=settled and not any(violations.values()))


def validate_protocol(protocol):
    # The producing environment is metadata: a new machine may run the same protocol.
    registered = local_protocol()
    for key in registered.keys() - {"environment"}:
        if protocol[key] != registered[key]:
            raise ValueError(f"Archive protocol differs from the registered scenario: {key}")


def audit(folder):
    names = {"protocol.json", "replans.jsonl.gz", "physics.npz", "summary.json"}
    digests = json.loads((folder / "sha256.json").read_text())
    if set(digests) != names:
        raise ValueError("Incomplete PiPER archive manifest")
    for name in sorted(names):
        if hashlib.sha256((folder / name).read_bytes()).hexdigest() != digests[name]:
            raise ValueError(f"Archive fingerprint mismatch for {name}")
    protocol = json.loads((folder / "protocol.json").read_text())
    validate_protocol(protocol)
    dt = protocol["control_dt_s"]
    duration = protocol["episode_duration_s"]
    steps = round(duration / PHYSICS_DT)
    stride = round(dt / PHYSICS_DT)
    horizons = tuple(protocol["horizons"])
    with gzip.open(folder / "replans.jsonl.gz", "rt") as f:
        records = [json.loads(line) for line in f]
    if len(records) != steps // stride:
        raise ValueError("Incomplete replan schedule")
    plant = Plant()
    initial = plant.sample()
    samples = {k:[v] for k, v in initial.items()}
    previous = initial["torque_nm"]
    max_input_error = max_score_error = max_queue_error = max_rollout_error = 0.
    exact_objectives = exact_queues = 0
    for slot, record in enumerate(records):
        start = slot * stride
        inputs, input_error = check_release(record, slot, start, plant, dt, horizons, previous)
        commands = np.asarray(record["commands"], dtype=float)
        score_error, queue_error, rollout_error, exact_score, exact_queue = verify_decision(
            inputs, record["horizon"], record["objective"], commands, record["candidates"])
        max_score_error = max(max_score_error, score_error)
        max_queue_error = max(max_queue_error, queue_error)
        max_rollout_error = max(max_rollout_error, rollout_error)
        max_input_error = max(max_input_error, input_error)
        exact_objectives += int(exact_score)
        exact_queues += int(exact_queue)
        # Zero-order hold of the archived first row; the re-solved queue is never installed.
        previous = commands[0]
        for _ in range(stride):
            sample = plant.step(previous)
            for k, value in sample.items():
                samples[k].append(value)

    samples = {k:np.asarray(v) for k, v in samples.items()}
    max_physics_error = 0.
    with np.load(folder / "physics.npz", allow_pickle=False) as archive:
        if set(archive.files) != set(samples) | {"tick"}:
            raise ValueError("Physical sample fields differ from schema")
        compare("physics ticks", archive["tick"], np.arange(steps + 1), atol=0.)
        for k, values in samples.items():
            tolerance = 0. if values.dtype.kind in "biu" else PHYSICS_ATOL
            error = compare("physics " + k, archive[k], values, atol=tolerance)
            max_physics_error = max(max_physics_error, error)

    expected = summarize_replay(samples, protocol, [r["horizon"] for r in records])
    stored = json.loads((folder / "summary.json").read_text())
    if set(stored) != set(expected):
        raise ValueError("Missing or unexpected summary fields")
    for key, value in expected.items():
        if isinstance(value, (float, list)):
            compare("summary " + key, stored[key], value, atol=PHYSICS_ATOL)
        elif stored[key] != value:
            raise ValueError(f"Replayed summary differs for {key}: {stored[key]} versus {value}")
    return dict(passed=True, frozen_replans_checked=len(records),
                all_candidate_scores_checked=expected["candidate_solves"],
                selected_torque_scalars_checked=sum(r["horizon"] * 6 for r in records),
                bitwise_equal_selected_objectives=exact_objectives,
                bitwise_equal_complete_queues=exact_queues, physical_ticks_checked=steps + 1,
                max_frozen_input_abs_error=max_input_error, max_candidate_score_abs_error=max_score_error,
                max_complete_torque_abs_error_nm=max_queue_error,
                max_stage_rollout_score_abs_error=max_rollout_error,
                max_physics_field_abs_error=max_physics_error,
                absolute_tolerances=dict(physical_fields=PHYSICS_ATOL,
                                         candidate_score=OBJECTIVE_ATOL, torque_nm=TORQUE_ATOL))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path(__file__).with_name("data"))
    parser.add_argument("--out", type=Path, help="Optional destination for the verification report")
    args = parser.parse_args()
    result = json.dumps(audit(args.data), indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(result)
    print(result, end="")


if __name__ == "__main__":
    main()
