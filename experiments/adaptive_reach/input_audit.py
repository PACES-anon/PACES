"""Audit the gate and archived observations from the repository root.

python -m experiments.adaptive_reach.input_audit
python -m experiments.adaptive_reach.input_audit --inputs experiments/adaptive_reach/data/inputs.npz
python -m experiments.adaptive_reach.input_audit --model PATH_TO_PINNED_SCOUT_MODEL

The default needs the numerical reproduction environment and runs no QP or plant.
--inputs compares a benchmark snapshot by case name and numerical SHA-256.
--model independently replays archived commands through the contact plant at every
release. To re-run the tracking controller itself, use generate_observations with
--model PATH --out rerun/observations and pass --observations rerun/observations here.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import gzip
import json
from pathlib import Path

import numpy as np

from experiments.multistep_reach import flight, inputs
from experiments.multistep_reach.run import input_key
from experiments.scout_mujoco import planner

from . import cases, gate


HERE = Path(__file__).resolve().parent
DEVELOPMENT = HERE.parent / "multistep_reach" / "data"
FROZEN_GATE_SHA256 = "f1457a0437fda595e51f8915a6eba03733c1f5ac60ba1ac23b400d1642d96b39"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def replay(robot, dt, reference, commands, observed):
    ticks = dt / (2 * robot.dt)
    require(abs(ticks - round(ticks)) < 1e-12, "Nonintegral half-release plant step")
    actual = [robot.reset(*reference[0, :3])]
    for command in commands:
        for _ in range(2):
            robot.step(command, round(ticks))
        actual.append(robot.observe())
    residual = np.array(actual) - observed
    residual[:, 2] = np.arctan2(np.sin(residual[:, 2]), np.cos(residual[:, 2]))
    worst = float(np.max(np.abs(residual)))
    require(worst <= 1e-9, f"Plant replay differs from a recorded observation by {worst}")
    return worst


def audit_observations(directory, model):
    protocol = json.loads((directory / "protocol.json").read_text())
    pinned = json.loads((HERE.parent / "scout_mujoco/model/reference_manifest.json").read_text())
    require((protocol["source_commit"], protocol["mjcf_sha256"]) ==
            (pinned["commit"], pinned["xml_sha256"]), "Unexpected Scout model provenance")
    robot = None
    if model is not None:
        from experiments.scout_mujoco.plant import Plant
        robot = Plant(model)
        require(robot.manifest == pinned, "Supplied model differs from the pinned manifest")

    resets = json.loads((directory / "resets.json").read_text())
    require([row["seed"] for row in resets] == protocol["dock_seeds"] == list(cases.DOCK_SEEDS),
            "Incorrect parking seed sequence")
    families = Counter(row["family"] for row in resets)
    require(len(families) == 4 and set(families.values()) == {6}, "Unbalanced parking families")
    for row in resets:
        expected = robot.reset(*row["pose"]) if robot is not None else [*row["pose"], 0., 0.]
        np.testing.assert_allclose(row["observation"], expected, atol=1e-12, rtol=0.)

    reports = {}
    for name, lap in (("ellipse", 600), ("harmonic", 680)):
        with gzip.open(directory / f"{name}.json.gz", "rt") as stream:
            record = json.load(stream)
        dt = record["dt"]
        n = lap + 40
        observed, ref, commands, horizons = (np.asarray(record[key]) for key in
            ("observations", "reference", "wheel_commands", "tracking_horizons"))
        require(record["route"] == name and record["lap_releases"] == lap and dt == planner.DT,
                f"{name} identifier or time grid differs")
        require(observed.shape == ref.shape == (n+1, 5) and commands.shape == (n, 2)
                and horizons.shape == (n,), f"{name} misses releases or terminal state")
        require(all(np.isfinite(a).all() for a in (observed, ref, commands, horizons))
                and np.max(np.abs(commands)) <= planner.SPEED_CAP, f"{name} has invalid values")
        metrics = protocol["routes"][name]
        require(n == metrics["releases"] and n * dt == metrics["total_time_s"],
                f"{name} release count or duration disagrees with the manifest")
        np.testing.assert_allclose(ref[lap:, :2], np.broadcast_to(ref[0, :2], (41, 2)), atol=1e-12)
        final_error = float(np.linalg.norm(observed[-1, :2]-ref[-1, :2]))
        np.testing.assert_allclose(final_error, metrics["final_position_error_m"], atol=1e-12, rtol=0.)
        reports[name] = dict(releases=n, duration_s=n*dt, terminal_error_m=final_error)
        if robot is not None:
            reports[name]["max_plant_replay_residual"] = replay(robot, dt, ref, commands, observed)
    return reports


def audit(directory, snapshot, model):
    digest = sha256((HERE / "gate.py").read_bytes()).hexdigest()
    require(digest == FROZEN_GATE_SHA256, "gate.py differs from the pre-timing freeze")
    routes = audit_observations(directory, model)
    development = inputs.load(DEVELOPMENT / "inputs.npz")
    with (DEVELOPMENT / "paired.csv").open(newline="") as stream:
        old = {r["case"]: r for r in csv.DictReader(stream)}
    chosen = [old[c.name] for _, c in development if gate.enable(c)]
    saved = sum(int(r["extra_stages_saved"]) for r in chosen)
    possible = sum(int(r["extra_stages_saved"]) for r in old.values())
    faster = sum(float(r["paired_ms_saved"]) > 0 for r in chosen)
    require((len(development), len(chosen), saved, possible, faster) == (82, 26, 269, 326, 22),
            "Frozen development diagnostics differ")

    new = cases.heldout(directory)
    new_keys = {c.name: input_key(c) for _, c in new}
    require(len(set(new_keys.values())) == len(new_keys) == 84, "Duplicate planning inputs")
    require(set(new_keys.values()).isdisjoint(input_key(c) for _, c in development),
            "Development input reused")
    old_states = {tuple(c.x0) for _, c in development}
    states = Counter(tuple(c.x0) for _, c in new)
    require(len(states) == 42 and set(states.values()) == {2} and old_states.isdisjoint(states),
            "Physical states should be held out and paired across two settings")
    if snapshot is not None:
        packed = inputs.load(snapshot)
        require(len(packed) == len(new) and {c.name: input_key(c) for _, c in packed} == new_keys,
                "Timing snapshot differs from the reconstructed inputs")
    count, enabled = Counter(), Counter()
    for platform, c in new:
        require(np.isfinite(c.x0).all() and np.all(c.x0 >= c.xmin) and np.all(c.x0 <= c.xmax),
                f"{c.name} has an invalid initial state")
        group = "flight" if platform is flight else ("dock" if "-dock-" in c.name else "moving")
        count[group] += 1
        enabled[group] += int(gate.enable(c))
    require(count == {"flight": 16, "dock": 48, "moving": 20}
            and enabled == {"flight": 0, "dock": 22, "moving": 0}, "Gate decisions differ")
    return dict(gate_sha256=digest, development_enabled=len(chosen),
                development_saved_stages=saved, development_available_stages=possible,
                development_faster_enabled=faster, planning_inputs=count, gate_enabled=enabled,
                paired_observations=len(states), overlap_with_development=0, routes=routes,
                snapshot_verified=snapshot is not None, plant_replayed=model is not None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--observations", type=Path, default=cases.OBSERVATIONS)
    parser.add_argument("--inputs", type=Path, help="Optional benchmark inputs.npz to compare exactly")
    parser.add_argument("--model", type=Path, help="Optionally replay every archived command on this model")
    args = parser.parse_args()
    print(json.dumps(audit(args.observations, args.inputs, args.model), indent=2))
