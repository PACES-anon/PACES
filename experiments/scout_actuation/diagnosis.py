"""Read-only actuation diagnosis on the unchanged official-mesh Scout plant.

Replays archived development commands or applies declared small development
inputs. This is local mechanism evidence, not a timing campaign or controller
tuning. Existing registered model, source, and numerical settings stay intact.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import mujoco
import numpy as np

from experiments.scout_fixed_mpc.plant import Probe
from experiments.scout_mujoco.planner import TAU, DT, RETENTION

WHEELS = ("front_left", "rear_left", "front_right", "rear_right")


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


class TracedProbe(Probe):
    def __init__(self, model):
        super().__init__(model)
        self.tire_ids = {self.robot.model.geom(wheel+"_tire").id: i for i, wheel in enumerate(WHEELS)}

    def reset(self, case):
        super().reset(case)
        self.samples = []
        self.previous_command = np.array(case["wheel_speeds_mps"], dtype=float)
        self.last_change = 0
        self.context = dict(installed=False, initial_queue=True, exhausted=False, slot=0, cycle=-1)

    def step(self, command, ticks):
        command = np.asarray(command, dtype=float)
        r = self.robot
        for _ in range(ticks):
            before = r.data.qvel[r._wheels].copy()*r.radius
            before_side = before.reshape(2, 2).mean(axis=1)
            previous_constraint = r.data.qfrc_constraint[r._wheels].copy()
            jump = command-self.previous_command
            changed = bool(np.any(jump != 0))
            if changed:
                self.last_change = self.tick
            gain = r.model.actuator_gainprm[r._drives, 0]
            limit = r.model.actuator_forcerange[r._drives]
            start_servo_torque = np.clip(gain*(np.repeat(command, 2)-before)/r.radius,
                                        limit[:, 0], limit[:, 1])
            # No additional forward/step call is inserted: recorded force data
            # below are the normal endpoint quantities from the original step.
            super().step(command, 1)
            after = r.data.qvel[r._wheels].copy()*r.radius
            side = after.reshape(2, 2).mean(axis=1)
            normal, tangent, contacts = np.zeros(4), np.zeros(4), np.zeros(4)
            for index in range(r.data.ncon):
                contact = r.data.contact[index]
                tire = self.tire_ids.get(int(contact.geom1), self.tire_ids.get(int(contact.geom2)))
                if tire is not None:
                    force = np.zeros(6)
                    mujoco.mj_contactForce(r.model, r.data, index, force)
                    normal[tire] += force[0]
                    tangent[tire] += np.linalg.norm(force[1:3])
                    contacts[tire] += 1
            predicted = command+(before_side-command)*math.exp(-self.dt/TAU)
            sample = dict(tick=self.tick, time_s=self.tick*self.dt,
                command=command.copy(), command_jump=jump.copy(), target_changed=changed,
                age_since_target_change_s=(self.tick-self.last_change)*self.dt,
                wheel_speed=after, side_speed=side,
                wheel_acceleration=(after-before)/self.dt,
                side_acceleration=(side-before_side)/self.dt,
                predicted_side_acceleration=(predicted-before_side)/self.dt,
                one_tick_prediction_error=side-predicted,
                body_speed=r.body_speed(), body_yaw_rate=r.body_yaw_rate(),
                wheel_qacc=r.data.qacc[r._wheels].copy()*r.radius,
                servo_torque_end=r.data.qfrc_actuator[r._wheels].copy(),
                servo_torque_start_computed=start_servo_torque,
                constraint_torque_end=r.data.qfrc_constraint[r._wheels].copy(),
                constraint_torque_before=previous_constraint,
                passive_torque_end=r.data.qfrc_passive[r._wheels].copy(),
                bias_torque_end=r.data.qfrc_bias[r._wheels].copy(),
                tire_normal_force=normal, tire_tangent_force=tangent, tire_contact_count=contacts,
                contact_count=r.data.ncon, **self.context)
            self.samples.append(sample)
            self.previous_command = command.copy()
            self.context["installed"] = False


def arrays(samples):
    return {key: np.asarray([row[key] for row in samples]) for key in samples[0]}


def point(data, index):
    return {key: value[index].tolist() for key, value in data.items()}


def summarize(data):
    a = np.max(np.abs(data["side_acceleration"]), axis=1)
    wheel_a = np.max(np.abs(data["wheel_acceleration"]), axis=1)
    v = np.max(np.abs(data["side_speed"]), axis=1)
    wheel_v = np.max(np.abs(data["wheel_speed"]), axis=1)
    violating = a > 1.+1e-9
    initial = data["time_s"] <= .2
    switching = data["age_since_target_change_s"] <= .020+1e-12
    categories = {"initial_200_ms": initial, "later_first_20_ms_after_target_change": ~initial & switching,
                  "remaining_ticks": ~initial & ~switching}
    result = dict(ticks=len(a), max_side_acceleration=float(a.max()), max_four_wheel_acceleration=float(wheel_a.max()),
        max_side_speed=float(v.max()), max_four_wheel_speed=float(wheel_v.max()),
        side_acceleration_violation_ticks=int(violating.sum()),
        four_wheel_acceleration_violation_ticks=int((wheel_a > 1.+1e-9).sum()),
        side_speed_violation_ticks=int((v > .75+1e-9).sum()),
        four_wheel_speed_violation_ticks=int((wheel_v > .75+1e-9).sum()),
        maximum_one_tick_prediction_error=float(np.abs(data["one_tick_prediction_error"]).max()),
        first_side_acceleration_violation=point(data, int(np.flatnonzero(violating)[0])) if violating.any() else None,
        peak_side_acceleration=point(data, int(np.argmax(a))),
        peak_side_speed=point(data, int(np.argmax(v))),
        disjoint_acceleration_categories={key:dict(ticks=int(mask.sum()),
            violation_ticks=int((mask & violating).sum()),
            max_side_acceleration=float(a[mask].max()) if mask.any() else None)
            for key, mask in categories.items()},
        exhausted_ticks=int(data["exhausted"].sum()), installed_events=int(data["installed"].sum()),
        target_change_events=int(data["target_changed"].sum()))
    return result


def replay_one(probe, case, row):
    probe.reset(case)
    arrivals = {p["installed_tick"]:p for p in row["plans"] if p["status"] == "on_time"}
    queue, source, cycle, initial = [case["wheel_speeds_mps"]]*2, 0, -1, True
    worst = 0.
    for tick in range(row["scheduled_releases"]*100):
        if tick % 100 == 0:
            worst = max(worst, float(np.max(np.abs(probe.observe()-row["plans"][tick//100]["observation"]))))
        installed = tick in arrivals
        if installed:
            plan = arrivals[tick]
            queue, source, cycle, initial = plan["queue"], plan["cycle"]*100, plan["cycle"], False
        slot = (tick-source)//50
        exhausted = slot >= len(queue)
        probe.context = dict(installed=installed, initial_queue=initial, exhausted=exhausted, slot=slot, cycle=cycle)
        probe.step([0.,0.] if exhausted else queue[slot], 1)
    data = arrays(probe.samples)
    summary = summarize(data) | dict(case_id=case["case_id"], stratum=case["stratum"],
        initial_speed_mps=case["speed_mps"], source_phase=row["phase"], source_method=row["method"],
        source_horizon=row["horizon"], local_vs_archive_max_release_observation_error=worst,
        local_vs_archive_acceleration_peak_error=abs(summary_peak(data)-1.-row["max_wheel_acceleration_excess"]),
        physical_hash_matches_archive=probe.result()["physics_trace_sha256"] == row["physics_trace_sha256"])
    return data, summary


def summary_peak(data):
    return float(np.abs(data["side_acceleration"]).max())


def small_input(probe, case, name, increment):
    probe.reset(case)
    initial = case["speed_mps"]
    for tick in range(350):
        elapsed = max(0., tick*.002-.1)
        delta = min(.1, elapsed) if name == "ramp_1mps2" else (increment if tick >= 50 else 0.)
        command = np.full(2, initial+delta)
        probe.context = dict(installed=tick == 50, initial_queue=tick < 50, exhausted=False, slot=tick//50, cycle=-1)
        probe.step(command, 1)
    data = arrays(probe.samples)
    result = summarize(data) | dict(case_id=case["case_id"], stratum=case["stratum"],
        initial_speed_mps=initial, mechanism=name, target_increment_mps=increment)
    result["after_input_max_side_acceleration"] = float(np.abs(data["side_acceleration"][50:]).max())
    if increment > 0 and name != "ramp_1mps2":
        for key in ("side_speed", "body_speed"):
            speed = data[key].mean(axis=1) if key == "side_speed" else data[key]
            threshold = speed[49]+(1-math.exp(-1))*increment
            hits = np.flatnonzero(speed[50:] >= threshold)
            result[key+"_first_63percent_increment_s"] = float((hits[0]+1)*.002) if len(hits) else None
        result["nominal_tau_100ms_initial_acceleration"] = increment/TAU
    return data, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--design", type=Path, default=ROOT/"experiments/scout_fixed_mpc/inputs.json")
    parser.add_argument("--data", type=Path, default=ROOT/"experiments/scout_fixed_mpc/data")
    parser.add_argument("--mode", choices=("replay", "steps", "dispatch"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--limit", type=int, help="Engineering subset only; default is all 24 development starts")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve each diagnostic archive; choose a new --out")
    design = json.loads(args.design.read_text())
    cases = [c for c in design["cases"] if c["split"] == "development"]
    if args.mode == "dispatch":
        # Three lexically first held-out starts, selected by initial speed only.
        # Replaying their existing Full/50ms dropped plans isolates expiration
        # of the inherited 200ms queue. No test outcome selects a parameter.
        test_cases = sorted((c for c in design["cases"] if c["split"] == "test"), key=lambda c:c["case_id"])
        cases = [next(c for c in test_cases if c["speed_mps"] == speed)
                 for speed in sorted({c["speed_mps"] for c in test_cases})]
    if args.limit is not None:
        cases = cases[:args.limit]
    probe = TracedProbe(args.model)
    args.out.mkdir(parents=True)
    (args.out/"traces").mkdir()
    output = dict(scope="Local development-only mechanism diagnosis on unchanged plant; not formal timing or a new controller result",
        mode=args.mode, design_sha256=digest(args.design), script_sha256=digest(__file__),
        runtime=dict(python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__, platform=platform.platform()),
        model=probe.manifest, wheel_order=list(WHEELS), dt_s=probe.dt,
        prediction=dict(tau_s=TAU, planning_dt_s=DT, retention=RETENTION,
            max_average_acceleration=1., command_jump_for_unit_average_acceleration=DT/(1-RETENTION),
            ideal_continuous_model_peak_for_unit_average_acceleration=DT/(TAU*(1-RETENTION))),
        rows=[])
    if args.mode in ("replay", "dispatch"):
        selected = json.loads((args.data/"selection.json").read_text())["selected_horizon"]
        source = args.data/("development" if args.mode == "replay" else "measured")/"episodes.jsonl.gz"
        if args.mode == "dispatch":
            output["scope"] = "Local replay of three archived held-out Full/50ms trajectories for dispatch diagnosis only; not tuning inputs, a new controller result or timing evidence"
        ids = {c["case_id"]:c for c in cases}
        rows = []
        with gzip.open(source, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                eligible = (row["horizon"] == selected if args.mode == "replay" else
                            row["method"] == "full" and row["budget_ms"] == 50 and row["order"] == "primary")
                if eligible and row["case_id"] in ids:
                    rows.append(row)
        if len(rows) != len(cases) or len({r["case_id"] for r in rows}) != len(cases):
            raise ValueError("Incomplete declared diagnostic replay census")
        output["source_archive_sha256"] = digest(source)
        for row in rows:
            data, summary = replay_one(probe, ids[row["case_id"]], row)
            path = args.out/"traces"/(row["case_id"]+".npz")
            np.savez_compressed(path, **data)
            output["rows"].append(summary | dict(trace=path.name, trace_sha256=digest(path)))
            print(row["case_id"], summary["max_side_acceleration"], summary["max_side_speed"], flush=True)
    else:
        mechanisms = (("hold_initial",0.), ("step_001",.01), ("step_005",.05),
                      ("step_010",.1), ("step_qp_unit_average",DT/(1-RETENTION)), ("ramp_1mps2",.1))
        for case in cases:
            for name, increment in mechanisms:
                data, summary = small_input(probe, case, name, increment)
                path = args.out/"traces"/(case["case_id"]+"_"+name+".npz")
                np.savez_compressed(path, **data)
                output["rows"].append(summary | dict(trace=path.name, trace_sha256=digest(path)))
            print(case["case_id"], "six mechanism inputs", flush=True)
    (args.out/"diagnosis.json").write_text(json.dumps(output, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
