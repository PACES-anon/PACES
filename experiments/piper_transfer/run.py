"""Run the Fig. 1 PiPER transfer with full horizon enumeration and save replay inputs."""
import argparse
from collections import Counter
from dataclasses import asdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import mujoco
import numpy as np
import scipy

from . import planner
from .plant import DURATION, PHYSICS_DT, Plant


ROOT = Path(__file__).resolve().parents[2]
CONTROL_DT = 0.020
EPISODE_DURATION = 8.0
SETTLING = dict(position_m=0.005, orientation_rad=0.035, tcp_speed_m_s=0.015,
                joint_speed_rad_s=0.050, dwell_s=0.4)
FLAGS = ("joint_limit_violation", "torque_limit_violation", "collision",
         "table_clearance_violation", "pad_plane_clearance_violation",
         "other_joint_limit_violation", "other_ctrl_limit_violation")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def protocol():
    sources = ("figure_source/platforms/piper.py", "figure_source/platforms/piper_collision.xml",
               "figure_source/platforms/piper_trace.csv", "experiments/piper_transfer/plant.py",
               "experiments/piper_transfer/planner.py", "experiments/piper_transfer/run.py")
    return {
        "protocol_version": 1, "physics_dt_s": PHYSICS_DT, "control_dt_s": CONTROL_DT,
        "reference_duration_s": DURATION, "episode_duration_s": EPISODE_DURATION,
        "settling": SETTLING, "horizons": list(planner.HORIZONS),
        "joint_order": [f"left_joint{i}" for i in range(1, 7)], "command_unit": "N m",
        "selection": "ascending complete scan, smallest horizon on an exact score tie",
        "delivery": "immediate at the release; first torque held until the next release",
        "objective": {"running_position": planner.POSITION_WEIGHT, "running_velocity": planner.VELOCITY_WEIGHT,
                      "running_bias_relative_torque": planner.TORQUE_WEIGHT, "time_per_s": planner.TIME_PRICE,
                      "terminal_position": planner.TERMINAL_POSITION_WEIGHT,
                      "terminal_velocity": planner.TERMINAL_VELOCITY_WEIGHT,
                      "terminal_target": "last row of the common longest reference window"},
        "solver_tolerances": {"primal": planner.PRIMAL_TOL, "stationarity": planner.STATIONARITY_TOL},
        "source_sha256": {name: digest(ROOT/name) for name in sources},
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "scipy": scipy.__version__, "mujoco": mujoco.__version__,
                        "os": platform.system(), "machine": platform.machine()},
    }


def freeze_input(plant, tick, stride):
    q, dq = plant.observe()
    mass, bias, damping = plant.frozen_dynamics()
    reference_ticks = tick + stride*np.arange(planner.HORIZONS[-1]+1)
    q_ref, dq_ref = plant.reference(reference_ticks*PHYSICS_DT)
    return dict(q=q, dq=dq, mass=mass, bias=bias, damping=damping,
                q_ref=q_ref, dq_ref=dq_ref, joint_limits=plant.joint_limits,
                torque_limits=plant.torque_limits, dt=CONTROL_DT, horizons=planner.HORIZONS)


def summarize(physics, counts, candidates):
    t = physics["tick"] * PHYSICS_DT
    ok = ((physics["goal_error_m"] <= SETTLING["position_m"])
          & (physics["orientation_error_rad"] <= SETTLING["orientation_rad"])
          & (physics["tcp_speed_m_s"] <= SETTLING["tcp_speed_m_s"])
          & (physics["max_joint_speed_rad_s"] <= SETTLING["joint_speed_rad_s"]))
    outside = np.flatnonzero(~ok)
    entry_tick = int(outside[-1]+1) if outside.size else 0
    confirmation_tick = entry_tick + round(SETTLING["dwell_s"]/PHYSICS_DT)
    settled = confirmation_tick < len(t)
    flags = {key: int(np.count_nonzero(physics[key][1:])) for key in FLAGS}
    error = physics["tracking_error_m"][1:]
    moving_error = error[:round(DURATION/PHYSICS_DT)]
    return {
        "success": settled and not any(flags.values()),
        "replans": sum(counts.values()), "candidate_solves": candidates,
        "horizon_counts": {str(n): counts[n] for n in planner.HORIZONS},
        "physics_steps": len(t)-1, "settle_entry_s": float(t[entry_tick]) if settled else None,
        "settle_confirmed_s": float(t[confirmation_tick]) if settled else None,
        "tracking_rms_m": float(np.sqrt(np.mean(error**2))),
        "transfer_tracking_rms_m": float(np.sqrt(np.mean(moving_error**2))),
        "peak_tracking_error_m": float(error.max()),
        "final_goal_error_m": float(physics["goal_error_m"][-1]),
        "final_orientation_error_rad": float(physics["orientation_error_rad"][-1]),
        "final_tcp_speed_m_s": float(physics["tcp_speed_m_s"][-1]),
        "target_world_m": physics["target_world_m"][-1].tolist(),
        "final_tcp_world_m": physics["tcp_world_m"][-1].tolist(),
        "min_table_clearance_m": float(physics["table_clearance_m"][1:].min()),
        "min_pad_plane_clearance_m": float(physics["pad_plane_clearance_m"][1:].min()),
        "violation_ticks": flags,
    }


def simulate(folder):
    save_json(folder/"protocol.json", protocol())
    plant = Plant()
    samples = [plant.sample()]
    hist = Counter()
    n_candidates = 0
    stride = round(CONTROL_DT/PHYSICS_DT)
    total = round(EPISODE_DURATION/PHYSICS_DT)
    if not (stride*PHYSICS_DT == CONTROL_DT and total % stride == 0):
        raise ValueError("Planner releases must fall on physics ticks")
    with (folder/"replans.jsonl.gz").open("wb") as raw, gzip.GzipFile(
            filename="", mode="wb", fileobj=raw, mtime=0) as log:
        for release, tick in enumerate(range(0, total, stride)):
            inp = freeze_input(plant, tick, stride)
            plan = planner.scan(**inp)
            record = {
                "release": release, "tick": tick, "time_s": tick*PHYSICS_DT,
                "previous_torque_nm": samples[-1]["torque_nm"],
                "input": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in inp.items()},
                "horizon": plan.horizon, "objective": plan.objective, "commands": plan.commands.tolist(),
                "candidates": [asdict(c) for c in plan.candidates],
            }
            log.write((json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n").encode())
            hist[plan.horizon] += 1
            n_candidates += len(plan.candidates)
            for _ in range(stride):
                samples.append(plant.step(plan.commands[0]))
    physics = {k: np.asarray([sample[k] for sample in samples]) for k in samples[0]}
    physics["tick"] = np.arange(len(samples))
    np.savez_compressed(folder/"physics.npz", **physics)
    summary = summarize(physics, hist, n_candidates)
    save_json(folder/"summary.json", summary)
    files = ("protocol.json", "replans.jsonl.gz", "physics.npz", "summary.json")
    save_json(folder/"sha256.json", {name: digest(folder/name) for name in files})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    out = parser.parse_args().out.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent) as tmp:
        staged = Path(tmp)/"run"
        staged.mkdir()
        summary = simulate(staged)
        staged.rename(out)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
