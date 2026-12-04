"""Regenerate two complete MuJoCo course runs and 24 independent reset observations."""

import argparse
import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from experiments.scout_mujoco import planner
from experiments.scout_mujoco.plant import Plant
from experiments.scout_mujoco.run import scenario
from experiments.scout_return_course import run as course

from .cases import DOCK_SEEDS, ROUTES


def reference(route):
    harmonic = route == "harmonic"
    duration = 68. if harmonic else 60.
    lap = round(duration/course.DT)
    time = np.arange(lap + round(course.SETTLE_S/course.DT) + course.CAP + 2) * course.DT
    s = np.clip(time/duration, 0., 1.)
    phase = 2*np.pi*s**2*(3-2*s)
    rate = 12*np.pi*s*(1-s)/duration
    ax, bx, ay = (2.4, .6, 1.5) if harmonic else (2.5, 0., 1.5)
    xy = np.c_[ax*(np.cos(phase)-1) + bx*(np.cos(2*phase)-1), ay*np.sin(phase)]
    dx = -ax*np.sin(phase) - 2*bx*np.sin(2*phase)
    dy = ay*np.cos(phase)
    ddx = -ax*np.cos(phase) - 4*bx*np.cos(2*phase)
    ddy = -ay*np.sin(phase)
    yaw = np.unwrap(np.arctan2(dy, dx))
    speed = np.hypot(dx,dy)*rate
    omega = (dx*ddy - dy*ddx)/(dx**2 + dy**2)*rate
    sides = np.c_[speed - .5*planner.TRACK*omega, speed + .5*planner.TRACK*omega]
    targets = (sides[1:] - planner.RETENTION*sides[:-1])/(1-planner.RETENTION)
    if np.max(np.abs(targets)) >= planner.SPEED_CAP:
        raise ValueError("Nominal commands exceed the Scout speed cap")
    return np.c_[xy, yaw, sides], np.arctanh(targets/planner.SPEED_CAP), lap


def generate(model, out):
    out.mkdir(parents=True, exist_ok=True)
    robot = Plant(model)
    manifest = json.loads((course.ROOT/"experiments/scout_mujoco/model/reference_manifest.json").read_text())
    if robot.manifest != manifest:
        raise ValueError("The Scout model differs from the source manifest")
    dock = []
    for seed in DOCK_SEEDS:
        family, start = scenario(seed)
        dock.append(dict(seed=seed, family=family, pose=start, observation=robot.reset(*start).tolist()))
    (out/"resets.json").write_text(json.dumps(dock, indent=2)+"\n")

    physical_fields = ("x", "y", "yaw", "left_m_s", "right_m_s")
    summary = {}
    for route in ROUTES:
        ref, raw, lap = reference(route)
        poses, queries, _ = course.run_controller(model, "prefix", ref, raw, lap)
        error = course.replay_commands(model, ref[0], poses, queries)
        observed = [[p[k] for k in physical_fields] for p in poses[::2]]
        if len(observed) != len(queries)+1:
            raise ValueError("Missing route observations")
        metrics = course.metrics(poses, queries, lap)
        record = dict(route=route, dt=course.DT, lap_releases=lap, observations=observed,
                      reference=ref[:len(observed)].tolist(),
                      wheel_commands=[[q["left_command_m_s"], q["right_command_m_s"]] for q in queries],
                      tracking_horizons=[q["selected_T"] for q in queries])
        raw_bytes = (json.dumps(record, separators=(",", ":"),allow_nan=False)+"\n").encode()
        (out/f"{route}.json.gz").write_bytes(gzip.compress(raw_bytes, mtime=0))
        summary[route] = dict(**metrics, max_replay_error=error)
        print(route, metrics["releases"], metrics["rms_tracking_error_m"], error, flush=True)
    info = dict(mujoco_version=mujoco.__version__, source_commit=manifest["commit"],
                mjcf_sha256=manifest["xml_sha256"], dock_seeds=list(DOCK_SEEDS), routes=summary)
    (out/"protocol.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("rerun/adaptive_observations"))
    args = parser.parse_args()
    generate(args.model, args.out)
