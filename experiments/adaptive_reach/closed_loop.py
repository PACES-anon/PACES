"""Time four constrained planners driving separate instances of a delayed Scout simulation."""

import argparse
import csv
from dataclasses import replace
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import time

for key in ("OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from experiments.multistep_reach import scout
from experiments.scout_mujoco.plant import Plant
from experiments.scout_mujoco import run as old
from . import gate


HERE = Path(__file__).resolve().parent
SEEDS = tuple(range(9700, 9708))
MODES = ("full", "paces", "always", "adaptive")
BUDGETS = (50, 100)
CAPTURE, APPROACH = .12, .35
RAW = "episodes.jsonl.gz"


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def source_hashes():
    paths = [HERE / name for name in ("closed_loop.py", "planner.py", "gate.py", "closed_loop_protocol.md")]
    for module, filenames in (("multistep_reach", ("common.py", "scout.py", "actuator_floor.py", "projected.py")),
                              ("scout_mujoco", ("plant.py", "run.py"))):
        paths.extend(HERE.parent / module / name for name in filenames)
    return {str(path.relative_to(HERE.parent.parent)): file_hash(path) for path in paths}


def make_plant(model):
    robot = Plant(model)
    ref = json.loads((HERE.parent / "scout_mujoco/model/reference_manifest.json").read_text())
    for key in ("commit", "xml_sha256", "obj_sha256"):
        if robot.manifest[key] != ref[key]:
            raise ValueError(f"Simulation differs from the published Scout model on {key}")
    return robot


def orders():
    for index, seed in enumerate(SEEDS):
        budgets = BUDGETS if index % 2 == 0 else BUDGETS[::-1]
        for budget in budgets:
            offset = (index % 4 + index // 4 + 2*BUDGETS.index(budget)) % 4
            for mode in MODES[offset:] + MODES[:offset]:
                yield seed, budget, mode


def tracking_state(obs):
    x, y, yaw, left, right = obs
    distance = math.hypot(x, y)
    bearing = math.atan2(-y, -x) if distance > 0 else 0.
    weight = min(1., max(0., (distance-CAPTURE)/(APPROACH-CAPTURE)))
    target_yaw = weight*bearing
    along = x*math.cos(yaw) + y*math.sin(yaw)
    angle = math.remainder(yaw-target_yaw, 2*math.pi)
    return np.array([along, angle, left, right, left, right])


def measured_request(prepared, template, obs, method, *, state_fn=tracking_state):
    start_ns = time.perf_counter_ns()
    try:
        case = replace(template, x0=state_fn(obs))
        result = prepared.plan(case, method, gate=gate.enable)
        queue = result["queue"]
        if (queue.shape != (result["T"], 2) or not np.isfinite(queue).all()
                or np.max(np.abs(queue)) > .75 + 1e-8):
            raise ArithmeticError("Invalid physical speed queue")
    except (ArithmeticError, ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
        return {"wall_ns": time.perf_counter_ns() - start_ns, "error": repr(exc)}
    elapsed = time.perf_counter_ns() - start_ns
    return dict(wall_ns=elapsed, T=int(result["T"]), K=int(result["K"]), qps=int(result["qps"]),
                J=float(result["J"]), reach_enabled=bool(result["reach_enabled"]),
                gate_ms=float(result["gate_ms"]), bound_ms=float(result["bound_ms"]),
                cache_build_ms=float(result["cache_build_ms"]), queue=queue.tolist())


def advance(robot, first, last, install, next_queue, release, active, source, slot):
    """Step between successive command boundaries in a release period."""
    tick = first
    while tick < last:
        if install == tick:
            active, source = next_queue, release
        next_slot = ((tick - source)//slot + 1)*slot + source
        right = min(last, next_slot)
        if install is not None and tick < install < right:
            right = install
        j = (tick-source)//slot
        command = active[j] if active is not None and j < len(active) else (0., 0.)
        robot.step(command, right-tick)
        tick = right
    return active, source


def episode(robot, prepared, template, seed, budget, mode, *, state_fn=None):
    family, pose = old.scenario(seed)
    robot.reset(*pose)
    tick = old.physics_tick(robot)
    period = old.PERIOD_NS // tick
    slot = old.PLAN_STEP_NS // tick
    active, source, busy_ns = None, 0, 0
    plans = []
    for cycle in range(old.RELEASES):
        release = cycle*period
        obs = robot.observe()
        log = dict(cycle=cycle, observation=obs.tolist())
        install = None
        if release*tick < busy_ns:
            log["status"] = "busy"
        else:
            if state_fn is None:
                log.update(measured_request(prepared, template, obs, mode))
            else:
                log.update(measured_request(prepared, template, obs, mode, state_fn=state_fn))
            duration = log["wall_ns"]
            busy_ns = release*tick + duration
            if "error" in log:
                log["status"] = "error"
            elif duration > budget*1_000_000:
                log["status"] = "late"
            else:
                log["status"] = "on_time"
                install = (busy_ns + tick - 1)//tick
                log["installed_tick"] = install
        active, source = advance(robot, release, release+period, install, log.get("queue"),
                                 release, active, source, slot)
        plans.append(log)
    ending = old.endpoint(robot)
    return dict(seed=seed, family=family, start=pose, budget_ms=budget, mode=mode, plans=plans,
                ending=ending, last_observation=robot.observe().tolist(),
                success=bool(old.successful(ending, plans)))


def verify_episode(robot, row):
    """Independent event-list integration from logged elapsed times and physical queues."""
    family, pose = old.scenario(row["seed"])
    if [family, pose] != [row["family"], row["start"]] or len(row["plans"]) != old.RELEASES:
        raise ValueError("Mismatch between archived and prespecified start or duration")
    robot.reset(*pose)
    tick = old.physics_tick(robot)
    period, slot = old.PERIOD_NS // tick, old.PLAN_STEP_NS // tick
    boundaries = set(range(0, period*old.RELEASES+1, slot))
    arrivals = {}
    busy_ns = 0
    max_error = 0.
    for i, record in enumerate(row["plans"]):
        if record["cycle"] != i:
            raise ValueError("Release indices out of order")
        now = i*old.PERIOD_NS
        if now < busy_ns:
            expected = "busy"
        else:
            busy_ns = now+record["wall_ns"]
            expected = ("error" if "error" in record else
                        "late" if record["wall_ns"] > row["budget_ms"]*1_000_000 else "on_time")
        if expected != record["status"]:
            raise ValueError("Inconsistent measured delivery status")
        if expected == "on_time":
            t = (busy_ns + tick - 1)//tick
            if record["installed_tick"] != t:
                raise ValueError("Incorrect physical delivery tick")
            arrivals[t] = (i*period, record["queue"])
            boundaries.add(t)
    source, queue = 0, []
    times = sorted(boundaries)
    for begin, end in zip(times, times[1:]):
        if begin % period == 0:
            stored = row["plans"][begin//period]["observation"]
            max_error = max(max_error, float(np.max(abs(robot.observe()-stored))))
        if begin in arrivals:
            source, queue = arrivals[begin]
        j = (begin-source)//slot
        robot.step(queue[j] if j < len(queue) else (0., 0.), end-begin)
    max_error = max(max_error, float(np.max(np.abs(robot.observe()-row["last_observation"]))))
    measured = old.endpoint(robot)
    max_error = max(max_error, max(abs(measured[k]-v) for k, v in row["ending"].items()))
    if max_error > 1e-8 or bool(old.successful(measured, row["plans"])) != row["success"]:
        raise ValueError(f"Independent physics replay disagrees: {max_error}")
    return max_error


def summarize(rows, out):
    fields = ("position_m", "heading_rad", "speed_mps", "yaw_rate_radps")
    episodes = []
    groups = []
    for row in rows:
        episodes.append({k: row[k] for k in ("seed", "budget_ms", "mode", "family", "success")}
                        | {k: row["ending"][k] for k in fields}
                        | {state: sum(p["status"] == state for p in row["plans"])
                           for state in ("on_time", "late", "busy", "error")})
    for budget in BUDGETS:
        for method in MODES:
            selected = [r for r in rows if r["budget_ms"] == budget and r["mode"] == method]
            plans = [p for r in selected for p in r["plans"]]
            times = [p["wall_ns"]/1e6 for p in plans if "wall_ns" in p]
            groups.append(dict(budget_ms=budget, mode=method, episodes=len(selected),
                               successes=sum(r["success"] for r in selected), releases=len(plans),
                               **{s: sum(p["status"] == s for p in plans)
                                  for s in ("on_time","late","busy","error")},
                               enabled=sum(p.get("reach_enabled",False) for p in plans),
                               latency_p50_ms=float(np.median(times)), latency_p95_ms=float(np.percentile(times,95)),
                               **{k+"_median":float(np.median([r["ending"][k] for r in selected]))
                                  for k in fields}))
    for file, data in (("per_episode.csv", episodes), ("summary.csv", groups)):
        with (out/file).open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


def measure(model, out):
    import clarabel
    import mujoco
    import scipy
    from .planner import Prepared

    robot = make_plant(model)
    template = next(c for c in scout.cases() if c.umax[0] == 1.)
    out.mkdir(parents=True, exist_ok=True)
    # A fresh destination protects individual timing records on a subsequent run.
    if (out/RAW).exists():
        raise FileExistsError(f"{out/RAW} already exists")
    controllers = {m: Prepared(template, scout) for m in MODES}
    for mode in MODES:
        for obs in ((-1.1,.02,0.,0.,0.), (-.15,0.,0.,.20,.20)):
            warm = measured_request(controllers[mode], template, np.asarray(obs), mode)
            if "error" in warm:
                raise RuntimeError(f"{mode} warmup: {warm['error']}")
    hashes = source_hashes()
    rows = []
    with gzip.open(out/RAW, "wt", compresslevel=6) as stream:
        for seed, budget, mode in orders():
            row = episode(robot, controllers[mode], template, seed, budget, mode)
            rows.append(row)
            stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False)+"\n")
            stream.flush()
            if len(rows)%8 == 0:
                print(f"{len(rows)}/64 complete", flush=True)
    if hashes != source_hashes():
        raise RuntimeError("A planner or protocol source changed during timing")
    summarize(rows, out)
    meta = dict(episodes=len(rows), releases_per_episode=old.RELEASES, budgets_ms=BUDGETS,
                seeds=SEEDS, methods=MODES, acceleration_mps2=1.,
                preparation="cold templates constructed before disjoint warmup", sources=hashes,
                archive_sha256=file_hash(out/RAW), model_manifest=robot.manifest,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                clarabel=clarabel.__version__, mujoco=mujoco.__version__, platform=platform.platform())
    (out/"protocol.json").write_text(json.dumps(meta, indent=2)+"\n")


def verify(model, out):
    robot = make_plant(model)
    meta = json.loads((out/"protocol.json").read_text())
    if meta["archive_sha256"] != file_hash(out/RAW) or robot.manifest != meta["model_manifest"]:
        raise ValueError("Archive or model does not match its source")
    with gzip.open(out/RAW, "rt") as f:
        rows = list(map(json.loads, f))
    if [(r["seed"], r["budget_ms"], r["mode"]) for r in rows] != list(orders()):
        raise ValueError("Missing or unordered episode")
    error = max(verify_episode(robot, r) for r in rows)
    summarize(rows, out)
    stats = dict(episodes=len(rows), releases=sum(len(r["plans"]) for r in rows),
                 maximum_physics_replay_error=error)
    (out/"verification.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    (measure if args.action == "measure" else verify)(args.model, args.out)
