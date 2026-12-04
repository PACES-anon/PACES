"""Deadline-coupled planar flight using the exact prior nonlinear plant and capture test."""

import argparse
import gzip
import hashlib
import io
import json
import os
import platform
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import scipy

from ..atcs_recovery.isolation import probe
from ..cross_task.design import digest, frozen_model, write_json
from ..cross_task.planner import InfeasiblePlan, Planner
from ..cross_task.run import TICK_NS, Dispatch, validate
from ..cross_task.tasks import (
    LIMIT_TOL,
    PERIOD,
    PHYSICS_DT,
    PITCH_LIMIT,
    TICKS,
    Plant,
    actuator_commands,
    metrics,
    physical_output,
    reference,
    terminal_reason,
)
from ..cross_task.verify import same
from . import design

METHODS = ("legacy_atcs", "legacy_screen", "atcs", "screen")
BUDGETS = (50, 100)
ORDERS = ("primary", "reverse")
STATE_NAMES = ("x", "z", "pitch", "vx", "vz", "pitch_rate")


class Legacy:
    def __init__(self, mode):
        self.model = frozen_model("rotor")
        self.search = Planner(self.model, mode)
        self.feedback = Dispatch(self.model)

    def reset(self):
        self.search.reset()

    def commit(self, plan):
        self.search.commit(plan)

    @property
    def previous(self):
        return self.search.previous

    def restore(self, history):
        self.search.restore(history)

    def plan(self, plant, case, slot, ref):
        return self.search.plan(plant.state, ref)

    def validate(self, plan, plant, case, slot, ref):
        validate(plan, self.model, plant.state)

    @staticmethod
    def motor_queue(plan):
        return actuator_commands("rotor", plan.inputs)

    @staticmethod
    def pack(plan):
        return {"inputs": plan.inputs.tolist(), "states": plan.states.tolist()}

    def command(self, queue, tick, plant, case, ref_tick):
        return self.feedback.command(queue, tick, plant.state)


def controller(method):
    if method.startswith("legacy_"):
        return Legacy(method.removeprefix("legacy_"))
    from .controller import make_controller

    return make_controller(method)


def schedule():
    """Round-robin methods, tasks, source cohorts and deadline order, then reverse."""
    grouped = {
        (cohort, task): sorted(
            (c for c in cases if c.task == task), key=lambda c: c.seed
        )
        for cohort, cases in design.cohorts().items()
        for task in ("rotor_brake", "rotor_intercept")
    }
    first = []
    for i in range(max(map(len, grouped.values()))):
        for j, ((cohort, _), cases) in enumerate(grouped.items()):
            if i >= len(cases):
                continue
            for k, budget in enumerate(BUDGETS[:: 1 if (i + j) % 2 == 0 else -1]):
                offset = (i + j + k) % len(METHODS)
                for mode in METHODS[offset:] + METHODS[:offset]:
                    first.append((cohort, cases[i], mode, budget))
    return [
        (o, *row) for o, seq in zip(ORDERS, (first, reversed(first))) for row in seq
    ]


def history(ctl):
    old = ctl.previous
    return (
        None
        if old is None
        else {
            "horizon": int(old.horizon),
            "objective": float(old.objective),
            "generators": old.generators.tolist(),
        }
    )


def propose(ctl, case, slot, plant, fresh, capture=None):
    """Time acquisition, forecast, search, validation and constructing the dispatchable queue."""
    start = perf_counter_ns()
    if fresh:
        ctl.reset()
    # Only observed states/forces and the public reference reach the planner.
    obs = SimpleNamespace(state=plant.state.copy(), actual=plant.actual.copy())
    ref = design.preview(case, slot).copy()
    try:
        p = ctl.plan(obs, case, slot, ref)
        ctl.validate(p, obs, case, slot, ref)
        motors = ctl.motor_queue(p)
        queue_length = p.horizon if isinstance(ctl, Legacy) else p.horizon * PERIOD
        if motors.shape != (queue_length, 4) or not np.all(np.isfinite(motors)):
            raise ValueError("The physical four-motor queue is invalid")
        queue = ctl.pack(p)
        error_kind = None
    except InfeasiblePlan as exc:
        p, queue, error_kind, count, reason = (
            None,
            {},
            "infeasible",
            exc.solved_lps,
            str(exc),
        )
    except RuntimeError as exc:
        if "HiGHS could not certify" not in str(exc):
            raise
        p, queue, error_kind, count, reason = None, {}, "numerical", None, str(exc)
    elapsed = perf_counter_ns() - start
    row = {
        "slot": slot,
        "elapsed_ns": elapsed,
        "latency_ms": elapsed / 1e6,
        "delivered": False,
        "observation": obs.state.tolist(),
        "actual_pair": obs.actual.tolist(),
        "history": history(ctl),
        "status": "accepted" if p is not None else "failed",
    }
    if p is None:
        row.update(error_kind=error_kind, solved_lps=count, reason=reason)
        if error_kind == "numerical":
            row["status"] = "numerical"
    else:
        row.update(
            queue,
            horizon=int(p.horizon),
            objective=float(p.objective),
            branch=p.branch,
            solved_lps=int(p.solved_lps),
            unreachable=int(p.unreachable),
            cost_skips=int(p.cost_skips),
            suffix_skips=int(p.suffix_skips),
        )
        row["motor_queue_shape"] = list(motors.shape)
        row["motor_queue_sha256"] = digest(motors)
        if capture is not None:
            # Absolute motor forces are mirror paired [front,rear,rear,front].
            pairs = motors[:, :2].copy()
            if not np.array_equal(motors, pairs[:, [0, 1, 1, 0]]):
                raise AssertionError("Four-motor symmetry no longer holds")
            capture[row["motor_queue_sha256"]] = pairs
        if isinstance(ctl, Legacy) and not np.array_equal(
            motors, actuator_commands("rotor", row["inputs"])
        ):
            raise ValueError(
                "Packed input pairs did not reproduce all four nominal motors"
            )
    return row, p


def replay_request(saved, plant):
    row = dict(saved)
    if row["status"] == "busy" or not np.allclose(
        np.r_[row["observation"], row["actual_pair"]],
        np.r_[plant.state, plant.actual],
        rtol=0,
        atol=1.0e-9,
    ):
        raise ValueError("Physical replay does not match the archived planning input")
    row.pop("install_tick", None)
    row["delivered"] = False
    row["status"] = (
        "accepted"
        if "inputs" in row
        else ("numerical" if row["error_kind"] == "numerical" else "failed")
    )
    return row


@lru_cache(maxsize=8)
def tick_refs(robot, task, direction):
    from ..cross_task.tasks import Case

    # Reference depends on task and direction only.
    c = Case("reference", robot, task, 0, (), direction)
    return reference(c, np.arange(TICKS + 1) * PHYSICS_DT)


def episode(cohort, case, mode, budget, order, ctl, archive=None, capture=None):
    model = frozen_model("rotor")
    loads = design.load(case)
    plant = Plant(case, model, loads)
    ctl.reset()
    legacy = mode.startswith("legacy_")
    if legacy:
        ctl.feedback = Dispatch(model)
    tick_ref = tick_refs(case.robot, case.task, case.direction)
    state = [plant.state.copy()]
    raw, applied, actual, logs = [], [], [], []
    busy_until, queue, pending = 0, None, None
    forces = np.zeros(2)
    for tick in range(TICKS):
        installed = pending is not None and tick == pending[0]
        if installed:
            _, queue, p = pending
            if archive is None:
                ctl.commit(p)
            queue.update(delivered=True, install_tick=tick)
            pending = None
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            if busy_until > tick:
                row = {
                    "slot": slot,
                    "status": "busy",
                    "latency_ms": None,
                    "solved_lps": None,
                    "delivered": False,
                }
                if archive is not None and archive["logs"][slot] != row:
                    raise ValueError("Unexpected busy release")
            else:
                fresh = (
                    queue is None or queue["slot"] != slot - 1 or queue["horizon"] == 1
                )
                if archive is None:
                    row, p = propose(ctl, case, slot, plant, fresh, capture)
                else:
                    row, p = replay_request(archive["logs"][slot], plant), None
                busy_until = tick + max(1, (row["elapsed_ns"] + TICK_NS - 1) // TICK_NS)
                if row["status"] == "accepted":
                    if row["elapsed_ns"] <= budget * 1_000_000:
                        pending = (busy_until, row, p)
                    else:
                        row["status"] = "late"
            logs.append(row)
        if not legacy or installed or tick % PERIOD == 0:
            forces = ctl.command(queue, tick, plant, case, tick_ref[tick])
        plant.step(forces)
        state.append(plant.state.copy())
        raw.append(plant.raw.copy())
        applied.append(plant.applied.copy())
        actual.append(plant.actual.copy())
        if terminal_reason(case, model, plant.state) is not None:
            break
    for row in logs:
        if row.get("elapsed_ns", 0) > (plant.tick - row["slot"] * PERIOD) * TICK_NS or (
            pending is not None and row is pending[1]
        ):
            row["status"] = "ended"
    m = metrics(case, model, state, raw, applied, actual)
    e = m["violation_events"]
    trace = np.column_stack((state[1:], raw, applied, actual, loads[: plant.tick]))
    limits = model["state_bounds"]
    outside = (plant.state < limits[:, 0]) | (plant.state > limits[:, 1])
    motor_torque = physical_output("rotor", np.asarray(actual))[:, -1]
    mask = abs(motor_torque) > PITCH_LIMIT + LIMIT_TOL
    return {
        "cohort": cohort,
        "case_id": case.case_id,
        "robot": case.robot,
        "task": case.task,
        "seed": case.seed,
        "direction": case.direction,
        "budget_ms": budget,
        "method": mode,
        "order": order,
        "logs": logs,
        "steps": m["steps"],
        "terminal": m["terminal"],
        "success": m["success"],
        "terminal_error": m["terminal_error"],
        "hold_max_error": m["hold_max_error"],
        "raw_events": e["raw"],
        "applied_events": e["applied"],
        "actual_events": e["actual"],
        "state_events": e["state"],
        "physical_motor_events": e["physical_motor"],
        "torque_events": int(np.count_nonzero(mask & ~np.r_[False, mask[:-1]])),
        "first_state_axes": [s for s, b in zip(STATE_NAMES, outside) if b],
        "exposure": {
            k: m[k]
            for k in (
                "axis_near_ticks",
                "axis_peak_fraction",
                "both_near_ticks",
                "active_ticks",
                "peak_abs_torque",
            )
        },
        "trace_sha256": digest(trace),
    }, trace


def replay_trace_for_report(row):
    case = next(
        c for c in design.cohorts()[row["cohort"]] if c.case_id == row["case_id"]
    )
    _, wave = episode(
        row["cohort"],
        case,
        row["method"],
        row["budget_ms"],
        row["order"],
        controller(row["method"]),
        archive=row,
    )
    return wave


def allocation_record(allocation, cpu):
    record = probe(allocation)
    if cpu is not None and record["affinity"] != [cpu]:
        raise ValueError(f"Requested CPU {cpu}, actual affinity {record['affinity']}")
    return record


def checked_sources():
    here = Path(__file__).resolve().parent
    return {
        str(p.relative_to(here.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [
            Path(__file__).resolve(),
            here / "design.py",
            here / "controller.py",
            here / "servo.c",
            here.parent / "cross_task/tasks.py",
            here.parent / "cross_task/planner.py",
            here.parent / "cross_task/design.py",
            here.parent / "cross_task/run.py",
            here / "inputs/design.json",
            here.parent / "cross_task/inputs/design.json",
        ]
        if p.exists()
    }


def measure(folder, allocation, cpu):
    folder.mkdir(exist_ok=True, parents=True)
    if any(
        (folder / p).exists()
        for p in (
            "protocol.json",
            "episodes.jsonl.gz",
            "episodes.partial.gz",
            "waveforms.npz",
            "waveforms.partial",
            "motor_pairs.partial",
            "motor_pairs.npz",
        )
    ):
        raise FileExistsError("Use a new output folder for each timing run")
    cases = design.cohorts()
    for c in (case for group in cases.values() for case in group):
        design.load(c)
        design.preview(c, 0)
    jobs = schedule()
    meta = {
        "source": "nonlinear simulation, measured delay",
        "allocation_start": allocation_record(allocation, cpu),
        "methods": METHODS,
        "budgets_ms": BUDGETS,
        "orders": ORDERS,
        "cases": {group: [asdict(c) for c in items] for group, items in cases.items()},
        "threads": {
            k: os.environ.get(k)
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "clock": "perf_counter_ns",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "schedule_size": len(jobs),
        "sources_sha256": checked_sources(),
        "setup_ms": {},
        "trace_columns": [
            "x",
            "z",
            "pitch",
            "vx",
            "vz",
            "pitch_rate",
            "raw_front",
            "raw_rear",
            "applied_front",
            "applied_rear",
            "actual_front",
            "actual_rear",
            "load_x",
            "load_z",
            "load_pitch",
        ],
    }
    ctls = {}
    c = next(iter(cases.values()))[0]
    for mode in METHODS:
        start = perf_counter_ns()
        ctl = ctls[mode] = controller(mode)
        # Compile common templates and issue one unmeasured equilibrium query.
        z = SimpleNamespace(
            state=np.array([0.0, 1.5, 0.0, 0.0, 0.0, 0.0]), actual=np.zeros(2)
        )
        ref = np.repeat(z.state[None], frozen_model("rotor")["cap"] + 1, axis=0)
        p = ctl.plan(z, c, 0, ref)
        ctl.validate(p, z, c, 0, ref)
        ctl.reset()
        meta["setup_ms"][mode] = (perf_counter_ns() - start) / 1.0e6
    write_json(folder / "protocol.json", meta)
    known, known_motors = set(), set()
    with (
        gzip.open(
            folder / "episodes.partial.gz", "wt", encoding="utf8", compresslevel=3
        ) as f,
        ZipFile(
            folder / "waveforms.partial", "w", compression=ZIP_DEFLATED, compresslevel=3
        ) as waves,
        ZipFile(
            folder / "motor_pairs.partial",
            "w",
            compression=ZIP_DEFLATED,
            compresslevel=3,
        ) as motors,
    ):
        for i, (order, cohort, c, mode, budget) in enumerate(jobs, 1):
            capture = {}
            row, wave = episode(
                cohort, c, mode, budget, order, ctls[mode], capture=capture
            )
            for key, pairs in capture.items():
                if key not in known_motors:
                    s = io.BytesIO()
                    np.save(s, pairs.astype("<f8"), allow_pickle=False)
                    motors.writestr(key + ".npy", s.getvalue())
                    known_motors.add(key)
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            f.flush()
            key = row["trace_sha256"]
            if key not in known:
                s = io.BytesIO()
                np.save(s, wave.astype("<f8"), allow_pickle=False)
                waves.writestr(key + ".npy", s.getvalue())
                known.add(key)
            if i % 4 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    meta["allocation_end"] = allocation_record(allocation, cpu)
    write_json(folder / "protocol.json", meta)
    os.replace(folder / "waveforms.partial", folder / "waveforms.npz")
    os.replace(folder / "motor_pairs.partial", folder / "motor_pairs.npz")
    os.replace(folder / "episodes.partial.gz", folder / "episodes.jsonl.gz")


def replay(folder):
    ctls = {m: controller(m) for m in METHODS}
    count = identical = 0
    peak = 0.0
    with (
        gzip.open(folder / "episodes.jsonl.gz", "rt") as f,
        np.load(folder / "waveforms.npz", allow_pickle=False) as waves,
    ):
        for (order, cohort, c, mode, budget), line in zip(schedule(), f, strict=True):
            old = json.loads(line)
            row, wave = episode(cohort, c, mode, budget, order, ctls[mode], archive=old)
            old_key, new_key = old.pop("trace_sha256"), row.pop("trace_sha256")
            if not same(old, row):
                raise AssertionError(
                    (
                        c.case_id,
                        mode,
                        budget,
                        order,
                        [k for k in old if not same(old[k], row.get(k))],
                    )
                )
            expected = waves[old_key]
            if expected.shape != wave.shape or digest(expected) != old_key:
                raise ValueError("Archived wave did not match the episode")
            peak = max(peak, float(np.max(abs(wave - expected))))
            if peak > 1.0e-9:
                raise AssertionError((c.case_id, mode, budget, order, peak))
            identical += old_key == new_key
            count += 1
    return {"episodes": count, "bit_identical": identical, "peak_abs_error": peak}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.data, args.allocation, args.cpu)
    else:
        print(json.dumps(replay(args.data)))
