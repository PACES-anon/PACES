"""Measured closed-loop scheduling for held-out planar flight and arm tasks."""

import argparse
from dataclasses import asdict
from functools import lru_cache
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
from time import perf_counter_ns

import numpy as np
import scipy

from ..atcs_recovery.isolation import probe
from .design import (
    BUDGETS,
    HERE,
    INPUT,
    METHODS,
    ROBOTS,
    design,
    digest,
    frozen_cases,
    frozen_model,
    preview,
    programs,
    schedule,
    write_json,
)
from .planner import InfeasiblePlan, Planner
from .tasks import (
    ARM_LIMITS,
    PITCH_LIMIT,
    LIMIT_TOL,
    PERIOD,
    PHYSICS_DT,
    TICKS,
    Plant,
    actuator_commands,
    metrics,
    physical_output,
    terminal_reason,
)

TICK_NS = round(PHYSICS_DT * 1e9)


@lru_cache(maxsize=2)
def maps(robot):
    model = frozen_model(robot)
    a, b = model["A_tick"], model["B_tick"]
    powers = [np.eye(len(a))]
    inputs = [np.zeros_like(b)]
    for j in range(model["cap"] * PERIOD):
        if j < PERIOD:
            inputs.append(a @ inputs[-1] + b)
        powers.append(a @ powers[-1])
    return np.array(powers), np.array(inputs)


class Dispatch:
    def __init__(self, model):
        self.model = model
        self.A, self.B = maps(model["robot"])
        self.slot = None
        self.anchor_tick = 0
        self.offset = np.zeros(len(model["q"]))

    def command(self, queue, tick, state):
        if queue is None:
            return np.zeros(len(self.model["r"]))
        slot = queue["slot"]
        idx, sub = divmod(tick - slot * PERIOD, PERIOD)
        if idx >= queue["horizon"]:
            return np.zeros(len(self.model["r"]))
        u = np.array(queue["inputs"][idx])
        center = self.A[sub] @ queue["states"][idx] + self.B[sub] @ u
        if self.slot != slot:
            self.anchor_tick = tick
            self.slot = slot
            self.offset = state - center
        error = state - (center + self.A[tick - self.anchor_tick] @ self.offset)
        return u + self.model["K"] @ error


def validate(plan, model, x):
    n = plan.horizon
    if not (
        1 <= n <= model["cap"]
        and plan.inputs.shape == (n, len(model["r"]))
        and plan.states.shape == (n + 1, len(x))
    ):
        raise ValueError("Bad returned dimensions")
    motors = actuator_commands(model["robot"], plan.inputs)
    boxes = model["input_bounds"]
    if (
        not np.isfinite(motors).all()
        or not np.isfinite(plan.states).all()
        or not np.isfinite(plan.objective)
        or max(abs(plan.states[0] - x)) > 1e-6
        or np.any(plan.inputs < boxes[:, 0] - LIMIT_TOL)
        or np.any(plan.inputs > boxes[:, 1] + LIMIT_TOL)
        or np.any(plan.inputs @ model["C_u"].T > model["d_u"] + LIMIT_TOL)
        or np.max(
            abs(
                plan.states[1:]
                - plan.states[:-1] @ model["A"].T
                - plan.inputs @ model["B"].T
            )
        )
        > 1e-6
    ):
        raise ValueError("Returned queue failed the common physical or dynamics checks")


def request(ctl, case, slot, plant, reset):
    start = perf_counter_ns()
    model = plant.model
    if reset:
        ctl.reset()
    x = plant.state.copy()
    ref = preview(case, slot).copy()
    reason = None
    try:
        plan = ctl.plan(x, ref)
        validate(plan, model, x)
        kind = None
    except InfeasiblePlan as exc:
        plan = None
        kind = "infeasible"
        reason = str(exc)
        count = exc.solved_lps
    except RuntimeError as exc:
        if "HiGHS could not certify" not in str(exc):
            raise
        plan = None
        kind = "numerical"
        reason = str(exc)
        count = None
    elapsed = perf_counter_ns() - start
    previous = ctl.previous
    row = dict(
        slot=slot,
        status="accepted"
        if plan
        else ("failed" if kind == "infeasible" else "numerical"),
        elapsed_ns=elapsed,
        latency_ms=elapsed / 1e6,
        delivered=False,
        observation=x.tolist(),
        history=None
        if previous is None
        else dict(
            horizon=previous.horizon,
            objective=previous.objective,
            generators=previous.generators.tolist(),
        ),
    )
    if plan is not None:
        row.update(
            horizon=plan.horizon,
            objective=plan.objective,
            branch=plan.branch,
            inputs=plan.inputs.tolist(),
            states=plan.states.tolist(),
            solved_lps=plan.solved_lps,
            unreachable=plan.unreachable,
            cost_skips=plan.cost_skips,
            suffix_skips=plan.suffix_skips,
        )
    else:
        row.update(error_kind=kind, reason=reason, solved_lps=count)
    return row, plan


def run_episode(case, arm, budget, order, ctl=None, archive=None):
    model = frozen_model(case.robot)
    plant = Plant(case, model, programs()[case.case_id + "_load"])
    feedback = Dispatch(model)
    if ctl is not None:
        ctl.reset()
    pending = None
    queue = None
    busy = 0
    logs = []
    forces = np.zeros(len(model["r"]))
    states = [plant.state.copy()]
    raw, applied, actual = [], [], []
    for tick in range(TICKS):
        installed = False
        if pending and tick == pending[0]:
            _, queue, plan = pending
            if ctl is not None:
                ctl.commit(plan)
            queue["delivered"] = True
            queue["install_tick"] = tick
            pending = None
            installed = True
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            if busy > tick:
                row = dict(
                    slot=slot,
                    status="busy",
                    latency_ms=None,
                    solved_lps=None,
                    delivered=False,
                )
            else:
                if archive is None:
                    reset = (
                        queue is None
                        or queue["slot"] != slot - 1
                        or queue["horizon"] == 1
                    )
                    row, plan = request(ctl, case, slot, plant, reset)
                else:
                    row = dict(archive["logs"][slot])
                    if row["status"] == "busy":
                        raise ValueError("Replay differs at a busy slot")
                    plan = None
                    row.pop("install_tick", None)
                    row["delivered"] = False
                    row["status"] = (
                        "accepted"
                        if "inputs" in row
                        else (
                            "numerical"
                            if row["error_kind"] == "numerical"
                            else "failed"
                        )
                    )
                busy = tick + max(1, (row["elapsed_ns"] + TICK_NS - 1) // TICK_NS)
                if row["status"] == "accepted":
                    if row["elapsed_ns"] <= budget * 1_000_000:
                        pending = (busy, row, plan)
                    else:
                        row["status"] = "late"
            logs.append(row)
        if installed or tick % PERIOD == 0:
            forces = feedback.command(queue, tick, plant.state)
        plant.step(forces)
        states.append(plant.state.copy())
        for bucket, values in (
            (raw, plant.raw),
            (applied, plant.applied),
            (actual, plant.actual),
        ):
            bucket.append(values.copy())
        if terminal_reason(case, model, plant.state) is not None:
            break
    for row in logs:
        if row.get("elapsed_ns", 0) > (plant.tick - row["slot"] * PERIOD) * TICK_NS or (
            pending and row is pending[1]
        ):
            row["status"] = "ended"
    m = metrics(case, model, states, raw, applied, actual)
    e = m["violation_events"]
    physical = physical_output(case.robot, np.array(actual))
    torque_mask = (
        abs(physical[:, -1]) > PITCH_LIMIT + LIMIT_TOL
        if case.robot == "rotor"
        else np.any(abs(physical) > ARM_LIMITS + LIMIT_TOL, axis=1)
    )
    trace = np.column_stack(
        (
            np.array(states[1:]),
            raw,
            applied,
            actual,
            programs()[case.case_id + "_load"][: plant.tick],
        )
    )
    result = dict(
        case_id=case.case_id,
        robot=case.robot,
        task=case.task,
        seed=case.seed,
        budget_ms=budget,
        method=arm,
        order=order,
        logs=logs,
        steps=m["steps"],
        terminal=m["terminal"],
        success=m["success"],
        terminal_error=m["terminal_error"],
        hold_max_error=m["hold_max_error"],
        raw_events=e["raw"],
        applied_events=e["applied"],
        actual_events=e["actual"],
        state_events=e["state"],
        torque_events=int(np.sum(torque_mask & ~np.r_[False, torque_mask[:-1]])),
        exposure={
            k: m[k]
            for k in (
                "axis_near_ticks",
                "axis_peak_fraction",
                "both_near_ticks",
                "active_ticks",
                "peak_abs_torque",
            )
        },
        trace_sha256=digest(trace),
    )
    if case.robot == "rotor":
        result["physical_motor_events"] = e["physical_motor"]
    return result, trace


def reserved(allocation):
    result = probe(allocation)
    if not result["physical_exclusive"] or len(result["affinity"]) != 1:
        raise ValueError(
            "This protocol requires a reserved host or physical core and a single-CPU affinity"
        )
    return result


def measure(out, allocation):
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / f).exists()
        for f in ("protocol.json", "episodes.jsonl.gz", "episodes.partial.gz")
    ):
        raise FileExistsError("Use a new measurement directory")
    programs()
    meta = dict(
        source="nonlinear_closed_loop_simulation",
        allocation_start=reserved(allocation),
        methods=METHODS,
        budgets_ms=BUDGETS,
        cases=[asdict(c) for c in frozen_cases()],
        design_sha256=hashlib.sha256((INPUT / "design.json").read_bytes()).hexdigest(),
        scipy=scipy.__version__,
        numpy=np.__version__,
        platform=platform.platform(),
        python=platform.python_version(),
        clock="perf_counter_ns",
        setup_ms={},
        decrement={},
        sources_sha256={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in [
                Path(__file__),
                HERE / "tasks.py",
                HERE / "design.py",
                HERE / "planner.py",
            ]
        },
    )
    ctls = {}
    for robot in ROBOTS:
        m = frozen_model(robot)
        maps(robot)
        equilibrium = np.zeros(len(m["q"]))
        if robot == "rotor":
            equilibrium[1] = 1.5
        else:
            equilibrium[:2] = [0.1, 0.55]
        for arm in METHODS:
            start = perf_counter_ns()
            ctls[robot, arm] = Planner(m, arm)
            meta["setup_ms"][f"{robot}/{arm}"] = (perf_counter_ns() - start) / 1e6
            meta["decrement"][robot] = ctls[robot, arm].decrement
            ctls[robot, arm].plan(
                equilibrium, np.repeat(equilibrium[None, :], m["cap"] + 1, axis=0)
            )
    write_json(out / "protocol.json", meta)
    all_runs = schedule()
    with gzip.open(out / "episodes.partial.gz", "wt", encoding="utf8") as f:
        for i, (order, case, arm, budget) in enumerate(all_runs, 1):
            row, _ = run_episode(case, arm, budget, order, ctls[case.robot, arm])
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            f.flush()
            if i % 24 == 0:
                print(f"{i}/{len(all_runs)}", flush=True)
    meta["allocation_end"] = reserved(allocation)
    write_json(out / "protocol.json", meta)
    os.replace(out / "episodes.partial.gz", out / "episodes.jsonl.gz")


def replay(data):
    n = 0
    with gzip.open(data / "episodes.jsonl.gz", "rt") as stream:
        for (order, c, m, b), line in zip(schedule(), stream, strict=True):
            saved = json.loads(line)
            row, _ = run_episode(c, m, b, order, archive=saved)
            if row != saved:
                raise AssertionError(
                    (c.case_id, m, b, order, [k for k in row if row[k] != saved[k]])
                )
            n += 1
    print(f"{n} complete physics and command histories matched the measured digests")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "replay"))
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--allocation", type=Path)
    args = p.parse_args()
    if args.action == "measure":
        measure(args.data, args.allocation)
    else:
        replay(args.data)
