"""Measure or replay the two variable-horizon planners on the same vertical quadrotor."""

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import subprocess
from time import perf_counter_ns

import numpy as np
import scipy

from .atcs import AltitudeATCS, InfeasiblePlan
from .plant import (
    BASE_HEIGHT_M,
    COMMAND_MAX_N,
    COMMAND_MIN_N,
    DT,
    G,
    MASS_KG,
    MIX,
    MOTOR_MAX_N,
    MOTOR_MIN_N,
    Plant,
    TASKS,
    cases,
    reference,
    wrench,
)


MODEL = dict(
    dt=0.15,
    mass=MASS_KG,
    gravity=G,
    thrust_bounds=(4 * COMMAND_MIN_N, 4 * COMMAND_MAX_N),
    state_bounds=((0.2, 3.2), (-1.8, 1.8)),
    disturbance=(0.004, 0.035),
    gain=(-2.4, -2.8),
    horizon_cap=36,
    gamma_z=0.7,
    gamma_v=0.25,
    state_weights=(1.0, 0.4),
)
PERIOD = round(MODEL["dt"] / DT)
TICKS = round(6.0 / DT)
FINAL_HOLD = round(0.5 / DT)
METRE_LIMIT, SPEED_LIMIT = 0.10, 0.15
BUDGETS = (50, 100)
METHODS = ("atcs", "paces")
FORCE_TOL = 1.0e-6
TORQUE_LIMITS = np.abs(MIX[1:]).sum(axis=1) * (MOTOR_MAX_N - MOTOR_MIN_N) / 2


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")


def protocol():
    return dict(
        source="desktop_simulation",
        tasks=list(TASKS),
        cases=[asdict(c) for c in cases()],
        methods=list(METHODS),
        budgets_ms=list(BUDGETS),
        period_s=PERIOD * DT,
        duration_s=TICKS * DT,
        physics_step_s=DT,
        terminal_hold_s=FINAL_HOLD * DT,
        terminal_position_m=METRE_LIMIT,
        terminal_speed_mps=SPEED_LIMIT,
        model=MODEL,
        host=platform.platform(),
        machine=platform.machine(),
        python=sys.version.split()[0],
        scipy=scipy.__version__,
        numpy=np.__version__,
        highs_threads=1,
        clock="perf_counter_ns",
        timing="observation and reference to validated nominal queue",
        repeats="primary list and its exact reversal",
        actuator_tolerance=FORCE_TOL,
    )


def schedule():
    base = []
    for index, case in enumerate(cases()):
        budgets = BUDGETS if index % 2 == 0 else BUDGETS[::-1]
        for j, b in enumerate(budgets):
            methods = METHODS if (index + j) % 2 == 0 else METHODS[::-1]
            base.extend((case, m, b) for m in methods)
    return [
        (order, c, m, b)
        for order, seq in (("primary", base), ("reverse", base[::-1]))
        for c, m, b in seq
    ]


def validate_queue(plan, state):
    n = plan.horizon
    if (
        n < 1
        or n > MODEL["horizon_cap"]
        or plan.thrusts.shape != (n,)
        or plan.states.shape != (n + 1, 2)
    ):
        raise RuntimeError("Invalid plan dimensions")
    if (
        not np.isfinite(plan.objective)
        or not np.isfinite(plan.states).all()
        or not np.isfinite(plan.thrusts).all()
        or np.max(abs(plan.states[0] - state)) > 1e-6
        or min(plan.thrusts) < 4 * COMMAND_MIN_N - FORCE_TOL
        or max(plan.thrusts) > 4 * COMMAND_MAX_N + FORCE_TOL
    ):
        raise RuntimeError("Returned queue violates the common physical interface")


def request(controller, plant, case, slot, reset):
    start = perf_counter_ns()
    if reset:
        controller.reset()
    state = plant.state.copy()
    target = reference(
        case, plant.time + np.arange(MODEL["horizon_cap"] + 1) * MODEL["dt"]
    )
    try:
        plan = controller.plan(state, target)
    except InfeasiblePlan as exc:
        elapsed = perf_counter_ns() - start
        return dict(
            slot=slot,
            latency_ms=elapsed / 1e6,
            elapsed_ns=elapsed,
            delivered=False,
            status="failed",
            solved_lps=exc.solved_lps,
            reason=str(exc),
        ), None
    validate_queue(plan, state)
    elapsed = perf_counter_ns() - start
    # Serialization and experimental bookkeeping start after the queue has been checked.
    return dict(
        slot=slot,
        latency_ms=elapsed / 1e6,
        elapsed_ns=elapsed,
        delivered=False,
        status="accepted",
        branch=plan.branch,
        horizon=plan.horizon,
        objective=plan.objective,
        solved_lps=plan.solved_lps,
        prefix_skips=plan.prefix_skips,
        time_skips=plan.time_skips,
        thrusts=plan.thrusts.tolist(),
        states=plan.states.tolist(),
    ), plan


def motor_command(queue, tick, state):
    if queue is None:
        return MASS_KG * G
    age = tick - queue["slot"] * PERIOD
    stage, substep = divmod(age, PERIOD)
    if stage >= queue["horizon"]:
        return MASS_KG * G
    nominal_thrust = queue["thrusts"][stage]
    height, speed = queue["states"][stage]
    h = substep * DT
    acceleration = nominal_thrust / MASS_KG - G
    nominal_state = np.array(
        (height + speed * h + 0.5 * acceleration * h * h, speed + acceleration * h)
    )
    return float(nominal_thrust + np.dot(MODEL["gain"], state - nominal_state))


def episode(case, method, budget, order, controller=None, archive=None, *,
            dispatch=motor_command, submit=request, plant_factory=Plant):
    plant = plant_factory(case)
    if controller is not None:
        controller.reset()
    queue = pending = None
    busy_until = 0
    logs = []
    counts = dict.fromkeys(("raw", "applied", "actual", "torque"), 0)
    previous = dict.fromkeys(counts, False)
    raw_peaks = dict.fromkeys(counts, 0.0)
    trace = []
    errors = []
    terminal = "finished"
    force = MASS_KG * G
    for tick in range(TICKS):
        installed = False
        # Accept a completed plan before any new release at the same tick.
        if pending and tick == pending[0]:
            _, entry, plan = pending
            entry["delivered"] = True
            entry["install_tick"] = tick
            if controller is not None:
                controller.commit(plan)
            queue, pending, installed = entry, None, True
        if tick % PERIOD == 0:
            slot = tick // PERIOD
            if tick < busy_until:
                entry = dict(
                    slot=slot,
                    status="busy",
                    delivered=False,
                    latency_ms=None,
                    solved_lps=None,
                )
            else:
                if archive is None:
                    reset = (
                        queue is None
                        or queue["slot"] != slot - 1
                        or queue["horizon"] == 1
                    )
                    entry, plan = submit(controller, plant, case, slot, reset)
                else:
                    entry = dict(archive["logs"][slot])
                    if entry["slot"] != slot or entry["status"] == "busy":
                        raise AssertionError(
                            "Archive disagrees with occupied planner slot"
                        )
                    entry.pop("install_tick", None)
                    entry["delivered"] = False
                    entry["status"] = "accepted" if "thrusts" in entry else "failed"
                    plan = None
                ticks_to_finish = max(
                    1, (entry["elapsed_ns"] + round(DT * 1e9) - 1) // round(DT * 1e9)
                )
                busy_until = tick + ticks_to_finish
                if entry["status"] == "accepted":
                    if entry["elapsed_ns"] > budget * 1_000_000:
                        entry["status"] = "late"
                    else:
                        pending = (busy_until, entry, plan)
            logs.append(entry)
        if installed or tick % PERIOD == 0:
            force = dispatch(queue, tick, plant.state)
        plant.step(np.full(4, force / 4))

        def excess(motors, low, high):
            return max(0.0, float(np.max(motors) - high), float(low - np.min(motors)))

        magnitudes = dict(
            raw=excess(plant.raw_motor_n, COMMAND_MIN_N, COMMAND_MAX_N),
            applied=excess(plant.accepted_motor_n, COMMAND_MIN_N, COMMAND_MAX_N),
            actual=excess(plant.motor_n, MOTOR_MIN_N, MOTOR_MAX_N),
            torque=max(
                0.0, float(np.max(np.abs(wrench(plant.motor_n)[1:]) - TORQUE_LIMITS))
            ),
        )
        for key, magnitude in magnitudes.items():
            violated = magnitude > FORCE_TOL
            counts[key] += int(violated and not previous[key])
            previous[key] = violated
            raw_peaks[key] = max(magnitude, raw_peaks[key])
        trace.append(
            (
                *plant.state,
                force,
                plant.accepted_motor_n.sum(),
                plant.motor_n.sum(),
                plant.external_acceleration,
            )
        )
        errors.append(abs(plant.state - reference(case, plant.time)))
        if plant.state[0] <= 0:
            terminal = "ground"
            break
        if (
            not MODEL["state_bounds"][0][0]
            <= plant.state[0]
            <= MODEL["state_bounds"][0][1]
            or not MODEL["state_bounds"][1][0]
            <= plant.state[1]
            <= MODEL["state_bounds"][1][1]
        ):
            terminal = "envelope"
            break
    for entry in logs:
        remaining = (plant.tick - entry["slot"] * PERIOD) * round(DT * 1e9)
        if entry.get("elapsed_ns", 0) > remaining or (pending and entry is pending[1]):
            entry["status"] = "ended"
    tail = np.max(errors[-FINAL_HOLD:], axis=0)
    success = bool(
        terminal == "finished" and tail[0] <= METRE_LIMIT and tail[1] <= SPEED_LIMIT
    )
    digest = hashlib.sha256(np.asarray(trace, dtype="<f8").tobytes()).hexdigest()
    return dict(
        case_id=case.case_id,
        task=case.task,
        method=method,
        budget_ms=budget,
        order=order,
        seed=case.seed,
        terminal=terminal,
        success=success,
        steps=plant.tick,
        terminal_position_m=float(errors[-1][0]),
        terminal_speed_mps=float(errors[-1][1]),
        hold_max_position_m=float(tail[0]),
        hold_max_speed_mps=float(tail[1]),
        actuator_violations=counts,
        violation_peaks=raw_peaks,
        trace_sha256=digest,
        logs=logs,
    )


def measure(out):
    out.mkdir(parents=True, exist_ok=True)
    # Keep the archive atomic. Existing completed measurements may be replayed at will.
    for filename in ("episodes.jsonl.gz", "protocol.json", "episodes.partial.gz"):
        if (out / filename).exists():
            raise FileExistsError(f"Use a fresh measurement directory: {out}")
    meta = protocol()
    meta["processor"] = (
        subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
        if sys.platform == "darwin"
        else platform.machine()
    )
    meta["loadavg_at_start"] = os.getloadavg()
    meta["logical_cpu_count"] = os.cpu_count()
    meta["sources_sha256"] = {
        name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        for name in ("run.py", "plant.py", "atcs.py")
    }
    setup = {}
    controllers = {}
    for mode in METHODS:
        start = perf_counter_ns()
        controllers[mode] = AltitudeATCS(**MODEL, search=mode)
        setup[mode] = (perf_counter_ns() - start) / 1.0e6
        controllers[mode].plan([BASE_HEIGHT_M, 0.0], [BASE_HEIGHT_M, 0.0])
    meta["setup_ms"] = setup
    meta["decrement"] = controllers["atcs"].decrement
    write_json(out / "protocol.json", meta)
    with gzip.open(out / "episodes.partial.gz", "wt", encoding="utf8") as stream:
        for i, (order, case, mode, budget) in enumerate(schedule(), start=1):
            load = os.getloadavg()
            row = episode(case, mode, budget, order, controllers[mode])
            row["host_loadavg_before"] = load
            stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            if i % 12 == 0:
                print(f"{i}/96 episodes", flush=True)
    os.replace(out / "episodes.partial.gz", out / "episodes.jsonl.gz")


def replay(folder):
    count = 0
    with gzip.open(folder / "episodes.jsonl.gz", "rt", encoding="utf8") as stream:
        for (order, case, method, budget), line in zip(schedule(), stream, strict=True):
            stored = json.loads(line)
            stored.pop("host_loadavg_before", None)
            result = episode(case, method, budget, order, archive=stored)
            if result != stored:
                keys = [k for k in result if result[k] != stored.get(k)]
                raise AssertionError(
                    f"Replay differs for {case.case_id}, {method}: {keys}"
                )
            count += 1
    print(f"{count} episodes replayed with identical installs, traces and event counts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "replay"))
    parser.add_argument("--data", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "measure":
        measure(args.data)
    else:
        replay(args.data)
