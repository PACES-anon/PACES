"""Original cohort only: terminal regulation on/off with exactly 50 ms delivery."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import ctypes
from functools import lru_cache
import hashlib
from itertools import count
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np

from ..cross_task.design import frozen_cases, frozen_model, write_json
from ..cross_task.tasks import TICKS, Plant, metrics, terminal_reason
from . import design, runner
from .controller import make_controller

HERE = Path(__file__).resolve().parent
SERVO = HERE / "servo.c"
DELAY_NS = 50_000_000
CONDITIONS = ("tracking", "tracking_and_regulation", "no_plan")


def tracking_only_source():
    # Build the measured source under one intervention, applied to both
    # tracking and the nested (nominal, zero-disturbance) command rollout.
    source = SERVO.read_text()
    gate = "blend = blend*blend*(3.-2.*blend);"
    if source.count(gate) != 1:
        raise ValueError("Expected exactly one terminal-regulator activation")
    return source.replace(gate, "blend = 0.;")


@lru_cache(maxsize=2)
def controller(condition):
    ctl = make_controller("screen")
    if condition == "tracking":
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            src = path / "tracking_only.c"
            src.write_text(tracking_only_source())
            libpath = path / "tracking_only.so"
            subprocess.run(
                [
                    os.environ.get("CC", "cc"),
                    "-std=c99",
                    "-O2",
                    "-fPIC",
                    "-shared",
                    str(src),
                    "-o",
                    str(libpath),
                    "-lm",
                ],
                check=True,
            )
            native = ctypes.CDLL(str(libpath))
            for key in ("track", "rollout"):
                fn = getattr(native, key)
                fn.argtypes = getattr(ctl.native, key).argtypes
                fn.restype = None
            ctl.native = native
    return ctl


def no_plan(case):
    # This is the equilibrium motor request issued by the measured dispatcher
    # before its first queue arrives. Never install a queue in this control.
    model = frozen_model("rotor")
    ctl = controller("tracking_and_regulation")
    plant = Plant(case, model, design.load(case))
    states, raw, applied, actual = [plant.state.copy()], [], [], []
    for tick in range(TICKS):
        plant.step(ctl.command(None, tick, plant, case, None))
        states.append(plant.state.copy())
        raw.append(plant.raw.copy())
        applied.append(plant.applied.copy())
        actual.append(plant.actual.copy())
        if terminal_reason(case, model, plant.state) is not None:
            break
    measures = metrics(case, model, states, raw, applied, actual)
    return dict(
        steps=measures["steps"],
        terminal=measures["terminal"],
        success=measures["success"],
        hold_max_error=measures["hold_max_error"],
        state_events=measures["violation_events"]["state"],
        raw_events=measures["violation_events"]["raw"],
        actual_events=measures["violation_events"]["actual"],
        logs=[],
    )


def inspect_case(item):
    case, condition = item
    if condition == "no_plan":
        row = no_plan(case)
    else:
        # The runner reads the clock once at start and once at return. Both
        # feasible and infeasible requests occupy exactly ten physics steps.
        with patch.object(runner, "perf_counter_ns", count(step=DELAY_NS).__next__):
            row, _ = runner.episode(
                "original", case, "screen", 50, "fixed", controller(condition)
            )
        if not all(log["elapsed_ns"] == DELAY_NS for log in row["logs"]):
            raise AssertionError("Fixed-delay scheduling changed")
    installed = [q for q in row["logs"] if q["delivered"]]
    return dict(
        condition=condition,
        case_id=case.case_id,
        direction=case.direction,
        released=len(row["logs"]),
        installed=len(installed),
        first_install_tick=installed[0]["install_tick"] if installed else None,
        **{
            key: row[key]
            for key in (
                "steps",
                "terminal",
                "success",
                "hold_max_error",
                "state_events",
                "raw_events",
                "actual_events",
            )
        },
    )


def run(workers):
    original = [c for c in frozen_cases() if c.robot == "rotor"]
    tasks = [(c, mode) for mode in CONDITIONS for c in original]
    if workers == 1:
        rows = list(map(inspect_case, tasks))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(inspect_case, tasks))
    groups = {}
    thresholds = frozen_model("rotor")["thresholds"]
    for mode in CONDITIONS:
        group = [r for r in rows if r["condition"] == mode]
        finished = [r for r in group if r["terminal"] == "finished"]
        errors = np.asarray([r["hold_max_error"] for r in finished]).reshape(-1, 6)
        groups[mode] = dict(
            cases=len(group),
            full_duration=len(finished),
            captures=sum(r["success"] for r in group),
            dwell_pitch_rate_range_rad_s=(
                [float(errors[:, 5].min()), float(errors[:, 5].max())]
                if len(finished)
                else None
            ),
            completed_dwell_miss_by_axis=dict(
                zip(runner.STATE_NAMES, (errors > thresholds).sum(axis=0).tolist())
            ),
            state_events=sum(r["state_events"] for r in group),
            raw_events=sum(r["raw_events"] for r in group),
            actual_events=sum(r["actual_events"] for r in group),
            installed=sum(r["installed"] for r in group),
        )
    return dict(
        cohort="original",
        method="same strictly screened ATCS guidance for both planned arms",
        injected_delay_ms=50,
        search_deadline_ms=50,
        exposed_physical_state=[
            "x",
            "z",
            "pitch",
            "vx",
            "vz",
            "pitch_rate",
            "motor_front",
            "motor_rear",
        ],
        servo_sha256=hashlib.sha256(SERVO.read_bytes()).hexdigest(),
        tracking_only_servo_sha256=hashlib.sha256(
            tracking_only_source().encode()
        ).hexdigest(),
        summary=groups,
        cases=rows,
    )


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", type=Path, required=True)
    args.add_argument("--workers", type=int, default=1)
    parsed = args.parse_args()
    results = run(parsed.workers)
    parsed.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(parsed.out, results)
    print(results["summary"])
