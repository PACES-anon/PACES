"""Separate the effects of measured delivery delay and the modeled plant in frozen cases."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import hashlib
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from .design import INPUT, METHODS, frozen_cases, frozen_model, programs, write_json
from .planner import Planner
from .run import Dispatch, request
from .tasks import PERIOD, PHYSICS_DT, TICKS, Plant, metrics, terminal_reason

AXES = {
    "rotor": ("x", "z", "pitch", "vx", "vz", "pitch_rate"),
    "arm": ("shoulder", "elbow", "shoulder_rate", "elbow_rate"),
}


@lru_cache(maxsize=2)
def load_map(robot):
    """Exact substep ZOH map for the archived acceleration on the velocity states."""
    model = frozen_model(robot)
    nx = len(model["A"])
    nv = nx // 2
    matrix = np.zeros((nx + nv, nx + nv))
    matrix[:nx, :nx] = model["Ac"]
    matrix[nv:nx, nx:] = np.eye(nv)
    return expm(matrix * PHYSICS_DT)[:nx, nx:]


class LinearPlant(Plant):
    """Exact predictor dynamics, immediate force tracking, same command envelope and gusts."""

    def step(self, u):
        model = self.model
        self.raw = np.asarray(u, dtype=float).copy()
        if self.robot == "rotor":
            # Orthogonal sum/difference coordinates of the frozen pair-force diamond.
            bounds = model["d_u"]
            summed, diff = np.clip(
                [self.raw.sum(), self.raw[1] - self.raw[0]],
                [-bounds[1], -bounds[3]],
                [bounds[0], bounds[2]],
            )
            self.applied = np.array([summed - diff, summed + diff]) * 0.5
        else:
            self.applied = np.clip(
                self.raw, model["input_bounds"][:, 0], model["input_bounds"][:, 1]
            )
        self.actual = self.applied.copy()
        self.state = (
            model["A_tick"] @ self.state
            + model["B_tick"] @ self.actual
            + load_map(self.robot) @ self._dist[self.tick]
        )
        self.tick += 1
        return self.state


@lru_cache(maxsize=6)
def controller(robot, mode):
    return Planner(frozen_model(robot), mode)


def immediate_episode(args):
    case, mode, kind = args
    model = frozen_model(case.robot)
    plant_class = Plant if kind == "nonlinear" else LinearPlant
    plant = plant_class(case, model, programs()[case.case_id + "_load"])
    ctl = controller(case.robot, mode)
    ctl.reset()
    feedback = Dispatch(model)
    queue = None
    states = [plant.state.copy()]
    raw = []
    applied = []
    actual = []
    residuals = []
    outcomes = Counter()
    branch_counts = Counter()
    load_fits = 0
    for tick in range(TICKS):
        if tick % PERIOD == 0:
            observation = plant.state.copy()
            slot = tick // PERIOD
            reset = queue is None or queue["slot"] != slot - 1 or queue["horizon"] == 1
            row, plan = request(ctl, case, slot, plant, reset)
            outcomes[row["status"]] += 1
            if plan is not None:
                ctl.commit(plan)
                queue = row
                branch_counts[plan.branch] += 1
            forces = feedback.command(queue, tick, plant.state)
        plant.step(forces)
        states.append(plant.state.copy())
        raw.append(plant.raw.copy())
        applied.append(plant.applied.copy())
        actual.append(plant.actual.copy())
        if (tick + 1) % PERIOD == 0:
            mismatch = abs(
                plant.state - model["A"] @ observation - model["B"] @ plant.applied
            )
            residuals.append(mismatch)
            load_fits += int(np.all(mismatch <= model["W"] + 1e-10))
        if terminal_reason(case, model, plant.state):
            break
    stats = metrics(case, model, states, raw, applied, actual)
    labels = AXES[case.robot]
    mask = (plant.state < model["state_bounds"][:, 0]) | (
        plant.state > model["state_bounds"][:, 1]
    )
    missed = np.asarray(stats["hold_max_error"]) > model["thresholds"]
    return dict(
        case_id=case.case_id,
        robot=case.robot,
        task=case.task,
        method=mode,
        plant=kind,
        requests=dict(outcomes),
        branches=dict(branch_counts),
        exit_axes=[name for name, v in zip(labels, mask) if v],
        unmet_dwell_axes=[name for name, v in zip(labels, missed) if v],
        complete_control_intervals=len(residuals),
        intervals_outside_W=len(residuals) - load_fits,
        max_abs_residual=np.max(residuals, axis=0).tolist() if residuals else None,
        **stats,
    )


def summary(rows):
    groups = []
    for robot in AXES:
        tasks = sorted({r["task"] for r in rows if r["robot"] == robot})
        for task in ("all", *tasks):
            for plant in ("nonlinear", "matched"):
                for mode in METHODS:
                    subset = [
                        r
                        for r in rows
                        if r["robot"] == robot
                        and r["plant"] == plant
                        and r["method"] == mode
                        and (task == "all" or task == r["task"])
                    ]
                    exits = Counter(name for r in subset for name in r["exit_axes"])
                    missed = Counter(
                        name
                        for r in subset
                        if r["terminal"] == "finished"
                        for name in r["unmet_dwell_axes"]
                    )
                    groups.append(
                        dict(
                            robot=robot,
                            task=task,
                            method=mode,
                            plant=plant,
                            episodes=len(subset),
                            success=sum(r["success"] for r in subset),
                            terminal=dict(Counter(r["terminal"] for r in subset)),
                            exit_axes=dict(exits),
                            unmet_dwell_axes_completed=dict(missed),
                            status=dict(
                                sum((Counter(r["requests"]) for r in subset), Counter())
                            ),
                            both_near_ticks=sum(r["both_near_ticks"] for r in subset),
                            axis_near_ticks=np.sum(
                                [r["axis_near_ticks"] for r in subset], axis=0
                            ).tolist(),
                            complete_control_intervals=sum(
                                r["complete_control_intervals"] for r in subset
                            ),
                            intervals_outside_W=sum(
                                r["intervals_outside_W"] for r in subset
                            ),
                            actual_violation_events=sum(
                                r["violation_events"]["actual"] for r in subset
                            ),
                        )
                    )
    return groups


def run(out, workers):
    arguments = [
        (c, m, k)
        for c in frozen_cases()
        for m in METHODS
        for k in ("nonlinear", "matched")
    ]
    if workers == 1:
        rows = list(map(immediate_episode, arguments))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            rows = list(pool.map(immediate_episode, arguments))
    groups = summary(rows)
    result = dict(
        design_sha256=hashlib.sha256((INPUT / "design.json").read_bytes()).hexdigest(),
        description="Immediate installation in both arms of this plant comparison. Matched uses exact discrete predictor dynamics, instantaneous actuators and the same frozen acceleration disturbances. W residuals use the applied command over each complete 150 ms interval. No timing outcomes are pooled here.",
        method_order=list(METHODS),
        groups=groups,
        episodes=rows,
    )
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / ".immediate.tmp"
    write_json(tmp, result)
    tmp.replace(out / "immediate.json")
    for row in groups:
        if row["task"] == "all":
            print(
                row["robot"],
                row["plant"],
                row["method"],
                row["success"],
                "/",
                row["episodes"],
                row["terminal"],
                row["exit_axes"],
                row["both_near_ticks"],
                flush=True,
            )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    args = p.parse_args()
    run(args.out, args.workers)
