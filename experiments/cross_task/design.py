"""Freeze the tasks, planning data, and exogenous inputs before benchmarking."""

from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from .tasks import Case, TICKS, PERIOD, cases, disturbances, get_model, reference

HERE = Path(__file__).resolve().parent
INPUT = HERE / "inputs"
METHODS = ("atcs", "screen", "recovery")
BUDGETS = (50, 100)
ROBOTS = ("rotor", "arm")
ARRAYS = (
    "A",
    "B",
    "Ac",
    "Bc",
    "A_tick",
    "B_tick",
    "K",
    "W",
    "q",
    "r",
    "C_u",
    "d_u",
    "state_bounds",
    "input_bounds",
    "thresholds",
)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


def digest(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def freeze(target):
    target.mkdir(parents=True, exist_ok=True)
    if any((target / f).exists() for f in ("design.json", "inputs.npz")):
        raise FileExistsError("Freeze into a fresh input folder")
    models, arrays, hashes = {}, {}, {}
    for robot in ROBOTS:
        model = get_model(robot)
        models[robot] = {
            k: (v.tolist() if isinstance(v, np.ndarray) else v)
            for k, v in model.items()
        }
    frozen = cases()
    for case in frozen:
        model = get_model(case.robot)
        times = np.arange(TICKS // PERIOD + model["cap"] + 1) * model["dt"]
        for name, a in (("ref", reference(case, times)), ("load", disturbances(case))):
            key = f"{case.case_id}_{name}"
            arrays[key] = np.array(a, dtype="<f8")
            hashes[key] = digest(a)
    np.savez_compressed(target / "inputs.npz", **arrays)
    write_json(
        target / "design.json",
        dict(
            cases=[asdict(c) for c in frozen],
            models=models,
            arrays_sha256=hashes,
            methods=METHODS,
            budgets_ms=BUDGETS,
            order="primary then reverse",
            requested_slots=40,
            duration_s=6,
            final_dwell_s=0.5,
            physical_near_fraction=0.95,
            sampled_audit_slots=[0, 4, 12, 24, 36],
            complete_audit_arm="recovery",
            command_objective_tolerance=1e-7,
        ),
    )


@lru_cache
def design():
    return json.loads((INPUT / "design.json").read_text())


@lru_cache
def frozen_cases():
    return tuple(Case(**c) for c in design()["cases"])


@lru_cache
def frozen_model(robot):
    model = design()["models"][robot].copy()
    for key in ARRAYS:
        model[key] = np.asarray(model[key], dtype=float)
    model["C_u"] = model["C_u"].reshape(-1, len(model["r"]))
    return model


@lru_cache
def programs():
    with np.load(INPUT / "inputs.npz", allow_pickle=False) as src:
        data = {k: src[k] for k in src.files}
    if {k: digest(v) for k, v in data.items()} != design()["arrays_sha256"]:
        raise ValueError("Changed disturbance or reference program")
    for a in data.values():
        a.flags.writeable = False
    return data


def preview(case, slot):
    n = frozen_model(case.robot)["cap"]
    return programs()[case.case_id + "_ref"][slot : slot + n + 1]


def schedule():
    first = []
    pool = frozen_cases()
    # Interleave tasks and mechanisms throughout the campaign.
    groups = {
        task: [c for c in pool if c.task == task]
        for task in dict.fromkeys(c.task for c in pool)
    }
    for i in range(6):
        for j, task in enumerate(
            ("rotor_brake", "arm_reach", "rotor_intercept", "arm_intercept")
        ):
            case = groups[task][i]
            for k, budget in enumerate(BUDGETS if (i + j) % 2 == 0 else BUDGETS[::-1]):
                shift = (i + j + k) % len(METHODS)
                first.extend(
                    (case, m, budget) for m in METHODS[shift:] + METHODS[:shift]
                )
    return [
        (order, *entry)
        for order, seq in (("primary", first), ("reverse", reversed(first)))
        for entry in seq
    ]


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    freeze(p.parse_args().out)
