"""Outcome-independent tasks for refinement latency and executed-cost study.

This module never invokes a solver.  It preserves the physical task and the
eight original development starts, excludes both previously observed validation
cohorts, and freezes a separate set of 24 new starts before numerical tuning.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.nonlinear_screen import design as previous

HERE = Path(__file__).resolve().parent
PREVIOUS_INPUTS = HERE.parent / "nonlinear_screen/inputs.json"
NEW_NAMESPACE = (20261112, 96173)
NEW_STARTS = 24
CONDITIONS, BUDGETS = previous.CONDITIONS, previous.BUDGETS
MODES = ("native_sqp", "previous_paces", "fixed_refined", "full", "paces")
PHASES = previous.PHASES
TICK_NS, PERIOD, SLOT = previous.TICK_NS, previous.PERIOD, previous.SLOT
RELEASES, TICKS, LIMITS, PRICE = previous.RELEASES, previous.TICKS, previous.LIMITS, previous.PRICE


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def payload():
    prior = json.loads(PREVIOUS_INPUTS.read_text())
    records = []
    for record in prior["starts"]:
        development = record["cohort"] == "development"
        records.append({
            "start_id": record["start_id"] if development else "prior_" + record["start_id"],
            "cohort": "development" if development else "archived",
            "source_start_id": record["start_id"],
            "source_cohort": record["cohort"],
            "x0": record["x0"],
        })
    quadrants = ((-1., -1.), (-1., 1.), (1., -1.), (1., 1.))
    for index in range(NEW_STARTS):
        rng = np.random.default_rng(np.random.SeedSequence((*NEW_NAMESPACE, index)))
        state = np.zeros(12)
        state[:2] = np.array(quadrants[index % 4]) * rng.uniform(1.1, 2.2, 2)
        state[2] = 1. + rng.uniform(1.1, 2.2)
        state[3:6] = rng.uniform(-.3, .3, 3)
        state[6:9] = rng.uniform(-.12, .12, 3)
        records.append({"start_id": f"new_{index:02d}", "cohort": "new",
                        "source_start_id": None, "source_cohort": None,
                        "x0": state.tolist()})
    if len({tuple(record["x0"]) for record in records}) != len(records):
        raise AssertionError("A new state duplicated a prior input")
    return {
        "schema": 1,
        "previous_input_sha256": sha256(PREVIOUS_INPUTS),
        "new_seed_namespace": list(NEW_NAMESPACE),
        "starts": records,
        "physical_task": prior["physical_task"],
        "budgets_ms": list(BUDGETS),
        "primary_validation_cohort": "new",
        "diagnostic_cohort": "archived",
        "roles": {
            "development": "Eight original development starts only; two fixed conditions each",
            "archived": "All 48 previously observed validation starts; exclusion and provenance only, never fresh evidence",
            "new": "24 independent starts frozen before this campaign's development; six per horizontal quadrant",
        },
        "selection_boundary": "New and archived outcomes cannot select configurations, weights, horizons, iterations, stopping rules, or execution policies",
        "numerical_settings": "Frozen separately after development; task inputs and outcome definitions do not change",
    }


def validate_frozen(frozen):
    generated = payload()
    if not isinstance(frozen, dict) or set(frozen) != set(generated):
        raise ValueError("Frozen task schema differs")
    if {k: v for k, v in frozen.items() if k != "starts"} != {
            k: v for k, v in generated.items() if k != "starts"}:
        raise ValueError("Frozen task metadata or disturbance differs")
    if len(frozen["starts"]) != len(generated["starts"]):
        raise ValueError("Frozen input count differs")
    for saved, fresh in zip(frozen["starts"], generated["starts"], strict=True):
        if (set(saved) != set(fresh) or
                {k: v for k, v in saved.items() if k != "x0"} !=
                {k: v for k, v in fresh.items() if k != "x0"}):
            raise ValueError("Frozen start identity differs")
        values = np.asarray(saved["x0"], dtype=float)
        if (values.shape != (12,) or not np.isfinite(values).all() or
                not np.allclose(values, fresh["x0"], rtol=0., atol=1e-14)):
            raise ValueError("Frozen start exceeds permitted platform roundoff")


def cases(frozen, cohort):
    if cohort not in ("development", "archived", "new"):
        raise ValueError(cohort)
    return [record | {"condition": condition,
                      "case_id": record["start_id"] + "_" + condition}
            for record in frozen["starts"] if record["cohort"] == cohort
            for condition in CONDITIONS]


def schedule(frozen, kind, modes=MODES, phase="primary", start_ids=None):
    if kind not in ("development", "immediate", "measured") or phase not in PHASES:
        raise ValueError("Unknown campaign kind/order")
    if len(set(modes)) != len(modes) or not set(modes).issubset(MODES) or not modes:
        raise ValueError("Invalid controller registry subset")
    if kind == "immediate" and phase != "primary":
        raise ValueError("Immediate validation has one order")
    cohort = "development" if kind == "development" else "new"
    chosen = cases(frozen, cohort)
    if start_ids is not None:
        if kind != "development":
            raise ValueError("Validation cannot filter frozen starts")
        if not set(start_ids).issubset({case["start_id"] for case in chosen}):
            raise ValueError("Unknown development start")
        chosen = [case for case in chosen if case["start_id"] in start_ids]
    tasks = []
    budgets = BUDGETS if kind == "measured" else (0,)
    modes = tuple(modes)
    for index, case in enumerate(chosen):
        for budget_index, budget in enumerate(budgets if index % 2 == 0 else budgets[::-1]):
            shift = (index + budget_index) % len(modes)
            order = modes[shift:] + modes[:shift]
            if (index // len(modes) + budget_index) % 2:
                order = order[::-1]
            tasks.extend(case | {"mode": mode, "phase": phase, "budget_ms": budget,
                                 "horizon": 30 if mode in ("native_sqp", "fixed_refined") else None}
                         for mode in order)
    return tasks if phase == "primary" else list(reversed(tasks))


def freeze(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload(), indent=2, allow_nan=False) + "\n")
    return sha256(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    print(freeze(parser.parse_args().out))
