"""Outcome-independent inputs and selection rules for the fixed-horizon study."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.bounded_quad import bounded_quad as model
from experiments.rotor_deadline_feedback import cohort as archived

ARMS = ("paces", "fixed_affine", "nmpc_rti", "nmpc_sqp")
FIXED_ARMS = ARMS[1:]
HORIZONS = (10, 20, 30, 45, 60)
BUDGETS = (50, 100)
PHASES = ("primary", "reverse")
CONDITIONS = ("nominal", "gust")
NEW_NAMESPACE = (20261112, 62047)
TICK_NS = 5_000_000
PERIOD, SLOT, RELEASES = 40, 10, 20
TICKS = PERIOD * RELEASES
LIMITS = (.10, .15, .15, .25)
Q = np.array([5., 5., 5., 1., 1., 1., 20., 20., 10., 1., 1., 1.])
R = np.full(4, .08 / model.MID**2)
QF = np.full(12, 300.)
PRICE = .05
MAX_CORRECTION = 1e-4
COST_REL_TIE = 1e-6


def starts():
    result = []
    for name, state in model.cases().items():
        result.append({"start_id": f"development_{name}", "cohort": "development", "x0": state.tolist()})
    for index, state in enumerate(archived.states()["heldout"]):
        result.append({"start_id": f"archived_{index:02d}", "cohort": "archived", "x0": state.tolist()})
    # Three starts per horizontal quadrant; no feasibility or outcome filtering.
    signs = ((-1., -1.), (-1., 1.), (1., -1.), (1., 1.))
    for index in range(12):
        rng = np.random.default_rng(np.random.SeedSequence((*NEW_NAMESPACE, index)))
        state = model.GOAL.copy()
        state[:2] = np.array(signs[index % 4]) * rng.uniform(1.1, 2.2, 2)
        state[2] += rng.uniform(1.1, 2.2)
        state[3:6] = rng.uniform(-.3, .3, 3)
        state[6:9] = rng.uniform(-.12, .12, 3)
        result.append({"start_id": f"new_{index:02d}", "cohort": "new", "x0": state.tolist()})
    return result


def cases(split, frozen=None):
    if split not in ("development", "validation"):
        raise ValueError("Expected development or validation")
    return [start | {"case_id": f"{start['start_id']}_{condition}", "condition": condition}
            for start in (starts() if frozen is None else frozen["starts"]) if (start["cohort"] == "development") == (split == "development")
            for condition in CONDITIONS]


def disturbance(condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    value = np.zeros((TICKS, 3))
    if condition == "gust":
        value[200:400, 0] = .35
    return value


def schedule(kind, selected=None, phase="primary", frozen=None):
    if phase not in PHASES:
        raise ValueError(phase)
    tasks = []
    if kind == "development":
        if phase != "primary":
            raise ValueError("Development has one zero-delay order")
        for i, case in enumerate(cases("development", frozen)):
            for j, horizon in enumerate(HORIZONS):
                arms = FIXED_ARMS[(i+j) % 3:] + FIXED_ARMS[:(i+j) % 3]
                tasks.extend(case | {"mode": arm, "horizon": horizon, "budget_ms": 0, "phase": phase}
                             for arm in arms)
    elif kind in ("immediate", "measured"):
        if selected is None or set(selected) != set(FIXED_ARMS):
            raise ValueError("Supply one development-selected horizon per fixed arm")
        if any(n not in HORIZONS for n in selected.values()):
            raise ValueError("A selected horizon is outside the frozen grid")
        if kind == "immediate" and phase != "primary":
            raise ValueError("Immediate diagnostic has one order")
        budgets = (0,) if kind == "immediate" else BUDGETS
        for i, case in enumerate(cases("validation", frozen)):
            for j, budget in enumerate(budgets if i % 2 == 0 else budgets[::-1]):
                shift = (i+j) % len(ARMS)
                arms = ARMS[shift:] + ARMS[:shift]
                if (i//4+j) % 2:
                    arms = arms[::-1]
                tasks.extend(case | {"mode": arm, "horizon": selected.get(arm),
                                         "budget_ms": budget, "phase": phase} for arm in arms)
        if phase == "reverse":
            tasks.reverse()
    else:
        raise ValueError(kind)
    return tasks


def payload():
    return {"schema": 1, "arms": ARMS, "fixed_horizons": HORIZONS, "budgets_ms": BUDGETS,
                "new_seed_namespace": NEW_NAMESPACE, "starts": starts(), "conditions": CONDITIONS,
                "disturbances": {c:disturbance(c).tolist() for c in CONDITIONS},
                "tick_ns": TICK_NS, "period_ticks": PERIOD, "slot_ticks": SLOT, "releases": RELEASES,
                "success_limits": LIMITS, "q": Q.tolist(), "r": R.tolist(), "qf": QF.tolist(), "price": PRICE,
                "motor_repair_cap_N": MAX_CORRECTION,
                "selection": {"order": ["maximum strict successes", "minimum physical exits",
                                      "minimum applied-violation episodes", "minimum invalid requests",
                                      "minimum full-duration common cost", "shorter horizon"],
                               "incomplete_case_cost": "infinity", "relative_cost_tie": COST_REL_TIE,
                               "latency_used": False, "delivery_delay": "zero"},
                "expected_episodes": {"development": 240, "immediate": 192, "measured": 768},
                "validation_role": {"archived":"Previously observed demanding starts; not a fresh holdout",
                                 "new":"Frozen before this campaign's development and validation outcomes"}}



def validate_frozen(frozen):
    """Allow only platform roundoff in regenerated x0; execution uses frozen x0.

    RNG multiply/add implementations can differ at the last float64 bit across
    NumPy builds. This tolerance checks provenance, never replaces saved inputs.
    All non-state metadata and complete disturbance sequences remain exact.
    """
    expected = json.loads(json.dumps(payload(), allow_nan=False))
    if not isinstance(frozen, dict) or set(frozen) != set(expected):
        raise ValueError("Frozen design schema differs")
    if {k:v for k, v in frozen.items() if k != "starts"} != {k:v for k, v in expected.items() if k != "starts"}:
        raise ValueError("Frozen design metadata or disturbances differ")
    if len(frozen["starts"]) != len(expected["starts"]):
        raise ValueError("Frozen start count differs")
    for saved, generated in zip(frozen["starts"], expected["starts"], strict=True):
        if set(saved) != set(generated) or {k:v for k, v in saved.items() if k != "x0"} != {
                k:v for k, v in generated.items() if k != "x0"}:
            raise ValueError("Frozen start identity differs")
        state = np.asarray(saved["x0"], dtype=float)
        reference = np.asarray(generated["x0"], dtype=float)
        if state.shape != (12,) or not np.isfinite(state).all() or not np.allclose(state, reference, rtol=0., atol=1e-14):
            raise ValueError("Frozen initial state differs beyond float64 platform roundoff")

def freeze(path):
    path = Path(path)
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload(), indent=2, allow_nan=False) + "\n")
    return hashlib.sha256(path.read_bytes()).hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(freeze(args.out))
