"""Full-enumeration, same-input oracle on immediately delivered matched transitions."""
import argparse
from dataclasses import replace
import json
from pathlib import Path

import numpy as np

from .atcs import AltitudeATCS, InfeasiblePlan
from .plant import DT, Plant, cases, reference


CONTROL_DT = .15
CAP = 36
DISTURBANCE_BOX = (.004, .035)
SLOTS = 8
METHODS = ("exhaustive", "atcs", "paces")
OBJ_TOL = 1.e-8
MOTOR_TOL_N = 1.e-8


def make_controllers():
    return {name: AltitudeATCS(search=name, dt=CONTROL_DT, horizon_cap=CAP,
                               disturbance=DISTURBANCE_BOX) for name in METHODS}


def max_error(a, b):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        return None
    return float(np.max(np.abs(a - b), initial=0.))


def motor_queue(plan):
    """Nominal LP forces are collective. Compare all four unsaturated motor channels."""
    return np.repeat(np.asarray(plan.thrusts)[:, None] / 4., 4, axis=1)


def compare(plans):
    full = plans["exhaustive"]
    objective_errors, queue_errors = [], []
    same = True
    for name in ("atcs", "paces"):
        trial = plans[name]
        if isinstance(trial, InfeasiblePlan):
            same = False
            continue
        obj = abs(float(trial.objective - full.objective))
        queue_error = max_error(motor_queue(trial), motor_queue(full))
        generators_match = (trial.terminal_generators.shape == full.terminal_generators.shape and
                            np.array_equal(trial.terminal_generators, full.terminal_generators))
        same &= (trial.horizon == full.horizon and trial.branch == full.branch and generators_match
                 and np.isfinite(obj) and obj <= OBJ_TOL and queue_error is not None
                 and queue_error <= MOTOR_TOL_N)
        objective_errors.append(obj)
        if queue_error is not None:
            queue_errors.append(queue_error)
    return (bool(same), max(objective_errors, default=None),
            max(queue_errors) if len(queue_errors) == 2 else None)


def run_case(case, controllers, slots):
    """Advance one plant and commit only the exhaustive result for all next calls."""
    for method in controllers.values():
        method.reset()
    sim = Plant(case, matched=True)
    ticks = round(CONTROL_DT / DT)
    if not np.isclose(ticks * DT, CONTROL_DT):
        raise ValueError("oracle control clock must be an integer number of plant ticks")
    decisions = []
    maneuver = 0
    for slot in range(slots):
        preview = reference(case, sim.time + np.arange(CAP + 1) * CONTROL_DT)
        plans = {}
        for method in METHODS:
            try:
                plans[method] = controllers[method].plan(sim.state.copy(), preview)
            except InfeasiblePlan as exc:
                plans[method] = exc
        full = plans["exhaustive"]
        if isinstance(full, InfeasiblePlan):
            raise RuntimeError(f"Oracle failed at {case.case_id} slot {slot}; "
                               f"{full.solved_lps} LPs, x={sim.state}")
        match, objective_error, control_error = compare(plans)
        planned_counts = {f"{name}_lps": plans[name].solved_lps for name in METHODS}
        decisions.append(dict(case_id=case.case_id, task=case.task, slot=slot, maneuver=maneuver,
                              tick=sim.tick, state=sim.state.tolist(), branch=full.branch,
                              reference_horizon=full.horizon, objective=full.objective,
                              motor_intervals=full.horizon, objective_error=objective_error,
                              control_error=control_error, match=match, **planned_counts))
        # A common installed history is required to keep C1/C2 adaptive terminal
        # sets and nominal reference plans synchronized even if an arm disagrees.
        for method in controllers.values():
            method.commit(full)
        raw = motor_queue(full)[0]
        nominal_next = controllers["exhaustive"].A @ sim.state + controllers["exhaustive"].B * full.nominal_offsets[0]
        for _ in range(ticks):
            sim.step(raw)
        residual = sim.state - nominal_next
        decisions[-1]["realized_additive_disturbance"] = residual.tolist()
        if np.any(np.abs(residual) > np.asarray(DISTURBANCE_BOX) + 1.e-12):
            raise RuntimeError(f"Matched transition exceeds declared W at {case.case_id} slot {slot}")
        if full.horizon == 1 and slot + 1 < slots:
            maneuver += 1
            for method in controllers.values():
                method.reset()
    return decisions


def measure(out):
    controllers = make_controllers()
    records = [r for case in cases() for r in run_case(case, controllers, SLOTS)]
    # A two-stage capture becoming one-stage after a bounded disturbed sample
    # probes adaptive enlargement near the terminal singleton. Report separately
    # so a deliberately close-to-target start does not change cohort statistics.
    fixture = replace(cases()[0], case_id="terminal-switch-fixture", z0=1.49, v0=0.)
    check = run_case(fixture, controllers, 2)
    data = dict(protocol=dict(dt_s=CONTROL_DT, physical_dt_s=DT, cap=CAP,
                              disturbance_box=list(DISTURBANCE_BOX), slots_per_case=SLOTS,
                              matched_plant=True, delivery_delay_s=0.,
                              objective_tolerance=OBJ_TOL, motor_tolerance_N=MOTOR_TOL_N),
                decisions=records, terminal_switch_fixture=check)
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "fixed.json"
    temporary = out / ".fixed.json.tmp"
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(dest)
    if not all(r["match"] for r in records + check):
        raise RuntimeError(f"Same-input mismatch recorded in {dest}")
    if not any(r["branch"] == "C2" for r in check):
        raise RuntimeError(f"Prespecified terminal fixture did not exercise C2; see {dest}")
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    data = measure(parser.parse_args().out)
    print(f"{len(data['decisions'])} paired feedback states and "
          f"{len(data['terminal_switch_fixture'])} terminal-switch fixture states checked")
