"""Read-only diagnosis of the eight original development starts.

This compares the archived zero-delay SQP30 and proposal-PACES controllers.
It does not read previous validation outcomes, tune a controller, or attribute
causality from a fixed-state replay. Timings from separate campaigns are not
compared: only numerical iterations, controls and physical costs are used.
"""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import design
from experiments.fixed_nmpc.backend import GOAL, MID, discrete_step


ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "experiments/fixed_nmpc/data/development"
PACES = ROOT / "experiments/nonlinear_screen/data/development/proposal_30"
GROUPS = {"position": slice(0, 3), "velocity": slice(3, 6),
          "attitude": slice(6, 9), "body_rate": slice(9, 12)}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(directory, mode):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["kind"] != "development":
        raise ValueError("Diagnosis is restricted to original development data")
    records = []
    for archive in manifest["archives"]:
        path = directory / archive["file"]
        if digest(path) != archive["sha256"]:
            raise ValueError("Changed archived development observations")
        with gzip.open(path, "rt") as stream:
            for line in stream:
                record = json.loads(line)
                if record["mode"] != mode or record["phase"] != "primary":
                    continue
                if mode == "nmpc_sqp" and record["horizon"] != 30:
                    continue
                if (record["cohort"] != "development" or not record["immediate"]
                        or record["budget_ms"] != 0 or not record["completed"]):
                    raise ValueError("Expected complete zero-delay development episodes")
                records.append(record)
    expected = {r["case_id"] for r in design.cases("development")}
    if len(records) != 16 or {r["case_id"] for r in records} != expected:
        raise ValueError("Expected all eight original starts under both conditions")
    return {r["case_id"]: r for r in records}


def component_cost(record):
    states = np.asarray(record["states"])
    motors = np.asarray(record["motors"])
    error = states[:-1] - GOAL
    error[:, 6:9] = (error[:, 6:9] + np.pi) % (2 * np.pi) - np.pi
    ticks = {name: .05 * np.sum(error[:, subset] ** 2 * design.Q[subset], axis=1)
             for name, subset in GROUPS.items()}
    ticks["motor"] = .05 * np.sum((motors - MID) ** 2 * design.R, axis=1)
    total = sum(ticks.values())
    if not np.isclose(total.sum(), record["observed_stage_cost"], rtol=2e-13, atol=2e-8):
        raise AssertionError("Component costs do not reproduce the archive")
    terminal = states[-1] - GOAL
    terminal[6:9] = (terminal[6:9] + np.pi) % (2 * np.pi) - np.pi
    return {
        "stage": {name: float(values.sum()) for name, values in ticks.items()},
        "terminal": {name: float(.5 * np.sum(terminal[subset] ** 2 * design.QF[subset]))
                     for name, subset in GROUPS.items()},
        "cycles": [float(total[k:k + 40].sum()) for k in range(0, len(total), 40)],
        "seconds": [float(total[k:k + 200].sum()) for k in range(0, len(total), 200)],
    }


def first_prefix_discretization(record):
    """Open-loop discretization diagnostic, not a reclosed-loop experiment.

    First 200 ms has no gust in either condition. Applying the archived four
    controls with ten 5 ms steps per motor slot reproduces this physical prefix.
    Compare it to the optimizer's four 50 ms steps under the same controls.
    """
    plan = record["plans"][0]
    controls = np.asarray(plan["queue"])[:4] - MID
    coarse, fine = np.asarray(record["x0"]).copy(), np.asarray(record["x0"]).copy()
    for control in controls:
        coarse = discrete_step(coarse, control, dt=.05)
        for _ in range(10):
            fine = discrete_step(fine, control, dt=.005)
    physical = np.asarray(record["states"])[40]
    if not np.allclose(fine, physical, rtol=1e-12, atol=1e-12):
        raise AssertionError("Substep diagnostic does not reproduce physical prefix")
    return {"coarse_minus_physical": (coarse - physical).tolist(),
            "group_error_norms": {name: float(np.linalg.norm((coarse - physical)[subset]))
                                  for name, subset in GROUPS.items()},
            "substep_physical_max_abs_error": float(np.max(np.abs(fine - physical)))}


def plan_data(plan):
    terminal = np.asarray(plan["states"])[-1] - GOAL
    return {"N": plan["T"], "iterations": plan["iterations"],
            "converged": plan["converged"], "iteration_limit": plan["iteration_limit"],
            "residuals": plan["residuals"], "feasible_prediction_J": plan["common_rollout_J"],
            "prediction_defect": plan["trajectory_defect"],
            "predicted_terminal_error_norms": {name: float(np.linalg.norm(terminal[subset]))
                                               for name, subset in GROUPS.items()}}


def diagnose():
    native, paces = load(NATIVE, "nmpc_sqp"), load(PACES, "paces")
    pairs = []
    for key in sorted(native):
        left, right = native[key], paces[key]
        if left["x0"] != right["x0"] or left["condition"] != right["condition"]:
            raise AssertionError("Development pair inputs differ")
        a, b = component_cost(left), component_cost(right)
        plans = [{"cycle": k, "native": plan_data(p), "paces": plan_data(q),
                  "executed_interval_cost_delta": b["cycles"][k] - a["cycles"][k]}
                 for k, (p, q) in enumerate(zip(left["plans"], right["plans"], strict=True))]
        pairs.append({"case_id": key, "start_id": left["start_id"], "condition": left["condition"],
                      "native_cost": left["observed_cost"], "paces_cost": right["observed_cost"],
                      "total_delta": right["observed_cost"] - left["observed_cost"],
                      "components_delta": {
                          group: {name: b[group][name] - value for name, value in a[group].items()}
                          for group in ("stage", "terminal")},
                      "seconds_delta": [bv - av for av, bv in zip(a["seconds"], b["seconds"], strict=True)],
                      "plans": plans,
                      "first_prefix_discretization": {"native": first_prefix_discretization(left),
                                                       "paces": first_prefix_discretization(right)}})
    total_a, total_b = sum(r["native_cost"] for r in pairs), sum(r["paces_cost"] for r in pairs)
    return {
        "scope": "Eight original development starts, nominal/gust, primary zero-delay; no validation outcomes",
        "method": "Read-only archive decomposition; no controller or objective tuning",
        "timing_caution": "Separate campaign timings are not compared. Iteration counts are numerical work only.",
        "causal_limit": "Discretization error is a same-control prefix diagnostic, not a reclosed-loop ablation.",
        "sources": {str(p.relative_to(ROOT)): digest(p)
                    for p in (NATIVE / "manifest.json", PACES / "manifest.json", Path(__file__))},
        "episodes_per_method": len(pairs), "distinct_starts": 8,
        "native_total_cost": total_a, "paces_total_cost": total_b,
        "relative_total_cost_delta_percent": 100 * (total_b / total_a - 1),
        "paces_lower_cost_cases": sum(r["total_delta"] < 0 for r in pairs),
        "aggregate_seconds_delta": np.sum([r["seconds_delta"] for r in pairs], axis=0).tolist(),
        "aggregate_components_delta": {group: {name: sum(r["components_delta"][group][name] for r in pairs)
                                               for name in pairs[0]["components_delta"][group]}
                                       for group in ("stage", "terminal")},
        "pairs": pairs,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = diagnose()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "pairs"}, indent=2))
