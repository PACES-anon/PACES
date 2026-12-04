"""Development tuning, frozen paired protocol, measured solves and replay."""

import argparse
import gzip
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy

from . import design
from .runtime import (
    TUTORIAL_COMMIT,
    execute,
    initialize,
    source_manifest,
    verify_trajectory,
)

TUNING_RULE = (
    "Minimize mean final nonlinear replay cost divided by the best tested window's "
    "cost on each of the three fixed development starts. Scores within 1e-6 are "
    "tied; break ties by total derivative stages, then smaller window. "
    "All windows use 32 passes; runtime is diagnostic and not used for selection."
)


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def load_rows(folder):
    with gzip.open(folder / "runs.jsonl.gz", "rt") as stream:
        return [json.loads(line) for line in stream]


def choose_window(rows):
    cases = design.development_cases()
    minimum = {
        case["case_id"]: min(
            row["true_cost"] for row in rows if row["case_id"] == case["case_id"]
        )
        for case in cases
    }
    scores = []
    for window in design.WINDOWS:
        group = [row for row in rows if row["window"] == window]
        if len(group) != len(cases):
            raise ValueError("Every development window must complete every fixed start")
        scores.append(
            {
                "window": window,
                "score": float(
                    np.mean(
                        [row["true_cost"] / minimum[row["case_id"]] for row in group]
                    )
                ),
                "derivative_stages": sum(row["derivative_stages"] for row in group),
                "diagnostic_seconds": sum(row["seconds"] for row in group),
            }
        )
    best = min(score["score"] for score in scores)
    eligible = [score for score in scores if score["score"] <= best + 1e-6]
    selected = min(
        eligible, key=lambda score: (score["derivative_stages"], score["window"])
    )
    return selected["window"], scores


def tune(folder, tutorial):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty tuning-output folder")
    folder.mkdir(parents=True, exist_ok=True)
    declared = {
        "rule": TUNING_RULE,
        "windows": list(design.WINDOWS),
        "cases": design.development_cases(),
        "max_iter": design.MAX_ITER,
        "sources_sha256": source_manifest(tutorial),
        "role": "Development only; no validation starts evaluated",
    }
    write_json(folder / "declared.json", declared)
    rows = []
    with gzip.open(folder / "runs.jsonl.gz", "wt") as stream:
        for window in design.WINDOWS:
            for case in design.development_cases():
                row = execute(case, "OnePass", window)
                rows.append(row)
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                stream.flush()
                print(
                    json.dumps(
                        {
                            "window": window,
                            "case": case["case_id"],
                            "T": row["T"],
                            "cost": row["true_cost"],
                            "success": row["success"],
                        }
                    ),
                    flush=True,
                )
    window, scores = choose_window(rows)
    result = {
        **declared,
        "selected_window": window,
        "scores": scores,
        "runs_sha256": hashlib.sha256(
            (folder / "runs.jsonl.gz").read_bytes()
        ).hexdigest(),
    }
    write_json(folder / "tuning.json", result)
    return result


def freeze(path, tuning_path, tutorial):
    if path.exists():
        raise FileExistsError("Refusing to replace an existing frozen protocol")
    tuning = json.loads(tuning_path.read_text())
    if tuning["rule"] != TUNING_RULE or tuning["sources_sha256"] != source_manifest(
        tutorial
    ):
        raise ValueError(
            "Tuning does not correspond to the current declared implementation"
        )
    protocol = {
        "purpose": "Nonlinear Sec. IV optimal-horizon baseline; finite-grid local trajectory optimization",
        "onepass_provenance": "Independent Python implementation of ICRA 2022 Sec. IV / Algorithm 1, iLQR form; not author C++ code",
        "tutorial_commit": TUTORIAL_COMMIT,
        "sources_sha256": source_manifest(tutorial),
        "tuning_file_sha256": hashlib.sha256(tuning_path.read_bytes()).hexdigest(),
        "tuning_rule": TUNING_RULE,
        "selected_window": tuning["selected_window"],
        "max_iter": design.MAX_ITER,
        "outer_passes": design.MAX_ITER + 1,
        "methods": list(design.METHODS),
        "cases": design.validation_cases(),
        "expected_runs": 108,
        "orders": ["primary", "reverse"],
        "derivatives": "Same analytic discrete-model Jacobians for all methods, verified against central differences",
        "shared": "Same task dynamics, initial state, initial constant reference controls, goals, quadratic costs, horizon grid, 1e-3 feedback regularization, alpha choices and outer-pass cap",
        "input_constraints": "No hard input constraints, matching the HOP tutorial. No post-hoc clipping. Report max absolute requested input; do not interpret these tasks as actuator-constrained flight.",
        "onepass_algorithmic_difference": "Shifted suffix values and policies with feasible backward extension; window and alpha backtracking accept only lower whole-trajectory cost, as Algorithm 1 requires",
        "success_thresholds": {
            "quadrotor": {
                "position_norm_m": 0.1,
                "velocity_norm_m_s": 0.1,
                "attitude_norm_rad": 0.1,
                "angular_rate_norm_rad_s": 0.1,
            },
            "pendulum": {"absolute_angle_rad": 0.1, "absolute_angular_rate_rad_s": 0.1},
        },
        "success_threshold_role": "Predeclared benchmark completion criteria, not values claimed to be supplied by the ICRA paper",
        "secondary_task_role": "Six existing pendulum starts are reused secondary validation; they are not the ICRA cartpole task or an unseen holdout",
        "timing_scope": "Entire nonlinear solve including initialization, derivatives, all search/backtracking and result construction; replay and serialization outside timing",
        "comparison_scope": "HOP/PACES horizon, objective and complete selected control sequence audited; OnePass may reach a different local optimum and is compared by its actual nonlinear cost and terminal errors",
        "hop_paces_agreement_tolerance": {
            "horizon": "exact",
            "relative": 1e-8,
            "absolute": 1e-8,
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, protocol)
    return protocol


def check_sources(protocol, tutorial):
    if protocol["sources_sha256"] != source_manifest(tutorial):
        raise ValueError("Source mismatch against frozen nonlinear baseline protocol")


def measure(folder, protocol_path, tutorial, allocation=None, cpu=None):
    from ..atcs_recovery.isolation import probe

    protocol = json.loads(protocol_path.read_text())
    check_sources(protocol, tutorial)
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty measured-output folder")
    folder.mkdir(parents=True, exist_ok=True)
    allocation_start = probe(allocation)
    if cpu is not None and allocation_start["affinity"] != [cpu]:
        raise ValueError("Wrong CPU affinity")
    manifest = {
        **protocol,
        "allocation_start": allocation_start,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "warmup": "One full development tutorial solve per method, excluded from timing table",
    }
    write_json(folder / "protocol.json", manifest)
    manifest["setup_and_warmup_seconds"] = {}
    for method in design.METHODS:
        setup_start = perf_counter()
        execute(
            design.development_cases()[0],
            method,
            protocol["selected_window"],
            protocol["max_iter"],
        )
        manifest["setup_and_warmup_seconds"][method] = perf_counter() - setup_start
    write_json(folder / "protocol.json", manifest)
    jobs = design.schedule(protocol["cases"])
    with gzip.open(folder / "runs.partial.gz", "wt") as stream:
        for i, (order, case, method) in enumerate(jobs, 1):
            start = perf_counter()
            try:
                row = execute(
                    case, method, protocol["selected_window"], protocol["max_iter"]
                )
                row["status"] = "ok"
            except (
                ArithmeticError,
                ValueError,
                np.linalg.LinAlgError,
                AssertionError,
            ) as exc:
                row = {
                    "case_id": case["case_id"],
                    "task": case["task"],
                    "case_role": case["role"],
                    "method": method,
                    "status": "error",
                    "error": repr(exc),
                    "seconds_until_failure": perf_counter() - start,
                }
            row["order"] = order
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(
                json.dumps(
                    {
                        "run": i,
                        "total": len(jobs),
                        "case": case["case_id"],
                        "method": method,
                        "order": order,
                        "status": row["status"],
                        "cost": row.get("true_cost"),
                        "seconds": row.get("seconds"),
                    }
                ),
                flush=True,
            )
    (folder / "runs.partial.gz").rename(folder / "runs.jsonl.gz")
    manifest["allocation_end"] = probe(allocation)
    write_json(folder / "protocol.json", manifest)
    return verify(folder, tutorial)


def verify(folder, tutorial):
    protocol = json.loads((folder / "protocol.json").read_text())
    check_sources(protocol, tutorial)
    rows = load_rows(folder)
    expected = [
        (order, case["case_id"], method)
        for order, case, method in design.schedule(protocol["cases"])
    ]
    actual = [(row["order"], row["case_id"], row["method"]) for row in rows]
    if actual != expected or len(rows) != protocol["expected_runs"]:
        raise ValueError(
            "Recorded run order or count differs from the frozen paired protocol"
        )
    cases = {case["case_id"]: case for case in protocol["cases"]}
    peak_replay = 0.0
    for row in rows:
        if row["status"] != "ok":
            continue
        metrics = verify_trajectory(cases[row["case_id"]], row)
        if metrics["success"] != row["success"]:
            raise ValueError("Replay completion outcome changed")
        peak_replay = max(peak_replay, metrics["replay_peak_state_error"])
    pairs = []
    for case in protocol["cases"]:
        for order in protocol["orders"]:
            group = {
                row["method"]: row
                for row in rows
                if row["case_id"] == case["case_id"] and row["order"] == order
            }
            a, b = group["HOP"], group["PACES"]
            comparable = a["status"] == b["status"] == "ok" and a["T"] == b["T"]
            tolerances = protocol["hop_paces_agreement_tolerance"]
            agrees = comparable and all(
                np.allclose(
                    a[field],
                    b[field],
                    rtol=tolerances["relative"],
                    atol=tolerances["absolute"],
                )
                for field in ("true_cost", "U", "X")
            )
            pairs.append(
                {
                    "case_id": case["case_id"],
                    "order": order,
                    "horizon_equal": comparable,
                    "agrees": bool(agrees),
                    "cost_gap": abs(a["true_cost"] - b["true_cost"])
                    if comparable
                    else None,
                    "max_full_control_gap": float(
                        np.max(abs(np.asarray(a["U"]) - np.asarray(b["U"])))
                    )
                    if comparable
                    else None,
                    "max_full_state_gap": float(
                        np.max(abs(np.asarray(a["X"]) - np.asarray(b["X"])))
                    )
                    if comparable
                    else None,
                }
            )
    result = {
        "runs": len(rows),
        "solver_errors": sum(row["status"] != "ok" for row in rows),
        "peak_replay_state_error": peak_replay,
        "hop_paces_pairs": pairs,
        "all_hop_paces_agree": all(pair["agrees"] for pair in pairs),
        "sources_sha256": source_manifest(tutorial),
    }
    write_json(folder / "verification.json", result)
    if not result["all_hop_paces_agree"]:
        failures = [
            (pair["case_id"], pair["order"]) for pair in pairs if not pair["agrees"]
        ]
        raise ValueError(
            f"HOP/PACES horizon/objective/full-queue agreement failed: {failures}; details retained in verification.json"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("tune", "freeze", "measure", "verify"))
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--out", "--data", type=Path, required=True)
    parser.add_argument("--tuning", type=Path)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    tutorial = initialize(args.hop)
    if args.action == "tune":
        result = tune(args.out, tutorial)
    elif args.action == "freeze":
        if args.tuning is None:
            parser.error("freeze requires --tuning")
        result = freeze(args.out, args.tuning, tutorial)
    elif args.action == "measure":
        if args.protocol is None:
            parser.error("measure requires --protocol")
        result = measure(args.out, args.protocol, tutorial, args.allocation, args.cpu)
    else:
        result = verify(args.out, tutorial)
    print(
        json.dumps(
            {
                k: v
                for k, v in result.items()
                if k
                in (
                    "selected_window",
                    "runs",
                    "solver_errors",
                    "peak_replay_state_error",
                )
            }
        )
    )


if __name__ == "__main__":
    main()
