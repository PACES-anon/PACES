"""Untimed same-input ATCS/PACES/exhaustive equivalence audit.

Every submitted observation and delivered-history tuple is restored independently.
This is not a comparison of closed-loop paths that received different delays.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from . import design
from .planner import InfeasiblePlan, Planner, SearchLimit
from .run import (
    packed,
    sources,
    terminal_membership,
    validate,
    verify_sources,
    write_json,
)

MODES = ("atcs", "screen", "exhaustive")
OBJECTIVE_ATOL = 1e-7
CONTROL_ATOL = 1e-7
STATE_ATOL = 1e-8


def query_key(row):
    identity = {key: row[key] for key in ("slot", "observation", "history")}
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def submitted_queries(folders):
    unique = {}
    submitted = 0
    for folder in folders:
        with gzip.open(folder / "episodes.jsonl.gz", "rt") as f:
            for line in f:
                episode = json.loads(line)
                for row in episode["logs"]:
                    if "observation" not in row:
                        continue
                    submitted += 1
                    key = query_key(row)
                    record = unique.setdefault(key, {"query": row, "records": []})
                    record["records"].append(
                        {
                            "folder": str(folder),
                            "case": episode["case_id"],
                            "budget_ms": episode["budget_ms"],
                            "order": episode["order"],
                            "method": episode["method"],
                            "logged": row,
                        }
                    )
    return unique, submitted


def solve(planner, query):
    planner.restore(query["history"])
    state = np.asarray(query["observation"])
    try:
        plan = planner.plan(
            state, *design.preview(query["slot"], design.model()["cap"] + 1)
        )
        validate(plan, design.model(), state)
        ref, cone_rows, cone_rhs = design.preview(
            query["slot"], design.model()["cap"] + 1
        )
        objective = float(
            plan.horizon
            + np.sum(abs(plan.states - ref[: plan.horizon + 1]) @ planner.q)
            + np.sum(abs(plan.inputs) @ planner.r)
        )
        control_bounds = planner.input_boxes[: plan.horizon]
        input_violation = float(
            max(
                0.0,
                np.max(control_bounds[..., 0] - plan.inputs),
                np.max(plan.inputs - control_bounds[..., 1]),
            )
        )
        cone_violation = 0.0
        for j in range(1, plan.horizon):
            excess = (
                cone_rows[j] @ plan.states[j]
                - cone_rhs[j]
                + abs(cone_rows[j] @ planner.tube_sets[j]).sum(axis=1)
            )
            cone_violation = max(cone_violation, float(np.max(excess)))
        member = terminal_membership(
            plan.states[-1] - ref[plan.horizon], plan.generators
        )
        residuals = {
            "objective_abs_residual": abs(objective - plan.objective),
            "tightened_input_max_violation": input_violation,
            "tightened_cone_max_violation": cone_violation,
            "terminal_set_member": member,
        }
        if (
            residuals["objective_abs_residual"] > 1e-7
            or input_violation > 1e-7
            or cone_violation > 1e-7
            or not member
        ):
            raise ValueError(f"Independent LP residual check failed: {residuals}")
        return {"status": "valid", **packed(plan), "residuals": residuals}
    except (InfeasiblePlan, SearchLimit) as exc:
        return {
            "status": "infeasible"
            if isinstance(exc, InfeasiblePlan)
            else "search_limit",
            "reason": str(exc),
            "solved_lps": getattr(exc, "solved_lps", 0),
        }


def canonical(row):
    row = dict(row)
    if "inputs" in row:
        row["status"] = "valid"
    return row


def compare(left, right):
    a, b = canonical(left), canonical(right)
    result = {"status_equal": a["status"] == b["status"], "match": True}
    if not result["status_equal"]:
        result["match"] = False
        return result
    if a["status"] != "valid":
        return result
    result.update(
        horizon_equal=a["horizon"] == b["horizon"],
        branch_equal=a["branch"] == b["branch"],
        objective_abs_error=abs(a["objective"] - b["objective"]),
    )
    for field in ("inputs", "states", "generators"):
        x, y = np.asarray(a[field]), np.asarray(b[field])
        result[field + "_max_abs_error"] = (
            float(np.max(abs(x - y), initial=0)) if x.shape == y.shape else None
        )
    result["match"] = bool(
        result["horizon_equal"]
        and result["branch_equal"]
        and result["objective_abs_error"]
        <= OBJECTIVE_ATOL * max(1.0, abs(a["objective"]))
        and result["inputs_max_abs_error"] is not None
        and result["inputs_max_abs_error"] <= CONTROL_ATOL
        and result["states_max_abs_error"] is not None
        and result["states_max_abs_error"] <= STATE_ATOL
        and result["generators_max_abs_error"] is not None
        and result["generators_max_abs_error"] <= STATE_ATOL
    )
    return result


def audit(folders, out, limit=None, allow_source_mismatch=False):
    provenance = {
        str(folder): verify_sources(folder, allow_source_mismatch) for folder in folders
    }
    unique, submitted = submitted_queries(folders)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "audit.jsonl.gz").exists() or (out / "audit.partial.gz").exists():
        raise FileExistsError("Audit output must be fresh")
    controllers = {mode: Planner(design.model(), mode=mode) for mode in MODES}
    rows = list(unique.items())[:limit]
    summary = {
        "submitted_queries": submitted,
        "unique_queries_total": len(unique),
        "audited_queries": len(rows),
        "complete": len(rows) == len(unique),
        "sources_sha256": sources(),
        "source_verification": provenance,
        "failures": 0,
        "logged_records_checked": 0,
        "branches": {"C1": 0, "C2": 0},
        "failure_status_queries": {},
        "max_objective_abs_error": 0.0,
        "max_control_abs_error": 0.0,
        "max_state_abs_error": 0.0,
        "candidate_solves": {mode: [] for mode in MODES},
        "objective_relative_tolerance": OBJECTIVE_ATOL,
        "control_abs_tolerance": CONTROL_ATOL,
        "state_abs_tolerance": STATE_ATOL,
        "acceleration_scale_m_s2": design.model()["acceleration_scale_m_s2"],
        "scope": "same state, absolute target/cone preview, accepted history, solver, and tolerances; full three-axis acceleration queues",
    }
    started = perf_counter()
    with gzip.open(out / "audit.partial.gz", "wt") as stream:
        for index, (key, item) in enumerate(rows, 1):
            results = {mode: solve(controllers[mode], item["query"]) for mode in MODES}
            pairs = {
                "atcs_screen": compare(results["atcs"], results["screen"]),
                "atcs_exhaustive": compare(results["atcs"], results["exhaustive"]),
            }
            archives = [
                compare(results[entry["method"]], entry["logged"])
                for entry in item["records"]
            ]
            all_checks = [*pairs.values(), *archives]
            passed = all(row["match"] for row in all_checks)
            summary["failures"] += int(not passed)
            summary["logged_records_checked"] += len(archives)
            if results["atcs"]["status"] == "valid":
                summary["branches"][results["atcs"]["branch"]] += 1
            else:
                stat = results["atcs"]["status"]
                summary["failure_status_queries"][stat] = (
                    summary["failure_status_queries"].get(stat, 0) + 1
                )
            for mode in MODES:
                summary["candidate_solves"][mode].append(results[mode]["solved_lps"])
            for row in all_checks:
                for metric, source in (
                    ("max_objective_abs_error", "objective_abs_error"),
                    ("max_control_abs_error", "inputs_max_abs_error"),
                    ("max_state_abs_error", "states_max_abs_error"),
                ):
                    if row.get(source) is not None:
                        summary[metric] = max(summary[metric], row[source])
            record = {
                "query_sha256": key,
                "query": {
                    k: item["query"][k] for k in ("slot", "observation", "history")
                },
                "slot": item["query"]["slot"],
                "match": passed,
                "pairs": pairs,
                "logged_checks": archives,
                "results": results,
                "records": [
                    {k: v for k, v in entry.items() if k != "logged"}
                    for entry in item["records"]
                ],
            }
            stream.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )
            stream.flush()
            print(
                f"audit {index}/{len(rows)} {results['atcs']['status']} match={passed}",
                flush=True,
            )
    summary["elapsed_s"] = perf_counter() - started
    summary["max_control_abs_error_m_s2"] = (
        summary["max_control_abs_error"] * design.model()["acceleration_scale_m_s2"]
    )
    (out / "audit.partial.gz").rename(out / "audit.jsonl.gz")
    write_json(out / "audit_summary.json", summary)
    if summary["failures"]:
        raise ValueError(
            f"{summary['failures']} same-input mismatches; see audit_summary.json"
        )
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, action="append", required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--limit", type=int)
    cli.add_argument("--allow-source-mismatch", action="store_true")
    args = cli.parse_args()
    print(
        json.dumps(
            audit(args.data, args.out, args.limit, args.allow_source_mismatch), indent=2
        )
    )
