"""Untimed dispatch-policy diagnosis on the twelve original orbital streams.

Every request receives the same injected 15 ms delay.  The LP, nominal queue,
actuator box, disturbance files and strict success rule are unchanged.  This
compares execution policies; it is not a PACES timing or holdout experiment.
The existing measured campaign and its numerical sources are never modified.
"""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from . import design, run

POLICIES = ("delay_feedback", "fresh_nominal")


def fresh_nominal_command(model, queue, slot, state, offset_s=0.0):
    """Apply delivered v0 as Algorithm1 does; retain Eq4 for an older queue."""
    if queue is not None and slot == queue["slot"] and offset_s > 0:
        return np.asarray(queue["inputs"][0], dtype=float), "fresh_nominal"
    return _ORIGINAL_COMMAND(model, queue, slot, state, offset_s)


_ORIGINAL_COMMAND = run.command
_ORIGINAL_PROPOSE = run.propose


def fixed_delay_proposal(delay_s):
    def proposal(planner, model, state, slot):
        row, plan = _ORIGINAL_PROPOSE(planner, model, state, slot)
        row["diagnostic_measured_compute_ns"] = row["elapsed_ns"]
        row["elapsed_ns"] = round(delay_s * 1e9)
        row["latency_ms"] = delay_s * 1000
        row["delay_is_injected"] = True
        return row, plan

    return proposal


def one(case, policy, planner, delay_s=0.015):
    if case.cohort != "original":
        raise ValueError("Development ablation must not consume new-stream outcomes")
    command = _ORIGINAL_COMMAND if policy == "delay_feedback" else fresh_nominal_command
    with (
        patch.object(run, "command", command),
        patch.object(run, "propose", fixed_delay_proposal(delay_s)),
    ):
        row = run.episode(case, "screen", 50, "injected", planner)
    row["dispatch_policy"] = policy
    row["injected_delay_s"] = delay_s
    return row


def aggregate(rows):
    result = []
    for policy in POLICIES:
        group = [r for r in rows if r["dispatch_policy"] == policy]
        result.append(
            {
                "policy": policy,
                "episodes": len(group),
                "completed": sum(r["terminal"] == "completed" for r in group),
                "strict_success": sum(r["success"] for r in group),
                "terminal_members": sum(r["terminal_set_member"] for r in group),
                "state_violating_samples": sum(
                    r["state_violating_samples"] for r in group
                ),
                "raw_input_violating_segments": sum(
                    r["input_violating_segments"] for r in group
                ),
                "applied_input_violating_segments": sum(
                    r["applied_input_violating_segments"] for r in group
                ),
                "peak_raw_excess_normalized": max(
                    r["peak_input_violation"] for r in group
                ),
                "median_position_error_m": float(
                    np.median([r["terminal_position_error_m"] for r in group])
                ),
                "max_position_error_m": max(
                    r["terminal_position_error_m"] for r in group
                ),
                "failure_cases": [
                    {
                        "case": r["case_id"],
                        "completed": r["terminal"] == "completed",
                        "terminal_member": r["terminal_set_member"],
                        "state_violations": r["state_violating_samples"],
                        "raw_input_violations": r["input_violating_segments"],
                    }
                    for r in group
                    if not r["success"]
                ],
            }
        )
    return result


def initial_witness(row):
    model = design.model()
    first = row["logs"][0]
    u = np.asarray(first["inputs"][0])
    a, b = run.transition(model, row["injected_delay_s"])
    x = np.asarray(first["observation"])
    actual = a @ x  # The initial command queue is empty.
    nominal = a @ x + b @ u
    correction = model["K"] @ (actual - nominal)
    return {
        "formula": "fresh current correction = -K B(delay) v0 because old queue is empty",
        "delay_s": row["injected_delay_s"],
        "nominal_v0": u.tolist(),
        "delay_feedback_correction": correction.tolist(),
        "delay_feedback_raw_request": (u + correction).tolist(),
        "fresh_nominal_raw_request": u.tolist(),
        "acceleration_scale_m_s2": 0.02,
        "normalized_constraint_tolerance": run.CONSTRAINT_TOL,
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--case-limit", type=int)
    args = cli.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        raise FileExistsError("Use an empty development-output folder")
    args.out.mkdir(parents=True, exist_ok=True)
    cases = design.cases("original")[: args.case_limit]
    planner = run.make_planner("screen")
    rows = []
    with gzip.open(args.out / "episodes.jsonl.gz", "wt") as stream:
        for policy in POLICIES:
            for case in cases:
                row = one(case, policy, planner)
                rows.append(row)
                stream.write(
                    json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n"
                )
                stream.flush()
                print(
                    f"{policy} {case.case_id} success={row['success']} raw={row['input_violating_segments']} cone={row['state_violating_samples']} member={row['terminal_set_member']}",
                    flush=True,
                )
    result = {
        "role": "Development execution-policy ablation, original streams only; no runtime claim",
        "injected_delay_ms": 15,
        "source_hashes": run.sources(),
        "ablation_source_sha256": hashlib.sha256(
            Path(__file__).read_bytes()
        ).hexdigest(),
        "shared": "same LP, controller gains, model, reference, disturbances, bounds, clipping, membership and strict success rule",
        "changed": "Only freshly delivered v0: existing delay-relative K correction versus nominal first command. Older queues retain the same tube feedback.",
        "summary": aggregate(rows),
        "first_command_witness": initial_witness(rows[0]),
        "limitations": "No delay-robustness theorem; new streams untouched; not a measured deadline experiment. No raw violation is removed or renamed.",
    }
    (args.out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
