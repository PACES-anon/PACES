"""Compare declared primary-order feedback slots to exhaustive fixed-horizon LPs."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from .planner import InfeasiblePlan, Planner
from .tasks import Case, actuator_commands
from .design import frozen_model, preview


SLOTS = (0, 4, 12, 24, 36)
TOLERANCE = 1e-7
METHODS = ("atcs", "screen", "recovery")
BUDGETS = (50, 100)


def array_error(left, right):
    left, right = np.asarray(left), np.asarray(right)
    if (
        left.shape != right.shape
        or not np.isfinite(left).all()
        or not np.isfinite(right).all()
    ):
        return None
    return float(np.max(np.abs(left - right), initial=0.0))


def input_digest(state, ref, history, rule):
    """Include terminal-control memory and search semantics in the cache key."""
    digest = hashlib.sha256(rule.encode("ascii"))
    for array in (state, ref):
        digest.update(np.ascontiguousarray(array, dtype="<f8").tobytes())
    digest.update(
        json.dumps(
            history, allow_nan=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )
    return digest.hexdigest()


def audit_case(job):
    case_data, episodes = job
    case = Case(**case_data)
    model = frozen_model(case.robot)
    modes = ("exhaustive", "exhaustive_recovery")
    planners = {mode: Planner(model, mode=mode) for mode in modes}
    cache, sampled, recovery = {}, [], []

    def solve(mode, state, ref, history):
        signature = input_digest(state, ref, history, mode)
        if signature not in cache:
            planner = planners[mode]
            planner.restore(history)
            try:
                plan = planner.plan(state, ref)
                cache[signature] = (plan, plan.solved_lps, None)
            except InfeasiblePlan as exc:
                cache[signature] = (None, exc.solved_lps, None)
            except RuntimeError as exc:
                if "HiGHS" not in str(exc):
                    raise
                cache[signature] = (None, getattr(exc, "solved_lps", None), str(exc))
        return signature, *cache[signature]

    def compare(log, mode, state, ref, history):
        key, plan, lp_count, oracle_error = solve(mode, state, ref, history)
        got = log.get("inputs") is not None
        numerical = log.get("error_kind") == "numerical" or log["status"] == "numerical"
        row = dict(
            status=log["status"],
            input_sha256=key,
            archived_feasible=got,
            exhaustive_feasible=plan is not None,
            archived_lps=log.get("solved_lps"),
            exhaustive_lps=lp_count,
            archived_numerical=numerical,
            oracle_numerical=oracle_error,
        )
        if oracle_error or numerical:
            row["outcome"] = "numerical"
        elif not got or plan is None:
            row["outcome"] = (
                "both_infeasible"
                if not got and plan is None
                else "feasibility_mismatch"
            )
        else:
            command_error = array_error(
                actuator_commands(case.robot, log["inputs"]),
                actuator_commands(case.robot, plan.inputs),
            )
            cost_error = abs(float(log["objective"]) - plan.objective)
            horizon_match = bool(log["horizon"] == plan.horizon)
            branch_match = bool(log["branch"] == plan.branch)
            same = (
                horizon_match
                and branch_match
                and cost_error <= TOLERANCE
                and command_error is not None
                and command_error <= TOLERANCE
            )
            row.update(
                outcome="matching_plan" if same else "plan_mismatch",
                reported_horizon=log["horizon"],
                exhaustive_horizon=plan.horizon,
                horizon_match=horizon_match,
                branch_match=branch_match,
                objective_error=cost_error,
                peak_physical_command_error=command_error,
            )
        return row, plan

    for ep in episodes:
        method, order = ep["method"], ep["order"]
        full_audit = method == "recovery"
        if order != "primary" and not full_audit:
            continue
        chosen = range(40) if full_audit else SLOTS
        lookup = {r["slot"]: r for r in ep["logs"]}
        for slot in chosen:
            record = dict(
                case_id=case.case_id,
                robot=case.robot,
                task=case.task,
                method=method,
                order=order,
                budget_ms=ep["budget_ms"],
                slot=slot,
            )
            log = lookup.get(slot)
            if log is None or log["status"] == "busy":
                record["outcome"] = "not_released" if log is None else "busy"
            else:
                state = np.asarray(log["observation"], dtype=float)
                ref = preview(case, slot)
                history = log["history"]
                mode = "exhaustive_recovery" if full_audit else "exhaustive"
                result, unused = compare(log, mode, state, ref, history)
                record.update(result)
                if full_audit:
                    strict, _ = compare(log, "exhaustive", state, ref, history)
                    record.update(
                        strict_outcome=strict["outcome"],
                        strict_numerical=strict["oracle_numerical"],
                        strict_feasible=strict["exhaustive_feasible"],
                        strict_objective_error=strict.get("objective_error"),
                        strict_command_error=strict.get("peak_physical_command_error"),
                        recovered=log.get("branch") == "restart"
                        and strict["outcome"] == "feasibility_mismatch"
                        and not strict["exhaustive_feasible"]
                        and record["outcome"] == "matching_plan",
                    )
            if order == "primary" and slot in SLOTS:
                sampled.append(record)
            if full_audit:
                recovery.append(record)
    print(
        f"Audited {case.case_id}: {len(sampled)} preselected and {len(recovery)} full-arm slots",
        flush=True,
    )
    return sampled, recovery


def counts(rows):
    outcomes = Counter(r["outcome"] for r in rows)
    paired = [r for r in rows if "input_sha256" in r]
    comparable = [r for r in paired if "horizon_match" in r]
    return dict(
        prespecified=len(rows),
        not_released=outcomes["not_released"],
        busy=outcomes["busy"],
        submitted=len(paired),
        distinct_queries=len({r["input_sha256"] for r in paired}),
        both_infeasible=outcomes["both_infeasible"],
        archived_numerical=sum(bool(r.get("archived_numerical")) for r in paired),
        oracle_numerical=sum(bool(r.get("oracle_numerical")) for r in paired),
        matching_plans=outcomes["matching_plan"],
        feasible_comparisons=len(comparable),
        horizon_matches=sum(r["horizon_match"] for r in comparable),
        branch_matches=sum(r["branch_match"] for r in comparable),
        feasibility_mismatches=outcomes["feasibility_mismatch"],
        plan_mismatches=outcomes["plan_mismatch"],
        peak_objective_error=max(
            (r["objective_error"] for r in comparable), default=None
        ),
        peak_physical_command_error=max(
            (
                r["peak_physical_command_error"]
                for r in comparable
                if r["peak_physical_command_error"] is not None
            ),
            default=None,
        ),
        archived_lps=sum(r["archived_lps"] or 0 for r in paired),
        exhaustive_lps=sum(r["exhaustive_lps"] or 0 for r in paired),
    )


def audit(data, out, workers):
    src = data / "episodes.jsonl.gz"
    protocol = json.loads((data / "protocol.json").read_text())
    cases = {c["case_id"]: c for c in protocol["cases"]}
    with gzip.open(src, "rt") as stream:
        episodes = list(map(json.loads, stream))
    expected = {
        (c, m, b, o)
        for c in cases
        for m in METHODS
        for b in BUDGETS
        for o in ("primary", "reverse")
    }
    observed = [
        (ep["case_id"], ep["method"], ep["budget_ms"], ep["order"]) for ep in episodes
    ]
    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Incomplete or duplicated episode design")
    jobs = [
        (c, [ep for ep in episodes if ep["case_id"] == c["case_id"]])
        for c in cases.values()
    ]
    if workers == 1:
        groups = list(map(audit_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            groups = list(pool.map(audit_case, jobs))
    rows = [r for sampled, _ in groups for r in sampled]
    full_rows = [r for _, full in groups for r in full]
    by_group = [
        dict(
            robot=robot,
            method=m,
            **counts([r for r in rows if r["method"] == m and r["robot"] == robot]),
        )
        for robot in sorted({r["robot"] for r in rows})
        for m in METHODS
    ]

    def recovery_counts(group):
        strict = [r for r in group if r.get("strict_feasible")]
        return dict(
            **counts(group),
            strict_feasible=len(strict),
            strict_matches=sum(r["strict_outcome"] == "matching_plan" for r in strict),
            strict_numerical=sum(bool(r.get("strict_numerical")) for r in group),
            strict_peak_objective_error=max(
                (
                    r["strict_objective_error"]
                    for r in strict
                    if r.get("strict_objective_error") is not None
                ),
                default=None,
            ),
            strict_peak_command_error=max(
                (
                    r["strict_command_error"]
                    for r in strict
                    if r.get("strict_command_error") is not None
                ),
                default=None,
            ),
            recovered=sum(bool(r.get("recovered")) for r in group),
        )

    result = dict(
        archive_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
        primary_slots=list(SLOTS),
        absolute_tolerance=TOLERANCE,
        command_units={"rotor": "N per physical motor", "arm": "N m per joint"},
        all=counts(rows),
        groups=by_group,
        complete_recovery_arm=dict(
            all=recovery_counts(full_rows),
            groups=[
                dict(
                    robot=robot,
                    **recovery_counts([r for r in full_rows if r["robot"] == robot]),
                )
                for robot in sorted({r["robot"] for r in full_rows})
            ],
        ),
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, ledger in (("oracle", rows), ("complete_recovery", full_rows)):
        raw = "".join(
            json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in ledger
        ).encode("utf8")
        (out / f"{name}.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    (out / "oracle.json").write_text(
        json.dumps(result, allow_nan=False, indent=2) + "\n"
    )
    print(json.dumps(result["all"]), flush=True)
    revised = result["complete_recovery_arm"]["all"]
    for group in (result["all"], revised):
        if any(
            group[k]
            for k in (
                "feasibility_mismatches",
                "plan_mismatches",
                "archived_numerical",
                "oracle_numerical",
            )
        ):
            raise AssertionError(
                "The exhaustive ledger contains a mismatch or an uncertified numerical result"
            )
    if (
        revised["strict_matches"] != revised["strict_feasible"]
        or revised["strict_numerical"]
    ):
        raise AssertionError(
            "Original-policy discrepancy in complete_recovery.jsonl.gz"
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    opts = parser.parse_args()
    audit(opts.data, opts.out, opts.workers)
