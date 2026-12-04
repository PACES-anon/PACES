"""Re-solve the same measured state, motor force, reference and ATCS history both ways."""

import argparse
import gzip
import hashlib
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from ..cross_task.design import digest, write_json
from ..cross_task.planner import InfeasiblePlan
from . import design
from .runner import controller, schedule

TOL = 1.0e-7


def delta(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError(f"Invalid decision comparison: {a.shape}, {b.shape}")
    return float(np.max(abs(a - b), initial=0.0))


def packed_difference(pack, other):
    """Includes every native control and planned state used by the dispatcher."""
    maximum = 0.0
    for k, v in pack.items():
        if isinstance(v, str) or v is None:
            if other[k] != v:
                raise ValueError(f"Different discrete dispatch data at {k}")
        else:
            maximum = max(maximum, delta(v, other[k]))
    return maximum


def solve(ctl, obs, case, slot, ref, hist):
    ctl.restore(hist)
    try:
        p = ctl.plan(obs, case, slot, ref)
        ctl.validate(p, obs, case, slot, ref)
        q = ctl.motor_queue(p)
        return p, q, "feasible", p.solved_lps
    except InfeasiblePlan as exc:
        return None, None, "infeasible", exc.solved_lps
    except RuntimeError as exc:
        if "HiGHS could not certify" not in str(exc):
            raise
        return None, None, "numerical", None


def check_input(case, row, atcs, screen, ref):
    obs = SimpleNamespace(
        state=np.asarray(row["observation"]), actual=np.asarray(row["actual_pair"])
    )
    args = obs, case, row["slot"], ref, row["history"]
    a, am, sa, acount = solve(atcs, *args)
    b, bm, sb, bcount = solve(screen, *args)
    result = {
        "atcs_lp": acount,
        "screen_lp": bcount,
        "atcs_outcome": sa,
        "screen_outcome": sb,
    }
    if sa != "feasible" or sb != "feasible":
        result["outcome"] = (
            "both_infeasible" if sa == sb == "infeasible" else "mismatch"
        )
        return result, None, None
    ap, bp = atcs.pack(a), screen.pack(b)
    if set(ap) != set(bp):
        raise ValueError("Solver outputs have different dispatch fields")
    result.update(
        horizon=a.horizon,
        horizon_match=a.horizon == b.horizon,
        branch=a.branch,
        branch_match=a.branch == b.branch,
        objective_error=abs(a.objective - b.objective),
        objective=a.objective,
        stage_pair_error=delta(ap["inputs"], bp["inputs"]),
        packed_error=packed_difference(ap, bp),
        motor_error_N=delta(am, bm),
        motor_ticks=len(am),
        motor_shape=list(am.shape),
        motor_sha256=digest(am),
    )
    ok = (
        result["horizon_match"]
        and result["branch_match"]
        and all(
            result[k] <= TOL
            for k in (
                "objective_error",
                "stage_pair_error",
                "packed_error",
                "motor_error_N",
            )
        )
    )
    result["outcome"] = "matching_plan" if ok else "mismatch"
    return result, ap, am


def audit_case(args):
    cohort, case, episodes, path = args
    atcs, screen = controller("atcs"), controller("screen")
    cases_seen, rows = {}, []
    motor_file = np.load(path, allow_pickle=False)
    for ep in episodes:
        for row in ep["logs"]:
            if row["status"] == "busy":
                continue
            slot = row["slot"]
            ref = design.preview(case, slot)
            key = hashlib.sha256(
                json.dumps(
                    [
                        case.case_id,
                        slot,
                        row["observation"],
                        row["actual_pair"],
                        row["history"],
                        digest(ref),
                    ],
                    separators=(",", ":"),
                    allow_nan=False,
                ).encode()
            ).hexdigest()
            if key not in cases_seen:
                cases_seen[key] = check_input(case, row, atcs, screen, ref)
            result, pack, motors = cases_seen[key]
            out = dict(
                cohort=cohort,
                case_id=case.case_id,
                method=ep["method"],
                budget_ms=ep["budget_ms"],
                order=ep["order"],
                slot=slot,
                input_sha256=key,
                **result,
            )
            if "inputs" in row and pack is not None:
                out.update(
                    archived_horizon_match=result["horizon"] == row["horizon"],
                    archived_branch_match=result["branch"] == row["branch"],
                    archived_objective_error=abs(
                        result["objective"] - row["objective"]
                    ),
                    archived_packed_error=packed_difference(pack, row),
                    archived_motor_hash_match=result["motor_sha256"]
                    == row["motor_queue_sha256"],
                )
                # Lossless record of the two absolute mirror-paired forces per tick.
                archived = motor_file[row["motor_queue_sha256"]][:, [0, 1, 1, 0]]
                if digest(archived) != row["motor_queue_sha256"]:
                    raise ValueError("Corrupt archived four-motor instruction sequence")
                out["archived_motor_error_N"] = delta(motors, archived)
                motor_ok = out["archived_motor_error_N"] <= TOL
                if not (
                    motor_ok
                    and out["archived_horizon_match"]
                    and out["archived_branch_match"]
                    and row["motor_queue_shape"] == result["motor_shape"]
                    and out["archived_objective_error"] <= TOL
                    and out["archived_packed_error"] <= TOL
                ):
                    out["outcome"] = "mismatch"
            elif (
                ("inputs" in row)
                or row.get("error_kind") != "infeasible"
                or result["outcome"] != "both_infeasible"
            ):
                out["outcome"] = "mismatch"
            rows.append(out)
    motor_file.close()
    return rows


def summarize(rows):
    counts = Counter(r["outcome"] for r in rows)
    valid = [r for r in rows if r["outcome"] == "matching_plan"]
    return {
        "submitted": len(rows),
        "unique_queries": len({r["input_sha256"] for r in rows}),
        "matching_plans": counts["matching_plan"],
        "both_infeasible": counts["both_infeasible"],
        "mismatches": counts["mismatch"],
        "horizon_matches": sum(r["horizon_match"] for r in valid),
        "branch_matches": sum(r["branch_match"] for r in valid),
        "objective_peak_error": max(
            (r["objective_error"] for r in valid), default=None
        ),
        "full_motor_peak_error_N": max(
            (r["motor_error_N"] for r in valid), default=None
        ),
        "packed_peak_error": max((r["packed_error"] for r in valid), default=None),
        "stage_pair_peak_error_N": max(
            (r["stage_pair_error"] for r in valid), default=None
        ),
        "archived_peak_motor_error_N": max(
            (
                r["archived_motor_error_N"]
                for r in valid
                if "archived_motor_error_N" in r
            ),
            default=None,
        ),
        "archived_matching_hashes": sum(r["archived_motor_hash_match"] for r in valid),
        "compared_motor_ticks": sum(r["motor_ticks"] for r in valid),
        "atcs_lp": sum(r["atcs_lp"] or 0 for r in rows),
        "screen_lp": sum(r["screen_lp"] or 0 for r in rows),
    }


def audit(folder, workers, out=None):
    out = folder if out is None else out
    out.mkdir(parents=True, exist_ok=True)
    by_case = {}
    for group, cases in design.cohorts().items():
        for c in cases:
            by_case[c.case_id] = (group, c, [], folder / "motor_pairs.npz")
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as f:
        for (order, group, c, mode, budget), line in zip(schedule(), f, strict=True):
            e = json.loads(line)
            if (e["order"], e["cohort"], e["case_id"], e["method"], e["budget_ms"]) != (
                order,
                group,
                c.case_id,
                mode,
                budget,
            ):
                raise ValueError("Input archive scheduling mismatch")
            if mode in ("atcs", "screen"):
                by_case[c.case_id][2].append(e)
    if workers == 1:
        rows = [r for group in map(audit_case, by_case.values()) for r in group]
    else:
        with ProcessPoolExecutor(workers) as pool:
            rows = [
                r for group in pool.map(audit_case, by_case.values()) for r in group
            ]
    initial = {r["input_sha256"]: r for r in rows if r["slot"] == 0}
    if len(initial) != len(by_case):
        raise ValueError("Expected one distinct initial problem per task case")
    result = {
        "source": "Every submitted request of both revised search arms and both run orders",
        "motor_grid": "Each planned stage contains 30 nominal 5-ms commands, each with all four physical motor forces in N.",
        "tolerance_absolute": TOL,
        "all": summarize(rows),
        "fixed_initial": summarize(list(initial.values())),
        "by_cohort": {
            group: summarize([r for r in rows if r["cohort"] == group])
            for group in design.cohorts()
        },
        "fixed_by_cohort": {
            group: summarize([r for r in initial.values() if r["cohort"] == group])
            for group in design.cohorts()
        },
    }
    compressed = gzip.compress(
        "".join(
            json.dumps(r, allow_nan=False, separators=(",", ":")) + "\n" for r in rows
        ).encode(),
        mtime=0,
    )
    (out / "pair_ledger.jsonl.gz").write_bytes(compressed)
    write_json(out / "oracle.json", result)
    if result["all"]["mismatches"]:
        raise AssertionError(f"Paired oracle mismatches: {result['all']['mismatches']}")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument(
        "--out", type=Path, help="Write the recomputed ledgers here (default: --data)"
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    print(json.dumps(audit(a.data, a.workers, a.out)["all"]))
