"""Compare strict ATCS and endpoint screening on the same frozen first observations."""

import argparse
import csv
import gzip
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy

from .design import (
    HERE,
    INPUT,
    ROBOTS,
    digest,
    frozen_cases,
    frozen_model,
    preview,
    programs,
    write_json,
)
from .planner import Planner
from .run import request, reserved
from .tasks import Plant, actuator_commands

METHODS = ("atcs", "screen")
REPETITIONS = 6
TOL = 1e-7


def schedule():
    groups = {}
    for case in frozen_cases():
        groups.setdefault(case.task, []).append(case)
    cases = [c for bundle in zip(*groups.values(), strict=True) for c in bundle]
    base = [(c, METHODS if i % 2 == 0 else METHODS[::-1]) for i, c in enumerate(cases)]
    for repeat in range(REPETITIONS):
        pairs = (
            base
            if repeat % 2 == 0
            else [(c, modes[::-1]) for c, modes in reversed(base)]
        )
        for case, modes in pairs:
            yield repeat, case, modes


def capture(ctl, c, plant):
    # request() starts the same timer as the closed loop before reset, input read
    # and reference assembly. Logging below follows complete queue validation.
    row, plan = request(ctl, c, 0, plant, True)
    return dict(
        elapsed_ns=row["elapsed_ns"],
        status=row["status"] if plan is not None else row["error_kind"],
        horizon=row.get("horizon"),
        objective=row.get("objective"),
        branch=row.get("branch"),
        solved_lps=row.get("solved_lps"),
        unreachable=row.get("unreachable"),
        cost_skips=row.get("cost_skips"),
        suffix_skips=row.get("suffix_skips"),
        physical_queue=actuator_commands(c.robot, plan.inputs).tolist()
        if plan
        else None,
    )


def check_pair(a, b):
    if "numerical" in (a["status"], b["status"]):
        return "numerical", None, None
    if a["status"] == b["status"] == "infeasible":
        return "both_infeasible", None, None
    if a["status"] != b["status"]:
        return "feasibility_mismatch", None, None
    if a["status"] != "accepted":
        raise ValueError(f"Unexpected fixed-input result {a['status']}")
    q1, q2 = np.asarray(a["physical_queue"]), np.asarray(b["physical_queue"])
    cost = abs(a["objective"] - b["objective"])
    if q1.shape != q2.shape:
        return "plan_mismatch", cost, None
    error = float(np.max(abs(q1 - q2)))
    same = (
        a["horizon"] == b["horizon"]
        and a["branch"] == b["branch"]
        and cost <= TOL
        and error <= TOL
    )
    return "matching_plan" if same else "plan_mismatch", cost, error


def groups_for(rows):
    groups = {}
    for r in rows:
        for k in (r["robot"], r["task"], "all"):
            groups.setdefault(k, {}).setdefault(r["case_id"], []).append(r)
    return groups


def summarize(rows):
    summaries = {}
    for key, cases in groups_for(rows).items():
        times = {m: [] for m in METHODS}
        lps = {m: 0 for m in METHODS}
        costs, commands = [], []
        feasible = common = 0
        numerical = set()
        mismatch = set()
        for case_id, pairs in cases.items():
            outcomes = []
            for row in pairs:
                outcome, cost, error = check_pair(row["atcs"], row["screen"])
                outcomes.append(outcome)
                if outcome == "numerical":
                    numerical.add(case_id)
                if outcome in ("feasibility_mismatch", "plan_mismatch"):
                    mismatch.add(case_id)
                if cost is not None:
                    costs.append(cost)
                if error is not None:
                    commands.append(error)
            feasible += int(
                all(
                    row["atcs"]["status"] == row["screen"]["status"] == "accepted"
                    for row in pairs
                )
            )
            common += int(all(outcome == "matching_plan" for outcome in outcomes))
            for mode in METHODS:
                times[mode].append(
                    float(np.median([p[mode]["elapsed_ns"] / 1e6 for p in pairs]))
                )
                work = [p[mode]["solved_lps"] for p in pairs]
                if None in work:
                    lps[mode] = None
                elif lps[mode] is not None:
                    if len(set(work)) != 1:
                        raise ValueError(
                            f"Repeat calls changed the native solve count on {case_id}"
                        )
                    lps[mode] += work[0]
        ta, ts = np.array(times["atcs"]), np.array(times["screen"])
        pa, ps = np.quantile(ta, 0.95), np.quantile(ts, 0.95)
        summaries[key] = dict(
            inputs=len(cases),
            timed_requests=2 * sum(len(p) for p in cases.values()),
            common_feasible=feasible,
            matching_plans=common,
            numerical_cases=len(numerical),
            mismatching_cases=len(mismatch),
            atcs_p95_ms=float(pa),
            screen_p95_ms=float(ps),
            p95_ratio=float(pa / ps),
            median_paired_speedup=float(np.median(ta / ts)),
            atcs_lps=lps["atcs"],
            screen_lps=lps["screen"],
            lps_saved=None if None in lps.values() else lps["atcs"] - lps["screen"],
            max_objective_difference=max(costs, default=None),
            max_command_difference=max(commands, default=None),
        )
    return summaries


def records(data):
    with gzip.open(data / "fixed_pairs.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def verify(out):
    p = json.loads((out / "fixed_protocol.json").read_text())
    if not (
        p["allocation_start"]["physical_exclusive"]
        and p["allocation_end"]["physical_exclusive"]
        and len(p["allocation_start"]["affinity"]) == 1
        and p["allocation_start"]["affinity"] == p["allocation_end"]["affinity"]
    ):
        raise ValueError("Fixed-input allocation did not remain reserved on one CPU")
    if (
        p["input_manifest_sha256"]
        != hashlib.sha256((INPUT / "design.json").read_bytes()).hexdigest()
    ):
        raise ValueError("Frozen input manifest differs")
    rows = records(out)
    for row, (rep, c, order) in zip(rows, schedule(), strict=True):
        if (
            row["repeat"] != rep
            or row["case_id"] != c.case_id
            or row["task"] != c.task
            or row["robot"] != c.robot
            or tuple(row["order"]) != order
            or row["state_sha256"] != digest(c.x0)
            or row["reference_sha256"] != digest(preview(c, 0))
        ):
            raise ValueError("Fixed-input schedule or paired data changed")
        for m in order:
            result = row[m]
            if result["elapsed_ns"] <= 0:
                raise ValueError("Incomplete wall timing")
            if result["status"] == "accepted" and (
                result["branch"] != "C1"
                or len(result["physical_queue"]) != result["horizon"]
            ):
                raise ValueError(
                    "Fixed-input response has inconsistent queue or inherited history"
                )
    return summarize(rows)


def measure(out, allocation):
    out.mkdir(parents=True, exist_ok=True)
    if any(
        (out / f).exists()
        for f in ("fixed_protocol.json", "fixed_pairs.jsonl.gz", "fixed_summary.json")
    ):
        raise FileExistsError("Fixed-input study needs an unused output prefix")
    p = dict(
        allocation_start=reserved(allocation),
        mode="fixed_observation",
        rounds=REPETITIONS,
        methods=METHODS,
        statistic="P95 across per-input medians of six wall-clock measurements",
        scope="release 0, empty terminal history, original ATCS policy, native HiGHS LP",
        counts="full fixed-horizon LP calls counted once per input and method",
        units={"rotor": "four motor thrusts, N", "arm": "two signed joint torques, Nm"},
        platform=platform.platform(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        input_manifest_sha256=hashlib.sha256(
            (INPUT / "design.json").read_bytes()
        ).hexdigest(),
        source_sha256={
            s: hashlib.sha256((HERE / s).read_bytes()).hexdigest()
            for s in ("fixed.py", "run.py", "tasks.py", "planner.py", "design.py")
        },
        setup_ms={},
    )
    ctls = {}
    for robot in ROBOTS:
        model = frozen_model(robot)
        warm = np.zeros_like(model["q"])
        if robot == "rotor":
            warm[1] = 1.5
        else:
            warm[:2] = [0.1, 0.55]
        for mode in METHODS:
            now = perf_counter_ns()
            ctl = Planner(model, mode)
            p["setup_ms"][f"{robot}/{mode}"] = (perf_counter_ns() - now) / 1e6
            ctl.plan(warm, np.tile(warm, (model["cap"] + 1, 1)))
            ctls[robot, mode] = ctl
    plants = {
        c.case_id: Plant(c, frozen_model(c.robot), programs()[c.case_id + "_load"])
        for c in frozen_cases()
    }
    rows = []
    for rep, c, methods in schedule():
        row = dict(
            case_id=c.case_id,
            robot=c.robot,
            task=c.task,
            repeat=rep,
            order=methods,
            state_sha256=digest(c.x0),
            reference_sha256=digest(preview(c, 0)),
        )
        for m in methods:
            row[m] = capture(ctls[c.robot, m], c, plants[c.case_id])
        rows.append(row)
    p["allocation_end"] = reserved(allocation)
    write_json(out / "fixed_protocol.json", p)
    raw = "".join(
        json.dumps(r, separators=(",", ":"), allow_nan=False) + "\n" for r in rows
    ).encode()
    (out / "fixed_pairs.jsonl.gz").write_bytes(gzip.compress(raw, mtime=0))
    summary = verify(out)
    write_json(out / "fixed_summary.json", summary)
    with (out / "fixed_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["group", *summary["all"]], lineterminator="\n"
        )
        writer.writeheader()
        for key, vals in summary.items():
            writer.writerow(dict(group=key, **vals))
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("measure", "verify"))
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--allocation", type=Path)
    args = cli.parse_args()
    if args.action == "measure":
        result = measure(args.out, args.allocation)
    else:
        result = verify(args.out)
        if result != json.loads((args.out / "fixed_summary.json").read_text()):
            raise ValueError("Recomputed fixed-input statistics differ")
    print(json.dumps(result, sort_keys=True), flush=True)
    if result["all"]["numerical_cases"] or result["all"]["mismatching_cases"]:
        raise RuntimeError(
            "Fixed-input archive retained an uncertified or inconsistent result"
        )
