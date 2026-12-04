"""Untimed independent exhaustive Clarabel sweep on the matched recursive-LDL inputs."""
import argparse
import csv
import gzip
import json
from pathlib import Path

import clarabel
import numpy as np

from . import bench, problem
from experiments.multistep_reach.common import HorizonQPs


def write_table(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=tuple(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def solve_curve(item, model):
    case = item.case
    solved, failures, inaccurate = {}, {}, []
    winner = None
    for t in range(case.first, case.cap + 1):
        P, q, A, rhs_template, cones = model.tables[t]
        rhs = rhs_template.copy()
        rhs[:len(case.x0)] = case.A @ case.x0
        result = clarabel.DefaultSolver(P, q, A, rhs, cones, model.options).solve()
        if str(result.status) == "AlmostSolved":
            inaccurate.append(t)
        if str(result.status) not in ("Solved", "AlmostSolved"):
            failures[t] = str(result.status)
            continue
        try:
            u = np.asarray(result.x[t * len(case.x0):]).reshape(t, len(case.r))
            value, queue = problem.recover(item, t, u)
        except (ArithmeticError, ValueError) as exc:
            failures[t] = str(exc)
            continue
        solved[t] = float(value)
        if winner is None or (value, t) < (winner["J"], winner["T"]):
            winner = dict(T=t, J=float(value), queue=queue.tolist())
    if not winner:
        raise ArithmeticError(f"No independent feasible candidate for {item.label}")
    ordered = sorted(solved, key=lambda t: (solved[t], t))
    winner["runner_up_gap"] = (solved[ordered[1]] - winner["J"]) if len(ordered) > 1 else None
    error = abs(problem.validate_queue(item, winner["T"], winner["queue"]) - winner["J"])
    return dict(**winner, costs=solved, failures=failures, almost_solved=inaccurate,
                recomputed_winner_cost_error=float(error))


def generate(out):
    out.mkdir(parents=True, exist_ok=True)
    items = problem.inputs()
    problem.prepare(items)
    curves, templates, floor_stats = [], {}, []
    for i, item in enumerate(items):
        if item.key not in templates:
            templates[item.key] = HorizonQPs(item.case)
        ref = solve_curve(item, templates[item.key])
        curves.append(dict(**bench.model_input(i,item), **ref))
        case = item.case
        for mode in ("paces", "strengthened"):
            bound = problem.prefix(item, mode)
            excesses = []
            for t in range(case.first, case.cap):
                tail = [v for h,v in ref["costs"].items() if h > t]
                if tail:
                    excesses.append(bound.lower(t) - min(tail))
            floor_stats.append(dict(platform=item.platform, label=item.label, mode=mode,
                                    checks=len(excesses), max_excess=max(0., *excesses),
                                    incomplete_reference=bool(ref["failures"])))
    with (out/"reference.jsonl.gz").open("wb") as fp, gzip.GzipFile(fileobj=fp, filename="", mode="wb", mtime=0) as gz:
        for r in curves:
            gz.write((json.dumps(r, separators=(",",":"), allow_nan=False)+"\n").encode())
    write_table(out/"reference_bounds.csv", floor_stats)
    stats = dict(inputs=len(curves), candidate_costs=sum(len(r["costs"]) for r in curves),
                 missing_candidates=sum(len(r["failures"]) for r in curves),
                 almost_solved=sum(len(r["almost_solved"]) for r in curves),
                 max_winner_replay_error=max(r["recomputed_winner_cost_error"] for r in curves),
                 suffix_checks=sum(r["checks"] for r in floor_stats),
                 max_suffix_excess=max(r["max_excess"] for r in floor_stats),
                 reference_sha256=bench.file_digest(out/"reference.jsonl.gz"), clarabel=clarabel.__version__)
    (out/"reference.json").write_text(json.dumps(stats, indent=2)+"\n")
    print(json.dumps(stats), flush=True)
    if stats["missing_candidates"] or stats["max_suffix_excess"] > 1e-8:
        raise ArithmeticError("Independent sweep incomplete or a suffix exceeds an exhaustive recovered cost")


def load_reference(directory):
    manifest = json.loads((directory/"reference.json").read_text())
    if bench.file_digest(directory/"reference.jsonl.gz") != manifest["reference_sha256"]:
        raise ValueError("Independent reference checksum mismatch")
    with gzip.open(directory/"reference.jsonl.gz", "rt") as f:
        rows = list(map(json.loads, f))
    if ([r["index"] for r in rows] != list(range(manifest["inputs"]))
            or sum(len(r["costs"]) for r in rows) != manifest["candidate_costs"]):
        raise ValueError("Independent reference size or ordering differs")
    return rows


def check_reference(published, regenerated, out):
    """Permit floating-point drift across builds while requiring the same physical problem and horizon."""
    prior, fresh = load_reference(published), load_reference(regenerated)
    items = list(problem.inputs())
    records = []
    for old, new, item in zip(prior, fresh, items, strict=True):
        key = bench.model_input(len(records), item)
        if any(old[k] != v or new[k] != v for k,v in key.items()):
            raise ValueError(f"Reference model or measured input differs for {item.label}")
        domain = {str(t) for t in range(item.case.first,item.case.cap+1)}
        if set(old["costs"]) != domain or set(new["costs"]) != domain or old["failures"] or new["failures"]:
            raise ValueError(f"Incomplete candidate costs for {item.label}")
        largest = max(abs(new["costs"][t]-old["costs"][t])/max(1.,abs(old["costs"][t])) for t in domain)
        # JSON horizon keys are strings; the selected T is stored as an integer.
        same_horizon = (old["T"] == new["T"] == int(min(domain,key=lambda t:(new["costs"][t],int(t)))))
        q_error = None
        if same_horizon:
            q_error = float(np.max(np.abs(np.asarray(new["queue"])-old["queue"])))
        replay = problem.validate_queue(item, new["T"], new["queue"])
        cost_error = abs(replay - old["J"])/max(1.,abs(old["J"]))
        passed = (same_horizon and q_error <= bench.QUEUE_ATOL and cost_error <= bench.COST_RTOL
                  and largest <= bench.COST_RTOL)
        records.append(dict(platform=item.platform, label=item.label, same_horizon=same_horizon,
                            max_candidate_relative_delta=largest, queue_max_delta=q_error,
                            recovered_relative_delta=cost_error, passed=passed))
    out.mkdir(parents=True,exist_ok=True)
    write_table(out/"reference_comparison.csv",records)
    result = dict(inputs=len(records), same_horizons=sum(r["same_horizon"] for r in records),
                  maximum_candidate_relative_delta=max(r["max_candidate_relative_delta"] for r in records),
                  max_motor_delta_n=max((r["queue_max_delta"] for r in records if r["platform"]=="rotor"
                                         and r["queue_max_delta"] is not None),default=None),
                  max_wheel_delta_mps=max((r["queue_max_delta"] for r in records if r["platform"]=="scout"
                                          and r["queue_max_delta"] is not None),default=None),
                  passed=sum(r["passed"] for r in records))
    (out/"reference_comparison.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result))
    if result["passed"] != len(records):
        raise ValueError("New independent solution differs from the published numerical reference")


def compare(data, reference, out):
    out.mkdir(parents=True, exist_ok=True)
    refs = load_reference(reference)
    manifest = json.loads((data/"manifest.json").read_text())
    if bench.file_digest(data/bench.RAW) != manifest["archive_sha256"]:
        raise ValueError("Native archive checksum mismatch")
    if any(any(ref[k] != v for k,v in native.items()) for ref,native in zip(refs,manifest["inputs"],strict=True)):
        raise ValueError("Reference and native study inputs differ")
    items = problem.inputs()
    initial_running_costs = [.5 * (np.square(item.case.x0) @ item.case.q) for item in items]
    pairs = []
    with gzip.open(data/bench.RAW, "rt") as fp:
        for r in map(json.loads, fp):
            ref = refs[r["index"]]
            same = r["T"] == ref["T"]
            delta_t = None if r["T"] is None else ref["costs"][str(r["T"])] - ref["J"]
            delta_j = None if r["J"] is None else abs(r["J"] - ref["J"])
            queue_error = float(np.max(np.abs(np.asarray(r["queue"])-ref["queue"]))) if same else None
            candidate_errors = [(abs(v["J"]-ref["costs"][str(v["T"])]) /
                                 max(1.,abs(ref["costs"][str(v["T"])]))) for v in r["candidates"] if v["J"] is not None]
            # OSQP reports its sparse-QP objective. Restore the fixed x0 cost and time charge
            # before comparing it to the recovered feasible control rollout.
            offset = initial_running_costs[r["index"]]
            price = items[r["index"]].case.price
            raw_discrepancies = [abs(v["solver_objective"] + offset + price*v["T"] - v["J"])
                                 for v in r["candidates"] if v["J"] is not None and v["solver_objective"] is not None]
            pairs.append(dict(platform=r["platform"], label=r["label"], mode=r["mode"], repeat=r["repeat"],
                              failed_candidates=r["failed_candidates"], native_T=r["T"], independent_T=ref["T"],
                              matched_T=same, best_cost_abs_delta=delta_j,
                              best_cost_rel_delta=None if delta_j is None else delta_j/max(1.,abs(ref["J"])),
                              queue_max_delta=queue_error, visited_costs=len(candidate_errors),
                              max_visited_rel_delta=max(candidate_errors, default=None),
                              max_raw_to_recovered_cost_delta=max(raw_discrepancies, default=None),
                              independent_runner_up_gap=ref["runner_up_gap"], loss_at_native_T=delta_t))
    write_table(out/"independent_requests.csv", pairs)
    aggregated = []
    modes = bench.MODES
    for platform in ("rotor","scout"):
        for mode in modes:
            values = [v for v in pairs if v["platform"]==platform and v["mode"]==mode]
            def available(key):
                return [v[key] for v in values if v[key] is not None]
            aggregated.append(dict(platform=platform, mode=mode, requests=len(values),
                complete=sum(v["failed_candidates"]==0 for v in values),
                matched_T=sum(v["matched_T"] for v in values),
                costs_within_1e_minus8=sum(d<=1e-8 for d in available("best_cost_rel_delta")),
                queues_within_1e_minus6=sum(d<=1e-6 for d in available("queue_max_delta")),
                max_queue_delta=max(available("queue_max_delta"),default=None),
                max_cost_abs_delta=max(available("best_cost_abs_delta"),default=None),
                max_cost_rel_delta=max(available("best_cost_rel_delta"),default=None),
                max_visited_rel_delta=max(available("max_visited_rel_delta"),default=None),
                max_raw_to_recovered_cost_delta=max(available("max_raw_to_recovered_cost_delta"),default=None),
                max_independent_loss_at_native_T=max(available("loss_at_native_T"),default=None)))
    write_table(out/"independent_summary.csv", aggregated)
    for r in aggregated:
        print(json.dumps(r))


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="action",required=True)
    generate_cli=sub.add_parser("generate")
    generate_cli.add_argument("--out",type=Path,required=True)
    check_cli=sub.add_parser("check-reference")
    for name in ("published", "regenerated", "out"):
        check_cli.add_argument("--"+name,type=Path,required=True)
    comp=sub.add_parser("compare")
    for name in ("data", "reference", "out"):
        comp.add_argument("--"+name,type=Path,required=True)
    args=p.parse_args()
    if args.action=="generate":
        generate(args.out)
    elif args.action=="check-reference":
        check_reference(args.published,args.regenerated,args.out)
    else:
        compare(args.data,args.reference,args.out)
