"""Replay physical queues, audit every retained certificate, and summarize paired requests."""
from collections import Counter
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from . import bench, problem


def write_csv(path, rows):
    with path.open("w",newline="") as fp:
        writer = csv.DictWriter(fp,fieldnames=list(rows[0]),lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, level):
    return float(np.percentile(values, level))


def load(data):
    meta = json.loads((data/"manifest.json").read_text())
    items = list(problem.inputs())
    if (meta["sources"] != bench.sources() or meta["archive_sha256"] != bench.file_digest(data/bench.RAW)
            or meta["inputs"] != [bench.model_input(i,x) for i,x in enumerate(items)]
            or meta["methods"] != list(bench.MODES) or meta["settings"] != bench.SETTINGS
            or meta["guard"] != bench.GUARD or meta["repetitions"] != 4):
        raise ValueError("Archive, inputs, numerical settings or measured code changed")
    with gzip.open(data/bench.RAW,"rt") as fp:
        rows = [json.loads(line) for line in fp]
    if [(r["index"],r["mode"],r["repeat"]) for r in rows] != bench.schedule(len(items)):
        raise ValueError("Incorrect or incomplete paired sweep schedule")
    return items, rows, meta


def check_row(row, item):
    case = item.case
    candidates = row["candidates"]
    ts = [p["T"] for p in candidates]
    if (not ts or ts != list(range(case.first,ts[-1]+1)) or ts[-1] > case.cap
            or row["qps"] != len(ts) or row["label"] != item.label or row["platform"] != item.platform):
        raise ValueError("Incomplete contiguous horizon sweep")
    if [(i>0) for i in range(len(ts))] != [q["recursive_updates"] for q in candidates]:
        raise ValueError("Every post-initial candidate requires one recursive LDL update")
    bad = sum(c["status"] != 1 or c["error"] is not None for c in candidates)
    solved = [q for q in candidates if q["J"] is not None]
    if (len(solved)+bad != len(ts) or row["failed_candidates"] != bad
            or any(c["iterations"] < 0 for c in candidates)
            or any(not math.isfinite(q["J"]) or q["primal_residual"] is None
                   or q["dual_residual"] is None for q in solved)):
        raise ValueError("Invalid candidate statuses, costs or residuals")
    if (row["mode"]=="full" or bad) and ts[-1] != case.cap:
        raise ValueError("A reference or previously failed request stopped without scanning the cap")
    components = [row[k] for k in ("setup_ns","native_solve_ns","teardown_ns","certificate_ns",
                                    "recovery_ns","bookkeeping_ns")]
    if min(components) < 0 or sum(components) != row["wall_ns"] or row["wall_ns"] <= 0:
        raise ValueError("Elapsed times are inconsistent")
    expected = [] if row["mode"] == "full" else [t for t in ts if t < case.cap]
    if list(map(int,row["suffix_bounds"])) != expected:
        raise ValueError("Missing suffix-floor observation")
    if not solved:
        if row["T"] is not None or row["queue"] is not None or row["J"] is not None:
            raise ValueError("All candidates failed but a result was returned")
        return None
    winner = min(solved,key=lambda q:(q["J"],q["T"]))
    if (winner["T"],winner["J"]) != (row["T"],row["J"]):
        raise ValueError("Result differs from earliest minimum of visited recovered costs")
    controls = np.asarray(row["controls"],dtype="<f8")
    commands = np.ascontiguousarray(row["queue"],dtype="<f8")
    if controls.shape != (row["T"],len(case.r)) or commands.shape != controls.shape:
        raise ValueError("Incomplete dispatched control trajectory")
    if hashlib.sha256(commands.tobytes()).hexdigest() != row["queue_sha256"]:
        raise ValueError("Invalid physical queue hash")
    recovered, queue = problem.recover(item,row["T"],controls)
    if not np.array_equal(queue,commands) or abs(recovered-row["J"]) > bench.COST_RTOL*max(1.,abs(recovered)):
        raise ValueError("Winning raw controls differ from the archived recovered cost or dispatch")
    return abs(row["J"]-problem.validate_queue(item,row["T"],commands))


def compare(row, ref, item, certificate, replay_error):
    ts = [c["T"] for c in row["candidates"]]
    exact = {q["T"]:q for q in ref["candidates"]}
    visited = row["candidates"]
    bounds_checked = invalid_bounds = bound_unresolved = nonfinite = 0
    incumbent = math.inf
    failures = 0
    for q in visited:
        t = q["T"]
        if q["J"] is None:
            failures += 1
        else:
            incumbent = min(incumbent, q["J"])
        if row["mode"] == "full" or t == item.case.cap:
            continue
        bound = row["suffix_bounds"][str(t)]
        fresh = bench.finite(certificate.lower(t))
        if (fresh is None) != (bound is None) or (fresh is not None and not math.isclose(
                fresh, bound, abs_tol=1e-11, rel_tol=1e-11)):
            raise ValueError("Retained suffix bound differs from the recorded model")
        if bound is None:
            nonfinite += 1
        else:
            suffix = [p["J"] for h,p in exact.items() if h>t]
            if all(value is not None for value in suffix):
                best_later = min(suffix)
                bounds_checked += 1
                invalid_bounds += int(bound > best_later+bench.COST_RTOL*max(1.,abs(best_later)))
            else:
                bound_unresolved += 1
        can_stop = (not failures and math.isfinite(incumbent) and bound is not None
                    and bound > incumbent + bench.GUARD*max(1.,abs(incumbent)))
        stopped = (t == ts[-1] and t < item.case.cap)
        if can_stop != stopped:
            raise ValueError("Candidate trace did not implement the declared stopping rule")
    common = [(c,exact[c["T"]]) for c in visited]
    status_match = all((a["status"],a["error"])==(b["status"],b["error"]) for a,b in common)
    iter_match = all(a["iterations"] == b["iterations"] for a,b in common)
    max_relative = max((abs(a["J"]-b["J"])/max(1.,abs(b["J"])) for a,b in common
                        if a["J"] is not None and b["J"] is not None),default=None)
    complete = not ref["failed_candidates"] and not row["failed_candidates"]
    same_horizon = row["T"] is not None and row["T"] == ref["T"]
    max_queue = max_control = None
    if same_horizon:
        max_queue = float(np.max(np.abs(np.asarray(ref["queue"])-np.asarray(row["queue"]))))
        max_control = float(np.max(np.abs(np.asarray(ref["controls"])-np.asarray(row["controls"]))))
    cost_error = abs(row["J"]-ref["J"]) if row["J"] is not None and ref["J"] is not None else None
    ok = (complete and same_horizon and max_relative is not None and max_relative <= bench.COST_RTOL
          and replay_error is not None and replay_error <= bench.COST_RTOL*max(1.,abs(row["J"]))
          and cost_error <= bench.COST_RTOL*max(1.,abs(ref["J"]))
          and max_queue <= bench.QUEUE_ATOL and max_control <= bench.QUEUE_ATOL
          and invalid_bounds == 0 and status_match)
    return dict(index=row["index"],platform=item.platform,family=item.family,label=item.label,
                repeat=row["repeat"],mode=row["mode"],qps=row["qps"],T=row["T"],reference_T=ref["T"],
                complete_pair=complete, matches_horizon=same_horizon,
                exact_objective=cost_error==0.,max_objective_delta=cost_error,
                max_queue_delta=max_queue, exact_queue=max_queue==0.,max_raw_control_delta=max_control,
                exact_raw_control=max_control==0.,max_shared_relative_cost_delta=max_relative,
                max_physical_replay_error=replay_error, shared_status_match=status_match,
                shared_iterations_match=iter_match,failed_candidates=row["failed_candidates"],
                valid_suffix_comparisons=bounds_checked,invalid_suffix_bounds=invalid_bounds,
                unresolved_suffix_comparisons=bound_unresolved,nonfinite_suffix_bounds=nonfinite,
                result="matched" if ok else ("disagreement" if complete else "incomplete"))


def summarize(items,index,by_key):
    summaries, comparison, orders = [], [], []
    for platform in dict.fromkeys(x.platform for x in items):
        platform_inputs = [i for i,item in enumerate(items) if item.platform==platform]
        families = list(dict.fromkeys(items[i].family for i in platform_inputs))
        for family in ["all",*families]:
            which = [i for i in platform_inputs if family=="all" or items[i].family==family]
            first_work, medians = {}, {}
            for mode in bench.MODES:
                groups = [[index[i,mode,n] for n in range(1,5)] for i in which]
                raw = [r for query in groups for r in query]
                times = np.array([[r["wall_ns"]*1e-6 for r in query] for query in groups])
                medians[mode] = np.median(times, axis=1)
                first_work[mode] = sum(g[0]["qps"] for g in groups)
                status = [by_key[i,mode,n]["result"] for i in which for n in range(1,5)]
                common = dict(platform=platform,family=family,mode=mode)
                qualified = np.array([
                    all(by_key[i,mode,n]["result"]=="matched" for n in range(1,5)) for i in which])
                row = common | dict(inputs=len(which),repeats=4,qps=first_work[mode],
                    recursive_updates=sum(sum(v["recursive_updates"] for v in query[0]["candidates"]) for query in groups),
                    matched_inputs=int(np.count_nonzero(qualified)),
                    attempts=len(raw),failed_requests=sum(r["failed_candidates"]>0 for r in raw),
                    incomplete_pairs=status.count("incomplete"),disagreements=status.count("disagreement"),
                    p50_ms=percentile(medians[mode],50),p95_ms=percentile(medians[mode],95),
                    pooled_p95_ms=percentile(times,95),
                    matched_p95_ms=percentile(medians[mode][qualified],95) if np.any(qualified) else None)
                parts = {"native":("setup_ns","native_solve_ns","teardown_ns"),
                         "setup":("setup_ns",),"solve":("native_solve_ns",),
                         "certificate":("certificate_ns",),"recovery":("recovery_ns",),
                         "overhead":("bookkeeping_ns",)}
                for name, fields in parts.items():
                    component = [[sum(r[k] for k in fields)*1e-6 for r in g] for g in groups]
                    component_medians = np.median(component,axis=1)
                    row["median_"+name+"_ms"] = percentile(component_medians,50)
                    row["p95_"+name+"_ms"] = percentile(component_medians,95)
                summaries.append(row)
                for repeat in range(1,5):
                    orders.append(common | dict(repeat=repeat,inputs=len(which),
                        qps=sum(g[repeat-1]["qps"] for g in groups),
                        p50_ms=percentile(times[:,repeat-1],50),p95_ms=percentile(times[:,repeat-1],95)))
                if mode == "full":
                    continue
                baseline = medians["full"]
                current = medians[mode]
                p95 = percentile(baseline,95)
                diff = p95 - percentile(current,95)
                saved = first_work["full"]-first_work[mode]
                comparison.append(common | dict(inputs=len(which),baseline_qps=first_work["full"],
                    qps=first_work[mode],saved_qps=saved,saved_qps_pct=100*saved/first_work["full"],
                    baseline_p95_ms=p95,p95_ms=percentile(current,95),p95_saving_ms=diff,
                    p95_saving_pct=100*diff/p95,median_paired_saving_ms=percentile(baseline-current,50),
                    faster_inputs=int(np.sum(baseline>current)),slower_inputs=int(np.sum(baseline<current)),
                    matched_inputs=int(np.count_nonzero(qualified)),
                    matched_full_p95_ms=percentile(baseline[qualified],95) if np.any(qualified) else None,
                    matched_search_p95_ms=percentile(current[qualified],95) if np.any(qualified) else None))
    return summaries,comparison,orders


def verify(data, out):
    items,rows,meta = load(data)
    problem.prepare(items)
    index = {(r["index"],r["mode"],r["repeat"]):r for r in rows}
    cache = {}
    audits = []
    for row in rows:
        i,mode,rep = row["index"], row["mode"], row["repeat"]
        replay = check_row(row,items[i])
        if mode!="full" and (i,mode) not in cache:
            cache[i,mode] = problem.prefix(items[i],mode=mode)
        audits.append(compare(row,index[i,"full",rep],items[i],cache.get((i,mode)),replay))
    summary,pairs,orders = summarize(items,index,{(r["index"],r["mode"],r["repeat"]):r for r in audits})
    out.mkdir(parents=True,exist_ok=True)
    for name,records in (("per_request",audits),("summary",summary),("paired",pairs),("by_order",orders)):
        write_csv(out/(name+".csv"),records)
    outcome = Counter(r["result"] for r in audits)
    def maximum(key):
        return max((r[key] for r in audits if r[key] is not None),default=None)
    screened = [r for r in audits if r["mode"]!="full"]
    report = dict(inputs=len(items),timed_requests=len(rows),matched=outcome["matched"],
                  screened_comparisons=len(screened),screened_matches=sum(r["result"]=="matched" for r in screened),
                  incomplete=outcome["incomplete"],disagreement=outcome["disagreement"],
                  exact_horizons=sum(r["matches_horizon"] and r["complete_pair"] for r in audits),
                  exact_queue_matches=sum(r["exact_queue"] and r["complete_pair"] for r in audits),
                  max_objective_delta=maximum("max_objective_delta"),max_queue_delta=maximum("max_queue_delta"),
                  max_raw_control_delta=maximum("max_raw_control_delta"),
                  max_physical_replay_error=maximum("max_physical_replay_error"),
                  valid_suffix_comparisons=sum(x["valid_suffix_comparisons"] for x in audits),
                  invalid_suffix_bounds=sum(x["invalid_suffix_bounds"] for x in audits),
                  unresolved_suffix_comparisons=sum(x["unresolved_suffix_comparisons"] for x in audits),
                  native_status_counts=dict(Counter(c["status"] for r in rows for c in r["candidates"])),
                  archive_sha256=meta["archive_sha256"])
    (out/"audit.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report))
    if outcome["disagreement"] or report["invalid_suffix_bounds"]:
        raise ArithmeticError("Prespecified equivalence or lower-bound checks failed; see per_request.csv")
