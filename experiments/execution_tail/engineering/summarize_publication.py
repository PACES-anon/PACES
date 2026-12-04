"""Extract publication numbers from verified execution-tail artifacts only.

This is an offline engineering/report helper, outside the numerical registry.
It never invokes a solver or changes a measured archive. Its output preserves
per-budget/order contrasts; pooled values cannot erase a regressed order.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
EXPECTED_EPISODES = {"development":512, "confirmation":256, "immediate":192, "measured":768}
CANDIDATES = tuple(f"candidate_{index:02d}" for index in range(6))
ARMS = ("fixed_refined", "previous_paces", "full", "paces")
GROUP_FIELDS = ("episodes", "submitted_requests", "strict_successes", "physical_exits",
                "applied_violation_episodes", "invalid_requests", "full_duration_cost",
                "requests_above_50_ms", "requests_above_100_ms", "first_requests",
                "first_requests_above_5_ms", "first_valid_requests", "first_on_time_requests",
                "p50_ms", "p95_ms", "p99_ms", "max_ms", "first_p50_ms", "first_p95_ms", "first_p99_ms", "first_max_ms")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def change(new, old):
    return 100.*(new/old-1.) if new is not None and old not in (None, 0.) else None


def gap_closure(old, new):
    return 100.*(old-new)/old if old is not None and old > 0. and new is not None else None


def unique(rows, **filters):
    matched = [row for row in rows if all(row[key] == value for key,value in filters.items())]
    if len(matched) != 1:
        raise ValueError(f"Expected one complete matched row for {filters}, found {len(matched)}")
    return matched[0]


def csv_rows(path):
    with Path(path).open(newline="") as stream:
        return list(csv.DictReader(stream))


def number(value):
    return None if value in (None, "", "None") else float(value)


def component_rows(data, kind):
    return [{**row, "budget_ms":int(row["budget_ms"]),
             **{key:number(row[key]) for key in ("mean_ms","median_ms","p95_ms","p99_ms","max_ms")},
             "known_requests":int(row["known_requests"])}
            for row in csv_rows(data/kind/"report/latency_components.csv")]


def quantile(values, percentile):
    """NumPy's linear sample percentile, independently recomputed without solvers."""
    ordered=sorted(values)
    if not ordered:
        return None
    offset=(len(ordered)-1)*percentile/100.
    low,high=math.floor(offset),math.ceil(offset)
    return ordered[low]+(ordered[high]-ordered[low])*(offset-low)


def exact_or_close(left, right):
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(exact_or_close(v, right[k]) for k, v in left.items())
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        return len(left) == len(right) and all(exact_or_close(a, b) for a, b in zip(left, right))
    if isinstance(left, float) or isinstance(right, float):
        return (isinstance(left, (int, float)) and isinstance(right, (int, float))
                and math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12))
    return left == right


def raw_episode(episode):
    """Retain failed first requests and distinguish actual from scheduled install."""
    plans = episode["plans"]
    submitted = [p for p in plans if p["delivery_status"] != "busy"]
    if any(not isinstance(p.get("wall_ns"), (int, float)) or not math.isfinite(p["wall_ns"])
           or p["wall_ns"] < 0 for p in submitted):
        raise ValueError("Every submitted raw request must retain finite wall time")
    by_cycle = {p["cycle"]:p for p in plans}
    if len(by_cycle) != len(plans):
        raise ValueError("Duplicate release cycle")
    installs = {}
    for event in episode["installed"]:
        cycle, tick = event["cycle"], event["tick"]
        if cycle in installs or cycle not in by_cycle:
            raise ValueError("Duplicate or unknown actual installation")
        plan = by_cycle[cycle]
        if tick != plan.get("scheduled_install_tick") or tick < plan["release_tick"] or plan["delivery_status"] != "on_time":
            raise ValueError("Actual installation disagrees with scheduled on-time queue")
        installs[cycle] = tick-plan["release_tick"]
    first = plans[0] if plans else {}
    known = first.get("cycle") == 0 and first.get("release_tick") == 0 and first.get("wall_ns") is not None
    scheduled = [(p["scheduled_install_tick"]-p["release_tick"]) for p in plans if p.get("scheduled_install_tick") is not None]
    return {key:episode[key] for key in ("phase", "cohort", "condition", "case_id", "start_id", "budget_ms", "mode",
                                        "success", "completed", "exit", "observed_cost", "invalid_requests", "applied_violating_motor_samples")} | {
        "latencies_ms":[p["wall_ns"]*1e-6 for p in submitted],
        "valid":sum("error" not in p for p in submitted),
        "first_ms":first["wall_ns"]*1e-6 if known else None,
        "first_valid":known and "error" not in first,
        "first_on_time":known and first.get("delivery_status") == "on_time",
        "first_scheduled_tick":first["scheduled_install_tick"]-first["release_tick"] if known and first.get("scheduled_install_tick") is not None else None,
        "first_actual_tick":installs.get(0), "scheduled_ticks":scheduled, "actual_ticks":list(installs.values()),
        "gc_records":[{key:p.get(key) for key in ("gc_collections", "gc_generation_ns", "gc_collection_ns",
                         "gc_collected_objects", "gc_uncollectable_objects")} for p in submitted]}


def raw_group(rows):
    values = [v for row in rows for v in row["latencies_ms"]]
    first = [row["first_ms"] for row in rows if row["first_ms"] is not None]
    actual_first = [row["first_actual_tick"] for row in rows if row["first_actual_tick"] is not None]
    scheduled_first = [row["first_scheduled_tick"] for row in rows if row["first_scheduled_tick"] is not None]
    gc_records = [r for row in rows for r in row["gc_records"]]
    known_gc = [r for r in gc_records if isinstance(r["gc_collections"], list) and len(r["gc_collections"]) == 3
                and isinstance(r["gc_generation_ns"], list) and len(r["gc_generation_ns"]) == 3]
    histogram = lambda sequence:dict(sorted(Counter(str(value) for value in sequence).items()))
    return {"episodes":len(rows), "submitted_requests":len(values), "valid_requests":sum(r["valid"] for r in rows),
        "strict_successes":sum(r["success"] for r in rows), "physical_exits":sum(r["exit"] is not None for r in rows),
        "applied_violation_episodes":sum(r["applied_violating_motor_samples"] > 0 for r in rows),
        "invalid_requests":sum(r["invalid_requests"] for r in rows),
        "full_duration_cost":sum(r["observed_cost"] for r in rows) if all(r["completed"] for r in rows) else None,
        "requests_above_50_ms":sum(v > 50 for v in values), "requests_above_100_ms":sum(v > 100 for v in values),
        **{name+"_ms":quantile(values, q) for name,q in (("p50",50),("p95",95),("p99",99),("max",100))},
        "first_requests":len(rows), "first_request_known_count":len(first), "first_request_unknown_count":len(rows)-len(first),
        "first_requests_above_5_ms":sum(v > 5 for v in first),
        "first_valid_requests":sum(r["first_valid"] for r in rows), "first_on_time_requests":sum(r["first_on_time"] for r in rows),
        **{"first_"+name+"_ms":quantile(first, q) for name,q in (("p50",50),("p95",95),("p99",99),("max",100))},
        "first_installed_requests":len(actual_first), "first_install_delay_ticks":histogram(actual_first),
        "first_scheduled_requests":len(scheduled_first), "first_scheduled_delay_ticks":histogram(scheduled_first),
        "all_install_delay_ticks":histogram(v for r in rows for v in r["actual_ticks"]),
        "all_scheduled_delay_ticks":histogram(v for r in rows for v in r["scheduled_ticks"]),
        "gc_known_requests":len(known_gc), "requests_with_gc":sum(any(r["gc_collections"]) for r in known_gc),
        "gc_collections_by_generation":[sum(r["gc_collections"][g] for r in known_gc) for g in range(3)],
        "gc_ms_by_generation":[sum(r["gc_generation_ns"][g] for r in known_gc)*1e-6 for g in range(3)],
        "gc_total_ms":sum(r["gc_collection_ns"] for r in known_gc)*1e-6}


def raw_campaign(directory, manifest):
    rows, identities = [], set()
    for shard in manifest["archives"]:
        with gzip.open(directory/shard["file"], "rt") as stream:
            for line in stream:
                row = raw_episode(json.loads(line))
                identity = tuple(row[k] for k in ("phase", "budget_ms", "mode", "case_id"))
                if identity in identities:
                    raise ValueError("Duplicate raw episode identity")
                identities.add(identity)
                rows.append(row)
    kind = manifest["kind"]
    modes = CANDIDATES+("fixed_refined", "previous_paces") if kind == "development" else ARMS
    cohort = "development" if kind in ("development", "confirmation") else "retained"
    starts = [r["start_id"] for r in manifest["frozen_inputs"]["starts"] if r["cohort"] == cohort]
    expected = {(phase, budget, mode, start+"_"+condition)
                for phase in (("primary",) if kind == "immediate" else ("primary", "reverse"))
                for budget in ((0,) if kind == "immediate" else (50, 100))
                for mode in modes for start in starts for condition in ("nominal", "gust")}
    if identities != expected or len(rows) != EXPECTED_EPISODES[kind]:
        raise ValueError("Raw campaign census differs from every registered arm/start/order/budget")
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["budget_ms"], row["mode"])].append(row)
    output = [{"phase":phase, "budget_ms":budget, "mode":mode, **raw_group(items)}
              for (phase, budget, mode), items in sorted(groups.items())]
    return {"groups":output, "cost_episodes":[{key:r[key] for key in
                ("phase", "budget_ms", "mode", "case_id", "completed", "observed_cost", "latencies_ms")} for r in rows],
            "modes":{mode:raw_group([r for r in rows if r["mode"] == mode]) |
                {"mode":mode, "groups":[r for r in output if r["mode"] == mode]} for mode in modes}}


def validate_archives(directory, manifest):
    filenames = [item["file"] for item in manifest["archives"]]
    if len(set(filenames)) != len(filenames) or set(filenames) != {p.name for p in directory.glob("episodes-*.jsonl.gz")}:
        raise ValueError("Duplicate, missing or unregistered measured shard")
    for archive in manifest["archives"]:
        if digest(directory/archive["file"]) != archive["sha256"]:
            raise ValueError("Changed measured shard: "+str(directory/archive["file"]))


def validate_development(selection, raw):
    frontier = selection["frontier"]
    if len(frontier) != 6 or {r["mode"] for r in frontier} != set(CANDIDATES):
        raise ValueError("All six registered configurations must remain in development")
    rows = []
    base = {k:v for k,v in selection["config"].items() if k not in ("bound_engine", "stop_on_exclusion")}
    registry = [base | {"bound_engine":engine, "stop_on_exclusion":stop}
                for engine in ("reference", "prepared", "specialized") for stop in (False, True)]
    for index, mode in enumerate(CANDIDATES):
        saved = unique(frontier, mode=mode)
        if saved["config"] != registry[index]:
            raise ValueError("Development configuration registry/order changed")
        actual = raw["modes"][mode]
        validate_summary_groups(saved["groups"], actual["groups"])
        for key in GROUP_FIELDS:
            if not exact_or_close(saved[key], actual[key]):
                raise ValueError("Development summary disagrees with raw records: "+key)
        rows.append(actual | {"config":registry[index]})
    quality = lambda row:(-row["strict_successes"], row["physical_exits"], row["applied_violation_episodes"], row["invalid_requests"])
    best = min(map(quality, rows))
    candidates = [r for r in rows if quality(r) == best and r["full_duration_cost"] is not None]
    if not candidates:
        raise ValueError("No complete best-quality development candidate")
    cost = min(r["full_duration_cost"] for r in candidates)
    candidates = [r for r in candidates if r["full_duration_cost"] <= 1.0001*cost]
    exceedances = lambda row:max(g["first_requests_above_5_ms"] for g in row["groups"])
    best = min(map(exceedances, candidates))
    candidates = [r for r in candidates if exceedances(r) == best]
    for key in ("first_p95_ms", "p95_ms", "p99_ms", "max_ms"):
        worst = lambda row:max(g[key] for g in row["groups"])
        best = min(map(worst, candidates))
        candidates = [r for r in candidates if worst(r) <= best+1e-6*max(1., abs(best))]
    winner = min(candidates, key=lambda row:CANDIDATES.index(row["mode"]))
    saved = [r for r in frontier if r.get("selected")]
    if len(saved) != 1 or saved[0]["mode"] != winner["mode"] or winner["config"] != selection["config"]:
        raise ValueError("Frozen winner does not follow development alone")
    if {r["mode"] for r in selection["anchors"]} != {"fixed_refined", "previous_paces"}:
        raise ValueError("Missing independent development anchors")
    for saved in selection["anchors"]:
        validate_summary_groups(saved["groups"], raw["modes"][saved["mode"]]["groups"])
    return winner["mode"]


def validate_summary_groups(saved, actual):
    identity = lambda row:(row["phase"], row["budget_ms"])
    if len(saved) != len(actual) or {identity(row) for row in saved} != {identity(row) for row in actual}:
        raise ValueError("Missing order/budget group")
    for row in saved:
        expected = unique(actual, phase=row["phase"], budget_ms=row["budget_ms"])
        if any(not exact_or_close(row[key], expected[key]) for key in GROUP_FIELDS):
            raise ValueError("Summary group disagrees with raw observations")


def validate_confirmation(saved, selection, selection_hash, manifest_hash, raw):
    if (saved["selection_sha256"] != selection_hash or saved["manifest_sha256"] != manifest_hash
            or saved["sources"] != selection["sources"] or saved["config"] != selection["config"]
            or saved.get("selection_changed") is not False):
        raise ValueError("Confirmation changed or does not match the frozen selection")
    if set(saved["arms"]) != set(ARMS):
        raise ValueError("Confirmation omits a registered arm")
    for mode in ARMS:
        validate_summary_groups(saved["arms"][mode]["groups"], raw["modes"][mode]["groups"])
    expected_passes = []
    if len(saved["competitive_checks"]) != 2 or {r["anchor"] for r in saved["competitive_checks"]} != {"fixed_refined", "previous_paces"}:
        raise ValueError("Confirmation omits an independent anchor")
    for anchor in saved["competitive_checks"]:
        expected = []
        if len(anchor["groups"]) != 4 or {(r["phase"], r["budget_ms"]) for r in anchor["groups"]} != {
                (phase, budget) for phase in ("primary", "reverse") for budget in (50, 100)}:
            raise ValueError("Confirmation omits an order/budget")
        for row in anchor["groups"]:
            new = unique(raw["modes"]["paces"]["groups"], phase=row["phase"], budget_ms=row["budget_ms"])
            old = unique(raw["modes"][anchor["anchor"]]["groups"], phase=row["phase"], budget_ms=row["budget_ms"])
            for record, actual in ((row["new"], new), (row["anchor"], old)):
                if any(not exact_or_close(record[key], actual[key]) for key in GROUP_FIELDS):
                    raise ValueError("Confirmation gate metrics differ from raw observations")
            costs = new["full_duration_cost"], old["full_duration_cost"]
            checks = {"quality_safety_no_worse":new["strict_successes"] >= old["strict_successes"] and all(new[k] <= old[k] for k in ("physical_exits", "applied_violation_episodes", "invalid_requests")),
                "executed_cost_within_point_zero_one_percent":all(v is not None and math.isfinite(v) for v in costs) and costs[0] <= 1.0001*costs[1],
                "first_above_5_ms_no_more":new["first_requests_above_5_ms"] <= old["first_requests_above_5_ms"],
                "first_p95_no_worse":new["first_p95_ms"] <= old["first_p95_ms"]+1e-6,
                "overall_p95_no_worse":new["p95_ms"] <= old["p95_ms"]+1e-6}
            if row["checks"] != checks or row["joint_gate_passed"] != all(checks.values()):
                raise ValueError("Confirmation gate result changed")
            expected.append(all(checks.values()))
        if anchor["joint_gate_passed"] != all(expected):
            raise ValueError("Confirmation anchor gate changed")
        expected_passes.append(all(expected))
    if saved["confirmation_passed"] != all(expected_passes):
        raise ValueError("Confirmation overall gate changed")
    # A correctly recorded failure is valid evidence and never reselects.
    return saved


def validate_report_groups(report, raw, tails):
    first_rows = report["first_request_stats"]
    if len(first_rows) != len(raw["groups"]) or len(tails) != len(raw["groups"]):
        raise ValueError("Report omits an all-condition first/tail group")
    for group in raw["groups"]:
        labels = {key:group[key] for key in ("phase", "budget_ms", "mode")}
        first = unique(first_rows, **labels)
        mapping = {key:key for key in ("episodes", "first_requests", "first_request_known_count", "first_request_unknown_count",
                   "first_valid_requests", "first_on_time_requests", "first_requests_above_5_ms", "first_installed_requests",
                   "first_scheduled_requests", "first_install_delay_ticks", "all_install_delay_ticks")}
        mapping.update(first_scheduled_install_delay_ticks="first_scheduled_delay_ticks")
        mapping.update({f"first_request_{key}_ms":f"first_{key}_ms" for key in ("p50", "p95", "p99", "max")})
        if any(not exact_or_close(first[key], group[raw_key]) for key, raw_key in mapping.items()):
            raise ValueError("First-request report differs from raw cycle0/actual installation evidence")
        tail = unique(tails, **{"pass":group["phase"], "budget_ms":group["budget_ms"], "mode":group["mode"]})
        mapping = {"requests":"submitted_requests", "valid_requests":"valid_requests",
                   "requests_above_50_ms":"requests_above_50_ms", "requests_above_100_ms":"requests_above_100_ms"}
        mapping.update({f"wall_ms_{key}":f"{key}_ms" for key in ("p50", "p95", "p99", "max")})
        if any(not exact_or_close(tail[key], group[raw_key]) for key, raw_key in mapping.items()):
            raise ValueError("All-request tail table differs from raw requests")


def validate_cost_report(report, raw):
    index = {(r["phase"], r["budget_ms"], r["mode"], r["case_id"]):r for r in raw["cost_episodes"]}
    def members_for(phase, budget, mode):
        return [r for r in raw["cost_episodes"] if (r["budget_ms"], r["mode"]) == (budget, mode)
                and (phase == "pooled" or r["phase"] == phase)]
    def point(phase, budget, new, old):
        members = members_for(phase, budget, new)
        complete = [(r, index[(r["phase"], budget, old, r["case_id"])]) for r in members
                    if r["completed"] and index[(r["phase"], budget, old, r["case_id"])]["completed"]]
        return change(sum(a["observed_cost"] for a,b in complete), sum(b["observed_cost"] for a,b in complete)), len(complete), len(members)-len(complete)
    for row in report.get("relative_cost", []):
        value, count, excluded = point(row["phase"], row["budget_ms"], row["mode"], "fixed_refined")
        if not exact_or_close(row["paired_sum_cost_change_percent"], value):
            raise ValueError("Executed-cost report differs from paired raw completed episodes")
    for row in report.get("paired", []):
        if row["condition"] != "all":
            continue
        value, count, excluded = point(row["phase"], row["budget_ms"], "paces", row["comparator"])
        if (not exact_or_close(row["paired_sum_cost_change_percent"], value)
                or row["paired_complete_cost_cases"] != count or row["incomplete_cost_exclusions"] != excluded):
            raise ValueError("Paired cost point or incomplete-case denominator differs from raw episodes")
        def p95(mode):
            if row["phase"] != "pooled":
                return unique(raw["groups"], phase=row["phase"], budget_ms=row["budget_ms"], mode=mode)["p95_ms"]
            return quantile([v for r in members_for(row["phase"], row["budget_ms"], mode) for v in r["latencies_ms"]], 95)
        if not exact_or_close(row["paces_p95_ms"], p95("paces")) or not exact_or_close(row["comparator_p95_ms"], p95(row["comparator"])):
            raise ValueError("Paired P95 report differs from all raw submitted requests")


def validate_first_csv(path, expected):
    saved = csv_rows(path)
    if len(saved) != len(expected):
        raise ValueError("First-request CSV group census differs")
    for actual in expected:
        row = unique(saved, phase=actual["phase"], mode=actual["mode"], budget_ms=str(actual["budget_ms"]))
        for key, value in actual.items():
            text = row[key]
            parsed = json.loads(text) if isinstance(value, dict) else number(text) if value is None or isinstance(value, (float, int)) else text
            if not exact_or_close(parsed, value):
                raise ValueError("First-request CSV differs from raw-verified first-request report")


def validate_same_input_raw(path, proof):
    groups = defaultdict(list)
    pairs = 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            pairs += 1
            for mode in ("full", "previous_paces", "paces"):
                result = row[mode]
                groups[(row["timing_order"], mode)].append({
                    "first":row["sample"]["cycle"] == 0,
                    **{key:result.get(field) for key, field in (("wall_ms", "wall_ns"), ("thread_cpu_ms", "thread_cpu_ns"),
                        ("certificate_ms", "certificate_ns"), ("gc_collection_ms", "gc_collection_ns"))},
                    "gc_collections":result.get("gc_collections"), "valid":"error" not in result})
    if pairs != proof["pairs"] or len(groups) != len(proof["timing_by_order"]):
        raise ValueError("Same-input raw pass/arm census differs")
    for (order, mode), rows in groups.items():
        saved = unique(proof["timing_by_order"], order=order, mode=mode)
        if saved["requests"] != len(rows) or saved["valid_requests"] != sum(r["valid"] for r in rows):
            raise ValueError("Same-input raw request counts differ")
        for metric in ("wall_ms", "thread_cpu_ms", "certificate_ms", "gc_collection_ms", "first_wall_ms"):
            values = [r["wall_ms" if metric == "first_wall_ms" else metric]*1e-6 for r in rows
                      if (metric != "first_wall_ms" or r["first"])
                      and r["wall_ms" if metric == "first_wall_ms" else metric] is not None]
            actual = {"count":len(values), "total":sum(values) if values else None,
                      **{key:quantile(values, p) for key,p in (("p50",50),("p95",95),("p99",99),("max",100))}}
            if not exact_or_close(saved[metric], actual):
                raise ValueError("Same-input raw timing/first request quantiles differ")
        for threshold in (50, 100):
            if saved[f"requests_above_{threshold}_ms"] != sum(r["wall_ms"] > threshold*1e6 for r in rows):
                raise ValueError("Same-input raw deadline counts differ")
        if saved["first_requests"] != sum(r["first"] for r in rows) or saved["first_requests_above_5_ms"] != sum(r["first"] and r["wall_ms"] > 5e6 for r in rows):
            raise ValueError("Same-input raw first-request counts differ")
        known = [r for r in rows if isinstance(r["gc_collections"], list) and len(r["gc_collections"]) == 3]
        if saved["gc_known_requests"] != len(known) or saved["gc_collections_by_generation"] != [sum(r["gc_collections"][g] for r in known) for g in range(3)]:
            raise ValueError("Same-input raw GC population differs")
    return {"pairs":pairs, "requests":sum(map(len, groups.values())), "groups":len(groups),
            "raw_timings_first_requests_gc_verified":True}


def tail_rows(data, kind):
    """Cross-check every all-request table tail against saved episode latencies."""
    rows=csv_rows(data/kind/"report/closed_loop_tail_distribution.csv")
    episodes=csv_rows(data/kind/"report/episodes.csv")
    seen=set()
    for row in rows:
        for key in ("budget_ms","requests","valid_requests","requests_above_50_ms","requests_above_100_ms"):
            row[key]=int(row[key])
        for key in ("wall_ms_p50","wall_ms_p95","wall_ms_p99","wall_ms_max"):
            row[key]=number(row[key])
        key=(row["pass"],row["budget_ms"],row["mode"])
        if key in seen:
            raise ValueError("Duplicate tail group")
        seen.add(key)
        members=[record for record in episodes if
                 (record["phase"],int(record["budget_ms"]),record["mode"])==key]
        values=[value for record in members for value in json.loads(record["latencies_ms"])]
        if (len(values)!=row["requests"] or row["valid_requests"]!=sum(int(record["valid"]) for record in members)
                or any(not math.isfinite(value) or value<0. for value in values)):
            raise ValueError("Tail table does not retain every submitted episode latency")
        for statistic,percentile in (("p50",50),("p95",95),("p99",99),("max",100)):
            actual=quantile(values,percentile)
            saved=row["wall_ms_"+statistic]
            if ((actual is None)!=(saved is None) or
                    actual is not None and not math.isclose(actual,saved,rel_tol=1e-12,abs_tol=1e-12)):
                raise ValueError("Tail table quantile differs from episode observations")
        for deadline in (50,100):
            if row[f"requests_above_{deadline}_ms"]!=sum(value>deadline for value in values):
                raise ValueError("Tail table deadline count differs from episode observations")
    expected={(record["phase"],int(record["budget_ms"]),record["mode"]) for record in episodes}
    if seen != expected:
        raise ValueError("Tail table omits an episode group")
    return rows


def statistic_contrast(new, old):
    return {statistic:{"new":new[statistic],"comparator":old[statistic],
                       "new_minus_comparator":new[statistic]-old[statistic]
                           if new[statistic] is not None and old[statistic] is not None else None,
                       "change_percent":change(new[statistic],old[statistic])}
            for statistic in ("p50","p95","p99","max")}


def deadline_contrast(new, old):
    result={"new_requests":new["requests"],"comparator_requests":old["requests"]}
    for threshold in (50,100):
        key=f"requests_above_{threshold}_ms"
        new_rate=100.*new[key]/new["requests"] if new["requests"] else None
        old_rate=100.*old[key]/old["requests"] if old["requests"] else None
        result[key]={"new":new[key],"comparator":old[key],"new_minus_comparator":new[key]-old[key],
                     "new_percent_all_submitted":new_rate,"comparator_percent_all_submitted":old_rate,
                     "percentage_point_change":new_rate-old_rate if new_rate is not None and old_rate is not None else None}
    return result


def tail_contrast(new, old):
    return {"wall_ms":statistic_contrast({key:new["wall_ms_"+key] for key in ("p50","p95","p99","max")},
                                        {key:old["wall_ms_"+key] for key in ("p50","p95","p99","max")}),
            "deadline_counts":deadline_contrast(new,old)}


def tail_stability(passes):
    result={}
    for comparator in ("full","previous_paces"):
        summary={}
        for statistic in ("p50","p95","p99","max"):
            deltas=[row["all_quantile_contrasts"][comparator]["wall_ms"][statistic]["new_minus_comparator"] for row in passes]
            complete=len(deltas)==4 and all(value is not None for value in deltas)
            summary[statistic]={"passes":len(deltas),"strictly_lower_every_pass":complete and all(value<0. for value in deltas),
                                "no_worse_every_pass":complete and all(value<=0. for value in deltas),
                                "new_minus_comparator_ms_span":[min(deltas),max(deltas)] if complete else None}
        for deadline in (50,100):
            key=f"requests_above_{deadline}_ms"
            deltas=[row["deadline_contrasts"][comparator][key]["new_minus_comparator"] for row in passes]
            summary[key]={"new_total":sum(row["arms"]["paces"][key] for row in passes),
                          "comparator_total":sum(row["arms"][comparator][key] for row in passes),
                          "no_more_every_pass":len(deltas)==4 and all(value<=0 for value in deltas),
                          "population":"Four repeated passes of the same 144 archived observations"}
        result[comparator]=summary
    return result


def contrast(pair):
    keys = ("paces_p95_ms","comparator_p95_ms","paces_p95_change_percent",
            "paces_minus_p95_ms","paces_minus_p95_ms_low","paces_minus_p95_ms_high",
            "paired_sum_cost_change_percent","paired_sum_cost_change_percent_low","paired_sum_cost_change_percent_high",
            "paired_complete_cost_cases","incomplete_cost_exclusions")
    return {key:pair[key] for key in keys} | {
        "p95_delta_ci_below_zero":pair["paces_minus_p95_ms_high"] is not None and pair["paces_minus_p95_ms_high"] < 0.,
        "physical_cost_delta_ci_below_zero":pair["paired_sum_cost_change_percent_high"] is not None and pair["paired_sum_cost_change_percent_high"] < 0.}


def extract(data):
    data = Path(data).resolve()
    selection = read(data/"selection.json")
    accepted, raw = [], {}
    if len(selection.get("development", [])) != 1:
        raise ValueError("One interleaved development campaign is required")
    directories = [data/selection["development"][0]["data"]] + [data/kind for kind in ("confirmation", "immediate", "measured")]
    if len({directory.resolve() for directory in directories}) != 4:
        raise ValueError("Duplicate campaign evidence path")
    selection_hash = digest(data/"selection.json")
    if digest(directories[0]/"manifest.json") != selection["development"][0]["manifest_sha256"]:
        raise ValueError("Selected development manifest changed")
    for directory in directories:
        manifest, verification = read(directory/"manifest.json"), read(directory/"audit/verification.json")
        if (not verification["verified"] or verification["manifest_sha256"] != digest(directory/"manifest.json")
                or manifest["episodes"] != manifest["expected_episodes"]
                or verification["episodes"] != manifest["episodes"]
                or manifest["sources"] != selection["sources"]
                or manifest["inputs_sha256"] != selection["inputs_sha256"]
                or not all(manifest[k] for k in ("sources_unchanged","inputs_unchanged","config_unchanged","dependencies_unchanged"))):
            raise ValueError("Replay/source/census mismatch: "+str(directory))
        kind = manifest["kind"]
        if kind in raw or manifest["episodes"] != EXPECTED_EPISODES.get(kind):
            raise ValueError("Campaign kind or declared population changed")
        if kind != "development" and (manifest["selection_sha256"] != selection_hash or manifest["config"] != selection["config"]):
            raise ValueError("Post-selection campaign changed the frozen winner")
        validate_archives(directory, manifest)
        raw[kind] = raw_campaign(directory, manifest)
        if sum(g["submitted_requests"] for g in raw[kind]["groups"]) != verification["requests"]:
            raise ValueError("Raw submitted requests differ from replay census")
        accepted.append({"campaign":str(directory.relative_to(data)),"episodes":manifest["episodes"],
                         "requests":verification["requests"],"maximum_state_error":verification["maximum_state_error"],
                         "manifest_sha256":digest(directory/"manifest.json"),
                         "verification_sha256":digest(directory/"audit/verification.json"),
                         "raw_archive_sha256":{row["file"]:row["sha256"] for row in manifest["archives"]}})
    if sum(row["episodes"] for row in accepted) != 1728:
        raise ValueError("The registered closed-loop population is 1728 episodes")
    for path, expected in selection["sources"].items():
        if digest(REPO/path) != expected:
            raise ValueError("Numerical source changed: "+path)
    selected_mode = validate_development(selection, raw["development"])
    confirmation = validate_confirmation(read(data/"confirmation/confirmation.json"), selection,
        selection_hash, digest(data/"confirmation/manifest.json"), raw["confirmation"])
    proof = read(data/"same_input/summary.json")
    audit_manifest = read(data/"same_input/manifest.json")
    if (not proof["verified"] or proof["pairs"] != 576 or proof["archived_observations"] != 144
            or audit_manifest["sources"] != selection["sources"] or not audit_manifest["sources_unchanged"]
            or audit_manifest["config"] != selection["config"]):
        raise ValueError("Same-input audit lacks complete verified frozen evidence")
    if digest(data/"same_input"/audit_manifest["archive"]) != audit_manifest["archive_sha256"]:
        raise ValueError("Same-input raw archive changed")
    same_input_raw_check = validate_same_input_raw(data/"same_input"/audit_manifest["archive"], proof)
    reports = {kind:read(data/kind/"report/all.json") for kind in EXPECTED_EPISODES}
    for kind, report in reports.items():
        if (report["input_manifest_sha256"] != digest(data/kind/"manifest.json")
                or report["report_source_sha256"] != digest(HERE/"report.py")):
            raise ValueError("Report does not match current verified evidence: "+kind)
        if kind in ("immediate", "measured") and (report["identity_audit"]["manifest_sha256"] != digest(data/"same_input/manifest.json")
                or report["identity_audit"]["summary"] != proof):
            raise ValueError("Report does not match verified same-input evidence: "+kind)
    measured = reports["measured"]
    components = component_rows(data,"measured")
    tails = {kind:tail_rows(data,kind) for kind in reports}
    for kind in reports:
        validate_report_groups(reports[kind], raw[kind], tails[kind])
        validate_first_csv(data/kind/"report/first_request_stats.csv", reports[kind]["first_request_stats"])
        if kind != "development":
            validate_cost_report(reports[kind], raw[kind])
    closed = []
    counts = ("episodes","submitted","valid","on_time","invalid","late","busy","success","completed",
              "raw_samples","material_raw_samples","applied_samples","refinement_fallback_requests",
              "native_kkt_converged_requests","known_candidate_qps","known_refinement_qps","qp_count_unknown_requests",
              "requests_with_gc","gc_known_requests","involuntary_switch_requests","thread_switch_known_requests",
              "scheduled","requests_above_50_ms","requests_above_100_ms","request_latency_known_count")
    for phase in ("primary","reverse"):
        for budget in (50,100):
            pairs = {mode:unique(measured["paired"],phase=phase,condition="all",budget_ms=budget,comparator=mode)
                     for mode in ("previous_paces","fixed_refined","full")}
            old_p95,new_p95,fixed_p95 = (pairs["previous_paces"]["comparator_p95_ms"],
                                       pairs["previous_paces"]["paces_p95_ms"],pairs["fixed_refined"]["comparator_p95_ms"])
            old_cost = unique(measured["relative_cost"],phase=phase,budget_ms=budget,mode="previous_paces")
            new_cost = unique(measured["relative_cost"],phase=phase,budget_ms=budget,mode="paces")
            work = {}
            timing_components = {}
            for mode in ("fixed_refined","previous_paces","full","paces"):
                groups = [row for row in measured["grouped"] if row["phase"]==phase and row["budget_ms"]==budget and row["mode"]==mode]
                if len(groups) != 2:
                    raise ValueError("Missing nominal/gust subgroup")
                work[mode] = {key:sum(row[key] for row in groups) for key in counts}
                timing_components[mode] = {row["component"]:{key:row[key] for key in ("known_requests","mean_ms","median_ms","p95_ms","p99_ms","max_ms")}
                    for row in components if row["phase"]==phase and row["budget_ms"]==budget and row["mode"]==mode}
            tail_arms = {mode:unique(tails["measured"], **{"pass":phase,"budget_ms":budget,"mode":mode})
                         for mode in ("fixed_refined","previous_paces","full","paces")}
            closed.append({"phase":phase,"budget_ms":budget,"new_vs_old":contrast(pairs["previous_paces"]),
                           "new_vs_fixed":contrast(pairs["fixed_refined"]),"new_vs_full":contrast(pairs["full"]),
                           "absolute_p95_gap_to_fixed_ms":{"previous":old_p95-fixed_p95,"new":new_p95-fixed_p95,
                               "gap_reduction_percent":gap_closure(old_p95-fixed_p95,new_p95-fixed_p95)},
                           "physical_cost_excess_over_fixed_percent":{"previous":old_cost["paired_sum_cost_change_percent"],
                               "new":new_cost["paired_sum_cost_change_percent"],
                               "gap_reduction_percent":gap_closure(old_cost["paired_sum_cost_change_percent"],new_cost["paired_sum_cost_change_percent"])},
                           "work_and_failure_counts":work,"timing_components":timing_components,
                           "all_request_wall_tails":tail_arms,
                           "all_request_tail_contrasts":{mode:tail_contrast(tail_arms["paces"],tail_arms[mode])
                                                         for mode in ("previous_paces","fixed_refined","full")}})
    same_input=[]
    for phase in dict.fromkeys(row["order"] for row in proof["timing_by_order"]):
        groups={mode:unique(proof["timing_by_order"],order=phase,mode=mode) for mode in ("full","previous_paces","paces")}
        pairs={component:unique(proof["repeat_sensitivity"]["per_pass"],**{"pass":phase,"component":component})
               for component in ("wall_ns","thread_cpu_ns","certificate_ns")}
        changes={metric:{"new_vs_full_percent":change(groups["paces"][metric]["p95"],groups["full"][metric]["p95"]),
                         "new_vs_old_percent":change(groups["paces"][metric]["p95"],groups["previous_paces"][metric]["p95"])}
                 for metric in ("wall_ms","thread_cpu_ms","certificate_ms")}
        tail_changes = {mode:{metric:statistic_contrast(groups["paces"][metric],groups[mode][metric])
                              for metric in ("wall_ms","thread_cpu_ms","certificate_ms","gc_collection_ms")}
                        for mode in ("full","previous_paces")}
        deadline_changes = {mode:deadline_contrast(groups["paces"],groups[mode])
                            for mode in ("full","previous_paces")}
        same_input.append({"pass":phase,"arms":groups,"p95_contrasts":changes,
                           "all_quantile_contrasts":tail_changes,"deadline_contrasts":deadline_changes,
                           "first_request_contrasts":{mode:{"wall_ms":statistic_contrast(groups["paces"]["first_wall_ms"],groups[mode]["first_wall_ms"]),
                                "new_requests":groups["paces"]["first_requests"], "comparator_requests":groups[mode]["first_requests"],
                                "new_above_5_ms":groups["paces"]["first_requests_above_5_ms"],
                                "comparator_above_5_ms":groups[mode]["first_requests_above_5_ms"]}
                                for mode in ("full", "previous_paces")},
                           "new_vs_full_paired_start_intervals":pairs})
    result={"schema":3,"selected_config":selection["config"],"selected_mode":selected_mode,
            "development_competitive_checks":selection["competitive_checks"],
            "confirmation":confirmation,
            "source_hashes":len(selection["sources"]),"numerical_source_hashes":selection["sources"],
            "development_selection_rule":selection["selection_rule"],
            "development_frontier":[{k:v for k,v in row.items() if k != "data"} for row in selection["frontier"]],
            "development_anchors":[{k:v for k,v in row.items() if k != "data"} for row in selection["anchors"]],
            "accepted_campaigns":accepted,
            "closed_loop_episodes":sum(row["episodes"] for row in accepted),
            "closed_loop_requests":sum(row["requests"] for row in accepted),
            "expected_scheduled_releases":34560,
            "maximum_replay_state_error":max(row["maximum_state_error"] for row in accepted),
            "measured_comparisons":closed,"immediate_comparisons":[row for row in reports["immediate"]["paired"] if row["condition"]=="all"],
            "closed_loop_worst_order_tail":measured["worst_order_tail"],
            "closed_loop_all_request_tails":tails,
            "first_request_statistics":{kind:report["first_request_stats"] for kind,report in reports.items()},
            "raw_verified_first_tails_gc_installation":{kind:value["groups"] for kind,value in raw.items()},
            "same_input_counts":{key:proof[key] for key in ("verified","archived_observations","unique_input_hashes","pairs","expected_pairs",
                "unresolved","bitwise_matches","source_replay_bitwise_matches","old_backend_regression_bitwise_matches",
                "excluded_candidate_checks","excluded_candidate_failures","maximum_positive_bound_excess")},
            "same_input_passes":same_input,"repeat_sensitivity":proof["repeat_sensitivity"],
            "same_input_raw_timing_verification":same_input_raw_check,
            "same_input_descriptive_tail_stability":tail_stability(same_input),
            "provenance":{"selection_sha256":digest(data/"selection.json"),"audit_manifest_sha256":digest(data/"same_input/manifest.json"),
                          "confirmation_sha256":digest(data/"confirmation/confirmation.json"),
                          "confirmation_report_sha256":digest(data/"confirmation/report/all.json"),
                          "development_report_sha256":digest(directories[0]/"report/all.json"),
                          "measured_report_sha256":digest(data/"measured/report/all.json"),
                          "immediate_report_sha256":digest(data/"immediate/report/all.json"),
                          "same_input_summary_sha256":digest(data/"same_input/summary.json"),
                          "same_input_raw_archive_sha256":audit_manifest["archive_sha256"],
                          "dependency_manifest_sha256":sorted({read(directory/"manifest.json")["dependency_manifest_sha256"] for directory in directories}),
                          "inputs_sha256":selection["inputs_sha256"],
                          "report_source_sha256":digest(HERE/"report.py"),
                          "tail_csv_sha256":{kind:digest(data/kind/"report/closed_loop_tail_distribution.csv") for kind in reports},
                          "episode_csv_sha256":{kind:digest(data/kind/"report/episodes.csv") for kind in reports},
                          "first_request_csv_sha256":{kind:digest(data/kind/"report/first_request_stats.csv") for kind in reports},
                          "installation_csv_sha256":{kind:digest(data/kind/"report/installation_ticks.csv") for kind in reports},
                          "extractor_sha256":digest(__file__)},
            "interpretation":{"cost":"All physical costs use the unchanged four-second evaluator and price 0.05; planner rho remains 1.",
               "statistics":"Per-start intervals retain both conditions. Four repeated passes do not create additional independent inputs.",
               "timing":"Every submitted request, including failed returns and GC pauses, contributes to P50/P95/P99/maximum and strict >50/>100 ms counts. Busy and unreached releases have no invented request latency. Component quantiles cannot be summed or subtracted; wall-minus-CPU is not exclusively descheduling. P99/maximum contrasts are descriptive; the archived cluster intervals concern P95.",
               "first_request":"All cycle0 requests including failures. >5ms denotes crossing the first physical tick, not a 50/100ms deadline. Actual installed ticks and scheduled ticks remain distinct; unknown first records are never replaced by later successes.",
               "confirmation":"Independent confirmation uses the frozen winner. Correctly recorded competitive failure remains visible and never triggers reselection or suppresses retained results.",
               "gc":"Normal cyclic GC remains enabled; observations with collections are retained. Certificate kernels/stopping change auxiliary work while preserving canonical candidate QPs/refinement/control policy. GC/switch timing association alone is not causal attribution.",
               "scope":"Previously observed retained tasks on the recorded workstation; no hardware-flight or broad SOTA dominance claim."}}
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    result=extract(args.data)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(json.dumps({"out":str(args.out),"episodes":result["closed_loop_episodes"],"same_input":result["same_input_counts"]},indent=2))


if __name__=="__main__":
    main()
