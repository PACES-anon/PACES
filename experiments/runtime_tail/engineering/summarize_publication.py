"""Extract publication numbers from verified runtime-tail artifacts only.

This is an offline engineering/report helper, outside the numerical registry.
It never invokes a solver or changes a measured archive. Its output preserves
per-budget/order contrasts; pooled values cannot erase a regressed order.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]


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
    accepted = []
    directories = [data/row["data"] for row in selection["development"]]
    directories += [data/selection["anchor_evidence"]["data"],data/"immediate",data/"measured"]
    for directory in directories:
        manifest, verification = read(directory/"manifest.json"), read(directory/"audit/verification.json")
        if (not verification["verified"] or verification["manifest_sha256"] != digest(directory/"manifest.json")
                or manifest["episodes"] != manifest["expected_episodes"]
                or verification["episodes"] != manifest["episodes"]
                or manifest["sources"] != selection["sources"]
                or manifest["inputs_sha256"] != selection["inputs_sha256"]
                or not all(manifest[k] for k in ("sources_unchanged","inputs_unchanged","config_unchanged","dependencies_unchanged"))):
            raise ValueError("Replay/source/census mismatch: "+str(directory))
        for archive in manifest["archives"]:
            if digest(directory/archive["file"]) != archive["sha256"]:
                raise ValueError("Changed measured shard: "+str(directory/archive["file"]))
        accepted.append({"campaign":str(directory.relative_to(data)),"episodes":manifest["episodes"],
                         "requests":verification["requests"],"maximum_state_error":verification["maximum_state_error"],
                         "manifest_sha256":digest(directory/"manifest.json"),
                         "verification_sha256":digest(directory/"audit/verification.json"),
                         "raw_archive_sha256":{row["file"]:row["sha256"] for row in manifest["archives"]}})
    if sum(row["episodes"] for row in accepted) != 1248:
        raise ValueError("The registered closed-loop population is 1248 episodes")
    for path, expected in selection["sources"].items():
        if digest(REPO/path) != expected:
            raise ValueError("Numerical source changed: "+path)
    proof = read(data/"same_input/summary.json")
    audit_manifest = read(data/"same_input/manifest.json")
    if (not proof["verified"] or proof["pairs"] != 576 or proof["archived_observations"] != 144
            or audit_manifest["sources"] != selection["sources"] or not audit_manifest["sources_unchanged"]
            or audit_manifest["config"] != selection["config"]):
        raise ValueError("Same-input audit lacks complete verified frozen evidence")
    if digest(data/"same_input"/audit_manifest["archive"]) != audit_manifest["archive_sha256"]:
        raise ValueError("Same-input raw archive changed")
    reports = {kind:read(data/kind/"report/all.json") for kind in ("immediate","measured")}
    for kind, report in reports.items():
        if (report["input_manifest_sha256"] != digest(data/kind/"manifest.json")
                or report["report_source_sha256"] != digest(HERE/"report.py")
                or report["identity_audit"]["manifest_sha256"] != digest(data/"same_input/manifest.json")
                or report["identity_audit"]["summary"] != proof):
            raise ValueError("Report does not match current verified evidence: "+kind)
    measured = reports["measured"]
    components = component_rows(data,"measured")
    tails = {kind:tail_rows(data,kind) for kind in reports}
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
                           "new_vs_full_paired_start_intervals":pairs})
    result={"schema":2,"selected_config":selection["config"],"development_competitive_checks":selection["competitive_checks"],
            "source_hashes":len(selection["sources"]),"numerical_source_hashes":selection["sources"],
            "development_selection_rule":selection["selection_rule"],
            "development_frontier":[{k:v for k,v in row.items() if k != "data"} for row in selection["frontier"]],
            "development_anchors":[{k:v for k,v in row.items() if k != "data"} for row in selection["anchors"]],
            "accepted_campaigns":accepted,
            "closed_loop_episodes":sum(row["episodes"] for row in accepted),
            "closed_loop_requests":sum(row["requests"] for row in accepted),
            "maximum_replay_state_error":max(row["maximum_state_error"] for row in accepted),
            "measured_comparisons":closed,"immediate_comparisons":[row for row in reports["immediate"]["paired"] if row["condition"]=="all"],
            "closed_loop_worst_order_tail":measured["worst_order_tail"],
            "closed_loop_all_request_tails":tails,
            "same_input_counts":{key:proof[key] for key in ("verified","archived_observations","unique_input_hashes","pairs","expected_pairs",
                "unresolved","bitwise_matches","source_replay_bitwise_matches","old_backend_regression_bitwise_matches",
                "excluded_candidate_checks","excluded_candidate_failures","maximum_positive_bound_excess")},
            "same_input_passes":same_input,"repeat_sensitivity":proof["repeat_sensitivity"],
            "same_input_descriptive_tail_stability":tail_stability(same_input),
            "provenance":{"selection_sha256":digest(data/"selection.json"),"audit_manifest_sha256":digest(data/"same_input/manifest.json"),
                          "measured_report_sha256":digest(data/"measured/report/all.json"),
                          "immediate_report_sha256":digest(data/"immediate/report/all.json"),
                          "same_input_summary_sha256":digest(data/"same_input/summary.json"),
                          "same_input_raw_archive_sha256":audit_manifest["archive_sha256"],
                          "dependency_manifest_sha256":sorted({read(directory/"manifest.json")["dependency_manifest_sha256"] for directory in directories}),
                          "inputs_sha256":selection["inputs_sha256"],
                          "report_source_sha256":digest(HERE/"report.py"),
                          "tail_csv_sha256":{kind:digest(data/kind/"report/closed_loop_tail_distribution.csv") for kind in reports},
                          "episode_csv_sha256":{kind:digest(data/kind/"report/episodes.csv") for kind in reports},
                          "extractor_sha256":digest(__file__)},
            "interpretation":{"cost":"All physical costs use the unchanged four-second evaluator and price 0.05; planner rho remains 1.",
               "statistics":"Per-start intervals retain both conditions. Four repeated passes do not create additional independent inputs.",
               "timing":"Every submitted request, including failed returns and GC pauses, contributes to P50/P95/P99/maximum and strict >50/>100 ms counts. Busy and unreached releases have no invented request latency. Component quantiles cannot be summed or subtracted; wall-minus-CPU is not exclusively descheduling. P99/maximum contrasts are descriptive; the archived cluster intervals concern P95.",
               "gc":"Normal cyclic GC remains enabled; observations with collections are retained. The implementation factorial changes pointer ownership and return representation while preserving the frozen forward/prepared numerical computation. GC/switch timing association alone is not causal attribution.",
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
