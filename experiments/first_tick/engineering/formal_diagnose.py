"""Read-only first-tick diagnosis with bounded raw-record retention.

One complete episode/three-arm row is decoded at a time. The retained records
contain clocks, work counts, installation schedules, cost windows and hashes;
complete state/control histories are discarded after each independent check.
No numerical module, plant or solver is imported or run.
"""
import argparse
from array import array
from collections import Counter,defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

from experiments.execution_tail.engineering import formal_diagnose as previous

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
PASSES=("primary_1","reverse_1","primary_2","reverse_2","primary_3","reverse_3")
MODES=("full","previous_paces","paces")
ARMS=("fixed_refined","previous_paces","full","paces")
CLASSES=("same_schedule","only_first_different","later_difference")


def read(path):return json.loads(Path(path).read_text())
def digest(path):return previous.digest(path)


def stream(path):
    with gzip.open(path,"rt") as handle:
        for line in handle:yield json.loads(line)


def binary_array_hash(value):
    """Float64 bytes distinguish signed zero; nonfinite archived None is tagged."""
    flattened=[]
    def append(item):
        if isinstance(item,list):
            for child in item:append(child)
        else:flattened.append(item)
    append(value)
    if any(v is None for v in flattened):
        return {"kind":"censored_json","sha256":previous.value_hash(value)}
    return {"kind":"float64_bytes","sha256":hashlib.sha256(array("d",flattened).tobytes()).hexdigest()}


def compact(record,context):
    value=previous.compact(record,context)
    identity_fields=previous.IDENTITY+("planner_time_price","converged","iteration_limit","outer_iterations","error")
    value["identity_sha256"]=previous.value_hash({key:record[key] for key in identity_fields if key in record})
    value["complete_nontiming_output_sha256"]=previous.value_hash(previous.without_timing(record))
    # Preserve exact comparisons through hashes, without repeating every
    # certificate horizon/witness in each percentile-support or peer record.
    for key in ("bound_work","excluded_horizons"):
        value["work"][key]={"sha256":previous.value_hash(value["work"][key])}
    value.pop("bound_calls",None)
    return value


def cost_record(episode):
    value=previous.recorded_cost(episode)
    for name,source in (("trajectory_sha256","states"),("applied_motors_sha256","motors")):
        hashed=binary_array_hash(episode[source])
        value[name]=hashed["sha256"]
        value[name+"_kind"]=hashed["kind"]
    for plan in episode["plans"]:
        if plan["delivery_status"]!="on_time":continue
        expected=(plan["release_tick"] if episode["immediate"] else
                  plan["release_tick"]+(plan["wall_ns"]+previous.TICK_NS-1)//previous.TICK_NS)
        if expected!=plan["scheduled_install_tick"]:
            raise ValueError("Scheduled delivery does not implement the recorded physical-tick ceiling")
    return value


def measured(source):
    snapshot=previous.verify_archives(source)
    manifest=read(source/"manifest.json")
    records=[];groups=defaultdict(list);gc_events=[];identities=set()
    for archive in manifest["archives"]:
        for episode in stream(source/archive["file"]):
            identity=tuple(episode[key] for key in ("phase","budget_ms","mode","case_id"))
            if identity in identities:raise ValueError("Duplicate measured episode")
            identities.add(identity)
            records.append(cost_record(episode))
            installed={event["cycle"]:event["tick"] for event in episode["installed"]}
            for plan in episode["plans"]:
                if plan["delivery_status"]=="busy":continue
                cycle,release=plan["cycle"],plan["release_tick"]
                context={"order":episode["phase"],**{key:episode[key] for key in
                    ("mode","budget_ms","case_id","start_id","condition")},"cycle":cycle,
                    "delivery_status":plan["delivery_status"],
                    "actual_install_delay_ticks":installed[cycle]-release if cycle in installed else None,
                    "scheduled_install_delay_ticks":plan["scheduled_install_tick"]-release
                        if plan.get("scheduled_install_tick") is not None else None}
                item=compact(plan,context)
                groups[(episode["phase"],episode["budget_ms"],episode["mode"])].append(item)
                if item["gc_known"] and any(item["gc_collections"]):gc_events.append(item)
    starts=[s["start_id"] for s in manifest["frozen_inputs"]["starts"] if s["cohort"]=="retained"]
    expected={(phase,budget,mode,start+"_"+condition) for phase in ("primary","reverse")
              for budget in (50,100) for mode in ARMS for start in starts for condition in ("nominal","gust")}
    if len(starts)!=24 or identities!=expected or len(records)!=768:
        raise ValueError("Measured archive does not cover all registered cases/orders/budgets/arms")
    summaries=[previous.group_summary(rows,{"order":order,"budget_ms":budget,"mode":mode})
               for (order,budget,mode),rows in sorted(groups.items())]
    return {"numerical_source_snapshot":snapshot,"manifest_sha256":digest(source/"manifest.json"),
        "raw_archive_sha256":{a["file"]:a["sha256"] for a in manifest["archives"]},
        "episodes":len(records),"submitted_requests":sum(map(len,groups.values())),
        "checked_motor_ticks":sum(r["motor_ticks"] for r in records),
        "maximum_cost_recomputation_error":max(abs(r["cost_recomputation_error"]) for r in records),
        "groups":summaries,"group_contrasts":previous.group_contrasts(summaries),
        "all_gc_events":sorted(gc_events,key=lambda r:r["wall_ms"],reverse=True)},records


def paired_cost(records):
    index={(r["phase"],r["budget_ms"],r["case_id"],r["mode"]):r for r in records}
    pairs=[]
    for new in records:
        if new["mode"]!="paces":continue
        old=index[(new["phase"],new["budget_ms"],new["case_id"],"previous_paces")]
        if new["initial_state_sha256"]!=old["initial_state_sha256"]:
            raise ValueError("Paired delayed episodes do not share their original state")
        n=max(len(new["delay_ticks"]),len(old["delay_ticks"]))
        a=new["delay_ticks"]+[None]*(n-len(new["delay_ticks"]))
        b=old["delay_ticks"]+[None]*(n-len(old["delay_ticks"]))
        changed=[cycle for cycle in range(n) if a[cycle]!=b[cycle]]
        category="same_schedule" if not changed else "only_first_different" if changed==[0] else "later_difference"
        complete=new["completed"] and old["completed"]
        bits=(new["trajectory_sha256_kind"]==old["trajectory_sha256_kind"]=="float64_bytes" and
              new["applied_motors_sha256_kind"]==old["applied_motors_sha256_kind"]=="float64_bytes" and
              new["trajectory_sha256"]==old["trajectory_sha256"] and
              new["applied_motors_sha256"]==old["applied_motors_sha256"] and
              array("d",[new["observed_cost"]]).tobytes()==array("d",[old["observed_cost"]]).tobytes())
        if complete and not changed and not bits:
            raise ValueError("Same complete actual-install schedule changed float64 states/motors/cost")
        labels={key:new[key] for key in ("phase","budget_ms","case_id","start_id","condition")}
        pairs.append(labels|{"class":category,"completed_new_old":[new["completed"],old["completed"]],
            "complete_cost_pair":complete,"same_schedule_complete_outputs_bitwise":bits,
            "changed_actual_install_cycles":changed,"new_delay_ticks":new["delay_ticks"],"old_delay_ticks":old["delay_ticks"],
            "new_trajectory_sha256":new["trajectory_sha256"],"old_trajectory_sha256":old["trajectory_sha256"],
            "new_motors_sha256":new["applied_motors_sha256"],"old_motors_sha256":old["applied_motors_sha256"],
            "new_observed_cost":new["observed_cost"],"old_observed_cost":old["observed_cost"],
            "full_duration_cost_delta":new["observed_cost"]-old["observed_cost"] if complete else None,
            "window_cost_delta":[a-b for a,b in zip(new["window_cost"],old["window_cost"])] if complete else None,
            "terminal_cost_delta":new["terminal_cost"]-old["terminal_cost"] if complete else None,
            "category_window_delta":{key:[a-b for a,b in zip(new["category_windows"][key],old["category_windows"][key])]
                                      for key in new["category_windows"]} if complete else None})
    if len(pairs)!=192:raise ValueError("Expected every one of the 192 delayed new/old episode pairs")
    summaries=[]
    for phase in ("primary","reverse"):
        for budget in (50,100):
            population=[r for r in pairs if (r["phase"],r["budget_ms"])==(phase,budget)]
            groups=[]
            for category in CLASSES:
                rows=[r for r in population if r["class"]==category];good=[r for r in rows if r["complete_cost_pair"]]
                groups.append({"class":category,"pairs":len(rows),"complete_cost_pairs":len(good),
                    "censored_cost_pairs":len(rows)-len(good),
                    "identical_complete_outputs":sum(r["same_schedule_complete_outputs_bitwise"] for r in good),
                    "cost_delta_sum":sum(r["full_duration_cost_delta"] for r in good),
                    "cost_delta":previous.statistics(r["full_duration_cost_delta"] for r in good),
                    "window_cost_delta_sum":[sum(r["window_cost_delta"][cycle] for r in good) for cycle in range(20)],
                    "terminal_cost_delta_sum":sum(r["terminal_cost_delta"] for r in good)})
            good=[r for r in population if r["complete_cost_pair"]]
            old_cost=sum(r["old_observed_cost"] for r in good);new_cost=sum(r["new_observed_cost"] for r in good)
            summaries.append({"phase":phase,"budget_ms":budget,"pairs":len(population),"complete_cost_pairs":len(good),
                "new_cost_sum":new_cost,"old_cost_sum":old_cost,"cost_delta_sum":new_cost-old_cost,
                "cost_change_percent":100*(new_cost/old_cost-1) if old_cost else None,"classes":groups})
    return {"pairs":pairs,"groups":summaries,"complete_pairs":sum(r["complete_cost_pair"] for r in pairs),
        "censored_pairs":sum(not r["complete_cost_pair"] for r in pairs),
        "classification":"Actual installed queues only; scheduled-but-uninstalled plans never become installation events",
        "scope":"Observed replanned closed-loop cost accounting, not an intervention or fixed-queue counterfactual"}


def same_input(source):
    snapshot=previous.verify_archives(source,same_input=True)
    manifest=read(source/"manifest.json");by_case=defaultdict(list);by_group=defaultdict(list)
    comparisons=[];paired=defaultdict(list);gc_events=[];seen=set()
    for row in stream(source/manifest["archive"]):
        sample=row["sample"];order=row["timing_order"]
        identity=(order,sample["case_id"],sample["cycle"])
        if identity in seen or order not in PASSES:raise ValueError("Duplicate or unregistered same-input row")
        seen.add(identity)
        if previous.value_hash({k:sample[k] for k in ("state","previous_controls","elapsed_stages")})!=sample["input_sha256"]:
            raise ValueError("Restored observation/complete-history input hash differs")
        context={k:sample.get(k) for k in ("case_id","cycle","input_sha256","start_id","condition")}
        context.update(order=order,solver_execution_order=row["solver_execution_order"])
        items={mode:compact(row[mode],context|{"mode":mode}) for mode in MODES}
        for mode,item in items.items():
            by_case[(sample["case_id"],sample["cycle"])].append(item);by_group[(order,mode)].append(item)
            if item["gc_known"] and any(item["gc_collections"]):gc_events.append(item)
        comparisons.append({name:row[name].get("bitwise") for name in ("comparison","old_backend_regression","source_replay")})
        paired[order].append(previous.paired(items["paces"],items["previous_paces"]))
    for records in by_case.values():
        if {(r["order"],r["mode"]) for r in records}!={(o,m) for o in PASSES for m in MODES} or len(records)!=18:
            raise ValueError("Every observed same input requires all six passes and three arms")
        if len({r["input_sha256"] for r in records})!=1:raise ValueError("Repeated case/cycle changed its input")
    groups=[previous.group_summary(records,{"order":order,"mode":mode}) for (order,mode),records in sorted(by_group.items())]
    for group in groups:
        for key in ("wall_p95_support","wall_p99_support","first_wall_p95_support"):
            for support in group[key]:
                r=support["request"]
                support["same_input_same_pass_peers"]=[p for p in by_case[(r["case_id"],r["cycle"])] if p["order"]==r["order"]]
    contrasts=previous.group_contrasts(groups)
    regressions=[row for row in contrasts["wall_comparisons"] if row["comparator"]=="previous_paces" and row["wall"]["p95"]["delta_ms"]>1e-6]
    return {"numerical_source_snapshot":snapshot,"manifest_sha256":digest(source/"manifest.json"),
        "archive_sha256":manifest["archive_sha256"],"summary_sha256":digest(source/"summary.json"),
        "pairs":len(seen),"requests":3*len(seen),"observations":len(by_case),
        "unique_input_hashes":len({r[0]["input_sha256"] for r in by_case.values()}),
        "expected_pairs":864,"complete_registered_census":len(seen)==864 and len(by_case)==144,
        "all_runtime_comparisons_bitwise":all(all(v is True for v in c.values()) for c in comparisons),
        "independent_complete_identity_hashes_match":all(len({r["identity_sha256"] for r in records})==1 for records in by_case.values()),
        "independent_complete_fallback_hashes_match":all(len({r["fallback"]["signature_sha256"] for r in records})==1 for records in by_case.values()),
        "within_arm_repeated_work_matches":all(len({previous.value_hash(r["work"]) for r in records if r["mode"]==mode})==1
                                               for records in by_case.values() for mode in MODES),
        "within_arm_complete_nontiming_outputs_match":all(len({r["complete_nontiming_output_sha256"] for r in records if r["mode"]==mode})==1
                                                          for records in by_case.values() for mode in MODES),
        "groups":groups,"group_contrasts":contrasts,"previous_paces_p95_regressions":regressions,
        "paired_new_previous_by_pass":[previous.paired_summary(paired[order],order) for order in PASSES],
        "all_gc_events":sorted(gc_events,key=lambda r:r["wall_ms"],reverse=True)}


def text(result):
    same=result["same_input"];cost=result["installation_cost"]
    lines=["# First-tick formal diagnosis","",
        "This read-only analysis streams original records. Every submitted timing, including errors and GC pauses, remains in its population. Complete physical states and motor commands are discarded only after independent tick/cost checks and float64-byte hashing; only compact summaries remain in memory. No plant or solver is run.","",
        f"Same-input census: {same['pairs']} three-arm comparisons, {same['observations']} archived observations. Complete numerical identity hashes agree: **{same['independent_complete_identity_hashes_match']}**; full fallback-attempt hashes agree: **{same['independent_complete_fallback_hashes_match']}**. The six passes are repeated inputs, not additional independent starts.","",
        "## All-request and first-request tails","",
        "| Population | Pass | Budget | Arm | N | P50 | P95 | P99 | Max | >50 | >100 | First P95 | First >5 |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for population,report in (("same input",same),("delayed",result["measured"])):
        for g in report["groups"]:
            lines.append(f"| {population} | {g['order']} | {g.get('budget_ms','—')} | {g['mode']} | {g['requests']} | "+
                " | ".join(previous.formatted(g["wall_ms"][k]) for k in ("p50","p95","p99","max"))+
                f" | {g['requests_above_50_ms']} | {g['requests_above_100_ms']} | {previous.formatted(g['first_wall_ms']['p95'])} | {g['first_requests_above_5_ms']} |")
    lines += ["","## Remaining same-input P95 regressions","",
        "The marginal P95 of an arm is supported by two order statistics, which need not be the same paired inputs. Their complete same-pass peers, CPU, certificate/refinement work and clocks remain in JSON. Component quantiles are not additive.",""]
    if not same["previous_paces_p95_regressions"]:lines.append("No pass has a new-minus-previous P95 increase beyond the registered 1e-6 ms tie.")
    for contrast in same["previous_paces_p95_regressions"]:
        value=contrast["wall"]["p95"];order=contrast["order"]
        lines.append(f"- `{order}`: {value['comparator_ms']:.6f} → {value['new_ms']:.6f} ms ({value['change_percent']:+.3f}%).")
        for g in same["groups"]:
            if g["order"]!=order or g["mode"] not in ("paces","previous_paces"):continue
            for support in g["wall_p95_support"]:
                r=support["request"]
                lines.append(f"  - {g['mode']} support `{r['case_id']}` cycle {r['cycle']}, weight {support['weight']:.3f}: wall {r['wall_ms']:.6f}, CPU {r['thread_cpu_ms']:.6f}, certificate {previous.formatted(r['certificate_ms'])}, refine {previous.formatted(r['components_ms'].get('policy_component_ns.refine'))}, GC {previous.formatted(r['gc_ms'])} ms; involuntary switches {r['involuntary_switches']}.")
    lines += ["","## Actual installation schedules and execution-cost contributions","",
        f"All 192 new/previous delayed episode pairs remain classified. Complete-cost pairs: {cost['complete_pairs']}; censored pairs: {cost['censored_pairs']}. A scheduled queue that was never installed is never counted as installed. Same complete installation schedules are required to reproduce all state/motor float64 bytes and the final cost bits exactly.","",
        "| Order | Budget | Schedule class | Pairs | Complete | Identical outputs | New−old cost contribution |",
        "|---|---:|---|---:|---:|---:|---:|"]
    for g in cost["groups"]:
        for row in g["classes"]:
            lines.append(f"| {g['phase']} | {g['budget_ms']} | {row['class']} | {row['pairs']} | {row['complete_cost_pairs']} | {row['identical_complete_outputs']} | {row['cost_delta_sum']:.9f} |")
    lines += ["","The three classes are: identical actual schedules, only cycle 0 different, and any later-cycle difference (with or without a first-cycle difference). JSON retains every paired identifier, changed cycle, installation sequence, cost category and 0.2 s window. Partial failed episodes do not become cost improvements. This is accounting of observed replanned runs; it is neither a latency intervention nor a fixed-queue counterfactual.","",
        "## All recorded GC events","",
        "| Population | Pass | Budget | Arm | Input / cycle | Wall | CPU | GC | Generations | Actual install delay |",
        "|---|---|---:|---|---|---:|---:|---:|---|---:|"]
    for population,report in (("same input",same),("delayed",result["measured"])):
        for r in report["all_gc_events"]:
            lines.append(f"| {population} | {r['order']} | {r.get('budget_ms','—')} | {r['mode']} | {r['case_id']} / {r['cycle']} | {r['wall_ms']:.6f} | {r['thread_cpu_ms']:.6f} | {r['gc_ms']:.6f} | {r['gc_collections']} | {r.get('actual_install_delay_ticks','—')} |")
    lines += ["","JSON also preserves maximum and slowest recorded-GC-free events in every group. Recorded CPU/switch/GC/component associations do not identify an unmeasured cache or frequency cause. No GC duration is subtracted from end-to-end latency.","",
        f"Physical cost recomputation maximum error: {result['measured']['maximum_cost_recomputation_error']:.3g}; checked applied motor ticks: {result['measured']['checked_motor_ticks']:,}. Source and raw-shard hashes are included in JSON. This helper and its reused engineering helper are outside the numerical registry.","",
        "```sh","python -m experiments.first_tick.engineering.formal_diagnose --data experiments/first_tick/data","```",""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,default=HERE.parent/"data")
    args=parser.parse_args()
    same=same_input(args.data/"same_input")
    actual,records=measured(args.data/"measured")
    result={"scope":"Independent offline clock, float64 execution and cost accounting; no numerical computation rerun",
        "script_sha256":digest(__file__),"reused_engineering_helper_sha256":digest(previous.__file__),
        "registration_sha256":digest(args.data/"registration.json"),
        "same_input":same,"measured":actual,"installation_cost":paired_cost(records)}
    del records
    (HERE/"formal_diagnosis.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    (HERE/"formal_diagnosis.md").write_text(text(result))
    print(json.dumps({"same_input_pairs":same["pairs"],"complete_identity":same["independent_complete_identity_hashes_match"],
        "same_input_p95_regressions":[r["order"] for r in same["previous_paces_p95_regressions"]],
        "measured_episodes":actual["episodes"],"paired_cost_episodes":len(result["installation_cost"]["pairs"])},indent=2))


if __name__=="__main__":main()
