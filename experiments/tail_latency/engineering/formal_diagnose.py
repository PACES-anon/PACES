"""Read-only decomposition of frozen same-input repeats; no optimizer tuning."""
import gzip
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def quantile(values, fraction):
    values=sorted(values)
    if not values:
        return None
    index=(len(values)-1)*fraction
    lower=math.floor(index)
    return values[lower]+(values[min(lower+1,len(values)-1)]-values[lower])*(index-lower)


def statistics(values):
    values=list(values)
    return {"count":len(values),"median":quantile(values,.5),"p95":quantile(values,.95),
            "maximum":max(values,default=None),"sum":sum(values),
            "mean":sum(values)/len(values) if values else None}


def compact_record(row, mode):
    result=row[mode]
    trace=result["search_trace"][0]
    identity={k:result[k] for k in ("T","J","local_QP_J","raw_controls","queue")}
    work={"candidate_order":trace["order"],"proposal_qps":result["proposal_qps"],
          "refinement_qps":result["refinement_qps"],"iterations":result["iterations"],
          "status":result["status"],"refinement_fallback":result["refinement_fallback"],
          "bound_work":[{k:b.get(k) for k in ("kind","horizons","riccati_solves","riccati_stages","forward_attempts")}
                        for b in trace["bound_evaluations"]]}
    return {"order":row["timing_order"],"mode":mode,"case_id":row["sample"]["case_id"],
            "cycle":row["sample"]["cycle"],"input_sha256":row["sample"]["input_sha256"],
            "identity_sha256":hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
            "work":work,"wall_ms":result["wall_ns"]/1e6,"thread_cpu_ms":result["thread_cpu_ns"]/1e6,
            "backend_ms":result["backend_wall_ns"]/1e6,
            "outside_controller_ms":(result["wall_ns"]-result["backend_wall_ns"])/1e6,
            "unassigned_controller_ms":(result["backend_wall_ns"]-sum(result["policy_component_ns"].values()))/1e6,
            "off_cpu_estimate_ms":result["wall_minus_thread_cpu_ns"]/1e6,
            "gc_ms":result["gc_collection_ns"]/1e6,"gc_collections":result["gc_collections"],
            "gc_generation_ms":[n/1e6 for n in result["gc_generation_ns"]],
            "gc_collected_objects":result["gc_collected_objects"],
            "gc_uncollectable_objects":result["gc_uncollectable_objects"],
            "certificate_ms":result["certificate_ns"]/1e6,
            "policy_ms":{k:n/1e6 for k,n in result["policy_component_ns"].items()},
            "policy_cpu_ms":{k:n/1e6 for k,n in result.get("policy_component_cpu_ns",{}).items()},
            "refinement_ms":{k:n/1e6 for k,n in result["component_ns"].items()},
            "voluntary_switches":result["voluntary_context_switches"],
            "involuntary_switches":result["involuntary_context_switches"],
            "bound_calls":[{"kind":b.get("kind"),"horizons":b["horizons"],
                            "wall_ms":b["wall_ns"]/1e6,"forward_ms":b.get("forward_ns",0)/1e6,
                            "riccati_solves":b["riccati_solves"]} for b in trace["bound_evaluations"]]}


def peer(record):
    return {k:record[k] for k in ("order","mode","case_id","cycle","wall_ms","thread_cpu_ms",
                                  "off_cpu_estimate_ms","gc_ms","gc_collections","gc_generation_ms",
                                  "backend_ms","outside_controller_ms","unassigned_controller_ms",
                                  "policy_ms","policy_cpu_ms","refinement_ms",
                                  "voluntary_switches","involuntary_switches")}


def diagnose(source):
    records=[]
    comparisons=[]
    with gzip.open(source/"pairs.jsonl.gz","rt") as stream:
        for line in stream:
            row=json.loads(line)
            records.extend(compact_record(row,m) for m in ("full","paces","previous_paces"))
            comparisons.append(all(row[k]["bitwise"] for k in ("comparison","old_backend_regression","source_replay")))
    by_input=defaultdict(list)
    by_case=defaultdict(list)
    by_group=defaultdict(list)
    by_mode=defaultdict(list)
    for record in records:
        by_input[record["input_sha256"]].append(record)
        by_case[(record["case_id"],record["cycle"])].append(record)
        by_group[(record["order"],record["mode"])].append(record)
        by_mode[record["mode"]].append(record)
    groups=[]
    for (order,mode),selected in sorted(by_group.items()):
        groups.append({"order":order,"mode":mode,"requests":len(selected),
            **{key:statistics(r[key] for r in selected) for key in ("wall_ms","thread_cpu_ms","off_cpu_estimate_ms","gc_ms","certificate_ms")},
            "gc_requests":sum(bool(sum(r["gc_collections"])) for r in selected),
            "gc_collections_by_generation":[sum(r["gc_collections"][g] for r in selected) for g in range(3)],
            "gc_ms_by_generation":[sum(r["gc_generation_ms"][g] for r in selected) for g in range(3)],
            "gc_maximum_request_ms_by_generation":[max(r["gc_generation_ms"][g] for r in selected) for g in range(3)],
            "policy_ms":{k:statistics(r["policy_ms"][k] for r in selected) for k in selected[0]["policy_ms"]},
            "policy_cpu_ms":{k:statistics(r["policy_cpu_ms"][k] for r in selected) for k in selected[0]["policy_cpu_ms"]},
            "refinement_ms":{k:statistics(r["refinement_ms"][k] for r in selected) for k in selected[0]["refinement_ms"]},
            "voluntary_switches":sum(r["voluntary_switches"] for r in selected),
            "involuntary_switches":sum(r["involuntary_switches"] for r in selected),
            "maximum_wall_request":peer(max(selected,key=lambda r:r["wall_ms"])),
            "maximum_gc_request":peer(max(selected,key=lambda r:r["gc_ms"]))})
    top={}
    for mode,selected in by_mode.items():
        top[mode]={}
        for metric in ("wall_ms","gc_ms"):
            top[mode][metric]=[r | {"same_input_peers":[peer(p) for p in by_input[r["input_sha256"]]]}
                              for r in sorted(selected,key=lambda r:r[metric],reverse=True)[:10]]
    identities_ok=all(len({r["identity_sha256"] for r in peers})==1 for peers in by_case.values())
    work_checks=[]
    for (case,cycle),peers in by_case.items():
        for mode in by_mode:
            chosen=[r for r in peers if r["mode"]==mode]
            work_checks.append(len({json.dumps(r["work"],sort_keys=True) for r in chosen})==1)
    deltas=[]
    for (case,cycle),peers in by_case.items():
        selected={r["mode"]:r for r in peers if r["order"]=="primary_2"}
        new,old=selected["paces"],selected["previous_paces"]
        deltas.append({"case_id":case,"cycle":cycle,
            "identity_match":new["identity_sha256"]==old["identity_sha256"],
            "canonical_work_match":all(new["work"][k]==old["work"][k] for k in ("candidate_order","proposal_qps","refinement_qps","iterations","status","refinement_fallback")),
            "new_minus_old_ms":{k:new[k]-old[k] for k in ("wall_ms","thread_cpu_ms","off_cpu_estimate_ms","gc_ms","certificate_ms")},
            "policy_delta_ms":{k:new["policy_ms"][k]-old["policy_ms"][k] for k in new["policy_ms"]},
            "policy_cpu_delta_ms":{k:new["policy_cpu_ms"][k]-old["policy_cpu_ms"][k]
                                     for k in new["policy_cpu_ms"] if k in old["policy_cpu_ms"]},
            "refinement_delta_ms":{k:new["refinement_ms"][k]-old["refinement_ms"][k] for k in new["refinement_ms"]},
            "new":peer(new),"old":peer(old)})
    paired={"pairs":len(deltas),"identities_match":all(d["identity_match"] for d in deltas),
            "canonical_work_match":all(d["canonical_work_match"] for d in deltas),
            "wall_delta_ms":statistics(d["new_minus_old_ms"]["wall_ms"] for d in deltas),
            "policy_delta_ms":{k:statistics(d["policy_delta_ms"][k] for d in deltas) for k in deltas[0]["policy_delta_ms"]},
            "refinement_delta_ms":{k:statistics(d["refinement_delta_ms"][k] for d in deltas) for k in deltas[0]["refinement_delta_ms"]},
            "largest_ten_regressions":sorted(deltas,key=lambda d:d["new_minus_old_ms"]["wall_ms"],reverse=True)[:10]}
    return {"scope":"Read-only diagnosis of frozen formal repeats, not new tuning or a change to timing populations",
            "sources":{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (source/"pairs.jsonl.gz",source/"summary.json",source/"manifest.json")},
            "requests":len(records),"case_cycles":len(by_case),"unique_input_hashes":len(by_input),
            "all_archived_comparisons_bitwise":all(comparisons),
            "complete_identity_hashes_match_across_modes_repeats":identities_ok,
            "within_mode_repeat_work_matches":all(work_checks),
            "within_mode_repeat_work_checks":len(work_checks),"groups":groups,"top_ten_by_arm":top,
            "primary_2_paired_regression":paired,
            "interpretation":[
                "GC generation spans directly identify some large pauses. A generation-2 pause can dominate total GC time while scarcely changing P95; GC incidence alone is insufficient.",
                "Primary_2 has zero recorded GC in every arm. Its new-PACES P95 regression therefore cannot be attributed to recorded GC.",
                "The primary_2 bound/search tail is lower while the shared nonlinear-refinement/solve tail is higher. Matched identity and canonical-work checks rule out changed horizon, controls, iterations, or candidate work as the explanation.",
                "Thread CPU and wall time must be compared per request. CPU-resident timing variation is observed, but CPU frequency, cache state, or other microarchitectural causes are not directly measured and remain hypotheses.",
                "Marginal component P95 values are not additive and do not decompose the end-to-end P95. Paired per-input deltas are included to avoid that inference."]}


def markdown(result):
    lines=["# Read-only diagnosis of the frozen same-input repeats","",
        "All raw data and numerical/report sources remain unchanged. This decomposition preserves every request, including GC spikes, and is not a new optimization or a timing result with outliers removed.","",
        "## Repeat and GC overview","",
        "| Repeat | Arm | Wall P95 | CPU P95 | Max wall | GC total | Max request GC | GC generations 0 / 1 / 2 |",
        "|---|---|---:|---:|---:|---:|---:|---|" ]
    for g in result["groups"]:
        lines.append(f"| {g['order']} | {g['mode']} | {g['wall_ms']['p95']:.3f} | {g['thread_cpu_ms']['p95']:.3f} | {g['wall_ms']['maximum']:.3f} | {g['gc_ms']['sum']:.3f} | {g['gc_ms']['maximum']:.3f} | {' / '.join(map(str,g['gc_collections_by_generation']))} |")
    lines += ["","All times are milliseconds. Generation totals, maximum requests, top-ten wall/GC requests for each arm, and same-input peers are in `formal_diagnosis.json`.","",
        "## Directly observed large GC pauses",""]
    for g in result["groups"]:
        if g["gc_ms"]["maximum"]>5:
            r=g["maximum_gc_request"]
            if r['outside_controller_ms'] > .9*r['gc_ms']:
                location=f"The controller itself takes only {r['backend_ms']:.3f} ms; {r['outside_controller_ms']:.3f} ms lies outside it in the common validation/wrapper interval. Current timestamps do not distinguish the individual operations in that interval."
            elif r['refinement_ms']['recover'] > .9*r['gc_ms']:
                location=f"The refinement result-recovery interval is {r['refinement_ms']['recover']:.3f} ms, while the native solver call is only {r['refinement_ms']['solve']:.3f} ms. The large GC pause occurs during recovery, not additional solver iterations."
            else:
                location="Component totals locate only the enclosing interval; no finer callback timestamp is available."
            lines.append(f"- **{g['order']} / {g['mode']}**, `{r['case_id']}` release {r['cycle']}: wall {r['wall_ms']:.3f} ms, thread CPU {r['thread_cpu_ms']:.3f} ms, GC {r['gc_ms']:.3f} ms; generation durations {', '.join(f'{v:.3f}' for v in r['gc_generation_ms'])} ms. {location}")
    groups={(g["order"],g["mode"]):g for g in result["groups"]}
    a,b=groups[("reverse_1","paces")],groups[("reverse_2","paces")]
    lines += ["",f"New PACES records {a['gc_requests']} requests with GC in reverse_1 and {b['gc_requests']} in reverse_2. Their GC totals are {a['gc_ms']['sum']:.3f} and {b['gc_ms']['sum']:.3f} ms, but generation distributions differ. Equal incidence does not imply equal GC work.","",
        "## The primary_2 regression is not recorded GC",""]
    new,old=groups[("primary_2","paces")],groups[("primary_2","previous_paces")]
    lines += [f"Both arms record zero GC. New PACES wall P95 is {new['wall_ms']['p95']:.3f} ms versus {old['wall_ms']['p95']:.3f} ms for preceding PACES. Search P95 is {new['policy_ms']['search']['p95']:.3f} versus {old['policy_ms']['search']['p95']:.3f} ms; refinement P95 is {new['policy_ms']['refine']['p95']:.3f} versus {old['policy_ms']['refine']['p95']:.3f} ms, including solver-call P95 {new['refinement_ms']['solve']['p95']:.3f} versus {old['refinement_ms']['solve']['p95']:.3f} ms.","",
        "These marginal quantiles are not additive. The JSON also compares the same input directly; the largest paired regressions below show where each request spends the additional time.","",
        "| Input | Release | Wall delta | Search delta | Refine delta | Solve delta | Thread CPU delta |",
        "|---|---:|---:|---:|---:|---:|---:|"]
    for d in result["primary_2_paired_regression"]["largest_ten_regressions"]:
        lines.append(f"| {d['case_id']} | {d['cycle']} | {d['new_minus_old_ms']['wall_ms']:.3f} | {d['policy_delta_ms']['search']:.3f} | {d['policy_delta_ms']['refine']:.3f} | {d['refinement_delta_ms']['solve']:.3f} | {d['new_minus_old_ms']['thread_cpu_ms']:.3f} |")
    lines += ["","All paired selected horizons, objectives, complete controls, candidate orders, and refinement iteration counts match. The extra timing is CPU-resident; this dataset does not measure CPU frequency or cache state, so those remain possible explanations rather than established causes.","",
        "Recorded GC explains particular spikes, not the GC-free primary_2 regression. No request or GC time should be removed from the reported end-to-end population.","",
        "Recompute this diagnostic with standard-library Python:","","```sh",
        "python -m experiments.tail_latency.engineering.formal_diagnose","```",""]
    return "\n".join(lines)


if __name__ == "__main__":
    here=Path(__file__).resolve().parent
    result=diagnose(here.parent/"data/same_input")
    (here/"formal_diagnosis.json").write_text(json.dumps(result,indent=2)+"\n")
    (here/"formal_diagnosis.md").write_text(markdown(result))
    print(json.dumps({k:result[k] for k in ("requests","case_cycles","unique_input_hashes","all_archived_comparisons_bitwise","complete_identity_hashes_match_across_modes_repeats","within_mode_repeat_work_matches")},indent=2))
