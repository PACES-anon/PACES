"""Offline report for the registered eight-pass, four-arm restored-request campaign.

This file is deliberately outside the numerical measurement source closure.
It reads complete frozen outputs, never runs a solver, and distinguishes
marginal percentiles from additive attribution at the actual P95 ranks.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.agx_hotspot_20261122.analysis import analyze_original as attribution
from experiments.onboard_three_arm import report as original_report

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARMS = ("full", "arm_cert_paces", "restore_paces", "fixed_refined")
MAIN_COHORTS = ("first", "later_history_restored")
STRATA = (*MAIN_COHORTS, "cycle_7", "cycle_19")
CONTRASTS = (("arm_cert_paces", "restore_paces"), ("full", "restore_paces"),
             ("fixed_refined", "restore_paces"), ("full", "arm_cert_paces"), ("fixed_refined", "arm_cert_paces"))
BOOTSTRAP_DRAWS = 2000
BOOTSTRAP_SEED = 20261122
require, digest = original_report.require, original_report.digest
json_text, csv_text = original_report.json_text, original_report.csv_text


def matches(row, stratum):
    return row["cohort"] == stratum if stratum in MAIN_COHORTS else row["cycle"] == int(stratum[6:])


def request_statistics(rows):
    return original_report.statistics(rows)


def bootstrap_contrasts(rows, *, draws=BOOTSTRAP_DRAWS, seed=BOOTSTRAP_SEED):
    """Paired start-cluster percentile intervals; never resample repetitions."""
    starts = sorted({r["start_id"] for r in rows})
    require(len(starts) == 24, "The frozen acquisition requires 24 start clusters")
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(starts), size=(draws, len(starts)))
    records = []
    for stratum in STRATA:
        selected = [r for r in rows if matches(r, stratum)]
        clusters = {}
        for arm in ARMS:
            grouped = {s: sorted((r for r in selected if r["arm"] == arm and r["start_id"] == s),
                                 key=lambda r: (r["fixture"], r["pass"])) for s in starts}
            require(len({len(v) for v in grouped.values()}) == 1 and all(grouped.values()),
                    "Incomplete or unequal cluster sizes")
            for s in starts:
                reference = sorted((r["fixture"], r["pass"]) for r in selected if r["arm"] == "full" and r["start_id"] == s)
                require([(r["fixture"],r["pass"]) for r in grouped[s]] == reference, "Unpaired cluster contents")
            clusters[arm] = np.asarray([[r["wall_ms"] for r in grouped[s]] for s in starts], dtype=float)
        samples = {a: {"P50_ms": [], "P95_ms": [], "within_5ms_rate": []} for a in ARMS}
        # Each resampled start retains both disturbance conditions, every cycle
        # in this stratum, every pass, and all four methods paired together.
        for selection in sampled:
            for arm in ARMS:
                values = clusters[arm][selection].reshape(-1)
                p50, p95 = np.quantile(values, [.5,.95], method="linear")
                samples[arm]["P50_ms"].append(float(p50))
                samples[arm]["P95_ms"].append(float(p95))
                samples[arm]["within_5ms_rate"].append(float(np.mean(values <= 5.)))
        for reference, arm in CONTRASTS:
            old = request_statistics([r for r in selected if r["arm"] == reference])
            new = request_statistics([r for r in selected if r["arm"] == arm])
            pairs = {(r["pass"],r["fixture"]):r["wall_ms"] for r in selected if r["arm"] == reference}
            paired_delta = [r["wall_ms"]-pairs[r["pass"],r["fixture"]] for r in selected if r["arm"] == arm]
            row = {"stratum":stratum,"reference":reference,"method":arm,"pairs":len(paired_delta),
                   "start_clusters":len(starts),"bootstrap_draws":draws,"bootstrap_seed":seed,
                   "delta_P50_ms":new["P50_ms"]-old["P50_ms"],
                   "delta_P95_ms":new["P95_ms"]-old["P95_ms"],
                   "delta_within_5ms_rate":new["valid_complete_queue_within_5ms_rate"]-old["valid_complete_queue_within_5ms_rate"],
                   "paired_delta_P50_ms":float(np.quantile(paired_delta,.5)),
                   "paired_delta_P95_ms":float(np.quantile(paired_delta,.95))}
            for key in ("P50_ms", "P95_ms", "within_5ms_rate"):
                delta = np.asarray(samples[arm][key])-np.asarray(samples[reference][key])
                low, high = np.quantile(delta,[.025,.975],method="linear")
                row[f"delta_{key}_ci95_low"] = float(low)
                row[f"delta_{key}_ci95_high"] = float(high)
            lo, hi = row["delta_P95_ms_ci95_low"], row["delta_P95_ms_ci95_high"]
            row["P95_interval_relation_to_zero"] = "below" if hi < 0 else "above" if lo > 0 else "includes"
            records.append(row)
    return records


def identity(a, b):
    """Check complete recorded decision arrays, independently of timing keys."""
    fields = ("T", *original_report.OBJECTIVE_FIELDS, *original_report.ARRAY_FIELDS)
    details = {}
    for field in fields:
        x,y=a.get(field),b.get(field)
        if x is None or y is None:
            details[field] = x is None and y is None
        else:
            x,y=np.asarray(x,dtype="<f8"),np.asarray(y,dtype="<f8")
            details[field] = bool(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all() and x.tobytes()==y.tobytes())
    return details


def component_report(extracted):
    result = {}
    for stratum in STRATA:
        arms={}
        for arm in ARMS:
            rows=[r for r in extracted if r["arm"]==arm and matches(r,stratum)]
            keys=sorted({k for r in rows for k in r["metrics_ns"]})
            counters=sorted({k for r in rows for k in r["counters"]})
            ranked=attribution.p95_attribution(rows)
            ordered=sorted(rows,key=lambda r:(r["metrics_ns"]["wall_ns"],r["pass"],r["fixture"]))
            picked=[ordered[i-1] for i in ranked["rank_1_based"]]
            ranked["nested_clocks_at_P95_ms"]={
                k:(sum(w*r["metrics_ns"][k] for w,r in zip(ranked["weights"],picked))/1e6
                   if all(r["metrics_ns"].get(k) is not None for r in picked) else None)
                for k in keys}
            require(abs(sum(ranked["additive_parts_at_P95_ms"].values())-ranked["P95_ms"])<1e-10,
                    "Nonadditive P95 attribution")
            arms[arm]={"count":len(rows),"marginal_components_ms":{
                k:attribution.stats([r["metrics_ns"].get(k) for r in rows],1e6) for k in keys},
                "counter_summaries":{k:attribution.stats([r["counters"].get(k) for r in rows]) for k in counters},
                "actual_P95_attribution":ranked}
        contrasts=[]
        for reference,arm in CONTRASTS:
            x,y=arms[reference]["actual_P95_attribution"],arms[arm]["actual_P95_attribution"]
            parts={k:y["additive_parts_at_P95_ms"][k]-v for k,v in x["additive_parts_at_P95_ms"].items()}
            gap=y["P95_ms"]-x["P95_ms"]
            require(abs(sum(parts.values())-gap)<1e-10,"P95 gap reconstruction failed")
            contrasts.append({"reference":reference,"method":arm,"delta_marginal_P95_ms":gap,
                              "difference_of_components_at_each_arms_P95_ms":parts,
                              "difference_of_nested_clocks_at_each_arms_P95_ms":{
                                  k:y["nested_clocks_at_P95_ms"].get(k)-v
                                  if v is not None and y["nested_clocks_at_P95_ms"].get(k) is not None else None
                                  for k,v in x["nested_clocks_at_P95_ms"].items()}})
        result[stratum]={"arms":arms,"P95_gap_attributions":contrasts}
    return result


def paired_clock_differences(extracted, samples):
    """Diagnostic accepted-to-new paired clock changes; mean CIs are not P95 CIs."""
    starts=sorted({s["start_id"] for s in samples})
    require(len(starts)==24,"Wrong start-cluster census")
    rng=np.random.default_rng(BOOTSTRAP_SEED)
    draws=rng.integers(0,24,size=(BOOTSTRAP_DRAWS,24))
    result={}
    for stratum in STRATA:
        old={(r["pass"],r["fixture"]):r for r in extracted if r["arm"]=="arm_cert_paces" and matches(r,stratum)}
        new={(r["pass"],r["fixture"]):r for r in extracted if r["arm"]=="restore_paces" and matches(r,stratum)}
        require(set(old)==set(new),"Unpaired hotspot clocks")
        keys=sorted({k for r in old.values() for k in r["metrics_ns"]}
                    |{k for r in new.values() for k in r["metrics_ns"]})
        groups={}
        for field,clock_keys in (("metrics_ns",keys),("additive_parts_ns",list(next(iter(old.values()))["additive_parts_ns"]))):
            clocks={}
            for clock in clock_keys:
                pairs=[(key,(new[key][field][clock]-r[field][clock])/1e6) for key,r in old.items()
                       if r[field].get(clock) is not None and new[key][field].get(clock) is not None]
                if len(pairs)!=len(old):
                    clocks[clock]={"paired_observations":len(pairs),"expected_observations":len(old),
                                   "status":"not jointly measured on every request; no imputed zero"}
                    continue
                per_start={s:[] for s in starts}
                for (_,i),delta in pairs:
                    per_start[samples[i]["start_id"]].append(delta)
                require(len({len(v) for v in per_start.values()})==1 and all(per_start.values()),"Unbalanced clock clusters")
                cluster_means=np.asarray([np.mean(per_start[s]) for s in starts])
                means=np.mean(cluster_means[draws],axis=1)
                lo,hi=np.quantile(means,[.025,.975],method="linear")
                clocks[clock]={"paired_observations":len(pairs),"start_clusters":24,
                    "paired_delta_ms":attribution.stats([v for _,v in pairs]),
                    "mean_paired_delta_ci95_ms":[float(lo),float(hi)]}
            groups[field]=clocks
        parts=groups["additive_parts_ns"]
        require(abs(sum(v["paired_delta_ms"]["mean"] for v in parts.values())
                    -groups["metrics_ns"]["wall_ns"]["paired_delta_ms"]["mean"])<1e-10,
                "Paired mean components do not reconstruct total mean delta")
        result[stratum]=groups
    return {"reference":"arm_cert_paces","method":"restore_paces","bootstrap_draws":BOOTSTRAP_DRAWS,"bootstrap_seed":BOOTSTRAP_SEED,
            "scope":"Same pass/fixture pair. Mean paired clock-difference intervals use paired start clusters. These unadjusted exploratory subclock intervals are not component-P95 intervals and not a familywise significance test. Nested clocks overlap; only additive_parts_ns can be summed.",
            "strata":result}


def summarize_fixed(differences):
    result=[]
    for cohort in MAIN_COHORTS:
        selected=[r for r in differences if r["cohort"]==cohort]
        result.append({"cohort":cohort,"comparisons":len(selected),
            "horizon_matches":sum(d["horizon_equal"] for d in selected),
            "full_horizons":dict(Counter(d["full_horizon"] for d in selected)),
            "fixed_horizons":dict(Counter(d["fixed_horizon"] for d in selected)),
            "common_physical_rollout_score_delta":original_report.score_statistics(selected,"common_physical_rollout_score"),
            "repriced_feasible_rollout_score_delta":original_report.score_statistics(selected,"repriced_feasible_rollout_score"),
            "commands":{field:{"same_shape":sum(d["arrays"][field]["shape_equal"] for d in selected),
                "complete_bitwise_matches":sum(d["arrays"][field]["complete_bitwise_equal"] for d in selected),
                "max_full_array_error_equal_shape":max((d["arrays"][field]["full_array_max_abs_error"] for d in selected if d["arrays"][field]["shape_equal"]),default=None),
                "max_common_prefix_error":max(d["arrays"][field]["common_prefix_diagnostic"]["max_abs_error"] for d in selected),
                "full_unmatched_suffix_stages_total":sum(d["arrays"][field]["unmatched_suffixes"]["full_stages"] for d in selected),
                "fixed_unmatched_suffix_stages_total":sum(d["arrays"][field]["unmatched_suffixes"]["fixed_stages"] for d in selected)}
                for field in ("queue","raw_queue","raw_controls")}})
    return result


def analyze(source):
    from experiments.agx_restore_p95_20261122 import replay
    from experiments.certificate_closed_loop.audit import decision_hash
    source=Path(source).resolve()
    bindings={}
    def record(path):
        path=Path(path)
        require(path.is_file(),"Missing evidence: "+str(path))
        name=str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
        bindings[name]=digest(path)
        return path
    def read(name):
        return json.loads(record(source/name).read_text())
    reg,summary,completion=read("registration.json"),read("summary.json"),read("completion.json")
    require(reg.get("smoke") is False and summary.get("smoke") is False,"Smoke runs cannot enter the formal report")
    require(summary.get("verified_within_board") is True and summary.get("protocol_complete") is True
            and not summary.get("check_failures") and summary.get("checks") and all(v is True for v in summary["checks"].values()),
            "Incomplete or rejected numerical campaign")
    require(completion.get("summary_sha256")==digest(source/"summary.json") and completion.get("verified_within_board") is True,
            "Completion does not bind an accepted summary")
    require(summary["registration_sha256"]==digest(source/"registration.json"),"Registration hash mismatch")
    require(reg["policy"]==summary["scope"]==replay.policy(reg["variant"],False),"Frozen reporting protocol differs")
    require(reg["sources"]==replay.source_manifest(),"Measured source closure changed")
    for name,h in reg["sources"].items():
        require(digest(record(ROOT/name))==h,"Bound numerical source differs: "+name)
    require(str(Path(__file__).relative_to(ROOT)) not in reg["sources"],"Offline reporter entered numerical closure")
    preflight=read("kernel-preflight.json")
    require(reg.get("kernel_preflight_sha256")==digest(source/"kernel-preflight.json"),"Endpoint preflight hash mismatch")
    replay.validate_preflight(preflight,reg["sources"])
    endpoints=preflight["real_endpoints"]
    calls=endpoints["calls"]
    require(endpoints["passed"] is True and len(calls)==preflight["endpoint_count"]
            and dict(Counter(c["kind"] for c in calls))==endpoints["counts"],"Incomplete endpoint qualification")
    require(all(c["match"] is True and c["original_status"]==c["candidate_status"]
                and c["original_endpoints_hex"]==c["candidate_endpoints_hex"] for c in calls),
            "Endpoint qualification contains a mismatch")
    native = preflight["synthetic"]
    require(native["passed"] is True and native["environment_restored"] is True
            and preflight["optimization_checks_passed"] is True
            and native["metadata"]["compiled_lanes"] == 2,
            "Native lower qualification or environment restoration failed")
    require(native["cases"] and all(c["match"] is True
            and c["endpoints_hex"] == c["candidate_endpoints_hex"] for c in native["cases"]),
            "Synthetic lower endpoint mismatch")
    require(native["accepted_upper"]["passed"] is True
            and all(c["match"] is True for c in native["accepted_upper"]["cases"]),
            "Accepted upper qualification failed")
    require(any(c["kind"] == "lower" and c["arm_lower_admitted"] is True for c in calls),
            "No real lower call used the ARM candidate")
    samples=read("inputs.json")
    require(digest(source/"inputs.json")==original_report.INPUT_SHA,"Frozen input bytes changed")
    require(len(samples)==144 and len({s["input_sha256"] for s in samples})==120,"Frozen input census changed")
    require([(r["fixture"],r["input_sha256"]) for r in preflight["real_inputs"]]
            ==[(i,s["input_sha256"]) for i,s in enumerate(samples)],"Preflight used different frozen records")
    require(Counter(s["cycle"] for s in samples)=={0:48,7:48,19:48},"Recorded cycle census changed")
    require(len({s["start_id"] for s in samples})==24 and Counter(Counter(s["start_id"] for s in samples).values())=={6:24},
            "Start-cluster structure changed")
    for start in {s["start_id"] for s in samples}:
        require({(s["condition"],s["cycle"]) for s in samples if s["start_id"]==start}
                =={(c,k) for c in ("nominal","gust") for k in (0,7,19)},"Missing disturbance/cycle in a start cluster")
    require(reg["selected_fixtures"]==list(range(144)),"Formal campaign omitted fixtures")
    schedule=list(replay.schedule())
    require(reg["schedule_sha256"]==replay.value_hash([[p,i,list(a)] for p,i,a in schedule]),"Schedule hash mismatch")
    raw_names=[f"pairs-{p:03d}.jsonl.gz" for p in range(8)]
    require(sorted(p.name for p in source.glob("pairs-*.jsonl.gz"))==raw_names,"Raw shard census differs")
    require(set(summary["raw_sha256"])==set(raw_names)|{"setup.json","closed.json"},"Unexpected raw hash census")
    for name,h in summary["raw_sha256"].items():
        require(digest(record(source/name))==h,"Raw evidence checksum differs: "+name)
    setup,closed=read("setup.json"),read("closed.json")
    require(set(setup)==set(closed)==set(ARMS),"Missing worker metadata")
    for a in ARMS:
        require(setup[a]["affinity"]==closed[a]["affinity"]==reg["affinity"]==[4],"CPU affinity changed")
        require(setup[a]["gc_enabled"] is True and closed[a]["gc_enabled"] is True
                and setup[a]["gc_threshold"]==closed[a]["gc_threshold"]==setup["full"]["gc_threshold"],"Ordinary GC changed")
        require(setup[a]["runtime"]==closed[a]["runtime"],"Worker runtime changed")
    rows,extracted,differences=[],[],[]
    stable=defaultdict(set); identities=Counter();position_counts=Counter();n=0
    with gzip.open(record(source/"comparisons.jsonl.gz"),"rt") as diagnostics:
        for name in raw_names:
            with gzip.open(source/name,"rt") as stream:
                for line in stream:
                    group=json.loads(line)
                    require(n<len(schedule),"Extra raw group")
                    p,i,order=schedule[n]
                    require((group["pass"],group["fixture"],group["order"])==(p,i,list(order))
                            and group["input_sha256"]==samples[i]["input_sha256"] and set(group["outputs"])==set(ARMS),
                            "Raw schedule/input/arm mismatch")
                    line=diagnostics.readline();require(bool(line),"Missing numerical diagnostic")
                    audit=json.loads(line)
                    require((audit["pass"],audit["fixture"])==(p,i) and audit["passed"] is True
                            and all(v is True for v in audit["checks"].values()),"Numerical audit failed")
                    out=group["outputs"]
                    for x,y,label in (("full","arm_cert_paces","full_accepted_paces"),("full","restore_paces","full_restore_paces"),
                                      ("arm_cert_paces","restore_paces","accepted_restore_paces")):
                        require(all(identity(out[x],out[y]).values()),"Complete decision identity failed: "+label)
                        identities[label]+=1
                    cohort="first" if samples[i]["previous_controls"] is None else "later_history_restored"
                    differences.append({"pass":p,"fixture":i,"cohort":cohort,"input_sha256":samples[i]["input_sha256"],
                        **original_report.fixed_difference(out["full"],out["fixed_refined"],reg["config"]["arrival_price"])})
                    for a,plan in out.items():
                        valid="error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True
                        require(valid,"Invalid retained return; refusing accepted report")
                        T=plan["T"];require(a!="fixed_refined" or T==30,"Fixed horizon changed")
                        for key,shape in {"queue":(T,4),"raw_queue":(T,4),"raw_controls":(T,4),"states":(T+1,12),
                                          "nominal_states":(T+1,12),"residuals":(4,)}.items():
                            require(np.shape(plan.get(key))==shape and np.isfinite(plan[key]).all(),"Incomplete/nonfinite full output")
                        for clock in ("wall_ns","thread_cpu_ns","backend_wall_ns","gc_collection_ns"):
                            require(type(plan.get(clock)) is int and plan[clock]>=0,"Invalid request clock")
                        require(plan["gc_collection_ns"]==sum(plan["gc_generation_ns"]),"GC clock sum mismatch")
                        if a!="fixed_refined":
                            require(type(plan.get("certificate_ns")) is int and plan["certificate_ns"]>0,"Missing certification clock")
                            require(plan["certificate_ns"]==sum(t["certificate_ns"] for t in plan["search_trace"])
                                    ==sum(sum(t["certificate_components_ns"].values()) for t in plan["search_trace"]),"Certification clock sum mismatch")
                            require(plan["certificate_ns"]+sum(t["native_qp_ns"] for t in plan["search_trace"])
                                    <=plan["policy_component_ns"]["search"]<=plan["backend_wall_ns"]<=plan["wall_ns"],"Work escaped inherited timer")
                        else:
                            require("certificate_ns" not in plan,"Fixed SQP gained an undeclared certification workload")
                        detail=attribution.extract(group,a,samples[i]);detail["cohort"]=cohort
                        extracted.append(detail)
                        rows.append({"pass":p,"fixture":i,"start_id":samples[i]["start_id"],"case_id":samples[i]["case_id"],
                            "condition":samples[i]["condition"],"cycle":samples[i]["cycle"],"arm":a,"cohort":cohort,"T":T,
                            "wall_ms":plan["wall_ns"]/1e6,"cpu_ms":plan["thread_cpu_ns"]/1e6,"gc_ms":plan["gc_collection_ns"]/1e6,
                            "certificate_ms":plan.get("certificate_ns",0)/1e6 if "certificate_ns" in plan else None,"valid":valid,
                            **detail["metrics_ns"]})
                        stable[a,i].add(decision_hash(plan));position_counts[i,a,order.index(a)]+=1
                    n+=1
        require(not diagnostics.readline(),"Extra numerical diagnostic")
    require(n==1152 and len(rows)==4608 and len(stable)==576 and all(len(v)==1 for v in stable.values()),"Incomplete or unstable acquisition")
    require(len(position_counts)==144*4*4 and set(position_counts.values())=={2},"Unbalanced method positions")
    require(dict(identities)==summary["complete_matches"],"Identity counts differ from registered verifier")
    metrics=[{"stratum":s,"arm":a,**request_statistics([r for r in rows if r["arm"]==a and matches(r,s)])} for s in STRATA for a in ARMS]
    saved={(r["cohort"],r["arm"]):r for r in summary["aggregate"]}
    for m in metrics:
        if m["stratum"] in MAIN_COHORTS:
            old=saved[m["stratum"],m["arm"]]
            require(all(old[k]==v for k,v in m.items() if k!="stratum"),"Recomputed aggregate differs")
            require(m["count"]==(384 if m["stratum"]=="first" else 768),"Wrong cohort denominator")
    per_pass=[{"pass":p,"arm":a,"cohort":c,**request_statistics([r for r in rows if r["pass"]==p and r["arm"]==a and r["cohort"]==c])}
              for p in range(8) for a in ARMS for c in MAIN_COHORTS]
    require(per_pass==summary["per_pass"],"Per-pass aggregate differs")
    recorded=list(csv.DictReader(record(source/"timing.csv").open()))
    saved_clocks={(int(r["pass"]),int(r["fixture"]),r["arm"]):r for r in recorded}
    require(len(saved_clocks)==len(recorded)==4608,"Timing CSV census mismatch")
    for r in rows:
        old=saved_clocks[r["pass"],r["fixture"],r["arm"]]
        require(old["cohort"]==r["cohort"] and old["valid"]==str(r["valid"])
                and all(float(old[k])==r[k] for k in ("wall_ms","cpu_ms","gc_ms")),"Raw/CSV clock mismatch")
        require((old["certificate_ms"]=="") if r["certificate_ms"] is None else float(old["certificate_ms"])==r["certificate_ms"],"Raw/CSV certificate mismatch")
    components=component_report(extracted)
    contrasts=bootstrap_contrasts(rows)
    paired_clocks=paired_clock_differences(extracted,samples)
    hardware={}
    for name in ("hardware-before.json","hardware-after.json"):
        for path in (source/"metadata"/name,source.parent/"metadata"/name):
            if path.is_file():
                hardware[name]=json.loads(record(path).read_text());break
    for path in (Path(__file__),Path(attribution.__file__),Path(original_report.__file__)):
        record(path)
    result={"schema":1,"status":"Measured and independently recomputed","board":"Jetson AGX Orin 64 GB", "variant":reg["variant"],
        "records":144,"unique_complete_input_hashes":120,"start_clusters":24,"passes":8,"groups":n,"returns":len(rows),
        "metrics":metrics,"per_pass":per_pass,"contrasts":contrasts,"complete_bitwise_matches":dict(identities),
        "cross_pass_complete_decision_identity":True,"fixed_differences":summarize_fixed(differences),
        "components":components,"paired_clock_differences":paired_clocks,
        "kernel_preflight":{"role":preflight["role"],"passed":True,"records":preflight["records"],
            "native_neon_lanes":preflight["native_neon_lanes"],"endpoint_count":len(calls),
            "endpoint_counts":endpoints["counts"],"lower_admitted":sum(c["arm_lower_admitted"] is True for c in calls if c["kind"]=="lower"),
            "synthetic_cases":len(preflight["synthetic"]["cases"]),
            "accepted_upper_synthetic_cases":len(preflight["synthetic"]["accepted_upper"]["cases"]),
            "optimization_checks_passed":preflight["optimization_checks_passed"],
            "scope":"Separate diagnostic endpoint shadow and synthetic qualification, not formal request timing or in-timer path counters."},
        "hardware":hardware,"software":reg["software"],"affinity":reg["affinity"],
        "sources":dict(sorted(bindings.items())),"definitions":{
            "cohorts":reg["policy"]["first_definition"]+" "+reg["policy"]["later_definition"],
            "timing":reg["policy"]["timing"],"outside_timer":reg["policy"]["outside_timer"],
            "five_ms":reg["policy"]["five_ms_definition"],
            "fixed_certificate":"Not applicable: fixed SQP performs no horizon exclusion; missing certificate timer stays null.",
            "components":"Marginal component P50/P95 are not additive. Additive P95 attribution uses each arm's actual two interpolated wall-time ranks; those ranks may represent different inputs across arms.",
            "bootstrap":"2,000 paired percentile draws of 24 original start_id clusters; each selected start retains nominal/gust, all relevant cycles, all eight repetitions and all four paired methods. Fixed seed 20261122. Intervals characterize this reused finite cohort and acquisition, not independent validation or long-run scheduler/WCET guarantees.",
            "sign":"Contrast delta is method minus reference. Negative latency delta favors method. Positive within-5ms rate delta favors method. P95 of paired per-request deltas differs from the difference of marginal P95s.",
            "scope":"Current eight-pass interleaved acquisition only. Earlier AGX/Orange campaigns and smoke tests are not pooled.",
            "optimization_attribution":"restore_paces differs from the concurrent accepted arm_cert_paces only in the exact two-lane ARM lower-certificate implementation. Both arms retain the accepted proposal and ARM upper adapters. Floor, model binding, candidate/QP/SQP, precision, constraints, certificate scope and timing are unchanged. This isolates the registered lower implementation at request level within this acquisition; unchanged-path timing differences are still reported, nested clocks cannot be added twice, and earlier acquisitions are not pooled.",
            "objective":"Raw J differs semantically between variable-horizon and fixed SQP. Consistently re-priced rollout scores are descriptive predictions, not executed cost. Unequal-length motor queues are never padded/truncated into a full match."}}
    return result,rows,differences


def output_payloads(report,rows,differences):
    columns=["pass","fixture","start_id","case_id","condition","cycle","arm","cohort","T","wall_ms","cpu_ms","gc_ms","certificate_ms","valid"]
    columns+=sorted({k for r in rows for k in r}-set(columns))
    rows=[{k:r.get(k) for k in columns} for r in rows]
    return {"report.json":json_text(report),"metrics.csv":csv_text(report["metrics"]),
            "contrasts.csv":csv_text(report["contrasts"]),"request_components.csv":csv_text(rows),
            "fixed_differences.json":json_text(differences)}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    require(args.source.resolve()!=args.out.resolve(),"Do not overwrite raw results")
    report,rows,differences=analyze(args.source)
    payloads=output_payloads(report,rows,differences)
    if args.check:
        for name,value in payloads.items():
            require((args.out/name).is_file() and (args.out/name).read_text()==value,"Generated report differs: "+name)
    else:
        args.out.mkdir(parents=True,exist_ok=True)
        for name,value in payloads.items():
            (args.out/name).write_text(value)
    print(json_text({"verified":True,"groups":report["groups"],"returns":report["returns"],
                     "metrics":report["metrics"],"contrasts":report["contrasts"],"output":str(args.out.resolve())}))


if __name__=="__main__":
    main()
