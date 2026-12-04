"""Offline CPU attribution; retains every request and never subtracts overhead."""
import argparse
from collections import defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics

from .profile import canonical, digest, read, write, value_hash


def write_compressed(path, value):
    """Canonical content and deterministic gzip header; never drops records."""
    payload = (canonical(value)+"\n").encode()
    with Path(path).open("wb") as destination:
        with gzip.GzipFile(filename="", mode="wb", fileobj=destination, mtime=0, compresslevel=6) as stream:
            stream.write(payload)
    return {"file":Path(path).name,"sha256":digest(path),
        "uncompressed_sha256":hashlib.sha256(payload).hexdigest(),
        "uncompressed_bytes":len(payload),"compressed_bytes":Path(path).stat().st_size,
        "codec":"gzip; mtime=0; empty filename; canonical JSON; all observations preserved"}


def compact_summary(report):
    groups = []
    for group in report["groups"]:
        maximum = group["maximum_request"]
        groups.append({k:v for k,v in group.items() if k != "maximum_request"} | {
            "maximum_request":{k:maximum[k] for k in
                ("pass","fixture","mode","kind","case_id","wall_ms","thread_cpu_ms","work","error")}})
    return {k:report[k] for k in ("scope","source_summary","registration_sha256","raw_sha256",
        "report_source_sha256","events","expected_requests","retained_requests","complete_census",
        "archived_case_observations","distinct_complete_input_hashes",
        "missing_registered_requests","native_sqp_attribution","interpretation")} | {"groups":groups,
        "background_busy_percent_by_pass":[{k:v for k,v in value.items() if k != "cpu_tick_deltas"}
                                           for value in report["background_pass_intervals"]]}


def stats(values):
    values = list(values)
    known = sorted(float(v) for v in values if v is not None and math.isfinite(v))
    def q(p):
        if not known:
            return None
        x = (len(known)-1)*p
        lo, hi = math.floor(x), math.ceil(x)
        return known[lo]+(known[hi]-known[lo])*(x-lo)
    return {"observations":len(values),"known":len(known),"missing":len(values)-len(known),
        "min":known[0] if known else None,"p50":q(.5),"p95":q(.95),"p99":q(.99),
        "max":known[-1] if known else None,"mean":statistics.mean(known) if known else None,
        "sd":statistics.pstdev(known) if known else None}


def pmu_metrics(counters, cpu_ns):
    if counters is None or counters.get("scaled") is None or not counters.get("usable_fraction",False):
        return {"usable":False,"instructions":None,"cycles":None,"cpi":None,
                "cache_misses_per_1000_instructions":None,"cache_miss_fraction":None,
                "counted_user_cycles_per_thread_cpu_ns":None}
    c = counters["scaled"]
    ins, cycles, refs, misses = (c.get(k) for k in ("instructions","cycles","cache_references","cache_misses"))
    return {"usable":bool(counters.get("usable_fraction")),"instructions":ins,"cycles":cycles,
        "cpi":cycles/ins if ins and cycles is not None else None,
        "cache_misses_per_1000_instructions":1000*misses/ins if ins and misses is not None else None,
        "cache_miss_fraction":misses/refs if refs and misses is not None else None,
        "counted_user_cycles_per_thread_cpu_ns":cycles/cpu_ns if cpu_ns and cycles is not None else None}


def aggregate_phase(rows):
    cpu = sum(r["thread_cpu_ns"] for r in rows)
    counters = [r.get("pmu") for r in rows]
    all_known = all(c is not None and "error" not in c and c.get("scaled") is not None for c in counters)
    merged = None
    if all_known:
        keys = set(counters[0]["raw"])
        if not all(set(c["raw"]) == keys for c in counters):
            raise ValueError("PMU group changed within phase")
        enabled, running = (sum(c[k] for c in counters) for k in ("enabled_ns","running_ns"))
        merged = {"raw":{k:sum(c["raw"][k] for c in counters) for k in keys},
            "scaled":{k:sum(c["scaled"][k] for c in counters) for k in keys},
            "enabled_ns":enabled,"running_ns":running,
            "running_fraction":running/enabled if enabled else None,
            "usable_fraction":all(c["usable_fraction"] for c in counters)}
    return {"calls":len(rows),"wall_ms":sum(r["wall_ns"] for r in rows)*1e-6,
        "thread_cpu_ms":cpu*1e-6,"pmu_known_calls":sum(c is not None for c in counters),
        "pmu_usable_calls":sum(c is not None and c.get("usable_fraction",False) for c in counters),
        "pmu":merged,"pmu_metrics":pmu_metrics(merged,cpu),
        "usage":{k:sum(r["usage"][k] for r in rows) for k in ("ru_minflt","ru_majflt","ru_nvcsw","ru_nivcsw")},
        "errors":[r["error"] for r in rows if r["error"]],
        "native_phase_getters_ms":sum(r.get("native_phase_getters_ns",0) for r in rows)*1e-6,
        "native_phase_getters_cpu_ms":sum(r.get("native_phase_getters_cpu_ns",0) for r in rows)*1e-6,
        "native_phases_s":[r.get("native_phases_s") for r in rows if "native_phases_s" in r],
        "native_phase_errors":[r.get("native_phase_errors") for r in rows if r.get("native_phase_errors")]}


def compact(row):
    reply = row["reply"]
    result = reply.get("result",{})
    record = result.get("record",{})
    phases = defaultdict(list)
    for item in result.get("trace",[]):
        phases[item["label"]].append(item)
    cpu = record.get("thread_cpu_ns")
    return {k:row[k] for k in ("pass","fixture","mode","kind","modes","kinds")} | {
        "case_id":row["sample"]["case_id"],"input_sha256":row["sample"]["input_sha256"],
        "ok":reply["ok"],"error":reply.get("error",record.get("error")),
        "source_bitwise":bool((row.get("source_comparison") or {}).get("bitwise")),
        "complete_source_nontiming_match":row["complete_source_nontiming_match"],
        "wall_ms":record["wall_ns"]*1e-6 if "wall_ns" in record else None,
        "thread_cpu_ms":cpu*1e-6 if cpu is not None else None,
        "gc_collections":record.get("gc_collections"),"gc_collection_ns":record.get("gc_collection_ns"),
        "work":{k:record.get(k) for k in ("T","iterations","proposal_qps","refinement_qps","outer_iterations")},
        "outer_usage":result.get("outer_usage"),"pmu":result.get("pmu"),
        "pmu_metrics":pmu_metrics(result.get("pmu"),cpu),"pmu_errors":result.get("pmu_errors",[]),
        "phases":{label:aggregate_phase(items) for label,items in phases.items()},
        "request_start_ns":result.get("outer_start_ns"),"request_end_ns":result.get("outer_end_ns"),
        "boundary_points":{side:{k:v for k,v in result.get(side,{}).items() if k != "values"} |
            {"values":{k:v for k,v in result.get(side,{}).get("values",{}).items() if not k.startswith("/proc/")}}
            for side in ("before","after")}}


def cpu_lines(point):
    raw = point.get("values",{}).get("/proc/stat")
    if raw is None:
        return None
    return {line.split()[0]:list(map(int,line.split()[1:])) for line in raw.splitlines()
            if line.startswith("cpu")}


def background_intervals(boundaries):
    reports = []
    for pass_id, endpoints in sorted(boundaries.items()):
        first, last = endpoints[0], endpoints[-1]
        a,b = cpu_lines(first),cpu_lines(last)
        delta = None
        if a is not None and b is not None and set(a) == set(b):
            delta = {key:[y-x for x,y in zip(a[key],b[key],strict=True)] for key in a}
        busy = ({key:100*(sum(v[:8])-v[3]-v[4])/sum(v[:8]) if sum(v[:8]) > 0 else None
                 for key,v in delta.items()} if delta is not None else None)
        reports.append({"pass":pass_id,"start_ns":first.get("start_ns"),"end_ns":last.get("end_ns"),
            "cpu_tick_deltas":delta,"ticks_per_second":first.get("proc_stat_clock_ticks_per_second"),
            "busy_percent_excluding_idle_iowait":busy,
            "columns":["user","nice","system","idle","iowait","irq","softirq","steal","guest","guest_nice"],
            "scope":"Whole pass, including all methods, profiling and RPC. Guest overlaps user; do not double-count. Not single-request attribution."})
    return reports


def native_attribution(rows, variations):
    selected = [(r,label,p) for r in rows if r["kind"] == "instrumented"
                for label,p in r["phases"].items() if label.startswith("sqp.") and label.endswith(".solve")]
    modes = []
    metric_names = ("instructions","cycles","cpi","cache_misses_per_1000_instructions",
                    "cache_miss_fraction","counted_user_cycles_per_thread_cpu_ns")
    all_variants = [v for v in variations if v["phase"].startswith("sqp.") and v["phase"].endswith(".solve")]
    for mode in sorted({r["mode"] for r,label,p in selected}):
        variants = [v for v in all_variants if v["mode"] == mode]
        eligible = [v for v in variants if v["attribution_eligible"]]
        changes = {k:[] for k in ("thread_cpu_ms",*metric_names)}
        for v in eligible:
            a,b = v["fastest_cpu_observation"],v["slowest_cpu_observation"]
            for key in changes:
                x,y = (a[key],b[key]) if key == "thread_cpu_ms" else (a["pmu_metrics"].get(key),b["pmu_metrics"].get(key))
                changes[key].append(100*(y/x-1) if x and y is not None else None)
        normalized = defaultdict(list)
        group = defaultdict(list)
        for row,label,p in selected:
            if row["mode"] == mode:
                group[(row["case_id"],label)].append(p)
        eligible_keys = {(v["case_id"],v["phase"]) for v in eligible}
        for key,values in group.items():
            if key not in eligible_keys:
                continue
            cpus = [p["thread_cpu_ms"] for p in values]
            for name in metric_names:
                pairs = [(p["thread_cpu_ms"],p["pmu_metrics"].get(name)) for p in values
                         if p["pmu_metrics"]["usable"] and p["thread_cpu_ms"] > 0 and
                         p["pmu_metrics"].get(name) is not None and p["pmu_metrics"][name] > 0]
                if len(pairs) != len(values):
                    continue
                a,b = statistics.median(cpus),statistics.median(v for _,v in pairs)
                normalized[name].extend((math.log(x/a),math.log(y/b)) for x,y in pairs)
        correlations = {}
        for name in metric_names:
            pairs = normalized[name]
            a,b = [x for x,_ in pairs],[y for _,y in pairs]
            correlations[name] = {"eligible_observations":len(pairs),"pearson_r":
                statistics.correlation(a,b) if len(a)>1 and statistics.pstdev(a)>0 and statistics.pstdev(b)>0 else None}
        modes.append({"mode":mode,"case_observation_groups":len(variants),
            "distinct_complete_input_hashes":len({row["input_sha256"] for row,label,p in selected if row["mode"] == mode}),
            "attribution_eligible_groups":len(eligible),"excluded_attribution_groups":len(variants)-len(eligible),
            "all_groups_same_recorded_work_counters":bool(variants) and all(v["same_recorded_work_counters"] for v in variants),
            "all_groups_complete_source_nontiming_identity":bool(variants) and all(v["complete_source_nontiming_identity"] for v in variants),
            "all_groups_same_call_count":all(v["same_phase_call_count"] for v in variants),
            "slowest_minus_fastest_cpu_support_percent":{k:stats(v) for k,v in changes.items()},
            "within_input_log_median_normalized_cpu_correlations":correlations})
    return {"native_observations":len(selected),"modes":modes,
        "archived_case_observations":len({row["case_id"] for row,label,p in selected}),
        "distinct_complete_input_hashes":len({row["input_sha256"] for row,label,p in selected}),
        "case_arm_groups":len({(row["case_id"],row["mode"]) for row,label,p in selected}),
        "distinct_complete_input_arm_combinations":len({(row["input_sha256"],row["mode"]) for row,label,p in selected}),
        "usage":{k:{"observations_with_event":sum(p["usage"][k] != 0 for _,_,p in selected),
                    "events":sum(p["usage"][k] for _,_,p in selected)}
                 for k in ("ru_minflt","ru_majflt","ru_nvcsw","ru_nivcsw")},
        "original_named_tail_variations":[v for v in all_variants if v["case_id"] in
                                         ("new_03_nominal","new_05_nominal","new_06_nominal")],
        "scope":"Exploratory instrumented association. The 48 nominal/gust cycle-0 observation labels contain 24 distinct complete numerical inputs; six repeats and 144 case-by-arm groups are not independent inputs. No independent-sample CI, causal mediation, or formal latency claim. CPU = instructions * CPI / (counted cycles per CPU time) approximately, so CPU/CPI correlation is largely algebraic when other factors are stable. Generic cache events are not memory-stall cycles or bandwidth. CPU-normalized cycle ratios include observer-window mismatch."}


def analyze(directory):
    registration, summary = read(directory/"registration.json"),read(directory/"summary.json")
    raw = directory/"observations.jsonl.gz"
    if digest(raw) != summary["raw_sha256"] or digest(directory/"registration.json") != summary["registration_sha256"]:
        raise ValueError("Profile evidence hash mismatch")
    expected = {(task["pass"],task["fixture"],mode,kind) for task in registration["schedule"]
                for mode in task["modes"] for kind in task["kinds"]}
    if len(expected) != registration["expected_requests"]:
        raise ValueError("Registered schedule census differs from declared requests")
    rows, seen, boundaries = [],set(),defaultdict(list)
    with gzip.open(raw,"rt") as f:
        for line in f:
            original = json.loads(line)
            row = compact(original)
            key = tuple(row[k] for k in ("pass","fixture","mode","kind"))
            if key in seen:
                raise ValueError("Duplicate profiling request")
            if key not in expected:
                raise ValueError("Unregistered profiling request")
            sample = registration["samples"][row["fixture"]]
            if original["sample"] != sample:
                raise ValueError("Profiling request differs from registered complete input")
            restored = {k:sample[k] for k in ("state","previous_controls","elapsed_stages")}
            if value_hash(restored) != sample["input_sha256"]:
                raise ValueError("Profiling complete state/history input hash changed")
            seen.add(key)
            rows.append(row)
            if original["reply"]["ok"]:
                result = original["reply"]["result"]
                boundaries[row["pass"]].extend([result["before"],result["after"]])
    grouped = defaultdict(list)
    variation = defaultdict(list)
    for row in rows:
        grouped[(row["pass"],row["mode"],row["kind"])].append(row)
        if row["kind"] == "instrumented":
            for phase,value in row["phases"].items():
                variation[(row["case_id"],row["mode"],phase)].append({"pass":row["pass"],"work":row["work"],
                    "complete_source_nontiming_match":row["complete_source_nontiming_match"],
                    "source_bitwise":row["source_bitwise"],**value})
    groups = [{"pass":key[0],"mode":key[1],"kind":key[2],"requests":len(values),
        "wall_ms":stats(r["wall_ms"] for r in values),"thread_cpu_ms":stats(r["thread_cpu_ms"] for r in values),
        "valid_numerical_requests":sum(r["source_bitwise"] and r["complete_source_nontiming_match"] for r in values),
        "pmu_usable_requests":sum(r["pmu_metrics"]["usable"] for r in values),
        "pmu_missing_requests":sum(r["pmu"] is None for r in values),
        "pmu_running_fraction":stats(r["pmu"].get("running_fraction") if r["pmu"] else None for r in values),
        "maximum_request":max(values,key=lambda r:r["wall_ms"] if r["wall_ms"] is not None else -math.inf)}
        for key,values in sorted(grouped.items())]
    variabilities = []
    for key,values in sorted(variation.items()):
        fastest,slowest = min(values,key=lambda r:r["thread_cpu_ms"]),max(values,key=lambda r:r["thread_cpu_ms"])
        same_counters = (all(all(v is not None for v in r["work"].values()) for r in values) and
                         len({json.dumps(v["work"],sort_keys=True) for v in values}) == 1)
        source_identity = all(v["complete_source_nontiming_match"] and v["source_bitwise"] for v in values)
        same_calls = len({v["calls"] for v in values}) == 1
        variabilities.append({"case_id":key[0],"mode":key[1],"phase":key[2],"repetitions":len(values),
            "same_recorded_work_counters":same_counters,"complete_source_nontiming_identity":source_identity,
            "same_phase_call_count":same_calls,
            "attribution_eligible":len(values) == 6 and same_counters and source_identity and same_calls and not any(v["errors"] for v in values),
            "thread_cpu_ms":stats(v["thread_cpu_ms"] for v in values),
            "pmu_metrics":{name:stats(v["pmu_metrics"].get(name) for v in values) for name in
                ("instructions","cycles","cpi","cache_misses_per_1000_instructions","cache_miss_fraction","counted_user_cycles_per_thread_cpu_ns")},
            "fastest_cpu_observation":fastest,"slowest_cpu_observation":slowest})
    index = {(r["pass"],r["fixture"],r["mode"],r["kind"]):r for r in rows}
    pairs = []
    method_pairs = []
    for row in rows:
        if row["kind"] != "instrumented":
            continue
        plain = index.get((row["pass"],row["fixture"],row["mode"],"plain"))
        delta = lambda a,b:None if a is None or b is None else a-b
        pair = {"pass":row["pass"],"case_id":row["case_id"],"mode":row["mode"],
            "instrumented_minus_plain_wall_ms":delta(row["wall_ms"],plain["wall_ms"]) if plain else None,
            "instrumented_minus_plain_cpu_ms":delta(row["thread_cpu_ms"],plain["thread_cpu_ms"]) if plain else None,
            "meaning":"Sequential observer-overhead association, no subtraction or causal correction"}
        pairs.append(pair)
        if row["mode"] == "paces":
            for comparator in ("previous_paces","full"):
                old = index.get((row["pass"],row["fixture"],comparator,"instrumented"))
                if old is None:
                    method_pairs.append({"pass":row["pass"],"case_id":row["case_id"],
                                         "comparator":comparator,"missing_comparator":True})
                    continue
                phase_pairs = {}
                for label in sorted(set(row["phases"]) | set(old["phases"])):
                    new_phase,old_phase = row["phases"].get(label),old["phases"].get(label)
                    phase_pairs[label] = {"new":new_phase,"old":old_phase,
                        "delta_cpu_ms":delta(new_phase["thread_cpu_ms"],old_phase["thread_cpu_ms"])
                            if new_phase is not None and old_phase is not None else None,
                        "pmu_delta":{key:delta(new_phase["pmu_metrics"].get(key),old_phase["pmu_metrics"].get(key))
                            for key in ("instructions","cycles","cpi","cache_misses_per_1000_instructions",
                                        "cache_miss_fraction","counted_user_cycles_per_thread_cpu_ns")}
                            if new_phase is not None and old_phase is not None else None}
                method_pairs.append({"pass":row["pass"],"case_id":row["case_id"],"comparator":comparator,
                    "method_order":row["modes"],"instrumentation_order":row["kinds"],
                    "same_selected_horizon_and_refinement_iterations":all(row["work"][k] is not None and row["work"][k] == old["work"][k]
                        for k in ("T","iterations","refinement_qps")),
                    "new_work":row["work"],"old_work":old["work"],"phases":phase_pairs})
    return {"scope":__doc__,"source_summary":summary,"registration_sha256":digest(directory/"registration.json"),
        "raw_sha256":digest(raw),"report_source_sha256":digest(__file__),"events":registration["events"],
        "expected_requests":registration["expected_requests"],"retained_requests":len(rows),
        "archived_case_observations":len({r["case_id"] for r in rows}),
        "distinct_complete_input_hashes":len({r["input_sha256"] for r in rows}),
        "complete_census":seen == expected,
        "missing_registered_requests":[list(key) for key in sorted(expected-seen)],
        "all_requests":rows,"groups":groups,"phase_variation":variabilities,"instrumentation_pairs":pairs,
        "same_input_method_pairs":method_pairs,
        "native_sqp_attribution":native_attribution(rows,variabilities),
        "known_original_tails":[r for r in rows if r["case_id"] in ("new_03_nominal","new_05_nominal","new_06_nominal")],
        "background_pass_intervals":background_intervals(boundaries),
        "interpretation":"All instrumented intervals include observer effects; PMU windows enclose clock/RUSAGE reads. CPUfreq/temperature are boundary points. Native intervals overlap. Missing PMU is null. No new causal claim from a single PMU ratio."}


def text(report):
    lines = ["# Fixed-work CPU profile", "",report["interpretation"],"",
        f"Retained {report['retained_requests']}/{report['expected_requests']} requests; numerical validation: {report['source_summary']['numerically_valid']}; PMU group: {report['events']}.","",
        "| Pass | Arm | Instrumentation | Requests | CPU P95 (ms) | Wall P95 (ms) | Valid PMU | Missing PMU |",
        "|---|---|---|---:|---:|---:|---:|---:|"]
    for g in report["groups"]:
        lines.append(f"| {g['pass']} | {g['mode']} | {g['kind']} | {g['requests']} | {g['thread_cpu_ms']['p95']} | {g['wall_ms']['p95']} | {g['pmu_usable_requests']} | {g['pmu_missing_requests']} |")
    n = report["native_sqp_attribution"]
    lines += ["", "## Native SQP with source-verified outputs and recorded work", "", n["scope"], "",
        "Each row summarizes the slowest versus fastest thread-CPU observation within each archived case's six-pass group. Forty-eight case labels per method contain 24 distinct complete inputs. These are descriptive instrumented extrema, not independent samples or a formal end-to-end latency improvement.", "",
        "| Arm | Case-observation groups | CPU increase median / P95 (%) | Instruction change min / max (%) | CPI increase median / P95 (%) | Cycles per CPU-time change median (%) |",
        "|---|---:|---:|---:|---:|---:|"]
    for mode in n["modes"]:
        v = mode["slowest_minus_fastest_cpu_support_percent"]
        cpu,ins,cpi,ratio = (v[k] for k in ("thread_cpu_ms","instructions","cpi","counted_user_cycles_per_thread_cpu_ns"))
        lines.append(f"| {mode['mode']} | {mode['case_observation_groups']} | {cpu['p50']} / {cpu['p95']} | {ins['min']} / {ins['max']} | {cpi['p50']} / {cpi['p95']} | {ratio['p50']} |")
    lines += ["", "## Previously observed tail inputs", "",
        "| Case | Arm | Fastest SQP CPU (ms) | Slowest SQP CPU (ms) | CPI fast / slow | Cache misses per 1000 instructions fast / slow |",
        "|---|---|---:|---:|---:|---:|"]
    for v in n["original_named_tail_variations"]:
        a,b = v["fastest_cpu_observation"],v["slowest_cpu_observation"]
        lines.append(f"| {v['case_id']} | {v['mode']} | {a['thread_cpu_ms']} | {b['thread_cpu_ms']} | {a['pmu_metrics']['cpi']} / {b['pmu_metrics']['cpi']} | {a['pmu_metrics']['cache_misses_per_1000_instructions']} / {b['pmu_metrics']['cache_misses_per_1000_instructions']} |")
    lines += ["", "The JSON retains every request, every known original tail, all per-phase six-pass distributions, the fastest/slowest CPU support observations and their instructions/cycles/CPI/cache counters. Work/call-count identity is reported before interpreting phase variability. The plain/instrumented pairs are not a correction to deployment latency. Whole-pass CPU accounting includes profiling, RPC and other activity; single-request jiffy deltas are not interpreted.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    out = args.out or args.data/"analysis"
    out.mkdir(parents=True,exist_ok=True)
    result = analyze(args.data)
    artifact = write_compressed(out/"attribution.json.gz",result)
    write(out/"summary.json",compact_summary(result) | {"complete_artifact":artifact})
    write(out/"artifact_manifest.json",{"complete_artifact":artifact,"summary_sha256":digest(out/"summary.json"),
        "report_source_sha256":digest(__file__),"raw_sha256":result["raw_sha256"],
        "registration_sha256":result["registration_sha256"]})
    (out/"attribution.md").write_text(text(result))
    # This is only the previous generated representation, never raw evidence.
    # The full canonical compressed artifact is verified before retiring it.
    with gzip.open(out/"attribution.json.gz","rt") as stream:
        if json.load(stream) != result:
            raise ValueError("Compressed report round-trip failed")
    (out/"attribution.json").unlink(missing_ok=True)
    print(json.dumps({k:result[k] for k in ("retained_requests","complete_census","events")},indent=2))


if __name__ == "__main__":
    main()
