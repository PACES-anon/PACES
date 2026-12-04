"""Summarize every paired native observation from the sealed PMU comparison."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path

from . import compare, report
from .figure import table_rows, MODES, LABELS
from .profile import digest, read, write

FIELDS=("thread_cpu_ms","instructions","cycles","cpi",
        "cache_misses_per_1000_instructions","counted_user_cycles_per_thread_cpu_ns")


def describe(proof):
    tables=table_rows(proof)  # All 864 native calls/profile, not a selected PMU subset.
    native=[]
    for mode in MODES:
        pairs=[r for r in proof["all_pairs"] if r["mode"]==mode and r["kind"]=="instrumented"]
        values={field:{name:[] for name in ("before","after")} for field in FIELDS}
        for row in pairs:
            selected=[v for k,v in row["phases"].items() if k.startswith("sqp.") and k.endswith(".solve")]
            if len(selected)!=1:raise ValueError("Unexpected native SQP census")
            for name in ("before","after"):
                phase=selected[0][name]
                for field in FIELDS:
                    values[field][name].append(phase[field] if field=="thread_cpu_ms" else phase["pmu_metrics"][field])
        modes={name:next(r for r in proof[name+"_native_attribution"]["modes"] if r["mode"]==mode)
               for name in ("before","after")}
        native.append({"mode":mode,"observations_per_profile":len(pairs),
            "complete_source_nontiming_identity":all(m["all_groups_complete_source_nontiming_identity"] for m in modes.values()),
            "same_recorded_work_counters":all(m["all_groups_same_recorded_work_counters"] for m in modes.values()),
            "cpu_span_percent":{name:m["slowest_minus_fastest_cpu_support_percent"]["thread_cpu_ms"] for name,m in modes.items()},
            "all_native_observations":{field:{name:report.stats(v) for name,v in val.items()} for field,val in values.items()},
            "paired_observation_change_percent":{field:report.stats(100*(b/a-1) for a,b in zip(val["before"],val["after"])) for field,val in values.items()},
            "slowest_vs_fastest_support_percent":{name:m["slowest_minus_fastest_cpu_support_percent"] for name,m in modes.items()}})
    background={name:[{"pass":b["pass"],
                       "cpu47_busy_percent":b["busy_percent_excluding_idle_iowait"]["cpu47"],
                       "other_reserved_neighbors_max_busy_percent":max(b["busy_percent_excluding_idle_iowait"]["cpu"+str(cpu)]
                            for cpu in (18,19,20,21,22,42,43,44,45,46))}
                     for b in proof[name+"_background"]] for name in ("before","after")}
    tails=[]
    for name in ("before","after"):
        for row in proof[name+"_native_attribution"]["original_named_tail_variations"]:
            tails.append({"profile":name,"case_id":row["case_id"],"mode":row["mode"],
                "min_cpu_ms":row["thread_cpu_ms"]["min"],"max_cpu_ms":row["thread_cpu_ms"]["max"],
                "cpu_span_percent":100*(row["thread_cpu_ms"]["max"]/row["thread_cpu_ms"]["min"]-1),
                "fastest_support":row["fastest_cpu_observation"],"slowest_support":row["slowest_cpu_observation"]})
    return {"paired_requests":proof["paired_requests"],"archived_case_observations":48,"distinct_complete_inputs":24,
        "native":native,"plain_paces_replay":tables["plain_replay"],
        "plain_paces_above_5_ms":{name:sum(r[name+"_above_5_ms"] for r in tables["plain_replay"]) for name in ("before","after")},
        "background_pass_accounting":background,"original_named_tails":tails,
        "native_usage":{name:proof[name+"_native_attribution"]["usage"] for name in ("before","after")},
        "scope":proof["interpretation"]}


def markdown(result):
    lines=["# CPU attribution after documented affinity exclusion","",result["scope"],"",
        "Both archives retain 1,728 requests, including 864 native SQP calls each. The 48 nominal/gust labels contain 24 distinct complete inputs; all six repeats are retained. Native outputs and recorded work are unchanged. Values below are descriptive; no independent-sample confidence interval is asserted.","",
        "## Native SQP repeat-to-repeat span","",
        "Span is 100 × (maximum/minimum − 1) over the six observations for each labeled case and method. It is not a comparison of different input difficulty.","",
        "| Method | Median span before / after (%) | P95 span before / after (%) | Maximum span before / after (%) |",
        "|---|---:|---:|---:|"]
    for row in result["native"]:
        before,after=(row["cpu_span_percent"][n] for n in ("before","after"))
        lines.append(f"| {LABELS[row['mode']]} | {before['p50']:.3f} / {after['p50']:.3f} | {before['p95']:.3f} / {after['p95']:.3f} | {before['max']:.3f} / {after['max']:.3f} |")
    p95_improved=[LABELS[r["mode"]] for r in result["native"] if r["cpu_span_percent"]["after"]["p95"] < r["cpu_span_percent"]["before"]["p95"]]
    median_increased=[LABELS[r["mode"]] for r in result["native"] if r["cpu_span_percent"]["after"]["p50"] > r["cpu_span_percent"]["before"]["p50"]]
    lines += ["",f"P95 span decreases for: {', '.join(p95_improved) or 'none'}. Median span increases for: {', '.join(median_increased) or 'none'}. Residual spans are preserved; tail reduction is not elimination of ordinary repeat-to-repeat variation.","",
        "## Native PMU distributions","",
        "Each row retains all 288 native calls per method and profile; different input workloads are mixed in these marginal distributions. Paired changes and full fastest/slowest support records remain in diagnosis.json and comparison.json.gz.","",
        "| Method | Metric | Median before / after | P95 before / after | Maximum before / after |","|---|---|---:|---:|---:|"]
    for row in result["native"]:
        for key,label in (("thread_cpu_ms","CPU time (ms)"),("cpi","CPI"),("cache_misses_per_1000_instructions","Generic cache misses / 1,000 instructions")):
            before,after=(row["all_native_observations"][key][n] for n in ("before","after"))
            lines.append(f"| {LABELS[row['mode']]} | {label} | {before['p50']:.6f} / {after['p50']:.6f} | {before['p95']:.6f} / {after['p95']:.6f} | {before['max']:.6f} / {after['max']:.6f} |")
    cache_increased=[LABELS[r["mode"]] for r in result["native"] if r["all_native_observations"]["cache_misses_per_1000_instructions"]["after"]["p50"] > r["all_native_observations"]["cache_misses_per_1000_instructions"]["before"]["p50"]]
    lines += ["",f"Generic cache-miss medians increase for: {', '.join(cache_increased) or 'none'}. This counter need not track every CPU or CPI change. Per-method support values follow; they retain positive and negative differences.","",
        "| Method | Paired instruction-count change min / max (%) | After-run slowest/fastest CPU span P95 (%) | Cache misses/instruction change on those support pairs P95 (%) |",
        "|---|---:|---:|---:|"]
    for r in result["native"]:
        ins=r["paired_observation_change_percent"]["instructions"]
        support=r["slowest_vs_fastest_support_percent"]["after"]
        lines.append(f"| {LABELS[r['mode']]} | {ins['min']:.6f} / {ins['max']:.6f} | {support['thread_cpu_ms']['p95']:.6f} | {support['cache_misses_per_1000_instructions']['p95']:.6f} |")
    lines += ["",
        "CPU ≈ instructions × CPI / (counted cycles per CPU time); a high CPU–CPI correlation is therefore largely algebraic, not an independent causal result. Generic cache events do not identify an L3 miss, memory bandwidth, or stall cause. Point frequency/temperature telemetry and slightly unequal observer windows do not establish interval clock frequency or thermal throttling.","",
        "## Ordinary no-wrapper PACES first-input replay","",
        "| Pass | P95 before / after (ms) | Maximum before / after (ms) | Above 5 ms before / after |","|---|---:|---:|---:|"]
    for r in result["plain_paces_replay"]:
        lines.append(f"| {r['pass']} | {r['before_plain_replay_p95_ms']:.6f} / {r['after_plain_replay_p95_ms']:.6f} | {r['before_plain_replay_max_ms']:.6f} / {r['after_plain_replay_max_ms']:.6f} | {r['before_above_5_ms']} / {r['after_above_5_ms']} |")
    counts=result["plain_paces_above_5_ms"]
    lines += ["",f"Across all 288 labeled replay observations, >5 ms counts are {counts['before']} before and {counts['after']} after. These ordinary request timings exclude the phase wrappers; they still describe engineering replay, not physical first-command installation. Instrumented request latency is never substituted for this table.","",
        "## Original named tails retained","",
        "| Profile | Method | Case | Native CPU min / max (ms) | Span (%) |","|---|---|---|---:|---:|"]
    for r in result["original_named_tails"]:
        lines.append(f"| {r['profile']} | {LABELS[r['mode']]} | {r['case_id']} | {r['min_cpu_ms']:.6f} / {r['max_cpu_ms']:.6f} | {r['cpu_span_percent']:.3f} |")
    lines += ["","## Whole-pass sibling and cache-neighbor accounting","",
        "| Profile | Pass | CPU 47 busy (%) | Maximum busy percentage among other reserved neighbors (%) |","|---|---:|---:|---:|"]
    for name,rows in result["background_pass_accounting"].items():
        for r in rows:lines.append(f"| {name} | {r['pass']} | {r['cpu47_busy_percent']:.3f} | {r['other_reserved_neighbors_max_busy_percent']:.3f} |")
    lines += ["","These are coarse whole-pass /proc/stat jiffy deltas, not per-request load attribution. The application/restoration journal separately documents the current-user thread-affinity intervention. Root/system and other-user work remain unconstrained; this does not establish hard or system-wide isolation.","",
        "| Native usage event | Observations with event before / after | Total events before / after |","|---|---:|---:|"]
    for key in ("ru_minflt","ru_majflt","ru_nvcsw","ru_nivcsw"):
        a,b=(result["native_usage"][n][key] for n in ("before","after"))
        lines.append(f"| {key} | {a['observations_with_event']} / {b['observations_with_event']} | {a['events']} / {b['events']} |")
    lines += ["","Counter co-occurrence does not alone establish a cause. Residual CPU spans, any increased medians or paired slowdowns, and all original tail identities remain in the evidence.",""]
    return "\n".join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison",type=Path,required=True)
    args=parser.parse_args();directory=args.comparison
    manifest=read(directory/"artifact_manifest.json")
    path=directory/manifest["complete_artifact"]["file"]
    if digest(path)!=manifest["complete_artifact"]["sha256"]:raise ValueError("Comparison archive changed")
    if (manifest["comparison_source_sha256"]!=digest(compare.__file__) or
            manifest["analysis_source_sha256"]!=digest(report.__file__)):
        raise ValueError("Regenerate comparison with the current audited analysis sources")
    with gzip.open(path,"rb") as f:raw=f.read()
    if hashlib.sha256(raw).hexdigest()!=manifest["complete_artifact"]["uncompressed_sha256"]:
        raise ValueError("Comparison decompressed payload changed")
    result=describe(json.loads(raw))
    result["evidence"]={"comparison_archive_sha256":digest(path),"comparison_manifest_sha256":digest(directory/"artifact_manifest.json"),
        "diagnosis_source_sha256":digest(__file__),"figure_table_source_sha256":digest(Path(__file__).with_name("figure.py"))}
    write(directory/"diagnosis.json",result)
    (directory/"diagnosis.md").write_text(markdown(result))
    print(json.dumps({"paired_requests":result["paired_requests"],"plain_paces_above_5_ms":result["plain_paces_above_5_ms"]},indent=2))


if __name__=="__main__":main()
