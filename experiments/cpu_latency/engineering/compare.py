"""Pair unchanged profiles across documented current-user affinity exclusion."""
import argparse
import json
from pathlib import Path

from .profile import digest, read, write
from .report import analyze, write_compressed


def change(after,before):
    return None if after is None or before is None else after-before


def percent(after,before):
    return None if after is None or not before else 100*(after/before-1)


def compare(before_dir,after_dir):
    registrations = [read(path/"registration.json") for path in (before_dir,after_dir)]
    equality_fields = ("source","sources","engineering_sources","samples","schedule","events","expected_requests","runtime","affinity","platform","normal_gc")
    checks = {key:registrations[0][key] == registrations[1][key] for key in equality_fields}
    if not all(checks.values()):
        raise ValueError("The profiling interventions changed more than background-thread affinity exclusion: "+str(checks))
    before,after = analyze(before_dir),analyze(after_dir)
    if not all(r["complete_census"] and r["source_summary"]["numerically_valid"] for r in (before,after)):
        raise ValueError("Both complete numerical audits are required; retain failed runs separately")
    if not all(row["source_bitwise"] and row["complete_source_nontiming_match"] and row["error"] is None
               for report in (before,after) for row in report["all_requests"]):
        raise ValueError("Every paired request must preserve its complete source decision and non-timing outputs")
    key = lambda r:tuple(r[k] for k in ("pass","fixture","mode","kind"))
    old = {key(r):r for r in before["all_requests"]}
    new = {key(r):r for r in after["all_requests"]}
    if set(old) != set(new):
        raise ValueError("Paired request census differs")
    pairs = []
    for k in sorted(old):
        a,b = old[k],new[k]
        if (a["input_sha256"],a["work"]) != (b["input_sha256"],b["work"]):
            raise ValueError("Paired complete input or numerical work changed")
        phases = {}
        for label in sorted(set(a["phases"]) | set(b["phases"])):
            x,y = a["phases"].get(label),b["phases"].get(label)
            phases[label] = {"before":x,"after":y,
                "thread_cpu_change_percent":percent(y["thread_cpu_ms"],x["thread_cpu_ms"]) if x is not None and y is not None else None,
                "pmu_change_percent":{m:percent(y["pmu_metrics"].get(m),x["pmu_metrics"].get(m)) for m in
                    ("instructions","cycles","cpi","cache_misses_per_1000_instructions","counted_user_cycles_per_thread_cpu_ns")}
                    if x is not None and y is not None else None}
        pairs.append({"pass":k[0],"fixture":k[1],"mode":k[2],"kind":k[3],"case_id":a["case_id"],
            "input_sha256":a["input_sha256"],
            "before_wall_ms":a["wall_ms"],"after_wall_ms":b["wall_ms"],
            "wall_delta_ms":change(b["wall_ms"],a["wall_ms"]),
            "thread_cpu_delta_ms":change(b["thread_cpu_ms"],a["thread_cpu_ms"]),"phases":phases})
    groupkey = lambda g:(g["pass"],g["mode"],g["kind"])
    oldgroups = {groupkey(g):g for g in before["groups"]}
    groups = []
    for b in after["groups"]:
        a = oldgroups[groupkey(b)]
        groups.append({"pass":b["pass"],"mode":b["mode"],"kind":b["kind"],
            "before_wall_ms":a["wall_ms"],"after_wall_ms":b["wall_ms"],
            "p95_delta_ms":change(b["wall_ms"]["p95"],a["wall_ms"]["p95"]),
            "p95_change_percent":percent(b["wall_ms"]["p95"],a["wall_ms"]["p95"]),
            "before_usable_pmu":a["pmu_usable_requests"],"after_usable_pmu":b["pmu_usable_requests"]})
    return {"scope":__doc__,"paired_requests":len(pairs),"registration_equality":checks,
        "before_registration_sha256":before["registration_sha256"],"after_registration_sha256":after["registration_sha256"],
        "before_raw_sha256":before["raw_sha256"],"after_raw_sha256":after["raw_sha256"],
        "comparison_source_sha256":digest(__file__),"analysis_source_sha256":digest(Path(__file__).with_name("report.py")),
        "comparison_protocol_sha256":digest(Path(__file__).with_name("comparison_protocol.md")),
        "groups":groups,"all_pairs":pairs,
        "before_native_attribution":before["native_sqp_attribution"],"after_native_attribution":after["native_sqp_attribution"],
        "before_background":before["background_pass_intervals"],"after_background":after["background_pass_intervals"],
        "interpretation":"Engineering current-user background-thread affinity exclusion with unchanged algorithms; root/system and other-user workloads remain unconstrained. The coordinator separately verifies masks and restoration. Not hard/system-wide isolation or entire-machine exclusivity. All observations retained; no observer subtraction or deployment 5ms claim. CPI/CPU correlation alone is algebraic, not independent causal evidence."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before",type=Path,required=True)
    parser.add_argument("--after",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args = parser.parse_args()
    result = compare(args.before,args.after)
    args.out.mkdir(parents=True,exist_ok=True)
    artifact = write_compressed(args.out/"comparison.json.gz",result)
    summary = {k:v for k,v in result.items() if k != "all_pairs"}
    summary["complete_artifact"] = artifact
    write(args.out/"summary.json",summary)
    write(args.out/"artifact_manifest.json",{"complete_artifact":artifact,"summary_sha256":digest(args.out/"summary.json"),
        "comparison_source_sha256":digest(__file__),"analysis_source_sha256":result["analysis_source_sha256"]})
    lines = ["# Background-thread affinity engineering comparison","",result["interpretation"],"",
        "| Pass | Arm | Instrumentation | Before P95 (ms) | After P95 (ms) | Change (%) |",
        "|---|---|---|---:|---:|---:|"]
    for g in result["groups"]:
        lines.append(f"| {g['pass']} | {g['mode']} | {g['kind']} | {g['before_wall_ms']['p95']} | {g['after_wall_ms']['p95']} | {g['p95_change_percent']} |")
    lines += ["","JSON preserves every paired request and native phase, all original named tails, both complete native variability summaries, PMU coverage and whole-pass CPU accounting.",""]
    (args.out/"comparison.md").write_text("\n".join(lines))
    print(json.dumps({"paired_requests":result["paired_requests"],"registrations_match":all(result["registration_equality"].values())},indent=2))


if __name__ == "__main__":
    main()
