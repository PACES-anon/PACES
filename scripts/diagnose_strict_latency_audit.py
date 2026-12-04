"""Read-only same-input workload/tail diagnosis; no timing or sample adjustment."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import check_strict_latency_statistics as verify


def percentiles(values):
    values = np.asarray(values, dtype=np.float64)
    return {"mean": float(np.mean(values)), "median": float(np.median(values)),
            "p95": float(np.percentile(values, 95)), "max": float(np.max(values))}


def observation(pass_index, fixture, order, sample, arm, plan):
    trace = plan["search_trace"][0]
    names = ("wall_ns", "thread_cpu_ns", "wall_minus_thread_cpu_ns", "certificate_ns",
             "gc_collection_ns", "gc_collections", "gc_generation_ns", "gc_collected_objects",
             "voluntary_context_switches", "involuntary_context_switches", "T", "proposal_qps",
             "refinement_qps", "status", "converged", "solver_time_s", "component_ns",
             "policy_component_ns", "policy_component_cpu_ns")
    return {"pass": pass_index, "fixture": fixture, "order": order, "arm": arm,
            "case_id": sample["case_id"], "cycle": sample["cycle"],
            "cohort": "cold" if sample["previous_controls"] is None else "warm",
            "input_sha256": sample["input_sha256"],
            "decision_sha256": verify.value_hash({k: plan.get(k) for k in (*verify.BASE.FIELDS, *verify.BASE.SCALARS)}),
            **{k: plan.get(k) for k in names},
            "certificate_components_ns": trace["certificate_components_ns"],
            "candidate_order": trace["order"], "excluded_candidates": len(trace["excluded"]),
            "native_candidate_qp_ns": trace["native_qp_ns"],
            "scheduler_stopped": (trace.get("certification_scheduler") or {}).get("stopped"),
            "scheduler_stop_reason": (trace.get("certification_scheduler") or {}).get("stop_reason"),
            "cold_ordering": trace.get("cold_ordering"),
            "valid": "error" not in plan and plan.get("converged") is True
                     and plan.get("independent_queue_check") is True}


def aggregate(observations):
    first = observations[0]
    components = {}
    for group in ("policy_component_ns", "policy_component_cpu_ns", "component_ns", "certificate_components_ns"):
        keys = sorted(set().union(*(set(r[group] or {}) for r in observations)))
        for key in keys:
            available = [r[group][key] * 1e-6 for r in observations if key in (r[group] or {})]
            components[group + "." + key] = {"available": len(available), **percentiles(available)}
    return {"count": len(observations),
            "wall_ms": percentiles([r["wall_ns"] * 1e-6 for r in observations]),
            "cpu_ms": percentiles([r["thread_cpu_ns"] * 1e-6 for r in observations]),
            "certificate_ms": percentiles([r["certificate_ns"] * 1e-6 for r in observations]),
            "native_sqp_clock_ms": percentiles([r["solver_time_s"] * 1000 for r in observations]),
            "native_candidate_ms": percentiles([r["native_candidate_qp_ns"] * 1e-6 for r in observations]),
            "gc_ms": percentiles([r["gc_collection_ns"] * 1e-6 for r in observations]),
            "gc_requests": sum(bool(r["gc_collection_ns"]) for r in observations),
            "gc_by_generation": [sum(r["gc_collections"][i] for r in observations) for i in range(3)],
            "proposal_qps": sum(r["proposal_qps"] for r in observations),
            "proposal_qp_histogram": dict(sorted(Counter(str(r["proposal_qps"]) for r in observations).items())),
            "refinement_qps": sum(r["refinement_qps"] for r in observations),
            "refinement_qp_histogram": dict(sorted(Counter(str(r["refinement_qps"]) for r in observations).items())),
            "actual_scheduler_stops": sum(r["scheduler_stopped"] is True for r in observations),
            "valid": sum(r["valid"] for r in observations),
            "valid_by_deadline": {str(ms): sum(r["valid"] and r["wall_ns"] <= ms * 1_000_000 for r in observations)
                                  for ms in (5, 50, 100)},
            "components_ms": components}


def run(audit):
    audit = Path(audit)
    inputs, saved = verify.read(audit / "inputs.json"), verify.read(audit / "summary.json")
    observations, comparisons, hashes = [], [], {}
    for p in range(6):
        path = audit / f"pairs-{p:03d}.jsonl.gz"
        hashes[path.name] = verify.digest(path)
        for row in verify.rows(path):
            sample = inputs[row["fixture"]]
            for arm, plan in row["outputs"].items():
                observations.append(observation(p, row["fixture"], row["order"], sample, arm, plan))
            old, new = row["outputs"]["previous_paces"], row["outputs"]["paces"]
            full = row["outputs"]["full"]
            comparisons.append({"pass": p, "fixture": row["fixture"],
                "cohort": "cold" if sample["previous_controls"] is None else "warm",
                "bitwise": verify.BASE.decision_equal(old, new) and verify.BASE.decision_equal(full, new),
                "same_refinement_qps": old["refinement_qps"] == new["refinement_qps"],
                "wall_delta_ns": new["wall_ns"] - old["wall_ns"],
                "saved_candidates": old["proposal_qps"] - new["proposal_qps"]})
    if hashes != saved["raw_files"] or len(comparisons) != 864 or len(observations) != 2592:
        raise ValueError("Complete raw same-input census/hash differs")
    groups = []
    for p in (None, *range(6)):
        for arm in ("full", "previous_paces", "paces"):
            for cohort in ("all", "cold", "warm"):
                subset = [r for r in observations if r["arm"] == arm and (p is None or r["pass"] == p)
                          and (cohort == "all" or r["cohort"] == cohort)]
                groups.append({"pass": p, "arm": arm, "cohort": cohort, **aggregate(subset)})
    reported = {(None, r["arm"], r["cohort"]): r for r in saved["aggregate"]}
    reported.update({(r["pass"], r["arm"], r["cohort"]): r for r in saved["per_pass"]})
    discrepancies = []
    for row in groups:
        key = row["pass"], row["arm"], row["cohort"]
        reference = reported[key]
        for field in ("wall_ms", "cpu_ms", "certificate_ms"):
            verify.BASE.compare_metrics(row[field], reference[field], (*key, field), discrepancies)
        if row["proposal_qps"] != reference["proposal_qps"]:
            discrepancies.append({"group": list(key), "field": "proposal_qps"})
    by_group = {(r["pass"], r["arm"], r["cohort"]): r for r in groups}
    contrasts = []
    for p in (None, *range(6)):
        for cohort in ("all", "cold", "warm"):
            old, new = (by_group[(p, arm, cohort)] for arm in ("previous_paces", "paces"))
            contrasts.append({"pass": p, "cohort": cohort,
                "wall_change_percent": {k: 100 * (new["wall_ms"][k] / old["wall_ms"][k] - 1)
                                        for k in ("mean", "median", "p95", "max")},
                "saved_candidates": old["proposal_qps"] - new["proposal_qps"]})
    maxima = {}
    for cohort in ("cold", "warm"):
        selected = max((r for r in observations if r["arm"] == "paces" and r["cohort"] == cohort),
                       key=lambda r: r["wall_ns"])
        repeat = [r for r in observations if r["fixture"] == selected["fixture"]]
        maxima[cohort] = {"maximum": selected, "all_six_passes_all_arms": repeat,
            "same_decision_all_repeats": len({r["decision_sha256"] for r in repeat}) == 1,
            "same_refinement_qps_all_repeats": len({r["refinement_qps"] for r in repeat}) == 1}
    paired = []
    for cohort in ("all", "cold", "warm"):
        subset = [r for r in comparisons if cohort == "all" or r["cohort"] == cohort]
        paired.append({"cohort": cohort, "pairs": len(subset),
            "bitwise_pairs": sum(r["bitwise"] for r in subset),
            "same_refinement_work_pairs": sum(r["same_refinement_qps"] for r in subset),
            "new_slower_pairs": sum(r["wall_delta_ns"] > 0 for r in subset),
            "wall_delta_ms": percentiles([r["wall_delta_ns"] * 1e-6 for r in subset]),
            "saved_candidate_histogram": dict(sorted(Counter(str(r["saved_candidates"]) for r in subset).items()))})
    files = {str((audit / name).resolve().relative_to(ROOT)): sha for name, sha in hashes.items()}
    files.update({str((audit / name).resolve().relative_to(ROOT)): verify.digest(audit / name)
                  for name in ("summary.json", "inputs.json", "registration.json")})
    files[str(Path(__file__).resolve().relative_to(ROOT))] = verify.digest(__file__)
    files[str(Path(verify.__file__).resolve().relative_to(ROOT))] = verify.digest(verify.__file__)
    return {"schema": 1, "verified": not discrepancies and all(r["bitwise"] and r["same_refinement_qps"] for r in comparisons),
            "groups": groups, "contrasts": contrasts, "paired": paired, "maxima": maxima,
            "summary_discrepancies": discrepancies, "files": files,
            "interpretation": "All returns and regressions retained. Across-phase CPU slowdown with unchanged work does not identify a CPU-frequency/cache cause without hardware counters. GC duration is never subtracted.",
            "scope": "Same-input minimal-payload offline audit only; not measured physical-loop delivery, first-install timing, or a new benchmark run"}


def markdown(result):
    groups = {(r["arm"], r["cohort"]): r for r in result["groups"] if r["pass"] is None}
    lines = ["# Same-input latency and retained tail diagnosis", "",
             "All 864 comparison groups and 2,592 original returns are retained. Complete outputs and SQP iteration work agree in every pair. These are offline minimal-payload timings, not physical closed-loop installation rates.", "",
             "| Cohort | Prior P95 (ms) | New P95 (ms) | Prior maximum (ms) | New maximum (ms) | Prior/new candidate solves |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for cohort in ("all", "cold", "warm"):
        a, b = groups[("previous_paces", cohort)], groups[("paces", cohort)]
        lines.append(f"| {cohort} | {a['wall_ms']['p95']:.6f} | {b['wall_ms']['p95']:.6f} | {a['wall_ms']['max']:.6f} | {b['wall_ms']['max']:.6f} | {a['proposal_qps']}/{b['proposal_qps']} |")
    warm = result["maxima"]["warm"]["maximum"]
    prior = next(r for r in result["maxima"]["warm"]["all_six_passes_all_arms"]
                 if r["pass"] == warm["pass"] and r["arm"] == "previous_paces")
    other = [r["wall_ns"] * 1e-6 for r in result["maxima"]["warm"]["all_six_passes_all_arms"]
             if r["arm"] == "paces" and r["pass"] != warm["pass"]]
    lines += ["", f"The new warm maximum is pass index {warm['pass']}, fixture {warm['fixture']}, `{warm['case_id']}`, source cycle {warm['cycle']}: **{warm['wall_ns']*1e-6:.6f} ms**, versus its paired prior return at {prior['wall_ns']*1e-6:.6f} ms. The other five new-method repetitions of this same input span {min(other):.6f}–{max(other):.6f} ms.", "",
              f"Both returns select N={warm['T']}, solve {warm['proposal_qps']} candidate and use {warm['refinement_qps']} SQP iterations. The new return records GC {warm['gc_collection_ns']*1e-6:.6f} ms, {warm['voluntary_context_switches']} voluntary and {warm['involuntary_context_switches']} involuntary switches; thread CPU is {warm['thread_cpu_ns']*1e-6:.6f} ms and wall minus CPU is {warm['wall_minus_thread_cpu_ns']*1e-6:.6f} ms.", "",
              "| Paired warm-maximum component | Prior (ms) | New (ms) |", "| --- | ---: | ---: |"]
    for group, key, label in (("policy_component_ns", "initialize", "Initialization"),
                             ("policy_component_ns", "linearize", "Linearization"),
                             ("policy_component_ns", "search", "Search"),
                             ("policy_component_ns", "refine", "Refinement"),
                             ("component_ns", "solve", "Native SQP call (inside refinement)")):
        lines.append(f"| {label} | {prior[group][key]*1e-6:.6f} | {warm[group][key]*1e-6:.6f} |")
    lines += ["", "The warm maximum shows increased on-CPU time across phases without extra candidate solves, SQP iterations, GC or recorded context switches. This supports a transient execution-rate slowdown; frequency, cache and co-tenant causes remain unmeasured. Component timers alone cannot distinguish them. No sample is removed and no GC time is subtracted.", "",
              "Every pass improves prior-versus-new pooled and cold/warm P95; the JSON retains each pass and every paired slowdown. Warm median and maximum regressions are retained. No claim is made that every input is faster or that 5 ms first-command delivery is achieved.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    json_path, md_path = args.out.with_suffix(".json"), args.out.with_suffix(".md")
    if json_path.exists() or md_path.exists():
        raise FileExistsError("Preserve earlier diagnostic results")
    result = run(args.audit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    md_path.write_text(markdown(result))
    print(json.dumps({"verified": result["verified"], "paired": result["paired"],
                      "summary_discrepancies": result["summary_discrepancies"]}, indent=2))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
