"""Read-only attribution of the completed, immutable AGX three-arm acquisition.

No solver runs. Marginal percentiles are never added. An additive attribution
uses the actual two order-statistic records interpolating each arm's P95.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SOURCE = ROOT / "experiments/onboard_three_arm/agx_orin64gb/results"
HERE = Path(__file__).resolve().parent
ARMS = ("full", "paces", "fixed_refined")
CERT_PARTS = ("floor_ns", "witness_generation_ns", "dual_validation_ns",
              "face_generation_ns", "upper_validation_ns", "screening_ns", "scheduling_ns")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def quantile(values, p):
    a = sorted(values)
    x = (len(a) - 1) * p
    lo = int(x)
    return a[lo] + (x - lo) * (a[min(lo + 1, len(a) - 1)] - a[lo])


def stats(values, scale=1.):
    values = [float(v) / scale for v in values if v is not None]
    if not values:
        return {"measured_count": 0, "P50": None, "P95": None, "mean": None}
    return {"measured_count": len(values), "min": min(values), "mean": sum(values)/len(values),
            "P50": quantile(values, .5), "P95": quantile(values, .95), "max": max(values)}


def flatten_numeric(value, prefix=""):
    result = {}
    if isinstance(value, dict):
        for key, child in value.items():
            result.update(flatten_numeric(child, f"{prefix}.{key}" if prefix else key))
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        result[prefix] = value
    return result


def extract(group, arm, sample):
    out = group["outputs"][arm]
    trace = out.get("search_trace", [])
    pc = out.get("policy_component_ns", {})
    cert = out.get("certificate_ns")
    native = sum(t["native_qp_ns"] for t in trace) if trace else None
    metrics = {key: out.get(key) for key in (
        "wall_ns", "thread_cpu_ns", "wall_minus_thread_cpu_ns", "backend_wall_ns",
        "certificate_ns", "costate_prepare_ns", "costate_initialize_ns", "gc_collection_ns")}
    for key, value in out["component_ns"].items():
        metrics[f"sqp_{key}_ns"] = value
    for key, value in pc.items():
        metrics[f"policy_{key}_ns"] = value
    for key, value in out.get("policy_component_cpu_ns", {}).items():
        metrics[f"policy_{key}_cpu_ns"] = value
    metrics["candidate_native_qp_ns"] = native
    inclusive = [t.get("canonical_candidate_call_ns") for t in trace]
    metrics["candidate_inclusive_call_ns"] = sum(inclusive) if inclusive and all(v is not None for v in inclusive) else None
    for key in CERT_PARTS:
        metrics[f"certificate_{key}"] = sum(t["certificate_components_ns"].get(key, 0) for t in trace) if trace else None
    schedulers = [t["certification_scheduler"] for t in trace if "certification_scheduler" in t]
    metrics["bootstrap_ns"] = sum(s["bootstrap_ns"] for s in schedulers) if schedulers else None
    metrics["request_after_backend_ns"] = out["wall_ns"] - out["backend_wall_ns"]
    parts = {"request_after_backend": metrics["request_after_backend_ns"],
             "model_build": pc.get("initialize", 0) + pc.get("linearize", 0),
             "certification": cert if cert is not None else 0,
             "candidate_native_qp": native if native is not None else 0,
             "search_other": pc.get("search", 0) - (cert or 0) - (native or 0),
             "refinement": pc["refine"] if pc else out["backend_wall_ns"]}
    parts["policy_other"] = out["backend_wall_ns"] - parts["model_build"] - pc.get("search", 0) - parts["refinement"]
    assert min(parts.values()) >= 0, parts
    assert sum(parts.values()) == out["wall_ns"]
    counters = {key: out.get(key) for key in ("qps", "proposal_qps", "refinement_qps", "iterations",
        "outer_iterations", "line_search_rollouts", "voluntary_context_switches", "involuntary_context_switches")}
    for key in ("gc_collections", "gc_collected_objects", "gc_uncollectable_objects"):
        for generation, value in enumerate(out[key]):
            counters[f"{key}.generation_{generation}"] = value
    for i, t in enumerate(trace):
        for key in ("candidate_solves", "free_attempts", "face_attempts", "tight_attempts", "adjoint_attempts"):
            counters[f"trace.{i}.{key}"] = t.get(key)
        for key in ("certificate_work", "certification_scheduler"):
            counters.update(flatten_numeric(t.get(key, {}), f"trace.{i}.{key}"))
        for j, face in enumerate(t.get("face_witness_diagnostics", [])):
            counters.update(flatten_numeric(face.get("kernel_counters", {}), f"trace.{i}.face.{j}.kernel_counters"))
    for key in ("certificate_reuse", "native_witness_reuse"):
        counters.update(flatten_numeric(out.get(key, {}), key))
    return {"pass": group["pass"], "fixture": group["fixture"], "case_id": sample["case_id"],
            "cycle": sample["cycle"], "arm": arm,
            "cohort": "first" if sample["previous_controls"] is None else "history_restored",
            "T": out["T"], "metrics_ns": metrics, "additive_parts_ns": parts, "counters": counters,
            "candidate_order": [t["order"] for t in trace],
            "bound_evaluations": [[{k: v for k, v in e.items() if k in ("kind", "horizon", "covered")}
                                    for e in t["bound_evaluations"]] for t in trace],
            "scheduler_cold_start": [s["cold_start"] for s in schedulers]}


def p95_attribution(rows):
    ordered = sorted(rows, key=lambda r: (r["metrics_ns"]["wall_ns"], r["pass"], r["fixture"]))
    # Exact rational ranks avoid accidental 95% floating rounding.
    lo, rem = divmod(95 * (len(rows) - 1), 100)
    picked, weights = ordered[lo:lo + 2], [1 - rem/100, rem/100]
    part = {k: sum(w * r["additive_parts_ns"][k] for w, r in zip(weights, picked)) / 1e6
            for k in picked[0]["additive_parts_ns"]}
    return {"rank_1_based": [lo + 1, lo + 2], "weights": weights,
            "P95_ms": sum(w*r["metrics_ns"]["wall_ns"] for w,r in zip(weights,picked))/1e6,
            "additive_parts_at_P95_ms": part,
            "records": [{"pass":r["pass"],"fixture":r["fixture"],"case_id":r["case_id"],"cycle":r["cycle"],
                         "wall_ms":r["metrics_ns"]["wall_ns"]/1e6,"parts_ms":{k:v/1e6 for k,v in r["additive_parts_ns"].items()},
                         "certificate_parts_ms":{k:r["metrics_ns"].get(f"certificate_{k}")/1e6
                            if r["metrics_ns"].get(f"certificate_{k}") is not None else None for k in CERT_PARTS}}
                        for r in picked]}


def main():
    inputs = json.loads((SOURCE / "inputs.json").read_text())
    summary = json.loads((SOURCE / "summary.json").read_text())
    assert summary["protocol_complete"] and summary["verified_within_board"] and not summary["check_failures"]
    hashes = {str(SOURCE.relative_to(ROOT) / name): sha(SOURCE / name) for name in summary["raw_sha256"]}
    assert all(hashes[str(SOURCE.relative_to(ROOT) / name)] == h for name,h in summary["raw_sha256"].items())
    rows = []
    for path in sorted(SOURCE.glob("pairs-*.jsonl.gz")):
        with gzip.open(path,"rt") as stream:
            for line in stream:
                group = json.loads(line)
                rows.extend(extract(group, arm, inputs[group["fixture"]]) for arm in ARMS)
    assert len(rows) == 2592
    cohorts, cycles, patterns = {}, {}, Counter()
    for cohort in ("first", "history_restored"):
        arms = {}
        for arm in ARMS:
            subset = [r for r in rows if r["arm"] == arm and r["cohort"] == cohort]
            keys = sorted({k for r in subset for k in r["metrics_ns"]})
            ckeys = sorted({k for r in subset for k in r["counters"]})
            arms[arm] = {"n":len(subset), "marginal_components_ms":{k:stats([r["metrics_ns"].get(k) for r in subset],1e6) for k in keys},
                         "counters":{k:stats([r["counters"].get(k) for r in subset]) for k in ckeys},
                         "p95_attribution":p95_attribution(subset),
                         "within_5ms":sum(r["metrics_ns"]["wall_ns"] <= 5e6 for r in subset)}
        a,b=arms["paces"]["p95_attribution"],arms["fixed_refined"]["p95_attribution"]
        cohorts[cohort] = {"arms":arms,"PACES_minus_fixed_marginal_P95_gap_ms":a["P95_ms"]-b["P95_ms"],
            "gap_attribution_from_each_arms_actual_P95_ranks_ms":{k:a["additive_parts_at_P95_ms"][k]-b["additive_parts_at_P95_ms"][k] for k in a["additive_parts_at_P95_ms"]}}
    for cycle in sorted({r["cycle"] for r in rows}):
        subset=[r for r in rows if r["arm"]=="paces" and r["cycle"]==cycle]
        cycles[str(cycle)]={"n":len(subset),"timing_ms":{k:stats([r["metrics_ns"].get(k) for r in subset],1e6) for k in subset[0]["metrics_ns"]},
                           "within_5ms":sum(r["metrics_ns"]["wall_ns"] <= 5e6 for r in subset)}
    for r in rows:
        if r["arm"]=="paces":
            patterns[(r["cycle"],(r["metrics_ns"]["bootstrap_ns"] or 0)>0,tuple(tuple(v) for v in r["candidate_order"]))]+=1
    report={"scope":"Immutable prior acquisition. Descriptive hotspot localization only, no new timing campaign.",
            "definitions":["First/history restored follow archived previous_controls, not process cold/warm boot.",
              "Marginal component P50/P95 values are not additive and must never be summed.",
              "The additive P95 attribution interpolates components of the same two wall-time-ranked observations for each arm. The two arms can have different fixture identities at their P95.",
              "Fixed SQP has no horizon search/certificate by construction; its raw missing certificate clock is reported as null, not an observed zero. Decomposition zeros denote absent work, not measured timers.",
              "Candidate native QP is nested within inclusive candidate calls; search_other contains call wrappers and search-to-policy glue. No native sub-timer is subtracted twice.",
              "Refinement contains SQP initialization/solve/recovery, not only solver_time_s. Its subclocks must not be added again.",
              "request_after_backend includes unchanged common queue validation and wrapper/timer overhead; it is not an isolated queue-validation timer.",
              "bootstrap_ns is nested in witness work and optional budget accounting; validation_credit_ns is a budget credit, not extra elapsed work.",
              "wall minus thread CPU is not proof of a particular scheduling/GC cause. No GC collection occurred in these logs."],
            "source_sha256":hashes | {str((SOURCE/'inputs.json').relative_to(ROOT)):sha(SOURCE/'inputs.json'), str((SOURCE/'summary.json').relative_to(ROOT)):sha(SOURCE/'summary.json')},
            "analysis_source_sha256":sha(__file__),"cohorts":cohorts,"PACES_by_recorded_cycle":cycles,
            "PACES_work_patterns":[{"cycle":k[0],"has_free_proposal_batch":k[1],"canonical_orders":k[2],"count":v} for k,v in sorted(patterns.items())]}
    (HERE/'original_hotspots.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    keys=sorted({k for r in rows for k in r["metrics_ns"]})
    with (HERE/'original_components.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['pass','fixture','case_id','cycle','arm','cohort','T']+keys)
        writer.writeheader()
        for r in rows:
            writer.writerow({k:r[k] for k in ['pass','fixture','case_id','cycle','arm','cohort','T']}|r['metrics_ns'])
    print(json.dumps({c:{"P95_gap_ms":v['PACES_minus_fixed_marginal_P95_gap_ms'],"parts_ms":v['gap_attribution_from_each_arms_actual_P95_ranks_ms']} for c,v in cohorts.items()},indent=2))


if __name__ == '__main__':
    main()
