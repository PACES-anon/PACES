"""Read-only refinement-work diagnosis; preserves every formal observation."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import numpy as np

from . import run, selection
from experiments.execution_tail.audit import value_hash

read, write, digest = selection.read, selection.write, selection.digest


def quantiles(values):
    values = list(values)
    known = [v for v in values if isinstance(v, (int, float)) and math.isfinite(v)]
    return {"observations": len(values), "known": len(known), "missing": len(values)-len(known),
            "p50": float(np.quantile(known, .5)) if known else None,
            "p95": float(np.quantile(known, .95)) if known else None,
            "maximum": max(known) if known else None, "sum": sum(known) if known else None}


def compact(episode, plan):
    attempts = plan.get("refinement_attempts", [])
    result = {k: episode[k] for k in ("case_id", "start_id", "condition", "mode", "phase", "budget_ms")}
    result.update({k: plan.get(k) for k in ("cycle", "T", "iterations", "refinement_qps", "proposal_qps", "status",
                  "converged", "refinement_fallback", "iteration_limit", "refinement_work_complete", "residuals",
                  "gc_collections", "voluntary_context_switches", "involuntary_context_switches", "delivery_status")})
    result.update(complete_input_sha256=value_hash({k: plan.get(k) for k in ("state", "previous_controls", "elapsed_stages")}),
                  complete_output_sha256=value_hash({k: plan.get(k) for k in ("T", "J", "queue", "raw_controls", "states", "nominal_states", "residuals")}),
                  attempt_work=[{k: a.get(k) for k in ("backend", "iterations", "qps", "status", "converged", "iteration_limit", "work_recorded", "error")} for a in attempts],
                  attempt_iterations=sum(a["iterations"] for a in attempts) if attempts and all(type(a.get("iterations")) is int for a in attempts) else None,
                  seeded="initial_refinement_costates" in plan,
                  hpipm_inner_iterations=None,
                  hpipm_inner_scope="Not present in the uninstrumented formal archive; no inferred counts")
    for field in ("wall_ns", "thread_cpu_ns", "costate_prepare_ns", "costate_initialize_ns"):
        result[field[:-3]+"_ms"] = plan.get(field)/1e6 if isinstance(plan.get(field), (int,float)) else None
    for name in ("initialize", "solve", "recover"):
        value = plan.get("component_ns", {}).get(name)
        result[name+"_wall_ms"] = value/1e6 if isinstance(value, (int,float)) else None
    for family, suffix in (("policy_component_ns", "wall"), ("policy_component_cpu_ns", "cpu")):
        for name in ("search", "refine"):
            value = plan.get(family, {}).get(name)
            result[name+"_"+suffix+"_ms"] = value/1e6 if isinstance(value, (int,float)) else None
    return result


def support(rows):
    ordered = sorted(rows, key=lambda r: r["wall_ms"])
    location = (len(rows)-1)*.95
    lo, hi = int(math.floor(location)), int(math.ceil(location))
    return {"count": len(rows), "rank_zero_based": location,
            "p95_ms": float(np.quantile([r["wall_ms"] for r in rows], .95)),
            "points": [{"weight": (1.-(location-lo) if i==lo else location-lo), "record": ordered[i]}
                       for i in dict.fromkeys((lo, hi))],
            "definition": "Original linear P95 interpolation; both support records retained"}


def summarize(rows):
    return {"requests": len(rows), "first_requests": sum(r["cycle"]==0 for r in rows),
            "iteration_histogram": dict(Counter(str(r["iterations"]) for r in rows)),
            "first_iteration_histogram": dict(Counter(str(r["iterations"]) for r in rows if r["cycle"]==0)),
            "warm_iteration_histogram": dict(Counter(str(r["iterations"]) for r in rows if r["cycle"]!=0)),
            "horizon_histogram": dict(Counter(str(r["T"]) for r in rows)),
            "status_histogram": dict(Counter(str(r["status"]) for r in rows)),
            "fallback_requests": sum(r["refinement_fallback"] is True for r in rows),
            "unconverged_requests": sum(r["converged"] is not True for r in rows),
            "work_complete_requests": sum(r["refinement_work_complete"] is True for r in rows),
            "attempts": dict(Counter(str(a["backend"])+"/"+str(a["status"]) for r in rows for a in r["attempt_work"])),
            "quantities": {k: quantiles(r[k] for r in rows) for k in
                ("attempt_iterations", "proposal_qps", "refinement_qps", "wall_ms", "thread_cpu_ms", "initialize_wall_ms",
                 "solve_wall_ms", "recover_wall_ms", "search_wall_ms", "search_cpu_ms", "refine_wall_ms", "refine_cpu_ms")},
            "p95_support": support(rows)}


def diagnose(data, out):
    data, out = Path(data), Path(out)
    if out.exists(): raise FileExistsError(out)
    manifest = read(data/"measured/manifest.json")
    groups = defaultdict(list)
    for episode in run.development.frozen.archive_rows(data/"measured"):
        for plan in episode["plans"]:
            if plan["delivery_status"] != "busy":
                groups[episode["phase"], episode["budget_ms"], episode["mode"]].append(compact(episode, plan))
    summaries = []
    for key, rows in groups.items():
        summaries.append(dict(zip(("phase", "budget_ms", "mode"), key)) | summarize(rows))
    order_pairs = []
    for budget in (50, 100):
        for mode in run.MODES:
            p, r = ({(x["case_id"], x["cycle"]): x for x in groups[phase, budget, mode]} for phase in ("primary", "reverse"))
            keys = sorted(p.keys() & r.keys())
            fields = ("T", "iterations", "refinement_qps", "proposal_qps", "attempt_work", "converged", "status", "refinement_fallback")
            order_pairs.append({"budget_ms": budget, "mode": mode, "pairs": len(keys),
                "complete_census": p.keys()==r.keys(),
                "same_input": sum(p[k]["complete_input_sha256"]==r[k]["complete_input_sha256"] for k in keys),
                "same_output": sum(p[k]["complete_output_sha256"]==r[k]["complete_output_sha256"] for k in keys),
                "same_recorded_refinement_search_work": sum(all(p[k][f]==r[k][f] for f in fields) for k in keys)})
    comparisons = []
    for phase in ("primary", "reverse"):
        for budget in (50, 100):
            new, old = ({(x["case_id"], x["cycle"]): x for x in groups[phase, budget, mode]} for mode in ("paces", "previous_paces"))
            keys = sorted(new.keys() & old.keys())
            new_support = support(list(new.values()))
            comparisons.append({"phase": phase, "budget_ms": budget, "pairs": len(keys),
                "same_complete_input": sum(new[k]["complete_input_sha256"]==old[k]["complete_input_sha256"] for k in keys),
                "attempt_iteration_transitions": dict(Counter(f'{old[k]["attempt_iterations"]}->{new[k]["attempt_iterations"]}' for k in keys)),
                "selected_horizon_transitions": dict(Counter(f'{old[k]["T"]}->{new[k]["T"]}' for k in keys)),
                "current_p95_support_with_previous": [{"weight": x["weight"], "current": x["record"],
                    "previous": old[x["record"]["case_id"], x["record"]["cycle"]]} for x in new_support["points"]]})
    payload = {"schema": 1, "role": "read_only_formal_refinement_work_diagnosis", "groups": summaries,
               "primary_reverse_identity": order_pairs, "current_previous": comparisons,
               "scope": "Every submitted physical request retained. Cross-controller trajectories may differ. HPIPM inner iterations are not archived, so equal SQP counts do not establish equal inner work or instruction counts.",
               "provenance": {"script_sha256": digest(__file__), "registration_sha256": digest(data/"registration.json"),
                   "manifest_sha256": digest(data/"measured/manifest.json"),
                   "archives": {a["file"]: a["sha256"] for a in manifest["archives"]}}}
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, payload)
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    value = diagnose(args.data, args.out)
    print(json.dumps({"groups": len(value["groups"]), "requests": sum(g["requests"] for g in value["groups"])}, indent=2))
