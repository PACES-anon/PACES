"""Descriptive full-population closed-loop tails, failures and execution costs.

Reads frozen logs only. No timing adjustment, sample removal or native replay.
The separate independent-statistics gate remains the publication validator.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from scripts import check_strict_latency_statistics as verify
from experiments.bounded_quad.bounded_quad import MAX_MOTOR


def metrics(values, total=None, scale=1.0):
    a = np.asarray(values, dtype=float) * scale
    result = {"available": len(a), "missing": (len(a) if total is None else total) - len(a)}
    result.update({k: None for k in ("mean", "median", "p95", "max", "sum")})
    if len(a):
        result.update(mean=float(np.mean(a)), median=float(np.median(a)),
                      p95=float(np.percentile(a, 95)), max=float(np.max(a)), sum=float(np.sum(a)))
    return result


def compact(plan, episode, kind):
    fields = ("cycle", "release_tick", "delivery_status", "scheduled_install_tick", "wall_ns",
              "thread_cpu_ns", "wall_minus_thread_cpu_ns", "backend_wall_ns", "certificate_ns",
              "gc_collection_ns", "gc_collections", "gc_generation_ns", "gc_collected_objects",
              "voluntary_context_switches", "involuntary_context_switches", "T", "proposal_qps",
              "refinement_qps", "qps", "iterations", "solver_time_s", "component_ns",
              "policy_component_ns", "policy_component_cpu_ns", "status", "converged",
              "error", "refinement_fallback", "refinement_attempts", "independent_queue_check")
    result = {k: plan[k] for k in fields if k in plan}
    result.update(kind=kind, phase=episode["phase"], budget_ms=episode["budget_ms"],
                  mode=episode["mode"], case_id=episode["case_id"],
                  cohorts=verify.request_cohorts(plan))
    if plan.get("search_trace"):
        trace = plan["search_trace"][0]
        result["candidate_order"] = trace["order"]
        result["certificate_components_ns"] = trace.get("certificate_components_ns", {})
    return result


def summarize_requests(plans):
    rows = {}
    for name, path in verify.COMPONENTS.items():
        values = [v for p in plans if (v := verify.component_value(p, path)) is not None]
        rows[name] = metrics(values, len(plans), 1e-6)
    iterations = [p.get("refinement_qps", p.get("qps")) for p in plans]
    return {"requests": len(plans), "failed_returns": sum("error" in p for p in plans),
            "components_ms": rows,
            "refinement_qp_histogram": dict(sorted(Counter(str(v) for v in iterations).items())),
            "refinement_qps": metrics([v for v in iterations if v is not None], len(plans)),
            "candidate_qps": metrics([p["proposal_qps"] for p in plans if "proposal_qps" in p], len(plans)),
            "native_solver_clock_ms": metrics([p["solver_time_s"] for p in plans if p.get("solver_time_s") is not None], len(plans), 1000),
            "gc_requests": sum(bool(p.get("gc_collection_ns")) for p in plans),
            "gc_collections_by_generation": [sum(p.get("gc_collections", [0, 0, 0])[g] for p in plans) for g in range(3)],
            "worst_wall_requests": sorted(plans, key=lambda p: p["wall_ns"], reverse=True)[:3],
            "worst_gc_requests": sorted((p for p in plans if p.get("gc_collection_ns")),
                                        key=lambda p: p["gc_collection_ns"], reverse=True)[:3]}


def run(data):
    data = Path(data)
    populations, observation_groups = defaultdict(list), defaultdict(list)
    episodes, failures, files, counts = {}, [], {}, Counter()
    for kind in ("immediate", "measured"):
        directory = data / kind
        manifest = verify.read(directory / "manifest.json")
        files[str((directory / "manifest.json").relative_to(ROOT))] = verify.digest(directory / "manifest.json")
        for shard in manifest["archives"]:
            path = directory / shard["file"]
            sha = verify.digest(path)
            if sha != shard["sha256"]:
                raise ValueError("Physical raw shard digest mismatch")
            files[str(path.relative_to(ROOT))] = sha
            shard_count = 0
            for episode in verify.rows(path):
                shard_count += 1
                counts[kind] += 1
                key = (kind, episode["phase"], episode["budget_ms"], episode["mode"])
                observation = verify.BASE.observe(episode, kind, MAX_MOTOR)
                observation_groups[key].append(observation)
                request_records = [compact(p, episode, kind) for p in episode["plans"]
                                   if p["delivery_status"] != "busy"]
                for p in request_records:
                    for cohort in p["cohorts"]:
                        populations[(*key, cohort)].append(p)
                detail = {k: episode[k] for k in ("case_id", "exit", "elapsed_ticks", "endpoint_errors",
                    "endpoint_errors_censored", "completed", "endpoint_capture", "success",
                    "observed_cost", "selection_cost", "cost_is_full_duration", "last_valid_state")}
                detail.update(kind=kind, phase=key[1], budget_ms=key[2], mode=key[3],
                              delivery_counts=observation["counts"], first_install_tick=observation["first_tick"])
                episodes[(*key, episode["case_id"])] = detail
                if not episode["success"]:
                    failures.append(detail | {"requests": request_records, "installed": episode["installed"]})
            if shard_count != shard["episodes"]:
                raise ValueError("Physical raw shard census mismatch")
        if counts[kind] != manifest["episodes"]:
            raise ValueError("Physical raw manifest census mismatch")
    if counts != {"immediate": 192, "measured": 768}:
        raise ValueError("Incomplete 960-episode population")
    groups = [dict(zip(("kind", "phase", "budget_ms", "mode", "cohort"), key)) | summarize_requests(pool)
              for key, pool in sorted(populations.items())]
    outcomes = [dict(zip(("kind", "phase", "budget_ms", "mode"), key)) | verify.BASE.aggregate(pool, key[0])
                for key, pool in sorted(observation_groups.items())]
    costs = []
    for key, pool in sorted(observation_groups.items()):
        if key[3] == "fixed_refined":
            continue
        baseline = {o["case_id"]: o for o in observation_groups[(*key[:3], "fixed_refined")]}
        if set(baseline) != {o["case_id"] for o in pool}:
            raise ValueError("Unpaired fixed-SQP execution-cost population")
        complete = [o for o in pool if o["completed"] and baseline[o["case_id"]]["completed"]]
        left, right = sum(o["cost"] for o in complete), sum(baseline[o["case_id"]]["cost"] for o in complete)
        costs.append(dict(zip(("kind", "phase", "budget_ms", "mode"), key)) | {
            "paired_cases": len(pool), "paired_complete_cases": len(complete),
            "incomplete_pairs": [o["case_id"] for o in pool if not o["completed"] or not baseline[o["case_id"]]["completed"]],
            "method_complete_cost_sum": left, "fixed_complete_cost_sum": right,
            "paired_sum_cost_change_percent": 100 * (left / right - 1) if right else None})
    for failure in failures:
        key = tuple(failure[k] for k in ("kind", "phase", "budget_ms"))
        failure["counterparts"] = [episodes[(*key, mode, failure["case_id"])] for mode in
                                   ("full", "previous_paces", "paces", "fixed_refined")]
    files[str(Path(__file__).relative_to(ROOT))] = verify.digest(__file__)
    files[str(Path(verify.__file__).relative_to(ROOT))] = verify.digest(verify.__file__)
    files[str(verify.HISTORICAL.relative_to(ROOT))] = verify.digest(verify.HISTORICAL)
    return {"schema": 1, "raw_census_verified": True, "population": dict(counts), "files": files,
            "groups": groups, "outcomes": outcomes, "cost_contrasts": costs, "failures": failures,
            "scope": "All physical raw episodes and attempted requests, including failed/late returns. Busy and post-exit releases stay in outcome denominators. Descriptive accounting only, not a replacement for independent native physical replay.",
            "interpretation": "First/later is cycle zero versus positive cycle, not cold versus warm. Closed-loop future inputs and iteration counts can differ with delivery timing; component differences are descriptive and do not isolate SQP-kernel speed. No GC time is subtracted; no tails are removed; component percentiles are never added."}


def markdown(result):
    groups = {(r["kind"], r["phase"], r["budget_ms"], r["mode"], r["cohort"]): r for r in result["groups"]}
    lines = ["# Closed-loop first-command and tail diagnosis", "",
             "All 960 frozen episodes are retained. Figures below use measured delivery; immediate-install controls remain in the JSON. Component quantiles are independent and must not be summed.", "",
             "| Order / budget | Method | Success | Request P95 (ms) | First P95 (ms) | First installed ≤5 ms | GC requests |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in result["outcomes"]:
        if r["kind"] != "measured":
            continue
        g = groups[(r["kind"], r["phase"], r["budget_ms"], r["mode"], "all")]
        lines.append(f"| {r['phase']} / {r['budget_ms']} | {r['mode']} | {r['successes']}/{r['episodes']} | {r['p95_ms']:.3f} | {r['first_p95_ms']:.3f} | {r['first_tick']}/{r['episodes']} | {g['gc_requests']} |")
    lines += ["", "| Order / budget | Cohort | Method | Search median / P95 (ms) | Refinement median / P95 (ms) | Native SQP median / P95 (ms) | SQP QPs mean |", "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for r in result["groups"]:
        if r["kind"] != "measured" or r["cohort"] not in ("first", "later"):
            continue
        c = r["components_ms"]
        pair = lambda k: "missing" if c[k]["median"] is None else f"{c[k]['median']:.3f} / {c[k]['p95']:.3f}"
        lines.append(f"| {r['phase']} / {r['budget_ms']} | {r['cohort']} | {r['mode']} | {pair('search')} | {pair('refine')} | {pair('sqp_solve')} | {r['refinement_qps']['mean']:.3f} |")
    lines += ["", "Closed-loop inputs diverge after differing delivery times, so later refinement timings and iteration counts do not isolate a kernel improvement. The separate same-input audit supplies the exact-output comparison.", "", "Retained measured failures:"]
    for f in result["failures"]:
        if f["kind"] == "measured":
            lines.append(f"- {f['phase']} / {f['budget_ms']} ms / {f['mode']} / `{f['case_id']}`: completed={f['completed']}, exit={f['exit']}, endpoint errors={f['endpoint_errors']}, deliveries={f['delivery_counts']}. The JSON retains all attempted requests and same-case counterparts.")
    lines += ["", "| Order / budget | Optimized-versus-fixed raw execution-cost gap | Complete pairs |", "| --- | ---: | ---: |"]
    for r in result["cost_contrasts"]:
        if r["kind"] == "measured" and r["mode"] == "paces":
            lines.append(f"| {r['phase']} / {r['budget_ms']} | {r['paired_sum_cost_change_percent']:.4f}% | {r['paired_complete_cases']}/{r['paired_cases']} |")
    lines += ["", "Failure and incomplete trajectories are retained. Their partial costs are not promoted to full-duration costs; cost pair exclusions are explicit in the JSON. Maximum requests, GC generations, native SQP calls and first/later workloads are retained for every group. No hardware-contention cause is inferred from these logs.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = [args.out.with_suffix(suffix) for suffix in (".json", ".md")]
    if any(path.exists() for path in output):
        raise FileExistsError("Preserve prior descriptive review artifacts")
    result = run(args.data.resolve())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    output[0].write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    output[1].write_text(markdown(result))
    print(json.dumps({"raw_census_verified": result["raw_census_verified"], "population": result["population"],
                      "groups": len(result["groups"]), "failed_episodes": len(result["failures"])}))


if __name__ == "__main__":
    main()
