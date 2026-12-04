"""Failure-preserving reports for the shared nonlinear horizon-search campaign."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import report as common

from . import design, run

LABELS = {"native_sqp":"SQP / GN", "previous_paces":"PACES / GN", "fixed_refined":"SQP / exact", "full":"Full / exact", "paces":"PACES / exact"}
COLORS = {"native_sqp":"#9B8981", "previous_paces":"#7A93AA", "fixed_refined":"#5B847F", "full":"#9FB6C2", "paces":"#303457"}
FORWARD_COUNTERS = ("forward_passes", "forward_stages", "terminal_factorizations", "backward_stages",
                    "free_witnesses", "original_box_dual_evaluations")
ADDITIONAL_COUNTS = ("raw_sample_count_unknown_requests", "raw_nonfinite_requests", "raw_nonfinite_samples",
                     "qp_count_known_requests", "qp_count_unknown_requests", "known_total_qps", "known_candidate_qps",
                     "known_fallback_qps", "known_refinement_qps", "logged_excluded_candidates", "certificate_failures",
                     "outer_iterations", "inner_sqp_iterations", "joint_step_converged_requests", "native_kkt_converged_requests",
                     "logged_certificate_evaluations", "certificate_work_unknown_requests",
                     "logged_riccati_solves", "logged_riccati_stages", "logged_riccati_status_failures",
                     "logged_forward_attempts", "logged_forward_errors", "logged_forward_status_failures",
                     "logged_free_cache_hits", "logged_forward_seeded_horizons",
                     "custom_joint_line_search_rollouts", "custom_joint_line_search_known_requests",
                     "custom_joint_line_search_unknown_requests", "refinement_fallback_requests",
                     "refinement_logged_attempts", "refinement_cap_reached_attempts",
                     "refinement_work_unknown_requests", "refinement_convergence_known_requests",
                     "refinement_nonconverged_requests", "logged_attempt_qps", "logged_attempt_iterations",
                     "logged_attempt_work_unknown", "failed_refinement_attempts",
                     "failed_refinement_raw_available_attempts", "failed_refinement_raw_unknown_attempts",
                     "failed_refinement_raw_nonfinite_samples", "failed_refinement_raw_violating_attempts",
                     "failed_refinement_material_raw_violating_attempts", "failed_refinement_raw_violating_samples",
                     "failed_refinement_material_raw_violating_samples")+tuple("logged_"+name for name in FORWARD_COUNTERS)
COMPONENTS = ("certificate_ms", "native_qp_ms", "backend_ms", "outside_backend_ms", "forward_ms",
              "refinement_initialize_ms", "refinement_solve_ms", "refinement_recover_ms")


def initial_prediction(episode):
    """First scheduled observation only; never replace an unusable return."""
    first = episode["plans"][0] if episode["plans"] else {}
    at_initial_state = (first.get("cycle") == 0 and first.get("release_tick") == 0
                        and first.get("state") == episode["x0"])
    objective = first.get("common_rollout_J")
    available = bool(at_initial_state and "error" not in first and "queue" in first
                     and objective is not None and np.isfinite(objective)
                     and isinstance(first.get("T"), int) and first["T"] > 0)
    return {"first_prediction_available":available,
            "first_prediction_x0":first.get("state") if at_initial_state else None,
            "first_prediction_horizon_N":first["T"] if available else None,
            "first_prediction_duration_s":first["T"]*design.SLOT*design.TICK_NS*1e-9 if available else None,
            "first_prediction_common_rollout_J":float(objective) if available else None,
            "first_prediction_ground":first.get("predicted_ground") if available else None,
            "first_prediction_delivery_status":first.get("delivery_status"),
            "first_prediction_missing_reason":None if available else first.get("error", "No usable initial-state rollout objective")}


def failed_attempt_diagnostics(submitted):
    """Attempt-level raw excursions are separate from the finally returned queue."""
    keys = ("attempts", "raw_available_attempts", "raw_unknown_attempts", "raw_nonfinite_samples",
            "raw_violating_attempts", "material_raw_violating_attempts", "raw_violating_samples",
            "material_raw_violating_samples")
    result = {"failed_refinement_"+key: 0 for key in keys}
    for plan in submitted:
        if not plan.get("refinement_fallback", False):
            continue
        result["failed_refinement_attempts"] += 1
        failed = plan.get("failed_refinement_attempt", {})
        if "raw_queue" not in failed:
            result["failed_refinement_raw_unknown_attempts"] += 1
            continue
        raw = np.asarray(failed["raw_queue"], dtype=float)
        result["failed_refinement_raw_available_attempts"] += 1
        result["failed_refinement_raw_nonfinite_samples"] += int(np.count_nonzero(~np.isfinite(raw)))
        if raw.ndim != 2 or raw.shape[1] != 4 or not len(raw) or not np.isfinite(raw).all():
            result["failed_refinement_raw_unknown_attempts"] += 1
            continue
        exact = int(np.count_nonzero((raw < 0.) | (raw > run.backend.MAX_MOTOR)))
        material = int(np.count_nonzero((raw < -1e-6) | (raw > run.backend.MAX_MOTOR+1e-6)))
        result["failed_refinement_raw_violating_attempts"] += exact > 0
        result["failed_refinement_material_raw_violating_attempts"] += material > 0
        result["failed_refinement_raw_violating_samples"] += exact
        result["failed_refinement_material_raw_violating_samples"] += material
    return result


def compact(episode):
    plans = episode["plans"]
    submitted = [p for p in plans if p["delivery_status"] != "busy"]
    valid = [p for p in submitted if "error" not in p]
    raw_known = [p["raw_box_violation"] for p in submitted if p.get("raw_box_violation") is not None]
    count_known = [p for p in submitted if p.get("raw_violating_motor_samples") is not None]
    traces = [t for p in submitted for t in p.get("search_trace", [])]
    evaluations = [v for t in traces for v in t.get("bound_evaluations", [])]
    attempts = [attempt for p in submitted for attempt in p.get("refinement_attempts", [])]
    work_known = [p for p in valid if "qps" in p]
    joint = [p for p in submitted if p.get("strategy") == "joint"]
    row = {k:episode[k] for k in ("phase", "cohort", "condition", "case_id", "start_id", "mode", "horizon", "budget_ms")}
    row.update(quadrant="".join("+" if v > 0 else "-" for v in episode["x0"][:2]),
               success=episode["success"], completed=episode["completed"], capture=episode["endpoint_capture"],
               ground=episode["exit"] is not None and episode["exit"]["reason"] == "ground",
               exit=episode["exit"] is not None, elapsed_ticks=episode["elapsed_ticks"],
               observed_cost=episode["observed_cost"], selection_cost=episode["selection_cost"],
               errors=episode["endpoint_errors"], censored=episode["endpoint_errors_censored"],
               scheduled=design.RELEASES, observed_releases=len(plans), submitted=len(submitted), valid=len(valid),
               on_time=sum(p["delivery_status"] == "on_time" for p in plans),
               late=sum(p["delivery_status"] == "late" for p in plans), busy=sum(p["delivery_status"] == "busy" for p in plans),
               invalid=sum(p["delivery_status"] == "error" for p in plans), installed=len(episode["installed"]),
               latencies_ms=[p["wall_ns"]*1e-6 for p in submitted],
               first_ms=submitted[0]["wall_ns"]*1e-6 if submitted else None,
               raw_requests=sum(v > 0. for v in raw_known), material_raw_requests=sum(v > 1e-6 for v in raw_known),
               raw_samples=sum(p["raw_violating_motor_samples"] for p in count_known),
               material_raw_samples=sum(p["material_raw_violating_motor_samples"] for p in count_known),
               peak_raw_N=max(raw_known, default=0.),
               raw_queue_available_requests=sum("raw_queue" in p for p in submitted),
               raw_queue_missing_requests=sum("raw_queue" not in p for p in submitted),
               raw_box_diagnostic_available_requests=len(raw_known), raw_box_diagnostic_missing_requests=len(submitted)-len(raw_known),
               raw_sample_count_unknown_requests=len(submitted)-len(count_known),
               raw_nonfinite_requests=sum((p.get("raw_queue_nonfinite_samples") or 0) > 0 for p in submitted),
               raw_nonfinite_samples=sum(p.get("raw_queue_nonfinite_samples") or 0 for p in submitted),
               applied_samples=episode["applied_violating_motor_samples"],
               iteration_limit_requests=sum(p.get("iteration_limit", False) for p in submitted),
               converged_requests=sum(p.get("converged", False) for p in submitted),
               qps=sum(p.get("qps", 0) for p in work_known),
               nominal_defects=[p["trajectory_defect"] for p in submitted if p.get("trajectory_defect") is not None],
               qp_count_known_requests=len(work_known), qp_count_unknown_requests=len(submitted)-len(work_known),
               known_total_qps=sum(p["qps"] for p in work_known),
               known_candidate_qps=sum(t["candidate_solves"] for p in work_known for t in p.get("search_trace", [])),
               known_fallback_qps=sum("fallback" in t for p in work_known for t in p.get("search_trace", [])),
               known_refinement_qps=sum(p["qps"] if episode["mode"] in ("native_sqp", "fixed_refined")
                                         else p.get("refinement_qps", 0) for p in work_known),
               logged_excluded_candidates=sum(len(t.get("excluded", {})) for t in traces),
               certificate_failures=sum(len(t.get("certificate_failures", [])) for t in traces),
               outer_iterations=sum(p.get("outer_iterations", 0) for p in submitted),
               inner_sqp_iterations=sum(p.get("iterations", 0) for p in submitted
                                        if episode["mode"] in ("native_sqp", "fixed_refined") or p.get("strategy") == "proposal"),
               joint_step_converged_requests=sum(p.get("converged", False) for p in joint),
               native_kkt_converged_requests=sum(p.get("converged", False) for p in submitted
                                                if episode["mode"] in ("native_sqp", "fixed_refined") or p.get("strategy") == "proposal"),
               logged_certificate_evaluations=len(evaluations),
               certificate_work_unknown_requests=sum(
                   episode["mode"] in ("paces", "previous_paces") and ("error" in p or any(
                       t.get("certificate_failures") or any(
                           v.get("forward_error") or any(s != 0 for s in v.get("forward_status", []))
                           or any(s != 0 for s in v.get("status", [])) for v in t.get("bound_evaluations", []))
                       for t in p.get("search_trace", []))) for p in submitted),
               logged_riccati_solves=sum(v.get("riccati_solves", 0) for v in evaluations),
               logged_riccati_stages=sum(v.get("riccati_stages", 0) for v in evaluations),
               logged_riccati_status_failures=sum(int(status != 0) for v in evaluations for status in v.get("status", [])),
               logged_forward_attempts=sum(v.get("forward_attempts", 0) for v in evaluations),
               logged_forward_errors=sum(v.get("forward_error") is not None for v in evaluations),
               logged_forward_status_failures=sum(int(status != 0) for v in evaluations for status in v.get("forward_status", [])),
               logged_free_cache_hits=sum(v.get("free_cache_hits", 0) for v in evaluations),
               logged_forward_seeded_horizons=sum(v.get("forward_seeded_horizons", 0) for v in evaluations),
               custom_joint_line_search_rollouts=sum(p.get("line_search_rollouts", 0) for p in joint),
               custom_joint_line_search_known_requests=sum("line_search_rollouts" in p for p in joint),
               custom_joint_line_search_unknown_requests=sum("line_search_rollouts" not in p for p in joint),
               refinement_fallback_requests=sum(p.get("refinement_fallback", False) for p in submitted),
               refinement_logged_attempts=sum(len(p.get("refinement_attempts", [])) for p in submitted),
               refinement_cap_reached_attempts=sum(
                   sum((a.get("iterations") or 0) >= 20 for a in p["refinement_attempts"])
                   if "refinement_attempts" in p else int((p.get("iterations") or 0) >= 20)
                   for p in submitted),
               refinement_work_unknown_requests=sum(
                   not p.get("refinement_work_complete", "iterations" in p and "error" not in p)
                   for p in submitted),
               refinement_convergence_known_requests=sum("converged" in p for p in submitted),
               refinement_nonconverged_requests=sum(p.get("converged") is False for p in submitted),
               refinement_iteration_samples=[p["iterations"] for p in submitted if p.get("iterations") is not None],
               logged_attempt_qps=sum(a.get("qps") or 0 for a in attempts if a.get("work_recorded")),
               logged_attempt_iterations=sum(a.get("iterations") or 0 for a in attempts if a.get("work_recorded")),
               logged_attempt_work_unknown=sum(not a.get("work_recorded", False) for a in attempts))
    row.update(failed_attempt_diagnostics(submitted))
    for name in FORWARD_COUNTERS:
        row["logged_"+name] = sum(v.get("forward_counters", {}).get(name, 0) for v in evaluations)
    row["certificate_ms"] = [p["certificate_ns"]*1e-6 for p in submitted if p.get("certificate_ns") is not None]
    row["native_qp_ms"] = [sum(t.get("native_qp_ns", 0) for t in p["search_trace"])*1e-6
                           for p in submitted if "search_trace" in p]
    row["backend_ms"] = [p["backend_wall_ns"]*1e-6 for p in submitted if "backend_wall_ns" in p]
    row["outside_backend_ms"] = [(p["wall_ns"]-p["backend_wall_ns"])*1e-6 for p in submitted if "backend_wall_ns" in p]
    row["forward_ms"] = [sum(v.get("forward_ns", 0) for t in p["search_trace"]
                              for v in t.get("bound_evaluations", []))*1e-6
                         for p in submitted if "search_trace" in p]
    for component in ("initialize", "solve", "recover"):
        row[f"refinement_{component}_ms"] = [p["component_ns"][component]*1e-6 for p in submitted
                                               if p.get("component_ns", {}).get(component) is not None]
    row.update(initial_prediction(episode))
    return row


def aggregate(rows):
    result = common.aggregate(rows)
    for key in ADDITIONAL_COUNTS:
        result[key] = sum(r[key] for r in rows)
    result["raw_counts_complete"] = result["raw_sample_count_unknown_requests"] == 0
    result["qp_counts_complete"] = result["qp_count_unknown_requests"] == 0
    result["certificate_counts_complete"] = result["certificate_work_unknown_requests"] == 0
    result["custom_joint_line_search_counts_complete"] = result["custom_joint_line_search_unknown_requests"] == 0
    result["refinement_work_complete"] = result["refinement_work_unknown_requests"] == 0
    result["refinement_converged_percent_all_submitted"] = (
        100*result["native_kkt_converged_requests"]/result["submitted"] if result["submitted"] else None)
    iterations = [value for row in rows for value in row["refinement_iteration_samples"]]
    result["refinement_iteration_known_requests"] = len(iterations)
    result["refinement_iterations_median"] = common.percentile(iterations, 50)
    result["refinement_iterations_p95"] = common.percentile(iterations, 95)
    result["refinement_iterations_mean"] = float(np.mean(iterations)) if iterations else None
    predictions = [r for r in rows if r["first_prediction_available"]]
    result["first_prediction_available_cases"] = len(predictions)
    result["first_prediction_missing_cases"] = len(rows)-len(predictions)
    result["first_prediction_ground_cases"] = sum(r["first_prediction_ground"] is True for r in predictions)
    result["first_prediction_horizon_N_median"] = common.percentile([r["first_prediction_horizon_N"] for r in predictions], 50)
    result["first_prediction_common_rollout_J_median"] = common.percentile([r["first_prediction_common_rollout_J"] for r in predictions], 50)
    for name in ("known_total_qps", "known_candidate_qps", "known_refinement_qps"):
        result[name+"_per_known_request"] = (result[name]/result["qp_count_known_requests"]
                                              if result["qp_count_known_requests"] else None)
    for component in COMPONENTS:
        values = [v for r in rows for v in r[component]]
        result[component+"_count"] = len(values)
        result[component+"_median"] = common.percentile(values, 50)
        result[component+"_p95"] = common.percentile(values, 95)
        result[component+"_mean"] = float(np.mean(values)) if values else None
    return result


def grouped(rows, pooled=False, all_conditions=False):
    groups = defaultdict(list)
    for row in rows:
        key = ("pooled" if pooled else row["phase"], row["cohort"], "all" if all_conditions else row["condition"],
               row["budget_ms"], row["mode"], row["horizon"])
        groups[key].append(row)
    return [dict(zip(("phase", "cohort", "condition", "budget_ms", "mode", "horizon"), key, strict=True)) | aggregate(group)
            for key, group in groups.items()]


def draws(rows, seed_key, count=1000):
    # The new suite has six independently generated starts per quadrant.
    stratified = [r | {"cohort":r["cohort"]+":"+r["quadrant"]} for r in rows]
    yield from common.cluster_draws(stratified, seed_key, count)


def episode_key(row):
    return row["phase"], row["case_id"], row["budget_ms"]


def cost_pair_summary(left, right, seed_key, count=1000):
    """Ratio of paired full-duration cost sums, with paired start-cluster CI.

    Failure pairs remain in the population and exclusion counts. Complete cost
    is conditional on both trials completing; no partial trajectory can lower
    the numerator. Resampling paired records preserves repeated cluster draws.
    """
    a, b = {episode_key(r): r for r in left}, {episode_key(r): r for r in right}
    if len(a) != len(left) or len(b) != len(right) or set(a) != set(b):
        raise ValueError("Unpaired or duplicate cost observations")
    pairs = []
    for key, row in a.items():
        other = b[key]
        if (row["start_id"], row["cohort"], row["quadrant"]) != (
                other["start_id"], other["cohort"], other["quadrant"]):
            raise ValueError("Paired cost trial identity differs")
        pairs.append({"start_id": row["start_id"], "cohort": row["cohort"], "quadrant": row["quadrant"],
                      "complete": row["completed"] and other["completed"],
                      "left_cost": row["observed_cost"], "right_cost": other["observed_cost"]})

    def sums(sample):
        complete = [r for r in sample if r["complete"]]
        return (sum(r["left_cost"] for r in complete), sum(r["right_cost"] for r in complete), complete)

    numerator, denominator, complete = sums(pairs)
    change = 100*(numerator/denominator-1) if complete and denominator > 0 else None
    samples = []
    for sample in draws(pairs, seed_key, count):
        na, nb, good = sums(sample)
        if good and nb > 0:
            samples.append(100*(na/nb-1))
    low, high = (np.percentile(samples, [2.5, 97.5]) if samples else (None, None))
    return {"paired_complete_cost_cases": len(complete),
            "paired_complete_cost_starts": len({r["start_id"] for r in complete}),
            "incomplete_cost_exclusions": len(pairs)-len(complete),
            "paired_complete_left_cost_sum": numerator if complete else None,
            "paired_complete_right_cost_sum": denominator if complete else None,
            "paired_sum_cost_change_percent": change,
            "paired_sum_cost_change_percent_low": float(low) if low is not None else None,
            "paired_sum_cost_change_percent_high": float(high) if high is not None else None,
            "paired_sum_cost_change_percent_degenerate": bool(low == high) if low is not None else None,
            "cost_bootstrap_valid_draws": len(samples), "cost_bootstrap_empty_draws": count-len(samples)}


def cost_contrasts(rows, count=1000):
    """Each controller against native SQP on the same physical trial inputs."""
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    if len(phases) > 1:
        phases.append("pooled")
    result = []
    for phase in phases:
        for budget in sorted({r["budget_ms"] for r in rows}):
            scope = [r for r in rows if r["budget_ms"] == budget
                     and (phase == "pooled" or r["phase"] == phase)]
            reference = [r for r in scope if r["mode"] == "native_sqp"]
            for mode in design.MODES:
                trial = [r for r in scope if r["mode"] == mode]
                result.append({"phase": phase, "condition": "all", "budget_ms": budget,
                               "mode": mode, "comparator": "native_sqp", "pairs": len(trial),
                               "unique_starts": len({r["start_id"] for r in trial}), "bootstrap_draws": count}
                              | cost_pair_summary(trial, reference, ("cost", phase, budget, mode), count))
    return result


def paired(rows, count=1000):
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    if len(phases) > 1:
        phases.append("pooled")
    conditions = list(dict.fromkeys(r["condition"] for r in rows))+["all"]
    results = []
    for phase in phases:
        for condition in conditions:
            for budget in sorted({r["budget_ms"] for r in rows}):
                scope = [r for r in rows if r["budget_ms"] == budget and (phase == "pooled" or r["phase"] == phase)
                         and (condition == "all" or r["condition"] == condition)]
                for comparator in ("full", "previous_paces", "fixed_refined", "native_sqp"):
                    group = [r for r in scope if r["mode"] in ("paces", comparator)]
                    a, b = [r for r in group if r["mode"] == "paces"], [r for r in group if r["mode"] == comparator]
                    identity = lambda r:(r["phase"], r["case_id"], r["budget_ms"])
                    left, right = {identity(r):r for r in a}, {identity(r):r for r in b}
                    if len(a) != len(left) or len(b) != len(right) or set(left) != set(right):
                        raise ValueError("Unpaired or duplicate closed-loop observations")
                    point = common.metrics(a)-common.metrics(b)
                    resamples = []
                    for sample in draws(group, (phase, condition, budget, comparator), count):
                        resamples.append(common.metrics([r for r in sample if r["mode"] == "paces"])
                                         -common.metrics([r for r in sample if r["mode"] == comparator]))
                    low, high = np.nanpercentile(resamples, [2.5, 97.5], axis=0)
                    complete = [k for k in left if left[k]["completed"] and right[k]["completed"]]
                    cost_delta = [left[k]["observed_cost"]-right[k]["observed_cost"] for k in complete]
                    prediction_pairs = [k for k in left if left[k]["first_prediction_available"] and right[k]["first_prediction_available"]]
                    if any(left[k]["first_prediction_x0"] != right[k]["first_prediction_x0"] for k in prediction_pairs):
                        raise ValueError("First predictions have different observations")
                    prediction_delta = [left[k]["first_prediction_common_rollout_J"]-right[k]["first_prediction_common_rollout_J"]
                                        for k in prediction_pairs]
                    prediction_relative = [100*(left[k]["first_prediction_common_rollout_J"]/right[k]["first_prediction_common_rollout_J"]-1)
                                           for k in prediction_pairs if right[k]["first_prediction_common_rollout_J"] > 0]
                    ga, gb = aggregate(a), aggregate(b)
                    record = {"phase":phase, "condition":condition, "budget_ms":budget, "comparator":comparator,
                              "pairs":len(a), "unique_starts":len({r["start_id"] for r in a}),
                              "paired_complete_cost_cases":len(complete), "incomplete_cost_exclusions":len(a)-len(complete),
                              "mean_paired_complete_cost_delta":float(np.mean(cost_delta)) if cost_delta else None,
                              "median_paired_complete_cost_delta":float(np.median(cost_delta)) if cost_delta else None,
                              "paired_first_prediction_cases":len(prediction_pairs),
                              "missing_first_prediction_pairs":len(a)-len(prediction_pairs),
                              "mean_first_prediction_J_delta":float(np.mean(prediction_delta)) if prediction_delta else None,
                              "median_first_prediction_J_delta":float(np.median(prediction_delta)) if prediction_delta else None,
                              "median_first_prediction_J_change_percent":float(np.median(prediction_relative)) if prediction_relative else None,
                              "paces_first_prediction_horizon_N_median":common.percentile([left[k]["first_prediction_horizon_N"] for k in prediction_pairs], 50),
                              "comparator_first_prediction_horizon_N_median":common.percentile([right[k]["first_prediction_horizon_N"] for k in prediction_pairs], 50),
                              "paces_candidate_qps_per_known_request":ga["known_candidate_qps_per_known_request"],
                              "comparator_candidate_qps_per_known_request":gb["known_candidate_qps_per_known_request"],
                              "paces_qp_unknown_requests":ga["qp_count_unknown_requests"],
                              "comparator_qp_unknown_requests":gb["qp_count_unknown_requests"],
                              "paces_certificate_ms_median":ga["certificate_ms_median"],
                              "comparator_certificate_ms_median":gb["certificate_ms_median"], "bootstrap_draws":count}
                    record.update(cost_pair_summary(a, b, ("cost", phase, condition, budget, comparator), count))
                    for i, name in enumerate(("paces_minus_p95_ms", "paces_minus_delivery_pp", "paces_minus_success_pp")):
                        record[name] = float(point[i])
                        record[name+"_low"] = float(low[i])
                        record[name+"_high"] = float(high[i])
                        record[name+"_degenerate"] = bool(low[i] == high[i])
                    results.append(record)
    return results


def write_csv(path, rows):
    if not rows:
        raise ValueError("No rows")
    with Path(path).open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paper_table(rows, out):
    summary = grouped(rows, all_conditions=True)
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    labels = LABELS
    lines = [r"\begingroup", r"\footnotesize", r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}clrrr@{}}", r"\toprule",
             r"Budget & Controller & P95 [ms] & Delivery [\%] & Success \\", r"\midrule"]
    for budget in sorted({r["budget_ms"] for r in rows}):
        for mode in design.MODES:
            group = [next(r for r in summary if r["phase"] == phase and r["mode"] == mode and r["budget_ms"] == budget)
                     for phase in phases]
            latency = "/".join(f"{r['requests_p95_ms']:.1f}" for r in group)
            delivery = "/".join(f"{r['effective_delivery_percent']:.1f}".rstrip("0").rstrip(".") for r in group)
            success = "/".join(str(r["success"]) for r in group)
            lines.append(f"{budget} & {labels[mode]} & {latency} & {delivery} & {success} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup",
                  "% Pairs are primary/reverse; each success count is out of 48 case-condition trials, not 48 independent starts.",
                  "% Full completion, raw/applied/unknown counts, cost and solver work are retained in grouped.csv/all.json."])
    (out/"compact_paper_table.tex").write_text("\n".join(lines)+"\n")


def figure(rows, out, cost_table=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False})
    summary = grouped(rows, all_conditions=True)
    costs = cost_contrasts(rows) if cost_table is None else cost_table
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    budgets = sorted({r["budget_ms"] for r in rows})
    has_failure = any(not r["success"] for r in rows)
    third = "success_percent" if has_failure else "refinement_iterations_p95"
    titles = ("(a) End-to-end planning", "(b) Executed-cost difference",
              "(c) Strict success" if has_failure else "(c) Nonlinear refinement")
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.52))
    fig.subplots_adjust(left=.07, right=.99, bottom=.32, top=.77, wspace=.43)
    cost_limits = [0.]
    for j, mode in enumerate(design.MODES):
        for i, budget in enumerate(budgets):
            x = i+(j-2)*.17
            group = [next(r for r in summary if r["phase"] == phase and r["mode"] == mode
                          and r["budget_ms"] == budget) for phase in phases]
            for ax, metric in ((axes[0], "requests_p95_ms"), (axes[2], third)):
                values = [r[metric] for r in group]
                if len(values) == 2 and all(v is not None for v in values):
                    ax.plot([x-.025, x+.025], values, color=COLORS[mode], lw=.8, alpha=.7)
                for k, value in enumerate(values):
                    if value is None:
                        continue
                    offset = (k-.5)*.05 if len(phases) > 1 else 0.
                    ax.plot(x+offset, value, marker="o" if k == 0 else "s", markersize=3.6,
                            markerfacecolor=COLORS[mode] if k == 0 else "white", markeredgecolor=COLORS[mode],
                            markeredgewidth=.9, linestyle="none")
            for k, phase in enumerate(phases):
                cost = next(r for r in costs if r["phase"] == phase and r["mode"] == mode
                            and r["budget_ms"] == budget)
                value = cost["paired_sum_cost_change_percent"]
                low, high = cost["paired_sum_cost_change_percent_low"], cost["paired_sum_cost_change_percent_high"]
                if value is None:
                    continue
                offset = (k-.5)*.05 if len(phases) > 1 else 0.
                cost_limits.append(value)
                # Percentile intervals need not contain the plug-in estimate.
                # Draw the actual endpoints, without forcing positive yerr.
                if low is not None:
                    axes[1].vlines(x+offset, low, high, color=COLORS[mode], lw=.75, alpha=.75)
                    cost_limits.extend([low, high])
                axes[1].plot(x+offset, value, marker="o" if k == 0 else "s", markersize=3.6,
                             markerfacecolor=COLORS[mode] if k == 0 else "white",
                             markeredgecolor=COLORS[mode], markeredgewidth=.9, linestyle="none")
    for ax, title in zip(axes, titles, strict=True):
        ax.set_title(title, loc="left", fontsize=8, pad=7)
        ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
        ax.set_xlim(-.52, max(0, len(budgets)-1)+.52)
        ax.set_xlabel("Planning budget (ms)" if budgets != [0] else "Zero delivery delay")
        ax.grid(axis="y", color="#E5E8EA", linewidth=.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("All-request P95 (ms)")
    axes[0].set_ylim(0, 1.14*max(r["requests_p95_ms"] for r in summary))
    axes[1].set_ylabel("Cost change vs. SQP / GN (%)")
    axes[1].axhline(0., color="#747B84", lw=.75, zorder=1)
    span = max(.05, max(cost_limits)-min(cost_limits))
    axes[1].set_ylim(min(cost_limits)-.14*span, max(cost_limits)+.14*span)
    axes[2].set_ylabel("Fraction (%)" if has_failure else "P95 iterations / request")
    values = [r[third] for r in summary if r[third] is not None]
    axes[2].set_ylim((-3, 105) if has_failure else (0, 1.14*max(values, default=1.)))
    handles = [Line2D([], [], color=COLORS[m], marker="o", linestyle="none", markersize=4,
                      label=LABELS[m]) for m in design.MODES]
    fig.legend(handles=handles, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(.52, 1.01),
               fontsize=6.8, columnspacing=.9, handletextpad=.35)
    count = len({r["start_id"] for r in rows})
    condition_count = len({r["condition"] for r in rows})
    order = "; filled: primary, open: reverse" if len(phases) > 1 else "; zero delivery delay"
    fig.text(.5, .105, f"{count} starts × {condition_count} conditions"+order, ha="center", fontsize=6.3, color="#59616A")
    fig.text(.5, .055, "Cost: ratio of paired 4 s sums; bars: 95% start-cluster intervals.",
             ha="center", fontsize=6.2, color="#59616A")
    note = ("Incomplete cost pairs are excluded and counted in relative_cost.csv; success retains every trial."
            if any(not r["completed"] for r in rows) else
            ("All trials completed successfully; convergence and raw violations are reported separately."
             if not has_failure else "All trials completed; strict success retains every trial."))
    fig.text(.5, .007, note, ha="center", fontsize=6.0, color="#59616A")
    fig.savefig(out/"refinement_frontier_comparison.pdf")
    fig.savefig(out/"refinement_frontier_comparison.png", dpi=350)
    plt.close(fig)
    return {"third_panel":"strict_success" if has_failure else "refinement_iterations",
            "policy":"Show strict success if any strict failure; otherwise P95 nonlinear refinement iterations",
            "cost_population":"Ratio of same-pair completed four-second cost sums relative to Native SQP/GN",
            "cost_intervals":"95% percentile intervals; paired starts resampled within quadrant; conditions/orders retained"}


def report(data, out, identity_audit=None, identity_data=None):
    data, out = Path(data), Path(out)
    manifest = json.loads((data/"manifest.json").read_text())
    verification = json.loads((data/"audit/verification.json").read_text())
    if not verification["verified"] or verification["manifest_sha256"] != run.digest(data/"manifest.json"):
        raise ValueError("Report requires matching successful physical replay")
    for archive in manifest["archives"]:
        if run.digest(data/archive["file"]) != archive["sha256"]:
            raise ValueError("Changed raw observations")
    rows = [compact(e) for e in run.load_episodes(data)]
    if len(rows) != manifest["expected_episodes"]:
        raise ValueError("Incomplete archive")
    separate = grouped(rows)
    pooled = grouped(rows, pooled=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"grouped.csv", separate)
    write_csv(out/"pooled.csv", pooled)
    all_conditions = grouped(rows, all_conditions=True)
    solver_fields = ("phase", "cohort", "condition", "budget_ms", "mode", "episodes", "submitted", "valid",
                     "invalid", "native_kkt_converged_requests", "refinement_convergence_known_requests",
                     "refinement_nonconverged_requests", "refinement_converged_percent_all_submitted",
                     "refinement_iterations_median", "refinement_iterations_p95", "refinement_iterations_mean",
                     "refinement_iteration_known_requests", "iteration_limit_requests",
                     "refinement_cap_reached_attempts", "refinement_fallback_requests", "refinement_logged_attempts",
                     "refinement_work_unknown_requests", "refinement_work_complete", "known_candidate_qps",
                     "known_refinement_qps", "known_total_qps", "qp_count_unknown_requests") + tuple(
                         name for name in ADDITIONAL_COUNTS
                         if name.startswith(("failed_refinement_", "logged_attempt_")))
    write_csv(out/"solver_work.csv", [{key: row[key] for key in solver_fields} for row in all_conditions])
    write_csv(out/"latency_components.csv", [
        {key: row[key] for key in ("phase", "cohort", "condition", "budget_ms", "mode", "submitted")}
        | {"component": component, "known_requests": row[component+"_count"],
           "mean_ms": row[component+"_mean"], "median_ms": row[component+"_median"],
           "p95_ms": row[component+"_p95"]}
        for row in all_conditions for component in COMPONENTS])
    flat = [{k:json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v for k, v in r.items()} for r in rows]
    write_csv(out/"episodes.csv", flat)
    prediction_fields = ("phase", "cohort", "condition", "case_id", "start_id", "mode", "budget_ms")
    write_csv(out/"first_prediction.csv", [{k:v for k, v in row.items() if k in prediction_fields or k.startswith("first_prediction_")}
                                         for row in flat])
    result = {"episodes":len(rows), "unique_starts":len({r["start_id"] for r in rows}), "kind":manifest["kind"],
              "config":manifest["config"], "input_manifest_sha256":run.digest(data/"manifest.json"),
              "report_source_sha256":run.digest(Path(__file__)), "shared_reporting_source_sha256":run.digest(Path(common.__file__)),
              "grouped":separate, "pooled":pooled,
              "metric_scope":{"latency":"Every submitted request, including invalid/late returns; no fictitious latency for busy or unreached releases",
                              "delivery":"Valid on-time returns / all 20 scheduled releases; also report on-time fraction among valid submitted requests",
                              "raw":"Exact and >1e-6 N material excursions; missing/nonfinite diagnostics are explicitly unknown, never a zero-violation guarantee",
                              "solver_work":"Known QP counts only for complete usable results; errored requests may have unrecorded partial work and remain in unknown coverage",
                              "certificate_work":"Logged Riccati solves/attempted stages and shared forward/reconstruction counters are auxiliary work, not candidate QP solves; failures may stop a planned pass early and remain flagged as unknown partial work",
                              "line_search":"Custom joint rollout attempts only; a proposal zero does not measure or imply zero acados internal merit-function work",
                              "convergence":"Native SQP residual/status at 1e-6. Converged fraction uses all submitted requests; missing convergence diagnostics are counted. Iteration samples sum all logged primary/fallback attempts; cap count is per attempt, not per request.",
                              "fallback":"Exact-curvature unusable attempts may trigger the declared GN fallback; final convergence does not hide failed-attempt work. Attempt-level raw excursions of a discarded solution are separate from the final returned queue, with missing/nonfinite failed arrays explicitly unknown. Legacy GN controllers have no explicit refinement_attempts list.",
                              "components":"Logged certificate/native-QP/backend plus refinement initialization/solve/recovery timings, not necessarily exhaustive; known request populations accompany every component. Component quantiles do not add to end-to-end P95.",
                              "cost":"Four-second executed cost. Main relative statistic is 100*(sum paired controller costs / sum paired comparator costs - 1), not median or mean of per-trial percentages. Both trials must complete; every exclusion remains counted, with no partial-cost success inference.",
                              "first_prediction":"Initial-state common nonlinear rollout objective, including horizon time charge, over each controller's own predicted horizon; motor/dynamics-valid predictions only, with missing pairs retained; not four-second executed cost, global nonlinear optimality, or guaranteed ground avoidance",
                              "statistics":"1000 deterministic start-cluster resamples within cohort/quadrant; conditions/orders retained; not hardware-scheduling uncertainty",
                              "claim":"Full versus PACES closed-loop requests may differ because actual delays differ; only the separate identical-input audit isolates decision preservation"}}
    if set(manifest["modes"]) == set(design.MODES):
        comparisons = paired(rows)
        write_csv(out/"paired.csv", comparisons)
        result["paired"] = comparisons
        relative_cost = cost_contrasts(rows)
        write_csv(out/"relative_cost.csv", relative_cost)
        result["relative_cost"] = relative_cost
        result["figure"] = figure(rows, out, relative_cost)
        paper_table(rows, out)
    else:
        result["paired"] = []
        write_csv(out/"paired.csv", [{"status":"not applicable: controller subset", "modes":";".join(manifest["modes"])}])
    if identity_audit is not None:
        from . import audit
        identity_audit = Path(identity_audit)
        if identity_data is None and manifest["kind"] != "immediate":
            raise ValueError("A measured report requires --identity-data pointing to the immediate source campaign")
        identity_data = data if identity_data is None else Path(identity_data)
        proof = json.loads((identity_audit/"manifest.json").read_text())
        if (proof["inputs_sha256"] != manifest["inputs_sha256"] or proof["config"] != manifest["config"]
                or proof["sources"] != manifest["sources"]):
            raise ValueError("Identity audit concerns another experiment configuration")
        # Recompute all comparisons and provenance from the raw audit. This
        # path invokes no solver and does not trust an edited summary.json.
        identity_summary = audit.verify(identity_data, identity_audit)
        result["identity_audit"] = {"manifest_sha256":run.digest(identity_audit/"manifest.json"),
                                    "summary":identity_summary}
    (out/"all.json").write_text(json.dumps(run.safe_json(result), indent=2, allow_nan=False)+"\n")
    return {k:result[k] for k in ("episodes", "unique_starts", "kind", "report_source_sha256")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--identity-audit", type=Path)
    parser.add_argument("--identity-data", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.data, args.out, args.identity_audit, args.identity_data), indent=2))
