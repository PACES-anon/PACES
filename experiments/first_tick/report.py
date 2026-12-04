"""First-tick and six-pass tail reports with all failures and previous/fixed comparisons."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from experiments.fixed_nmpc import report as common

from . import design, run

LABELS = {"fixed_refined":"Fixed SQP", "previous_paces":"Previous PACES", "full":"Full search", "paces":"PACES"}
COLORS = {"fixed_refined":"#687F7C", "previous_paces":"#8A98AC", "full":"#A5BCC8", "paces":"#303457"}
FORWARD_COUNTERS = ("forward_passes", "forward_stages", "terminal_factorizations", "backward_stages",
                    "free_witnesses", "original_box_dual_evaluations")
ADDITIONAL_COUNTS = ("raw_sample_count_unknown_requests", "raw_nonfinite_requests", "raw_nonfinite_samples",
                     "qp_count_known_requests", "qp_count_unknown_requests", "known_total_qps", "known_candidate_qps",
                     "failed_complete_work_requests", "logged_total_qps_lower_bound", "logged_candidate_qps",
                     "logged_refinement_qps", "failed_logged_qps_lower_bound", "gc_known_requests", "gc_collection_count", "requests_with_gc",
                     "thread_switch_known_requests", "voluntary_context_switches", "involuntary_context_switches",
                     "involuntary_switch_requests",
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
                     "failed_refinement_material_raw_violating_samples", "logged_adjoint_attempts", "logged_tight_attempts",
                     "logged_adjoint_stages", "logged_adjoint_tail_stages", "logged_adjoint_dual_evaluations")+tuple("logged_"+name for name in FORWARD_COUNTERS)
COMPONENTS = ("certificate_ms", "native_qp_ms", "backend_ms", "outside_backend_ms", "forward_ms",
              "refinement_initialize_ms", "refinement_solve_ms", "refinement_recover_ms", "adjoint_ms",
              "thread_cpu_ms", "wall_minus_thread_cpu_ms", "gc_collection_ms")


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
            "first_prediction_planner_J":first.get("J") if available else None,
            "first_prediction_planner_time_price":first.get("planner_time_price", design.PRICE) if available else None,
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


def qp_accounting(plan, mode):
    """Count recorded work even when its final trajectory is unusable.

    A trace is published only after a completed proposal search. Missing traces
    on failed pool solves do not imply zero candidate work. Attempt coverage is
    checked independently of whether a final queue passes validation.
    """
    def count(value):
        return int(value) if isinstance(value, (int, np.integer)) and value >= 0 else None
    traces = plan.get("search_trace", [])
    candidate_counts = [count(trace.get("candidate_solves")) for trace in traces]
    candidate = sum(value for value in candidate_counts if value is not None)
    fallback = sum("fallback" in trace for trace in traces)
    candidate_known = mode.startswith("fixed_") or bool(traces) and all(v is not None for v in candidate_counts)
    attempts = plan.get("refinement_attempts", [])
    attempt_counts = [count(attempt.get("qps")) for attempt in attempts if attempt.get("work_recorded")]
    attempt_complete = bool(attempts) and len(attempt_counts) == len(attempts) and all(v is not None for v in attempt_counts)
    refinement = count(plan.get("refinement_qps"))
    if refinement is None and mode.startswith("fixed_"):
        refinement = count(plan.get("qps"))
    if refinement is None and attempts:
        refinement = sum(v for v in attempt_counts if v is not None)
    coverage = plan.get("refinement_work_complete",
                        attempt_complete if attempts else "error" not in plan)
    refinement_known = refinement is not None and bool(coverage)
    refinement = 0 if refinement is None else refinement
    complete = bool(candidate_known and refinement_known)
    counted = candidate+fallback+refinement
    # Legacy errored records may retain an independently known partial total.
    logged = max(counted, count(plan.get("qps")) or 0)
    return {"complete":complete, "candidate":candidate, "fallback":fallback,
            "refinement":refinement, "total":counted, "logged_lower_bound":logged,
            "failed":"error" in plan}


def first_request_diagnostics(episode):
    first=episode["plans"][0] if episode["plans"] else {}
    known=(first.get("cycle")==0 and first.get("release_tick")==0
           and first.get("wall_ns") is not None and np.isfinite(first["wall_ns"]))
    actual={event["cycle"]:event["tick"] for event in episode["installed"] if isinstance(event,dict)}
    actual_delay=actual[0]-first["release_tick"] if known and 0 in actual else None
    scheduled_delay=(first["scheduled_install_tick"]-first["release_tick"]
                     if known and first.get("scheduled_install_tick") is not None else None)
    events=[{"cycle":plan.get("cycle"),"release_tick":plan.get("release_tick"),
             "delivery_status":plan["delivery_status"],"wall_ms":plan["wall_ns"]*1e-6 if plan.get("wall_ns") is not None else None,
             "scheduled_install_tick":plan.get("scheduled_install_tick"),
             "scheduled_install_delay_ticks":plan["scheduled_install_tick"]-plan["release_tick"]
                 if plan.get("scheduled_install_tick") is not None and plan.get("release_tick") is not None else None,
             "actual_install_tick":actual.get(plan.get("cycle")),
             "actual_install_delay_ticks":actual[plan["cycle"]]-plan["release_tick"]
                 if plan.get("cycle") in actual and plan.get("release_tick") is not None else None}
            for plan in episode["plans"]]
    return {"first_request_known":known,"first_ms":first["wall_ns"]*1e-6 if known else None,
            "first_request_valid":known and "error" not in first,
            "first_request_on_time":known and first.get("delivery_status")=="on_time",
            "first_install_delay_ticks":actual_delay,"first_scheduled_install_delay_ticks":scheduled_delay,
            "installation_events":events}


def compact(episode):
    plans = episode["plans"]
    submitted = [p for p in plans if p["delivery_status"] != "busy"]
    valid = [p for p in submitted if "error" not in p]
    raw_known = [p["raw_box_violation"] for p in submitted if p.get("raw_box_violation") is not None]
    count_known = [p for p in submitted if p.get("raw_violating_motor_samples") is not None]
    traces = [t for p in submitted for t in p.get("search_trace", [])]
    evaluations = [v for t in traces for v in t.get("bound_evaluations", [])]
    attempts = [attempt for p in submitted for attempt in p.get("refinement_attempts", [])]
    work = [qp_accounting(p, episode["mode"]) for p in submitted]
    work_known = [w for w in work if w["complete"]]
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
               qps=sum(w["total"] for w in work_known),
               nominal_defects=[p["trajectory_defect"] for p in submitted if p.get("trajectory_defect") is not None],
               qp_count_known_requests=len(work_known), qp_count_unknown_requests=len(submitted)-len(work_known),
               known_total_qps=sum(w["total"] for w in work_known),
               known_candidate_qps=sum(w["candidate"] for w in work_known),
               known_fallback_qps=sum(w["fallback"] for w in work_known),
               known_refinement_qps=sum(w["refinement"] for w in work_known),
               failed_complete_work_requests=sum(w["failed"] for w in work_known),
               logged_total_qps_lower_bound=sum(w["logged_lower_bound"] for w in work),
               logged_candidate_qps=sum(w["candidate"] for w in work),
               logged_refinement_qps=sum(w["refinement"] for w in work),
               failed_logged_qps_lower_bound=sum(w["logged_lower_bound"] for w in work if w["failed"]),
               logged_excluded_candidates=sum(len(t.get("excluded", {})) for t in traces),
               certificate_failures=sum(len(t.get("certificate_failures", [])) for t in traces),
               outer_iterations=sum(p.get("outer_iterations", 0) for p in submitted),
               inner_sqp_iterations=sum(p.get("iterations", 0) for p in submitted
                                        if episode["mode"].startswith("fixed_") or p.get("strategy") == "proposal"),
               joint_step_converged_requests=sum(p.get("converged", False) for p in joint),
               native_kkt_converged_requests=sum(p.get("converged", False) for p in submitted
                                                if episode["mode"].startswith("fixed_") or p.get("strategy") == "proposal"),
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
    row.update(selected_horizons=[p["T"] for p in valid if isinstance(p.get("T"), int)],
               planner_time_prices=sorted({float(p.get("planner_time_price", design.PRICE)) for p in valid}),
               selected_horizon_unknown_requests=sum(not isinstance(p.get("T"), int) for p in submitted),
               logged_adjoint_attempts=sum(t.get("adjoint_attempts", 0) for t in traces),
               logged_tight_attempts=sum(t.get("tight_attempts", 0) for t in traces),
               logged_adjoint_stages=sum(v.get("counters", {}).get("adjoint_stages", 0) for v in evaluations),
               logged_adjoint_tail_stages=sum(v.get("counters", {}).get("tail_stages", 0) for v in evaluations),
               logged_adjoint_dual_evaluations=sum(v.get("counters", {}).get("original_box_dual_evaluations", 0) for v in evaluations))
    row["adjoint_ms"] = [sum(v.get("wall_ns", 0) for t in p.get("search_trace", [])
                              for v in t.get("bound_evaluations", []) if v.get("kind") == "adjoint")*1e-6
                         for p in submitted if "search_trace" in p]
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
    for component in ("thread_cpu", "wall_minus_thread_cpu", "gc_collection"):
        row[component+"_ms"] = [p[component+"_ns"]*1e-6 for p in submitted if p.get(component+"_ns") is not None]
    row.update(gc_known_requests=sum("gc_collections" in p for p in submitted),
               gc_collection_count=sum(sum(p.get("gc_collections", [])) for p in submitted),
               requests_with_gc=sum(sum(p.get("gc_collections", []))>0 for p in submitted),
               thread_switch_known_requests=sum(p.get("involuntary_context_switches") is not None for p in submitted),
               voluntary_context_switches=sum(p.get("voluntary_context_switches") or 0 for p in submitted),
               involuntary_context_switches=sum(p.get("involuntary_context_switches") or 0 for p in submitted),
               involuntary_switch_requests=sum((p.get("involuntary_context_switches") or 0)>0 for p in submitted))
    row.update(initial_prediction(episode))
    row.update(first_request_diagnostics(episode))
    return row


def aggregate(rows):
    result = common.aggregate(rows)
    first=[row["first_ms"] for row in rows if row["first_request_known"]]
    first_installed=[row["first_install_delay_ticks"] for row in rows if row["first_install_delay_ticks"] is not None]
    first_scheduled=[row["first_scheduled_install_delay_ticks"] for row in rows if row["first_scheduled_install_delay_ticks"] is not None]
    all_installed=[event["actual_install_delay_ticks"] for row in rows for event in row["installation_events"] if event["actual_install_delay_ticks"] is not None]
    result.update(first_requests=len(rows),first_request_known_count=len(first),
                  first_request_unknown_count=len(rows)-len(first),
                  first_valid_requests=sum(row["first_request_valid"] for row in rows),
                  first_on_time_requests=sum(row["first_request_on_time"] for row in rows),
                  first_requests_above_5_ms=sum(value>5. for value in first),
                  first_installed_requests=len(first_installed),
                  first_scheduled_requests=len(first_scheduled),
                  first_scheduled_install_delay_ticks={str(tick):first_scheduled.count(tick) for tick in sorted(set(first_scheduled))},
                  first_install_delay_ticks={str(tick):first_installed.count(tick) for tick in sorted(set(first_installed))},
                  all_install_delay_ticks={str(tick):all_installed.count(tick) for tick in sorted(set(all_installed))})
    for name,q in (("p50",50),("p95",95),("p99",99),("max",100)):
        result[f"first_request_{name}_ms"]=common.percentile(first,q)
    latency = [value for row in rows for value in row["latencies_ms"]]
    if len(latency) != result["submitted"] or any(not np.isfinite(v) or v < 0 for v in latency):
        raise ValueError("All submitted requests, including errors, need finite nonnegative latency")
    result.update(requests_p99_ms=common.percentile(latency,99),
                  requests_max_ms=max(latency) if latency else None,
                  request_latency_known_count=len(latency))
    for threshold in (50,100):
        count = sum(value > threshold for value in latency)
        result[f"requests_above_{threshold}_ms"] = count
        result[f"requests_above_{threshold}_ms_percent"] = 100.*count/len(latency) if latency else None
    for key in ADDITIONAL_COUNTS:
        result[key] = sum(r[key] for r in rows)
    result["raw_counts_complete"] = result["raw_sample_count_unknown_requests"] == 0
    result["qp_counts_complete"] = result["qp_count_unknown_requests"] == 0
    result["certificate_counts_complete"] = result["certificate_work_unknown_requests"] == 0
    result["custom_joint_line_search_counts_complete"] = result["custom_joint_line_search_unknown_requests"] == 0
    result["refinement_work_complete"] = result["refinement_work_unknown_requests"] == 0
    result["refinement_converged_percent_all_submitted"] = (
        100*result["native_kkt_converged_requests"]/result["submitted"] if result["submitted"] else None)
    horizons = [n for row in rows for n in row["selected_horizons"]]
    result["selected_horizon_known_requests"] = len(horizons)
    result["selected_horizon_unknown_requests"] = result["submitted"]-len(horizons)
    result["selected_horizon_N_median"] = common.percentile(horizons, 50)
    result["selected_horizon_N_p95"] = common.percentile(horizons, 95)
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
        result[component+"_p99"] = common.percentile(values, 99)
        result[component+"_max"] = max(values) if values else None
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
    # The retained cohort has six previously generated starts per quadrant.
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
    """Each controller against shared fixed-N exact SQP on the same physical trial inputs."""
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    if len(phases) > 1:
        phases.append("pooled")
    result = []
    for phase in phases:
        for budget in sorted({r["budget_ms"] for r in rows}):
            scope = [r for r in rows if r["budget_ms"] == budget
                     and (phase == "pooled" or r["phase"] == phase)]
            reference = [r for r in scope if r["mode"] == "fixed_refined"]
            for mode in design.MODES:
                trial = [r for r in scope if r["mode"] == mode]
                result.append({"phase": phase, "condition": "all", "budget_ms": budget,
                               "mode": mode, "comparator": "fixed_refined", "pairs": len(trial),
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
                for comparator in ("full", "previous_paces", "fixed_refined"):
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
                              "first_prediction_comparison_scope":"Diagnostic at common rho=0.05, over each own horizon; not a planner-objective or closed-loop performance improvement",
                              "mean_first_common_rollout_J_delta":float(np.mean(prediction_delta)) if prediction_delta else None,
                              "median_first_common_rollout_J_delta":float(np.median(prediction_delta)) if prediction_delta else None,
                              "median_first_common_rollout_J_change_percent":float(np.median(prediction_relative)) if prediction_relative else None,
                              "paces_first_prediction_horizon_N_median":common.percentile([left[k]["first_prediction_horizon_N"] for k in prediction_pairs], 50),
                              "comparator_first_prediction_horizon_N_median":common.percentile([right[k]["first_prediction_horizon_N"] for k in prediction_pairs], 50),
                              "paces_candidate_qps_per_known_request":ga["known_candidate_qps_per_known_request"],
                              "comparator_candidate_qps_per_known_request":gb["known_candidate_qps_per_known_request"],
                              "paces_qp_unknown_requests":ga["qp_count_unknown_requests"],
                              "comparator_qp_unknown_requests":gb["qp_count_unknown_requests"],
                              "paces_certificate_ms_median":ga["certificate_ms_median"],
                              "paces_certificate_ms_p95":ga["certificate_ms_p95"],
                              "comparator_certificate_ms_p95":gb["certificate_ms_p95"],
                              "paces_p95_ms":ga["requests_p95_ms"], "comparator_p95_ms":gb["requests_p95_ms"],
                              "paces_p95_change_percent":100.*(ga["requests_p95_ms"]/gb["requests_p95_ms"]-1.)
                                  if gb["requests_p95_ms"] else None,
                              "paces_selected_N_median":ga["selected_horizon_N_median"],
                              "comparator_selected_N_median":gb["selected_horizon_N_median"],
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
            latency = "/".join(f"{r['requests_p95_ms']:.2f}" for r in group)
            delivery = "/".join(f"{r['effective_delivery_percent']:.1f}".rstrip("0").rstrip(".") for r in group)
            success = "/".join(str(r["success"]) for r in group)
            lines.append(f"{budget} & {labels[mode]} & {latency} & {delivery} & {success} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\endgroup",
                  "% Pairs are primary/reverse; each success count is out of 48 case-condition trials, not 48 independent starts.",
                  "% Full completion, raw/applied/unknown counts, cost and solver work are retained in grouped.csv/all.json."])
    (out/"compact_paper_table.tex").write_text("\n".join(lines)+"\n")


def horizon_distribution(rows):
    """Counts of all valid selected horizons, including unknown-return coverage."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["phase"], row["cohort"], row["budget_ms"], row["mode"])].append(row)
    output = []
    for (phase, cohort, budget, mode), group in groups.items():
        values = [n for row in group for n in row["selected_horizons"]]
        submitted = sum(row["submitted"] for row in group)
        prices = sorted({price for row in group for price in row["planner_time_prices"]})
        horizons = sorted(set(values)) or [None]
        for n in horizons:
            count = values.count(n) if n is not None else 0
            output.append({"phase": phase, "cohort": cohort, "budget_ms": budget, "mode": mode,
                           "N": n, "requests": count, "submitted_requests": submitted,
                           "planner_time_price":prices[0] if len(prices) == 1 else None,
                           "planner_time_price_count":len(prices), "physical_time_price":design.PRICE,
                           "known_valid_horizon_requests": len(values),
                           "unknown_or_invalid_requests": submitted-len(values),
                           "fraction_of_valid_known": count/len(values) if values else None,
                           "fraction_of_all_submitted": count/submitted if submitted else None})
    return output


def horizon_figure(rows, out):
    """Empirical CDF makes horizon-policy changes visible without smoothing."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":7, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False})
    budgets = sorted({r["budget_ms"] for r in rows})
    fig, axes = plt.subplots(1, len(budgets), figsize=(7.05, 2.35), squeeze=False)
    fig.subplots_adjust(left=.075, right=.99, bottom=.28, top=.78, wspace=.25)
    for index, (ax, budget) in enumerate(zip(axes.flat, budgets, strict=True)):
        for mode in design.MODES:
            selected = [n for row in rows if row["mode"] == mode and row["budget_ms"] == budget
                        for n in row["selected_horizons"]]
            if not selected:
                continue
            x = np.arange(29, 62)
            y = [100.*sum(n <= v for n in selected)/len(selected) for v in x]
            ax.step(x, y, where="post", color=COLORS[mode], lw=1.5 if mode == "paces" else 1.,
                    linestyle="--" if mode == "previous_paces" else "-", label=LABELS[mode])
        ax.set_title(f"({chr(97+index)}) "+(f"{budget} ms budget" if budget else "Zero delivery delay"),
                     loc="left", fontsize=8, pad=7)
        ax.set(xlim=(29, 61), ylim=(-3, 103), xticks=np.arange(30, 61, 5), xlabel="Selected horizon N")
        ax.grid(axis="y", color="#E5E8EA", lw=.5)
        ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Cumulative valid requests (%)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=4, frameon=False, loc="upper center", fontsize=7,
               bbox_to_anchor=(.52, 1.01), handlelength=2.)
    fig.text(.5, .07, "Closed-loop returned horizons; actual-delay states differ. Invalid and unknown returns remain counted.",
             ha="center", fontsize=6.3, color="#59616A")
    fig.savefig(out/"first_tick_selected_horizons.pdf")
    fig.savefig(out/"first_tick_selected_horizons.png", dpi=350)
    plt.close(fig)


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
    third = "success_percent" if has_failure else "certificate_ms_p95"
    titles = ("(a) End-to-end planning", "(b) Executed-cost difference",
              "(c) Strict success" if has_failure else "(c) Screening overhead")
    fig, axes = plt.subplots(1, 3, figsize=(7.05, 2.52))
    fig.subplots_adjust(left=.07, right=.99, bottom=.32, top=.77, wspace=.43)
    cost_limits = [0.]
    for j, mode in enumerate(design.MODES):
        for i, budget in enumerate(budgets):
            x = i+(j-(len(design.MODES)-1)/2)*.19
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
    axes[1].set_ylabel("Cost change vs. fixed SQP (%)")
    axes[1].axhline(0., color="#747B84", lw=.75, zorder=1)
    span = max(.05, max(cost_limits)-min(cost_limits))
    axes[1].set_ylim(min(cost_limits)-.14*span, max(cost_limits)+.14*span)
    axes[2].set_ylabel("Fraction (%)" if has_failure else "Certificate P95 (ms)")
    values = [r[third] for r in summary if r[third] is not None]
    axes[2].set_ylim((-3, 105) if has_failure else (0, 1.14*max(values, default=1.)))
    handles = [Line2D([], [], color=COLORS[m], marker="o", linestyle="none", markersize=4,
                      label=LABELS[m]) for m in design.MODES]
    fig.legend(handles=handles, ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(.52, 1.01),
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
    fig.savefig(out/"first_tick_comparison.pdf")
    fig.savefig(out/"first_tick_comparison.png", dpi=350)
    plt.close(fig)
    return {"third_panel":"strict_success" if has_failure else "certificate_overhead",
            "policy":"Show strict success if any strict failure; otherwise P95 certificate overhead",
            "cost_population":"Ratio of same-pair completed four-second cost sums relative to shared fixed-N exact SQP",
            "cost_intervals":"95% percentile intervals; paired starts resampled within quadrant; conditions/orders retained"}


def paper_figure(rows, out, cost_table=None):
    """Single-column manuscript figure: execution quality and screening cost."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    costs = cost_contrasts(rows) if cost_table is None else cost_table
    summary = grouped(rows, all_conditions=True)
    phases = list(dict.fromkeys(r["phase"] for r in rows))
    budgets = sorted({r["budget_ms"] for r in rows})
    with plt.rc_context({"font.family":"DejaVu Sans", "font.size":6.1, "pdf.fonttype":42,
                         "axes.spines.top":False, "axes.spines.right":False,
                         "axes.linewidth":.55, "xtick.major.width":.55, "ytick.major.width":.55,
                         "xtick.major.size":2.3, "ytick.major.size":2.3}):
        fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9))
        fig.subplots_adjust(left=.13, right=.985, bottom=.29, top=.715, wspace=.67)
        cost_limits, certificate_limits = [0.], [0.]
        cost_points = certificate_points = unknown_certificate = 0
        for index, budget in enumerate(budgets):
            for j, mode in enumerate(design.MODES):
                center = index+(j-(len(design.MODES)-1)/2)*.19
                for k, phase in enumerate(phases):
                    x = center+((k-.5)*.06 if len(phases) > 1 else 0.)
                    style = {"marker":"o" if phase == "primary" else "s", "markersize":2.8,
                             "markerfacecolor":COLORS[mode] if phase == "primary" else "white",
                             "markeredgecolor":COLORS[mode], "markeredgewidth":.65, "linestyle":"none"}
                    cost = next(r for r in costs if r["phase"] == phase and r["budget_ms"] == budget
                                and r["mode"] == mode)
                    value = cost["paired_sum_cost_change_percent"]
                    if value is not None:
                        low, high = cost["paired_sum_cost_change_percent_low"], cost["paired_sum_cost_change_percent_high"]
                        if low is not None and high is not None:
                            axes[0].vlines(x, low, high, color=COLORS[mode], lw=.6, alpha=.8)
                            cost_limits.extend((low, high))
                        axes[0].plot(x, value, **style)
                        cost_limits.append(value)
                        cost_points += 1
                    group = next(r for r in summary if r["phase"] == phase and r["budget_ms"] == budget
                                 and r["mode"] == mode)
                    certificate = group["certificate_ms_p95"]
                    if certificate is not None:
                        axes[1].plot(x, certificate, **style)
                        certificate_limits.append(certificate)
                        certificate_points += 1
                    else:
                        # Missing component diagnostics are not a zero overhead claim.
                        unknown_certificate += 1
        for ax, title in zip(axes, ("(a) Cost vs. fixed SQP", "(b) Screening"), strict=True):
            ax.set_title(title, loc="left", fontsize=6.5, pad=4)
            ax.set_xticks(range(len(budgets)), [str(b) for b in budgets])
            ax.set_xlim(-.52, max(0, len(budgets)-1)+.52)
            ax.set_xlabel("Budget (ms)" if budgets != [0] else "Zero delivery delay", labelpad=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(pad=2)
            ax.grid(axis="y", color="#E5E8EA", lw=.4)
            ax.set_axisbelow(True)
        axes[0].set_ylabel("Executed-cost change (%)", labelpad=2)
        axes[0].axhline(0., color="#747B84", lw=.55, zorder=1)
        span = max(.05, max(cost_limits)-min(cost_limits))
        axes[0].set_ylim(min(cost_limits)-.12*span, max(cost_limits)+.16*span)
        maximum = max(certificate_limits)
        axes[1].set_ylim(-.035*max(maximum, .001), 1.15*max(maximum, .001))
        axes[1].set_ylabel("Certificate P95 (ms)", labelpad=2)
        handles = [Line2D([], [], color=COLORS[mode], marker="o", linestyle="none", markersize=3.,
                          label=LABELS[mode]) for mode in design.MODES]
        fig.legend(handles=handles, ncol=2, frameon=False, loc="upper center", bbox_to_anchor=(.535, 1.01),
                   fontsize=6., columnspacing=1.25, handletextpad=.3, labelspacing=.35, borderpad=0.)
        fig.text(.51, .115, "Filled circles: primary; open squares: reverse.",
                 ha="center", fontsize=5.6, color="#59616A")
        fig.text(.51, .05, "Cost bars: 95% paired start-cluster intervals.",
                 ha="center", fontsize=5.6, color="#59616A")
        fig.savefig(out/"compact_paper_figure.pdf")
        fig.savefig(out/"compact_paper_figure.png", dpi=400)
        plt.close(fig)
    return {"width_inches":3.5, "height_inches":1.9, "cost_points":cost_points,
            "certificate_points":certificate_points, "certificate_missing_groups":unknown_certificate,
            "cost":"Paired completed four-second cost sums relative to shared fixed-N exact SQP; original physical price 0.05",
            "certificate":"P95 logged certificate wall time, already included in end-to-end request latency; unknown groups omitted and counted",
            "orders":"Filled circles primary; open squares reverse",
            "intervals":"95% percentile intervals of paired starts, stratified by quadrant"}


def worst_order_summary(rows):
    """Keep pooled and worse-order tails separate for every closed-loop group."""
    summaries = grouped(rows, all_conditions=True)
    records = []
    for budget in sorted({r["budget_ms"] for r in rows}):
        for mode in dict.fromkeys(r["mode"] for r in rows):
            values = [r for r in summaries if r["budget_ms"] == budget and r["mode"] == mode]
            if not values:
                continue
            pooled = aggregate([r for r in rows if r["budget_ms"] == budget and r["mode"] == mode])
            worst = max(values,key=lambda r:r["requests_p95_ms"])
            cpu = [r["thread_cpu_ms_p95"] for r in values if r["thread_cpu_ms_p95"] is not None]
            records.append({"budget_ms":budget,"mode":mode,"orders":len(values),
                            "worst_order":worst["phase"],"worst_order_wall_p95_ms":worst["requests_p95_ms"],
                            "pooled_wall_p50_ms":pooled["requests_p50_ms"],
                            "pooled_wall_p95_ms":pooled["requests_p95_ms"],
                            "worst_order_wall_p99_ms":max(r["requests_p99_ms"] for r in values),
                            "pooled_wall_p99_ms":pooled["requests_p99_ms"],
                            "wall_max_ms":pooled["requests_max_ms"],
                            "requests_above_50_ms":pooled["requests_above_50_ms"],
                            "requests_above_100_ms":pooled["requests_above_100_ms"],
                            "worst_order_thread_cpu_p95_ms":max(cpu) if cpu else None,
                            "pooled_thread_cpu_p95_ms":pooled["thread_cpu_ms_p95"],
                            "submitted_requests":pooled["submitted"], "strict_successes":pooled["success"],
                            "episodes":pooled["episodes"], "requests_with_gc":pooled["requests_with_gc"],
                            "gc_known_requests":pooled["gc_known_requests"],
                            "involuntary_switch_requests":pooled["involuntary_switch_requests"],
                            "thread_switch_known_requests":pooled["thread_switch_known_requests"]})
    return records


def same_input_outputs(proof, out):
    """Publish all repeated timing passes and the old-backend regression gate."""
    timing = []
    components = []
    for group in proof["timing_by_order"]:
        row = {"pass":group["order"],"mode":group["mode"],"requests":group["requests"],
               "valid_requests":group["valid_requests"],
               "first_requests":group["first_requests"],
               "first_requests_above_5_ms":group["first_requests_above_5_ms"],
               "requests_above_50_ms":group["requests_above_50_ms"],
               "requests_above_100_ms":group["requests_above_100_ms"],
               "gc_known_requests":group["gc_known_requests"],
               "switch_diagnostic_known_requests":group["switch_diagnostic_known_requests"],
               "involuntary_switch_requests":group["involuntary_switch_requests"],
               "requests_with_gc":group["requests_with_gc"],
               "gc_collections_by_generation":json.dumps(group["gc_collections_by_generation"])}
        for component in ("wall_ms","first_wall_ms","thread_cpu_ms","wall_minus_thread_cpu_ms","certificate_ms","gc_collection_ms",
                          "voluntary_context_switches","involuntary_context_switches",
                          "wall_ms_with_involuntary_switch","wall_ms_without_involuntary_switch"):
            row.update({component+"_"+stat:group[component][stat] for stat in ("count","p50","p95","p99","max","total")})
        timing.append(row)
        components.extend({"pass":group["order"],"mode":group["mode"],"component":component,**values}
                          for component,values in group["components_ms"].items())
    write_csv(out/"same_input_timing.csv",timing)
    if components:
        write_csv(out/"same_input_components.csv",components)
    else:
        write_csv(out/"same_input_components.csv",[{"status":"No per-component timing coverage"}])
    sensitivity = proof["repeat_sensitivity"]
    write_csv(out/"same_input_repeats.csv",sensitivity["per_pass"])
    previous = proof["previous_paces_repeat_sensitivity"]
    write_csv(out/"same_input_previous_repeats.csv", previous["per_pass"])
    write_csv(out/"same_input_first_tick.csv", [
        {key: value for key, value in row.items() if key != "wall_ms"}
        | {"wall_ms_"+key: value for key, value in row["wall_ms"].items()}
        for row in proof["first_tick_by_order"]])
    fields = ("verified","archived_observations","unique_input_hashes","pairs","expected_pairs","conclusive",
              "unresolved","matches","bitwise_matches","source_replay_matches","source_replay_bitwise_matches",
              "old_backend_regression_matches","old_backend_regression_bitwise_matches",
              "excluded_candidate_checks","excluded_candidate_failures","maximum_positive_bound_excess","missing_cycles")
    write_csv(out/"same_input_regression.csv",[{key:proof[key] for key in fields}])
    phases = list(dict.fromkeys(row["pass"] for row in timing))
    modes = ("full","previous_paces","paces")
    lines = [r"\begingroup",r"\footnotesize",r"\setlength{\tabcolsep}{2.6pt}",
             r"\begin{tabular}{@{}lrrrrrr@{}}",r"\toprule",
             r" & \multicolumn{3}{c}{Wall P95 [ms]} & \multicolumn{3}{c}{CPU P95 [ms]} \\",
             r"Pass & Full & Prev. & PACES & Full & Prev. & PACES \\",r"\midrule"]
    for phase in phases:
        group = [next(r for r in timing if r["pass"]==phase and r["mode"]==mode) for mode in modes]
        cells = [f"{row[key]:.2f}" if row[key] is not None else "--"
                 for key in ("wall_ms_p95","thread_cpu_ms_p95") for row in group]
        label = ("P" if phase.startswith("primary") else "R")+phase.rsplit("_",1)[-1]
        lines.append(label+" & "+" & ".join(cells)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\endgroup",
                  "% P/R = primary/reverse; repeated observations are not new independent inputs.",
                  "% All submitted requests remain included; CPU/wall residuals and GC are diagnostics, not causal attribution."])
    (out/"same_input_paper_table.tex").write_text("\n".join(lines)+"\n")
    same_input_figure(timing,out)
    tail_distribution_outputs(timing,out,"same_input")
    return {"passes":len(phases),"wall_p95_improves_every_pass":sensitivity["wall_p95_improves_every_pass"],
            "wall_p95_delta_ci_below_zero_every_pass":sensitivity["wall_p95_delta_ci_below_zero_every_pass"],
            "previous_paces_regressed_passes":proof["previous_paces_regressed_passes"],
            "previous_paces_wall_p95_improves_every_pass":previous["wall_p95_improves_every_pass"],
            "previous_paces_wall_p95_delta_ci_below_zero_every_pass":previous["wall_p95_delta_ci_below_zero_every_pass"],
            "old_backend_regression_bitwise_matches":proof["old_backend_regression_bitwise_matches"],
            "paired_population":"All archived observations; unique full-input hashes reported separately",
            "diagnostic_scope":"CPU, switches and GC characterize observed timing; no causal attribution to GC or scheduling without an intervention"}


def tail_distribution_outputs(rows, out, prefix):
    """Keep extreme tails in an explicit publication table, including failures."""
    write_csv(out/(prefix+"_tail_distribution.csv"),rows)
    lines = [r"\begingroup",r"\scriptsize",r"\setlength{\tabcolsep}{2.4pt}",
             r"\begin{tabular}{@{}llrrrrrrr@{}}",r"\toprule",
             r"Order & Method & $n$ & P50 & P95 & P99 & Max & $>50$ & $>100$ \\",r"\midrule"]
    for row in rows:
        phase = row["pass"]
        order = (("P" if phase.startswith("primary") else "R")+phase.rsplit("_",1)[-1]
                 if "_" in phase else phase.capitalize())
        if "budget_ms" in row:
            order += "/"+str(row["budget_ms"])
        label = {"full":"Full","previous_paces":"Previous","paces":"PACES","fixed_refined":"Fixed SQP"}.get(row["mode"],row["mode"].replace("_",r"\_"))
        values = [str(row["requests"])]+[f"{row['wall_ms_'+key]:.2f}" if row['wall_ms_'+key] is not None else "--"
                                        for key in ("p50","p95","p99","max")]
        values += [str(row["requests_above_50_ms"]),str(row["requests_above_100_ms"])]
        lines.append(order+" & "+label+" & "+" & ".join(values)+r" \\")
    lines.extend([r"\bottomrule",r"\end{tabular}",r"\endgroup",
                  "% Wall quantiles and maximum are in milliseconds; >50/>100 are counts, including errors.",
                  "% Repeated passes reuse observations; their sample count is not an independent-input count."])
    (out/(prefix+"_tail_table.tex")).write_text("\n".join(lines)+"\n")


def same_input_figure(timing, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    phases = list(dict.fromkeys(row["pass"] for row in timing))
    modes = ("full","previous_paces","paces")
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":6.1,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55}):
        fig,axes=plt.subplots(1,2,figsize=(3.5,1.9))
        fig.subplots_adjust(left=.115,right=.985,bottom=.315,top=.74,wspace=.4)
        for ax,key,title in zip(axes,("wall_ms_p95","thread_cpu_ms_p95"),
                                ("(a) End-to-end wall time","(b) Thread CPU time"),strict=True):
            maximum=0.
            for mode,marker in zip(modes,("s","^","o"),strict=True):
                values=[next(row[key] for row in timing if row["pass"]==phase and row["mode"]==mode) for phase in phases]
                finite=[value for value in values if value is not None]
                if finite:
                    maximum=max(maximum,max(finite))
                ax.plot(range(len(phases)),[float("nan") if value is None else value for value in values],
                        marker=marker,markersize=3.,lw=.8,color=COLORS[mode],markeredgewidth=.6,
                        markerfacecolor=COLORS[mode] if mode=="paces" else "white")
            ax.set_title(title,loc="left",fontsize=6.3,pad=4)
            ax.set_xticks(range(len(phases)),[("P" if phase.startswith("primary") else "R")+phase.rsplit("_",1)[-1] for phase in phases])
            ax.set(xlim=(-.2,len(phases)-.8),ylim=(0,1.15*max(maximum,.001)),ylabel="P95 (ms)",xlabel="Timing pass")
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(pad=2,length=2.3,width=.55)
            ax.grid(axis="y",color="#E5E8EA",lw=.4)
            ax.set_axisbelow(True)
        handles=[Line2D([],[],color=COLORS[mode],marker=marker,lw=.8,markersize=3.,label=LABELS[mode],
                        markerfacecolor=COLORS[mode] if mode=="paces" else "white")
                 for mode,marker in zip(modes,("s","^","o"),strict=True)]
        fig.legend(handles=handles,ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.52,1.01),
                   fontsize=5.8,columnspacing=.8,handlelength=1.4,handletextpad=.3)
        fig.text(.5,.115,"P/R: primary/reverse; same observations repeated.",ha="center",fontsize=5.5,color="#59616A")
        fig.text(.5,.05,"All requests included; CPU and wall time are distinct metrics.",ha="center",fontsize=5.5,color="#59616A")
        fig.savefig(out/"compact_tail_figure.pdf")
        fig.savefig(out/"compact_tail_figure.png",dpi=400)
        plt.close(fig)


def cost_tail_figure(rows, proof, costs, out):
    """Single-column joint view of repeated timing and executed-cost gap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator
    modes=("full","previous_paces","paces")
    passes=list(dict.fromkeys(group["order"] for group in proof["timing_by_order"]))
    phases=list(dict.fromkeys(row["phase"] for row in rows))
    budgets=sorted({row["budget_ms"] for row in rows})
    with plt.rc_context({"font.family":"DejaVu Sans","font.size":6.1,"pdf.fonttype":42,
                         "axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.55,
                         "xtick.major.width":.55,"ytick.major.width":.55}):
        fig,axes=plt.subplots(1,2,figsize=(3.5,2.05))
        fig.subplots_adjust(left=.115,right=.985,bottom=.31,top=.76,wspace=.53)
        wall_maximum=0.
        for mode,marker in zip(modes,("s","^","o"),strict=True):
            values=[next(group["wall_ms"]["p95"] for group in proof["timing_by_order"]
                         if group["order"]==phase and group["mode"]==mode) for phase in passes]
            finite=[value for value in values if value is not None]
            wall_maximum=max([wall_maximum]+finite)
            axes[0].plot(range(len(passes)),[float("nan") if value is None else value for value in values],
                         marker=marker,markersize=3.,lw=.8,color=COLORS[mode],markeredgewidth=.6,
                         markerfacecolor=COLORS[mode] if mode=="paces" else "white")
        axes[0].set_xticks(range(len(passes)),[("P" if phase.startswith("primary") else "R")+phase.rsplit("_",1)[-1] for phase in passes])
        axes[0].set(xlim=(-.2,len(passes)-.8),ylim=(0,1.15*max(wall_maximum,.001)),xlabel="Timing pass",ylabel="P95 (ms)")
        limits=[0.]
        plotted_costs=0
        for j,mode in enumerate(modes):
            for index,budget in enumerate(budgets):
                center=index+(j-1)*.23
                for k,phase in enumerate(phases):
                    cost=next(row for row in costs if row["phase"]==phase and row["mode"]==mode and row["budget_ms"]==budget)
                    value=cost["paired_sum_cost_change_percent"]
                    if value is None:
                        continue
                    x=center+((k-.5)*.07 if len(phases)>1 else 0.)
                    low,high=cost["paired_sum_cost_change_percent_low"],cost["paired_sum_cost_change_percent_high"]
                    if low is not None and high is not None:
                        axes[1].vlines(x,low,high,color=COLORS[mode],lw=.6,alpha=.8)
                        limits.extend((low,high))
                    axes[1].plot(x,value,marker="o" if phase=="primary" else "s",markersize=2.8,
                                 markerfacecolor=COLORS[mode] if phase=="primary" else "white",
                                 markeredgecolor=COLORS[mode],markeredgewidth=.65,linestyle="none")
                    limits.append(value)
                    plotted_costs+=1
        span=max(.05,max(limits)-min(limits))
        axes[1].set_ylim(min(limits)-.12*span,max(limits)+.16*span)
        axes[1].set_xlim(-.52,max(0,len(budgets)-1)+.52)
        axes[1].set_xticks(range(len(budgets)),[str(budget) for budget in budgets])
        axes[1].set(xlabel="Budget (ms)" if budgets!=[0] else "Zero delivery delay",ylabel="Executed-cost change (%)")
        axes[1].axhline(0.,color="#747B84",lw=.55,zorder=1)
        for ax,title in zip(axes,("(a) Same-input tail","(b) Cost vs. fixed SQP"),strict=True):
            ax.set_title(title,loc="left",fontsize=6.3,pad=4)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
            ax.tick_params(pad=2,length=2.3)
            ax.grid(axis="y",color="#E5E8EA",lw=.4)
            ax.set_axisbelow(True)
        handles=[Line2D([],[],color=COLORS[mode],lw=1.5,label=LABELS[mode]) for mode in modes]
        fig.legend(handles=handles,ncol=3,frameon=False,loc="upper center",bbox_to_anchor=(.52,1.01),
                   fontsize=5.8,columnspacing=.8,handlelength=1.4,handletextpad=.3)
        fig.text(.5,.115,"Cost dots: filled primary, open reverse; P/R: timing order.",ha="center",fontsize=5.5,color="#59616A")
        fig.text(.5,.05,"Cost: paired 4 s sums; bars: 95% start-cluster intervals.",ha="center",fontsize=5.5,color="#59616A")
        fig.savefig(out/"compact_cost_tail_figure.pdf")
        fig.savefig(out/"compact_cost_tail_figure.png",dpi=400)
        plt.close(fig)
    return {"width_inches":3.5,"height_inches":2.05,"timing_passes":len(passes),"cost_points":plotted_costs,
            "left":"End-to-end wall P95 on every registered same-input timing pass; all requests included",
            "right":"Paired complete four-second physical-cost sum change relative to shared fixed-N SQP; common original evaluator",
            "fixed_reference":"Zero-cost-change line; fixed-N is not part of the variable-horizon same-input audit",
            "intervals":"95% paired start-cluster intervals for executed cost; not scheduling uncertainty"}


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
    worst_orders=worst_order_summary(rows)
    write_csv(out/"worst_order_tail.csv",worst_orders)
    all_conditions = grouped(rows, all_conditions=True)
    tails = [{"pass":r["phase"],"mode":r["mode"],"budget_ms":r["budget_ms"],
              "requests":r["submitted"],"valid_requests":r["valid"],
              "wall_ms_p50":r["requests_p50_ms"],"wall_ms_p95":r["requests_p95_ms"],
              "wall_ms_p99":r["requests_p99_ms"],"wall_ms_max":r["requests_max_ms"],
              "requests_above_50_ms":r["requests_above_50_ms"],
              "requests_above_100_ms":r["requests_above_100_ms"]} for r in all_conditions]
    tail_distribution_outputs(tails,out,"closed_loop")
    solver_fields = ("phase", "cohort", "condition", "budget_ms", "mode", "episodes", "submitted", "valid",
                     "invalid", "native_kkt_converged_requests", "refinement_convergence_known_requests",
                     "refinement_nonconverged_requests", "refinement_converged_percent_all_submitted",
                     "refinement_iterations_median", "refinement_iterations_p95", "refinement_iterations_mean",
                     "refinement_iteration_known_requests", "iteration_limit_requests",
                     "refinement_cap_reached_attempts", "refinement_fallback_requests", "refinement_logged_attempts",
                     "refinement_work_unknown_requests", "refinement_work_complete", "known_candidate_qps",
                     "known_refinement_qps", "known_total_qps", "qp_count_unknown_requests",
                     "failed_complete_work_requests", "logged_total_qps_lower_bound", "logged_candidate_qps",
                     "logged_refinement_qps", "failed_logged_qps_lower_bound") + tuple(
                         name for name in ADDITIONAL_COUNTS
                         if name.startswith(("failed_refinement_", "logged_attempt_")))
    first_fields=("phase","cohort","condition","budget_ms","mode","episodes","first_requests",
                  "first_request_known_count","first_request_unknown_count","first_valid_requests","first_on_time_requests",
                  "first_requests_above_5_ms","first_request_p50_ms","first_request_p95_ms","first_request_p99_ms",
                  "first_request_max_ms","first_installed_requests","first_scheduled_requests","first_install_delay_ticks",
                  "first_scheduled_install_delay_ticks","all_install_delay_ticks")
    write_csv(out/"first_request_stats.csv",[{key:json.dumps(row[key],sort_keys=True) if isinstance(row[key],dict) else row[key]
                                           for key in first_fields} for row in all_conditions])
    event_keys=("phase","cohort","condition","case_id","start_id","budget_ms","mode")
    write_csv(out/"installation_ticks.csv",[{key:row[key] for key in event_keys}|event
                                           for row in rows for event in row["installation_events"]])
    write_csv(out/"solver_work.csv", [{key: row[key] for key in solver_fields} for row in all_conditions])
    write_csv(out/"latency_components.csv", [
        {key: row[key] for key in ("phase", "cohort", "condition", "budget_ms", "mode", "submitted")}
        | {"component": component, "known_requests": row[component+"_count"],
           "mean_ms": row[component+"_mean"], "median_ms": row[component+"_median"],
           "p95_ms": row[component+"_p95"], "p99_ms":row[component+"_p99"],
           "max_ms":row[component+"_max"]}
        for row in all_conditions for component in COMPONENTS])
    flat = [{k:json.dumps(v, separators=(",", ":")) if isinstance(v, list) else v for k, v in r.items()} for r in rows]
    write_csv(out/"episodes.csv", flat)
    prediction_fields = ("phase", "cohort", "condition", "case_id", "start_id", "mode", "budget_ms")
    write_csv(out/"first_prediction.csv", [{k:v for k, v in row.items() if k in prediction_fields or k.startswith("first_prediction_")}
                                         for row in flat])
    result = {"episodes":len(rows), "unique_starts":len({r["start_id"] for r in rows}), "kind":manifest["kind"],
              "cohort_scope":("Original eight development starts reused for post-freeze confirmation; one predeclared implementation, no selection" if manifest["kind"]=="confirmation" else "Original eight development starts; interleaved selection only" if manifest["kind"]=="development" else "Previously observed retained starts; same-case retest, not a fresh holdout"),
              "config":manifest["config"], "input_manifest_sha256":run.digest(data/"manifest.json"),
              "report_source_sha256":run.digest(Path(__file__)), "shared_reporting_source_sha256":run.digest(Path(common.__file__)),
              "grouped":separate, "pooled":pooled, "worst_order_tail":worst_orders,
              "first_request_stats":[{key:row[key] for key in first_fields} for row in all_conditions],
              "metric_scope":{"first_request":"Cycle0 only, never a later successful return. >5ms means missing the first physical installation tick, not missing the 50/100ms planning deadline; missing/invalid and actual installation ticks remain explicit.",
                              "latency":"Every submitted request, including invalid/late returns: P50/P95/P99/maximum and strict >50/>100 ms exceedances; no fictitious latency for busy or unreached releases",
                              "delivery":"Valid on-time returns / all 20 scheduled releases; also report on-time fraction among valid submitted requests",
                              "raw":"Exact and >1e-6 N material excursions; missing/nonfinite diagnostics are explicitly unknown, never a zero-violation guarantee",
                              "solver_work":"Complete recorded candidate/refinement work is counted independently of final validity, including failed requests and fallback attempts. Failed pool searches or missing refinement coverage remain unknown; observable partial work is retained separately as logged lower bounds, never as a complete zero-work return",
                              "certificate_work":"Logged Riccati solves/attempted stages and shared forward/reconstruction counters are auxiliary work, not candidate QP solves; failures may stop a planned pass early and remain flagged as unknown partial work",
                              "line_search":"Custom joint rollout attempts only; a proposal zero does not measure or imply zero acados internal merit-function work",
                              "convergence":"Native SQP residual/status at 1e-6. Converged fraction uses all submitted requests; missing convergence diagnostics are counted. Iteration samples sum all logged primary/fallback attempts; cap count is per attempt, not per request.",
                              "fallback":"Exact-curvature unusable attempts may trigger the declared GN fallback; final convergence does not hide failed-attempt work. Attempt-level raw excursions of a discarded solution are separate from the final returned queue, with missing/nonfinite failed arrays explicitly unknown. Legacy GN controllers have no explicit refinement_attempts list.",
                              "thread_timing":"Thread CPU and context switches are per request; unavailable RUSAGE_THREAD counters remain None. Wall-minus-CPU is an observed residual, not exclusively scheduler delay. GC durations/counts observe normal collection without disabling or forcing GC off-timer. No request is removed for switches or collections.",
                              "components":"Logged certificate/native-QP/backend plus refinement initialization/solve/recovery timings, not necessarily exhaustive; known request populations accompany every component. Component quantiles do not add to end-to-end P95.",
                              "cost":"All arms use the identical physical evaluator and original 0.05 time charge, independently of planner arrival price. Four-second executed cost. Main relative statistic is 100*(sum paired controller costs / sum paired comparator costs - 1), not median or mean of per-trial percentages. Both trials must complete; every exclusion remains counted, with no partial-cost success inference.",
                              "first_prediction":"Own-price planner J is archived with its declared rho and is never contrasted across controllers. All first-prediction differences explicitly use common_rollout_J at rho=0.05; differing horizon lengths make even this a diagnostic, not a performance-improvement statistic. Initial-state common nonlinear rollout objective, including horizon time charge, over each controller's own predicted horizon; motor/dynamics-valid predictions only, with missing pairs retained; not four-second executed cost, global nonlinear optimality, or guaranteed ground avoidance",
                              "selected_horizons":"Both preceding and new PACES at the same frozen rho=1 are included; counts cover valid returned requests, with invalid/unknown returns retained separately. Actual-delay states can differ across arms, so this distribution does not establish same-input identity.",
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
        result["paper_figure"] = paper_figure(rows, out, relative_cost)
        horizons = horizon_distribution(rows)
        write_csv(out/"selected_horizons.csv", horizons)
        result["selected_horizons"] = horizons
        horizon_figure(rows, out)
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
        result["same_input_report"] = same_input_outputs(identity_summary,out)
        if "relative_cost" in result:
            result["cost_tail_figure"] = cost_tail_figure(rows,identity_summary,result["relative_cost"],out)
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
