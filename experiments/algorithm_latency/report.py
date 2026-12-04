"""Algorithm-latency reporting with frozen first-tick estimators and complete tails."""
import argparse
import json
from pathlib import Path

from experiments.first_tick import report as preceding
from . import design, run

# Pure accounting/statistical helpers keep their original estimator and seed.
# No controller, module globals, or numerical source is patched.
common = preceding.common
LABELS, COLORS = preceding.LABELS, preceding.COLORS
FORWARD_COUNTERS = preceding.FORWARD_COUNTERS
ADDITIONAL_COUNTS = preceding.ADDITIONAL_COUNTS
COMPONENTS = preceding.COMPONENTS
initial_prediction = preceding.initial_prediction
failed_attempt_diagnostics = preceding.failed_attempt_diagnostics
qp_accounting = preceding.qp_accounting
first_request_diagnostics = preceding.first_request_diagnostics
compact = preceding.compact
aggregate = preceding.aggregate
grouped = preceding.grouped
draws = preceding.draws
episode_key = preceding.episode_key
cost_pair_summary = preceding.cost_pair_summary
cost_contrasts = preceding.cost_contrasts
paired = preceding.paired
write_csv = preceding.write_csv
paper_table = preceding.paper_table
horizon_distribution = preceding.horizon_distribution
horizon_figure = preceding.horizon_figure
figure = preceding.figure
paper_figure = preceding.paper_figure
worst_order_summary = preceding.worst_order_summary
tail_distribution_outputs = preceding.tail_distribution_outputs
same_input_figure = preceding.same_input_figure
cost_tail_figure = preceding.cost_tail_figure


def same_input_outputs(proof, out):
    result = preceding.same_input_outputs(proof, out)
    changes = proof["backend_change_by_pass"]
    write_csv(Path(out)/"same_input_algorithm_change.csv", [
        {key:value for key,value in row.items() if key not in ("acceptance","maximum_absolute_errors")}
        | {"comparison_policy":proof["comparison_policy"].get("name"),
           "old_new_bitwise_required":proof["comparison_policy"]["old_new_bitwise_required"]}
        | {"maximum_absolute_error_"+key:value for key,value in row["maximum_absolute_errors"].items()}
        for row in changes])
    write_csv(Path(out)/"same_input_acceptance.csv", [
        {"pass":row["pass"],"mode":mode,**values}
        for row in changes for mode,values in row["acceptance"].items()])
    write_csv(Path(out)/"offline_worker_roundtrip.csv", [
        {key:value for key,value in row.items() if key!="roundtrip_ms"}
        | {"roundtrip_"+name+"_ms":value for name,value in row["roundtrip_ms"].items()}
        for row in proof["offline_worker_roundtrip"]])
    return result | {"comparison_policy":proof["comparison_policy"],
                     "verification_gates":proof["verification_gates"],
                     "strict_implementation_identity_verified":proof["strict_implementation_identity_verified"],
                     "legacy_strict_identity_scope":"Diagnostic of all three historical comparison routes, including expected old/current algorithm differences; not a current-certificate verification gate",
                     "current_implementation_identity_verified":proof["current_implementation_identity_verified"],
                     "previous_current_bitwise_identity_verified":proof["previous_current_bitwise_identity_verified"],
                     "current_initialization_bitwise_matches":proof["current_initialization_bitwise_matches"],
                     "old_new_identity_scope":proof["old_new_identity_scope"]}


def convergence_contrasts(groups):
    rows=[]
    for new in groups:
        if new["mode"] != "paces": continue
        old=next(row for row in groups if row["mode"]=="previous_paces" and
                 all(row[key]==new[key] for key in ("phase","condition","budget_ms","cohort")))
        new_rate=100*new["native_kkt_converged_requests"]/new["submitted"] if new["submitted"] else None
        old_rate=100*old["native_kkt_converged_requests"]/old["submitted"] if old["submitted"] else None
        rows.append({key:new[key] for key in ("phase","cohort","condition","budget_ms")}|{
            "new_submitted":new["submitted"],"previous_submitted":old["submitted"],
            "new_native_kkt_converged":new["native_kkt_converged_requests"],
            "previous_native_kkt_converged":old["native_kkt_converged_requests"],
            "new_convergence_known":new["refinement_convergence_known_requests"],
            "previous_convergence_known":old["refinement_convergence_known_requests"],
            "new_converged_percent_all_submitted":new_rate,"previous_converged_percent_all_submitted":old_rate,
            "change_percentage_points":new_rate-old_rate if new_rate is not None and old_rate is not None else None,
            "regressed":new_rate<old_rate if new_rate is not None and old_rate is not None else None,
            "scope":"Native 1e-6 convergence; valid status-2 returns are not converged. Actual-delay inputs may differ."})
    return rows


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
    convergence = convergence_contrasts(all_conditions)
    write_csv(out/"kkt_convergence_comparison.csv", convergence)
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
              "comparison_policy":run.audit_policy.policy(manifest["config"]),
              "report_source_sha256":run.digest(Path(__file__)), "inherited_reporting_source_sha256":run.digest(Path(preceding.__file__)), "shared_reporting_source_sha256":run.digest(Path(common.__file__)),
              "grouped":separate, "pooled":pooled, "worst_order_tail":worst_orders,
              "first_request_stats":[{key:row[key] for key in first_fields} for row in all_conditions],
              "kkt_convergence_comparison":convergence,
              "metric_scope":{"first_request":"Cycle0 only, never a later successful return. >5ms means missing the first physical installation tick, not missing the 50/100ms planning deadline; missing/invalid and actual installation ticks remain explicit.",
                              "algorithm_change":run.audit_policy.policy(manifest["config"])["scope"],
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
