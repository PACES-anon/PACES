"""Predeclared comparison policy; no historical comparator is changed."""
import numpy as np

from experiments.execution_tail import audit as comparison
from experiments.fixed_nmpc import run as reference

MODES = ("full", "paces", "previous_paces")


def policy(config):
    setting = config.get("refinement_qp_warm_start", 0)
    if type(setting) is not int or setting != 0:
        raise ValueError("The original cold QP initialization must remain unchanged")
    return {"name":"isolated_native_runtime_change", "refinement_qp_warm_start":0,
            "old_new_bitwise_required":False, "new_full_paces_bitwise_required":True,
            "source_replay_bitwise_required":True, "every_arm_cross_pass_identity_required":True,
            "qp_warm_start_contract":{"first_qp":False,"from_nlp":False,"EXACT":0,
                                      "GAUSS_NEWTON":0,"scope":"within-request"},
            "scope":"Unchanged optimization model, constraints, initialization, tolerance and iteration caps; isolated native kernel targets may alter roundoff. Full/new and source replay require bitwise identity; preceding/new complete-vector errors and original KKT convergence are retained without relabelling mismatches.",
            "acceptance":"Unchanged finite-queue/motor-repair/status contract; native KKT convergence is reported separately"}


def check_metadata(mode, metadata, config):
    if mode != "previous_paces" and metadata.get("qp_warm_start_contract") != policy(config)["qp_warm_start_contract"]:
        raise ValueError("Backend QP warm-start metadata differs from the registered contract")


def acceptance(record):
    """Recompute the original final-return contract, without requiring convergence.

    A usable status-2 return was permitted before this study. The exact same
    1e-6 convergence flag and 1e-4 N repair bound remain in force; neither an
    inaccurate status-0 label nor a failed return is silently promoted.
    Independent nonlinear queue replay is performed separately during verify.
    """
    checks = {"no_error": "error" not in record,
              "status_allowed": record.get("status") in (0, 2)}
    residual = np.asarray(record.get("residuals"), dtype=float)
    known = residual.shape == (4,)
    converged = bool(record.get("status") == 0 and known and np.isfinite(residual).all()
                     and np.max(residual) <= reference.backend.TOL)
    checks["kkt_diagnostics_known"] = known
    checks["converged_flag_correct"] = type(record.get("converged")) is bool and record["converged"] == converged
    checks["iteration_limit_flag_correct"] = record.get("iteration_limit") == (record.get("status") == 2)
    n = record.get("T")
    checks["horizon_in_registered_grid"] = type(n) is int and n in range(30, 61, 5)
    arrays = {}
    for name, width, extra in (("raw_queue",4,0),("queue",4,0),("raw_controls",4,0),
                               ("states",12,1),("nominal_states",12,1)):
        value = np.asarray(record.get(name), dtype=float)
        valid = checks["horizon_in_registered_grid"] and value.shape == (n+extra,width) and np.isfinite(value).all()
        checks[name+"_finite_complete"] = bool(valid)
        if valid: arrays[name] = value
    violation = None
    if "raw_queue" in arrays:
        raw = arrays["raw_queue"]
        violation = float(max(0., np.max(-raw), np.max(raw-reference.backend.MAX_MOTOR)))
        checks["raw_repair_cap"] = violation <= reference.design.MAX_CORRECTION
        checks["raw_violation_diagnostic_correct"] = record.get("raw_box_violation") == violation
        checks["raw_control_motor_translation"] = ("raw_controls" in arrays and
            np.array_equal(raw, arrays["raw_controls"]+reference.backend.MID))
        checks["complete_motor_repair_correct"] = ("queue" in arrays and
            np.array_equal(arrays["queue"], np.clip(raw,0.,reference.backend.MAX_MOTOR)))
        checks["raw_violation_count_correct"] = record.get("raw_violating_motor_samples") == int(np.count_nonzero((raw<0.)|(raw>reference.backend.MAX_MOTOR)))
        checks["material_violation_count_correct"] = record.get("material_raw_violating_motor_samples") == int(np.count_nonzero((raw < -1e-6)|(raw > reference.backend.MAX_MOTOR+1e-6)))
    else:
        checks["raw_repair_cap"] = False
    for name in ("J", "common_rollout_J", "solver_nominal_J"):
        value = record.get(name)
        checks[name+"_finite"] = isinstance(value,(int,float)) and np.isfinite(value)
    checks["planner_price_unchanged"] = record.get("planner_time_price") == 1.
    return {"contract_passed": bool(all(checks.values())), "checks": {k:bool(v) for k,v in checks.items()},
            "status": record.get("status"), "error": record.get("error"),
            "kkt_known": known, "native_kkt_converged": converged,
            "status2_usable": bool(record.get("status") == 2 and all(checks.values())),
            "residuals": record.get("residuals"), "raw_box_violation_recomputed": violation}


def verify_nonlinear_queue(state, record):
    """Independent original Python validator; no solver and no new tolerance."""
    if "error" in record:
        return
    checked = reference.validate_queue(state, record)
    for name in ("queue", "raw_queue", "states", "common_rollout_J", "correction",
                 "raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"):
        np.testing.assert_allclose(checked[name], record[name], rtol=2e-11, atol=5e-10)
    np.testing.assert_allclose(record["J"], checked["common_rollout_J"]+
                              (record["planner_time_price"]-reference.design.PRICE)*record["T"],
                              rtol=2e-11,atol=5e-10)


def diagnostics(row):
    old, new = row["previous_paces"], row["paces"]
    accepted = {mode: acceptance(row[mode]) for mode in MODES}
    metrics = {}
    for name in comparison.FIELDS+("residuals",):
        metrics[name] = (comparison.numeric_difference(old[name],new[name]) if name in old and name in new
                         else {"missing":True,"bitwise":False,"maximum_absolute_error":None})
    return {"acceptance": accepted, "backend_change": {
        "old_horizon": old.get("T"), "new_horizon": new.get("T"),
        "horizon_equal": old.get("T") == new.get("T"),
        "metrics": metrics,
        "old_kkt_converged": accepted["previous_paces"]["native_kkt_converged"],
        "new_kkt_converged": accepted["paces"]["native_kkt_converged"],
        "kkt_convergence_regressed": accepted["previous_paces"]["native_kkt_converged"] and not accepted["paces"]["native_kkt_converged"],
        "kkt_convergence_improved": accepted["paces"]["native_kkt_converged"] and not accepted["previous_paces"]["native_kkt_converged"],
        "comparison_scope": "Every entry of complete archived vectors; no truncation, tolerance matching or replacement of the original compare result"}}


def summarize(result, rows, config):
    """Keep every original count; only the declared old/new gate may differ."""
    rule = policy(config)
    per_pass = []
    for phase in dict.fromkeys(row["timing_order"] for row in rows):
        group = [row for row in rows if row["timing_order"] == phase]
        per_pass.append({"pass": phase, "pairs": len(group),
            "old_new_bitwise_matches": sum(row["old_backend_regression"]["bitwise"] for row in group),
            "horizon_changes": sum(not row["backend_change"]["horizon_equal"] for row in group),
            "kkt_convergence_regressions": sum(row["backend_change"]["kkt_convergence_regressed"] for row in group),
            "kkt_convergence_improvements": sum(row["backend_change"]["kkt_convergence_improved"] for row in group),
            "acceptance": {mode: {"requests": len(group),
                "contract_passed": sum(row["acceptance"][mode]["contract_passed"] for row in group),
                "native_kkt_converged": sum(row["acceptance"][mode]["native_kkt_converged"] for row in group),
                "status2_usable": sum(row["acceptance"][mode]["status2_usable"] for row in group)} for mode in MODES},
            "maximum_absolute_errors": {name: max((row["backend_change"]["metrics"][name]["maximum_absolute_error"]
                for row in group if row["backend_change"]["metrics"][name].get("maximum_absolute_error") is not None),default=None)
                for name in comparison.FIELDS+("residuals",)}})
    gates = {
        "complete_balanced_population": bool(rows) and len(rows)==864 and result["schedule_balance"]["balanced"] and result["missing_cycles"]==0,
        "new_full_paces_bitwise": result["matches"]==result["bitwise_matches"]==len(rows),
        "new_source_replay_bitwise": result["source_replay_matches"]==result["source_replay_bitwise_matches"]==len(rows),
        "every_arm_cross_pass_identity": all(item["matched"] for item in result["cross_order_output_hashes"]),
        "all_certificate_checks_pass": result["excluded_candidate_failures"]==0,
        "original_acceptance_contracts": all(row["acceptance"][mode]["contract_passed"] for row in rows for mode in MODES),
        "old_new_identity_when_required": not rule["old_new_bitwise_required"] or result["old_backend_regression_matches"]==result["old_backend_regression_bitwise_matches"]==len(rows),
        "old_new_horizon_preserved": all(row["backend_change"]["horizon_equal"] for row in rows),
        "no_kkt_convergence_regression": all(not row["backend_change"]["kkt_convergence_regressed"] for row in rows),
    }
    return {**result, "verified": bool(all(gates.values())), "comparison_policy": rule,
            "verification_gates": gates, "strict_implementation_identity_verified": result["verified"],
            "backend_change_by_pass": per_pass,
            "old_backend_unresolved_pairs": sum(not row["old_backend_regression"]["conclusive"] for row in rows),
            "raw_failures_scope": "All original comparison mismatches retained, including diagnostic old/new differences; mandatory gate failures are reported separately",
            "old_new_identity_scope": "Required identity" if rule["old_new_bitwise_required"] else "Diagnostic only; actual zero/nonzero and bitwise counts remain unchanged"}
