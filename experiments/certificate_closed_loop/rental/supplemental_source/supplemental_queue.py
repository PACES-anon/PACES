"""Additive diagnosis of finite-precision nonlinear queue replay.

The legacy accumulated NumPy-rollout verdict is retained separately. This
checker does not change a controller, acceptance rule, motor limit, KKT
tolerance, or certificate. It checks the archived native numerical execution
exactly and the model independently at every stored transition using the
original Python comparison tolerance. It is not a nonlinear optimality proof.
"""
import numpy as np

from experiments.algorithm_latency.engineering import costate_development as original
from experiments.dispatch_latency.audit_policy import acceptance
from experiments.first_tick import run as timer
from experiments.fixed_nmpc import backend, run as physical

RTOL, ATOL = 2e-11, 5e-10
NATIVE_FIELDS = ("queue", "raw_queue", "states", "nominal_states", "common_rollout_J", "correction",
                 "raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples",
                 "trajectory_defect", "nominal_domain_error", "predicted_ground")


def exact_value(a, b):
    """Exact types for flags/counts and complete binary64 arrays for numerics."""
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, (bool, np.bool_)) or isinstance(b, (bool, np.bool_)):
        return isinstance(a, (bool, np.bool_)) and isinstance(b, (bool, np.bool_)) and bool(a) == bool(b)
    if isinstance(a, (int, np.integer)) and isinstance(b, (int, np.integer)):
        return int(a) == int(b)
    try:
        x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return bool(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all() and x.tobytes() == y.tobytes())
    except (TypeError, ValueError):
        return False


def legacy_verdict(state, plan, mode):
    """Run the unchanged whole-rollout checker and keep its original failure."""
    try:
        original.check_queue(state, plan, mode)
        return {"checked": True, "passed": True, "error": None}
    except Exception as exc:
        return {"checked": True, "passed": False, "error_type": type(exc).__name__, "error": str(exc)}


def check_queue(native, state, plan, mode, *, legacy=True):
    """Return diagnostics rather than dropping a failed planner observation.

    ``native`` is the original pinned NativeFlight object owned by the caller;
    no new controller is constructed and no solver is called here. Exact native
    replay and local independent Python checks are supplementary integrity
    evidence, not a replacement 'pass' for the legacy accumulated-rollout test.
    """
    checks, errors = {}, []
    result = {"verified": False, "checks": checks, "errors": errors,
              "thresholds": {"native": "bitwise binary64; exact flags/counts", "python_local_rtol": RTOL,
                             "python_local_atol": ATOL, "native_kkt_tolerance": backend.TOL,
                             "motor_repair_cap": backend.MAX_CORRECTION},
              "failed_planner_return": "error" in plan, "transitions_checked": 0,
              "max_local_defect": None, "max_local_tolerance_ratio": None,
              "legacy": legacy_verdict(state, plan, mode) if legacy else {"checked": False, "passed": None},
              "scope": "Additive numerical replay evidence; original accumulated Python rollout verdict retained; no new certificate or global nonlinear guarantee"}
    result["legacy_mismatch"] = bool(result["legacy"]["checked"] and result["legacy"]["passed"] is False)
    try:
        checks["original_request_timing"] = bool(timer.timing_valid(plan) and
            plan["wall_minus_thread_cpu_ns"] == plan["wall_ns"] - plan["thread_cpu_ns"])
        if "error" in plan:
            # The frozen checker also returns after timing diagnostics for an
            # errored request. Its invalid delivery is never upgraded to usable.
            result.update(verified=all(checks.values()), queue_scope="No usable queue claimed for failed planner return")
            return result
        if mode not in ("full", "previous_paces", "paces", "fixed_refined"):
            raise ValueError("Unknown registered arm")
        if mode == "fixed_refined":
            residual = np.asarray(plan["residuals"], dtype=float)
            converged = bool(plan["status"] == 0 and np.isfinite(residual).all() and np.max(residual) <= backend.TOL)
            checks["original_status_contract"] = bool(plan["status"] in (0, 2)
                and plan["iteration_limit"] == (plan["status"] == 2) and plan["converged"] == converged)
            checks["fixed_objective_semantics"] = "planner_time_price" not in plan and plan["T"] == 30
        else:
            contract = acceptance(plan)
            result["original_acceptance"] = contract
            checks["original_return_contract"] = contract["contract_passed"]
        checked = native.validate_queue(np.asarray(state, dtype=float), plan)
        native_checks = {name: name in plan and name in checked and exact_value(checked[name], plan[name]) for name in NATIVE_FIELDS}
        result["native_fields"] = native_checks
        checks["complete_native_queue_replay"] = all(native_checks.values())
        # The common timer reprices only the variable-horizon result. The
        # fixed controller's J retains its original solver objective semantics.
        if mode != "fixed_refined":
            repriced = checked["common_rollout_J"] + (plan["planner_time_price"] - physical.design.PRICE) * plan["T"]
            checks["repriced_objective_bitwise"] = exact_value(repriced, plan["J"])
        else:
            checks["fixed_solver_objective_preserved"] = exact_value(checked["J"], plan["J"])
        states, queue = np.asarray(plan["states"], dtype=float), np.asarray(plan["queue"], dtype=float)
        horizon = plan["T"]
        if states.shape != (horizon + 1, 12) or queue.shape != (horizon, 4):
            raise ValueError("Incomplete native state or motor sequence")
        observed = backend.relative(np.asarray(state, dtype=float)) + backend.GOAL
        checks["initial_observed_state_bitwise"] = exact_value(states[0], observed)
        local, ratios, failures = [], [], []
        for k in range(horizon):
            # Restart at each archived state: independent local model checking,
            # without conflating sensitivity growth with a one-step mismatch.
            predicted = backend.discrete_step(states[k], queue[k] - backend.MID)
            error = np.abs(predicted - states[k + 1])
            threshold = ATOL + RTOL * np.abs(states[k + 1])
            local.append(float(np.max(error)))
            ratios.append(float(np.max(error / threshold)))
            if not np.isfinite(predicted).all() or not np.all(error <= threshold):
                failures.append({"stage": k, "maximum_absolute_error": local[-1],
                                 "maximum_tolerance_ratio": ratios[-1]})
        result.update(transitions_checked=horizon, max_local_defect=max(local, default=0.),
                      max_local_tolerance_ratio=max(ratios, default=0.), local_failures=failures)
        checks["independent_python_transitions"] = not failures
    except Exception as exc:
        errors.append({"error_type": type(exc).__name__, "error": str(exc)})
    result["verified"] = bool(checks and all(checks.values()) and not errors)
    return result
