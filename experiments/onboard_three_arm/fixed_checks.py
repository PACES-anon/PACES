"""Independent fixed-SQP checks and explicitly scoped full-sequence differences.

Everything here runs after the common request timer.  Missing fixed-arm
certification fields mean not applicable, never an observed zero-duration
certificate.  Different-length queues never pass full-sequence equality.
"""
import hashlib
import numpy as np

FIXED = "fixed_refined"
HORIZON = 30
SEQUENCE_FIELDS = ("queue", "raw_queue", "raw_controls", "states", "nominal_states")


def _array_hash(value):
    array = np.asarray(value, dtype="<f8")
    payload = repr(array.shape).encode() + b"\0" + array.tobytes(order="C")
    return hashlib.sha256(payload).hexdigest()


def sequence_difference(reference, fixed):
    """Keep full shapes/hashes, all aligned differences and unmatched suffixes."""
    a, b = np.asarray(reference, dtype=float), np.asarray(fixed, dtype=float)
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    same_shape = a.shape == b.shape
    result = {"reference_shape": list(a.shape), "fixed_shape": list(b.shape),
              "reference_sha256": _array_hash(a), "fixed_sha256": _array_hash(b),
              "finite": finite, "shape_equal": same_shape,
              "complete_bitwise_equal": bool(same_shape and finite and a.tobytes() == b.tobytes()),
              "complete_max_abs_error": float(np.max(np.abs(b-a), initial=0.)) if same_shape and finite else None}
    aligned = a.ndim == b.ndim and a.ndim >= 1 and a.shape[1:] == b.shape[1:]
    if aligned and finite:
        shared = min(len(a), len(b))
        delta = b[:shared] - a[:shared]
        result.update(
            shared_prefix_rows=shared,
            shared_prefix_only=not same_shape,
            shared_prefix_fixed_minus_reference=delta.tolist(),
            shared_prefix_max_abs_error=float(np.max(np.abs(delta), initial=0.)),
            reference_unmatched_suffix=a[shared:].tolist(),
            fixed_unmatched_suffix=b[shared:].tolist(),
            reference_unmatched_rows=len(a)-shared,
            fixed_unmatched_rows=len(b)-shared,
        )
    else:
        result["shared_prefix_rows"] = None
    return result


def plan_differences(reference, fixed, config):
    """Scores have different return semantics; reprice only the offline report."""
    from experiments.shared_face import design
    rho, physical_price = float(config["arrival_price"]), float(design.PRICE)
    full_common, fixed_common = reference.get("common_rollout_J"), fixed.get("common_rollout_J")
    full_score = (None if full_common is None else float(full_common + (rho-physical_price)*reference["T"]))
    fixed_score = (None if fixed_common is None else float(fixed_common + (rho-physical_price)*fixed["T"]))
    objectives = {
        "raw_return_J": {"reference": reference.get("J"), "fixed": fixed.get("J"),
                         "fixed_minus_reference": None if reference.get("J") is None or fixed.get("J") is None else float(fixed["J"]-reference["J"]),
                         "comparable_semantics": False,
                         "scope": "Reference J is repriced feasible rollout; fixed J is nominal SQP objective at the physical time price. Do not interpret this raw difference as a quality gap."},
        "common_rollout_J": {"reference": full_common, "fixed": fixed_common,
                             "fixed_minus_reference": None if full_common is None or fixed_common is None else float(fixed_common-full_common),
                             "time_price": physical_price,
                             "scope": "Same full nonlinear queue objective at each method's returned horizon; not executed closed-loop cost."},
        "repriced_feasible_score": {"reference": full_score, "fixed": fixed_score,
                                    "fixed_minus_reference": None if full_score is None or fixed_score is None else float(fixed_score-full_score),
                                    "time_price": rho,
                                    "scope": "Both common_rollout_J values plus (arrival_price-physical_price)*T; offline descriptive repricing never changes the fixed solver."},
        "nominal_SQP_J": {"reference": reference.get("solver_nominal_J"), "fixed": fixed.get("J"),
                          "fixed_minus_reference": None if reference.get("solver_nominal_J") is None or fixed.get("J") is None else float(fixed["J"]-reference["solver_nominal_J"]),
                          "time_price": physical_price},
    }
    return {"reference_horizon": reference.get("T"), "fixed_horizon": fixed.get("T"),
            "horizon_equal": reference.get("T") == fixed.get("T"), "objectives": objectives,
            "sequences": {name: sequence_difference(reference[name], fixed[name])
                          if name in reference and name in fixed else {"available": False,
                          "reference_present": name in reference, "fixed_present": name in fixed}
                          for name in SEQUENCE_FIELDS}}


def inspect_fixed(outputs, sample, config):
    """Use the original fixed-branch rollout/residual tests with full arrays."""
    from experiments.algorithm_latency.engineering.costate_development import check_queue
    from experiments.first_tick.run import timing_valid
    from experiments.fixed_nmpc import backend
    plan = outputs[FIXED]
    checks = {
        "fixed_horizon": type(plan.get("T")) is int and plan["T"] == HORIZON,
        "fixed_refined_valid_return": "error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True,
        "fixed_timing": timing_valid(plan),
        "fixed_same_elapsed_shift": plan.get("elapsed_stages") == sample["elapsed_stages"],
        "fixed_same_history_availability": plan.get("warm_started") == (sample["previous_controls"] is not None),
        "fixed_no_external_seed": plan.get("explicit_seed") is False,
        "fixed_complete_work": plan.get("refinement_work_complete") is True,
        "fixed_no_candidate_certificate": "certificate_ns" not in plan and "local_QP_J" not in plan and "verified_local_QP_upper" not in plan,
        "fixed_original_history_shape": sample["previous_controls"] is None or np.shape(sample["previous_controls"]) == (30, 4),
    }
    detail = {"history_validation": "The source-bound original worker restores the complete recorded array before timed_request; the fixed refiner records warm_started/elapsed_stages but does not duplicate previous_controls in its reply.",
              "certification": "not_applicable: fixed_refined performs no candidate/prefix search; all SQP and common complete-queue checks remain timed."}
    for name, shape in {"queue": (30, 4), "raw_queue": (30, 4), "raw_controls": (30, 4),
                        "states": (31, 12), "nominal_states": (31, 12), "residuals": (4,)}.items():
        value = np.asarray(plan.get(name), dtype=float)
        checks["fixed_complete_"+name] = value.shape == shape and bool(np.isfinite(value).all())
    try:
        check_queue(sample["state"], plan, FIXED)
        checks["fixed_independent_replay"] = "error" not in plan
    except Exception as exc:
        checks["fixed_independent_replay"] = False
        detail["replay_error"] = str(exc)
    try:
        case = backend.case_for(HORIZON)
        expected = backend.objective(case, np.asarray(plan["nominal_states"]), np.asarray(plan["raw_controls"]))
        np.testing.assert_allclose(plan["J"], expected, rtol=2e-11, atol=5e-10)
        np.testing.assert_allclose(plan["raw_queue"], np.asarray(plan["raw_controls"])+backend.MID, rtol=2e-11, atol=5e-10)
        checks["fixed_nominal_objective"] = True
        detail["independent_nominal_J"] = expected
    except Exception as exc:
        checks["fixed_nominal_objective"] = False
        detail["objective_error"] = str(exc)
    return {"checks": checks, "passed": all(checks.values()), "detail": detail,
            "differences": {arm: plan_differences(outputs[arm], plan, config) for arm in ("full", "paces")}}


def fixed_worker_checks(setup, closed, registration):
    """Fixed uses Full's N=30 SQP/GN options and the same attested runtime."""
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    from experiments.gc_lifetime_confirmation.factory import FACTORY
    a, b = setup.get(FIXED, {}), closed.get(FIXED, {}) or {}
    dependency = registration["runtime"]["dependencies"]["current"]
    expected = {"target": "GENERIC", "manifest_sha256": dependency["runtime_sha256"],
                "library_hashes": dependency["runtime"]["library_hashes"]}
    full_options = setup.get("full", {}).get("options", {})
    expected_options = {"30": full_options.get("30")}
    return {
        "fixed_options_match_full_N30": expected_options["30"] is not None and a.get("options") == b.get("options") == expected_options,
        "fixed_runtime": runtime_identity(a.get("runtime", {})) == runtime_identity(b.get("runtime", {})) == expected,
        "fixed_software": a.get("runtime", {}).get("onboard_software") == b.get("runtime", {}).get("onboard_software") == registration["software"],
        "fixed_factory": a.get("declared_factory") == FACTORY and a.get("declared_mode") == FIXED and a.get("closed_loop_config") == registration["config"],
        "fixed_affinity": a.get("affinity") == b.get("affinity") == registration["affinity"],
        "fixed_gc": a.get("gc_enabled") is True and b.get("gc_enabled") is True and a.get("gc_threshold") == b.get("gc_threshold") == setup["full"].get("gc_threshold"),
        "fixed_single_thread": all(a.get("worker_process_state", {}).get("thread_environment", {}).get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
        "fixed_explicit_post_reply_cleanup": a.get("worker_reference_cleanup", {}).get("explicit_clear") is True,
        "fixed_no_audit_observer": a.get("audit_observer_installed") is False,
    }
