"""Balanced exact-input replay using all retained checks plus cold ordering."""
from math import isfinite

from . import _reuse

_engine = _reuse.load("audit")
_engine.TRACE_ARMS = {"full": "full", "previous_paces": "combined", "paces": "combined"}
_engine.RULE = _engine.RULE | {
    "source": "All 48 current strict PACES primary immediate source episodes",
    "worker_payload": "State, complete previous controls and elapsed stages only, identically for every arm; source plan remains in the parent archive",
    "comparison_scope": "Same-input timings use minimal common payloads; do not pool with the preceding source-plan-heavy offline audit",
}


def cold_schedule(plan, sample):
    """Check new ordering evidence; proxy values never serve as exclusions.

    This supplements the original strict trace audit. It cannot bypass its
    certified endpoints, partition, mandatory upper checks or budget formulas.
    The formal factory always has a bounder and the original lower-check cap.
    """
    checks = {}
    try:
        trace = plan["search_trace"][0]
        record = trace["cold_ordering"]
        scheduler = trace["certification_scheduler"]
        work = trace["certificate_work"]
        horizons = trace["horizons"]
        cold = sample["previous_controls"] is None
        enabled, applied = record["enabled"], record["applied"]
        checks["explicit_boolean_state"] = all(type(record[k]) is bool for k in
            ("enabled", "applied", "bootstrap_attempted"))
        checks["cold_input_only"] = bool(enabled == cold == scheduler["cold_start"])
        checks["declared_activation"] = applied == (enabled and work["max_lower_calls"] > 1
                                                    and scheduler["budget_fraction"] > 0)
        checks["bootstrap_before_any_candidate"] = (
            record["canonical_solves_before_bootstrap"] == 0 if applied
            else record["canonical_solves_before_bootstrap"] is None)
        checks["bootstrap_attempted_once"] = record["bootstrap_attempted"] == applied
        checks["frontloaded_trace_consistent"] = trace["frontloaded_free_pass"] is applied
        checks["initial_target_census"] = (not applied or
            work["free_witness_passes"] == 1 and scheduler["initial_free_targets"] == len(horizons))
        checks["same_paid_bootstrap_accounting"] = scheduler["initial_budget_ns"] == (
            scheduler["bootstrap_ns"] + scheduler["validation_credit_ns"])
        pairs = list(record["proxy_scores"].items())
        proxies = {int(k): v for k, v in pairs}
        checks["proxy_domain_and_finiteness"] = (len(proxies) == len(pairs)
            and set(proxies) <= set(horizons)
            and all(isinstance(v, (int, float)) and not isinstance(v, bool) and isfinite(v)
                    for v in proxies.values()))
        checks["proxy_only_after_bootstrap"] = not proxies or applied
        fallback = trace["causal_pilot"]["grid_seed"]
        if fallback is None:
            fallback = plan["initial_horizon"]
        checks["original_fallback_horizon"] = record["fallback_horizon"] == fallback
        expected = min(proxies, key=lambda n: (proxies[n], n)) if proxies else fallback
        checks["finite_proxy_first_order"] = record["first_horizon"] == trace["order"][0] == expected
        checks["selection_rule"] = record["selection"] == (
            "minimum_finite_proxy_then_earliest" if proxies else "original_seed_fallback")
        minimum = 1 if applied else 2
        checks["declared_face_incumbent_count"] = record["face_min_solved"] == minimum
        face_ok = True
        if applied:
            for face in scheduler["face_estimates"]:
                solved = face["solved_before"]
                face_ok &= (len(solved) >= minimum and len(set(solved)) == len(solved)
                    and solved == trace["order"][:len(solved)]
                    and not set(solved).intersection(face["targets"]))
        checks["face_has_canonical_incumbent"] = bool(face_ok)
        failures = record["bootstrap_failures"]
        checks["bootstrap_failures_retained"] = isinstance(failures, list) and all(
            isinstance(f, str) and f in trace["certificate_failures"] for f in failures)
        checks["inactive_warm_path"] = (cold or (not applied and not record["bootstrap_attempted"]
            and not proxies and not failures and record["face_min_solved"] == 2))
    except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
        checks["complete_cold_trace_schema"] = False
        return {"passed": False, "checks": checks, "schema_error": str(exc)}
    return {"passed": all(checks.values()), "checks": checks}


_original_inspect_group = _engine.inspect_group


def inspect_group(row, sample, config, *, replay=True):
    from . import factory
    result = _original_inspect_group(row, sample, config, replay=replay)
    declared = getattr(factory, "COLD_ORDERING_ENABLED", False)
    if type(declared) is not bool:
        raise ValueError("The frozen cold-ordering declaration must be boolean")
    if declared:
        result["cold_schedule"] = cold_schedule(row["outputs"]["paces"], sample)
        result["checks"]["paces_cold_schedule"] = result["cold_schedule"]["passed"]
    else:
        result["checks"]["paces_cold_schedule_disabled"] = "cold_ordering" not in (
            row["outputs"]["paces"].get("search_trace") or [{}])[0]
    result["passed"] = all(result["checks"].values())
    return result


_engine.inspect_group = inspect_group


def __getattr__(name):
    return getattr(_engine, name)


if __name__ == "__main__":
    _engine.main()
