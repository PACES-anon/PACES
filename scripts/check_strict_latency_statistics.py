"""Independent raw statistics for the source-frozen strict-latency campaign.

The historical verifier is source-pinned and privately reused with five explicit
study bindings. Its complete population, censoring, installation, motor-count,
bitwise decision and supplementary-ledger checks are retained. Added checks
reconstruct timing components and cold ordering directly from raw requests.
No solver, physical reintegration, sample removal or latency adjustment occurs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
from types import ModuleType

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
HISTORICAL = ROOT / "scripts/check_certificate_closed_loop_statistics.py"
HISTORICAL_SHA256 = "deb4d009dcd5cb3c6304f4c26e49f4ee1b9bac28fe30151ffa769c39d4ce05c3"


def validate_source_registry(registration):
    from experiments.strict_latency import run
    if (registration.get("study") != "strict_latency"
            or registration["sources"] != run.source_map()):
        raise ValueError("The complete strict-latency numerical source registry differs")
    previous = run.original.read(run.PRECEDING_MANIFEST)["sources"]
    if len(previous) != 661 or any(registration["sources"].get(k) != v for k, v in previous.items()):
        raise ValueError("The historical 661-source closure changed")


def _load_historical():
    raw = HISTORICAL.read_bytes()
    if hashlib.sha256(raw).hexdigest() != HISTORICAL_SHA256:
        raise ValueError("Historical independent-statistics verifier changed")
    source = raw.decode()
    substitutions = (
        ('    if len(reg["sources"]) != 661:\n        raise ValueError("Frozen source census differs")',
         '    validate_source_registry(reg)'),
        ('from experiments.certificate_closed_loop.supplemental_queue import NATIVE_FIELDS',
         'from experiments.strict_latency.supplemental_queue import NATIVE_FIELDS'),
        ('from experiments.certificate_closed_loop.audit import worker_checks',
         'from experiments.strict_latency.audit import worker_checks'),
        ('{"full": "full", "previous_paces": "paces", "paces": "combined"}[arm]',
         '{"full": "full", "previous_paces": "combined", "paces": "combined"}[arm]'),
        ('route.get("route") != "supplemental_posthoc"',
         'route.get("route") != "supplemental_predeclared"'),
    )
    for old, new in substitutions:
        if source.count(old) != 1:
            raise ValueError("A reviewed historical adapter location changed")
        source = source.replace(old, new)
    module = ModuleType("scripts._strict_latency_statistics_historical")
    module.__file__ = str(HISTORICAL)
    module.__dict__["validate_source_registry"] = validate_source_registry
    exec(compile(source, str(HISTORICAL), "exec"), module.__dict__)
    module.adapter_bindings = {
        "historical_script_sha256": HISTORICAL_SHA256,
        "private_adapted_source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "substitutions": [{"from": old, "to": new} for old, new in substitutions],
        "scope": "Private module only; no historical module/file is modified",
    }
    return module


BASE = _load_historical()
read, digest, value_hash, rows = BASE.read, BASE.digest, BASE.value_hash, BASE.rows

# Independently declared mapping: do not import the report's estimators or map.
COMPONENTS = {
    "complete_request": ("wall_ns",), "thread_cpu": ("thread_cpu_ns",),
    "backend": ("backend_wall_ns",), "certification": ("certificate_ns",),
    "gc": ("gc_collection_ns",),
    "sqp_initialize": ("component_ns", "initialize"),
    "sqp_solve": ("component_ns", "solve"),
    "sqp_recover": ("component_ns", "recover"),
    "initialize": ("policy_component_ns", "initialize"),
    "linearize": ("policy_component_ns", "linearize"),
    "search": ("policy_component_ns", "search"),
    "refine": ("policy_component_ns", "refine"),
    "recover": ("policy_component_ns", "recover"),
    "cpu_initialize": ("policy_component_cpu_ns", "initialize"),
    "cpu_linearize": ("policy_component_cpu_ns", "linearize"),
    "cpu_search": ("policy_component_cpu_ns", "search"),
    "cpu_refine": ("policy_component_cpu_ns", "refine"),
    "cpu_recover": ("policy_component_cpu_ns", "recover"),
}


def cold_trace(plan, previous_controls):
    """Independently check scheduling evidence, never treating proxies as proof."""
    failures = []
    def require(name, condition):
        if not condition:
            failures.append(name)
    try:
        t = plan["search_trace"][0]
        c, s, w = t["cold_ordering"], t["certification_scheduler"], t["certificate_work"]
        cold = previous_controls is None
        active = bool(cold and w["max_lower_calls"] > 1 and s["budget_fraction"] > 0)
        require("explicit_boolean_flags", all(type(c[k]) is bool for k in ("enabled", "applied", "bootstrap_attempted")))
        require("history_activation", c["enabled"] == cold == s["cold_start"] and c["applied"] == active)
        require("bootstrap_position", c["canonical_solves_before_bootstrap"] == (0 if active else None))
        require("bootstrap_attempt", c["bootstrap_attempted"] == active and t["frontloaded_free_pass"] is active)
        require("paid_bootstrap", s["initial_budget_ns"] == s["bootstrap_ns"] + s["validation_credit_ns"])
        if active:
            require("complete_initial_free_targets", s["initial_free_targets"] == len(t["horizons"]) and w["free_witness_passes"] == 1)
        raw = c["proxy_scores"]
        proxy = {int(k): v for k, v in raw.items()}
        require("proxy_domain", len(proxy) == len(raw) and set(proxy) <= set(t["horizons"]))
        require("finite_proxies", all(type(v) in (float, int) and math.isfinite(v) for v in proxy.values()))
        require("proxy_after_bootstrap", not proxy or active)
        seed = t["causal_pilot"]["grid_seed"]
        if seed is None:
            seed = plan["initial_horizon"]
        require("unchanged_fallback_seed", c["fallback_horizon"] == seed)
        first = min(proxy, key=lambda n: (proxy[n], n)) if proxy else seed
        require("canonical_first_order", c["first_horizon"] == t["order"][0] == first)
        require("proxy_selection_label", c["selection"] == ("minimum_finite_proxy_then_earliest" if proxy else "original_seed_fallback"))
        require("face_incumbent_limit", c["face_min_solved"] == (1 if active else 2))
        for face in s["face_estimates"]:
            solved = face["solved_before"]
            require("face_actual_incumbent", len(solved) >= c["face_min_solved"]
                    and len(solved) == len(set(solved)) and solved == t["order"][:len(solved)]
                    and not set(solved).intersection(face["targets"]))
        require("retained_bootstrap_errors", isinstance(c["bootstrap_failures"], list)
                and all(isinstance(v, str) and v in t["certificate_failures"] for v in c["bootstrap_failures"]))
        if not cold:
            require("unchanged_warm_path", not active and not proxy and not c["bootstrap_failures"])
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        failures.append("schema: " + str(exc))
    return {"passed": not failures, "failures": failures}


def request_cohorts(plan):
    result = ["all", "first" if plan["cycle"] == 0 else "later"]
    if "previous_controls" not in plan:
        result.append("history_unknown")
    elif plan["previous_controls"] is None:
        result.append("cold")
        if plan["cycle"] != 0:
            result.append("cold_after_reset")
    else:
        result.append("warm")
    return result


def component_value(plan, keys):
    value = plan
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    if value is not None and (type(value) is not int or value < 0):
        raise ValueError("Timing components require nonnegative integer nanoseconds")
    return value


def summarize_component(values, total):
    if not values:
        return {"available": 0, "missing": total, "median_ms": None, "p95_ms": None,
                "maximum_ms": None, "sum_ms": None}
    array = np.asarray(values, dtype=np.float64)
    return {"available": len(values), "missing": total - len(values),
            "median_ms": float(np.median(array)) * 1e-6,
            "p95_ms": float(np.percentile(array, 95)) * 1e-6,
            "maximum_ms": float(np.max(array)) * 1e-6,
            "sum_ms": float(np.sum(array)) * 1e-6}


def sqp_work(plan):
    """Check native attempt accounting without rejecting poor convergence."""
    attempts = plan.get("refinement_attempts")
    if attempts is None:
        return {"known": False, "failed_return": "error" in plan}
    if not isinstance(attempts, list) or not 1 <= len(attempts) <= 2:
        raise ValueError("Unexpected native exact/GN attempt census")
    for attempt in attempts:
        iteration = attempt.get("iterations")
        if iteration is not None and (type(iteration) is not int or not 0 <= iteration <= 20):
            raise ValueError("Native SQP iteration work exceeds the unchanged attempt cap")
        elapsed = attempt.get("solver_time_s")
        if elapsed is not None and (not math.isfinite(elapsed) or elapsed < 0):
            raise ValueError("Invalid native SQP solver-clock diagnostic")
    complete = all(a.get("work_recorded") is True for a in attempts)
    if plan.get("refinement_work_complete") != complete:
        raise ValueError("Native refinement completeness flag differs")
    if complete:
        actual = sum(a["qps"] for a in attempts)
        if actual != plan.get("refinement_qps", plan["qps"]):
            raise ValueError("Native exact/GN QP work was dropped or counted twice")
    return {"known": complete, "failed_return": "error" in plan,
            "fallback": bool(plan.get("refinement_fallback")),
            "attempts": len(attempts), "converged": plan.get("converged") is True,
            "status2": plan.get("status") == 2}


def check_components(data, reported_components):
    population = defaultdict(lambda: {"requests": 0, "failed_returns": 0, "values": defaultdict(list)})
    source_files, cold_failures, work_counts = {}, [], Counter()
    cold_counts = Counter()
    for kind in ("immediate", "measured"):
        directory = Path(data) / kind
        manifest = read(directory / "manifest.json")
        source_files[kind + "/manifest.json"] = digest(directory / "manifest.json")
        for shard in manifest["archives"]:
            path = directory / shard["file"]
            source_files[kind + "/" + shard["file"]] = digest(path)
            for episode in rows(path):
                for plan in episode["plans"]:
                    if plan["delivery_status"] == "busy":
                        continue
                    evidence = sqp_work(plan)
                    for field in ("known", "failed_return", "fallback", "converged", "status2"):
                        work_counts[episode["mode"] + "/" + field] += bool(evidence.get(field))
                    work_counts[episode["mode"] + "/requests"] += 1
                    work_counts[episode["mode"] + "/attempts"] += evidence.get("attempts", 0)
                    if episode["mode"] == "paces":
                        if plan.get("search_trace"):
                            checked = cold_trace(plan, plan["previous_controls"])
                            cold_counts["checked"] += 1
                            cold_counts["cold"] += plan["previous_controls"] is None
                            if not checked["passed"]:
                                cold_failures.append({"kind": kind, "case_id": episode["case_id"],
                                    "phase": episode["phase"], "budget_ms": episode["budget_ms"],
                                    "cycle": plan["cycle"], **checked})
                        else:
                            cold_counts["missing_trace_failed_return"] += "error" in plan
                            if "error" not in plan:
                                raise ValueError("Usable PACES return has no cold-ordering evidence")
                    for cohort in request_cohorts(plan):
                        key = (kind, episode["phase"], episode["budget_ms"], episode["mode"], cohort)
                        group = population[key]
                        group["requests"] += 1
                        group["failed_returns"] += "error" in plan
                        for name, path_keys in COMPONENTS.items():
                            value = component_value(plan, path_keys)
                            if value is not None:
                                group["values"][name].append(value)
    differences, reconstructed = [], []
    labels = ("kind", "phase", "budget_ms", "mode", "cohort", "component")
    saved = {tuple(r[k] for k in labels): r for r in reported_components["rows"]}
    if len(saved) != len(reported_components["rows"]):
        raise ValueError("Duplicate component statistic row")
    for key, values in sorted(population.items()):
        for component in COMPONENTS:
            label = dict(zip(labels, (*key, component)))
            metrics = {"requests": values["requests"], "failed_returns": values["failed_returns"],
                       **summarize_component(values["values"][component], values["requests"])}
            BASE.compare_metrics(metrics, saved.get((*key, component), {}), (*key, component), differences)
            reconstructed.append(label | metrics)
    if len(reconstructed) != len(saved):
        raise ValueError("Missing or extra component statistic row")
    if source_files != reported_components["raw_files"]:
        raise ValueError("Timing components refer to another raw population")
    return {"verified": not differences and not cold_failures, "rows": reconstructed,
            "discrepancies": differences, "raw_files": source_files,
            "cold_schedule": {"counts": dict(cold_counts), "failures": cold_failures},
            "native_sqp_work": dict(work_counts),
            "scope": "All attempted requests; component quantiles are independent and are never summed"}


def check_identity_cold(directory):
    samples = read(Path(directory) / "inputs.json")
    failures, counted, cold = [], 0, 0
    for pass_index in range(6):
        for row in rows(Path(directory) / f"pairs-{pass_index:03d}.jsonl.gz"):
            sample = samples[row["fixture"]]
            result = cold_trace(row["outputs"]["paces"], sample["previous_controls"])
            if not result["passed"]:
                failures.append({"pass": pass_index, "fixture": row["fixture"], **result})
            counted += 1
            cold += sample["previous_controls"] is None
    return {"verified": counted == 864 and not failures, "comparison_groups": counted,
            "cold_comparison_groups": cold, "failures": failures}


def check(data, report, audit, supplemental=None):
    from experiments.strict_latency import run
    data, report, audit = Path(data), Path(report), Path(audit)
    registration = run.check_registration(data)
    validate_source_registry(registration)
    report_directory = report if report.is_dir() else report.parent
    reported = read(report_directory / "all.json")
    if (reported.get("study") != "strict_latency"
            or reported.get("engine_bindings") != registration["engine_bindings"]
            or reported.get("implementation_selection") != registration["implementation_selection"]):
        raise ValueError("The report belongs to a different study or implementation selection")
    if supplemental is not None:
        extra = reported.get("physical_verification", {}).get("supplemental") or {}
        if extra.get("predeclared") is not True or extra.get("posthoc") is not False:
            raise ValueError("Supplementary verification was not explicitly predeclared")
        for name, sha in read(Path(supplemental) / "registration.json")["supplemental_source_hashes"].items():
            if registration["sources"].get(name) != sha:
                raise ValueError("A supplementary checker was absent from the original source freeze")
    result = BASE.check(data, report, audit, supplemental)
    timing_path = report_directory / "timing_components.json"
    components = check_components(data, read(timing_path))
    cold_identity = check_identity_cold(audit)
    result["study"] = "strict_latency"
    result["component_statistics"] = components
    result["same_input_cold_schedule"] = cold_identity
    result["adapter_bindings"] = BASE.adapter_bindings
    result["verified"] = result["passed"] = bool(result["verified"] and components["verified"] and cold_identity["verified"])
    result["sources"]["strict_latency_statistics_sha256"] = digest(__file__)
    result["sources"]["historical_statistics_sha256"] = HISTORICAL_SHA256
    bound = [Path(__file__), HISTORICAL, timing_path, *(ROOT / name for name in registration["sources"])]
    for path in bound:
        result["files"][str(path.resolve().relative_to(ROOT))] = digest(path)
    result["scope"] = ("Independent raw-population metrics, first-command installation clock, native SQP work, "
                       "cold scheduling, same-input bitwise decisions and predeclared supplementary ledgers; "
                       "no solver or cross-platform physical reintegration")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "report", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--supplemental", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve prior independent review reports")
    try:
        result = check(args.data, args.report, args.audit, args.supplemental)
    except Exception as exc:
        result = {"schema": 1, "study": "strict_latency", "verified": False, "passed": False,
                  "files": {}, "error": str(exc), "script_sha256": digest(__file__)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("verified", "error") if k in result}))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
