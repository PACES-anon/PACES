"""Post-hoc value audit of archived verified-search work and timer boundaries.

Reads JSON values only. It neither runs an optimizer nor re-proves interval
enclosures. This script is deliberately outside run.NUMERICAL_FILES and the
formal source registry. Every request, checker failure and recorded optional
certificate failure is retained in the output.
"""
import argparse
import ast
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ARMS = ("full", "paces")
ALL_ARMS = ("legacy_full", "legacy_paces", *ARMS)
EXPECTED_H = 7
RANKING = "verified_feasible_cost_upper_then_earliest_horizon"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def label(path):
    path = Path(path).resolve()
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def number(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def count(value):
    return type(value) is int and value >= 0


def percentile(values, percent):
    """Linear interpolation, matching the archived report's default quantile."""
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered)-1)*percent/100.
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    return ordered[low]+(ordered[high]-ordered[low])*(pos-low)


def numeric_summary(values):
    if not values:
        return {"count": 0}
    return {"count": len(values), "min": min(values), "p50": percentile(values, 50),
            "p95": percentile(values, 95), "max": max(values), "sum": sum(values)}


def json_safe(value):
    """Retain nonfinite failure evidence without emitting nonstandard JSON."""
    if isinstance(value, float) and not math.isfinite(value):
        return repr(value)
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def audit_request(record, arm, check):
    """Return a compact record; checks use only the supplied archive values."""
    output = record["outputs"][arm]
    row = {"pass": record["pass"], "fixture": record["fixture"], "arm": arm,
           "input_sha256": record["input_sha256"],
           "request_error": output.get("error")}
    check("request_has_no_error", "error" not in output, error=output.get("error"))
    traces = output.get("search_trace")
    check("exactly_one_search_trace", isinstance(traces, list) and len(traces) == 1)
    if not isinstance(traces, list) or len(traces) != 1:
        return row
    trace = traces[0]
    horizons, order = trace["horizons"], trace["order"]
    solved, excluded = trace["solved"], trace["excluded"]
    check("horizon_domain", isinstance(horizons, list) and len(horizons) == EXPECTED_H
          and all(type(h) is int and h > 0 for h in horizons)
          and horizons == sorted(set(horizons)), horizons=horizons)
    H = len(horizons)
    solved_h = [entry["N"] for entry in solved]
    excluded_h = [int(key) for key in excluded]
    check("exclusion_keys_canonical", all(str(int(key)) == key for key in excluded))
    check("order_unique", len(order) == len(set(order)), order=order)
    check("solved_unique", len(solved_h) == len(set(solved_h)), solved=solved_h)
    check("order_matches_solved", order == solved_h, order=order, solved=solved_h)
    check("candidate_count", count(trace["candidate_solves"])
          and trace["candidate_solves"] == len(order) == len(solved))
    check("solved_excluded_disjoint", not set(solved_h).intersection(excluded_h))
    check("solved_excluded_partition", set(solved_h).union(excluded_h) == set(horizons))
    check("proposal_count", output["proposal_qps"] == len(solved))
    check("selected_is_solved", trace["selected_horizon"] in solved_h)
    check("selected_matches_output", trace["selected_horizon"] == output["T"])
    check("ranking_definition", trace["ranking"] == RANKING
          and output["numerical_reference"] == RANKING)

    scores = {}
    for entry in solved:
        n = entry["N"]
        lo, hi = entry["verified_cost_lower"], entry["verified_cost_upper"]
        check("supplied_cost_interval_order", number(lo) and number(hi) and lo <= hi,
              horizon=n, lower=lo, upper=hi)
        check("native_diagnostic_finite", number(entry["J"]), horizon=n)
        scores[n] = hi
    selected = trace["selected_horizon"]
    if scores and selected in scores:
        check("selected_upper_score", trace["selected_upper_score"] == scores[selected]
              == output["verified_local_QP_upper"])
        check("selected_lexicographic_minimum",
              selected == min(scores, key=lambda n: (scores[n], n)))

    work = trace["certificate_work"]
    fields = ("lower_calls", "upper_calls", "free_witness_passes",
              "face_witness_passes", "constructed_witnesses", "max_lower_calls",
              "max_upper_calls", "max_free_witness_passes", "max_face_witness_passes")
    for field in fields:
        check("work_counter_nonnegative_integer", count(work[field]), field=field,
              value=work[field])
    check("configured_lower_budget", work["max_lower_calls"] == 2*H+1)
    check("lower_budget", work["lower_calls"] <= 2*H+1
          and work["lower_calls"] <= work["max_lower_calls"])
    check("upper_count_equals_solved", work["upper_calls"] == len(solved) <= H
          and work["max_upper_calls"] == H)
    check("free_pass_budget", work["free_witness_passes"] <= 1
          and work["max_free_witness_passes"] == 1)
    check("face_pass_budget", work["face_witness_passes"] <= 1
          and work["max_face_witness_passes"] == 1)
    check("work_counter_aliases", work["free_witness_passes"] == trace["free_attempts"]
          and work["face_witness_passes"] == trace["face_attempts"]
          and trace["tight_attempts"] == trace["free_attempts"]+trace["face_attempts"])
    check("reported_budget_respected", work["budget_respected"] is True)
    evaluations = trace["bound_evaluations"]
    kinds = Counter(item["kind"] for item in evaluations)
    check("successful_lower_evaluations_within_attempts",
          len(evaluations) <= work["lower_calls"])
    check("bound_evaluation_kind_counts",
          set(kinds) <= {"verified_initial_floor", "verified_free_dual", "verified_face_dual"}
          and kinds["verified_initial_floor"] <= 1
          and kinds["verified_free_dual"] <= H and kinds["verified_face_dual"] <= H)
    for entry in evaluations:
        check("bound_evaluation_finite_lower", number(entry["lower"]),
              kind=entry["kind"], horizon=entry.get("horizon"))
        if entry["kind"] != "verified_initial_floor":
            check("dual_interval_order", number(entry["upper"])
                  and entry["lower"] <= entry["upper"], horizon=entry["horizon"])
    if arm == "full":
        check("full_enumerates_without_optional_screening",
              len(solved) == H and not excluded and work["lower_calls"] == 0
              and work["free_witness_passes"] == work["face_witness_passes"] == 0)

    components = trace["certificate_components_ns"]
    for key, value in components.items():
        check("certificate_component_nonnegative_integer_ns", count(value),
              field=key, value=value)
    certificate = trace["certificate_ns"]
    native = trace["native_qp_ns"]
    search = output["policy_component_ns"]["search"]
    backend = output["backend_wall_ns"]
    complete = output["wall_ns"]
    for name, value in (("certificate_ns", certificate), ("native_qp_ns", native),
                        ("policy_component_ns.search", search),
                        ("backend_wall_ns", backend), ("wall_ns", complete)):
        check("timer_nonnegative_integer_ns", count(value), field=name, value=value)
    check("certificate_components_exact_sum", sum(components.values()) == certificate,
          component_sum=sum(components.values()), certificate_ns=certificate)
    check("certificate_alias", certificate == output["certificate_ns"])
    check("disjoint_certificate_and_native_within_search", certificate+native <= search,
          certificate_ns=certificate, native_qp_ns=native, search_ns=search)
    check("search_within_backend", search <= backend, search_ns=search, backend_ns=backend)
    check("backend_within_complete_request", backend <= complete,
          backend_ns=backend, complete_ns=complete)
    policy = output["policy_component_ns"]
    check("policy_timers_nonnegative_integer_ns", all(count(v) for v in policy.values()))
    check("policy_components_within_backend", sum(policy.values()) <= backend,
          policy_component_sum=sum(policy.values()), backend_ns=backend)

    certificate_failures = trace["certificate_failures"]
    check("certificate_failure_list", isinstance(certificate_failures, list))
    if certificate_failures:
        check("optional_failure_keeps_fallback_flag", trace["fallback_to_enumeration"] is True)
    reference = record["outputs"]["full"]
    reference_traces = reference.get("search_trace", [])
    reference_scores = {}
    if len(reference_traces) == 1:
        reference_scores = {s["N"]: s["verified_cost_upper"]
                            for s in reference_traces[0]["solved"]}
    exclusion_checks = []
    for key, evidence in excluded.items():
        n = int(key)
        lo, hi = evidence["lower"], evidence["upper"]
        check("strict_exclusion_symbol", number(lo) and number(hi) and lo > hi,
              horizon=n, lower=lo, upper=hi)
        check("exclusion_marked_verified", evidence["verified"] is True
              and evidence["guard"] == 0
              and evidence["comparison"] == "strict_interval_separation", horizon=n)
        check("pruning_incumbent_not_below_final_score", hi >= trace["selected_upper_score"],
              horizon=n)
        q = reference_scores.get(n)
        check("exclusion_against_recorded_full_score",
              number(q) and q >= lo and q > hi, horizon=n, full_upper_score=q,
              lower=lo, incumbent_upper=hi)
        exclusion_checks.append({"horizon": n, "lower_minus_incumbent_upper": lo-hi,
                                 "recorded_full_upper": q})
    row.update(horizons=horizons, order=order, solved=solved_h, excluded=excluded_h,
               candidate_solves=len(solved), certificate_work=work,
               successful_bound_evaluations=dict(kinds),
               certificate_failures=certificate_failures,
               budget_exhausted=work["budget_exhausted"],
               fallback_to_enumeration=trace["fallback_to_enumeration"],
               exclusion_value_checks=exclusion_checks,
               timing_ns={"certificate": certificate, "certificate_components": components,
                          "native_qp": native, "search": search, "backend": backend,
                          "complete": complete,
                          "search_minus_certificate_and_native": search-certificate-native,
                          "backend_minus_search": backend-search,
                          "complete_minus_backend": complete-backend})
    return row


def validate(data):
    data = Path(data).resolve()
    raw = data/"pairs.jsonl.gz"
    registration = json.loads((data/"registration.json").read_text())
    selection = json.loads((data/"selection.json").read_text())
    inputs = json.loads((data/"inputs.json").read_text())
    failures, rows = [], []
    check_counts, failure_counts = Counter(), Counter()
    record_count, seen = 0, set()
    wall_by_pass = defaultdict(list)

    def checker(context):
        def check(code, condition, **details):
            check_counts[code] += 1
            if not condition:
                failure_counts[code] += 1
                failures.append(dict(context, check=code, **details))
        return check

    global_check = checker({"scope": "archive"})
    script_name = label(__file__)
    run_file = Path(__file__).with_name("run.py")
    numerical_files = None
    for node in ast.parse(run_file.read_text()).body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name)
                and t.id == "NUMERICAL_FILES" for t in node.targets):
            numerical_files = ast.literal_eval(node.value)
    explicit_source_names = set(selection.get("sources", {}))
    if numerical_files is not None:
        explicit_source_names.update(str(Path(script_name).parent/name)
                                     for name in numerical_files)
    global_check("posthoc_script_outside_frozen_sources",
                 script_name not in registration["sources"]
                 and script_name not in explicit_source_names
                 and numerical_files is not None,
                 script=script_name)
    expected = {(p, i) for p in range(registration["passes"]) for i in range(len(inputs))}
    with gzip.open(raw, "rt") as stream:
        for line_number, line in enumerate(stream, 1):
            record_count += 1
            context = {"line": line_number}
            try:
                record = json.loads(line)
                context.update(pass_index=record["pass"], fixture=record["fixture"])
                check = checker(context)
                key = (record["pass"], record["fixture"])
                check("unique_pass_fixture", key not in seen)
                seen.add(key)
                check("registered_pass_fixture", key in expected)
                check("complete_input_hash", key in expected and
                      record["input_sha256"] == inputs[record["fixture"]]["input_sha256"])
                for arm in ALL_ARMS:
                    value = record.get("outputs", {}).get(arm, {}).get("wall_ns")
                    check("complete_latency_present", count(value), arm=arm, value=value)
                    if count(value):
                        wall_by_pass[(record["pass"], arm)].append(value)
                for arm in ARMS:
                    row_context = dict(context, arm=arm)
                    local = checker(row_context)
                    before = len(failures)
                    try:
                        row = audit_request(record, arm, local)
                    except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
                        local("request_schema_exception", False, exception=type(exc).__name__,
                              message=str(exc))
                        row = {"pass": record["pass"], "fixture": record["fixture"], "arm": arm,
                               "input_sha256": record.get("input_sha256"),
                               "request_error": record.get("outputs", {}).get(arm, {}).get("error"),
                               "schema_exception": f"{type(exc).__name__}: {exc}"}
                    row["audit_failure_count"] = len(failures)-before
                    rows.append(row)
            except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                checker(context)("record_schema_exception", False,
                                 exception=type(exc).__name__, message=str(exc))
    global_check("complete_registered_census", seen == expected
                 and record_count == len(expected),
                 record_count=record_count, expected_records=len(expected),
                 missing=sorted(expected-seen), unexpected=sorted(seen-expected))
    totals = {}
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        complete_rows = [r for r in arm_rows if "certificate_work" in r]
        counts = ("lower_calls", "upper_calls", "free_witness_passes", "face_witness_passes",
                  "constructed_witnesses")
        totals[arm] = {
            "requests_retained": len(arm_rows), "requests_with_complete_audit": len(complete_rows),
            "requests_with_audit_failures": sum(r["audit_failure_count"] > 0 for r in arm_rows),
            "candidate_solves": sum(r["candidate_solves"] for r in complete_rows),
            "excluded_candidates": sum(len(r["excluded"]) for r in complete_rows),
            "work_calls": {field: sum(r["certificate_work"][field] for r in complete_rows)
                           for field in counts},
            "max_work_calls": {field: max((r["certificate_work"][field] for r in complete_rows),
                                         default=None) for field in counts},
            "recorded_optional_certificate_failures": sum(len(r["certificate_failures"])
                                                          for r in complete_rows),
            "budget_exhausted_requests": sum(r["budget_exhausted"] for r in complete_rows),
            "fallback_requests": sum(r["fallback_to_enumeration"] for r in complete_rows),
            "timing_ns": {key: numeric_summary([r["timing_ns"][key] for r in complete_rows])
                          for key in ("certificate", "native_qp", "search", "backend", "complete",
                                      "search_minus_certificate_and_native",
                                      "backend_minus_search", "complete_minus_backend")},
        }
    per_pass = []
    for p in range(registration["passes"]):
        pass_rows = [r for r in rows if r["pass"] == p and "certificate_work" in r]
        per_pass.append({"pass": p, "work": {arm: {
            "requests": sum(r["arm"] == arm for r in pass_rows),
            "candidate_solves": sum(r["candidate_solves"] for r in pass_rows if r["arm"] == arm),
            "excluded": sum(len(r["excluded"]) for r in pass_rows if r["arm"] == arm),
            "calls": {field: sum(r["certificate_work"][field] for r in pass_rows
                                if r["arm"] == arm) for field in
                      ("lower_calls", "upper_calls", "free_witness_passes", "face_witness_passes")}
        } for arm in ARMS},
            "complete_latency_ms": {arm: numeric_summary([v*1e-6
                for v in wall_by_pass[(p, arm)]]) for arm in ALL_ARMS}})
    return {
        "schema": 1, "posthoc": True, "audit_passed": not failures,
        "scope": "All archived new-mode requests; value-based work, partition, recorded-score "
                 "and nanosecond timer consistency. No model reconstruction, optimizer rerun, "
                 "interval-arithmetic re-proof, or new closed-loop experiment.",
        "provenance": {
            "data": label(data), "raw_file": label(raw), "raw_sha256": digest(raw),
            "registration_sha256": digest(data/"registration.json"),
            "inputs_sha256": digest(data/"inputs.json"), "script": script_name,
            "script_sha256": digest(__file__),
            "script_in_frozen_registration": script_name in registration["sources"],
            "script_in_explicit_source_map": script_name in explicit_source_names,
            "numerical_source_list": list(numerical_files or ()),
        },
        "timing_contract": {
            "unit": "integer nanoseconds",
            "disjoint_search_terms": ["search_trace[0].certificate_ns",
                                      "search_trace[0].native_qp_ns"],
            "outer_search_timer": "policy_component_ns.search",
            "request_timers": ["backend_wall_ns", "wall_ns"],
            "checks": "sum(certificate_components_ns) == certificate_ns; certificate_ns + "
                      "native_qp_ns <= policy_component_ns.search <= backend_wall_ns <= wall_ns",
            "common_cost": "upper_validation_ns is shared candidate work, not PACES-only overhead",
            "not_compared": ["solver_time_s (seconds and narrower scope)",
                             "component_ns (refinement subphases)",
                             "policy_component_cpu_ns/thread_cpu_ns (CPU, not wall time)",
                             "rpc_roundtrip_ns (IPC/serialization outside request timing)"],
        },
        "records": record_count, "audited_new_mode_requests": len(rows),
        "expected_records": len(expected), "checks": dict(sorted(check_counts.items())),
        "failure_counts": dict(sorted(failure_counts.items())), "failures": failures,
        "totals": totals, "per_pass": per_pass, "requests": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True,
                        help="JSON output path; all failure records are retained")
    args = parser.parse_args(argv)
    result = validate(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(json_safe(result), indent=2, sort_keys=True, allow_nan=False)+"\n")
    print(json.dumps({"audit_passed": result["audit_passed"], "records": result["records"],
                      "requests": result["audited_new_mode_requests"],
                      "failures": len(result["failures"]), "out": str(args.out)}, sort_keys=True))
    return 0 if result["audit_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
