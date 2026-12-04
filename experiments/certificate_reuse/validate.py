"""Read-only publication admission for the frozen strict-certificate retest.

This post-processing module is outside the numerical manifest. It never runs a
solver or rewrites an archive. Both baseline and reuse arms undergo the same
recorded-value work/timer audit; no bounds are re-proved by reading JSON.
"""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path

import numpy as np

from . import run
from experiments.numerical_certification import validate_work as work


REQUIRED_REPORT_CHECKS = (
    "complete_census", "inputs_unchanged", "all_new_pairs_bitwise",
    "baseline_decisions_preserved", "baseline_full_paces_identical",
    "baseline_paces_preserved", "exhaustive_intervals_preserved",
    "screening_evidence_preserved", "verified_scores_identical",
    "every_exclusion_checked", "every_queue_replays", "all_returns_converged",
    "cross_pass_outputs_identical", "options_unchanged", "runtime_unchanged",
    "normal_gc", "gc_thresholds_unchanged", "affinity_unchanged",
    "operator_idle_declaration", "single_pinned_cpu",
    "planned_candidate_unchanged", "frozen_inputs_preserved", "sources_unchanged",
)


def _bitwise_value(left, right):
    """Preserve float endpoint bits, including signed zero, in nested evidence."""
    if isinstance(left, dict) and isinstance(right, dict):
        return (left.keys() == right.keys()
                and all(_bitwise_value(left[k], right[k]) for k in left))
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _bitwise_value(a, b) for a, b in zip(left, right))
    if isinstance(left, float) or isinstance(right, float):
        try:
            a, b = np.float64(left), np.float64(right)
            return bool(np.isfinite(a) and np.isfinite(b) and a.tobytes() == b.tobytes())
        except (TypeError, ValueError):
            return False
    return type(left) is type(right) and left == right


def audit(data):
    """Return an admission record without modifying ``data`` or its reports.

    ``passed`` requires every correctness and reporting check. A correctly
    audited smoke archive can pass while ``protocol_complete`` stays false;
    publication must require both flags.
    """
    data = Path(data).resolve()
    checks, failed_checks, failures = Counter(), Counter(), []
    records = {arm: [] for arm in run.ARMS}
    work_totals = {arm: Counter() for arm in run.ARMS}
    observed_hashes = {arm: {} for arm in run.ARMS}
    dependencies, raw_sha, complete, seen = {}, None, False, set()

    def checker(context):
        def check(name, condition, **details):
            checks[name] += 1
            if not condition:
                failed_checks[name] += 1
                failures.append(dict(context, check=name, **details))
        return check

    check = checker({"scope": "archive"})
    try:
        names = ("registration.json", "selection.json", "inputs.json", "setup.json",
                 "closed.json", "candidate_manifest.json", "pairs.jsonl.gz",
                 "summary.json", "timing_rows.json")
        dependencies = {name: run.digest(data/name) for name in names}
        raw_sha = dependencies["pairs.jsonl.gz"]
        reg, selection, inputs, setup, closed, summary, timing_rows = (
            run.read(data/name) for name in
            ("registration.json", "selection.json", "inputs.json", "setup.json",
             "closed.json", "summary.json", "timing_rows.json"))
        manifest = run.check_manifest(data/"candidate_manifest.json", selection)
        frozen = run.frozen_samples()
        check("sources_match_manifest", reg["sources"] == manifest["sources"])
        check("manifest_hash", dependencies["candidate_manifest.json"]
              == reg["candidate_manifest_sha256"])
        check("selection_hash", dependencies["selection.json"] == reg["selection_sha256"])
        check("frozen_registry", reg["baseline_registration_sha256"]
              == run.FROZEN_REGISTRATION_SHA256)
        check("frozen_inputs_hash", reg["frozen_inputs_sha256"]
              == run.digest(run.BASELINE/"inputs.json"))
        check("inputs_hash", dependencies["inputs.json"] == reg["inputs_sha256"])
        check("frozen_inputs_prefix", inputs == frozen[:len(inputs)] and 0 < len(inputs) <= 144)
        check("input_values_hash", all(run.input_hash(s) == s["input_sha256"] for s in inputs))
        check("four_declared_arms", reg["arms"] == list(run.ARMS))
        check("valid_pass_count", type(reg["passes"]) is int and reg["passes"] >= 1)
        declaration = reg.get("resource_declaration", {})
        check("idle_declaration", declaration.get("idle_confirmed") is True
              and declaration.get("exclusive_isolation_verified") is False)
        check("single_cpu", len(reg["affinity"]) == 1)
        check("setup_census", set(setup) == set(closed) == set(run.ARMS))
        for arm in run.ARMS:
            local = checker({"scope": "runtime", "arm": arm})
            for field in ("options", "affinity", "gc_threshold"):
                local(field+"_unchanged", setup[arm][field] == closed[arm][field]
                      == setup[run.ARMS[0]][field])
            local("recorded_affinity", setup[arm]["affinity"] == reg["affinity"])
            local("normal_gc", setup[arm]["gc_enabled"] is True
                  and closed[arm]["gc_enabled"] is True)
            local("runtime_unchanged", run.runtime_identity(setup[arm]["runtime"])
                  == run.runtime_identity(closed[arm]["runtime"])
                  == run.runtime_identity(setup[run.ARMS[0]]["runtime"]))
        expected = {(p, i): list(order) for p, i, order in
                    run.schedule(len(inputs), reg["passes"])}
        row_count = excluded = 0
        with gzip.open(data/"pairs.jsonl.gz", "rt") as stream:
            for line_number, line in enumerate(stream, 1):
                row_count += 1
                context = {"line": line_number}
                local = checker(context)
                try:
                    row = json.loads(line)
                    key = row["pass"], row["fixture"]
                    context.update(pass_index=key[0], fixture=key[1])
                    local("unique_registered_row", key in expected and key not in seen)
                    seen.add(key)
                    local("scheduled_order", row["order"] == expected.get(key))
                    local("row_input_hash", row["input_sha256"] == inputs[key[1]]["input_sha256"])
                    outputs = row["outputs"]
                    local("four_output_arms", set(outputs) == set(run.ARMS))
                    for a, b in (("full", "paces"), ("baseline_full", "full"),
                                 ("baseline_full", "baseline_paces"), ("baseline_paces", "paces")):
                        local("complete_decision_identity", run.compare(outputs[a], outputs[b])["bitwise"],
                              reference=a, candidate=b)
                    for base_arm, new_arm in (("baseline_full", "full"), ("baseline_paces", "paces")):
                        before, after = (outputs[a]["search_trace"][0] for a in (base_arm, new_arm))
                        for field in ("order", "excluded", "bound_evaluations", "certificate_work"):
                            local("evidence_bits_preserved", _bitwise_value(before[field], after[field]),
                                  arm=new_arm, field=field)
                        intervals = lambda t: {str(s["N"]): [s["verified_cost_lower"], s["verified_cost_upper"]]
                                               for s in t["solved"]}
                        local("candidate_interval_bits_preserved", _bitwise_value(intervals(before), intervals(after)),
                              arm=new_arm)
                    for arm in run.ARMS:
                        arm_check = checker(dict(context, arm=arm))
                        plan = outputs[arm]
                        normalized = "paces" if arm.endswith("paces") else "full"
                        prefix = "baseline_" if arm.startswith("baseline_") else ""
                        mapped = dict(row, outputs={"full": outputs[prefix+"full"],
                                                    "paces": outputs[prefix+"paces"]})
                        try:
                            checked = work.audit_request(mapped, normalized, arm_check)
                            for name in ("candidate_solves",):
                                work_totals[arm][name] += checked.get(name, 0)
                            work_totals[arm]["optional_certificate_failures"] += len(checked.get("certificate_failures", []))
                            work_totals[arm]["fallback_requests"] += int(checked.get("fallback_to_enumeration", False))
                            work_totals[arm]["budget_exhausted_requests"] += int(checked.get("budget_exhausted", False))
                        except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
                            arm_check("request_work_schema", False, error=f"{type(exc).__name__}: {exc}")
                        for name in ("wall_ns", "thread_cpu_ns", "certificate_ns", "rpc_roundtrip_ns"):
                            arm_check("timing_nonnegative_integer", work.count(plan.get(name)), field=name)
                        for name in ("gc_collections", "gc_generation_ns", "gc_collected_objects", "gc_uncollectable_objects"):
                            values = plan.get(name)
                            arm_check("gc_record_valid", isinstance(values, list) and len(values) == 3
                                      and all(work.count(v) for v in values), field=name)
                        arm_check("gc_duration_sum", work.count(plan.get("gc_collection_ns"))
                                  and plan["gc_collection_ns"] == sum(plan.get("gc_generation_ns", [])))
                        arm_check("queue_replays", plan.get("independent_queue_check") is True)
                        arm_check("converged_return", "error" not in plan and plan.get("converged") is True)
                        trace = plan["search_trace"][0]
                        if not arm.startswith("baseline_"):
                            reuse = plan.get("certificate_reuse", {})
                            for name in ("model_bindings", "certificate_calls", "binding_cache_hits", "binding_ns"):
                                arm_check("reuse_counter_nonnegative", work.count(reuse.get(name)), field=name)
                            if all(work.count(reuse.get(k)) for k in ("model_bindings", "certificate_calls", "binding_cache_hits", "binding_ns")):
                                arm_check("reuse_calls_partition", reuse["model_bindings"]+reuse["binding_cache_hits"]
                                          <= reuse["certificate_calls"])
                                arm_check("binding_time_is_nested", reuse["binding_ns"] <= plan["certificate_ns"])
                            arm_check("no_cross_request_bound_cache", reuse.get("cross_request_bound_cache") is False)
                        record = {"pass": key[0], "fixture": key[1],
                            "wall_ms": plan["wall_ns"]*1e-6, "cpu_ms": plan["thread_cpu_ns"]*1e-6,
                            "certificate_ms": plan.get("certificate_ns", 0)*1e-6,
                            "proposal_qps": plan.get("proposal_qps", 0), "refinement_qps": plan.get("refinement_qps", 0),
                            "interval_checks": trace.get("certificate_work", {}).get("lower_calls", 0),
                            "upper_checks": trace.get("certificate_work", {}).get("upper_calls", 0),
                            "error": plan.get("error"), "converged": plan.get("converged"),
                            "independent_queue_check": plan.get("independent_queue_check", False),
                            "budget_exhausted": trace.get("certificate_work", {}).get("budget_exhausted", False)}
                        records[arm].append(record)
                        fingerprint = json.dumps({k: plan.get(k) for k in (*run.FIELDS, "T")}, sort_keys=True)
                        observed_hashes[arm].setdefault(key[1], set()).add(fingerprint)
                    excluded += len(outputs["paces"]["search_trace"][0]["excluded"])
                except (KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
                    local("row_schema", False, error=f"{type(exc).__name__}: {exc}")
        check("complete_row_census", seen == set(expected) and row_count == len(expected))
        check("cross_pass_identity", all(len(v) == 1 for arm in observed_hashes.values() for v in arm.values()))
        check("timing_rows_reconstructed", timing_rows == records)
        groups = []
        for p in range(reg["passes"]):
            for arm in run.ARMS:
                rows = [r for r in records[arm] if r["pass"] == p]
                groups.append({"pass": p, "arm": arm, "count": len(rows),
                    **{k: run.quantiles([r[k] for r in rows]) for k in ("wall_ms", "cpu_ms", "certificate_ms")},
                    "proposal_qps": sum(r["proposal_qps"] for r in rows),
                    "interval_checks": sum(r["interval_checks"] for r in rows),
                    "upper_checks": sum(r["upper_checks"] for r in rows),
                    "valid_by_deadline": {str(d): sum(r["error"] is None and r["converged"]
                        and r["independent_queue_check"] and r["wall_ms"] <= d for r in rows) for d in (50, 100)}})
        complete = len(inputs) == 144 and reg["passes"] == 6
        check("summary_census", summary.get("observations") == len(inputs)
              and summary.get("pairs") == row_count and summary.get("protocol_complete") is complete)
        check("summary_raw_hash", summary.get("raw_sha256") == raw_sha)
        check("summary_groups_reconstructed", summary.get("per_pass") == groups)
        check("summary_exclusions_reconstructed", summary.get("excluded_candidates") == excluded)
        deltas = []
        for p in range(reg["passes"]):
            group = {g["arm"]: g for g in groups if g["pass"] == p}
            for reference, candidate in (("baseline_full", "full"), ("baseline_paces", "paces"),
                                         ("full", "paces")):
                before, after = group[reference]["wall_ms"], group[candidate]["wall_ms"]
                if before is not None and after is not None:
                    deltas.append({"pass": p, "reference": reference, "candidate": candidate,
                        "wall_p95_delta_ms": after["p95"]-before["p95"],
                        "wall_p95_delta_percent": 100*(after["p95"]/before["p95"]-1) if before["p95"] > 0 else None,
                        "scope": "same retained inputs in one pass; no confidence interval"})
        check("summary_deltas_reconstructed", summary.get("paired_pass_deltas") == deltas)
        check("summary_admitted", summary.get("verified") is True and all(
            summary.get("checks", {}).get(k) is True for k in REQUIRED_REPORT_CHECKS))
        check("postprocessing_outside_manifest", str(Path(__file__).resolve().relative_to(run.ROOT))
              not in manifest["sources"])
        check("archive_unchanged_during_audit", all(run.digest(data/name) == sha for name, sha in dependencies.items()))
    except (OSError, KeyError, TypeError, ValueError, IndexError, ArithmeticError) as exc:
        check("archive_schema", False, error=f"{type(exc).__name__}: {exc}")
    return work.json_safe({"schema": 1, "passed": not failures, "protocol_complete": complete,
            "scope": "Read-only four-arm recorded-value audit; no solver rerun or interval proof. Smoke archives are not publication evidence.",
            "checks": dict(sorted(checks.items())), "failed_checks": dict(sorted(failed_checks.items())),
            "failures": failures, "raw_sha256": raw_sha,
            "work_totals": {a: dict(v) for a, v in work_totals.items()},
            "provenance": {"data": str(data), "script_sha256": run.digest(__file__),
                           "work_auditor_sha256": run.digest(work.__file__), "archive": dependencies}})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    result = audit(args.data)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"passed": result["passed"], "protocol_complete": result["protocol_complete"],
                      "failures": len(result["failures"])}))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
