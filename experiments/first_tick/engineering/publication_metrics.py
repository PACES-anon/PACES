"""Copy verified first-tick publication statistics without changing estimators.

No solver imports, percentile calculation or bootstrap is performed. Reported
quantiles and intervals are copied from the formal reports; raw shards are read
only to identify complete-timer/GC events and their actual installation ticks.
"""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODES = ("fixed_refined", "previous_paces", "full", "paces")
PHASES = ("primary", "reverse")
PASSES = ("primary_1", "reverse_1", "primary_2", "reverse_2", "primary_3", "reverse_3")
EXPECTED_EPISODES = {"confirmation": 256, "immediate": 192, "measured": 768}
COST_FIELDS = ("paired_complete_cost_cases", "paired_complete_cost_starts", "incomplete_cost_exclusions",
    "paired_complete_left_cost_sum", "paired_complete_right_cost_sum", "paired_sum_cost_change_percent",
    "paired_sum_cost_change_percent_low", "paired_sum_cost_change_percent_high",
    "cost_bootstrap_valid_draws", "cost_bootstrap_empty_draws")
COUNT_FIELDS = ("episodes", "scheduled", "observed_releases", "submitted", "valid", "on_time", "late", "busy",
    "invalid", "success", "completed", "ground", "exit", "installed", "raw_requests", "material_raw_requests",
    "raw_samples", "material_raw_samples", "applied_samples", "raw_sample_count_unknown_requests",
    "failed_refinement_attempts", "failed_refinement_raw_unknown_attempts",
    "failed_refinement_raw_violating_samples", "failed_refinement_material_raw_violating_samples",
    "gc_known_requests", "gc_collection_count", "requests_with_gc", "native_kkt_converged_requests")


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def one(rows, **wanted):
    found = [row for row in rows if all(row.get(key) == value for key, value in wanted.items())]
    if len(found) != 1:
        raise ValueError("Expected exactly one recorded statistic: "+str(wanted))
    return found[0]


def close(left, right):
    if left is None or right is None:
        return left is right
    return math.isclose(left, right, rel_tol=1e-12, abs_tol=1e-12)


def first_fields(first):
    actual = first["first_install_delay_ticks"]
    if sum(actual.values()) != first["first_installed_requests"]:
        raise ValueError("Actual first-installation histogram disagrees with recorded count")
    count = actual.get("1", 0)
    denominator = first["first_requests"]
    return {key: value for key, value in first.items() if key.startswith("first_")} | {
        "actual_first_tick1_count": count, "actual_first_tick1_denominator": denominator,
        "actual_first_tick1_percent": 100*count/denominator if denominator else None,
        "actual_first_tick1_scope": "Installed at tick 1, divided by all scheduled cycle-0 requests; uninstalled or missing requests are not dropped"}


def copied_contrasts(report, phase, budget):
    result = {}
    for comparator in ("previous_paces", "fixed_refined", "full"):
        pair = one(report["paired"], phase=phase, condition="all", budget_ms=budget, comparator=comparator)
        cost = (one(report["relative_cost"], phase=phase, condition="all", budget_ms=budget,
                    mode="paces", comparator="fixed_refined") if comparator == "fixed_refined" else pair)
        result[comparator] = {
            "latency_source": "measured/report/all.json:paired", "cost_source":
                "measured/report/all.json:relative_cost" if comparator == "fixed_refined" else "measured/report/all.json:paired",
            "paces_p95_ms": pair["paces_p95_ms"], "comparator_p95_ms": pair["comparator_p95_ms"],
            "paces_p95_change_percent": pair["paces_p95_change_percent"],
            "paces_minus_p95_ms": pair["paces_minus_p95_ms"],
            "paces_minus_p95_ms_low": pair["paces_minus_p95_ms_low"],
            "paces_minus_p95_ms_high": pair["paces_minus_p95_ms_high"],
            "bootstrap_draws": pair["bootstrap_draws"],
            "executed_cost": {key: cost[key] for key in COST_FIELDS}}
    return result


def measured_groups(report, tails):
    output = []
    for phase in PHASES:
        for budget in (50, 100):
            contrasts = copied_contrasts(report, phase, budget)
            methods = {}
            for mode in MODES:
                first = one(report["first_request_stats"], phase=phase, condition="all", budget_ms=budget, mode=mode)
                tail = one(tails, pass_name=phase, budget_ms=budget, mode=mode)
                parts = [one(report["grouped"], phase=phase, condition=condition, budget_ms=budget, mode=mode)
                         for condition in ("nominal", "gust")]
                counts = {key: sum(part[key] for part in parts) for key in COUNT_FIELDS}
                p95 = contrasts["previous_paces"]["paces_p95_ms"] if mode == "paces" else contrasts[mode]["comparator_p95_ms"]
                if not close(p95, tail["wall_ms_p95"]):
                    raise ValueError("P95 in paired JSON and exported all-condition tail CSV differs")
                if counts["episodes"] != first["first_requests"] or counts["submitted"] != tail["requests"]:
                    raise ValueError("First/all request populations differ across formal reports")
                methods[mode] = {**counts, **first_fields(first),
                    **{name: value for name, value in tail.items() if name.startswith("wall_ms_") or name.startswith("requests_above_")},
                    "success_percent": 100*counts["success"]/counts["episodes"],
                    "effective_delivery_percent": 100*counts["on_time"]/counts["scheduled"],
                    "latency_source": "measured/report/closed_loop_tail_distribution.csv; P95 cross-checked with paired JSON",
                    "first_source": "measured/report/all.json:first_request_stats"}
            output.append({"phase": phase, "budget_ms": budget, "methods": methods, "contrasts": contrasts})
    return output


def raw_events(directory, manifest):
    """Identify actual archived events; do not recalculate distribution statistics."""
    output = {mode: {"episodes": 0, "submitted_requests": 0, "gc_known_requests": 0,
                     "gc_collections_by_generation": [0, 0, 0], "gc_total_ns": 0,
                     "max_wall_event": None, "max_first_wall_event": None, "max_gc_event": None} for mode in MODES}
    for shard in manifest["archives"]:
        with gzip.open(Path(directory)/shard["file"], "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                group = output[episode["mode"]]; group["episodes"] += 1
                installed = {event["cycle"]: event["tick"] for event in episode["installed"]}
                for plan in episode["plans"]:
                    if plan["delivery_status"] == "busy": continue
                    group["submitted_requests"] += 1
                    event = {key: episode[key] for key in ("cohort", "phase", "budget_ms", "mode", "case_id", "start_id", "condition")}
                    event.update({key: plan.get(key) for key in ("cycle", "release_tick", "delivery_status", "error", "wall_ns",
                        "thread_cpu_ns", "wall_minus_thread_cpu_ns", "gc_collection_ns", "gc_collections", "gc_generation_ns",
                        "voluntary_context_switches", "involuntary_context_switches", "scheduled_install_tick")})
                    event["actual_install_tick"] = installed.get(plan["cycle"])
                    event["actual_install_delay_ticks"] = (installed[plan["cycle"]]-plan["release_tick"]
                        if plan["cycle"] in installed else None)
                    if not isinstance(event["wall_ns"], int) or event["wall_ns"] < 0:
                        raise ValueError("Raw submitted request lacks complete wall timing")
                    for key, eligible in (("max_wall_event", True), ("max_first_wall_event", plan["cycle"] == 0)):
                        if eligible and (group[key] is None or event["wall_ns"] > group[key]["wall_ns"]):
                            group[key] = event
                    if event["gc_collection_ns"] is not None and event["gc_collections"] is not None:
                        group["gc_known_requests"] += 1
                        group["gc_total_ns"] += event["gc_collection_ns"]
                        group["gc_collections_by_generation"] = [a+b for a, b in zip(group["gc_collections_by_generation"], event["gc_collections"], strict=True)]
                        if event["gc_collection_ns"] > 0 and (group["max_gc_event"] is None or event["gc_collection_ns"] > group["max_gc_event"]["gc_collection_ns"]):
                            group["max_gc_event"] = event
    if sum(group["episodes"] for group in output.values()) != manifest["episodes"]:
        raise ValueError("Raw event population differs from the complete manifest")
    return output


def read_campaign(data, kind, registration_sha, registered):
    directory = data/kind
    manifest = read(directory/"manifest.json")
    replay = read(directory/"audit/verification.json")
    report = read(directory/"report/all.json")
    if (manifest["kind"] != kind or manifest["episodes"] != EXPECTED_EPISODES[kind] or
            manifest["episodes"] != manifest["expected_episodes"] or report["episodes"] != manifest["episodes"] or
            set(manifest["modes"]) != set(MODES)):
        raise ValueError("Incomplete formal campaign population")
    if not all(manifest[key] for key in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Numerical registration drift")
    if (manifest["registration_sha256"] != registration_sha or manifest["config"] != registered["config"] or
            manifest["sources"] != registered["sources"] or manifest["inputs_sha256"] != registered["inputs_sha256"] or
            manifest["dependency_manifest_sha256"] != registered["dependency_manifest_sha256"]):
        raise ValueError("Campaign differs from the premeasurement registration")
    actual_sha = digest(directory/"manifest.json")
    if not replay["verified"] or replay["manifest_sha256"] != actual_sha or report["input_manifest_sha256"] != actual_sha:
        raise ValueError("Formal report requires a matching independent replay")
    if (report["report_source_sha256"] != digest(HERE.parent/"report.py") or
            report["shared_reporting_source_sha256"] != digest(ROOT/"experiments/fixed_nmpc/report.py")):
        raise ValueError("Reporting source changed; regenerate all formal reports first")
    for shard in manifest["archives"]:
        if digest(directory/shard["file"]) != shard["sha256"]:
            raise ValueError("Raw physical shard changed")
    return manifest, replay, report


def extract(data):
    data = Path(data)
    registered = read(data/"registration.json")
    registration_sha = digest(data/"registration.json")
    if registered["selection_performed"] is not False or registered["expected_episodes"] != 1216:
        raise ValueError("Only the registered single-implementation study can be summarized")
    if digest(data/"frozen_config.json") != registered["config_sha256"]:
        raise ValueError("Frozen configuration file changed")
    for path, expected in registered["sources"].items():
        if digest(ROOT/path) != expected: raise ValueError("Frozen numerical source changed: "+path)
    campaigns = {kind: read_campaign(data, kind, registration_sha, registered) for kind in EXPECTED_EPISODES}
    confirmation = read(data/"confirmation/confirmation.json")
    if (confirmation["registration_sha256"] != registration_sha or confirmation["selection_performed"] is not False or
            confirmation["selection_changed"] is not False or confirmation["sources"] != registered["sources"] or
            confirmation["manifest_sha256"] != digest(data/"confirmation/manifest.json")):
        raise ValueError("Confirmation evidence changed")
    audit_manifest = read(data/"same_input/manifest.json")
    audit = read(data/"same_input/summary.json")
    if (audit_manifest["sources"] != registered["sources"] or audit_manifest["config"] != registered["config"] or
            audit_manifest["campaign_registration_sha256"] != registration_sha or
            audit_manifest["source_manifest_sha256"] != digest(data/"immediate/manifest.json") or
            not audit_manifest["sources_unchanged"] or not audit_manifest["dependencies_unchanged"] or
            digest(data/"same_input"/audit_manifest["archive"]) != audit_manifest["archive_sha256"] or
            digest(data/"same_input/registration.json") != audit_manifest["registration_sha256"]):
        raise ValueError("Same-input audit provenance changed")
    for kind in ("immediate", "measured"):
        proof = campaigns[kind][2]["identity_audit"]
        if proof["summary"] != audit or proof["manifest_sha256"] != digest(data/"same_input/manifest.json"):
            raise ValueError("Reported identity evidence differs from the complete saved audit")
    tail_rows = []
    with (data/"measured/report/closed_loop_tail_distribution.csv").open() as stream:
        for row in csv.DictReader(stream):
            tail_rows.append({"pass_name": row["pass"], "mode": row["mode"], "budget_ms": int(row["budget_ms"]),
                **{key: float(value) if value else None for key, value in row.items() if key.startswith("wall_ms_")},
                **{key: int(row[key]) for key in ("requests", "requests_above_50_ms", "requests_above_100_ms")}})
    groups = measured_groups(campaigns["measured"][2], tail_rows)
    repeated = []
    for phase in PASSES:
        old = one(audit["previous_paces_repeat_sensitivity"]["per_pass"], **{"pass": phase, "component": "wall_ns"})
        full = one(audit["repeat_sensitivity"]["per_pass"], **{"pass": phase, "component": "wall_ns"})
        repeated.append({"pass": phase, "previous_paces_comparison": old, "full_comparison": full,
                         "methods": {mode: one(audit["timing_by_order"], order=phase, mode=mode)
                                     for mode in ("full", "previous_paces", "paces")}})
    events = {kind: raw_events(data/kind, item[0]) for kind, item in campaigns.items()}
    for kind, item in campaigns.items():
        for mode in MODES:
            expected = sum(row["submitted"] for row in item[2]["grouped"] if row["mode"] == mode)
            if events[kind][mode]["submitted_requests"] != expected:
                raise ValueError("Raw events differ from report request population")
    correctness_keys = ("verified", "expected_pairs", "pairs", "timed_requests", "archived_observations",
        "unique_input_hashes", "unique_starts", "conclusive", "unresolved", "matches", "bitwise_matches",
        "source_replay_matches", "source_replay_bitwise_matches", "old_backend_regression_matches",
        "old_backend_regression_bitwise_matches", "cross_order_hash_matches", "excluded_candidate_checks",
        "excluded_candidate_failures", "maximum_positive_bound_excess", "missing_cycles")
    return {"schema": 1, "statistical_policy": "Copy formal estimates and intervals exactly; no new percentile, resampling, filtering or selection",
        "timing_scope": "Shared soar workstation, one numerical thread on recorded core; affinity is not evidence of exclusivity",
        "physical_campaigns": {kind: {"episodes": item[0]["episodes"], "requests": item[1]["requests"],
            "replay": item[1], "events_by_mode": events[kind]} for kind, item in campaigns.items()},
        "physical_episode_total": sum(item[0]["episodes"] for item in campaigns.values()),
        "physical_submitted_requests": sum(item[1]["requests"] for item in campaigns.values()),
        "measured_groups": groups, "confirmation": confirmation,
        "same_input": {"correctness": {key: audit[key] for key in correctness_keys},
            "schedule_balance": audit["schedule_balance"], "passes": repeated,
            "previous_paces_regressed_passes": audit["previous_paces_regressed_passes"],
            "previous_paces_repeat_sensitivity": audit["previous_paces_repeat_sensitivity"],
            "first_tick_by_order": audit["first_tick_by_order"]},
        "provenance": {"registration_sha256": registration_sha, "sources": registered["sources"],
            "dependency_manifest_sha256": registered["dependency_manifest_sha256"],
            "extractor_source_sha256": digest(__file__), "report_source_sha256": digest(HERE.parent/"report.py"),
            "files": {str(path.relative_to(data)): digest(path) for path in [data/"frozen_config.json",
                data/"confirmation/confirmation.json", data/"same_input/manifest.json", data/"same_input/summary.json",
                data/"same_input/registration.json", data/"measured/report/closed_loop_tail_distribution.csv"]+
                [data/kind/name for kind in EXPECTED_EPISODES for name in ("manifest.json", "audit/verification.json", "report/all.json")]}}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = extract(args.data)
    out = args.out or args.data/"publication_metrics.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    print(json.dumps({"episodes": result["physical_episode_total"], "requests": result["physical_submitted_requests"],
        "same_input_pairs": result["same_input"]["correctness"]["pairs"],
        "regressed_passes": result["same_input"]["previous_paces_regressed_passes"]}, indent=2))
