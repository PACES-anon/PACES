"""Copy verified dispatch-latency statistics without changing estimators.

No numerical controller, solver, percentile or bootstrap is invoked. The
frozen first-tick helper supplies pure extraction and raw-event accounting.
"""
import argparse
import csv
import json
from pathlib import Path

from experiments.first_tick.engineering import publication_metrics as preceding

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PREVIOUS_CONFIG_PATH = ROOT/"experiments/refinement_latency/data/frozen_config.json"
MODES, PHASES, PASSES = preceding.MODES, preceding.PHASES, preceding.PASSES
EXPECTED_EPISODES = preceding.EXPECTED_EPISODES
COST_FIELDS, COUNT_FIELDS = preceding.COST_FIELDS, preceding.COUNT_FIELDS
digest = preceding.digest
read = preceding.read
one = preceding.one
close = preceding.close
first_fields = preceding.first_fields
copied_contrasts = preceding.copied_contrasts
def measured_groups(report, tails):
    """Copy every displayed cost contrast from its already-verified report row."""
    groups = preceding.measured_groups(report, tails)
    for group in groups:
        group["cost_vs_fixed_by_mode"] = {
            mode: {key: row[key] for key in COST_FIELDS}
            for mode in MODES
            for row in [one(report["relative_cost"], phase=group["phase"],
                            condition="all", budget_ms=group["budget_ms"],
                            mode=mode, comparator="fixed_refined")]}
    return groups

raw_events = preceding.raw_events

def reporting_source_hashes():
    return {
        "report_source_sha256": digest(HERE.parent/"report.py"),
        "inherited_reporting_source_sha256": digest(ROOT/"experiments/first_tick/report.py"),
        "shared_reporting_source_sha256": digest(ROOT/"experiments/fixed_nmpc/report.py"),
    }


def verify_mode_configs(registered):
    """The old arm is the complete frozen refinement-latency controller, not its old arm."""
    configs = registered["mode_configs"]
    if (set(configs) != set(MODES) or configs["previous_paces"] != read(PREVIOUS_CONFIG_PATH) or
            any(configs[mode] != registered["config"] for mode in MODES if mode != "previous_paces")):
        raise ValueError("Per-arm configuration differs from frozen refinement-latency/new implementation")


def verify_comparison_policy(registered, summary):
    """No solver import: validate the declared switch and preserve every gate."""
    setting=registered["config"].get("refinement_qp_warm_start",0)
    if type(setting) is not int or setting != 0:
        raise ValueError("Unknown refinement comparison policy")
    rule=registered["comparison_policy"]
    if (summary["comparison_policy"] != rule or rule["refinement_qp_warm_start"] != setting or
            rule["old_new_bitwise_required"] is not False or
            rule["name"] != "isolated_native_runtime_change"):
        raise ValueError("Saved backend-change policy differs from premeasurement registration")
    expected={"complete_balanced_population","new_full_paces_bitwise","new_source_replay_bitwise",
              "every_arm_cross_pass_identity","all_certificate_checks_pass","original_acceptance_contracts",
              "old_new_identity_when_required","old_new_horizon_preserved","no_kkt_convergence_regression"}
    if (set(summary["verification_gates"]) != expected or
            summary["verified"] != all(summary["verification_gates"].values())):
        raise ValueError("Verification flag differs from the recorded mandatory gates")
    return {"comparison_policy":rule,"verification_gates":summary["verification_gates"],
            "strict_implementation_identity_verified":summary["strict_implementation_identity_verified"],
            "old_new_identity_scope":summary["old_new_identity_scope"],
            "old_backend_unresolved_pairs":summary["old_backend_unresolved_pairs"],
            "backend_change_by_pass":summary["backend_change_by_pass"]}


def read_campaign(data, kind, registration_sha, registered):
    directory = data/kind
    manifest = read(directory/"manifest.json")
    replay = read(directory/"audit/verification.json")
    report = read(directory/"report/all.json")
    if (manifest["kind"] != kind or manifest["episodes"] != EXPECTED_EPISODES[kind] or
            manifest["episodes"] != manifest["expected_episodes"] or report["episodes"] != manifest["episodes"] or
            set(manifest["modes"]) != set(MODES)):
        raise ValueError("Incomplete formal campaign population")
    if not all(manifest[key] for key in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged", "worker_runtimes_unchanged")):
        raise ValueError("Numerical registration drift")
    if (manifest["registration_sha256"] != registration_sha or manifest["config"] != registered["config"] or
            manifest["sources"] != registered["sources"] or manifest["mode_configs"] != registered["mode_configs"] or
            manifest["inputs_sha256"] != registered["inputs_sha256"] or
            manifest["dependency_manifest_sha256"] != registered["dependency_manifest_sha256"] or
            manifest["worker_runtimes"] != registered["worker_runtimes"]):
        raise ValueError("Campaign differs from the premeasurement registration")
    actual_sha = digest(directory/"manifest.json")
    if not replay["verified"] or replay["manifest_sha256"] != actual_sha or report["input_manifest_sha256"] != actual_sha:
        raise ValueError("Formal report requires a matching independent replay")
    if any(report.get(key) != value for key, value in reporting_source_hashes().items()):
        raise ValueError("Reporting source changed; regenerate all formal reports first")
    for shard in manifest["archives"]:
        if digest(directory/shard["file"]) != shard["sha256"]:
            raise ValueError("Raw physical shard changed")
    return manifest, replay, report


def extract(data):
    data = Path(data)
    registered = read(data/"registration.json")
    registration_sha = digest(data/"registration.json")
    verify_mode_configs(registered)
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
    comparison_policy = verify_comparison_policy(registered,audit)
    if (audit_manifest["sources"] != registered["sources"] or audit_manifest["config"] != registered["config"] or
            audit_manifest["campaign_registration_sha256"] != registration_sha or
            audit_manifest["source_manifest_sha256"] != digest(data/"immediate/manifest.json") or
            not audit_manifest["sources_unchanged"] or not audit_manifest["dependencies_unchanged"] or
            not audit_manifest["worker_runtimes_unchanged"] or audit_manifest["worker_runtimes"] != registered["worker_runtimes"] or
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
        "kkt_convergence_comparison":campaigns["measured"][2]["kkt_convergence_comparison"],
        "same_input": {"correctness": {key: audit[key] for key in correctness_keys},
            **comparison_policy,
            "schedule_balance": audit["schedule_balance"], "passes": repeated,
            "previous_paces_regressed_passes": audit["previous_paces_regressed_passes"],
            "previous_paces_repeat_sensitivity": audit["previous_paces_repeat_sensitivity"],
            "first_tick_by_order": audit["first_tick_by_order"],
            "offline_worker_roundtrip":audit["offline_worker_roundtrip"]},
        "provenance": {"registration_sha256": registration_sha, "sources": registered["sources"],
            "dependency_manifest_sha256": registered["dependency_manifest_sha256"],
            "worker_runtimes":registered["worker_runtimes"],
            "extractor_source_sha256": digest(__file__),
            "inherited_extractor_source_sha256": digest(preceding.__file__),
            "previous_config_sha256": digest(PREVIOUS_CONFIG_PATH),
            "previous_config_source": str(PREVIOUS_CONFIG_PATH.relative_to(ROOT)),
            "mode_configs": registered["mode_configs"], **reporting_source_hashes(),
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
