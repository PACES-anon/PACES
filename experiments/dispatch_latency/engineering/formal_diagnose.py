"""Read-only dispatch diagnosis across isolated GENERIC/AVX runtimes.

Reuse the frozen offline clock/tick/cost accounting. Cross-runtime numerical
differences are retained; equal installation schedules do not imply identical
control outputs when HPIPM's arithmetic target changes. New Full/PACES and
source replay must remain bitwise identical. No solver or plant is imported.
"""
import argparse
from array import array
from collections import Counter
import json
from pathlib import Path

from experiments.first_tick.engineering import formal_diagnose as first

previous = first.previous
HERE = Path(__file__).resolve().parent
MODES, CLASSES = first.MODES, first.CLASSES
measured = first.measured
digest = first.digest


def row_identity(row):
    """Require new-runtime identity; report old-runtime differences as data."""
    comparisons = {name: row[name].get("bitwise") for name in
        ("comparison", "old_backend_regression", "source_replay")}
    items = {mode: first.compact(row[mode], {}) for mode in MODES}
    full_paces = items["full"]["identity_sha256"] == items["paces"]["identity_sha256"]
    new_fallback = (items["full"]["fallback"]["signature_sha256"] ==
                    items["paces"]["fallback"]["signature_sha256"])
    if comparisons["comparison"] is not True or comparisons["source_replay"] is not True:
        raise ValueError("New-runtime Full/PACES and source replay must be bitwise identical")
    if not full_paces or not new_fallback:
        raise ValueError("Independent new-runtime Full/PACES complete-output hash differs")
    return {"reported_bitwise": comparisons,
        "new_full_paces_identity_hash_match": full_paces,
        "new_full_paces_fallback_hash_match": new_fallback,
        "old_new_identity_hash_match": items["previous_paces"]["identity_sha256"] == items["paces"]["identity_sha256"],
        "old_new_fallback_hash_match": items["previous_paces"]["fallback"]["signature_sha256"] == items["paces"]["fallback"]["signature_sha256"],
        "identity_hashes": {mode: item["identity_sha256"] for mode, item in items.items()},
        "fallback_hashes": {mode: item["fallback"]["signature_sha256"] for mode, item in items.items()},
        "backend_change": row.get("backend_change")}


def same_input(source):
    # The inherited calculation keeps all requests, marginal-P95 support
    # records and their same-input/same-pass peers, plus paired components.
    result = first.same_input(source)
    manifest = first.read(source/"manifest.json")
    identities = []
    for row in first.stream(source/manifest["archive"]):
        labels = {key: row["sample"][key] for key in
                  ("case_id", "start_id", "condition", "cycle", "input_sha256")}
        identities.append(labels | {"order": row["timing_order"]} | row_identity(row))
    counts = {name: sum(r[name] for r in identities) for name in
        ("new_full_paces_identity_hash_match", "new_full_paces_fallback_hash_match",
         "old_new_identity_hash_match", "old_new_fallback_hash_match")}
    result.update({"runtime_comparison_scope":
        "Full/PACES/source replay share AVX and must be bitwise; GENERIC-versus-AVX hashes may differ and are counted without tolerance substitution",
        "runtime_identity_counts": {"pairs": len(identities), **counts,
            "reported_bitwise": {name: dict(Counter(str(r["reported_bitwise"][name]) for r in identities))
                for name in ("comparison", "old_backend_regression", "source_replay")}},
        "runtime_identity_pairs": identities})
    return result


def paired_cost(records, *, expected_pairs=192):
    """Retain observed cost differences without attributing them to timing."""
    index = {(r["phase"], r["budget_ms"], r["case_id"], r["mode"]): r for r in records}
    if len(index) != len(records):
        raise ValueError("Duplicate cost-accounting episode")
    pairs = []
    for new in records:
        if new["mode"] != "paces":
            continue
        old = index[(new["phase"], new["budget_ms"], new["case_id"], "previous_paces")]
        if new["initial_state_sha256"] != old["initial_state_sha256"]:
            raise ValueError("Paired delayed episodes do not share their original state")
        n = max(len(new["delay_ticks"]), len(old["delay_ticks"]))
        a = new["delay_ticks"]+[None]*(n-len(new["delay_ticks"]))
        b = old["delay_ticks"]+[None]*(n-len(old["delay_ticks"]))
        changed = [cycle for cycle in range(n) if a[cycle] != b[cycle]]
        category = "same_schedule" if not changed else "only_first_different" if changed == [0] else "later_difference"
        complete = new["completed"] and old["completed"]
        trajectory_bits = (new["trajectory_sha256_kind"] == old["trajectory_sha256_kind"] == "float64_bytes" and
                           new["trajectory_sha256"] == old["trajectory_sha256"])
        motor_bits = (new["applied_motors_sha256_kind"] == old["applied_motors_sha256_kind"] == "float64_bytes" and
                      new["applied_motors_sha256"] == old["applied_motors_sha256"])
        cost_bits = array("d", [new["observed_cost"]]).tobytes() == array("d", [old["observed_cost"]]).tobytes()
        if complete and (len(new["window_cost"]) != 20 or len(old["window_cost"]) != 20):
            raise ValueError("A complete episode does not contain all 20 cost windows")
        labels = {key: new[key] for key in ("phase", "budget_ms", "case_id", "start_id", "condition")}
        pairs.append(labels | {"class": category, "completed_new_old": [new["completed"], old["completed"]],
            "complete_cost_pair": complete,
            "same_schedule_complete_outputs_bitwise": trajectory_bits and motor_bits and cost_bits,
            "trajectory_bitwise": trajectory_bits, "applied_motors_bitwise": motor_bits, "cost_bitwise": cost_bits,
            "changed_actual_install_cycles": changed,
            "new_delay_ticks": new["delay_ticks"], "old_delay_ticks": old["delay_ticks"],
            "new_trajectory_sha256": new["trajectory_sha256"], "old_trajectory_sha256": old["trajectory_sha256"],
            "new_motors_sha256": new["applied_motors_sha256"], "old_motors_sha256": old["applied_motors_sha256"],
            "new_observed_cost": new["observed_cost"], "old_observed_cost": old["observed_cost"],
            "full_duration_cost_delta": new["observed_cost"]-old["observed_cost"] if complete else None,
            "window_cost_delta": [a-b for a,b in zip(new["window_cost"], old["window_cost"])] if complete else None,
            "terminal_cost_delta": new["terminal_cost"]-old["terminal_cost"] if complete else None,
            "category_window_delta": {key: [a-b for a,b in zip(new["category_windows"][key], old["category_windows"][key])]
                for key in new["category_windows"]} if complete else None})
    if len(pairs) != expected_pairs:
        raise ValueError(f"Expected every one of the {expected_pairs} delayed new/old episode pairs")
    summaries = []
    for phase in ("primary", "reverse"):
        for budget in (50, 100):
            population = [r for r in pairs if (r["phase"], r["budget_ms"]) == (phase, budget)]
            groups = []
            for category in CLASSES:
                rows = [r for r in population if r["class"] == category]
                good = [r for r in rows if r["complete_cost_pair"]]
                groups.append({"class": category, "pairs": len(rows), "complete_cost_pairs": len(good),
                    "censored_cost_pairs": len(rows)-len(good),
                    "identical_complete_outputs": sum(r["same_schedule_complete_outputs_bitwise"] for r in good),
                    "identical_trajectory_hashes": sum(r["trajectory_bitwise"] for r in good),
                    "identical_motor_hashes": sum(r["applied_motors_bitwise"] for r in good),
                    "identical_cost_bits": sum(r["cost_bitwise"] for r in good),
                    "cost_delta_sum": sum(r["full_duration_cost_delta"] for r in good),
                    "cost_delta": previous.statistics(r["full_duration_cost_delta"] for r in good),
                    "maximum_absolute_cost_delta": max((abs(r["full_duration_cost_delta"]) for r in good), default=None),
                    "window_cost_delta_sum": [sum(r["window_cost_delta"][cycle] for r in good) for cycle in range(20)],
                    "terminal_cost_delta_sum": sum(r["terminal_cost_delta"] for r in good)})
            good = [r for r in population if r["complete_cost_pair"]]
            old_cost = sum(r["old_observed_cost"] for r in good)
            new_cost = sum(r["new_observed_cost"] for r in good)
            summaries.append({"phase": phase, "budget_ms": budget, "pairs": len(population),
                "complete_cost_pairs": len(good), "new_cost_sum": new_cost, "old_cost_sum": old_cost,
                "cost_delta_sum": new_cost-old_cost,
                "cost_change_percent": 100*(new_cost/old_cost-1) if old_cost else None, "classes": groups})
    return {"pairs": pairs, "groups": summaries, "complete_pairs": sum(r["complete_cost_pair"] for r in pairs),
        "censored_pairs": sum(not r["complete_cost_pair"] for r in pairs),
        "classification": "Actual installed queues only; scheduled-but-uninstalled plans never become installation events",
        "scope": "Observed replanned closed-loop accounting across GENERIC/AVX; schedule and arithmetic may both differ. Same-schedule deltas remain numerical/backend differences, not evidence of latency-induced execution cost. No causal intervention or fixed-queue counterfactual."}


def text(result):
    # Preserve all inherited tail tables, all recorded GC events, and the
    # individual P95-support explanations, changing only the runtime claims.
    rendered = first.text(result)
    replacements = {
        "# First-tick formal diagnosis": "# Dispatch-latency formal diagnosis",
        "Same complete installation schedules are required to reproduce all state/motor float64 bytes and the final cost bits exactly.":
            "GENERIC and AVX can produce different float64 outputs under the same complete installation schedule. Those hashes and full-duration cost deltas remain visible; they are not attributed to execution delay.",
        "python -m experiments.first_tick.engineering.formal_diagnose --data experiments/first_tick/data":
            "python -m experiments.dispatch_latency.engineering.formal_diagnose --data experiments/dispatch_latency/data"}
    for old, new in replacements.items():
        if rendered.count(old) != 1:
            raise ValueError("Inherited engineering report text changed; review its runtime assumptions")
        rendered = rendered.replace(old, new)
    counts = result["same_input"]["runtime_identity_counts"]
    paragraph = (f"Across {counts['pairs']} identical-input pairs, new Full/PACES complete identity hashes match in "
        f"{counts['new_full_paces_identity_hash_match']} cases and fallback hashes in {counts['new_full_paces_fallback_hash_match']}. "
        f"Old/new identity hashes match in {counts['old_new_identity_hash_match']} cases; old/new fallback hashes match in "
        f"{counts['old_new_fallback_hash_match']}. Cross-runtime false hashes are reported differences, not failures of the new Full/PACES identity contract. "
        "The JSON retains each comparison's complete-vector numerical error metadata, hash result, identifier and timing pass.\n\n")
    rendered = rendered.replace("## All-request and first-request tails", paragraph+"## All-request and first-request tails", 1)
    lines = ["## Equal-schedule cross-runtime numerical differences", "",
        "Equal actual installation times do not isolate arithmetic effects: different controls may cause later replanning to diverge. All complete same-schedule pairs and their differences are retained; small nonzero values below are not rounded to zero.", "",
        "| Order | Budget | Complete pairs | Identical trajectories | Identical motors | Identical cost bits | Cost delta sum | Maximum absolute cost delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for group in result["installation_cost"]["groups"]:
        row = next(r for r in group["classes"] if r["class"] == "same_schedule")
        maximum = row["maximum_absolute_cost_delta"]
        lines.append(f"| {group['phase']} | {group['budget_ms']} | {row['complete_cost_pairs']} | "
            f"{row['identical_trajectory_hashes']} | {row['identical_motor_hashes']} | {row['identical_cost_bits']} | "
            f"{row['cost_delta_sum']:.12g} | {format(maximum, '.12g') if maximum is not None else '—'} |")
    return rendered.replace("## All recorded GC events", "\n".join(lines)+"\n\n## All recorded GC events", 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=HERE.parent/"data")
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    same = same_input(args.data/"same_input")
    actual, records = measured(args.data/"measured")
    result = {"scope": __doc__, "script_sha256": digest(__file__),
        "reused_first_tick_helper_sha256": digest(first.__file__),
        "reused_execution_tail_helper_sha256": digest(previous.__file__),
        "registration_sha256": digest(args.data/"registration.json"),
        "same_input": same, "measured": actual, "installation_cost": paired_cost(records)}
    del records
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"formal_diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    (args.output/"formal_diagnosis.md").write_text(text(result))
    print(json.dumps({"same_input_pairs": same["pairs"], "runtime_identity_counts": same["runtime_identity_counts"],
        "same_input_p95_regressions": [r["order"] for r in same["previous_paces_p95_regressions"]],
        "measured_episodes": actual["episodes"], "paired_cost_episodes": len(result["installation_cost"]["pairs"])}, indent=2))


if __name__ == "__main__":
    main()
