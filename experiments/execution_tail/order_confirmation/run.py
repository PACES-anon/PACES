"""Independent cycle-balanced ordering confirmation; never replaces the main audit.

This nested package is outside the frozen 117-source study. It reads only the
immediate campaign, not the main same-input timings or confirmation outcomes.
"""
import argparse
import gzip
import itertools
import json
import os
import platform
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.execution_tail import audit as base
from experiments.execution_tail import controller, design, run as campaign

HERE = Path(__file__).resolve().parent
MODES = ("full", "paces", "previous_paces")
PERMUTATIONS = tuple(itertools.permutations(MODES))
PASSES = ("primary_1", "reverse_1", "primary_2", "reverse_2", "primary_3", "reverse_3")
RULE = {
    "role": "Independent ordering confirmation; retains the original four-pass main result and cannot reselect a configuration",
    "source": "Only the frozen immediate primary retained PACES fixture; never main same-input timings",
    "cycles": list(base.CYCLES), "passes": list(PASSES),
    "fixture_index": "Sorted (case_id, cycle) in the complete 48-case by 3-cycle registry, including missing slots",
    "arm_permutation": "itertools.permutations((full,paces,previous_paces))[(fixture_index//3 + fixture_index%3 + pass_index)%6]",
    "sample_order": "Ascending fixture order for even pass_index; descending for odd pass_index; arm permutation is not additionally reversed",
    "balance": "Each pass/cycle has each of six permutations eight times; each archived observation traverses all six permutations once",
    "missing": "Keep missing physical-exit cycles unresolved; never substitute another cycle or renumber remaining fixtures",
    "timer": base.TIMING_RULE["timer"], "outside_timer": base.TIMING_RULE["outside_timer"],
    "telemetry": base.TIMING_RULE["telemetry"],
    "summary": "All six passes separately; P50/P95/P99/max, first-cycle >5ms, >50/>100ms, CPU/GC/components, bitwise and exclusion checks",
    "bootstrap": "Frozen start-cluster helper, 1000 draws; explicit single-pass alias uses the same primary_1 resampling indices for all six passes",
}


def sources():
    original = campaign.sources()
    if len(original) != 117:
        raise ValueError("The frozen main-study 117-source registry changed")
    root = HERE.parents[2]
    additions = {str(path.relative_to(root)): campaign.digest(path)
                 for path in (HERE/"run.py", HERE/"protocol.md")}
    return original | additions


def fixture_registry(samples, missing):
    keys = [(item["case_id"], item["cycle"]) for item in samples+missing]
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate or overlapping observed/missing fixture")
    ordered = sorted(keys)
    cases = sorted({case for case, _ in ordered})
    if len(cases) != 48 or ordered != [(case, cycle) for case in cases for cycle in base.CYCLES]:
        raise ValueError("Confirmation requires all 48 cases and all three registered cycle slots")
    if [(s["case_id"], s["cycle"]) for s in samples] != sorted((s["case_id"], s["cycle"]) for s in samples):
        raise ValueError("Source fixture observations are not canonical")
    return [list(key) for key in ordered]


def collect(data):
    samples, original = base.collect(data)
    registry = fixture_registry(samples, original["missing"])
    provenance = {key: value for key, value in original.items() if key not in ("timing_rule", "sources")}
    provenance.update(main_sources=original["sources"], sources=sources(), timing_rule=RULE,
                      fixture_registry=registry, fixture_registry_sha256=base.value_hash(registry),
                      expected_observations=144, expected_pairs=864, expected_timed_requests=2592)
    return samples, provenance


def solver_order(fixture_index, pass_index):
    if not isinstance(fixture_index, int) or not 0 <= fixture_index < 144:
        raise ValueError("Unknown complete fixture index")
    if not isinstance(pass_index, int) or not 0 <= pass_index < len(PASSES):
        raise ValueError("Unknown registered confirmation pass")
    return PERMUTATIONS[(fixture_index//3 + fixture_index%3 + pass_index) % 6]


def ordered_samples(samples, registry):
    indices = {tuple(key): index for index, key in enumerate(registry)}
    if len(indices) != len(registry):
        raise ValueError("Duplicate fixture registry entry")
    tasks = []
    for pass_index, phase in enumerate(PASSES):
        for sample in (samples if pass_index % 2 == 0 else reversed(samples)):
            index = indices[(sample["case_id"], sample["cycle"])]
            tasks.append((phase, pass_index, index, sample))
    return tasks


def timing_summaries(rows):
    """Reuse the frozen pure helper through an explicit per-pass data view.

    No module global or solver state is changed. The helper's original phase
    name is restored to the confirmation phase in every emitted statistic.
    """
    timing, sensitivity = [], []
    alias = base.ORDERS[0]
    for phase in PASSES:
        view = [row | {"timing_order": alias} for row in rows if row["timing_order"] == phase]
        timing.extend(group | {"order": phase} for group in base.timing_summary(view) if group["order"] == alias)
        sensitivity.extend(item | {"pass": phase} for item in base.repeat_sensitivity(view)["per_pass"])
    walls = [row for row in sensitivity if row["component"] == "wall_ns"]
    return timing, {
        "per_pass": sensitivity, "passes": len(walls),
        "wall_p95_improves_every_pass": len(walls) == 6 and all(row["paces_minus_full_p95_ms"] < 0 for row in walls),
        "wall_p95_delta_ci_below_zero_every_pass": len(walls) == 6 and all(row["paired_start_cluster_delta_high_ms"] < 0 for row in walls),
        "population": "Six repeated measurements of the same archived observations; no additional independent starts",
        "interval_scope": "Input start-cluster variation within each pass, not machine-scheduling uncertainty",
        "bootstrap_alias": "Explicit primary_1 alias for frozen pure helper; identical resampling indices in every pass",
    }


def schedule_checks(rows, provenance):
    counts = []
    for phase in PASSES:
        for cycle in base.CYCLES:
            observed = Counter(tuple(row["solver_execution_order"]) for row in rows
                               if row["timing_order"] == phase and row["sample"]["cycle"] == cycle)
            counts.append({"pass": phase, "cycle": cycle,
                           "permutations": [{"order": list(order), "count": observed[order]} for order in PERMUTATIONS],
                           "balanced": all(observed[order] == 8 for order in PERMUTATIONS) and sum(observed.values()) == 48})
    by_observation, by_hash = {}, {}
    for row in rows:
        key = (row["sample"]["case_id"], row["sample"]["cycle"])
        by_observation.setdefault(key, []).append(row)
        by_hash.setdefault(row["sample"]["input_sha256"], []).append(row)
    observations = []
    for key, group in sorted(by_observation.items()):
        phase_counts = Counter(row["timing_order"] for row in group)
        order_counts = Counter(tuple(row["solver_execution_order"]) for row in group)
        observations.append({"case_id": key[0], "cycle": key[1],
                             "balanced": phase_counts == Counter(PASSES) and order_counts == Counter(PERMUTATIONS)})
    hashes = []
    for key, group in sorted(by_hash.items()):
        multiplicity = len({(row["sample"]["case_id"], row["sample"]["cycle"]) for row in group})
        counts_by_order = Counter(tuple(row["solver_execution_order"]) for row in group)
        hashes.append({"input_sha256": key, "archived_observations": multiplicity,
                       "permutation_counts": [counts_by_order[order] for order in PERMUTATIONS],
                       "balanced": all(counts_by_order[order] == multiplicity for order in PERMUTATIONS)})
    return {"per_pass_cycle": counts, "per_observation": observations, "per_input_hash": hashes,
            "balanced": not provenance["missing"] and len(observations) == 144 and
            all(item["balanced"] for item in counts+observations+hashes)}


def summarize(rows, provenance):
    timing, repeat = timing_summaries(rows)
    balance = schedule_checks(rows, provenance)
    by_input = {}
    for row in rows:
        key = (row["sample"]["case_id"], row["sample"]["cycle"])
        group = by_input.setdefault(key, {})
        if row["timing_order"] in group:
            raise ValueError("Duplicate timing pass/input")
        group[row["timing_order"]] = row
    hashes = []
    for key, group in sorted(by_input.items()):
        if set(group) != set(PASSES):
            raise ValueError("Incomplete confirmation passes")
        for mode in MODES:
            values = {phase: group[phase]["output_hashes"][mode] for phase in PASSES}
            hashes.append({"case_id": key[0], "cycle": key[1], "mode": mode,
                           "hashes": values, "matched": len(set(values.values())) == 1})
    checks = [check for row in rows for step in row["comparison"].get("outer", []) for check in step["exclusion_checks"]]
    excesses = [item["lower_minus_full_cost"] for item in checks if item["lower_minus_full_cost"] is not None]
    maxima = {}
    for row in rows:
        for kind in ("comparison", "source_replay", "old_backend_regression"):
            for name, metric in row[kind].get("metrics", {}).items():
                value = metric.get("maximum_absolute_error")
                if value is not None:
                    maxima[name] = max(maxima.get(name, 0.), value)
    counts = {label: sum(bool(row[kind].get(field)) for row in rows)
              for kind, prefix in (("comparison", ""), ("source_replay", "source_replay_"),
                                   ("old_backend_regression", "old_backend_regression_"))
              for field, label in (("matched", prefix+"matches"), ("bitwise", prefix+"bitwise_matches"))}
    conclusive = sum(row["comparison"]["conclusive"] for row in rows)
    per_pass = [{"pass": phase, "pairs": sum(row["timing_order"] == phase for row in rows),
                 **{label: sum(bool(row[kind].get(field)) for row in rows if row["timing_order"] == phase)
                    for kind, prefix in (("comparison", ""), ("source_replay", "source_replay_"),
                                         ("old_backend_regression", "old_backend_regression_"))
                    for field, label in (("matched", prefix+"matches"), ("bitwise", prefix+"bitwise_matches"))}}
                for phase in PASSES]
    return {
        "verified": bool(rows) and balance["balanced"] and len(rows) == 864 and
                    all(count == len(rows) for count in counts.values()) and all(item["matched"] for item in hashes+checks),
        "role": RULE["role"], "main_result_replaced": False, "selection_changed": False,
        "expected_pairs": 864, "pairs": len(rows), "timed_requests": 3*len(rows),
        "archived_observations": len(by_input), "unique_input_hashes": len(balance["per_input_hash"]),
        "unique_starts": len({row["sample"]["start_id"] for row in rows}),
        "conclusive": conclusive, "unresolved": len(rows)-conclusive+6*len(provenance["missing"]),
        **counts, "correctness_by_pass": per_pass, "timing_by_order": timing,
        "repeat_sensitivity": repeat, "schedule_balance": balance,
        "cross_order_output_hashes": hashes, "cross_order_hash_matches": sum(item["matched"] for item in hashes),
        "maximum_absolute_errors": maxima, "excluded_candidate_checks": len(checks),
        "excluded_candidate_failures": sum(not item["matched"] for item in checks),
        "maximum_lower_minus_full_cost": max(excesses, default=None),
        "maximum_positive_bound_excess": max([0.]+excesses),
        "exclusion_scope": "Empirical same-outer feasible-cost comparison, not an interval proof",
        "missing_cycles": len(provenance["missing"]), "missing": provenance["missing"],
        "source_manifest_sha256": provenance["source_manifest_sha256"],
        "raw_failures": [{"pass": row["timing_order"], "case_id": row["sample"]["case_id"], "cycle": row["sample"]["cycle"],
                          **{kind: row[kind] for kind in ("comparison", "source_replay", "old_backend_regression")}}
                         for row in rows if any(not row[kind]["bitwise"] or not row[kind]["matched"]
                                                for kind in ("comparison", "source_replay", "old_backend_regression"))],
    }


def audit(data, out, generated):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    samples, provenance = collect(data)
    frozen_sources = sources()
    dependency_path = Path(os.environ["FIXED_NMPC_DEPENDENCIES"])
    dependency_hash = campaign.digest(dependency_path)
    if dependency_hash != provenance["dependency_manifest_sha256"]:
        raise ValueError("Dependency manifest differs from the frozen source campaign")
    solvers = {mode: controller.make_controller(mode, provenance["config"], generated) for mode in MODES}
    tasks = ordered_samples(samples, provenance["fixture_registry"])
    rows = []
    out.mkdir(parents=True)
    # Registration exists before the first timed request, including the exact
    # complete schedule and selected configuration inherited from development.
    registration = provenance | {"schedule_sha256": base.value_hash([
        [phase, index, list(solver_order(index, pass_index))] for phase, pass_index, index, _ in tasks])}
    base.write_json(out/"registration.json", registration)
    started = campaign.prior.timing_probe()
    with (out/"pairs.jsonl.gz").open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for number, (phase, pass_index, index, sample) in enumerate(tasks):
            outputs = {}
            order = solver_order(index, pass_index)
            for mode in order:
                active = solvers[mode]
                active.reset()
                active.previous = None if sample["previous_controls"] is None else np.array(sample["previous_controls"], dtype=float)
                outputs[mode] = campaign.timed_request(active, sample["state"], sample["elapsed_stages"])
            row = {"timing_order": phase, "fixture_index": index, "solver_execution_order": list(order), "sample": sample,
                   **outputs, "comparison": base.compare(outputs["full"], outputs["paces"], full_reference=True),
                   "source_replay": base.compare(sample["source_plan"], outputs["paces"]),
                   "old_backend_regression": base.compare(outputs["previous_paces"], outputs["paces"])}
            stream.write((base.canonical(row)+"\n").encode())
            rows.append(base.summary_row(row))
            del row, outputs
            if (number+1) % 12 == 0 or number+1 == len(tasks):
                print(f"ordering confirmation: {number+1}/{len(tasks)}", flush=True)
    metadata = registration | {
        "archive": "pairs.jsonl.gz", "archive_sha256": campaign.digest(out/"pairs.jsonl.gz"),
        "registration_sha256": campaign.digest(out/"registration.json"),
        "sources_unchanged": sources() == frozen_sources,
        "dependencies_unchanged": campaign.digest(dependency_path) == dependency_hash,
        "controller_metadata": {mode: active.metadata for mode, active in solvers.items()},
        "pairs": len(rows), "timing_start": started, "timing_end": campaign.prior.timing_probe(),
        "python": platform.python_version(), "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "archive_memory": "Full rows streamed outside timing; only compact summaries accumulated; normal GC unchanged",
    }
    base.write_json(out/"manifest.json", metadata)
    summary = summarize(rows, provenance)
    base.write_json(out/"summary.json", summary)
    if not metadata["sources_unchanged"] or not metadata["dependencies_unchanged"]:
        raise ValueError("Confirmation source or dependencies changed while running")
    return summary


def verify(data, out):
    """Rebuild the complete schedule, comparisons and summary without solving."""
    out = Path(out)
    samples, provenance = collect(data)
    metadata = json.loads((out/"manifest.json").read_text())
    if not metadata["sources_unchanged"] or not metadata["dependencies_unchanged"] or any(
            metadata[key] != value for key, value in provenance.items()):
        raise ValueError("Ordering confirmation provenance changed")
    tasks = ordered_samples(samples, provenance["fixture_registry"])
    registration = provenance | {"schedule_sha256": base.value_hash([
        [phase, index, list(solver_order(index, pass_index))] for phase, pass_index, index, _ in tasks])}
    if (json.loads((out/"registration.json").read_text()) != registration or
            campaign.digest(out/"registration.json") != metadata["registration_sha256"] or
            metadata["schedule_sha256"] != registration["schedule_sha256"]):
        raise ValueError("Preregistered ordering schedule changed")
    if metadata["archive"] != "pairs.jsonl.gz" or campaign.digest(out/"pairs.jsonl.gz") != metadata["archive_sha256"]:
        raise ValueError("Ordering confirmation raw archive changed")
    rows = []
    with gzip.open(out/"pairs.jsonl.gz", "rt") as stream:
        for number, line in enumerate(stream):
            if number >= len(tasks):
                raise ValueError("Extra ordering confirmation row")
            row = json.loads(line)
            phase, pass_index, index, sample = tasks[number]
            if row["sample"] != sample or row["timing_order"] != phase or row["fixture_index"] != index:
                raise ValueError("Saved observation/history differs from complete fixture registry")
            if row["solver_execution_order"] != list(solver_order(index, pass_index)):
                raise ValueError("Saved solver order differs from preregistration")
            for kind, left, right, is_full in (
                    ("comparison", row["full"], row["paces"], True),
                    ("source_replay", sample["source_plan"], row["paces"], False),
                    ("old_backend_regression", row["previous_paces"], row["paces"], False)):
                if row[kind] != base.compare(left, right, full_reference=is_full):
                    raise ValueError("Saved complete numerical comparison changed")
            rows.append(base.summary_row(row))
    if len(rows) != len(tasks) or metadata["pairs"] != len(rows):
        raise ValueError("Incomplete ordering confirmation")
    summary = summarize(rows, provenance)
    if json.loads((out/"summary.json").read_text()) != summary:
        raise ValueError("Saved confirmation summary differs from raw observations")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify"))
    parser.add_argument("--data", type=Path, required=True, help="Original immediate campaign directory")
    parser.add_argument("--out", type=Path, required=True, help="Separate ordering-confirmation directory")
    parser.add_argument("--generated", type=Path)
    args = parser.parse_args()
    if args.action == "audit" and args.generated is None:
        parser.error("audit requires --generated")
    result = audit(args.data, args.out, args.generated) if args.action == "audit" else verify(args.data, args.out)
    print(json.dumps(result, indent=2))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
