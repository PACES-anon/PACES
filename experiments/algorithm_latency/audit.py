"""Six-pass, cycle-balanced identical-input audit for the algorithm-latency study."""
import argparse
import gzip
import json
import os
import platform
from pathlib import Path

import numpy as np

from experiments.execution_tail import audit as base
from experiments.execution_tail.order_confirmation import run as balanced
from . import controller, design, audit_policy, workers, run as campaign

PASSES = ORDERS = balanced.PASSES
CYCLES = base.CYCLES
MODES = balanced.MODES
PERMUTATIONS = balanced.PERMUTATIONS
RULE = dict(balanced.RULE) | {"role": "Registered main six-pass identical-input audit; no pass or observation can select or revise the predeclared implementation"}
sources = campaign.sources
solver_order = balanced.solver_order
ordered_samples = balanced.ordered_samples
fixture_registry = balanced.fixture_registry


def summary_row(row):
    compact = base.summary_row(row)
    for mode in MODES:
        compact[mode]["worker_roundtrip_ns"] = row[mode]["worker_roundtrip_ns"]
    return compact

def collect(data):
    data = Path(data)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["kind"] != "immediate" or manifest["episodes"] != manifest["expected_episodes"]:
        raise ValueError("Use the completed algorithm-latency immediate campaign")
    if manifest["sources"] != sources() or not all(manifest[key] for key in
            ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged", "worker_runtimes_unchanged")):
        raise ValueError("Numerical/source/input freeze changed")
    registered = data.parent/"registration.json"
    registration_sha = campaign.check_registration(registered, manifest["config"], campaign.INPUTS)
    if manifest["registration_sha256"] != registration_sha:
        raise ValueError("Immediate campaign differs from the premeasurement registration")
    if manifest["worker_runtimes"] != json.loads(registered.read_text())["worker_runtimes"]:
        raise ValueError("Immediate campaign differs from the registered runtimes")
    replay_path = data/"audit/verification.json"
    replay = json.loads(replay_path.read_text())
    if not replay["verified"] or replay["manifest_sha256"] != campaign.digest(data/"manifest.json"):
        raise ValueError("Immediate campaign needs a matching independent physical replay")
    for archive in manifest["archives"]:
        if campaign.digest(data/archive["file"]) != archive["sha256"]:
            raise ValueError("Source archive changed")
    design.validate_frozen(manifest["frozen_inputs"])
    wanted = [task["case_id"] for task in design.schedule(manifest["frozen_inputs"], "immediate", ("paces",), "primary")]
    samples, missing = base.select_samples(campaign.load_episodes(data), wanted)
    registry = fixture_registry(samples, missing)
    provenance = {"source_manifest_sha256": campaign.digest(data/"manifest.json"),
                  "source_replay_sha256": campaign.digest(replay_path),
                  "campaign_registration_sha256": registration_sha,
                  "inputs_sha256": manifest["inputs_sha256"],
                  "dependency_manifest_sha256": manifest["dependency_manifest_sha256"],
                  "config": manifest["config"], "sources": sources(), "sampling_rule": base.RULE,
                  "comparison_policy": audit_policy.policy(manifest["config"]),
                  "worker_runtimes":manifest["worker_runtimes"],
                  "timing_rule": RULE, "samples": len(samples), "missing": missing,
                  "samples_sha256": base.value_hash(samples), "fixture_registry": registry,
                  "fixture_registry_sha256": base.value_hash(registry),
                  "expected_observations": 144, "expected_pairs": 864, "expected_timed_requests": 2592}
    return samples, provenance


def summarize(rows, provenance):
    result = balanced.summarize(rows, provenance)
    result = audit_policy.summarize(result, rows, provenance["config"])
    result["role"] = RULE["role"]
    result["scope"] = "Main registered six-pass same-input audit, separate from actual-delay physical requests"
    # Pure reporting view: alias the previous implementation to the comparator
    # slot of the frozen helper. No solver state or module global is modified.
    view = [row | {"full": row["previous_paces"]} for row in rows]
    _, old_new = balanced.timing_summaries(view)
    renamed = []
    for item in old_new["per_pass"]:
        names = {"full_p95_ms": "previous_paces_p95_ms",
                 "paces_minus_full_p95_ms": "paces_minus_previous_p95_ms"}
        values = {names.get(key, key): value for key, value in item.items()}
        values["p95_regresses"] = values["paces_minus_previous_p95_ms"] > 1e-6
        renamed.append(values)
    result["previous_paces_repeat_sensitivity"] = old_new | {"per_pass": renamed,
        "comparator": "Frozen shared_face AVX PACES; same restored input and complete queue",
        "regression_tie_ms": 1e-6}
    walls = [item for item in renamed if item["component"] == "wall_ns"]
    result["previous_paces_regressed_passes"] = [item["pass"] for item in walls if item["p95_regresses"]]
    result["first_tick_by_order"] = [{"order": group["order"], "mode": group["mode"],
        "requests": group["first_requests"], "requests_above_5_ms": group["first_requests_above_5_ms"],
        "wall_ms": group["first_wall_ms"]} for group in result["timing_by_order"]]
    result["offline_worker_roundtrip"] = [
        {"order":phase,"mode":mode,"requests":len(group),
         "scope":"Offline IPC/restoration/serialization envelope; no IPC occurs in physical episodes",
         "roundtrip_ms":{name:float(np.percentile([r[mode]["worker_roundtrip_ns"]*1e-6 for r in group],q))
                          for name,q in (("p50",50),("p95",95),("p99",99),("max",100))}}
        for phase in dict.fromkeys(row["timing_order"] for row in rows)
        for group in ([row for row in rows if row["timing_order"]==phase],)
        for mode in MODES]
    return result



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
    runtime_registration = workers.runtime_provenance()
    if runtime_registration != provenance["worker_runtimes"]:
        raise ValueError("Audit runtime differs from the source physical campaign")
    solvers = {mode: workers.Worker(mode, campaign.mode_configuration(mode, provenance["config"]), generated,
                                   provenance=runtime_registration) for mode in MODES}
    for mode, active in solvers.items():
        audit_policy.check_metadata(mode, active.metadata, provenance["config"])
    tasks = ordered_samples(samples, provenance["fixture_registry"])
    rows = []
    out.mkdir(parents=True)
    # Registration exists before the first timed request, including the exact
    # complete schedule and the single predeclared configuration.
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
                outputs[mode] = active.timed_request(sample["state"], sample["elapsed_stages"])
            row = {"timing_order": phase, "fixture_index": index, "solver_execution_order": list(order), "sample": sample,
                   **outputs, "comparison": base.compare(outputs["full"], outputs["paces"], full_reference=True),
                   "source_replay": base.compare(sample["source_plan"], outputs["paces"]),
                   "old_backend_regression": base.compare(outputs["previous_paces"], outputs["paces"])}
            row.update(audit_policy.diagnostics(row,provenance["config"]))
            stream.write((base.canonical(row)+"\n").encode())
            rows.append(summary_row(row))
            del row, outputs
            if (number+1) % 12 == 0 or number+1 == len(tasks):
                print(f"algorithm-latency same input: {number+1}/{len(tasks)}", flush=True)
    for active in solvers.values():
        active.close()
    metadata = registration | {
        "archive": "pairs.jsonl.gz", "archive_sha256": campaign.digest(out/"pairs.jsonl.gz"),
        "registration_sha256": campaign.digest(out/"registration.json"),
        "sources_unchanged": sources() == frozen_sources,
        "dependencies_unchanged": campaign.digest(dependency_path) == dependency_hash,
        "worker_runtimes_unchanged": workers.runtime_provenance() == runtime_registration,
        "controller_metadata": {mode: active.metadata for mode, active in solvers.items()},
        "worker_close_metadata": {mode:active.close_metadata for mode,active in solvers.items()},
        "pairs": len(rows), "timing_start": started, "timing_end": campaign.prior.timing_probe(),
        "python": platform.python_version(), "platform": platform.platform(),
        "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
        "archive_memory": "Full rows streamed outside timing; only compact summaries accumulated; normal GC unchanged",
    }
    base.write_json(out/"manifest.json", metadata)
    summary = summarize(rows, provenance)
    base.write_json(out/"summary.json", summary)
    if not metadata["sources_unchanged"] or not metadata["dependencies_unchanged"] or not metadata["worker_runtimes_unchanged"]:
        raise ValueError("Confirmation source or dependencies changed while running")
    return summary


def verify(data, out):
    """Rebuild the complete schedule, comparisons and summary without solving."""
    out = Path(out)
    samples, provenance = collect(data)
    metadata = json.loads((out/"manifest.json").read_text())
    if not metadata["sources_unchanged"] or not metadata["dependencies_unchanged"] or not metadata["worker_runtimes_unchanged"] or any(
            metadata[key] != value for key, value in provenance.items()):
        raise ValueError("Ordering confirmation provenance changed")
    for mode in MODES:
        audit_policy.check_metadata(mode, metadata["controller_metadata"][mode], provenance["config"])
        audit_policy.check_worker_environment(metadata["controller_metadata"][mode],
            metadata["worker_close_metadata"].get(mode),metadata.get("affinity"))
        role = workers.role_for(mode)
        worker = metadata["controller_metadata"][mode]
        if (worker["worker_runtime_role"] != role or worker["worker_dependency_sha256"] !=
                provenance["worker_runtimes"]["dependencies"][role]["sha256"]):
            raise ValueError("Offline arm worker differs from the registered runtime")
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
            for name, diagnostic in audit_policy.diagnostics(row,provenance["config"]).items():
                if row.get(name) != diagnostic:
                    raise ValueError("Saved backend-change or original acceptance evidence changed")
            for mode in MODES:
                audit_policy.verify_nonlinear_queue(sample["state"], row[mode])
            rows.append(summary_row(row))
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
