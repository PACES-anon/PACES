"""Rebuild descriptive tables from the shared-host native ablation archive."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def percentile(values, fraction):
    values = sorted(values)
    rank = (len(values) - 1) * fraction
    lo, hi = math.floor(rank), math.ceil(rank)
    return values[lo] + (values[hi] - values[lo]) * (rank - lo)


def build(data, out):
    data, out = Path(data), Path(out)
    completion = json.loads((data / "completion.json").read_text())
    if not completion["passed"] or not all(digest(data / name) == value for name, value in completion["files"].items()):
        raise ValueError("Incomplete or changed native result")
    registration = json.loads((data / "registration.json").read_text())
    if digest(data / "registration.json") != completion["registration_sha256"]:
        raise ValueError("Registration changed")
    root = Path(__file__).resolve().parents[2]
    if not all(digest(root / name) == value for name, value in registration["sources"].items()):
        raise ValueError("Registered implementation source changed")
    runtime_fields = ("target", "manifest_sha256", "library_hashes")
    runtime_id = lambda value: {k: value.get(k) for k in runtime_fields}
    setup = json.loads((data / "setup.json").read_text())
    expected_runtime = runtime_id(setup["full"]["worker_runtime_attestation"])
    if expected_runtime["target"] != "AVX":
        raise ValueError("Unexpected native runtime")
    runtime_checks = {}
    for stage, setup_name, close_name in (("measured", "setup.json", "close_metadata.json"),
                                          ("identity", "identity-setup.json", "identity-close.json")):
        started = json.loads((data / setup_name).read_text())
        closed = json.loads((data / close_name).read_text())
        for arm, before in started.items():
            after = closed[arm]
            runtime_checks[stage + "/" + arm] = {
                "runtime": runtime_id(before["worker_runtime_attestation"]) == expected_runtime == runtime_id(after["runtime_attestation"]),
                "options": before["actual_options"] == after["actual_options"] == setup[arm]["actual_options"],
                "native_queue_library": before["native"] == setup["full"]["native"],
                "dependency": before["worker_dependency_sha256"] == after["dependency_sha256"] == expected_runtime["manifest_sha256"],
                "affinity": before["affinity"] == after["affinity"] == registration["affinity"],
                "ordinary_gc": before["gc_enabled"] is True and after["gc_enabled"] is True and before["gc_threshold"] == after["gc_threshold"],
                "single_thread": all(before["worker_process_state"]["thread_environment"][k] == after["process_state"]["thread_environment"][k] == "1"
                                     for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")),
                "no_audit_observer": before["audit_observer_installed"] is False,
            }
    if not all(all(v.values()) for v in runtime_checks.values()):
        raise ValueError("Measured or restored-input runtime metadata failed: " + repr(runtime_checks))
    manifest = json.loads((data / "measured/manifest.json").read_text())
    episodes = []
    for shard in manifest["archives"]:
        path = data / "measured" / shard["file"]
        if digest(path) != shard["sha256"]:
            raise ValueError("Raw shard changed")
        with gzip.open(path, "rt") as stream:
            episodes.extend(json.loads(line) for line in stream)
    if len(episodes) != completion["closed_loop_episodes"]:
        raise ValueError("Episode census differs")
    rows = []
    arms = ("full", "paces", "candidate", "fixed_refined")
    for phase, budget in (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100)):
        for arm in arms:
            selected = [e for e in episodes if (e["phase"], e["budget_ms"], e["mode"]) == (phase, budget, arm)]
            if not selected:
                continue
            requests = [q for e in selected for q in e["plans"] if "wall_ns" in q]
            row = {"phase": phase, "budget_ms": budget, "arm": arm, "episodes": len(selected),
                   "requests": len(requests), "successes": sum(e["success"] for e in selected),
                   "invalid_requests": sum("error" in q for q in requests),
                   "late_requests": sum(q["delivery_status"] == "late" for q in requests),
                   "first_installed_by_5ms": sum(any(i["cycle"] == 0 and i["tick"] == 1 for i in e["installed"]) for e in selected),
                   "cost_sum": sum(e["observed_cost"] for e in selected),
                   "full_duration_cost": all(e["cost_is_full_duration"] for e in selected)}
            for name, chosen in (("all", requests), ("first", [q for q in requests if q["cycle"] == 0]),
                                 ("later", [q for q in requests if q["cycle"] > 0])):
                values = [q["wall_ns"] / 1e6 for q in chosen]
                row.update({name + "_p50_ms": percentile(values, .5), name + "_p95_ms": percentile(values, .95),
                            name + "_max_ms": max(values),
                            name + "_candidate_calls": sum(q.get("proposal_qps", 0) for q in chosen),
                            name + "_sqp_qps": sum(q.get("refinement_qps", q.get("qps", 0)) for q in chosen)})
            rows.append(row)
    comparisons = []
    for old in (r for r in rows if r["arm"] == "paces"):
        new = next(r for r in rows if r["arm"] == "candidate" and (r["phase"], r["budget_ms"]) == (old["phase"], old["budget_ms"]))
        comparisons.append({"phase": old["phase"], "budget_ms": old["budget_ms"],
                            "all_p95_delta_ms": new["all_p95_ms"] - old["all_p95_ms"],
                            "first_p95_delta_ms": new["first_p95_ms"] - old["first_p95_ms"],
                            "later_p95_delta_ms": new["later_p95_ms"] - old["later_p95_ms"],
                            "first_candidate_calls_delta": new["first_candidate_calls"] - old["first_candidate_calls"],
                            "first_installed_by_5ms_delta": new["first_installed_by_5ms"] - old["first_installed_by_5ms"]})
    out.mkdir(parents=True, exist_ok=False)
    with (out / "statistics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    result = {"schema": 1, "engineering_only": True, "shared_host": True,
              "source_sha256": digest(__file__), "completion_sha256": digest(data / "completion.json"),
              "registration_sha256": digest(data / "registration.json"),
              "selected_start_ids": registration["selected_start_ids"],
              "closed_loop_episodes": completion["closed_loop_episodes"],
              "restored_groups": completion["restored_groups"], "restored_passes": completion["restored_passes"],
              "worker_runtime_checks": runtime_checks,
              "statistics": rows, "off_minus_on": comparisons,
              "scope": "Four retained starts, one per quadrant; shared host, one observed run per scenario/order; no population or exclusive-host timing claim.",
              "cold_ablation": "Only pre-first-candidate free dispatch suppressed; native bound/solver implementation and cold face eligibility retained."}
    (out / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    lines = ["# Native pre-first-free ablation", "",
             f"Shared-host engineering retest on four retained starts ({', '.join(result['selected_start_ids'])}). "
             f"All {result['closed_loop_episodes']} closed-loop episodes and {result['restored_passes']}/{result['restored_groups']} restored-input groups passed their registered checks.", "",
             "The off arm suppresses only the free proposal dispatch before the first cold canonical candidate. "
             "Both arms use the active strict-runtime PACES controller, identical native kernels, strict checks, face eligibility, SQP and worker cleanup.", "",
             "| Order / budget | On first P95 (ms) | Off first P95 (ms) | On/off first calls | On/off first installed ≤5 ms |",
             "|---|---:|---:|---:|---:|"]
    for comparison in comparisons:
        pair = [next(r for r in rows if r["arm"] == arm and (r["phase"], r["budget_ms"]) == (comparison["phase"], comparison["budget_ms"])) for arm in ("paces", "candidate")]
        a, b = pair
        lines.append(f"| {a['phase']} / {a['budget_ms']} | {a['first_p95_ms']:.3f} | {b['first_p95_ms']:.3f} | {a['first_candidate_calls']}/{b['first_candidate_calls']} | {a['first_installed_by_5ms']}/{b['first_installed_by_5ms']} |")
    lines += ["", "Every request, GC pause, late return and physical outcome remains in the raw archive. "
              "Full restored-input objectives, complete controls/states and declared seeds are checked; Fixed SQP is independently validated at its different horizon. "
              "The native whole-queue and local independent Python replay accompany the original accumulated-rollout verdict.", "",
              "These timings come from a shared host with unrelated workloads. The four starts were selected by quadrant and ID before measurement. "
              "Timing-dependent closed-loop histories may diverge; these results are not pooled with the rental campaign and do not establish a deadline guarantee.", ""]
    (out / "README.md").write_text("\n".join(lines))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.data, args.out)
    print(json.dumps(result["off_minus_on"], indent=2))
