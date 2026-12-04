"""Same-input, same-native-backend ablation of the prefix certificate.

The three arms share the native candidate solver and canonical original-LP
queue recovery. Inputs and delivered histories come from the frozen immediate
campaign; this measures a component, not new physical trajectories or outcomes.
"""

import argparse
import csv
import gzip
import hashlib
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy

from ..atcs_orbital.planner import OrbitalPlanner
from . import design, run
from .planner import Planner

METHODS = ("atcs", "envelope", "screen")
ORDERS = ("primary", "reverse")
OBJECTIVE_RTOL = 1e-7
CONTROL_ATOL = 1e-7
STATE_ATOL = 1e-8


class NativeEnvelope(Planner):
    """Previous envelope search, with the common native solver and recovery."""

    def __init__(self, model):
        super().__init__(model, mode="screen")

    def _screen_plan(self, x, ref, cone_rows, cone_rhs):
        return OrbitalPlanner.plan(self, x, ref, cone_rows, cone_rhs)


def make_planner(method):
    if method == "envelope":
        return NativeEnvelope(design.model())
    if method not in METHODS:
        raise ValueError(f"Unknown component arm: {method}")
    return Planner(design.model(), mode=method)


def sources():
    result = dict(run.sources())
    path = Path(__file__).resolve()
    result[str(path.relative_to(path.parents[2]))] = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()
    return result


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def query_key(row):
    identity = {key: row[key] for key in ("slot", "observation", "history")}
    return hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def compare(left, right):
    """Check all canonical decisions and every control, state and generator."""
    if left["status"] != right["status"]:
        raise ValueError("Ablation changed return status")
    errors = {"objective": 0.0, "inputs": 0.0, "states": 0.0, "generators": 0.0}
    if left["status"] != "accepted":
        return errors
    if any(left[k] != right[k] for k in ("horizon", "branch")):
        raise ValueError("Ablation changed selected horizon or ATCS branch")
    errors["objective"] = abs(left["objective"] - right["objective"])
    if errors["objective"] > OBJECTIVE_RTOL * max(1.0, abs(left["objective"])):
        raise ValueError("Ablation changed objective")
    for key, tol in (
        ("inputs", CONTROL_ATOL),
        ("states", STATE_ATOL),
        ("generators", STATE_ATOL),
    ):
        a, b = np.asarray(left[key]), np.asarray(right[key])
        if a.shape != b.shape:
            raise ValueError(f"Ablation changed {key} shape")
        errors[key] = float(np.max(abs(a - b), initial=0.0))
        if errors[key] > tol:
            raise ValueError(f"Ablation changed complete {key}")
    return errors


def load_queries(folder):
    protocol = json.loads((folder / "protocol.json").read_text())
    if not protocol.get("immediate"):
        raise ValueError("Component ablation requires the frozen immediate campaign")
    run.verify_sources(folder)
    unique, cases, submitted = {}, set(), 0
    with gzip.open(folder / "episodes.jsonl.gz", "rt") as stream:
        for line in stream:
            episode = json.loads(line)
            if not episode["immediate"]:
                raise ValueError("Immediate archive contains a delayed episode")
            cases.add(episode["case_id"])
            for row in episode["logs"]:
                if "observation" not in row:
                    continue
                submitted += 1
                key = query_key(row)
                if key in unique:
                    compare(unique[key]["query"], row)
                else:
                    unique[key] = {"query": row, "cases": []}
                if episode["case_id"] not in unique[key]["cases"]:
                    unique[key]["cases"].append(episode["case_id"])
    if not unique:
        raise ValueError("No submitted queries in source archive")
    return unique, {
        "source_cases": sorted(cases),
        "source_case_count": len(cases),
        "source_submitted_records": submitted,
        "unique_queries": len(unique),
        "input_protocol_sha256": file_hash(folder / "protocol.json"),
        "input_episodes_sha256": file_hash(folder / "episodes.jsonl.gz"),
    }


def schedule(keys):
    first = []
    for i, key in enumerate(keys):
        shift = i % len(METHODS)
        methods = METHODS[shift:] + METHODS[:shift]
        if i % 2:
            methods = methods[::-1]
        first.extend((key, method) for method in methods)
    return [
        (order, key, method)
        for order, jobs in (("primary", first), ("reverse", reversed(first)))
        for key, method in jobs
    ]


def work_counts(record):
    diagnostics = record["diagnostics"]
    result = {
        key: int(diagnostics[key])
        for key in ("candidate_lps", "auxiliary_lps", "canonical_lps")
    }
    result["total_lps"] = int(record["solved_lps"])
    if (
        min(result.values()) < 0
        or result["candidate_lps"] + result["auxiliary_lps"] + result["canonical_lps"]
        != result["total_lps"]
    ):
        raise ValueError("Component LP accounting is inconsistent")
    return result


def summarize(folder, data):
    protocol = json.loads((folder / "protocol.json").read_text())
    if protocol["sources_sha256"] != sources():
        raise ValueError("Component source hashes differ from measured sources")
    queries, provenance = load_queries(data)
    if any(protocol[key] != value for key, value in provenance.items()):
        raise ValueError("Component input archive differs from measured inputs")
    with gzip.open(folder / "queries.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    expected = schedule(queries)
    observed = [(r["order"], r["query_key"], r["method"]) for r in rows]
    if observed != expected:
        raise ValueError("Incomplete or reordered component campaign")
    peaks = {"objective": 0.0, "inputs": 0.0, "states": 0.0, "generators": 0.0}
    first = {}
    for row in rows:
        key, result = row["query_key"], row["result"]
        comparisons = [compare(queries[key]["query"], result)]
        if key in first:
            comparisons.append(compare(first[key], result))
        else:
            first[key] = result
        for errors in comparisons:
            peaks = {k: max(v, errors[k]) for k, v in peaks.items()}
        work_counts(result)
    summary = []
    for order in ORDERS:
        for method in METHODS:
            group = [
                r["result"]
                for r in rows
                if (r["order"], r["method"]) == (order, method)
            ]
            latency = [r["latency_ms"] for r in group]
            counts = [work_counts(r) for r in group]
            summary.append(
                {
                    "order": order,
                    "method": method,
                    "queries": len(group),
                    "valid": sum(r["status"] == "accepted" for r in group),
                    "matched_archive_and_other_arms": len(group),
                    "p50_ms": float(np.percentile(latency, 50)),
                    "p95_ms": float(np.percentile(latency, 95)),
                    "p99_ms": float(np.percentile(latency, 99)),
                    "max_ms": float(max(latency)),
                    **{k: sum(c[k] for c in counts) for k in counts[0]},
                }
            )
    comparisons = []
    for order in ORDERS:
        groups = {r["method"]: r for r in summary if r["order"] == order}
        for baseline, selected in (("atcs", "envelope"), ("envelope", "screen")):
            a, b = groups[baseline], groups[selected]
            comparisons.append(
                {
                    "order": order,
                    "baseline": baseline,
                    "selected": selected,
                    "p95_reduction_percent": 100 * (1 - b["p95_ms"] / a["p95_ms"]),
                    "candidate_reduction_percent": 100
                    * (1 - b["candidate_lps"] / a["candidate_lps"]),
                    "total_lp_reduction_percent": 100
                    * (1 - b["total_lps"] / a["total_lps"]),
                }
            )
    output = {
        "scope": "Paired same-input component timing; no new physical episodes",
        **provenance,
        "measured_requests": len(rows),
        "all_outputs_match": True,
        "maximum_absolute_differences": peaks,
        "summary": summary,
        "comparisons": comparisons,
        "raw_sha256": file_hash(folder / "queries.jsonl.gz"),
        "allocation_start": protocol["allocation_start"],
        "allocation_end": protocol["allocation_end"],
    }
    run.write_json(folder / "summary.json", output)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    return output


def measure(data, folder, allocation=None, cpu=None):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use an empty component-ablation output folder")
    queries, provenance = load_queries(data)
    allocation_start = run.probe(allocation)
    if cpu is not None and allocation_start["affinity"] != [cpu]:
        raise ValueError("Wrong CPU affinity")
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scope": "Pure prefix component ablation on frozen immediate inputs",
        "methods": list(METHODS),
        "sources_sha256": sources(),
        "data": str(data.resolve()),
        **provenance,
        "allocation_start": allocation_start,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "timing_scope": "state copy, history, preview, planner, common nominal validation, queue serialization",
        "excluded_from_timing": "template setup, one warmup per arm, frozen-history restoration, input/output comparison and file IO",
        "objective_relative_tolerance": OBJECTIVE_RTOL,
        "control_absolute_tolerance": CONTROL_ATOL,
        "state_generator_absolute_tolerance": STATE_ATOL,
        "setup_ms": {},
        "warmup": {},
    }
    controllers, model = {}, design.model()
    warm = next(iter(queries.values()))["query"]
    for method in METHODS:
        start = perf_counter_ns()
        controllers[method] = make_planner(method)
        protocol["setup_ms"][method] = (perf_counter_ns() - start) / 1e6
    for method, planner in controllers.items():
        planner.restore(warm["history"])
        row, _ = run.propose(
            planner, model, np.asarray(warm["observation"]), warm["slot"]
        )
        compare(warm, row)
        protocol["warmup"][method] = {
            key: row[key] for key in ("status", "elapsed_ns", "solved_lps")
        }
    run.write_json(folder / "protocol.json", protocol)
    jobs = schedule(queries)
    with gzip.open(folder / "queries.partial.gz", "wt") as stream:
        for i, (order, key, method) in enumerate(jobs, 1):
            query = queries[key]["query"]
            planner = controllers[method]
            planner.restore(query["history"])
            row, _ = run.propose(
                planner, model, np.asarray(query["observation"]), query["slot"]
            )
            record = {
                "order": order,
                "method": method,
                "query_key": key,
                "source_cases": queries[key]["cases"],
                "result": row,
                "archive_differences": compare(query, row),
            }
            work_counts(row)
            stream.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )
            stream.flush()
            if i % 30 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {order} {method}", flush=True)
    protocol["allocation_end"] = run.probe(allocation)
    run.write_json(folder / "protocol.json", protocol)
    (folder / "queries.partial.gz").rename(folder / "queries.jsonl.gz")
    return summarize(folder, data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("measure", "verify"), default="measure")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    output = (
        measure(args.data, args.out, args.allocation, args.cpu)
        if args.action == "measure"
        else summarize(args.out, args.data)
    )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
