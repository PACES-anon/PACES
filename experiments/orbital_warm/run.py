"""Paired frozen-query timings with cold/warm native ATCS and warm PACES.

Each arm sees the same observation/history sequence. Bases persist between
requests within an order; every arm's bank is emptied at the order boundary.
Warmup primes the runtime but its bases are discarded before measurement.
"""

import argparse
import csv
import gzip
import hashlib
import importlib.util
import json
import platform
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import scipy

from ..orbital_fast import audit, design
from ..orbital_fast import run as frozen
from ..orbital_fast.dispatch_run import dispatch_context
from .planner import METHODS, Planner

ORDERS = ("primary", "reverse")


def digest_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sources():
    result = dict(frozen.sources())
    here = Path(__file__).resolve().parent
    root = here.parents[1]
    files = list(here.glob("*.py")) + [
        root / "experiments/orbital_fast/audit.py",
        root / "experiments/orbital_fast/dispatch_run.py",
        root / "experiments/atcs_orbital/diagnosis.py",
        root / "experiments/atcs_recovery/isolation.py",
    ]
    result.update({str(p.relative_to(root)): digest_file(p) for p in files})
    return result


def load_queries(folders):
    provenance = []
    for folder in folders:
        protocol = json.loads((folder / "protocol.json").read_text())
        if protocol.get("execution_policy") == "fresh_nominal":
            with dispatch_context():
                frozen.verify_sources(folder)
        else:
            frozen.verify_sources(folder)
        provenance.append(
            {
                "protocol_sha256": digest_file(folder / "protocol.json"),
                "episodes_sha256": digest_file(folder / "episodes.jsonl.gz"),
                "role": "immediate" if protocol["immediate"] else "measured_dispatch",
            }
        )
    unique, submitted = audit.submitted_queries(folders)
    if not unique:
        raise ValueError("No archived requests to benchmark")
    for item in unique.values():
        for record in item["records"]:
            check = audit.compare(item["query"], record["logged"], item["query"])
            if not check["match"]:
                raise ValueError("Source archive disagrees on an identical query")
    return unique, {
        "input_archives": provenance,
        "unique_queries": len(unique),
        "source_submitted_records": submitted,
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


def counts(row):
    d = row["diagnostics"]
    result = {k: int(d[k]) for k in ("candidate_lps", "auxiliary_lps", "canonical_lps")}
    result["total_lps"] = int(row["solved_lps"])
    if (
        sum(result[k] for k in ("candidate_lps", "auxiliary_lps", "canonical_lps"))
        != result["total_lps"]
    ):
        raise ValueError("LP totals omit candidate, certificate or canonical work")
    warm = d["warm_start"]
    for key in (
        "native_lp_calls",
        "solver_runs",
        "simplex_iterations",
        "basis_available",
        "basis_loaded",
        "basis_rejected",
        "cold_fallbacks",
        "basis_saved",
    ):
        result[key] = int(warm[key])
    if result["native_lp_calls"] != result["candidate_lps"] + result["auxiliary_lps"]:
        raise ValueError("Native work differs from candidate and auxiliary LP totals")
    if result["solver_runs"] < result["native_lp_calls"]:
        raise ValueError("Solver run accounting is incomplete")
    return result


def write_paper_table(folder, summary):
    table = {(row["order"], row["method"]): row for row in summary}
    labels = {
        "cold_atcs": "ATCS / cold",
        "warm_atcs": "ATCS / warm",
        "warm_envelope": "Envelope / warm",
        "warm_prefix": "PACES / warm",
    }
    n = summary[0]["queries"]
    lines = [
        r"\begin{table}[t]\centering\scriptsize",
        r"\caption{Same-input orbital comparison with explicit simplex basis reuse. "
        + f"{n} distinct inputs pooled from synchronous and delayed-dispatch archives; "
        + r"values are primary/reverse order. "
        + r"P50/P95 include auxiliary and canonical-recovery LPs. LPs count all solves; "
        + r"bases count native candidate/prefix loads. Banks persist across this "
        + r"input sequence and are reset between orders.}",
        r"\label{tab:orbital-warm}\setlength{\tabcolsep}{2pt}",
        r"\begin{tabular}{@{}lrrrr@{}}\toprule",
        r"Method & P50 (ms) & P95 (ms) & LPs & Bases\\\midrule",
    ]
    for method in METHODS:
        a, b = table[("primary", method)], table[("reverse", method)]
        cells = [
            labels[method],
            f"{a['p50_ms']:.2f}/{b['p50_ms']:.2f}",
            f"{a['p95_ms']:.2f}/{b['p95_ms']:.2f}",
            f"{a['total_lps']}/{b['total_lps']}",
            f"{a['basis_loaded']}/{b['basis_loaded']}",
        ]
        lines.append(" & ".join(cells) + r"\\")
    lines += [r"\bottomrule\end{tabular}", r"\end{table}"]
    (folder / "paper_table.tex").write_text("\n".join(lines) + "\n")


def summarize(folder, folders):
    protocol = json.loads((folder / "protocol.json").read_text())
    if sources() != protocol["sources_sha256"]:
        raise ValueError("Numerical source hashes differ from measured sources")
    queries, provenance = load_queries(folders)
    if any(protocol[k] != v for k, v in provenance.items()):
        raise ValueError("Input archives changed after measurement")
    with gzip.open(folder / "queries.jsonl.gz", "rt") as stream:
        rows = [json.loads(line) for line in stream]
    if [(r["order"], r["query_key"], r["method"]) for r in rows] != schedule(queries):
        raise ValueError("Incomplete campaign or non-reversed second order")
    errors = {
        k: 0.0
        for k in (
            "objective_abs_error",
            "inputs_max_abs_error",
            "states_max_abs_error",
            "generators_max_abs_error",
        )
    }
    reference, status_equivalences = {}, 0
    for row in rows:
        key, result = row["query_key"], row["result"]
        query = queries[key]["query"]
        if audit.query_key(result) != key:
            raise ValueError(
                "Recorded query differs from the frozen observation/history"
            )
        checks = [audit.compare(query, result, query)]
        if key in reference:
            checks.append(audit.compare(reference[key], result, query))
        else:
            reference[key] = result
        for check in checks:
            if not check["match"]:
                raise ValueError(f"Full output agreement failed for {key}: {check}")
            status_equivalences += int(
                check.get("infeasibility_equivalence_certified", False)
            )
            for k, value in errors.items():
                errors[k] = max(value, check.get(k, 0.0))
        counts(result)
    summary = []
    for order in ORDERS:
        for method in METHODS:
            group = [
                r["result"]
                for r in rows
                if (r["order"], r["method"]) == (order, method)
            ]
            latency = [r["latency_ms"] for r in group]
            work = [counts(r) for r in group]
            summary.append(
                {
                    "order": order,
                    "method": method,
                    "queries": len(group),
                    "valid": sum("inputs" in r for r in group),
                    "matched_archive_and_all_arms": len(group),
                    "p50_ms": float(np.percentile(latency, 50)),
                    "p95_ms": float(np.percentile(latency, 95)),
                    "p99_ms": float(np.percentile(latency, 99)),
                    "max_ms": float(max(latency)),
                    **{k: sum(w[k] for w in work) for k in work[0]},
                }
            )
    comparisons = []
    for order in ORDERS:
        table = {r["method"]: r for r in summary if r["order"] == order}
        for baseline, selected in (
            ("cold_atcs", "warm_atcs"),
            ("warm_atcs", "warm_envelope"),
            ("warm_envelope", "warm_prefix"),
            ("warm_atcs", "warm_prefix"),
        ):
            a, b = table[baseline], table[selected]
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
        "scope": "Same-input component timing on pooled synchronous and delayed-dispatch archived inputs, with same-horizon basis reuse; no new physical episodes",
        **provenance,
        "measured_requests": len(rows),
        "all_outputs_match": True,
        "maximum_absolute_differences": errors,
        "certified_failure_status_equivalence_checks": status_equivalences,
        "summary": summary,
        "comparisons": comparisons,
        "allocation_start": protocol["allocation_start"],
        "allocation_end": protocol["allocation_end"],
        "raw_sha256": digest_file(folder / "queries.jsonl.gz"),
    }
    frozen.write_json(folder / "summary.json", output)
    with (folder / "summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    write_paper_table(folder, summary)
    return output


def measure(folders, folder, allocation=None, cpu=None):
    if folder.exists() and any(folder.iterdir()):
        raise FileExistsError("Use a fresh warm-start result directory")
    queries, provenance = load_queries(folders)
    allocation_start = frozen.probe(allocation)
    if cpu is not None and allocation_start["affinity"] != [cpu]:
        raise ValueError("Wrong CPU affinity")
    folder.mkdir(parents=True, exist_ok=True)
    protocol = {
        "scope": "Cold/warm ATCS and warm envelope/prefix, paired on archived inputs",
        "sources_sha256": sources(),
        "methods": list(METHODS),
        **provenance,
        "data": [str(p.resolve()) for p in folders],
        "allocation_start": allocation_start,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "highs_engine": "1.12.0",
        "gurobipy_available": importlib.util.find_spec("gurobipy") is not None,
        "timing_scope": "state copy, history, preview, planner, explicit basis load/save, certificate LPs, canonical queue recovery, nominal validation and queue serialization",
        "excluded_from_timing": "setup, runtime warmup, frozen-history restoration, output checks and disk IO",
        "basis_policy": "one independent bank per arm; same horizon and row/column identity; separate full/prefix and terminal-generator column counts; no adjacent-horizon transfer",
        "order_policy": "all banks empty after warmup and at reverse-order boundary; no prefill from future inputs",
        "presolve_policy": "on for cold solves; HiGHS skips presolve when an explicit valid simplex basis is installed",
        "objective_relative_tolerance": audit.OBJECTIVE_ATOL,
        "control_absolute_tolerance": audit.CONTROL_ATOL,
        "state_generator_absolute_tolerance": audit.STATE_ATOL,
        "setup_ms": {},
        "warmup": {},
    }
    controllers, model = {}, design.model()
    first = next(iter(queries.values()))["query"]
    for method in METHODS:
        start = perf_counter_ns()
        controllers[method] = Planner(model, method)
        protocol["setup_ms"][method] = (perf_counter_ns() - start) / 1e6
    for method, planner in controllers.items():
        planner.restore(first["history"])
        result, _ = frozen.propose(
            planner, model, np.asarray(first["observation"]), first["slot"]
        )
        if not audit.compare(first, result, first)["match"]:
            raise ValueError("Warmup differs from the source solution")
        protocol["warmup"][method] = {
            k: result[k] for k in ("status", "elapsed_ns", "solved_lps", "diagnostics")
        }
        planner.clear_bases()
    frozen.write_json(folder / "protocol.json", protocol)
    jobs, previous_order = schedule(queries), None
    with gzip.open(folder / "queries.partial.gz", "wt") as stream:
        for i, (order, key, method) in enumerate(jobs, 1):
            if order != previous_order:
                for planner in controllers.values():
                    planner.clear_bases()
                previous_order = order
            query = queries[key]["query"]
            planner = controllers[method]
            planner.restore(query["history"])
            try:
                row, _ = frozen.propose(
                    planner, model, np.asarray(query["observation"]), query["slot"]
                )
            except Exception as error:
                frozen.write_json(
                    folder / "failure.json",
                    {
                        "index": i,
                        "order": order,
                        "method": method,
                        "query_key": key,
                        "query": query,
                        "error": repr(error),
                    },
                )
                raise
            check = audit.compare(query, row, query)
            record = {
                "order": order,
                "method": method,
                "query_key": key,
                "result": row,
                "archive_check": check,
            }
            counts(row)
            stream.write(
                json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
            )
            stream.flush()
            if not check["match"]:
                raise ValueError(f"Measured output differs from archive: {record}")
            if i % 40 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {order} {method}", flush=True)
    protocol["allocation_end"] = frozen.probe(allocation)
    frozen.write_json(folder / "protocol.json", protocol)
    (folder / "queries.partial.gz").rename(folder / "queries.jsonl.gz")
    return summarize(folder, folders)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--action", choices=("measure", "verify"), default="measure")
    parser.add_argument("--data", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allocation", type=Path)
    parser.add_argument("--cpu", type=int)
    args = parser.parse_args()
    result = (
        measure(args.data, args.out, args.allocation, args.cpu)
        if args.action == "measure"
        else summarize(args.out, args.data)
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
