"""Untimed, process-isolated replay of the frozen Scout same-input audit.

This optional post-processing driver is outside the frozen controller registry.
It never measures planning latency or writes into the source phase directory.
Every worker calls the unchanged audit_input; admission additionally requires
an exact semantic comparison with a readable prefix of the original serial audit.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import gzip
import hashlib
import json
import math
import multiprocessing
import os
from pathlib import Path
import sys
import traceback
import zlib


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
RUNTIME_KEYS = ("python", "numpy", "scipy", "clarabel", "mujoco", "native_sha256")
KEYS = ("case_id", "method", "budget_ms", "order", "cycle")
METHODS = ("full", "paces", "fixed")
CHECKS = {
    "full_candidate_domain", "full_earliest_winner", "full_paces_horizon",
    "full_paces_objective", "full_paces_complete_queue", "paces_numerical_screen_audit",
    "paces_lower_scores_within_allowance", "paces_skipped_candidates_excluded",
    "paces_visited_candidate_costs", "fixed_horizon", "fixed_one_candidate",
    "fixed_reference_cost", "fixed_reference_complete_queue", "physical_queue_checks",
}


def encoded(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


def value_digest(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def digest(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def save_new(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def request_key(episode, plan):
    return {key: episode[key] for key in KEYS[:-1]} | {"cycle": plan["cycle"]}


def make_jobs(rows):
    """Bind every auditable request, preserving the original serial traversal."""
    jobs, skipped, seen = [], [], set()
    for episode_index, episode in enumerate(rows):
        cycles = set()
        for plan_index, plan in enumerate(episode["plans"]):
            cycle = plan.get("cycle")
            if type(cycle) is not int or not 0 <= cycle < episode["scheduled_releases"] or cycle in cycles:
                raise ValueError("Invalid or duplicate release cycle")
            cycles.add(cycle)
            key = request_key(episode, plan)
            identity = tuple(key.values())
            if identity in seen:
                raise ValueError("Duplicate original request key")
            seen.add(identity)
            if "requested_x0" not in plan:
                skipped.append(dict(key=key, status=plan.get("status"), reason="no_requested_x0"))
                continue
            x = plan["requested_x0"]
            if (not isinstance(x, list) or len(x) != 6 or any(
                    isinstance(v, bool) or not isinstance(v, (float, int)) or not math.isfinite(v) for v in x)):
                raise ValueError("Invalid frozen requested_x0")
            if plan["status"] == "busy":
                raise ValueError("Busy release cannot carry an attempted QP input")
            if "error" in plan:
                returned = {k: plan[k] for k in ("error", "error_type") if k in plan}
            else:
                returned = {k: plan[k] for k in ("T", "J", "queue")}
            job = dict(index=len(jobs), episode_index=episode_index, plan_index=plan_index,
                       key=key, requested_x0=x, returned=returned)
            job["request_sha256"] = value_digest(job)
            jobs.append(job)
    if not jobs:
        raise ValueError("No frozen audit inputs")
    return jobs, skipped


def original_record(job, template, selected, controllers, backend, np):
    """Preserve run.audit's four-call and archive_return_equal logic exactly."""
    p = job["returned"]
    key = job["key"]
    try:
        result = backend.audit_input(replace(template, x0=np.array(job["requested_x0"])), selected, controllers)
        current = result[key["method"]]
        if "error" in p:
            result["archive_return_equal"] = (current.get("error") == p["error"]
                and current.get("error_type") == p.get("error_type"))
        else:
            result["archive_return_equal"] = ("error" not in current and current["T"] == p["T"]
                and current["J"] == p["J"] and np.array_equal(current["queue"], p["queue"]))
        result["passed"] &= result["archive_return_equal"]
    except backend.ERRORS as exc:
        result = dict(passed=False, error=repr(exc))
    return key | result


def _same_json(first, second):
    """Compare every value without treating Boolean and numeric cells as equal."""
    if (type(first) in (int, float) and type(second) in (int, float)):
        return first == second
    if type(first) is not type(second):
        return False
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(_same_json(v, second[k]) for k, v in first.items())
    if isinstance(first, list):
        return len(first) == len(second) and all(_same_json(a, b) for a, b in zip(first, second))
    return first == second


def validate_record(job, record, selected=None, model_key=None):
    """Reject false admissions, changed request identities, and missing checks."""
    if not _same_json({k: record.get(k) for k in KEYS}, job["key"]):
        raise ValueError("Shard request identity differs from the frozen census")
    if type(record.get("passed")) is not bool:
        raise ValueError("Audit passed flag must be Boolean")
    if not record["passed"]:
        return
    if record.get("archive_return_equal") is not True:
        raise ValueError("Passing audit lacks archive-return identity")
    if not _same_json(record.get("x0"), job["requested_x0"]):
        raise ValueError("Audit input differs from the frozen requested_x0")
    if ((selected is not None and record.get("fixed_horizon") != selected)
            or (model_key is not None and record.get("model_key") != model_key)):
        raise ValueError("Audit model or fixed horizon differs from the frozen selection")
    checks = record.get("checks", {})
    if record.get("status") == "matched_plans":
        if set(checks) != CHECKS or any(value is not True for value in checks.values()):
            raise ValueError("Passing plans lack the complete original checks")
    elif record.get("status") == "matching_unresolved":
        if (set(checks) != {"all_calls_unresolved", "failure_status_identity"}
                or any(value is not True for value in checks.values())):
            raise ValueError("Unresolved audit lacks the original failure checks")
        errors = [record[m] for m in (*METHODS, "fixed_reference")]
        if any(set(item) != {"error", "error_type"} or any(type(v) is not str for v in item.values()) for item in errors):
            raise ValueError("Unresolved status must retain exactly the two original error fields")
        if any(not _same_json(item, errors[0]) for item in errors[1:]):
            raise ValueError("Unresolved calls differ")
    else:
        raise ValueError("Unexpected passing audit status")
    current, expected = record[job["key"]["method"]], job["returned"]
    if "error" in expected:
        if current.get("error") != expected["error"] or current.get("error_type") != expected.get("error_type"):
            raise ValueError("Passing failure differs from its archived return")
    elif "error" in current or any(not _same_json(current[k], expected[k]) for k in ("T", "J", "queue")):
        raise ValueError("Passing plan differs from its archived return")


def read_gzip_prefix(path, count):
    """Read complete JSON lines from a fixed byte snapshot of a live gzip.

    zlib preserves complete decompressed lines before a missing gzip trailer;
    EOF is explicitly recorded. Only the first count rows are retained, but
    the initial compressed byte extent is scanned to record its closure state.
    """
    if count <= 0:
        raise ValueError("Prefix length must be positive")
    path = Path(path)
    size = path.stat().st_size
    rows, pending, complete_lines, members = [], b"", 0, 0
    decoder = zlib.decompressobj(31)
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        remaining = size
        while remaining:
            block = stream.read(min(65536, remaining))
            if not block:
                raise ValueError("Serial prefix shrank while reading")
            remaining -= len(block)
            sha.update(block)
            while block:
                if decoder.eof:
                    decoder = zlib.decompressobj(31)
                output = decoder.decompress(block)
                block = decoder.unused_data
                lines = (pending + output).split(b"\n")
                pending = lines.pop()
                for line in lines:
                    if not line:
                        raise ValueError("Blank line in serial audit")
                    if len(rows) < count:
                        rows.append(json.loads(line))
                    complete_lines += 1
                if decoder.eof:
                    members += 1
    info = dict(path=str(path.resolve()), snapshot_bytes=size, snapshot_sha256=sha.hexdigest(),
                requested_lines=count, retained_lines=len(rows), complete_lines_observed=complete_lines,
                gzip_eof_observed=decoder.eof, incomplete_gzip=not decoder.eof,
                trailing_partial_line_bytes=len(pending), complete_gzip_members=members,
                rows_sha256=value_digest(rows))
    return rows, info


def compare_prefix(serial, candidate, count, snapshot_out=None):
    reference, info = read_gzip_prefix(serial, count)
    observed, candidate_info = read_gzip_prefix(candidate, count)
    if snapshot_out is not None:
        with gzip.open(snapshot_out, "xt") as stream:
            for record in reference:
                stream.write(encoded(record).decode()+"\n")
        info.update(immutable_prefix_path=str(Path(snapshot_out).resolve()),
                    immutable_prefix_sha256=digest(snapshot_out))
    differences = [i for i, (a, b) in enumerate(zip(reference, observed)) if not _same_json(a, b)]
    passed = len(reference) == count and len(observed) == count and not differences
    return dict(passed=passed, differences_zero_based=differences, serial=info, candidate=candidate_info,
                comparison="Every JSON field, exact numeric equality, order preserved; no field exclusion or tolerance")


def _runtime_equal(actual, expected):
    if any(actual[k] != expected[k] for k in RUNTIME_KEYS):
        raise ValueError("Audit numerical runtime differs from the frozen measurement")


def _worker(number, jobs, config):
    directory = Path(config["out"])/"shards"/f"worker-{number:02d}"
    directory.mkdir()
    try:
        for name in THREAD_VARIABLES:
            os.environ[name] = "1"
        core = config["cores"][number] if config["cores"] is not None else None
        if core is not None:
            if not hasattr(os, "sched_setaffinity"):
                raise ValueError("CPU affinity requires Linux")
            os.sched_setaffinity(0, {core})
        from experiments.scout_fixed_mpc import backend, run
        import numpy as np
        run.check_registration(config["registration"], config["design"])
        before = run.runtime()
        _runtime_equal(before, config["runtime"])
        if digest(__file__) != config["script_sha256"]:
            raise ValueError("Audit driver changed during execution")
        template = backend.make_template()
        selected = config["selected"]
        controllers = {m: backend.Controller(template, m, selected if m == "fixed" else None) for m in METHODS}
        result_path = directory/"records.jsonl.gz"
        with gzip.open(result_path, "xt") as stream:
            for job in jobs:
                record = original_record(job, template, selected, controllers, backend, np)
                validate_record(job, record, selected, config["model_key"])
                envelope = dict(index=job["index"], request_sha256=job["request_sha256"], record=record)
                stream.write(encoded(envelope).decode()+"\n")
        run.check_registration(config["registration"], config["design"])
        after = run.runtime()
        _runtime_equal(after, before)
        if after["affinity"] != before["affinity"] or digest(__file__) != config["script_sha256"]:
            raise ValueError("Worker affinity or driver changed")
        save_new(directory/"manifest.json", dict(worker=number, pid=os.getpid(), core=core,
            requests=len(jobs), first_index=jobs[0]["index"], last_index=jobs[-1]["index"],
            jobs_sha256=value_digest(jobs), records_sha256=digest(result_path),
            runtime_before=before, runtime_after=after,
            registration_sha256=config["registration_sha256"], archive_sha256=config["archive_sha256"],
            script_sha256=config["script_sha256"]))
    except BaseException:
        save_new(directory/"failure.json", dict(worker=number, traceback=traceback.format_exc()))
        raise


def merge_shards(jobs, shard_paths, output, selected=None, model_key=None):
    """Require exact contiguous coverage, and emit only the original schema."""
    statuses, failures = Counter(), []
    position = 0
    with gzip.open(output, "xt") as target:
        for path in shard_paths:
            with gzip.open(path, "rt") as source:
                for line in source:
                    item = json.loads(line)
                    if position >= len(jobs):
                        raise ValueError("Extra shard request")
                    job = jobs[position]
                    if item["index"] != position or item["request_sha256"] != job["request_sha256"]:
                        raise ValueError("Missing, duplicate, reordered, or changed shard request")
                    record = item["record"]
                    validate_record(job, record, selected, model_key)
                    statuses[record.get("status", "audit_error")] += 1
                    if not record["passed"]:
                        failures.append(job["key"])
                    target.write(encoded(record).decode()+"\n")
                    position += 1
    if position != len(jobs):
        raise ValueError("Incomplete shard request census")
    return dict(passed=bool(position) and not failures, audited_requests=position,
                status_counts=dict(statuses), failures=failures)


def validate_worker(evidence, part, number, process_id, config, result_path):
    if (evidence["jobs_sha256"] != value_digest(part) or evidence["records_sha256"] != digest(result_path)
            or evidence["requests"] != len(part) or evidence["worker"] != number
            or evidence["pid"] != process_id
            or evidence["first_index"] != part[0]["index"] or evidence["last_index"] != part[-1]["index"]
            or any(evidence[k] != config[k] for k in ("registration_sha256", "archive_sha256", "script_sha256"))):
        raise ValueError("Worker manifest or shard binding mismatch")
    expected_core = config["cores"][number] if config["cores"] is not None else None
    if evidence["core"] != expected_core:
        raise ValueError("Worker core differs from the requested configuration")
    before, after = evidence["runtime_before"], evidence["runtime_after"]
    _runtime_equal(before, config["runtime"])
    _runtime_equal(after, before)
    if before["affinity"] != after["affinity"] or (expected_core is not None and before["affinity"] != [expected_core]):
        raise ValueError("Worker CPU affinity differs from its declaration")


def run_parallel(args):
    for name in THREAD_VARIABLES:
        os.environ[name] = "1"
    from experiments.scout_fixed_mpc import run
    data, out = args.data.resolve(), args.out.resolve()
    serial_prefix = args.serial_prefix.resolve(strict=True)
    if not serial_prefix.is_file() or serial_prefix == out or out in serial_prefix.parents:
        raise ValueError("Serial reference must already exist outside the output tree")
    if out == data or data in out.parents or out in data.parents:
        raise ValueError("Audit output must be separate from the original phase archive")
    if out.exists():
        raise FileExistsError(out)
    if args.workers < 1 or (args.cores is not None and (len(args.cores) != args.workers
            or len(set(args.cores)) != len(args.cores) or min(args.cores) < 0)):
        raise ValueError("Use one distinct nonnegative core per worker")
    frozen, meta, rows = run.load_archive(data, args.design, args.registration, args.development_data)
    if meta["phase"] not in ("immediate", "measured"):
        raise ValueError("Only post-selection phases have same-input audits")
    jobs, skipped = make_jobs(rows)
    full_census_digest, total_requests = value_digest(jobs), len(jobs)
    probe_only = args.action == "probe"
    if probe_only:
        if len(jobs) < args.prefix_lines:
            raise ValueError("Archive has insufficient requests for the prefix probe")
        jobs = jobs[:args.prefix_lines]
    if args.workers > len(jobs):
        raise ValueError("Each worker must receive at least one request")
    source_hashes = {"archive_sha256": digest(data/run.RAW), "protocol_sha256": digest(data/"protocol.json"),
                     "registration_sha256": digest(args.registration), "design_sha256": digest(args.design),
                     "script_sha256": digest(__file__)}
    development = Path(args.development_data or meta["selection"]["development_archive"])
    development_hashes = {name: digest(development/name) for name in
                          (run.RAW, "protocol.json", "verification.json")}
    runtime = run.runtime()
    _runtime_equal(runtime, meta["runtime_before"])
    out.mkdir(parents=True)
    (out/"shards").mkdir()
    config = dict(out=str(out), design=str(args.design.resolve()), registration=str(args.registration.resolve()),
                  selected=meta["selection"]["selected_horizon"], model_key=read(args.registration)["model_key"],
                  cores=args.cores, runtime=runtime, **source_hashes)
    manifest = dict(schema=1, source_data=str(data), phase=meta["phase"], workers=args.workers,
        start_method="spawn", numerical_threads=1, cores=args.cores, selected_horizon=config["selected"],
        expected_requests=total_requests, processed_requests=len(jobs), complete_audit=not probe_only,
        request_census_sha256=full_census_digest, selected_requests_sha256=value_digest(jobs),
        skipped_without_requested_x0=skipped, source_hashes=source_hashes,
        development_data=str(development.resolve()), development_hashes=development_hashes,
        selection_sha256=value_digest(meta["selection"]), model_key=read(args.registration)["model_key"],
        scope="Untimed post-processing only; original measurement and controller sources unchanged.")
    save_new(out/"launch_manifest.json", manifest)
    parts = [jobs[len(jobs)*i//args.workers:len(jobs)*(i+1)//args.workers] for i in range(args.workers)]
    context = multiprocessing.get_context("spawn")
    processes = [context.Process(target=_worker, args=(i, part, config)) for i, part in enumerate(parts)]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
    if any(process.exitcode != 0 for process in processes):
        save_new(out/"failure.json", dict(reason="worker_failure", exitcodes=[p.exitcode for p in processes]))
        raise ValueError("Worker failure; raw shards retained, no passing audit emitted")
    workers, paths = [], []
    for i, part in enumerate(parts):
        directory = out/"shards"/f"worker-{i:02d}"
        evidence = read(directory/"manifest.json")
        path = directory/"records.jsonl.gz"
        validate_worker(evidence, part, i, processes[i].pid, config, path)
        workers.append(evidence)
        paths.append(path)
    result_path = out/("probe_input.jsonl.gz" if probe_only else "same_input.jsonl.gz")
    checked = merge_shards(jobs, paths, result_path, config["selected"], config["model_key"])
    comparison = compare_prefix(serial_prefix, result_path, args.prefix_lines, out/"serial_prefix_snapshot.jsonl.gz")
    save_new(out/"prefix_comparison.json", comparison)
    run.check_registration(args.registration, args.design)
    after_hashes = {"archive_sha256": digest(data/run.RAW), "protocol_sha256": digest(data/"protocol.json"),
                    "registration_sha256": digest(args.registration), "design_sha256": digest(args.design),
                    "script_sha256": digest(__file__)}
    if source_hashes != after_hashes:
        raise ValueError("Frozen sources or archives changed during audit")
    if development_hashes != {name: digest(development/name) for name in development_hashes}:
        raise ValueError("Development selection evidence changed during audit")
    _runtime_equal(run.runtime(), runtime)
    checked["passed"] &= comparison["passed"]
    checked.update(archive_sha256=source_hashes["archive_sha256"], audit_sha256=digest(result_path))
    check_path = out/("probe_check.json" if probe_only else "same_input_check.json")
    if probe_only:
        checked.update(complete_audit=False, source_expected_requests=total_requests,
                       scope="Serial-prefix probe only; cannot admit a complete study report")
    save_new(check_path, checked)
    save_new(out/"manifest.json", manifest | dict(passed=checked["passed"], workers_evidence=workers,
        audit_sha256=checked["audit_sha256"], check_sha256=digest(check_path),
        prefix_comparison=comparison, final_source_hashes=after_hashes))
    if not checked["passed"]:
        raise ValueError("Audit or serial-prefix mismatch; no positive equivalence claim")
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    for action, help_text in (("run", "Write a separate complete post-processing audit"),
                              ("probe", "Audit only the first prefix; no complete-study check emitted")):
        sub = actions.add_parser(action, help=help_text)
        for name in ("data", "out", "design", "registration", "serial-prefix"):
            sub.add_argument("--"+name, type=Path, required=True)
        sub.add_argument("--development-data", type=Path)
        sub.add_argument("--workers", type=int, default=8)
        sub.add_argument("--cores", type=lambda value: [int(item) for item in value.split(",")],
                         help="One Linux CPU per worker, e.g. 0,1,2,3,4,5,6,7; audit only")
        sub.add_argument("--prefix-lines", type=int, choices=(96, 192), default=192)
    compare = actions.add_parser("compare-prefix", help="Compare every field in the serial readable prefix")
    compare.add_argument("--serial-prefix", type=Path, required=True)
    compare.add_argument("--candidate", type=Path, required=True)
    compare.add_argument("--prefix-lines", type=int, choices=(96, 192), default=192)
    compare.add_argument("--out", type=Path, help="New comparison JSON; never overwrite")
    args = parser.parse_args()
    if args.action in ("run", "probe"):
        result = run_parallel(args)
    else:
        result = compare_prefix(args.serial_prefix, args.candidate, args.prefix_lines)
        if args.out:
            save_new(args.out, result)
        if not result["passed"]:
            print(json.dumps(result, indent=2), flush=True)
            raise SystemExit("Serial prefix is insufficient or differs; comparison rejected")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
