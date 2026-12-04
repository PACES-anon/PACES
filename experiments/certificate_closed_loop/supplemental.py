"""Additive replay after the retained accumulated-rollout checker mismatch.

The 661 measured sources and the original failed verdict remain immutable.
Native whole-queue replay is exact; the independent Python model is checked at
every archived transition at its unchanged tolerance. Physical integration,
delivery, installation, termination, success and cost use the frozen verifier.
No controller or solver is called and no measurement is rerun.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gzip
import hashlib
import json
import os
from pathlib import Path
from types import FunctionType, SimpleNamespace
import traceback

import numpy as np

from experiments.algorithm_latency.engineering import costate_development as original
from experiments.fixed_nmpc.run import safe_json
from experiments.runtime_tail.native_backend import NativeFlight
from . import run, supplemental_queue as queue_check

ROOT, HERE = run.ROOT, Path(__file__).resolve().parent
read, write, digest = run.read, run.write, run.digest
NEW_FILES = ("supplemental.py", "supplemental_queue.py")
THRESHOLDS = {"native": "bitwise binary64; exact flags/counts",
              "python_local_rtol": queue_check.RTOL, "python_local_atol": queue_check.ATOL,
              "physical_state_rtol": 0., "physical_state_atol": 2e-10,
              "physical_cost_rtol": 2e-13, "physical_cost_atol": 2e-8,
              "native_kkt_tolerance": queue_check.backend.TOL,
              "motor_repair_cap": queue_check.backend.MAX_CORRECTION}
SCOPE = ("Supplementary finite-precision replay evidence. The original accumulated Python-rollout failure is retained, "
         "not relabelled as passed. Full native output is bitwise replayed and the independent Python model checks every "
         "stored transition at its original tolerance. Frozen physical replay retains its original state/cost tolerances "
         "and every delivery, installation, termination, success and violation check. No timing, solver, constraint or certificate change.")


def canonical(value):
    return json.dumps(safe_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def source_hashes():
    return {str((HERE/name).relative_to(ROOT)): digest(HERE/name) for name in NEW_FILES}


def source_evidence(data):
    """Bind the failed legacy report and record missing proofs as missing."""
    data = Path(data)
    completion = read(data/"completion.json")
    if (completion.get("run_completed") is not True or completion.get("error") is not None
            or completion.get("sources_unchanged") is not True or completion.get("runtime_unchanged") is not True
            or completion.get("registration_sha256") != digest(data/"registration.json")):
        raise ValueError("Original physical completion/registration integrity failed")
    for name, expected in completion["files"].items():
        path = (data/name).resolve()
        if (Path(name).is_absolute() or not path.is_relative_to(data.resolve())
                or not path.is_file() or digest(path) != expected):
            raise ValueError("Original completion file binding failed: "+name)
    paths = set(completion["files"]) | {"completion.json", "validation.json"}
    absent = []
    for kind in ("immediate", "measured"):
        name = kind+"/verification.json"
        if (data/name).is_file():
            paths.add(name)
        else:
            absent.append(name)
    return {"files": {name: digest(data/name) for name in sorted(paths)}, "absent": absent}


def native_binding(native, data):
    checks = {}
    for kind in ("immediate", "measured"):
        setup = read(Path(data)/kind/"setup.json")
        for arm in run.MODES:
            checks[kind+"/"+arm] = native.metadata == setup[arm]["native"]
    return checks


def records_digest(path):
    value = hashlib.sha256()
    count = 0
    with gzip.open(path, "rt") as stream:
        for line in stream:
            value.update((canonical(json.loads(line))+"\n").encode())
            count += 1
    return value.hexdigest(), count


def replay_cohort(hop, data, native, *, record_sink=None):
    """Run unchanged physical-verifier bytecode with an additive queue checker.

    The archive iterator only observes episode labels and yields the identical
    records. The writer is disabled in a private globals dictionary. Queue
    failures are recorded and prevent the final gate, but are not allowed to
    hide later physical observations by ending this independent replay early.
    """
    data = Path(data)
    context, counts, failures, legacy_failures = {}, Counter(), [], []
    record_hash = hashlib.sha256()
    maximum_local = maximum_ratio = maximum_input_difference = 0.

    def rows(directory):
        for index, episode in enumerate(run.load_episodes(directory)):
            context.clear()
            context.update({"episode_index": index, **{k: episode.get(k) for k in
                           ("kind", "case_id", "start_id", "condition", "phase", "mode", "budget_ms")}})
            yield episode

    def check(state, plan, mode):
        nonlocal maximum_local, maximum_ratio, maximum_input_difference
        # The physical verifier has already checked its observed state against
        # this archived controller input at its unchanged 2e-10 tolerance.
        exact = np.asarray(plan["state"], dtype=float)
        input_delta = float(np.max(np.abs(np.asarray(state, dtype=float)-exact)))
        maximum_input_difference = max(maximum_input_difference, input_delta)
        try:
            detail = queue_check.check_queue(native, exact, plan, mode)
        except Exception as exc:
            detail = {"verified": False, "checks": {"checker_returned": False},
                "errors": [{"error_type": type(exc).__name__, "error": str(exc)}],
                "failed_planner_return": "error" in plan, "transitions_checked": 0,
                "legacy": {"checked": False, "passed": None}, "legacy_mismatch": False}
        label = dict(context) | {"cycle": plan["cycle"], "delivery_status": plan["delivery_status"],
            "T": plan.get("T"), "source_plan_sha256": value_hash(plan),
            "source_input_bitwise": np.asarray(state, dtype=np.float64).tobytes() == exact.tobytes(),
            "source_input_max_abs_difference": input_delta}
        entry = label | {"audit": detail}
        encoded = (canonical(entry)+"\n").encode()
        record_hash.update(encoded)
        if record_sink is not None:
            record_sink.write(encoded.decode())
        counts["requests"] += 1
        counts["verified_requests"] += bool(detail["verified"])
        counts["failed_planner_returns"] += bool(detail["failed_planner_return"])
        counts["usable_queue_checks"] += not detail["failed_planner_return"]
        counts["transitions_checked"] += detail["transitions_checked"]
        counts["legacy_checked"] += bool(detail["legacy"]["checked"])
        counts["legacy_mismatches"] += bool(detail["legacy_mismatch"])
        counts["source_input_bitwise"] += label["source_input_bitwise"]
        for name, passed in detail["checks"].items():
            counts["check/"+name+"/total"] += 1
            counts["check/"+name+"/failed"] += not passed
        if not detail["verified"]:
            failures.append(label | {"checks": detail["checks"], "errors": detail["errors"]})
        if detail["legacy_mismatch"]:
            legacy_failures.append(label | {"error": detail["legacy"].get("error")})
        maximum_local = max(maximum_local, detail.get("max_local_defect") or 0.)
        maximum_ratio = max(maximum_ratio, detail.get("max_local_tolerance_ratio") or 0.)

    verify = original.verify
    isolated = FunctionType(verify.__code__, verify.__globals__ | {
        "frozen": SimpleNamespace(archive_rows=rows), "check_queue": check,
        "write": lambda *_args: None}, verify.__name__, verify.__defaults__, verify.__closure__)
    error = None
    try:
        physical = isolated(Path(hop), data)
    except Exception as exc:
        physical = {"verified": False, "complete": False}
        error = {"error": str(exc), "traceback": traceback.format_exc()}
    return {"physical_replay": physical, "physical_error": error,
        "queue_audit": {"verified": bool(counts["requests"] and counts["verified_requests"] == counts["requests"]),
                        "counts": dict(counts), "failures": failures, "legacy_mismatches": legacy_failures,
                        "maximum_local_defect": maximum_local, "maximum_local_tolerance_ratio": maximum_ratio,
                        "maximum_source_input_difference": maximum_input_difference,
                        "records_sha256": record_hash.hexdigest()}}


def report(data, out, hop, *, save=False):
    """Rebuild supplementary evidence on the original pinned native platform."""
    data, out, hop = Path(data), Path(out), Path(hop)
    reg = run.check_registration(data)
    if reg["smoke"]:
        raise ValueError("Supplementary formal replay requires all 960 original episodes")
    registered = read(out/"registration.json")
    environment = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    if environment != registered["thread_environment"] or set(environment.values()) != {"1"}:
        raise ValueError("Require the original single-thread BLAS environment for supplementary replay")
    if (registered["supplemental_source_hashes"] != source_hashes()
            or registered["source_evidence"] != source_evidence(data)
            or registered["original_sources"] != reg["sources"]
            or registered["hop_systems_sha256"] != digest(hop/"systems.py")
            or registered["thresholds"] != THRESHOLDS):
        raise ValueError("Supplementary source, legacy records, HOP model or threshold binding changed")
    library = Path(registered["native_library_path"])
    if not library.is_file() or digest(library) != registered["native_metadata"]["library_sha256"]:
        raise ValueError("Original-platform native validation library missing or changed; report may not silently rebuild it")
    native = NativeFlight(Path(registered["native_generated"]), pointer_mode="address", output_mode="arrays")
    native_checks = native_binding(native, data)
    runtime = native.metadata == registered["native_metadata"] and all(native_checks.values())
    if not runtime:
        raise ValueError("Supplementary validation requires the exact recorded native binary, compiler and platform")
    legacy = read(data/"validation.json")
    cohorts, raw_files, records_counts = {}, {}, {}
    for kind in ("immediate", "measured"):
        directory = data/kind
        census = run.check_episode_census(directory, reg, kind)
        workers = run.native_worker_checks(read(directory/"setup.json"), read(directory/"close_metadata.json"), reg)
        path = out/(kind+"_requests.jsonl.gz")
        if save:
            if path.exists():
                raise FileExistsError("Keep prior supplementary request ledgers; use a fresh output")
            with gzip.open(path, "wt") as stream:
                result = replay_cohort(hop, directory, native, record_sink=stream)
        else:
            result = replay_cohort(hop, directory, native)
        actual_hash, count = records_digest(path)
        bound = actual_hash == result["queue_audit"]["records_sha256"] and count == result["queue_audit"]["counts"]["requests"]
        records_counts[kind] = count
        raw_files[path.name] = digest(path)
        verified = bool(census["complete"] and all(workers.values()) and result["physical_replay"].get("verified")
            and result["physical_replay"].get("complete") and result["queue_audit"]["verified"] and bound)
        cohorts[kind] = {"verified": verified, "census": census, "workers": workers,
                        "request_ledger_bound": bound, **result}
    original_unchanged = registered["source_evidence"] == source_evidence(data)
    checks = {"original_661_sources_unchanged": reg["sources"] == run.source_map(),
        "all_original_artifacts_unchanged": original_unchanged,
        "supplemental_source_hashes_unchanged": registered["supplemental_source_hashes"] == source_hashes(),
        "exact_native_binary_matches_all_eight_workers": runtime,
        "all_960_physical_episodes_replayed": all(c["physical_replay"].get("episodes") == n for c, n in
                                                ((cohorts["immediate"], 192), (cohorts["measured"], 768))),
        "all_independent_queue_checks_and_physical_outcomes": all(c["verified"] for c in cohorts.values()),
        "all_raw_request_ledgers_rebuilt": all(c["request_ledger_bound"] for c in cohorts.values()),
        "original_thresholds_unchanged": registered["thresholds"] == THRESHOLDS}
    summary = {"schema": 1, "verified": all(checks.values()), "complete_physical_validation": all(checks.values()),
        "checks": checks, "cohorts": cohorts, "thresholds": THRESHOLDS,
        "legacy_validation_sha256": digest(data/"validation.json"),
        "legacy_validation_verified": legacy["verified"], "legacy_validation_preserved": original_unchanged,
        "legacy_global_rollout_mismatches": sum(c["queue_audit"]["counts"]["legacy_mismatches"] for c in cohorts.values()),
        "registration_sha256": digest(out/"registration.json"),
        "original_registration_sha256": digest(data/"registration.json"),
        "supplemental_source_hashes": source_hashes(), "native_binding_checks": native_checks,
        "raw_files": raw_files, "records_counts": records_counts, "scope": SCOPE}
    if save:
        if (out/"summary.json").exists():
            raise FileExistsError("Do not overwrite an existing supplementary verdict")
        write(out/"summary.json", summary)
    return summary


def measure(data, out, hop, generated):
    data, out, hop, generated = map(Path, (data, out, hop, generated))
    if out.exists():
        raise FileExistsError("Use a fresh supplementary archive; preserve the failed original campaign")
    reg = run.check_registration(data)
    if reg["smoke"] or reg["expected_episodes"] != 960:
        raise ValueError("The entire registered 960-episode archive is required")
    evidence = source_evidence(data)
    environment = {k: os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    if set(environment.values()) != {"1"}:
        raise ValueError("Set all three BLAS thread environment variables to one before replay")
    native = NativeFlight(generated, pointer_mode="address", output_mode="arrays")
    if not all(native_binding(native, data).values()):
        raise ValueError("Native replay binary differs from the original experiment")
    library = generated.resolve()/("native_"+native.metadata["source_sha256"][:20])/"runtime.so"
    if not library.is_file() or digest(library) != native.metadata["library_sha256"]:
        raise ValueError("Cannot bind the exact native validation library")
    out.mkdir(parents=True)
    declaration = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "supplemental_source_hashes": source_hashes(), "original_sources": reg["sources"],
        "source_evidence": evidence, "hop_systems_sha256": digest(hop/"systems.py"),
        "native_generated": str(generated.resolve()), "native_library_path": str(library),
        "native_metadata": native.metadata, "thresholds": THRESHOLDS,
        "thread_environment": environment,
        "scope": SCOPE}
    write(out/"registration.json", declaration)
    try:
        result = report(data, out, hop, save=True)
    except Exception as exc:
        write(out/"failure.json", {"verified": False, "error": str(exc), "traceback": traceback.format_exc()})
        raise
    write(out/"completion.json", {"verified": result["verified"], "summary_sha256": digest(out/"summary.json"),
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "original_artifacts_unchanged": evidence == source_evidence(data)})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--generated", type=Path)
    args = parser.parse_args()
    if args.action == "measure":
        if args.generated is None:
            parser.error("measure requires --generated")
        result = measure(args.data, args.out, args.hop, args.generated)
    else:
        result = report(args.data, args.out, args.hop, save=False)
        if read(args.out/"summary.json") != result:
            raise ValueError("Supplementary summary differs from full replay")
    print(json.dumps({"verified": result["verified"], "checks": result["checks"],
                      "legacy_global_rollout_mismatches": result["legacy_global_rollout_mismatches"]}))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
