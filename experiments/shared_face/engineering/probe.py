"""Six-pass engineering admission; immutable AVX baseline versus shared faces.

The coordinator alone schedules execution on soar after preceding work ends.
Only this independent engineering directory is written. Raw failures, repeated
inputs, failed witness trials and every observed latency remain in the record.
"""
import argparse
from collections import Counter, defaultdict
import gc
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

from experiments.refinement_latency.engineering.native_profile import ROOT, digest, read, snapshot_sources, write
from experiments.dispatch_latency.engineering.probe import Client as PreviousClient

HERE = Path(__file__).resolve().parent
ARMS = ("baseline", "shared_face")
PASSES = 6
MATRIX_REDUCTION = .10


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_hash(value):
    import hashlib
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def schedule(count=48):
    return [{"pass": p+1, "fixture": i, "arms": list(ARMS if (i+p)%2 == 0 else ARMS[::-1])}
            for p in range(PASSES)
            for i in (range(count) if p%2 == 0 else reversed(range(count)))]


def engineering_sources():
    paths = [p for p in HERE.parent.rglob("*") if p.is_file() and
             p.suffix in (".py", ".c", ".h") and not p.name.startswith("._")]
    paths.append(HERE/"protocol.md")
    paths += [ROOT/"experiments/dispatch_latency/engineering/probe.py",
              ROOT/"experiments/refinement_latency/engineering/native_profile.py",
              ROOT/"experiments/refinement_latency/engineering/qp_dual_probe.py",
              ROOT/"experiments/first_tick/engineering/formal_diagnose.py",
              ROOT/"experiments/execution_tail/engineering/formal_diagnose.py"]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(set(paths))}


def fixtures(source):
    archive = source/"observations.jsonl.gz"
    source_registration, source_summary = read(source/"registration.json"), read(source/"summary.json")
    sha = digest(archive)
    if source_summary["raw_sha256"] != sha or not source_summary["numerical_admission"]:
        raise ValueError("Original development engineering archive is changed or numerically unverified")
    if source_summary["registration_sha256"] != digest(source/"registration.json"):
        raise ValueError("Original development registration changed")
    samples = []
    with gzip.open(archive, "rt") as stream:
        for i in range(48):
            try:
                row = json.loads(next(stream))
            except StopIteration as exc:
                raise ValueError("Missing original development fixture") from exc
            if row["pass"] != 1 or row["fixture"] != i:
                raise ValueError("Original archive does not start with its declared 48-fixture pass")
            sample = row["sample"]
            restored = {key: sample["source_plan"][key] for key in
                        ("state", "previous_controls", "elapsed_stages")}
            if value_hash(restored) != sample["restored_input_sha256"]:
                raise ValueError("Complete archived observation/control-history hash changed")
            samples.append(sample)
    starts = set(source_registration["source"]["original_starts"])
    observed = [(s["start_id"], s["condition"], s["cycle"]) for s in samples]
    expected = {(s, condition, cycle) for s in starts
                for condition in ("nominal", "gust") for cycle in (0, 7, 19)}
    if (len(starts) != 8 or len(observed) != len(set(observed)) or set(observed) != expected or
            any(s["cohort"] != "development" for s in samples)):
        raise ValueError("Expected exactly the original eight development starts × two conditions × three cycles")
    return samples, {"directory": str(source.resolve()), "archive_sha256": sha,
        "registration_sha256": digest(source/"registration.json"),
        "summary_sha256": digest(source/"summary.json"),
        "original_starts": sorted(starts), "samples_sha256": value_hash(samples),
        "fixtures": [{key: s[key] for key in s if key != "source_plan"} for s in samples]}


class Client(PreviousClient):
    def __init__(self, arm, spec, generated, config, mode="paces"):
        self.arm = arm
        environment = os.environ.copy() | spec["env"]
        environment["PYTHONPATH"] = str(ROOT)+os.pathsep+environment.get("PYTHONPATH", "")
        generated.mkdir(parents=True, exist_ok=True)
        self.log = (generated/"worker.log").open("w")
        self.process = subprocess.Popen([spec["python"], "-u", "-m",
            "experiments.shared_face.engineering.probe", "--worker"],
            cwd=ROOT, env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        self.metadata = self.call({"action": "initialize", "arm": arm, "mode": mode,
                                  "config": config, "generated": str(generated)})

    def close(self):
        result = None
        if self.process.poll() is None:
            result = self.call({"action": "close"})
        self.process.wait(timeout=10)
        self.log.close()
        return result


def worker():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    import numpy as np
    from experiments.dispatch_latency import controller as baseline
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot, solver_stats
    active = None
    for line in sys.stdin:
        stop = False
        try:
            message = json.loads(line)
            if message["action"] == "initialize":
                if not gc.isenabled():
                    raise ValueError("Normal GC must remain enabled")
                if message["arm"] not in (*ARMS, "full"):
                    raise ValueError("Unregistered engineering arm")
                verify_runtime("AVX")
                if message["arm"] == "shared_face":
                    from . import controller as implementation
                else:
                    implementation = baseline
                if message["config"] != baseline.DISPATCH_CONFIG:
                    raise ValueError("The complete frozen dispatch configuration must be retained")
                active = implementation.make_controller(message["mode"], message["config"], Path(message["generated"]))
                result = {"metadata": active.metadata, "options": options_snapshot(active),
                    "runtime": verify_runtime("AVX", require_loaded=True),
                    "affinity": sorted(os.sched_getaffinity(0)), "gc_enabled": gc.isenabled(),
                    "gc_threshold": gc.get_threshold(),
                    "threads": {key: os.environ.get(key) for key in
                                ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
            elif message["action"] == "request":
                source = message["source"]
                active.reset()
                active.previous = (None if source["previous_controls"] is None else
                                   np.array(source["previous_controls"], dtype=float))
                record = timer.timed_request(active, source["state"], source["elapsed_stages"])
                result = {"record": record, "stats": solver_stats(active, record, safe_json)}
            elif message["action"] == "close":
                result = {"runtime_after": verify_runtime("AVX", require_loaded=True)}
                stop = True
            else:
                raise ValueError("Unknown engineering action")
            reply = {"ok": True, "result": safe_json(result)}
        except Exception as exc:
            reply = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        output.write(json.dumps(reply, allow_nan=False, separators=(",", ":"))+"\n")
        if stop:
            break


def bound_work(record):
    """Count entire attempts; nested fallback counts are already in top-level totals."""
    traces = record.get("search_trace", [])
    calls = [c for t in traces for c in t.get("bound_evaluations", [])]
    failures = [error for t in traces for error in t.get("certificate_failures", [])]
    result = {"free_forward_stages": 0, "shared_forward_stages": 0, "riccati_stages": 0,
        "free_backward_stages": 0, "shared_backward_stages": 0,
        "free_terminal_factorizations": 0, "shared_terminal_factorizations": 0,
        "free_original_box_dual_evaluations": 0, "shared_original_box_dual_evaluations": 0,
        "riccati_solves": 0, "free_forward_attempts": 0, "shared_attempts": 0,
        "shared_trial_ns": 0, "shared_trial_with_fallback_ns": 0, "original_fallback_ns": 0,
        "shared_error_trial_ns": 0, "all_work_known": "error" not in record and not failures,
        "certificate_failures": failures, "calls": []}
    for c in calls:
        free, shared = c.get("forward_counters", {}), c.get("shared_face_counters", {})
        for short, label in ((free, "free"), (shared, "shared")):
            for key in ("forward_stages", "backward_stages", "terminal_factorizations", "original_box_dual_evaluations"):
                result[label+"_"+key] += short.get(key, 0)
        for key in ("riccati_solves", "riccati_stages"):
            result[key] += c.get(key, 0)
        trial = c.get("shared_face_ns", 0)
        fallback = c.get("shared_face_fallback_diagnostics") or {}
        result["free_forward_attempts"] += c.get("forward_attempts", 0)
        result["shared_attempts"] += c.get("shared_face_attempts", 0)
        result["shared_trial_ns"] += trial
        result["original_fallback_ns"] += fallback.get("wall_ns", 0)
        if c.get("shared_face_fallback_targets"):
            result["shared_trial_with_fallback_ns"] += trial
        if c.get("shared_face_error") or any(code == 3 for code in c.get("shared_face_status", [])):
            result["shared_error_trial_ns"] += trial
        # A caught free-forward exception can leave an empty counter map even
        # when the subsequent Riccati fallback succeeds. Its unknown attempted
        # work must not be credited as a zero-stage optimization.
        if (not c.get("shared_face_work_known", True) or c.get("forward_error") or
                fallback.get("forward_error")):
            result["all_work_known"] = False
        result["calls"].append({key: value for key, value in c.items() if
            key.startswith("shared_face_") or key in ("horizons", "kind", "status", "forward_error", "forward_status",
            "forward_counters", "forward_attempts", "forward_ns", "riccati_solves", "riccati_stages",
            "riccati_solves_by_horizon", "riccati_stages_by_horizon", "wall_ns")})
    result["matrix_stages"] = result["free_forward_stages"]+result["shared_forward_stages"]+result["riccati_stages"]
    result["counter_scope"] = "Scheduled matrix/backward coverage, including fallback; failed factors can stop early. Unknown exception work rejects stage admission. No duplicate sum of nested fallback totals."
    return result


def performance_admission(groups, records):
    lookup = {(g["pass"], g["arm"]): g for g in groups}
    checks, comparisons = {}, []
    for p in range(1, PASSES+1):
        old, new = lookup[(p, "baseline")], lookup[(p, "shared_face")]
        for label, field in (("all", "wall_ms"), ("first", "first_wall_ms")):
            a, b = old[field]["p95"], new[field]["p95"]
            checks[f"pass_{p}_{label}_p95_nonincreasing"] = a is not None and b is not None and b <= a
            comparisons.append({"pass": p, "population": label, "baseline_p95_ms": a,
                "candidate_p95_ms": b, "delta_ms": None if a is None or b is None else b-a})
        checks[f"pass_{p}_first_above_5_nonincreasing"] = new["first_requests_above_5_ms"] <= old["first_requests_above_5_ms"]
    reductions = []
    for label in ("all", "first"):
        population = records if label == "all" else [r for r in records if r["cycle"] == 0]
        totals = {arm: sum(r["bound_work"]["matrix_stages"] for r in population if r["arm"] == arm) for arm in ARMS}
        old, new = totals["baseline"], totals["shared_face"]
        known = all(r["bound_work"]["all_work_known"] for r in population)
        reduction = 1.-new/old if old else None
        passed = known and old > 0 and 10*new <= 9*old
        checks[label+"_matrix_stages_at_least_10_percent_lower"] = passed
        reductions.append({"population": label, "matrix_stages": totals, "all_work_known": known,
                           "reduction_fraction": reduction, "threshold": MATRIX_REDUCTION, "passed": passed})
    return {"checks": checks, "passed": all(checks.values()), "p95_comparisons": comparisons,
            "matrix_stage_reductions": reductions}


def summarize(out):
    from experiments.execution_tail import audit
    from experiments.dispatch_latency.audit_policy import acceptance, verify_nonlinear_queue
    from experiments.first_tick.engineering import formal_diagnose as diagnostic
    from experiments.first_tick.run import timing_valid
    registration = read(out/"registration.json")
    completion = read(out/"completion.json")
    if (completion["registration_sha256"] != digest(out/"registration.json") or
            completion["raw_sha256"] != digest(out/"observations.jsonl.gz") or
            completion["full_raw_sha256"] != digest(out/"full_audit.jsonl.gz")):
        raise ValueError("Engineering raw evidence or registration changed")
    full = {}; full_options = read(out/"full_metadata.json")
    with gzip.open(out/"full_audit.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["fixture"] in full:
                raise ValueError("Duplicate exhaustive Full fixture")
            full[row["fixture"]] = row
    records, groups_input, differences, full_checks, quality = [], defaultdict(list), [], [], []
    seen, hashes, observed = set(), defaultdict(dict), []
    paired = defaultdict(list)
    with gzip.open(out/"observations.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            identity = row["pass"], row["fixture"]
            if identity in seen or set(row["outputs"]) != set(ARMS):
                raise ValueError("Duplicate fixture/pass or wrong engineering arms")
            seen.add(identity); observed.append({key: row[key] for key in ("pass", "fixture", "arms")})
            sample = row["sample"]
            expected_sample = registration["fixtures"][row["fixture"]]
            if value_hash(sample) != expected_sample["complete_sample_sha256"]:
                raise ValueError("Measured sample differs from complete registered fixture")
            source = sample["source_plan"]
            restored_hash = value_hash({key: source[key] for key in ("state", "previous_controls", "elapsed_stages")})
            if restored_hash != sample["restored_input_sha256"]:
                raise ValueError("Restored input hash changed")
            if full[row["fixture"]]["input_sha256"] != restored_hash:
                raise ValueError("Exhaustive Full did not receive the same complete input")
            outputs = {arm: row["outputs"][arm]["record"] for arm in ARMS}
            old_quality = acceptance(outputs["baseline"])
            new_quality = acceptance(outputs["shared_face"])
            quality.append({"pass": row["pass"], "fixture": row["fixture"],
                "baseline": old_quality, "candidate": new_quality,
                "new_invalid": old_quality["contract_passed"] and not new_quality["contract_passed"],
                "lost_convergence": old_quality["native_kkt_converged"] and not new_quality["native_kkt_converged"]})
            differences.append({"pass": row["pass"], "fixture": row["fixture"],
                "comparison": audit.compare(outputs["baseline"], outputs["shared_face"]),
                "residuals": audit.numeric_difference(outputs["baseline"].get("residuals"), outputs["shared_face"].get("residuals"))})
            compact = {}
            for arm, record in outputs.items():
                if not timing_valid(record) or not isinstance(record.get("wall_ns"), (int, float)) or record["wall_ns"] < 0:
                    raise ValueError("Every request, including failures, must retain complete timing")
                verify_nonlinear_queue(source["state"], record)
                hashes[(row["fixture"], arm)][row["pass"]] = audit.output_hash(record)
                comparison = audit.compare(full[row["fixture"]]["full"]["record"], record, full_reference=True)
                full_checks.append({"pass": row["pass"], "fixture": row["fixture"], "arm": arm,
                    "comparison": comparison,
                    "residuals": audit.numeric_difference(full[row["fixture"]]["full"]["record"].get("residuals"), record.get("residuals"))})
                context = {"order": "pass_"+str(row["pass"]), "pass": row["pass"], "fixture": row["fixture"],
                    "arm": arm, "mode": arm, "input_sha256": restored_hash,
                    **{key: sample[key] for key in ("case_id", "start_id", "condition", "cycle")}}
                item = diagnostic.compact(record, context)
                item.update(bound_work=bound_work(record), solver_stats=row["outputs"][arm]["stats"],
                            rpc_roundtrip_ns=row["outputs"][arm]["roundtrip_ns"])
                compact[arm] = item; records.append(item); groups_input[(row["pass"], arm)].append(item)
            paired[row["pass"]].append(diagnostic.previous.paired(compact["shared_face"], compact["baseline"]))
    groups = []
    for (p, arm), rows in sorted(groups_input.items()):
        group = diagnostic.previous.group_summary(rows, {"pass": p, "arm": arm})
        work_keys = [key for key, value in rows[0]["bound_work"].items() if isinstance(value, (int, float)) and key != "all_work_known"]
        group["bound_work_totals"] = {key: sum(r["bound_work"][key] for r in rows) for key in work_keys}
        group["bound_work_all_known"] = all(r["bound_work"]["all_work_known"] for r in rows)
        groups.append(group)
    repeat = [{"fixture": i, "arm": arm, "hashes": h,
               "matched": set(h) == set(range(1, PASSES+1)) and len(set(h.values())) == 1}
              for (i, arm), h in sorted(hashes.items())]
    options = [registration["metadata"][arm]["options"] for arm in ARMS]+[full_options["options"]]
    source_unchanged = (all(digest(ROOT/name) == sha for name, sha in registration["sources"].items()) and
                        engineering_sources() == registration["engineering_sources"])
    expected = {(p, i) for p in range(1, PASSES+1) for i in range(48)}
    checks = {"complete_timed_census": seen == expected and len(records) == 576,
        "registered_balanced_schedule": registration["schedule"] == schedule(48),
        "exact_observation_schedule": observed == registration["schedule"],
        "complete_full_census": set(full) == set(range(48)),
        "options_equal": all(o == options[0] for o in options),
        "sources_unchanged": source_unchanged and completion["sources_unchanged"],
        "runtime_unchanged": completion["runtime_unchanged"],
        "every_arm_repeated_outputs_identical": len(repeat) == 96 and all(r["matched"] for r in repeat),
        "original_acceptance_contract": all(q[side]["contract_passed"] for q in quality for side in ("baseline", "candidate")),
        "no_new_invalid_or_lost_convergence": all(not q["new_invalid"] and not q["lost_convergence"] for q in quality),
        "new_full_paces_bitwise": all(r["comparison"].get("bitwise") and r["residuals"].get("bitwise") for r in full_checks if r["arm"] == "shared_face"),
        "baseline_full_paces_bitwise": all(r["comparison"].get("bitwise") and r["residuals"].get("bitwise") for r in full_checks if r["arm"] == "baseline"),
        "all_exclusions_checked": all(r["comparison"].get("conclusive") and r["comparison"].get("exclusion_audit", {}).get("failed") == 0 for r in full_checks)}
    performance = performance_admission(groups, records)
    result = {"scope": __doc__, "protocol_sha256": registration["engineering_sources"][str((HERE/"protocol.md").relative_to(ROOT))],
        "registration_sha256": digest(out/"registration.json"), "raw_sha256": completion["raw_sha256"],
        "full_raw_sha256": completion["full_raw_sha256"], "numerical_checks": checks,
        "numerical_admission": all(checks.values()), "performance_admission": performance,
        "admitted": all(checks.values()) and performance["passed"], "groups": groups,
        "quality": quality, "main_output_differences": differences, "full_audit": full_checks,
        "repeat_identity": repeat, "requests": records,
        "paired_components": [diagnostic.previous.paired_summary(paired[p], "pass_"+str(p)) for p in range(1, PASSES+1)]}
    write(out/"summary.json", result)
    return result


def run(args):
    if args.out.exists():
        raise FileExistsError(args.out)
    samples, source = fixtures(args.source)
    sources = snapshot_sources(args.registration)
    config = read(args.registration)["config"]
    extras = engineering_sources()
    specification = read(args.runtimes)
    spec = specification["current"]
    runtime_file = Path(spec["env"]["DISPATCH_RUNTIME_MANIFEST"])
    runtime_sha, dependencies_sha = digest(runtime_file), digest(Path(spec["dependency_manifest"]))
    runtime_spec_sha = digest(args.runtimes)
    args.out.mkdir(parents=True)
    active, closed = {}, {}
    try:
        for arm in ARMS:
            active[arm] = Client(arm, spec, args.generated/arm, config)
        metadata = {arm: client.metadata for arm, client in active.items()}
        if metadata[ARMS[0]]["options"] != metadata[ARMS[1]]["options"]:
            raise ValueError("Generated numerical options differ")
        if any(len(m["affinity"]) != 1 or not m["gc_enabled"] or any(v != "1" for v in m["threads"].values()) for m in metadata.values()):
            raise ValueError("Require a pinned single CPU, one numerical thread, and normal GC")
        if metadata[ARMS[0]]["affinity"] != metadata[ARMS[1]]["affinity"]:
            raise ValueError("Both workers must use the same CPU")
        write(args.out/"registration.json", {"sources": sources, "engineering_sources": extras,
            "source": source, "config": config, "current_runtime": spec,
            "runtime_spec_sha256": runtime_spec_sha, "runtime_manifest_sha256": runtime_sha,
            "dependency_manifest_sha256": dependencies_sha, "metadata": metadata,
            "fixtures": [{"fixture": i, "complete_sample_sha256": value_hash(s),
                          "input_sha256": s["restored_input_sha256"]} for i, s in enumerate(samples)],
            "schedule": schedule(48), "host": platform.node(), "platform": platform.platform(),
            "created_unix_ns": time.time_ns(), "physical_episodes": 0,
            "timing_boundary": "Original complete timed_request within serial persistent worker; RPC separately archived",
            "performance_threshold": {"matrix_stage_reduction": MATRIX_REDUCTION, "passes": PASSES,
                                      "all_and_first_p95": "nonincreasing in every pass", "first_above_5": "nonincreasing in every pass"}})
        with gzip.open(args.out/"observations.jsonl.gz", "wt", compresslevel=6) as stream:
            for number, task in enumerate(schedule(48)):
                sample = samples[task["fixture"]]
                outputs = {arm: active[arm].request(sample["source_plan"]) for arm in task["arms"]}
                stream.write(canonical(task | {"sample": sample, "outputs": outputs})+"\n")
                stream.flush()
                if (number+1)%48 == 0:
                    print(f"shared-face engineering {number+1}/288 paired rows", flush=True)
        for arm, client in active.items():
            closed[arm] = client.close()
        active.clear()
        full = Client("full", spec, args.generated/"full_audit", config, mode="full")
        active["full"] = full
        write(args.out/"full_metadata.json", full.metadata)
        with gzip.open(args.out/"full_audit.jsonl.gz", "wt", compresslevel=6) as stream:
            for i, sample in enumerate(samples):
                result = full.request(sample["source_plan"])
                stream.write(canonical({"fixture": i, "input_sha256": sample["restored_input_sha256"], "full": result})+"\n")
                stream.flush()
        closed["full"] = full.close()
        active.clear()
    finally:
        for arm, client in active.items():
            try:
                closed[arm] = client.close()
            except Exception as exc:
                write(args.out/(arm+"_close_failure.json"), {"error": str(exc), "traceback": traceback.format_exc()})
    unchanged = snapshot_sources(args.registration) == sources and engineering_sources() == extras
    runtime_unchanged = (digest(runtime_file) == runtime_sha and digest(Path(spec["dependency_manifest"])) == dependencies_sha and
                         digest(args.runtimes) == runtime_spec_sha and all(v.get("runtime_after") for v in closed.values()))
    write(args.out/"completion.json", {"sources_unchanged": unchanged, "runtime_unchanged": bool(runtime_unchanged),
        "registration_sha256": digest(args.out/"registration.json"), "raw_sha256": digest(args.out/"observations.jsonl.gz"),
        "full_raw_sha256": digest(args.out/"full_audit.jsonl.gz"), "worker_close_attestations": closed})
    result = summarize(args.out)
    print(json.dumps({"numerical_checks": result["numerical_checks"], "performance": result["performance_admission"],
                      "admitted": result["admitted"]}, indent=2))
    if not result["admitted"]:
        raise SystemExit(2)


def self_test():
    rows = schedule()
    assert len(rows) == 288
    for i in range(48):
        matched = [r for r in rows if r["fixture"] == i]
        assert Counter(tuple(r["arms"]) for r in matched) == {ARMS: 3, ARMS[::-1]: 3}
    assert [r["fixture"] for r in rows[48:96]] == list(reversed(range(48)))
    known = bound_work({"search_trace": [{"bound_evaluations": [{"forward_counters": {"forward_stages": 60},
        "riccati_stages": 45, "shared_face_counters": {"forward_stages": 60}, "shared_face_ns": 100,
        "shared_face_fallback_targets": [45], "shared_face_fallback_diagnostics": {"wall_ns": 200, "riccati_stages": 45},
        "shared_face_work_known": True}]}]})
    assert known["matrix_stages"] == 165 and known["shared_trial_with_fallback_ns"] == 100
    assert known["original_fallback_ns"] == 200
    unknown = bound_work({"search_trace": [{"certificate_failures": ["failure"], "bound_evaluations": []}]})
    assert not unknown["all_work_known"]
    for failed in ({"forward_error": "caught forward failure", "forward_counters": {}, "riccati_stages": 45},
                   {"shared_face_work_known": True, "shared_face_fallback_diagnostics":
                       {"forward_error": "caught retry failure", "forward_counters": {}, "riccati_stages": 45}}):
        unknown = bound_work({"search_trace": [{"bound_evaluations": [failed]}]})
        assert not unknown["all_work_known"]
    groups = [{"pass": p, "arm": arm, "wall_ms": {"p95": 4.}, "first_wall_ms": {"p95": 4.},
               "first_requests_above_5_ms": 0} for p in range(1, 7) for arm in ARMS]
    records = [{"arm": arm, "cycle": 0, "bound_work": {"matrix_stages": 100 if arm == "baseline" else 90,
                "all_work_known": True}} for arm in ARMS]
    assert performance_admission(groups, records)["passed"]
    groups[-1]["wall_ms"]["p95"] = 4.0000000001
    assert not performance_admission(groups, records)["passed"]
    groups[-1]["wall_ms"]["p95"] = 4.
    records[-1]["bound_work"]["all_work_known"] = False
    assert not performance_admission(groups, records)["passed"]
    print("shared-face schedule, complete fallback work, unknown-work and strict performance gates: OK")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--summarize", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT/"experiments/dispatch_latency/engineering/soar_results")
    for name in ("registration", "runtimes", "generated", "out"):
        parser.add_argument("--"+name, type=Path)
    args = parser.parse_args()
    if args.worker:
        worker()
    elif args.self_test:
        self_test()
    elif args.summarize:
        result = summarize(args.summarize)
        print(json.dumps({"numerical_checks": result["numerical_checks"],
                          "performance": result["performance_admission"], "admitted": result["admitted"]}, indent=2))
        if not result["admitted"]:
            raise SystemExit(2)
    else:
        if any(getattr(args, name) is None for name in ("registration", "runtimes", "generated", "out")):
            parser.error("Supply --registration, --runtimes, --generated and --out")
        run(args)


if __name__ == "__main__":
    main()
