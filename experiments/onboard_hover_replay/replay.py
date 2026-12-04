"""Six-pass, two-arm replay of the 144 immutable Gold-6430 hover inputs.

No plant is advanced and no command is published to hardware. Preparation and
independent re-audit are outside the inherited complete-request timer.
"""
import argparse
from collections import Counter, defaultdict
import csv
import gc
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
REFERENCE = ROOT / "experiments/gc_lifetime_confirmation/rental/audit"
ARMS = ("full", "paces")
PASSES = 6
CROSS_ATOL = CROSS_RTOL = 1e-8  # descriptive only, never a solver/identity tolerance


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def archive():
    from experiments.rental_hover_repeat.frozen_inputs import load_archive
    samples, registration, hashes = load_archive(REFERENCE, historical=True)
    counts = Counter("first" if s["previous_controls"] is None else "later_history_restored" for s in samples)
    if counts != {"first": 48, "later_history_restored": 96} or len({s["input_sha256"] for s in samples}) != 120:
        raise ValueError("Frozen first/later or unique-payload census changed")
    return samples, registration, hashes


def source_manifest():
    """Authoritative source/package whitelist, checked before registration."""
    _, registration, _ = archive()
    sources = dict(registration["provenance"]["sources"])
    if len(sources) != 721:
        raise ValueError("Expected the inherited 721-file source closure")
    for name, expected in sources.items():
        if digest(ROOT / name) != expected:
            raise ValueError("Frozen numerical source changed: " + name)
    extra = [REFERENCE / "inputs.json", REFERENCE / "registration.json",
             ROOT / "experiments/rental_hover_repeat/frozen_inputs.py",
             ROOT / "experiments/numerical_certification/data/registration.json",
             ROOT / "experiments/numerical_certification/data/selection.json",
             ROOT / "scripts/prepare_hop.py", ROOT / "scripts/reproduce_paces.py"]
    extra += list(ROOT.glob("requirements*.txt"))
    extra += [p for p in HERE.iterdir() if p.is_file() and p.suffix in (".py", ".md")]
    for path in extra:
        sources[str(path.relative_to(ROOT))] = digest(path)
    return dict(sorted(sources.items()))


def schedule(count=144):
    for p in range(PASSES):
        for i in (range(count) if p % 2 == 0 else reversed(range(count))):
            yield p, i, (ARMS if (p + i) % 2 == 0 else ARMS[::-1])


def policy():
    return {
        "arms": list(ARMS), "passes": PASSES, "fixtures": 144, "unique_input_hashes": 120,
        "first_per_pass": 48, "later_history_restored_per_pass": 96,
        "schedule": "Alternate ascending/descending fixture order; each fixture sees each two-arm order three times",
        "within_board_comparison": "Complete outputs bitwise, plus strict trace/seed/queue validation; no numerical tolerance substitutes for identity",
        "cross_host_comparison": {"atol": CROSS_ATOL, "rtol": CROSS_RTOL,
            "role": "Descriptive only; exact horizon/shape and bitwise flags plus full-array absolute errors retained. Not an admission gate or a solver tolerance."},
        "timing": "Unchanged first_tick.run.timed_request wall_ns and thread_cpu_ns; all online certification, candidate QPs, SQP, common full-queue validation and in-timer GC included",
        "outside_timer": "Native build/load, active.reset and recorded-history restoration, RPC/serialization, independent Python re-audit; explicit worker reference cleanup occurs after reply for both arms",
        "first_definition": "previous_controls is None; controller/native libraries already loaded. Not process cold boot.",
        "later_definition": "Recorded complete command history restored independently before each call; not a continuously executing closed loop",
        "five_ms_definition": "Valid complete planning queue returned within 5 ms; not a hardware command-publication measurement",
        "gc": "ordinary enabled GC, no threshold change, disable/freeze or forced collection",
        "hardware": "Offline planner replay only; no physical flight, plant advancement or actuator publication",
    }


class Worker:
    def __init__(self, spec, arm, config, generated, hop, runtimes):
        self.arm = arm
        generated.mkdir(parents=True, exist_ok=False)
        self.log = (generated / "worker.log").open("w")
        env = os.environ.copy() | spec["env"]
        env["DISPATCH_WORKER_RUNTIMES"] = str(runtimes.resolve())
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            env[key] = "1"
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m", "experiments.onboard_hover_replay.worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, bufsize=1)
        try:
            self.metadata = self.call({"action": "initialize", "mode": arm, "config": config,
                "generated": str(generated.resolve()), "hop": str(hop.resolve())})
        except BaseException:
            self.close()
            raise

    def call(self, message):
        began = perf_counter_ns()
        self.process.stdin.write(json.dumps(message, allow_nan=False, separators=(",", ":")) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        elapsed = perf_counter_ns() - began
        if not line:
            raise RuntimeError("Worker exited; see " + str(self.log.name))
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(str(reply.get("error")) + "\n" + reply.get("traceback", ""))
        return reply["result"] | {"rpc_roundtrip_ns": elapsed}

    def request(self, source):
        payload = {k: source[k] for k in ("state", "previous_controls", "elapsed_stages")}
        return self.call({"action": "request", "source": payload})

    def close(self):
        result = None
        try:
            if self.process.poll() is None:
                result = self.call({"action": "close"})
        finally:
            self.process.stdin.close()
            self.process.stdout.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=10)
            self.log.close()
        return result


def numerical_differences(source, result):
    from experiments.certificate_reuse.run import FIELDS
    from experiments.certificate_closed_loop.audit import compare
    metrics = {}
    for name in (*FIELDS, "verified_local_QP_upper"):
        a, b = source.get(name), result.get(name)
        if a is None or b is None:
            metrics[name] = {"both_absent": a is None and b is None, "shape_equal": a is None and b is None}
            continue
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        same = a.shape == b.shape
        finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
        metrics[name] = {"shape_equal": same, "source_shape": list(a.shape), "target_shape": list(b.shape), "finite": finite,
            "max_abs_error": float(np.max(np.abs(a - b), initial=0.)) if same and finite else None,
            "within_descriptive_tolerance": bool(same and finite and np.allclose(a, b, atol=CROSS_ATOL, rtol=CROSS_RTOL))}
    return {"complete_identity": compare(source, result), "horizon_equal": source.get("T") == result.get("T"), "fields": metrics}


def inspect_pair(outputs, sample, config):
    from experiments.certificate_closed_loop.audit import compare, same_numeric
    from experiments.certificate_budget.run import audit_trace
    from experiments.strict_latency.audit import cold_schedule
    from experiments.algorithm_latency.engineering.costate_development import check_queue, seed_contract
    from experiments.first_tick.run import timing_valid
    checks, detail = {}, {}
    comparison = compare(outputs["full"], outputs["paces"])
    checks["complete_bitwise_identity"] = comparison["bitwise"]
    for arm in ARMS:
        plan = outputs[arm]
        checks[arm + "_history"] = ("previous_controls" in plan and
            same_numeric(plan["previous_controls"], sample["previous_controls"]) and plan.get("elapsed_stages") == sample["elapsed_stages"])
        checks[arm + "_valid_return"] = bool("error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True)
        checks[arm + "_timing"] = timing_valid(plan)
        checks[arm + "_complete_shapes"] = np.shape(plan.get("initial_controls")) == (60, 4) and np.shape(plan.get("residuals")) == (4,)
        try:
            check_queue(sample["state"], plan, arm)
            checks[arm + "_independent_replay"] = "error" not in plan
        except Exception as exc:
            checks[arm + "_independent_replay"] = False
            detail[arm + "_replay_error"] = str(exc)
        try:
            trace = audit_trace(plan, outputs["full"], "full" if arm == "full" else "combined")
            seed = seed_contract(config, sample, plan)
            detail[arm + "_trace"], detail[arm + "_seed"] = trace, seed
            checks[arm + "_trace"], checks[arm + "_seed"] = trace["passed"], seed["passed"]
        except Exception as exc:
            checks[arm + "_trace"] = checks[arm + "_seed"] = False
            detail[arm + "_validation_error"] = str(exc)
    cold = cold_schedule(outputs["paces"], sample)
    checks["paces_cold_schedule"] = cold["passed"]
    return {"checks": checks, "passed": all(checks.values()), "comparison": comparison, "cold_schedule": cold, "detail": detail,
            "cross_host": {a: numerical_differences(sample["source_plan"], outputs[a]) for a in ARMS}}


def worker_checks(setup, closed, registration):
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    from experiments.gc_lifetime_confirmation.factory import FACTORY
    dependency = registration["runtime"]["dependencies"]["current"]
    expected = {"target": "GENERIC", "manifest_sha256": dependency["runtime_sha256"], "library_hashes": dependency["runtime"]["library_hashes"]}
    checks = {}
    for arm in ARMS:
        a, b = setup.get(arm, {}), closed.get(arm, {}) or {}
        checks[arm + "_options"] = bool(a.get("options") and a.get("options") == b.get("options") == setup["full"].get("options"))
        checks[arm + "_runtime"] = runtime_identity(a.get("runtime", {})) == runtime_identity(b.get("runtime", {})) == expected
        checks[arm + "_software"] = a.get("runtime", {}).get("onboard_software") == b.get("runtime", {}).get("onboard_software") == registration["software"]
        checks[arm + "_factory"] = a.get("declared_factory") == FACTORY and a.get("declared_mode") == arm and a.get("closed_loop_config") == registration["config"]
        checks[arm + "_affinity"] = a.get("affinity") == b.get("affinity") == registration["affinity"]
        checks[arm + "_gc"] = a.get("gc_enabled") is True and b.get("gc_enabled") is True and a.get("gc_threshold") == b.get("gc_threshold") == setup["full"].get("gc_threshold")
        checks[arm + "_single_thread"] = all(a.get("worker_process_state", {}).get("thread_environment", {}).get(k) == "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"))
        checks[arm + "_explicit_post_reply_cleanup"] = a.get("worker_reference_cleanup", {}).get("explicit_clear") is True
    return checks


def statistics(rows):
    if not rows:
        return {"count": 0}
    values = np.array([r["wall_ms"] for r in rows])
    return {"count": len(rows), "P50_ms": float(np.quantile(values, .5)), "P95_ms": float(np.quantile(values, .95)),
            "P99_ms": float(np.quantile(values, .99)), "max_ms": float(np.max(values)),
            "valid_complete_queue_within_5ms": sum(r["valid"] and r["wall_ms"] <= 5. for r in rows),
            "valid_complete_queue_within_5ms_rate": sum(r["valid"] and r["wall_ms"] <= 5. for r in rows) / len(rows),
            "valid_returns": sum(r["valid"] for r in rows), "gc_collection_ms": sum(r["gc_ms"] for r in rows)}


def verify(out, save=False):
    from experiments.certificate_closed_loop.audit import decision_hash
    from . import worker
    samples, historical, original_hashes = archive()
    registration = read(out / "registration.json")
    if registration["inputs"] != original_hashes or registration["sources"] != source_manifest() or registration["policy"] != policy():
        raise ValueError("Registered input/source/protocol binding changed")
    if registration["config"] != historical["provenance"]["config"] or registration["adapter"] != worker.binding():
        raise ValueError("Frozen controller configuration or native adapter differs")
    if digest(out / "inputs.json") != original_hashes["inputs_sha256"]:
        raise ValueError("Replay input bytes differ from the historical archive")
    expected = list(schedule())
    if registration["schedule_sha256"] != value_hash([[p, i, list(a)] for p, i, a in expected]):
        raise ValueError("Schedule changed")
    wanted = [out / f"pairs-{p:03d}.jsonl.gz" for p in range(PASSES)]
    if sorted(out.glob("pairs-*.jsonl.gz")) != wanted:
        raise ValueError("Missing or extra raw pass shard")
    timing, diagnostics, failures, stable = [], [], Counter(), defaultdict(set)
    n = 0
    for path in wanted:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                row = json.loads(line)
                if n >= len(expected):
                    raise ValueError("Extra return")
                p, i, order = expected[n]
                if (row["pass"], row["fixture"], row["order"]) != (p, i, list(order)) or row["input_sha256"] != samples[i]["input_sha256"] or set(row["outputs"]) != set(ARMS):
                    raise ValueError("Raw order/input/arm mismatch")
                evidence = inspect_pair(row["outputs"], samples[i], registration["config"])
                diagnostics.append({"pass": p, "fixture": i, **evidence})
                failures.update(k for k, ok in evidence["checks"].items() if not ok)
                for arm, plan in row["outputs"].items():
                    stable[arm, i].add(decision_hash(plan))
                    timing.append({"pass": p, "fixture": i, "arm": arm,
                        "cohort": "first" if samples[i]["previous_controls"] is None else "later_history_restored",
                        "wall_ms": plan["wall_ns"] / 1e6, "cpu_ms": plan["thread_cpu_ns"] / 1e6,
                        "certificate_ms": plan.get("certificate_ns", 0) / 1e6, "gc_ms": plan["gc_collection_ns"] / 1e6,
                        "proposal_qps": plan.get("proposal_qps"), "refinement_qps": plan.get("refinement_qps"),
                        "valid": evidence["checks"][arm + "_valid_return"]})
                n += 1
    setup, closed = read(out / "setup.json"), read(out / "closed.json")
    checks = {"complete_census": n == 864, "all_same_input_checks": not failures,
        "cross_pass_identity": len(stable) == 288 and all(len(v) == 1 for v in stable.values()),
        "single_pinned_cpu": len(registration["affinity"]) == 1,
        **worker_checks(setup, closed, registration)}
    aggregate = [{"arm": a, "cohort": c, **statistics([r for r in timing if r["arm"] == a and r["cohort"] == c])}
                 for a in ARMS for c in ("first", "later_history_restored")]
    summary = {"verified_within_board": all(checks.values()), "protocol_complete": n == 864,
        "checks": checks, "check_failures": dict(failures), "fixtures": 144, "unique_input_hashes": 120,
        "passes": PASSES, "paired_groups": n, "returns": len(timing), "aggregate": aggregate,
        "per_pass": [{"pass": p, "arm": a, "cohort": c, **statistics([r for r in timing if r["pass"] == p and r["arm"] == a and r["cohort"] == c])}
                     for p in range(PASSES) for a in ARMS for c in ("first", "later_history_restored")],
        "cross_host": {a: {"bitwise_matches": sum(d["cross_host"][a]["complete_identity"]["bitwise"] for d in diagnostics),
            "horizon_matches": sum(d["cross_host"][a]["horizon_equal"] for d in diagnostics),
            "shape_mismatch_counts": {field: sum(not d["cross_host"][a]["fields"][field]["shape_equal"] for d in diagnostics)
                for field in diagnostics[0]["cross_host"][a]["fields"]},
            "descriptive_tolerance_failure_counts": {field: sum(not (d["cross_host"][a]["fields"][field].get("both_absent") or d["cross_host"][a]["fields"][field].get("within_descriptive_tolerance", False)) for d in diagnostics)
                for field in diagnostics[0]["cross_host"][a]["fields"]},
            "max_abs_error_among_equal_finite_shapes": {field: max((d["cross_host"][a]["fields"][field].get("max_abs_error") or 0.) for d in diagnostics)
                for field in diagnostics[0]["cross_host"][a]["fields"]}} for a in ARMS} if diagnostics else {},
        "raw_sha256": {p.name: digest(p) for p in (*wanted, out / "setup.json", out / "closed.json")},
        "registration_sha256": digest(out / "registration.json"), "scope": policy()}
    if save:
        write(out / "summary.json", summary)
        stream = io.StringIO(newline="")
        writer = csv.DictWriter(stream, fieldnames=list(timing[0]), lineterminator="\n")
        writer.writeheader(); writer.writerows(timing)
        (out / "timing.csv").write_text(stream.getvalue())
        with gzip.open(out / "comparisons.jsonl.gz", "wt") as target:
            for row in diagnostics:
                target.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    elif summary != read(out / "summary.json"):
        raise ValueError("Fresh re-audit differs from saved summary")
    return summary


def measure(args):
    from . import runtime, worker
    samples, historical, hashes = archive()
    if platform.system() != "Linux" or platform.machine() != "aarch64" or len(os.sched_getaffinity(0)) != 1 or not gc.isenabled():
        raise ValueError("Require native aarch64 Linux, one pinned CPU and ordinary GC")
    if args.out.exists() or args.generated.exists():
        raise FileExistsError("Use fresh result and generated directories; preserve failures")
    native = runtime.runtime_provenance(args.runtimes)
    worker.validate_adapter(*runtime.native_target(), native)
    registration = {"schema": 1, "policy": policy(), "inputs": hashes, "sources": source_manifest(),
        "config": historical["provenance"]["config"], "runtime": native, "adapter": worker.binding(),
        "software": worker.software_attestation(),
        "affinity": sorted(os.sched_getaffinity(0)), "python": sys.version,
        "schedule_sha256": value_hash([[p, i, list(a)] for p, i, a in schedule()]),
        "wall_clock_note": "Board UTC may be stale; all request durations use perf_counter_ns, not calendar time"}
    args.out.mkdir(parents=True); args.generated.mkdir(parents=True)
    write(args.out / "registration.json", registration)
    (args.out / "inputs.json").write_bytes((REFERENCE / "inputs.json").read_bytes())
    live, setup, closed = {}, {}, {}
    try:
        for arm in ARMS:
            live[arm] = Worker(native["specification"]["current"], arm, registration["config"], args.generated / arm, args.hop, args.runtimes)
            setup[arm] = live[arm].metadata
            write(args.out / "setup.json", setup)
            print("Prepared " + arm, flush=True)
        for p in range(PASSES):
            with gzip.open(args.out / f"pairs-{p:03d}.jsonl.gz", "xt", compresslevel=3) as stream:
                for phase, i, order in schedule():
                    if phase != p:
                        continue
                    outputs, rpc = {}, {}
                    for arm in order:
                        response = live[arm].request(samples[i])
                        outputs[arm], rpc[arm] = response["record"], response["rpc_roundtrip_ns"]
                    stream.write(json.dumps({"pass": p, "fixture": i, "order": list(order),
                        "input_sha256": samples[i]["input_sha256"], "outputs": outputs, "rpc_roundtrip_ns": rpc}, allow_nan=False, separators=(",", ":")) + "\n")
            print(f"Completed frozen pass {p+1}/{PASSES}", flush=True)
    except BaseException:
        write(args.out / "failure.json", {"traceback": traceback.format_exc()})
        raise
    finally:
        for arm, client in live.items():
            try:
                closed[arm] = client.close()
            except Exception as exc:
                closed[arm] = {"error": str(exc)}
        write(args.out / "closed.json", closed)
    summary = verify(args.out, save=True)
    write(args.out / "completion.json", {"summary_sha256": digest(args.out / "summary.json"), "verified_within_board": summary["verified_within_board"]})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("manifest", "measure", "verify"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--runtimes", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--hop", type=Path)
    args = parser.parse_args()
    if args.action == "manifest":
        print(json.dumps(source_manifest(), indent=2)); return
    if args.out is None:
        parser.error("--out is required")
    if args.action == "measure":
        if any(getattr(args, k) is None for k in ("runtimes", "generated", "hop")):
            parser.error("measure requires --runtimes, --generated and --hop")
        result = measure(args)
    else:
        result = verify(args.out)
        completion = read(args.out / "completion.json")
        if completion["summary_sha256"] != digest(args.out / "summary.json") or completion["verified_within_board"] != result["verified_within_board"]:
            raise ValueError("Completion hash or verdict differs")
    print(json.dumps({k: result[k] for k in ("verified_within_board", "protocol_complete", "check_failures", "aggregate")}, indent=2))
    if not result["verified_within_board"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
