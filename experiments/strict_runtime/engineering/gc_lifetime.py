"""Engineering A/B for stale worker frame-local references, with ordinary GC."""

import argparse
import dis
import gc
import gzip
import hashlib
import importlib
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import weakref

ROOT = Path(__file__).resolve().parents[3]
MODULE = "experiments.strict_runtime.engineering.gc_lifetime"
WORKER_SHA256 = "5f4c05ac02164bc32f67d675a4ffff9564dd3bc8a393b93f3203b3415b110140"
OLD = '''        if "result" in locals():
            del result
        if "record" in locals():
            del record
        del reply, message
'''
NEW = "        result = record = reply = message = None\n"
ARMS = ("original", "explicit_clear")
_RETAINED = None


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def weakref_proof():
    """Pure-Python lifetime demonstration, with no frames inspected or GC forced."""
    class Token:
        pass

    def original():
        references, observed = [], []
        for _ in range(3):
            observed.append([ref() is not None for ref in references])
            message = {}
            result = Token()
            references.append(weakref.ref(result))
            reply = {"result": result}
            if "result" in locals():
                del result
            if "record" in locals():
                del record
            del reply, message
        return observed, references

    def cleared():
        references, observed = [], []
        for _ in range(3):
            observed.append([ref() is not None for ref in references])
            message = {}
            result = Token()
            references.append(weakref.ref(result))
            reply = {"result": result}
            result = record = reply = message = None
        return observed, references

    before = (gc.isenabled(), gc.get_threshold())
    old, old_refs = original()
    new, new_refs = cleared()
    native_source = ROOT / "experiments/first_tick/native_forward.py"
    queue = [compile(native_source.read_bytes(), str(native_source), "exec")]
    instructions = []
    while queue:
        code = queue.pop()
        if code.co_name == "_evaluate":
            instructions = [
                {"offset": item.offset, "opname": item.opname, "argument": item.argrepr,
                 "line": item.starts_line}
                for item in dis.get_instructions(code) if 1570 <= item.offset <= 1640
            ]
        queue.extend(item for item in code.co_consts if inspect.iscode(item))
    return {
        "python": sys.version,
        "version": list(sys.version_info[:3]),
        "original_alive_at_iteration_start": old,
        "explicit_clear_alive_at_iteration_start": new,
        "original_retains_previous": old == [[], [True], [False, True]],
        "explicit_clear_releases_previous": new == [[], [False], [False, False]],
        "all_released_after_worker_return": all(ref() is None for ref in old_refs + new_refs),
        "gc_enabled": gc.isenabled(),
        "gc_threshold": gc.get_threshold(),
        "gc_policy_unchanged": before == (gc.isenabled(), gc.get_threshold()),
        "stream_paces_offset": 1608,
        "source_sha256": digest(native_source),
        "evaluate_bytecode_near_observed_offset": instructions,
        "scope": "Object lifetime proof only. No latency claim, frame inspection or forced collection.",
    }


def transformed_worker(original):
    path = Path(inspect.getsourcefile(original))
    if digest(path) != WORKER_SHA256:
        raise ValueError("Frozen worker source differs")
    source = inspect.getsource(original)
    if source.count(OLD) != 1 or source.count("locals()") != 2:
        raise ValueError("Unexpected worker cleanup structure")
    namespace = dict(original.__globals__)
    exec(compile(source.replace(OLD, NEW), str(path) + "#explicit-reference-clear", "exec"), namespace)
    return namespace["worker"]


def install():
    """Called by sitecustomize in both A/B children, before the original entry point."""
    global _RETAINED
    arm = os.environ.get("PACES_GC_LIFETIME_ARM")
    if arm not in ARMS or _RETAINED is not None:
        return
    package = os.environ["PACES_GC_LIFETIME_PACKAGE"]
    if sys.orig_argv[-3:] != ["-m", package + ".run", "worker"]:
        return
    before = gc.isenabled(), gc.get_threshold()
    runner = importlib.import_module(package + ".run")
    original = runner._engine.worker
    changed = transformed_worker(original)
    # Both workers compile and retain both functions at startup. The selected
    # function differs only in the cleanup after writing the complete RPC reply.
    _RETAINED = original, changed
    runner._engine.worker = original if arm == "original" else changed
    if before != (gc.isenabled(), gc.get_threshold()) or not before[0]:
        raise RuntimeError("Ordinary GC policy required")
    destination = os.environ.get("PACES_GC_LIFETIME_ATTESTATION")
    if destination:
        write(destination, {
            "arm": arm, "source_sha256": digest(__file__), "original_worker_sha256": WORKER_SHA256,
            "selected_explicit_clear": runner._engine.worker is changed,
            "selected_calls_locals": "locals" in runner._engine.worker.__code__.co_names,
            "gc_enabled": gc.isenabled(), "gc_threshold": gc.get_threshold(),
            "original_argv": sys.orig_argv,
        })


def summarize(directory, runner):
    import numpy as np

    episodes = list(runner.load_episodes(directory / "measured"))
    requests = [p for e in episodes for p in e["plans"] if "wall_ns" in p]
    pauses = [
        {"case_id": e["case_id"], "budget_ms": e["budget_ms"], "cycle": p["cycle"],
         "wall_ns": p["wall_ns"], "gc_generation_ns": p["gc_generation_ns"],
         "gc_collected_objects": p["gc_collected_objects"],
         "policy_component_ns": p.get("policy_component_ns")}
        for e in episodes for p in e["plans"] if p.get("gc_collections", [0, 0, 0])[2]
    ]
    target = [e for e in episodes if e["case_id"] == "new_18_nominal" and e["budget_ms"] == 100]
    return {
        "episodes": len(episodes), "requests": len(requests),
        "p95_ms": float(np.percentile([p["wall_ns"] for p in requests], 95) / 1e6),
        "maximum_ms": max(p["wall_ns"] for p in requests) / 1e6,
        "first_complete_by_5ms": sum(e["plans"][0].get("scheduled_install_tick") == 1 for e in episodes),
        "successes": sum(e["success"] for e in episodes),
        "on_time": sum(p["delivery_status"] == "on_time" for e in episodes for p in e["plans"]),
        "generation2_events": pauses,
        "target_cycle2": [p for e in target for p in e["plans"] if p["cycle"] == 2],
    }


def measure(args):
    from experiments.strict_runtime import audit, run
    from experiments.algorithm_latency.engineering.costate_development import seed_contract

    os.sched_setaffinity(0, {args.cpu})
    args.root, args.data = args.root.resolve(), args.data.resolve()
    args.out, args.generated = args.out.resolve(), args.generated.resolve()
    if args.out.exists() or args.generated.exists():
        raise FileExistsError("Fresh output and preparation directories required")
    registration = json.loads((args.data / "registration.json").read_text())
    if registration["sources"] != run.source_map() or registration["smoke"]:
        raise ValueError("Complete unchanged strict_runtime formal registration required")
    spec = json.loads((args.root / "native-avx/worker_runtimes.json").read_text())["current"]
    if spec != registration["runtime"]["specification"]["current"]:
        raise ValueError("Native runtime differs")
    tasks = []
    for task in registration["schedules"]["measured"]:
        if task["mode"] == "paces":
            tasks.append(task)
            if task["case_id"] == "new_18_nominal" and task["phase"] == "primary" and task["budget_ms"] == 100:
                break
    if len(tasks) != 74:
        raise ValueError("Expected all 74 episode commands through the target")
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True)
    startup = args.out / "startup"
    startup.mkdir()
    (startup / "sitecustomize.py").write_text("from " + MODULE + " import install\ninstall()\n")
    env = os.environ.copy() | spec["env"]
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
    proof = subprocess.run([spec["python"], "-B", "-m", MODULE, "proof"], env=env, cwd=ROOT,
                           capture_output=True, text=True, check=True)
    lifetime = json.loads(proof.stdout)
    write(args.out / "weakref-proof.json", lifetime)
    if not all(lifetime[k] for k in ("original_retains_previous", "explicit_clear_releases_previous",
                                     "all_released_after_worker_return", "gc_policy_unchanged")):
        raise ValueError("Native lifetime hypothesis did not reproduce")
    metadata = {
        "engineering_only": True, "source_sha256": digest(__file__), "original_worker_sha256": WORKER_SHA256,
        "original_registration_sha256": digest(args.data / "registration.json"),
        "passes": args.passes, "episodes_per_arm_pass": 74, "cpu": args.cpu,
        "change": "Replace both locals() cleanup guards and del reply/message with explicit None assignments.",
        "timer": "Original first_tick complete request timer including all normal GC, certificates and SQP.",
        "observer": "No extra GC callback or frame inspection. Both children import and compile the same preparation.",
        "scope": "Prospective engineering A/B. Initial conditions and disturbance schedule match. Timing-dependent closed-loop states can differ.",
    }
    write(args.out / "registration.json", metadata)
    original_worker = run.Worker

    def worker_type(arm):
        class LifetimeWorker(original_worker):
            def __init__(self, spec, generated, mode, config, hop):
                attestation = Path(generated).resolve() / "cleanup-startup.json"
                env = spec["env"] | {
                    "PACES_GC_LIFETIME_ARM": arm,
                    "PACES_GC_LIFETIME_PACKAGE": "experiments.strict_runtime",
                    "PACES_GC_LIFETIME_ATTESTATION": str(attestation),
                    "PYTHONPATH": str(startup) + os.pathsep + spec["env"].get("PYTHONPATH", ""),
                }
                super().__init__(spec | {"env": env}, generated, mode, config, hop)
                # Python can continue after a sitecustomize exception. Require
                # the child-written proof of the actual selected worker.
                try:
                    proof = json.loads(attestation.read_text())
                    if (proof["arm"] != arm or proof["source_sha256"] != digest(__file__)
                            or proof["selected_explicit_clear"] != (arm == "explicit_clear")
                            or proof["selected_calls_locals"] != (arm == "original")
                            or not proof["gc_enabled"]):
                        raise ValueError("Child cleanup attestation differs")
                except BaseException:
                    self.close()
                    raise
                self.metadata["engineering_worker_cleanup"] = proof
        return LifetimeWorker

    results = []
    saved_worker, saved_modes = run._engine.Worker, run._engine.MODES
    try:
        run._engine.MODES = ("paces",)
        for pass_index in range(args.passes):
            order = ARMS if pass_index % 2 == 0 else ARMS[::-1]
            for arm in order:
                label = f"pass-{pass_index:02d}-{arm}"
                out = args.out / label
                out.mkdir()
                reg = registration | {"schedules": {"measured": tasks}, "expected_episodes": len(tasks),
                                      "engineering_gc_lifetime": metadata | {"arm": arm, "pass": pass_index}}
                run.write(out / "registration.json", reg)
                run._engine.Worker = worker_type(arm)
                run.measure_cohort(SimpleNamespace(out=out, generated=args.generated / label, hop=args.root / "hop"),
                                   reg, "measured")
                result = summarize(out, run) | {"arm": arm, "pass": pass_index}
                write(out / "summary.json", result)
                results.append(result)
    finally:
        run._engine.Worker, run._engine.MODES = saved_worker, saved_modes

    # Restore all source inputs in independent workers. Identical inputs are
    # necessary because measured delivery times can change the closed-loop state.
    inputs_path = args.data.parent / "audit/inputs.json"
    source_audit = json.loads((args.data.parent / "audit/registration.json").read_text())
    samples = json.loads(inputs_path.read_text())
    if len(samples) != 144 or source_audit["inputs_sha256"] != digest(inputs_path):
        raise ValueError("Expected the complete source-bound 144-input identity archive")
    workers, closed, checks = {}, {}, []
    config = registration["declaration"]["config"]
    try:
        for arm in ARMS:
            workers[arm] = worker_type(arm)(spec, args.generated / "identity" / arm, "paces", config, args.root / "hop")
        write(args.out / "identity-setup.json", {k: w.metadata for k, w in workers.items()})
        with gzip.open(args.out / "identity-returns.jsonl.gz", "xt") as stream:
            for i, sample in enumerate(samples):
                order = ARMS if i % 2 == 0 else ARMS[::-1]
                outputs = {arm: workers[arm].request(sample)["record"] for arm in order}
                comparison = audit.compare(outputs["original"], outputs["explicit_clear"])
                seeds = {arm: seed_contract(config, sample, record) for arm, record in outputs.items()}
                source = {arm: audit.compare(sample["source_plan"], record) for arm, record in outputs.items()}
                good = comparison["bitwise"] and all(r.get("independent_queue_check") for r in outputs.values())
                good = good and all(r["passed"] for r in seeds.values()) and all(r["bitwise"] for r in source.values())
                checks.append(bool(good))
                stream.write(json.dumps(dict(index=i, input={k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")},
                                             outputs=outputs, comparison=comparison, seeds=seeds, source=source,
                                             passed=bool(good)), allow_nan=False) + "\n")
    finally:
        for arm, worker in workers.items():
            closed[arm] = worker.close()
        write(args.out / "identity-closed.json", closed)
    summary = {
        "metadata": metadata, "stream_results": results, "identity_pairs": len(checks),
        "identity_passes": sum(checks), "identity_all_passed": len(checks) == 144 and all(checks),
        "inputs_sha256": digest(inputs_path), "sources_unchanged": registration["sources"] == run.source_map(),
        "identity_returns_sha256": digest(args.out / "identity-returns.jsonl.gz"),
        "interpretation": "Identifies cached-local lifetime in this interpreter and prospective performance. Historical allocator stack remains unavailable.",
    }
    write(args.out / "summary.json", summary)
    print(json.dumps({"out": str(args.out), "identity_all_passed": summary["identity_all_passed"],
                      "streams": len(results)}), flush=True)
    if not summary["identity_all_passed"]:
        raise RuntimeError("Exact numerical identity failed; full evidence retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("proof", "run"))
    for name in ("root", "data", "out", "generated"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--passes", type=int, default=2)
    args = parser.parse_args()
    if args.action == "proof":
        result = weakref_proof()
        if args.out:
            write(args.out, result)
        print(json.dumps(result))
        return
    if any(getattr(args, k) is None for k in ("root", "data", "out", "generated")) or args.passes < 1:
        parser.error("Supply rental root, formal data, fresh destinations and positive passes")
    measure(args)


if __name__ == "__main__":
    main()
