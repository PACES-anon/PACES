"""Fresh shared-host closed-loop and restored-input pre-first-free ablation.

Reuses the frozen worker, complete request timer, physical simulator, numerical
comparisons, strict trace audit and additive native/local queue replay.
"""
import argparse
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from types import FunctionType

import numpy as np

from experiments.certificate_closed_loop import run as inherited, audit, supplemental
from experiments.certificate_closed_loop import supplemental_queue as queue_audit
from experiments.certificate_budget import run as strict
from experiments.strict_runtime import run as baseline
from experiments.strict_runtime.engineering.gc_lifetime import transformed_worker
from experiments.strict_latency.audit import cold_schedule
from experiments.algorithm_latency.engineering.costate_development import seed_contract
from experiments.runtime_tail.native_backend import NativeFlight
from . import factory

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
ARMS = factory.MODES
GROUPS = (("primary", 50), ("primary", 100), ("reverse", 50), ("reverse", 100))
LABELS = {"full": "Full", "paces": "PACES (pre-first free on)",
          "candidate": "PACES (pre-first free off)", "fixed_refined": "Fixed SQP"}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def native_worker():
    original = transformed_worker(inherited.worker)
    namespace = original.__globals__ | {"__package__": __package__, "FACTORY": factory.FACTORY}
    FunctionType(original.__code__, namespace, original.__name__)()


class Worker(inherited.Worker):
    __init__ = FunctionType(inherited.Worker.__init__.__code__,
                            inherited.Worker.__init__.__globals__ | {"__package__": __package__},
                            inherited.Worker.__init__.__name__, inherited.Worker.__init__.__defaults__,
                            inherited.Worker.__init__.__closure__)


def source_map():
    result = baseline.source_map()
    for path in sorted(HERE.iterdir()):
        if not path.is_file() or path.suffix not in (".py", ".md"):
            continue
        result[str(path.relative_to(ROOT))] = digest(path)
    for name in ("experiments/strict_runtime/engineering/gc_lifetime.py",):
        result[name] = digest(ROOT / name)
    return result


def tasks(smoke=False):
    saved = json.loads((ROOT / "experiments/gc_lifetime_confirmation/rental/data/registration.json").read_text())
    by_quadrant = {}
    for task in sorted(saved["schedules"]["measured"], key=lambda t: t["start_id"]):
        quadrant = "".join("+" if v > 0 else "-" for v in task["x0"][:2])
        by_quadrant.setdefault(quadrant, task["start_id"])
    require(len(by_quadrant) == 4, "Expected four retained quadrants")
    selected = {"new_00"} if smoke else set(by_quadrant.values())
    result = []
    for task in saved["schedules"]["measured"]:
        if task["start_id"] not in selected or (smoke and task["phase"] != "primary"):
            continue
        mode = {"previous_paces": "paces", "paces": "candidate"}.get(task["mode"], task["mode"])
        result.append(task | {"mode": mode})
    require(len(result) == (16 if smoke else 128), "Unexpected retained schedule")
    return result, saved["declaration"]["config"]


def archive(directory, episodes, registration_sha):
    directory.mkdir(parents=True, exist_ok=True)
    shards = []
    for first in range(0, len(episodes), 8):
        path = directory / f"episodes-{first // 8:03d}.jsonl.gz"
        rows = episodes[first:first + 8]
        with gzip.open(path, "xt") as stream:
            for row in rows:
                stream.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
        shards.append({"file": path.name, "sha256": digest(path), "episodes": len(rows)})
    write(directory / "manifest.json", {"schema": 1, "kind": "measured", "archives": shards,
          "episodes": len(episodes), "expected_episodes": len(episodes), "run_completed": True,
          "error": None, "close_errors": {}, "registration_sha256": registration_sha})


def numerical_checks(outputs, sample, config, native):
    comparisons = {m: audit.compare(outputs["full"], outputs[m]) for m in ("paces", "candidate")}
    queues = {m: queue_audit.check_queue(native, sample["state"], q,
                                        "paces" if m == "candidate" else m) for m, q in outputs.items()}
    traces = {m: strict.audit_trace(q | {"independent_queue_check": queues[m]["verified"]},
                                    outputs["full"], "full" if m == "full" else "combined")
              for m, q in outputs.items() if m != "fixed_refined"}
    seeds = {m: seed_contract(config, sample, outputs[m]) for m in ("full", "paces", "candidate")}
    restored = {m: audit.same_numeric(q.get("previous_controls"), sample["previous_controls"])
                and q.get("elapsed_stages") == sample["elapsed_stages"]
                for m, q in outputs.items() if m != "fixed_refined"}
    ordinary = cold_schedule(outputs["paces"], sample)
    off = outputs["candidate"]["search_trace"][0]
    cold = sample["previous_controls"] is None
    changed = off["cold_ordering"]
    isolated = (changed["enabled"] is False and changed["applied"] is False
                and changed["bootstrap_attempted"] is False and not changed["proxy_scores"]
                and changed["canonical_solves_before_bootstrap"] is None
                and off["frontloaded_free_pass"] is False
                and changed["first_horizon"] == changed["fallback_horizon"] == off["order"][0]
                and changed["face_min_solved"] == (1 if cold else 2))
    passed = (all(c["bitwise"] for c in comparisons.values()) and all(q["verified"] for q in queues.values())
              and all(t["passed"] for t in traces.values()) and all(s["passed"] for s in seeds.values())
              and all(restored.values()) and ordinary["passed"] and isolated)
    return {"passed": bool(passed), "comparisons": comparisons, "queues": queues, "traces": traces,
            "seeds": seeds, "restored_history": restored, "baseline_cold_schedule": ordinary,
            "isolated_batch_off_schedule": bool(isolated)}


def summarize(episodes):
    result = []
    for phase, budget in GROUPS:
        for mode in ARMS:
            group = [e for e in episodes if (e["phase"], e["budget_ms"], e["mode"]) == (phase, budget, mode)]
            if not group:
                continue
            plans = [p for e in group for p in e["plans"]]
            timed = [p for p in plans if "wall_ns" in p]
            first = [p for p in timed if p["cycle"] == 0]
            row = {"phase": phase, "budget_ms": budget, "mode": mode, "label": LABELS[mode],
                   "episodes": len(group), "scheduled": 20 * len(group), "requests": len(timed),
                   "successes": sum(e["success"] for e in group),
                   "completed": sum(e["completed"] for e in group),
                   "delivery": dict(Counter(p["delivery_status"] for p in plans)),
                   "first_installed_by_5ms": sum(any(i["cycle"] == 0 and i["tick"] == 1 for i in e["installed"]) for e in group),
                   "first_completed_by_5ms": sum("error" not in p and p["wall_ns"] <= 5_000_000 for p in first),
                   "candidate_calls": sum(p.get("proposal_qps", 0) for p in timed),
                   "sqp_qps": sum(p.get("refinement_qps", p.get("qps", 0)) for p in timed),
                   "observed_cost_sum": sum(e["observed_cost"] for e in group),
                   "cost_all_full_duration": all(e["cost_is_full_duration"] for e in group)}
            for label, subset in (("all", timed), ("first", first), ("later", [p for p in timed if p["cycle"] > 0])):
                values = [p["wall_ns"] / 1e6 for p in subset]
                row[label] = {"n": len(values), "p50_ms": float(np.percentile(values, 50)),
                              "p95_ms": float(np.percentile(values, 95)), "max_ms": max(values)} if values else None
            result.append(row)
    return result


def run(args):
    os.sched_setaffinity(0, {args.cpu})
    args.out, args.generated = args.out.resolve(), args.generated.resolve()
    require(not args.out.exists() and not args.generated.exists(), "Fresh output and generated paths required")
    schedule, config = tasks(args.smoke)
    spec_path = args.runtime.resolve()
    spec = json.loads(spec_path.read_text())["current"]
    sources = source_map()
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True)
    registration = {"schema": 1, "engineering_only": True, "shared_host": True, "smoke": args.smoke,
                    "scope": "Fresh shared-soar engineering retest; retained starts, no exclusive-host or rented-instance claim",
                    "sources": sources, "factory": factory.binding(), "runtime_spec_sha256": digest(spec_path),
                    "runtime_specification": spec, "host": platform.node(), "affinity": sorted(os.sched_getaffinity(0)),
                    "config": config, "schedules": {"measured": schedule}, "identity_cycles": [0, 7, 19],
                    "start_selection": "First start_id in each horizontal quadrant; selected before timing; one per quadrant",
                    "selected_start_ids": sorted({t["start_id"] for t in schedule}),
                    "identity_source": "This run's primary/100-ms PACES episodes", "identity_passes": args.passes,
                    "history": "Every episode resets. Restored requests reset and restore complete prior controls and elapsed stages.",
                    "gc": "Ordinary GC; identical explicit post-RPC reference cleanup in all four arms",
                    "started_unix": time.time(), "process_snapshot": subprocess.check_output(["ps", "-eo", "pid,pcpu,etime,args"], text=True)}
    write(args.out / "registration.json", registration)
    workers, setup, closed, episodes = {}, {}, {}, []
    samples = []
    try:
        for mode in ARMS:
            workers[mode] = Worker(spec, args.generated / mode, mode, config, args.hop)
            setup[mode] = workers[mode].metadata
            write(args.out / "setup.json", setup)
            print("initialized", mode, flush=True)
        with gzip.open(args.out / "episodes-stream.jsonl.gz", "xt") as stream:
            for index, task in enumerate(schedule):
                mode = task["mode"]
                episode = workers[mode].episode(task["x0"], task["condition"], task["budget_ms"])
                episode.update(task | {"kind": "measured", "candidate": "paces" if mode == "candidate" else mode,
                                       "config": config})
                episodes.append(episode)
                stream.write(json.dumps(episode, allow_nan=False, separators=(",", ":")) + "\n")
                stream.flush()
                if mode == "paces" and task["phase"] == "primary" and task["budget_ms"] == 100:
                    audit.verify_source_history(episode)
                    for plan in episode["plans"]:
                        if plan["cycle"] in (0, 7, 19):
                            samples.append({k: task[k] for k in ("case_id", "start_id", "condition")} |
                                           {k: plan[k] for k in ("cycle", "state", "previous_controls", "elapsed_stages")})
                if (index + 1) % 16 == 0:
                    print("episodes", index + 1, "/", len(schedule), flush=True)
    finally:
        for mode, worker in workers.items():
            closed[mode] = worker.close()
        write(args.out / "close_metadata.json", closed)
    require(len(episodes) == len(schedule), "Incomplete closed loop")
    archive(args.out / "measured", episodes, digest(args.out / "registration.json"))
    write(args.out / "inputs.json", samples)
    write(args.out / "statistics.json", summarize(episodes))
    require(len(samples) == (6 if args.smoke else 24), "Incomplete restored-input census")
    native = NativeFlight(args.generated / "queue-audit", pointer_mode="address", output_mode="arrays")
    require(all(setup[m]["native"] == native.metadata for m in ARMS), "Native replay implementation differs")
    with gzip.open(args.out / "physical-queue-checks.jsonl.gz", "xt") as sink:
        physical = supplemental.replay_cohort(args.hop, args.out / "measured", native, record_sink=sink)
    write(args.out / "physical-verification.json", physical)
    workers, identity_closed, checks = {}, {}, []
    try:
        for mode in ARMS:
            workers[mode] = Worker(spec, args.generated / "identity" / mode, mode, config, args.hop)
        write(args.out / "identity-setup.json", {m: w.metadata for m, w in workers.items()})
        with gzip.open(args.out / "identity-returns.jsonl.gz", "xt") as stream:
            for repeat in range(args.passes):
                indices = range(len(samples)) if repeat % 2 == 0 else reversed(range(len(samples)))
                for index in indices:
                    sample = samples[index]
                    shift = (repeat + index) % len(ARMS)
                    order = ARMS[shift:] + ARMS[:shift]
                    if repeat % 2:
                        order = order[::-1]
                    payload = {k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")}
                    outputs = {m: workers[m].request(payload)["record"] for m in order}
                    checked = numerical_checks(outputs, sample, config, native)
                    checks.append(checked["passed"])
                    stream.write(json.dumps({"repeat": repeat, "fixture": index, "input": sample, "order": order,
                                             "outputs": outputs, "checks": checked}, allow_nan=False) + "\n")
                print("identity pass", repeat + 1, "/", args.passes, "passed", sum(checks), "/", len(checks), flush=True)
    finally:
        for mode, worker in workers.items():
            identity_closed[mode] = worker.close()
        write(args.out / "identity-close.json", identity_closed)
    runtime_ok = all(setup[m]["actual_options"] == closed[m]["actual_options"]
                     and setup[m]["affinity"] == closed[m]["affinity"] == [args.cpu]
                     and setup[m]["gc_enabled"] and closed[m]["gc_enabled"]
                     and setup[m]["worker_dependency_sha256"] == closed[m]["dependency_sha256"] for m in ARMS)
    passed = (physical["physical_replay"].get("verified") and physical["physical_replay"].get("complete")
              and physical["queue_audit"]["verified"] and all(checks) and runtime_ok and sources == source_map())
    result = {"engineering_only": True, "shared_host": True, "passed": bool(passed),
              "closed_loop_episodes": len(episodes), "restored_groups": len(checks), "restored_passes": sum(checks),
              "physical_replay_passed": physical["physical_replay"].get("verified"),
              "queue_audit_passed": physical["queue_audit"]["verified"], "runtime_unchanged": runtime_ok,
              "sources_unchanged": sources == source_map(), "statistics": summarize(episodes),
              "registration_sha256": digest(args.out / "registration.json"),
              "files": {str(p.relative_to(args.out)): digest(p) for p in sorted(args.out.rglob("*")) if p.is_file()},
              "finished_unix": time.time()}
    write(args.out / "completion.json", result)
    print(json.dumps({k: result[k] for k in ("passed", "closed_loop_episodes", "restored_groups", "restored_passes")}), flush=True)
    require(passed, "Validation failed; complete evidence retained")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("worker", "run"))
    for name in ("runtime", "hop", "out", "generated"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        native_worker()
    else:
        require(all(getattr(args, k) is not None for k in ("runtime", "hop", "out", "generated")) and args.passes > 0,
                "Supply paths and positive pass count")
        run(args)


if __name__ == "__main__":
    main()
