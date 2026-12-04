"""Retained-input numerical certification and certificate-inclusive timing.

Fresh measurements require the existing pinned native runtime. ``report`` only
reads the raw archive and independently rebuilds its comparisons and statistics.
"""
import argparse
import gc
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
ARMS = ("legacy_full", "legacy_paces", "full", "paces")
FIELDS = ("J", "local_QP_J", "queue", "raw_queue", "raw_controls", "states",
          "nominal_states", "residuals", "initial_controls", "initial_refinement_costates",
          "solver_nominal_J", "common_rollout_J")
OPTIONAL_FIELDS = {"initial_refinement_costates"}
NUMERICAL_FILES = ("__init__.py", "run.py", "controller.py", "search.py",
                   "interval_bounds.py", "interval_bounds.c", "protocol.md")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from experiments.fixed_nmpc.run import safe_json
    Path(path).write_text(json.dumps(safe_json(value), indent=2, allow_nan=False)+"\n")


def source_map(selection):
    names = set(selection.get("sources", {}))
    names.update(str((HERE/name).relative_to(ROOT)) for name in NUMERICAL_FILES)
    return {name: digest(ROOT/name) for name in sorted(names)}


def check_baseline(selection):
    if not selection.get("sources"):
        raise ValueError("Missing frozen source registry")
    for name, expected in selection["sources"].items():
        if not (ROOT/name).is_file() or digest(ROOT/name) != expected:
            raise ValueError("Frozen baseline source mismatch: "+name)


def input_hash(sample):
    value = {k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def samples_from(path):
    samples, seen = [], {}
    with gzip.open(path, "rt") as stream:
        for line in stream:
            item = json.loads(line)["sample"]
            key = (item["case_id"], item["cycle"])
            if input_hash(item) != item["input_sha256"]:
                raise ValueError("Retained input hash does not match complete values")
            sample = {k: item[k] for k in ("case_id", "start_id", "condition", "cycle",
                "state", "previous_controls", "elapsed_stages", "input_sha256")}
            if key in seen:
                if seen[key] != sample:
                    raise ValueError("Repeated retained input differs")
                continue
            seen[key] = sample
            samples.append(sample)
    if len(samples) != 144:
        raise ValueError("Expected all 144 retained observations")
    return samples


def schedule(count, passes):
    for p in range(passes):
        for i in (range(count) if p % 2 == 0 else reversed(range(count))):
            shift = (i+p//2) % len(ARMS)
            order = ARMS[shift:]+ARMS[:shift]
            if p % 2:
                order = order[::-1]
            yield p, i, order


def worker():
    # Preserve a protocol FD before native solver code writes to stdout.
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    from experiments.algorithm_latency.engineering.costate_development import check_queue
    active = None
    for line in sys.stdin:
        stop = False
        try:
            task = json.loads(line)
            if task["action"] == "init":
                verify_runtime("AVX", require_loaded=False)
                declaration = task["declaration"]
                mode = task["arm"].removeprefix("legacy_")
                factory = (declaration["factory"] if task["arm"].startswith("legacy_") else
                           "experiments.numerical_certification.controller:make_controller")
                module, name = factory.split(":")
                active = getattr(importlib.import_module(module), name)(
                    mode, declaration["config"], Path(task["generated"]))
                answer = {"metadata": active.metadata, "options": options_snapshot(active),
                          "runtime": verify_runtime("AVX", require_loaded=True),
                          "affinity": sorted(os.sched_getaffinity(0)),
                          "gc_enabled": gc.isenabled(), "gc_threshold": gc.get_threshold()}
            elif task["action"] == "request":
                s = task["sample"]
                active.reset()
                active.previous = (None if s["previous_controls"] is None else
                                   np.array(s["previous_controls"], dtype=float))
                answer = timer.timed_request(active, s["state"], s["elapsed_stages"])
                # Independent complete nonlinear replay, outside the timing.
                try:
                    check_queue(s["state"], answer, "paces")
                    answer["independent_queue_check"] = "error" not in answer
                except Exception as exc:
                    answer["independent_queue_check"] = False
                    answer["independent_queue_error"] = str(exc)
            elif task["action"] == "close":
                answer = {"options": options_snapshot(active),
                          "runtime": verify_runtime("AVX", require_loaded=True),
                          "affinity": sorted(os.sched_getaffinity(0)),
                          "gc_enabled": gc.isenabled(), "gc_threshold": gc.get_threshold()}
                stop = True
            else:
                raise ValueError("Unknown action")
            output.write(json.dumps({"ok": True, "result": safe_json(answer)}, allow_nan=False)+"\n")
        except Exception as exc:
            output.write(json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})+"\n")
        if stop:
            break


class Worker:
    def __init__(self, arm, spec, declaration, out, generated):
        self.log = (out/(arm+".log")).open("w")
        env = os.environ.copy() | spec["env"]
        env["PYTHONPATH"] = str(ROOT)+os.pathsep+env.get("PYTHONPATH", "")
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[key] = "1"
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m", "experiments.numerical_certification.run", "worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        self.metadata = self.call({"action": "init", "arm": arm, "declaration": declaration,
                                   "generated": str(generated.resolve())})

    def call(self, task):
        before = time.perf_counter_ns()
        self.process.stdin.write(json.dumps(task, allow_nan=False)+"\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError("Worker closed; see "+self.log.name)
        reply = json.loads(line)
        if not reply["ok"]:
            raise RuntimeError(reply["error"]+"\n"+reply.get("traceback", ""))
        return reply["result"] | {"rpc_roundtrip_ns": time.perf_counter_ns()-before}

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


def compare(left, right):
    fields = {}
    for name in FIELDS:
        a, b = left.get(name), right.get(name)
        if a is None and b is None and name in OPTIONAL_FIELDS:
            fields[name] = True
            continue
        try:
            aa, bb = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
            fields[name] = bool(aa.shape == bb.shape and np.isfinite(aa).all()
                and np.isfinite(bb).all() and aa.tobytes() == bb.tobytes())
        except (ValueError, TypeError):
            fields[name] = False
    scalar = {name: left.get(name) == right.get(name)
              for name in ("T", "status", "converged", "refinement_qps", "refinement_fallback")}
    for name in ("T", "status", "converged", "refinement_qps"):
        scalar[name] = name in left and name in right and scalar[name]
    return {"fields": fields, "scalar": scalar,
            "bitwise": "error" not in left and "error" not in right
                       and all(fields.values()) and all(scalar.values())}


def quantiles(values):
    return {key: float(np.percentile(values, p)) for key, p in
            (("median", 50), ("p95", 95), ("max", 100))} if values else None


def runtime_identity(value):
    # Separate processes intentionally have distinct PIDs; all numerical
    # library identities and isolation declarations must still agree.
    return {k: v for k, v in value.items() if k != "process_id"}


def report(out):
    out = Path(out)
    reg, setup, closed = read(out/"registration.json"), read(out/"setup.json"), read(out/"closed.json")
    samples = read(out/"inputs.json")
    if any(input_hash(s) != s["input_sha256"] for s in samples):
        raise ValueError("Stored complete inputs changed")
    expected = {(p, i): list(order) for p, i, order in schedule(len(samples), reg["passes"])}
    seen, diagnostics = set(), []
    records = {arm: [] for arm in ARMS}
    stability = {arm: {} for arm in ARMS}
    with gzip.open(out/"pairs.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = row["pass"], row["fixture"]
            if key in seen or expected.get(key) != row["order"]:
                raise ValueError("Duplicate, missing or reordered audit row")
            seen.add(key)
            if row["input_sha256"] != samples[key[1]]["input_sha256"]:
                raise ValueError("Input identity differs")
            outputs = row["outputs"]
            comparisons = {"verified_full_paces": compare(outputs["full"], outputs["paces"]),
                          "historical_full_verified_full": compare(outputs["legacy_full"], outputs["full"]),
                          "historical_full_paces": compare(outputs["legacy_full"], outputs["legacy_paces"])}
            # The exhaustive verified arm independently supplies every candidate's
            # upper score. Check skipped candidate scores without trusting PACES.
            ft = outputs["full"].get("search_trace", [{}])[0]
            pt = outputs["paces"].get("search_trace", [{}])[0]
            scores = {int(v["N"]): v.get("verified_cost_upper") for v in ft.get("solved", [])}
            exclusions = []
            for horizon, item in pt.get("excluded", {}).items():
                score = scores.get(int(horizon))
                exclusions.append(bool(score is not None and item["lower"] > item["upper"]
                                       and score > item["upper"]))
            new_score_same = (ft.get("selected_upper_score") is not None
                              and ft.get("selected_upper_score") == pt.get("selected_upper_score"))
            diagnostics.append({"pass": key[0], "fixture": key[1], "comparisons": comparisons,
                                "verified_score_same": new_score_same,
                                "exclusions": len(exclusions), "all_exclusions_valid": all(exclusions)})
            for arm, plan in outputs.items():
                trace = plan.get("search_trace", [{}])[0]
                records[arm].append({"pass": key[0], "fixture": key[1],
                    "wall_ms": plan["wall_ns"]*1e-6, "cpu_ms": plan["thread_cpu_ns"]*1e-6,
                    "certificate_ms": plan.get("certificate_ns", 0)*1e-6,
                    "proposal_qps": plan.get("proposal_qps", 0),
                    "refinement_qps": plan.get("refinement_qps", 0),
                    "interval_checks": trace.get("certificate_work", {}).get("lower_calls", 0),
                    "upper_checks": trace.get("certificate_work", {}).get("upper_calls", 0),
                    "error": plan.get("error"), "converged": plan.get("converged"),
                    "independent_queue_check": plan.get("independent_queue_check", False),
                    "budget_exhausted": trace.get("certificate_work", {}).get("budget_exhausted", False)})
                output_hash = hashlib.sha256(json.dumps({k: plan.get(k) for k in (*FIELDS, "T")},
                                                        sort_keys=True).encode()).hexdigest()
                stability[arm].setdefault(key[1], set()).add(output_hash)
    groups = []
    for p in range(reg["passes"]):
        for arm in ARMS:
            rows = [r for r in records[arm] if r["pass"] == p]
            groups.append({"pass": p, "arm": arm, "count": len(rows),
                **{k: quantiles([r[k] for r in rows]) for k in ("wall_ms", "cpu_ms", "certificate_ms")},
                "proposal_qps": sum(r["proposal_qps"] for r in rows),
                "interval_checks": sum(r["interval_checks"] for r in rows),
                "upper_checks": sum(r["upper_checks"] for r in rows),
                "valid_by_deadline": {str(d): sum(r["error"] is None and r["converged"]
                    and r["independent_queue_check"] and r["wall_ms"] <= d for r in rows) for d in (50, 100)}})
    checks = {"complete_census": seen == set(expected),
              "inputs_unchanged": digest(out/"inputs.json") == reg["inputs_sha256"],
              "all_new_pairs_bitwise": all(d["comparisons"]["verified_full_paces"]["bitwise"] for d in diagnostics),
              "historical_decisions_preserved": all(d["comparisons"]["historical_full_verified_full"]["bitwise"] for d in diagnostics),
              "historical_full_paces_identical": all(d["comparisons"]["historical_full_paces"]["bitwise"] for d in diagnostics),
              "verified_scores_identical": all(d["verified_score_same"] for d in diagnostics),
              "every_exclusion_checked": all(d["all_exclusions_valid"] for d in diagnostics),
              "every_queue_replays": all(r["independent_queue_check"] for rows in records.values() for r in rows),
              "all_returns_converged": all(r["error"] is None and r["converged"] for rows in records.values() for r in rows),
              "cross_pass_outputs_identical": all(len(v) == 1 for arm in stability.values() for v in arm.values()),
              "options_unchanged": all(setup[a]["options"] == closed[a]["options"] == setup[ARMS[0]]["options"] for a in ARMS),
              "runtime_unchanged": all(runtime_identity(setup[a]["runtime"]) == runtime_identity(closed[a]["runtime"])
                    == runtime_identity(setup[ARMS[0]]["runtime"]) for a in ARMS),
              "normal_gc": all(setup[a]["gc_enabled"] and closed[a]["gc_enabled"] for a in ARMS),
              "affinity_unchanged": all(setup[a]["affinity"] == closed[a]["affinity"] == reg["affinity"] for a in ARMS),
              "sources_unchanged": reg["sources"] == source_map(read(out/"selection.json"))}
    summary = {"verified": all(checks.values()), "protocol_complete": len(samples) == 144 and reg["passes"] == 6,
               "checks": checks, "observations": len(samples),
               "pairs": len(diagnostics), "excluded_candidates": sum(d["exclusions"] for d in diagnostics),
               "per_pass": groups, "scope": reg["scope"],
               "raw_sha256": digest(out/"pairs.jsonl.gz")}
    write(out/"summary.json", summary)
    with gzip.open(out/"comparison.jsonl.gz", "wt") as stream:
        for d in diagnostics:
            stream.write(json.dumps(d)+"\n")
    write(out/"timing_rows.json", records)
    return summary


def measure(args):
    from experiments.algorithm_latency.workers import runtime_provenance
    selected = read(args.selection)
    check_baseline(selected)
    samples = samples_from(args.audit/"pairs.jsonl.gz")
    if args.limit:
        samples = samples[:args.limit]
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory")
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True, exist_ok=True)
    write(args.out/"inputs.json", samples)
    write(args.out/"selection.json", selected)
    runtime = runtime_provenance(args.runtimes)
    reg = {"schema": 1, "passes": args.passes, "arms": ARMS,
           "sources": source_map(selected), "source_archive_sha256": digest(args.audit/"pairs.jsonl.gz"),
           "inputs_sha256": digest(args.out/"inputs.json"), "selection_sha256": digest(args.selection),
           "affinity": sorted(os.sched_getaffinity(0)), "host": platform.node(), "runtime": runtime,
           "load_before": os.getloadavg(), "scope": "Retained same-input, pinned shared host; certificate-inclusive offline latency. Exclusions checked against exhaustive upper-score reference. No new closed-loop success claim."}
    write(args.out/"registration.json", reg)
    workers, setup, closed = {}, {}, {}
    try:
        for arm in ARMS:
            workers[arm] = Worker(arm, runtime["specification"]["current"],
                selected["selected_declaration"], args.out, args.generated/arm)
            setup[arm] = workers[arm].metadata
            print("prepared", arm, flush=True)
        write(args.out/"setup.json", setup)
        with gzip.open(args.out/"pairs.jsonl.gz", "wt") as stream:
            for p, i, order in schedule(len(samples), args.passes):
                outputs = {arm: workers[arm].call({"action": "request", "sample": samples[i]}) for arm in order}
                stream.write(json.dumps({"pass": p, "fixture": i, "order": order,
                    "input_sha256": samples[i]["input_sha256"], "outputs": outputs}, allow_nan=False)+"\n")
                if i == (len(samples)-1 if p % 2 == 0 else 0):
                    stream.flush()
                    print("completed pass", p+1, flush=True)
    finally:
        for arm, client in workers.items():
            closed[arm] = client.close()
        write(args.out/"closed.json", closed)
    value = report(args.out)
    write(args.out/"completion.json", {"verified": value["verified"], "load_after": os.getloadavg(),
                                      "summary_sha256": digest(args.out/"summary.json")})
    print(json.dumps({"verified": value["verified"], "checks": value["checks"]}), flush=True)
    if not value["verified"]:
        raise RuntimeError("Retained certification checks failed; all results preserved")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("measure", "worker", "report"))
    p.add_argument("--selection", type=Path, default=ROOT/"experiments/algorithm_confirmation/selection/selection.json")
    p.add_argument("--audit", type=Path, default=ROOT/"experiments/algorithm_confirmation/same_input")
    p.add_argument("--runtimes", type=Path)
    p.add_argument("--out", type=Path, default=ROOT/"rerun/numerical_certification")
    p.add_argument("--generated", type=Path, default=ROOT/"build/numerical_certification")
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="Smoke checks only; formal protocol uses all 144 observations")
    args = p.parse_args()
    if args.passes < 1 or args.limit < 0:
        p.error("Invalid pass/fixture count")
    if args.action == "worker":
        worker()
    elif args.action == "measure":
        measure(args)
    else:
        print(json.dumps(report(args.out)["checks"]))


if __name__ == "__main__":
    main()
