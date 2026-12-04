"""Strict-certificate reuse: frozen-input comparisons and inclusive timing.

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
BASELINE = ROOT/"experiments/numerical_certification/data"
FROZEN_REGISTRATION_SHA256 = "7d7ce3c1591ad1034893bfe2791a2c6112e0fbf7813a204388dc9cba7fa8f34b"
ARMS = ("baseline_full", "baseline_paces", "full", "paces")
FIELDS = ("J", "local_QP_J", "queue", "raw_queue", "raw_controls", "states",
          "nominal_states", "residuals", "initial_controls", "initial_refinement_costates",
          "solver_nominal_J", "common_rollout_J")
OPTIONAL_FIELDS = {"initial_refinement_costates"}
NUMERICAL_FILES = ("__init__.py", "run.py", "controller.py", "interval_bounds.py", "interval_bounds.c", "protocol.md")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    from experiments.fixed_nmpc.run import safe_json
    Path(path).write_text(json.dumps(safe_json(value), indent=2, allow_nan=False)+"\n")


def source_map(selection):
    check_baseline(selection)
    names = set(frozen_registration()["sources"])
    names.update(str((HERE/name).relative_to(ROOT)) for name in NUMERICAL_FILES)
    return {name: digest(ROOT/name) for name in sorted(names)}


def frozen_registration():
    path = BASELINE/"registration.json"
    if digest(path) != FROZEN_REGISTRATION_SHA256:
        raise ValueError("Frozen strict-certificate registry changed")
    value = read(path)
    if len(value.get("sources", {})) != 191:
        raise ValueError("Expected the 191 registered baseline sources")
    return value


def check_baseline(selection):
    registered = frozen_registration()
    for name, expected in registered["sources"].items():
        if not (ROOT/name).is_file() or digest(ROOT/name) != expected:
            raise ValueError("Frozen baseline source mismatch: "+name)
    if (digest(BASELINE/"selection.json") != registered["selection_sha256"]
            or selection != read(BASELINE/"selection.json")):
        raise ValueError("Frozen configuration or selected declaration changed")


def check_manifest(path, selection):
    """Require the predeclared candidate fingerprint before constructing workers."""
    manifest = read(path)
    expected = source_map(selection)
    if (manifest.get("schema") != 1 or manifest.get("sources") != expected
            or manifest.get("inputs_sha256") != digest(BASELINE/"inputs.json")
            or manifest.get("baseline_registration_sha256") != FROZEN_REGISTRATION_SHA256):
        raise ValueError("Planned candidate manifest does not match current sources and frozen inputs")
    return manifest


def input_hash(sample):
    value = {k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")}
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def frozen_samples():
    registered = frozen_registration()
    path = BASELINE/"inputs.json"
    if digest(path) != registered["inputs_sha256"]:
        raise ValueError("Frozen complete input archive changed")
    samples = read(path)
    if len(samples) != 144 or len({(s["case_id"],s["cycle"]) for s in samples}) != 144:
        raise ValueError("Expected all 144 retained observations")
    if any(input_hash(s) != s["input_sha256"] for s in samples):
        raise ValueError("Frozen input hash does not match complete values")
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
                mode = task["arm"].removeprefix("baseline_")
                factory = ("experiments.numerical_certification.controller:make_controller"
                           if task["arm"].startswith("baseline_") else
                           "experiments.certificate_reuse.controller:make_controller")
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
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m", "experiments.certificate_reuse.run", "worker"],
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
    manifest = check_manifest(out/"candidate_manifest.json", read(out/"selection.json"))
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
            if set(outputs) != set(ARMS):
                raise ValueError("Every audit row must contain all four arms")
            comparisons = {"verified_full_paces": compare(outputs["full"], outputs["paces"]),
                          "baseline_full_reuse_full": compare(outputs["baseline_full"], outputs["full"]),
                          "baseline_full_paces": compare(outputs["baseline_full"], outputs["baseline_paces"]),
                          "baseline_paces_reuse_paces": compare(outputs["baseline_paces"], outputs["paces"])}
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
            bt = outputs["baseline_full"].get("search_trace", [{}])[0]
            baseline_pt = outputs["baseline_paces"].get("search_trace", [{}])[0]
            evidence_fields = ("order", "excluded", "bound_evaluations", "certificate_work")
            screening_preserved = all(name in baseline_pt and name in pt and
                baseline_pt[name] == pt[name] for name in evidence_fields)
            baseline_scores = {int(v["N"]): (v.get("verified_cost_lower"),v.get("verified_cost_upper"))
                               for v in bt.get("solved", [])}
            new_scores = {int(v["N"]): (v.get("verified_cost_lower"),v.get("verified_cost_upper"))
                          for v in ft.get("solved", [])}
            upper_scores_preserved = (bool(baseline_scores) and baseline_scores.keys() == new_scores.keys()
                and all(np.asarray(baseline_scores[n], dtype=np.float64).tobytes() ==
                        np.asarray(new_scores[n], dtype=np.float64).tobytes()
                        and np.isfinite(baseline_scores[n]).all()
                        and np.isfinite(new_scores[n]).all() for n in baseline_scores))
            diagnostics.append({"pass": key[0], "fixture": key[1], "comparisons": comparisons,
                                "verified_score_same": new_score_same,
                                "exhaustive_intervals_preserved": upper_scores_preserved,
                                "screening_evidence_preserved": screening_preserved,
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
              "baseline_decisions_preserved": all(d["comparisons"]["baseline_full_reuse_full"]["bitwise"] for d in diagnostics),
              "baseline_full_paces_identical": all(d["comparisons"]["baseline_full_paces"]["bitwise"] for d in diagnostics),
              "baseline_paces_preserved": all(d["comparisons"]["baseline_paces_reuse_paces"]["bitwise"] for d in diagnostics),
              "exhaustive_intervals_preserved": all(d["exhaustive_intervals_preserved"] for d in diagnostics),
              "screening_evidence_preserved": all(d["screening_evidence_preserved"] for d in diagnostics),
              "verified_scores_identical": all(d["verified_score_same"] for d in diagnostics),
              "every_exclusion_checked": all(d["all_exclusions_valid"] for d in diagnostics),
              "every_queue_replays": all(r["independent_queue_check"] for rows in records.values() for r in rows),
              "all_returns_converged": all(r["error"] is None and r["converged"] for rows in records.values() for r in rows),
              "cross_pass_outputs_identical": all(len(v) == 1 for arm in stability.values() for v in arm.values()),
              "options_unchanged": all(setup[a]["options"] == closed[a]["options"] == setup[ARMS[0]]["options"] for a in ARMS),
              "runtime_unchanged": all(runtime_identity(setup[a]["runtime"]) == runtime_identity(closed[a]["runtime"])
                    == runtime_identity(setup[ARMS[0]]["runtime"]) for a in ARMS),
              "normal_gc": all(setup[a]["gc_enabled"] and closed[a]["gc_enabled"] for a in ARMS),
              "gc_thresholds_unchanged": all(setup[a]["gc_threshold"] == closed[a]["gc_threshold"]
                    == setup[ARMS[0]]["gc_threshold"] for a in ARMS),
              "affinity_unchanged": all(setup[a]["affinity"] == closed[a]["affinity"] == reg["affinity"] for a in ARMS),
              "operator_idle_declaration": reg.get("resource_declaration",{}).get("idle_confirmed") is True
                    and reg["resource_declaration"].get("exclusive_isolation_verified") is False,
              "single_pinned_cpu": len(reg["affinity"]) == 1,
              "planned_candidate_unchanged": digest(out/"candidate_manifest.json") == reg.get("candidate_manifest_sha256")
                    and manifest["sources"] == reg["sources"],
              "frozen_inputs_preserved": samples == frozen_samples()[:len(samples)]
                    and reg.get("frozen_inputs_sha256") == digest(BASELINE/"inputs.json")
                    and reg.get("baseline_registration_sha256") == FROZEN_REGISTRATION_SHA256,
              "sources_unchanged": reg["sources"] == source_map(read(out/"selection.json"))}
    summary = {"verified": all(checks.values()), "protocol_complete": len(samples) == 144 and reg["passes"] == 6,
               "checks": checks, "observations": len(samples),
               "pairs": len(diagnostics), "excluded_candidates": sum(d["exclusions"] for d in diagnostics),
               "per_pass": groups, "scope": reg["scope"],
               "raw_sha256": digest(out/"pairs.jsonl.gz")}
    summary["paired_pass_deltas"] = []
    for p in range(reg["passes"]):
        group = {g["arm"]: g for g in groups if g["pass"] == p}
        for reference, candidate in (("baseline_full", "full"), ("baseline_paces", "paces"),
                                     ("full", "paces")):
            before, after = group[reference]["wall_ms"], group[candidate]["wall_ms"]
            if before is not None and after is not None:
                summary["paired_pass_deltas"].append({"pass": p, "reference": reference,
                    "candidate": candidate, "wall_p95_delta_ms": after["p95"]-before["p95"],
                    "wall_p95_delta_percent": (100*(after["p95"]/before["p95"]-1)
                                                if before["p95"] > 0 else None),
                    "scope": "same retained inputs in one pass; no confidence interval"})
    write(out/"summary.json", summary)
    with gzip.open(out/"comparison.jsonl.gz", "wt") as stream:
        for d in diagnostics:
            stream.write(json.dumps(d)+"\n")
    write(out/"timing_rows.json", records)
    return summary


def measure(args):
    if not args.idle_confirmed:
        raise ValueError("Wait for idle soar and explicitly pass --idle-confirmed; no workers started")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise ValueError("Pin the campaign to one CPU before measuring")
    from experiments.algorithm_latency.workers import runtime_provenance
    selected = read(args.selection)
    check_baseline(selected)
    check_manifest(args.manifest, selected)
    samples = frozen_samples()
    if args.limit:
        samples = samples[:args.limit]
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory")
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True, exist_ok=True)
    write(args.out/"inputs.json", samples)
    write(args.out/"selection.json", selected)
    (args.out/"candidate_manifest.json").write_bytes(Path(args.manifest).read_bytes())
    runtime = runtime_provenance(args.runtimes)
    reg = {"schema": 1, "passes": args.passes, "arms": ARMS,
           "sources": source_map(selected),
           "baseline_registration_sha256": FROZEN_REGISTRATION_SHA256,
           "candidate_manifest_sha256": digest(args.out/"candidate_manifest.json"),
           "frozen_inputs_sha256": digest(BASELINE/"inputs.json"),
           "inputs_sha256": digest(args.out/"inputs.json"), "selection_sha256": digest(args.selection),
           "affinity": affinity, "host": platform.node(), "runtime": runtime,
           "resource_declaration": {"idle_confirmed": True,
               "basis": "explicit operator --idle-confirmed declaration",
               "note": args.idle_note, "exclusive_isolation_verified": False},
           "load_before": os.getloadavg(), "scope": "Frozen same-input, single-CPU offline audit on operator-declared idle host; no verified OS isolation. Both baseline and reuse retain strict outward certification. Complete-request times include preparation, certification and refinement. No new closed-loop success or hard-deadline claim."}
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
    p.add_argument("--selection", type=Path, default=BASELINE/"selection.json")
    p.add_argument("--manifest", type=Path, default=HERE/"candidate_manifest.json")
    p.add_argument("--runtimes", type=Path)
    p.add_argument("--out", type=Path, default=ROOT/"rerun/certificate_reuse")
    p.add_argument("--generated", type=Path, default=ROOT/"build/certificate_reuse")
    p.add_argument("--passes", type=int, default=6)
    p.add_argument("--limit", type=int, default=0, help="Smoke checks only; formal protocol uses all 144 observations")
    p.add_argument("--idle-confirmed", action="store_true",
                   help="Operator confirms the host is idle and dedicated for this run; not OS isolation proof")
    p.add_argument("--idle-note", default="", help="Optional operator description of the reserved idle period")
    args = p.parse_args()
    if args.passes < 1 or not 0 <= args.limit <= 144:
        p.error("Invalid pass/fixture count")
    if args.action == "worker":
        worker()
    elif args.action == "measure":
        if args.runtimes is None:
            p.error("measure requires the frozen native runtime via --runtimes")
        measure(args)
    else:
        print(json.dumps(report(args.out)["checks"]))


if __name__ == "__main__":
    main()
