"""Inclusive single-CPU comparison of strict certification scheduling and witnesses.

Prepare inputs before examining prospective outputs; freeze sources after retained
development; measure into a new directory. Report/audit never launches a solver.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import gc
import gzip
import hashlib
from itertools import groupby
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import traceback

import numpy as np

from experiments.certificate_reuse import run as old
from . import inputs

ROOT, BASELINE = old.ROOT, old.BASELINE
HERE = Path(__file__).resolve().parent
ARMS = ("full", "paces", "budget", "witness", "combined")
read, write, digest = old.read, old.write, old.digest


def raw_paths(data, passes=None):
    """Read legacy single archives or the exact declared per-pass shard census."""
    data = Path(data)
    single = data/"pairs.jsonl.gz"
    shards = sorted(data.glob("pairs-*.jsonl.gz"))
    reg = read(data/"registration.json")
    passes = reg["passes"] if passes is None else passes
    layout = reg.get("raw_layout")
    if single.exists():
        if shards or layout == "per_pass":
            raise ValueError("Mixed or undeclared raw archive layout")
        return [single]
    expected = [data/f"pairs-{p:03d}.jsonl.gz" for p in range(passes)]
    if shards != expected or layout not in (None, "per_pass"):
        raise ValueError("Missing or extra raw pass shards")
    return expected


def raw_identity(data):
    paths = raw_paths(data)
    files = {p.name: digest(p) for p in paths}
    identity = (files["pairs.jsonl.gz"] if list(files) == ["pairs.jsonl.gz"] else
                hashlib.sha256(json.dumps(files, sort_keys=True, separators=(",", ":")).encode()).hexdigest())
    return files, identity


def raw_rows(data):
    for path in raw_paths(data):
        with gzip.open(path, "rt") as stream:
            for line in stream:
                yield json.loads(line)


def source_map():
    """Bind the old 197+450 source closure and only new numerical/support files."""
    selection = read(BASELINE/"selection.json")
    names = old.source_map(selection)
    supplemental = read(ROOT/"experiments/certificate_reuse/rental_retest/evidence/supplemental_sources.json")
    for name, expected in supplemental["files"].items():
        if digest(ROOT/name) != expected:
            raise ValueError("Historical supplemental source changed: "+name)
        names[name] = expected
    for path in HERE.iterdir():
        if path.is_file() and path.suffix in (".py", ".c", ".h", ".cpp"):
            names[str(path.relative_to(ROOT))] = digest(path)
    names[str((HERE/"protocol.md").relative_to(ROOT))] = digest(HERE/"protocol.md")
    return dict(sorted(names.items()))


def freeze(plan):
    plan = Path(plan)
    inputs.check(plan)
    path = plan/"candidate_manifest.json"
    if path.exists():
        raise FileExistsError("Candidate manifest exists; do not overwrite a registration")
    value = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
             "sources": source_map(), "inputs_sha256": digest(plan/"inputs.json"),
             "input_registration_sha256": digest(plan/"input_registration.json"),
             "selection_sha256": digest(BASELINE/"selection.json"),
             "arms": list(ARMS), "passes": 6,
             "scope": "Prospective outputs must not tune this frozen candidate. Retained inputs are diagnostic/regression data."}
    write(path, value)
    return value


def check_manifest(plan):
    plan = Path(plan)
    values = inputs.check(plan)
    value = read(plan/"candidate_manifest.json")
    if (value.get("schema") != 1 or value["sources"] != source_map()
            or value["inputs_sha256"] != digest(plan/"inputs.json")
            or value["input_registration_sha256"] != digest(plan/"input_registration.json")
            or value["selection_sha256"] != digest(BASELINE/"selection.json")
            or value["arms"] != list(ARMS)):
        raise ValueError("Premeasurement source/input registration changed")
    return values, value


def schedule(count, passes):
    """Rotate all five positions across fixtures; reverse each paired pass."""
    for p in range(passes):
        for i in (range(count) if p % 2 == 0 else reversed(range(count))):
            shift = (i+2*(p//2)) % len(ARMS)
            order = ARMS[shift:]+ARMS[:shift]
            if p % 2:
                order = order[::-1]
            yield p, i, order


def worker():
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc.run import safe_json
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    from experiments.algorithm_latency.engineering.costate_development import check_queue
    from .controller import make_controller
    active = None
    for line in sys.stdin:
        stop = False
        try:
            task = json.loads(line)
            if task["action"] == "init":
                verify_runtime("AVX", require_loaded=False)
                active = make_controller(task["arm"], task["declaration"]["config"], Path(task["generated"]))
                answer = {"metadata": active.metadata, "options": options_snapshot(active),
                          "runtime": verify_runtime("AVX", require_loaded=True),
                          "affinity": sorted(os.sched_getaffinity(0)),
                          "gc_enabled": gc.isenabled(), "gc_threshold": gc.get_threshold()}
            elif task["action"] == "request":
                sample = task["sample"]
                active.reset()
                active.previous = (None if sample["previous_controls"] is None else
                                   np.array(sample["previous_controls"], dtype=float))
                answer = timer.timed_request(active, sample["state"], sample["elapsed_stages"])
                try:
                    check_queue(sample["state"], answer, "paces")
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
                raise ValueError("Unknown worker action")
            output.write(json.dumps({"ok": True, "result": safe_json(answer)}, allow_nan=False)+"\n")
        except Exception as exc:
            output.write(json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()})+"\n")
        if stop:
            break


class Worker(old.Worker):
    def __init__(self, arm, spec, declaration, out, generated):
        self.log = (out/(arm+".log")).open("w")
        env = os.environ.copy() | spec["env"]
        env["PYTHONPATH"] = str(ROOT)+os.pathsep+env.get("PYTHONPATH", "")
        for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
            env[key] = "1"
        self.process = subprocess.Popen([spec["python"], "-B", "-u", "-m", "experiments.certificate_budget.run", "worker"],
            cwd=ROOT, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        self.metadata = self.call({"action": "init", "arm": arm, "declaration": declaration,
                                   "generated": str(generated.resolve())})


def _integer(value):
    return type(value) is int and value >= 0


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and np.isfinite(value)


def audit_trace(plan, reference, arm):
    """Check recorded arithmetic/work/timer evidence, not re-prove JSON bounds."""
    checks = {}
    def check(key, condition):
        checks[key] = bool(condition)
    try:
        trace = plan["search_trace"][0]
        horizons, solved, excluded = trace["horizons"], trace["solved"], trace["excluded"]
        solved_h = [s["N"] for s in solved]
        excluded_h = [int(h) for h in excluded]
        check("horizon_domain", horizons == list(range(30, 61, 5)))
        check("solved_partition", len(set(solved_h)) == len(solved_h)
              and not set(solved_h).intersection(excluded_h)
              and set(solved_h).union(excluded_h) == set(horizons))
        check("solved_order", solved_h == trace["order"])
        check("candidate_count", trace["candidate_solves"] == len(solved) == plan["proposal_qps"])
        scores = {s["N"]: s["verified_cost_upper"] for s in solved}
        check("finite_candidate_intervals", all(_finite(s["verified_cost_lower"])
              and _finite(s["verified_cost_upper"]) and s["verified_cost_lower"] <= s["verified_cost_upper"] for s in solved))
        selected = min(scores, key=lambda n: (scores[n], n))
        check("canonical_selected", selected == trace["selected_horizon"] == plan["T"]
              and scores[selected] == trace["selected_upper_score"] == plan["verified_local_QP_upper"])
        full_trace = reference["search_trace"][0]
        full_scores = {s["N"]: s["verified_cost_upper"] for s in full_trace["solved"]}
        check("reference_score_identity", trace["selected_upper_score"] == full_trace["selected_upper_score"])
        check("strict_exclusions", all(_finite(e["lower"]) and _finite(e["upper"])
              and full_scores[int(n)] >= e["lower"] > e["upper"] >= trace["selected_upper_score"]
              and e["verified"] is True and e["guard"] == 0
              and e["comparison"] == "strict_interval_separation" for n, e in excluded.items()))
        work = trace["certificate_work"]
        check("upper_count", work["upper_calls"] == len(solved) <= work["max_upper_calls"] == len(horizons))
        check("lower_budget", _integer(work["lower_calls"])
              and work["lower_calls"] <= work["max_lower_calls"] <= 2*len(horizons)+1)
        check("reported_budget", work["budget_respected"] is True)
        check("witness_pass_budgets", all(_integer(work[k+"_witness_passes"])
              and work[k+"_witness_passes"] <= work["max_"+k+"_witness_passes"] == 1
              for k in ("free", "face")))
        if arm == "full":
            check("full_exhaustive", len(solved) == len(horizons) and not excluded and work["lower_calls"] == 0)
        components = trace["certificate_components_ns"]
        check("certificate_sum", all(_integer(v) for v in components.values())
              and sum(components.values()) == trace["certificate_ns"] == plan["certificate_ns"])
        check("timer_nesting", trace["certificate_ns"]+trace["native_qp_ns"] <=
              plan["policy_component_ns"]["search"] <= plan["backend_wall_ns"] <= plan["wall_ns"])
        check("timer_integers", all(_integer(plan[k]) for k in ("wall_ns", "thread_cpu_ns", "backend_wall_ns", "certificate_ns")))
        check("policy_timer_partition", all(_integer(v) for v in plan["policy_component_ns"].values())
              and sum(plan["policy_component_ns"].values()) <= plan["backend_wall_ns"])
        check("queue_replay", plan.get("independent_queue_check") is True)
        check("converged", "error" not in plan and plan.get("converged") is True)
        check("failure_fallback", not trace.get("certificate_failures") or trace["fallback_to_enumeration"] is True)
        if arm in ("budget", "combined"):
            scheduler = trace["certification_scheduler"]
            check("scheduler_enabled", scheduler["enabled"] is True)
            names = ("optional_spent_ns", "budget_ns", "initial_budget_ns", "earned_budget_ns",
                     "max_atomic_optional_ns", "budget_check_overshoot_ns", "bootstrap_ns",
                     "validation_credit_ns", "estimated_candidate_ns")
            check("scheduler_budget_counters", all(_integer(scheduler[n]) for n in names))
            optional = sum(components.get(n, 0) for n in
                           ("witness_generation_ns", "dual_validation_ns", "face_generation_ns"))
            check("scheduler_optional_sum", scheduler["optional_spent_ns"] == optional)
            check("scheduler_budget_sum", scheduler["budget_ns"] ==
                  scheduler["initial_budget_ns"]+scheduler["earned_budget_ns"])
            check("scheduler_bootstrap_sum", scheduler["initial_budget_ns"] ==
                  scheduler["bootstrap_ns"]+scheduler["validation_credit_ns"])
            check("scheduler_bootstrap_timed", scheduler["bootstrap_ns"] <=
                  components["witness_generation_ns"] and
                  (work["free_witness_passes"] != 0 or scheduler["bootstrap_ns"] == 0))
            c0, rho = scheduler["estimated_candidate_ns"], scheduler["budget_fraction"]
            credit = int(max(c0, rho*c0*(len(horizons)-1))) if rho else 0
            check("scheduler_validation_credit", _finite(rho) and 0 <= rho <= 1
                  and scheduler["validation_credit_ns"] == credit)
            check("scheduler_earned_only_by_exclusion", scheduler["earned_budget_ns"] == len(excluded)*c0)
            free_targets, estimates = scheduler["initial_free_targets"], scheduler["face_estimates"]
            check("scheduler_initial_target_count", _integer(free_targets) and free_targets <= len(horizons)
                  and (work["free_witness_passes"] != 0 or free_targets == 0))
            check("scheduler_face_estimate_formula", isinstance(estimates, list) and all(
                free_targets > 0 and e["initial_free_targets"] == free_targets
                and e["bootstrap_ns"] == scheduler["bootstrap_ns"]
                and _integer(e["target_count"]) and 0 < e["target_count"] <= free_targets
                and e["target_count"] == len(e["targets"]) == len(set(e["targets"]))
                and set(e["targets"]) <= set(horizons)
                and e["estimated_ns"] == (e["bootstrap_ns"]*e["target_count"]+free_targets-1)//free_targets
                and type(e["remaining_budget_ns"]) is int and type(e["admitted"]) is bool
                and (not e["admitted"] or e["estimated_ns"] <= e["remaining_budget_ns"])
                for e in estimates))
            check("scheduler_face_admission_count", sum(e["admitted"] for e in estimates) == work["face_witness_passes"])
            check("scheduler_atomic_overrun_bound", optional <=
                  scheduler["budget_ns"]+scheduler["max_atomic_optional_ns"])
            check("scheduler_overrun_report", scheduler["budget_check_overshoot_ns"] ==
                  max(0, optional-scheduler["budget_ns"]))
            check("scheduler_timed", "scheduling_ns" in components)
    except (KeyError, TypeError, ValueError, IndexError) as exc:
        check("complete_trace_schema", False)
        return {"passed": False, "checks": checks, "schema_error": str(exc)}
    return {"passed": all(checks.values()), "checks": checks}


def statistics(rows):
    return {"count": len(rows),
        **{k: ({"mean": float(np.mean([r[k] for r in rows]))} |
                old.quantiles([r[k] for r in rows])) if rows else None
           for k in ("wall_ms", "cpu_ms", "certificate_ms")},
        "proposal_qps": sum(r["proposal_qps"] for r in rows),
        "full_scan_requests": sum(r["proposal_qps"] == 7 for r in rows),
        "fallback_requests": sum(r["fallback"] for r in rows),
        "invalid_returns": sum(not r["valid"] for r in rows),
        "valid_by_deadline": {str(d): sum(r["valid"] and r["wall_ms"] <= d for r in rows) for d in (50, 100)}}


def report(out, save=True):
    out = Path(out)
    reg, setup, closed = (read(out/name) for name in ("registration.json", "setup.json", "closed.json"))
    samples = read(out/"inputs.json")
    manifest = read(out/"candidate_manifest.json")
    expected = {(p, i): list(order) for p, i, order in schedule(len(samples), reg["passes"])}
    seen, diagnostics, records = set(), [], []
    stability = {a: {} for a in ARMS}
    check_counts, failed_counts = Counter(), Counter()
    for row in raw_rows(out):
            key = row["pass"], row["fixture"]
            if key in seen or expected.get(key) != row["order"]:
                raise ValueError("Repeated/unregistered/reordered raw comparison")
            seen.add(key)
            if row["input_sha256"] != samples[key[1]]["input_sha256"] or set(row["outputs"]) != set(ARMS):
                raise ValueError("Raw input/arm identity mismatch")
            reference = row["outputs"]["full"]
            diag = {"pass": key[0], "fixture": key[1], "comparisons": {}, "traces": {}}
            for arm, plan in row["outputs"].items():
                if arm != "full":
                    diag["comparisons"][arm] = old.compare(reference, plan)
                audited = audit_trace(plan, reference, arm)
                diag["traces"][arm] = audited
                for name, ok in audited["checks"].items():
                    check_counts[name] += 1
                    failed_counts[name] += not ok
                trace = (plan.get("search_trace") or [{}])[0]
                valid = "error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True
                records.append({"pass": key[0], "fixture": key[1], "arm": arm,
                    "cohort": inputs.cohort(samples[key[1]]),
                    "wall_ms": plan["wall_ns"]*1e-6,
                    "cpu_ms": plan["thread_cpu_ns"]*1e-6,
                    "certificate_ms": plan.get("certificate_ns", 0)*1e-6,
                    "proposal_qps": plan.get("proposal_qps", 0),
                    "refinement_qps": plan.get("refinement_qps", 0),
                    "fallback": bool(trace.get("fallback_to_enumeration", False)),
                    "valid": valid, "error": plan.get("error")})
                h = hashlib.sha256(json.dumps({k: plan.get(k) for k in (*old.FIELDS, "T")}, sort_keys=True).encode()).hexdigest()
                stability[arm].setdefault(key[1], set()).add(h)
            diagnostics.append(diag)
    registered_values = inputs.samples()
    checks = {"complete_census": seen == set(expected),
        "inputs_hash": digest(out/"inputs.json") == reg["inputs_sha256"],
        "input_values_hash": all(old.input_hash(s) == s["input_sha256"] for s in samples),
        "registered_input_subset": samples == [registered_values[i] for i in reg["input_indices"]],
        "sources_unchanged": reg["sources"] == manifest["sources"] == source_map(),
        "manifest_hash": digest(out/"candidate_manifest.json") == reg["candidate_manifest_sha256"],
        "input_registration_hash": digest(out/"input_registration.json") == reg["input_registration_sha256"],
        "selection_hash": digest(out/"selection.json") == reg["selection_sha256"] == manifest["selection_sha256"],
        "all_decisions_bitwise": all(c["bitwise"] for d in diagnostics for c in d["comparisons"].values()),
        "all_trace_checks": all(d["passed"] for x in diagnostics for d in x["traces"].values()),
        "cross_pass_outputs_identical": all(len(h) == 1 for arm in stability.values() for h in arm.values()),
        "options_unchanged": all(setup[a]["options"] == closed[a]["options"] == setup["full"]["options"] for a in ARMS),
        "runtime_unchanged": all(old.runtime_identity(setup[a]["runtime"]) == old.runtime_identity(closed[a]["runtime"])
                                 == old.runtime_identity(setup["full"]["runtime"]) for a in ARMS),
        "single_pinned_cpu": len(reg["affinity"]) == 1,
        "affinity_unchanged": all(setup[a]["affinity"] == closed[a]["affinity"] == reg["affinity"] for a in ARMS),
        "normal_gc": all(setup[a]["gc_enabled"] and closed[a]["gc_enabled"] for a in ARMS),
        "gc_thresholds_unchanged": all(setup[a]["gc_threshold"] == closed[a]["gc_threshold"] == setup["full"]["gc_threshold"] for a in ARMS)}
    cohorts = ("all", "retained", "retained_cold", "retained_warm", "prospective_cold")
    def subset(p, arm, cohort):
        return [r for r in records if (p is None or r["pass"] == p) and r["arm"] == arm
                and (cohort == "all" or r["cohort"] == cohort or cohort == "retained" and r["cohort"].startswith("retained_"))]
    groups = [{"pass": p, "arm": a, "cohort": c, **statistics(subset(p, a, c))}
              for p in range(reg["passes"]) for a in ARMS for c in cohorts]
    aggregate = [{"arm": a, "cohort": c, **statistics(subset(None, a, c))} for a in ARMS for c in cohorts]
    raw_files, raw_sha = raw_identity(out)
    summary = {"verified": all(checks.values()), "checks": checks,
        "protocol_complete": len(samples) == 192 and reg["passes"] == 6 and reg["input_indices"] == list(range(192)),
        "observations": len(samples), "comparison_groups": len(diagnostics),
        "returns": len(records), "per_pass": groups, "aggregate": aggregate,
        "trace_checks": dict(check_counts), "trace_failures": {k: v for k, v in failed_counts.items() if v},
        "scope": reg["scope"], "raw_sha256": raw_sha, "raw_files": raw_files,
        "raw_identity_rule": "single-file SHA256 for legacy data; SHA256 of sorted compact filename-to-SHA256 JSON for per-pass shards"}
    if save:
        write(out/"summary.json", summary)
        write(out/"timing_rows.json", records)
        with gzip.open(out/"comparison.jsonl.gz", "wt") as stream:
            for diag in diagnostics:
                stream.write(json.dumps(diag)+"\n")
    return summary


def measure(args):
    if not args.idle_confirmed:
        raise ValueError("Explicit --idle-confirmed instance declaration required")
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) != 1:
        raise ValueError("Pin the launcher and inherited workers to one CPU")
    values, manifest = check_manifest(args.plan)
    from experiments.algorithm_latency.workers import runtime_provenance
    from experiments.certificate_reuse.rental_retest.campaign import quiet_probe, resources
    indices = [i for i, s in enumerate(values) if args.cohort == "all" or
               inputs.cohort(s) == args.cohort or args.cohort == "retained" and i < 144]
    if args.limit:
        indices = indices[:args.limit]
    if not indices:
        raise ValueError("Empty input selection")
    if args.out.exists():
        raise FileExistsError("Use a fresh output directory; failures must be retained")
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True, exist_ok=True)
    quiet = quiet_probe()
    write(args.out/"quiet_probe.json", quiet)
    write(args.out/"resources_before.json", resources(affinity[0]))
    if quiet["unexpected_active_processes"]:
        raise RuntimeError("Unexpected activity within allocated instance; preserve this failed preflight")
    samples = [values[i] for i in indices]
    write(args.out/"inputs.json", samples)
    selected = read(BASELINE/"selection.json")
    write(args.out/"selection.json", selected)
    for name in ("candidate_manifest.json", "input_registration.json"):
        (args.out/name).write_bytes((args.plan/name).read_bytes())
    runtime = runtime_provenance(args.runtimes)
    reg = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "passes": args.passes, "arms": list(ARMS), "input_indices": indices, "raw_layout": "per_pass",
        "sources": manifest["sources"], "candidate_manifest_sha256": digest(args.out/"candidate_manifest.json"),
        "input_registration_sha256": digest(args.out/"input_registration.json"),
        "inputs_sha256": digest(args.out/"inputs.json"), "selection_sha256": digest(args.out/"selection.json"),
        "affinity": affinity, "host": platform.node(), "runtime": runtime,
        "resource_declaration": {"idle_confirmed": True, "note": args.idle_note,
                                 "exclusive_physical_host_verified": False},
        "scope": "Same-input, sequential single-CPU offline comparison on the user-reserved rented instance. Physical host isolation unverified. All certification, scheduling, fallback, refinement, binding and complete-queue validation are timed. RPC/serialization and independent replay excluded. 50/100-ms valid completions are not new closed-loop success rates or 5-ms first-command measurements."}
    write(args.out/"registration.json", reg)
    workers, setup, closed = {}, {}, {}
    try:
        for arm in ARMS:
            workers[arm] = Worker(arm, runtime["specification"]["current"], selected["selected_declaration"], args.out, args.generated/arm)
            setup[arm] = workers[arm].metadata
            print("prepared", arm, flush=True)
        write(args.out/"setup.json", setup)
        for p, rows in groupby(schedule(len(samples), args.passes), key=lambda row: row[0]):
            with gzip.open(args.out/f"pairs-{p:03d}.jsonl.gz", "wt") as stream:
                for _, i, order in rows:
                    outputs = {}
                    for arm in order:
                        outputs[arm] = workers[arm].call({"action": "request", "sample": samples[i]})
                    stream.write(json.dumps({"pass": p, "fixture": i, "order": order,
                        "input_sha256": samples[i]["input_sha256"], "outputs": outputs}, allow_nan=False)+"\n")
            print("completed pass", p+1, flush=True)
    finally:
        for arm, client in workers.items():
            closed[arm] = client.close()
        write(args.out/"closed.json", closed)
        write(args.out/"resources_after.json", resources(affinity[0]))
    value = report(args.out)
    write(args.out/"completion.json", {"verified": value["verified"], "finished_utc": datetime.now(timezone.utc).isoformat(),
        "summary_sha256": digest(args.out/"summary.json")})
    print(json.dumps({"verified": value["verified"], "checks": value["checks"]}), flush=True)
    if not value["verified"]:
        raise RuntimeError("Retained decision/work checks failed; all raw outputs remain")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "freeze", "measure", "worker", "report", "audit"))
    parser.add_argument("--out", type=Path, default=HERE/"planned")
    parser.add_argument("--plan", type=Path, default=HERE/"planned")
    parser.add_argument("--runtimes", type=Path)
    parser.add_argument("--generated", type=Path, default=ROOT/"build/certificate_budget")
    parser.add_argument("--passes", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--cohort", choices=("all", "retained", "retained_cold", "retained_warm", "prospective_cold"), default="all")
    parser.add_argument("--idle-confirmed", action="store_true")
    parser.add_argument("--idle-note", default="User-reserved rented instance; physical host isolation unverified")
    args = parser.parse_args()
    if args.passes < 1 or not 0 <= args.limit <= 192:
        parser.error("Invalid pass or fixture count")
    if args.action == "worker":
        worker()
    elif args.action == "prepare":
        inputs.prepare(args.out)
        print("registered inputs", args.out)
    elif args.action == "freeze":
        print(json.dumps(freeze(args.out)))
    elif args.action == "measure":
        if args.runtimes is None:
            parser.error("measure requires --runtimes")
        measure(args)
    else:
        value = report(args.out, save=args.action == "report")
        print(json.dumps(value if args.action == "audit" else value["checks"]))
        if not value["verified"]:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
