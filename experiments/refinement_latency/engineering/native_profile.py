"""Engineering-only native SQP profile; no production source or options change.

The root schedules this script on the workstation. It retains every submitted
request, including the first one, failed returns and normal GC. Native phases
overlap; their sum is not an end-to-end latency. Instrumentation is absent from
the plain arm and its overhead remains in the diagnostic arm's request clock.
"""
import argparse
from collections import Counter
import gc
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import resource
import time

ROOT = Path(__file__).resolve().parents[3]
PHASES = ("time_tot", "time_lin", "time_sim", "time_sim_ad", "time_sim_la",
          "time_qp", "time_qp_solver_call", "time_qp_xcond", "time_qpscaling", "time_glob")
ARMS = ("plain", "diagnostic")


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False)+"\n")


def snapshot_sources(registration):
    expected = read(registration)["sources"]
    actual = {name:digest(ROOT/name) for name in expected}
    if actual != expected:
        raise ValueError("Frozen numerical sources differ from registration")
    return actual


def select(archive, source_mode, cycles, selected_cases=None):
    manifest = read(archive/"manifest.json")
    if not all(manifest[k] for k in ("sources_unchanged", "inputs_unchanged",
                                    "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Source campaign must retain its frozen provenance")
    original = {r["start_id"] for r in manifest["frozen_inputs"]["starts"]
                if r["cohort"] == "development"}
    if not selected_cases and len(original) != 8:
        raise ValueError("Exactly the original eight development starts required")
    if selected_cases and manifest["kind"] != "immediate":
        raise ValueError("Observed-case diagnostics use the complete original immediate archive")
    samples, cases, shards = [], {}, {}
    for item in manifest["archives"]:
        path = archive/item["file"]
        sha = digest(path)
        if sha != item["sha256"]:
            raise ValueError("Source campaign shard differs")
        shards[item["file"]] = sha
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                budget = 0 if selected_cases else 50
                if (episode["mode"], episode["phase"], episode["budget_ms"]) != (source_mode, "primary", budget):
                    continue
                if selected_cases and episode["case_id"] not in selected_cases:
                    continue
                if not selected_cases and (episode["cohort"] != "development" or episode["start_id"] not in original):
                    raise ValueError("Retained/confirmation starts cannot enter engineering")
                case = episode["case_id"]
                if case in cases:
                    raise ValueError("Duplicate source episode")
                cases[case] = (episode["start_id"], episode["condition"])
                available = {r["cycle"] for r in episode["plans"]}
                if not set(cycles) <= available:
                    raise ValueError("Missing requested cycle; never replace or drop it")
                for plan in episode["plans"]:
                    if plan["cycle"] in cycles:
                        input_bytes = json.dumps({key:plan[key] for key in ("state","previous_controls","elapsed_stages")},
                                                 sort_keys=True,separators=(",",":"),allow_nan=False).encode()
                        samples.append({"case_id":case, "start_id":episode["start_id"], "cohort":episode["cohort"],
                                        "condition":episode["condition"], "cycle":plan["cycle"],
                                        "restored_input_sha256":hashlib.sha256(input_bytes).hexdigest(), "source_plan":plan})
    if selected_cases:
        if set(cases) != set(selected_cases) or len(samples) != len(selected_cases)*len(cycles):
            raise ValueError("Incomplete observed-case fixture census")
    else:
        if (len(cases) != 16 or len(samples) != 16*len(cycles)
                or Counter(start for start, _ in cases.values()) != Counter({s:2 for s in original})):
            raise ValueError("Incomplete original-start/condition census")
        if any({condition for start, condition in cases.values() if start == s} != {"nominal", "gust"}
               for s in original):
            raise ValueError("Each start requires both nominal and gust")
    samples.sort(key=lambda r:(r["cycle"], r["case_id"]))
    return samples, {"manifest_sha256":digest(archive/"manifest.json"), "shards":shards,
                     "original_starts":sorted(original), "source_mode":source_mode,
                     "observed_cases":sorted(selected_cases or []),
                     "source_config":manifest["mode_configs"][source_mode]}


def schedule(samples, repetitions=1):
    """For every cycle, half the 16 fixtures start with each arm in each pass."""
    result = []
    for repetition in range(repetitions):
        for direction in ("primary", "reverse"):
            phase = direction if repetitions == 1 else f"{direction}_{repetition+1}"
            indices = range(len(samples)) if direction == "primary" else reversed(range(len(samples)))
            for index in indices:
                order = ARMS if (index+repetition) % 2 == 0 else ARMS[::-1]
                if direction == "reverse":
                    order = order[::-1]
                result.append((phase, index, order))
    return result


class SolverProbe:
    """Delegate each original call exactly once; add only clocks/read-only stats."""
    def __init__(self, solver, horizon, backend, ledger):
        self._solver, self.horizon, self.backend, self.ledger = solver, horizon, backend, ledger

    def __getattr__(self, name):
        return getattr(self._solver, name)

    def _call(self, operation, *args, **kwargs):
        if not self.ledger["active"]:
            return getattr(self._solver, operation)(*args, **kwargs)
        before_usage = resource.getrusage(resource.RUSAGE_THREAD)
        before_wall, before_cpu = time.perf_counter_ns(), time.thread_time_ns()
        error = None
        try:
            return getattr(self._solver, operation)(*args, **kwargs)
        except Exception as exc:
            error = type(exc).__name__+": "+str(exc)
            raise
        finally:
            after_cpu, after_wall = time.thread_time_ns(), time.perf_counter_ns()
            after_usage = resource.getrusage(resource.RUSAGE_THREAD)
            record = {"operation":operation, "backend":self.backend, "horizon":self.horizon,
                      "start_monotonic_ns":before_wall, "end_monotonic_ns":after_wall,
                      "wall_ns":after_wall-before_wall, "thread_cpu_ns":after_cpu-before_cpu,
                      "minor_faults":after_usage.ru_minflt-before_usage.ru_minflt,
                      "major_faults":after_usage.ru_majflt-before_usage.ru_majflt,
                      "voluntary_switches":after_usage.ru_nvcsw-before_usage.ru_nvcsw,
                      "involuntary_switches":after_usage.ru_nivcsw-before_usage.ru_nivcsw,
                      "error":error}
            if operation == "solve":
                began = time.perf_counter_ns()
                phases, errors = {}, {}
                for field in PHASES:
                    try:
                        phases[field] = float(self._solver.get_stats(field))
                    except (ValueError, KeyError, TypeError, RuntimeError) as exc:
                        errors[field] = type(exc).__name__+": "+str(exc)
                record.update(native_phases_s=phases, phase_getter_errors=errors,
                              phase_getters_wall_ns=time.perf_counter_ns()-began)
            self.ledger["rows"].append(record)

    def solve(self):
        return self._call("solve")

    def reset(self, *args, **kwargs):
        return self._call("reset", *args, **kwargs)

    def initialize(self, *args, **kwargs):
        return self._call("initialize", *args, **kwargs)

    def recover(self):
        return self._call("recover")


def run(args):
    # Local --self-test and archive verification need no numerical dependencies.
    import numpy as np
    from experiments.execution_tail import audit
    from experiments.first_tick import controller, run as campaign

    if not hasattr(resource, "RUSAGE_THREAD"):
        raise RuntimeError("The diagnostic must run on the pinned Linux workstation")
    if not gc.isenabled():
        raise RuntimeError("Normal GC must be enabled")
    if args.out.exists():
        raise FileExistsError(args.out)
    cycles = tuple(int(v) for v in args.cycles.split(","))
    if not cycles or len(set(cycles)) != len(cycles) or 0 not in cycles:
        raise ValueError("Select distinct cycles including cycle zero")
    sources = snapshot_sources(args.registration)
    selected_cases = tuple(args.cases.split(",")) if args.cases else None
    if selected_cases and (len(set(selected_cases)) != len(selected_cases) or any(not v for v in selected_cases)):
        raise ValueError("Select distinct nonempty case identifiers")
    samples, provenance = select(args.archive, args.source_mode, cycles, selected_cases)
    expected_config = controller.FIRST_TICK_CONFIG if selected_cases else controller.PREVIOUS_CONFIG
    if provenance["source_config"] != expected_config:
        raise ValueError("Source policy differs from the exact expected archived implementation")
    if args.repeat_pairs < 1:
        raise ValueError("Repeat pairs must be positive")
    tasks = schedule(samples, args.repeat_pairs)
    controllers = {arm:controller.Controller("paces", controller.FIRST_TICK_CONFIG,
                                              args.generated/arm) for arm in ARMS}
    if args.backend == "compiled":
        from experiments.refinement_latency.engineering.alloc_backend import Refiner
        for arm, active in controllers.items():
            active.refiners = {n:Refiner(n, generated=args.generated/arm/"compiled_refinement", native=active.native,
                config=controller.FIRST_TICK_CONFIG["refiner"], io_mode="batched", pointer_mode="address",
                output_mode="arrays") for n in active.horizons}
            active.metadata["profile_refiners"] = {str(n):r.metadata for n,r in active.refiners.items()}
    ledger = {"active":False, "rows":[]}
    for refiner in controllers["diagnostic"].refiners.values():
        refiner.solver = SolverProbe(refiner.solver, refiner.horizon, "EXACT", ledger)
        if refiner.fallback is not None:
            refiner.fallback.solver = SolverProbe(refiner.fallback.solver, refiner.horizon, "GAUSS_NEWTON", ledger)
    args.out.mkdir(parents=True)
    scope = ("Previously observed cases for cause diagnosis only; not holdout, candidate selection or formal performance"
             if selected_cases else "Original eight development starts only; instrumented phase attribution, not formal performance")
    preregistered = {"scope":scope,
        "context_label":args.context_label, "source":provenance, "sources":sources,
        "script_sha256":digest(__file__), "cycles":cycles, "backend":args.backend,
        "additional_backend_source_sha256":(digest(Path(__file__).with_name("alloc_backend.py")) if args.backend == "compiled" else None),
        "controller_metadata":{arm:active.metadata for arm,active in controllers.items()},
        "schedule":[{"phase":phase, "index":index, "case_id":samples[index]["case_id"],
                     "cycle":samples[index]["cycle"], "restored_input_sha256":samples[index]["restored_input_sha256"],
                     "arms":order} for phase,index,order in tasks],
        "normal_gc":True, "gc_threshold":gc.get_threshold(),
        "thread_affinity":sorted(os.sched_getaffinity(0)), "python":platform.python_version(),
        "timing_rule":"No warm-up, idle insertion, frequency setting or discarded request; all original online work remains timed",
        "probe_rule":"Synchronous call clocks/RUSAGE and read-only solve stats remain inside diagnostic request; native phases overlap",
        "setup_rule":"Only original dimension-only solver construction before measurement; canonical fixture reset/history restore as in frozen audit",
        "request_count":len(tasks)*len(ARMS)}
    write(args.out/"registration.json", preregistered)
    compact, failures = [], []
    with gzip.open(args.out/"observations.jsonl.gz", "wt", compresslevel=6) as stream:
        for number, (phase, index, order) in enumerate(tasks):
            sample = samples[index]
            source = sample["source_plan"]
            outputs, timings, probes = {}, {}, {}
            for arm in order:
                active = controllers[arm]
                active.reset()
                active.previous = (None if source["previous_controls"] is None else
                                   np.array(source["previous_controls"], dtype=float))
                ledger["rows"] = []
                ledger["active"] = arm == "diagnostic"
                start = time.perf_counter_ns()
                outputs[arm] = campaign.timed_request(active, source["state"], source["elapsed_stages"])
                end = time.perf_counter_ns()
                ledger["active"] = False
                timings[arm] = {"outer_start_monotonic_ns":start, "outer_end_monotonic_ns":end}
                probes[arm] = ledger["rows"]
            comparison = audit.compare(outputs["plain"], outputs["diagnostic"])
            source_comparisons = {arm:audit.compare(source, outputs[arm]) for arm in ARMS}
            complete_equal = audit.output_hash(outputs["plain"]) == audit.output_hash(outputs["diagnostic"])
            row = {"phase":phase, "fixture_index":index, "case_id":sample["case_id"],
                   "start_id":sample["start_id"], "cycle":sample["cycle"], "arms":order,
                   "source_plan":source, "outputs":outputs, "probe":probes, "alignment":timings,
                   "comparison":comparison, "source_comparisons":source_comparisons,
                   "complete_non_timing_output_equal":complete_equal}
            stream.write(audit.canonical(row)+"\n")
            if not comparison["bitwise"] or not complete_equal or any(not c["bitwise"] for c in source_comparisons.values()):
                failures.append({"phase":phase, "index":index, "case_id":sample["case_id"],
                                 "cycle":sample["cycle"], "comparison":comparison,
                                 "source_comparisons":source_comparisons,
                                 "complete_non_timing_output_equal":complete_equal})
            for arm in ARMS:
                result = outputs[arm]
                compact.append({"phase":phase, "arm":arm, "case_id":sample["case_id"],
                    "cycle":sample["cycle"], "position":order.index(arm),
                    "wall_ns":result["wall_ns"], "thread_cpu_ns":result["thread_cpu_ns"],
                    "error":result.get("error"), "gc_collections":result["gc_collections"],
                    "gc_collection_ns":result["gc_collection_ns"], "component_ns":result.get("component_ns", {}),
                    "policy_component_ns":result.get("policy_component_ns", {}),
                    "probe":probes[arm]})
            if (number+1) % 8 == 0:
                print(f"native engineering profile: {number+1}/{len(tasks)} paired fixtures", flush=True)
    groups = []
    for phase in dict.fromkeys(phase for phase,_,_ in tasks):
        for arm in ARMS:
            rows = [r for r in compact if (r["phase"],r["arm"]) == (phase,arm)]
            first = [r for r in rows if r["cycle"] == 0]
            calls = [c for r in rows for c in r["probe"]]
            solves = [c for c in calls if c["operation"] == "solve"]
            groups.append({"phase":phase, "arm":arm, "requests":len(rows),
                "error_requests":sum(r["error"] is not None for r in rows),
                "wall_ms":audit.quantiles([r["wall_ns"]*1e-6 for r in rows]),
                "first_wall_ms":audit.quantiles([r["wall_ns"]*1e-6 for r in first]),
                "first_above_5ms":sum(r["wall_ns"] > 5_000_000 for r in first),
                "first_execution_positions":dict(Counter(r["position"] for r in first)),
                "gc_collections":[sum(r["gc_collections"][g] for r in rows) for g in range(3)],
                "native_phase_ms":{field:audit.quantiles([c["native_phases_s"][field]*1000 for c in solves
                                                    if field in c["native_phases_s"]]) for field in PHASES},
                "operation_ms":{op:audit.quantiles([c["wall_ns"]*1e-6 for c in calls if c["operation"] == op])
                                for op in ("reset","initialize","solve","recover")}})
    unchanged = snapshot_sources(args.registration) == sources
    result = {"registration_sha256":digest(args.out/"registration.json"),
              "raw_sha256":digest(args.out/"observations.jsonl.gz"),
              "sources_unchanged":unchanged, "requests":len(compact), "groups":groups,
              "failures":failures, "probe_records":compact,
              "interpretation":"Diagnostic timings include probe overhead; do not substitute them for production timing or infer cache/frequency causation"}
    write(args.out/"summary.json", result)
    print(json.dumps({"requests":len(compact), "failures":len(failures), "groups":groups}, indent=2))
    if failures or not unchanged:
        raise RuntimeError("Engineering full-output or provenance mismatch; all records retained")


def self_test():
    import unittest

    class Tests(unittest.TestCase):
        def test_balanced_schedule(self):
            samples = [{"cycle":cycle, "case_id":f"case_{case:02d}"}
                       for cycle in (0,7,19) for case in range(16)]
            tasks = schedule(samples)
            self.assertEqual(len(tasks), 96)
            for phase in ("primary","reverse"):
                for cycle in (0,7,19):
                    orders = [order for p,i,order in tasks if p == phase and samples[i]["cycle"] == cycle]
                    self.assertEqual(Counter(o[0] for o in orders), {"plain":8,"diagnostic":8})
            for index in range(48):
                orders = [o for _,i,o in tasks if i == index]
                self.assertEqual(orders[0],orders[1][::-1])

        def test_inactive_is_one_original_call(self):
            class Fake:
                def __init__(self): self.calls = []
                def reset(self, **kwargs): self.calls.append(("reset",kwargs)); return 17
            fake = Fake(); ledger = {"active":False,"rows":[]}
            probe = SolverProbe(fake, 30, "EXACT", ledger)
            self.assertEqual(probe.reset(reset_qp_solver_mem=1),17)
            self.assertEqual(fake.calls,[("reset",{"reset_qp_solver_mem":1})])
            self.assertEqual(ledger["rows"],[])

        def test_active_preserves_return_and_calls(self):
            from unittest.mock import patch
            from types import SimpleNamespace
            class Fake:
                def __init__(self): self.calls = []
                def solve(self): self.calls.append("solve"); return 2
                def get_stats(self, key): self.calls.append(key); return .1
                def recover(self): self.calls.append("recover"); return object()
            fake = Fake(); ledger = {"active":True,"rows":[]}
            probe = SolverProbe(fake,30,"EXACT",ledger)
            usage = SimpleNamespace(ru_minflt=0,ru_majflt=0,ru_nvcsw=0,ru_nivcsw=0)
            with patch.object(resource,"RUSAGE_THREAD",1,create=True), patch.object(resource,"getrusage",return_value=usage):
                self.assertEqual(probe.solve(),2)
            self.assertEqual(fake.calls,["solve",*PHASES])
            self.assertEqual(ledger["rows"][0]["operation"],"solve")
            self.assertEqual(ledger["rows"][0]["native_phases_s"],dict.fromkeys(PHASES,.1))
            self.assertTrue(ledger["rows"][0]["wall_ns"] >= 0)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Frozen execution_tail confirmation or development campaign")
    parser.add_argument("--source-mode", default="paces")
    parser.add_argument("--registration", type=Path, default=ROOT/"experiments/first_tick/data/registration.json")
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cycles", default="0,7,19")
    parser.add_argument("--cases", help="Explicit previously observed case IDs from first_tick immediate; diagnostic only, never holdout")
    parser.add_argument("--repeat-pairs", type=int, default=1, help="Repeated primary/reverse pairs, all retained; no discarded warm-up")
    parser.add_argument("--backend", choices=("reference","compiled"), default="reference")
    parser.add_argument("--context-label", default="observed_host_context")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if any(getattr(args,k) is None for k in ("archive","generated","out")):
            parser.error("--archive, --generated and --out are required")
        run(args)


if __name__ == "__main__":
    main()
