"""Original-development-only, streamed array-recovery equivalence and diagnosis.

The optional native phase probe is engineering instrumentation, never a formal
timing arm. Production Refiner does not acquire these counters or phase stats.
"""
import argparse
import gc
import gzip
import hashlib
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter_ns, thread_time_ns

import numpy as np

from experiments.fixed_nmpc.run import safe_json
from experiments.nonlinear_screen.backend import NativeFlight
from experiments.tail_latency.backend import Refiner as FrozenRefiner
from experiments.tail_latency.controller import PREVIOUS_CONFIG
from experiments.runtime_tail.backend import Refiner


PHASES = ("time_tot", "time_lin", "time_sim", "time_sim_ad", "time_sim_la",
          "time_qp", "time_qp_solver_call", "time_qp_xcond", "time_qpscaling", "time_glob")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def episodes(path, mode):
    found = []
    for file in sorted(Path(path).glob("episodes-*.jsonl.gz")):
        with gzip.open(file, "rt") as handle:
            for line in handle:
                row = json.loads(line)
                if row["mode"] == mode and row["phase"] == "primary":
                    assert row["cohort"] == "development"
                    found.append(row)
    assert len(found) == 16 and len({e["start_id"] for e in found}) == 8
    return found


class NativeProbe:
    """Instrument a prepared solver without changing its numerical calls."""
    def __init__(self, solver):
        self.solver, self.rows = solver, []

    def __getattr__(self, name):
        return getattr(self.solver, name)

    def solve(self):
        began, cpu = perf_counter_ns(), thread_time_ns()
        before = resource.getrusage(resource.RUSAGE_THREAD)
        status = self.solver.solve()
        after = resource.getrusage(resource.RUSAGE_THREAD)
        ended_cpu, ended = thread_time_ns(), perf_counter_ns()
        # Stats are sampled after the measured native interval but still inside
        # the instrumented request. Native phase timings overlap: never sum them.
        phases = {key:float(self.solver.get_stats(key)) for key in PHASES}
        self.rows.append({"status":status, "wall_ns":ended-began,
                          "cpu_ns":ended_cpu-cpu,
                          "minor_faults":after.ru_minflt-before.ru_minflt,
                          "major_faults":after.ru_majflt-before.ru_majflt,
                          "voluntary_switches":after.ru_nvcsw-before.ru_nvcsw,
                          "involuntary_switches":after.ru_nivcsw-before.ru_nivcsw,
                          "phases_s":phases})
        return status


class GCProbe:
    def __init__(self):
        self.active, self.rows, self.start = False, [], None

    def __call__(self, phase, info):
        if phase == "start":
            self.start = (perf_counter_ns(), int(info["generation"]), self.active)
        elif self.start is not None:
            began, generation, active = self.start
            if active and self.active:
                self.rows.append({"generation":generation,
                                  "wall_ns":perf_counter_ns()-began,
                                  "collected":info["collected"]})
            self.start = None


def numerical(value):
    """Bit patterns preserve signed zero and any nonfinite failed iterates."""
    if isinstance(value, dict):
        return {key:numerical(v) for key, v in value.items()
                if not key.endswith("_ns") and key != "solver_time_s"}
    if isinstance(value, (np.ndarray, list, tuple)):
        try:
            array = np.asarray(value)
            if array.dtype.kind in "fiu" and array.ndim:
                array = np.asarray(value, dtype=np.float64)
                return {"shape":list(array.shape), "bytes":array.tobytes().hex()}
        except (ValueError, TypeError):
            pass
        return [numerical(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return {"float64":np.float64(value).tobytes().hex()}
    return value


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--diagnostic", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    cases = {"explicit":episodes(args.development/"candidate_03", "paces"),
             "fixed":episodes(args.development/"anchors", "fixed_prepared")}
    horizons = sorted({p["T"] for cohort in cases.values() for e in cohort for p in e["plans"]})
    # Identical frozen NativeFlight isolates result representation. The separate
    # factorial campaign evaluates the new borrowed-address native bridge.
    native = NativeFlight(args.generated)
    constructors = {"legacy":FrozenRefiner, "arrays":Refiner}
    solvers = {mode:{n:constructor(n, generated=args.generated/mode, native=native,
                                  config=PREVIOUS_CONFIG["refiner"], io_mode="prepared")
                     for n in horizons} for mode, constructor in constructors.items()}
    if args.diagnostic:
        for family in solvers.values():
            for solver in family.values():
                solver.solver = NativeProbe(solver.solver)
                if solver.fallback:
                    solver.fallback.solver = NativeProbe(solver.fallback.solver)
    probe = GCProbe()
    gc.callbacks.append(probe)
    compact, retained = [], {}
    with gzip.open(args.out/"pairs.jsonl.gz", "wt", compresslevel=6) as archive:
        for population, cohort in cases.items():
            for order in ("primary", "reverse"):
                for e in cohort if order == "primary" else reversed(cohort):
                    for family in solvers.values():
                        for solver in family.values():
                            solver.reset()
                    for index, plan in enumerate(e["plans"]):
                        n, seed = plan["T"], None
                        if population == "explicit":
                            trace = plan["search_trace"][0]
                            seed = np.asarray(next(s["controls"] for s in trace["solved"]
                                                   if s["N"] == trace["selected_horizon"]))
                        outputs, diagnostics = {}, {}
                        modes = ("legacy", "arrays") if (index+(order == "reverse")) % 2 == 0 else ("arrays", "legacy")
                        for mode in modes:
                            solver = solvers[mode][n]
                            if args.diagnostic:
                                solver.solver.rows.clear()
                                if solver.fallback:
                                    solver.fallback.solver.rows.clear()
                            probe.rows, probe.active = [], True
                            before, cpu = perf_counter_ns(), thread_time_ns()
                            answer = solver.request(np.asarray(plan["state"]),
                                elapsed_stages=plan["elapsed_stages"], seed_u=seed,
                                reset_memory=population == "explicit")
                            ended_cpu, ended = thread_time_ns(), perf_counter_ns()
                            probe.active = False
                            assert "error" not in answer, (population, e["case_id"], index, mode, answer.get("error"))
                            diagnostics[mode] = {"outer_wall_ns":ended-before,
                                                 "outer_cpu_ns":ended_cpu-cpu,
                                                 "gc_events":probe.rows}
                            if args.diagnostic:
                                diagnostics[mode]["native"] = {"exact":list(solver.solver.rows),
                                    "fallback":list(solver.fallback.solver.rows) if solver.fallback else []}
                            outputs[mode] = answer
                        # Keep only one returned snapshot per horizon, not all
                        # rows; verify subsequent requests cannot mutate it.
                        if n in retained:
                            for value, snapshot in retained[n]:
                                assert np.array_equal(value, snapshot), "A later solve mutated an owned result"
                        retained[n] = [(outputs["arrays"][key], outputs["arrays"][key].copy())
                                       for key in ("raw_controls", "raw_queue", "queue", "nominal_states")]
                        left, right = numerical(outputs["legacy"]), numerical(outputs["arrays"])
                        mismatch = [key for key in sorted(set(left)|set(right)) if left.get(key) != right.get(key)]
                        row = {"population":population, "order":order, "case_id":e["case_id"],
                               "cycle":plan["cycle"], "mismatches":mismatch,
                               "diagnostics":diagnostics, **outputs}
                        archive.write(json.dumps(safe_json(row), separators=(",", ":"), allow_nan=False)+"\n")
                        compact.append({"population":population, "order":order, "case_id":e["case_id"],
                                        "cycle":plan["cycle"], "mismatches":mismatch,
                                        "diagnostics":diagnostics,
                                        "components":{k:v.get("component_ns", {}) for k, v in outputs.items()}})
                    print(population, order, e["case_id"], "complete", flush=True)
    gc.callbacks.remove(probe)
    summary = []
    for population in cases:
        for order in ("primary", "reverse"):
            rows = [r for r in compact if r["population"] == population and r["order"] == order]
            for mode in constructors:
                group = {"population":population, "order":order, "mode":mode, "requests":len(rows),
                         "mismatched_requests":sum(bool(r["mismatches"]) for r in rows),
                         "gc_requests":sum(bool(r["diagnostics"][mode]["gc_events"]) for r in rows)}
                for label, samples in [("wall", [r["diagnostics"][mode]["outer_wall_ns"] for r in rows]),
                                       ("cpu", [r["diagnostics"][mode]["outer_cpu_ns"] for r in rows])]+[
                        (phase, [r["components"][mode].get(phase, 0) for r in rows])
                        for phase in ("initialize", "solve", "recover")]:
                    group[label] = {f"p{p}_ms":float(np.percentile(samples, p))*1e-6 for p in (50, 95, 100)}
                summary.append(group)
    root = Path(__file__).resolve().parents[4]
    source_paths = ("experiments/runtime_tail/backend.py", "experiments/tail_latency/backend.py",
                    "experiments/refinement_frontier/backend.py", "experiments/nonlinear_screen/backend.py")
    manifest = {"scope":"All eight original development starts, nominal/gust only; refinement engineering, no retained cases or closed-loop timing",
        "pairs":len(compact), "complete_output_mismatch_pairs":sum(bool(r["mismatches"]) for r in compact),
        "ownership":"All four returned arrays checked across subsequent solves; at most one snapshot per horizon retained",
        "native_bridge":"Frozen NativeFlight shared by both arms to isolate output representation",
        "diagnostic":args.diagnostic, "diagnostic_scope":"Optional solve RUSAGE_THREAD/wall/thread-CPU and native phase getters; getter overhead remains inside request; phase stats overlap and must not be summed",
        "gc":"Normal enabled GC; no explicit collection, disable, freeze or threshold changes",
        "gc_threshold":gc.get_threshold(), "python":platform.python_version(),
        "horizons":horizons, "affinity":sorted(os.sched_getaffinity(0)),
        "sources":{name:digest(root/name) for name in source_paths}, "script_sha256":digest(__file__),
        "archive_sha256":digest(args.out/"pairs.jsonl.gz"),
        "source_manifests":{name:digest(args.development/name/"manifest.json") for name in ("candidate_03", "anchors")},
        "source_shards":{str(path.relative_to(args.development)):digest(path)
                         for name in ("candidate_03", "anchors") for path in sorted((args.development/name).glob("episodes-*.jsonl.gz"))},
        "summary":summary}
    (args.out/"manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({"pairs":manifest["pairs"], "mismatches":manifest["complete_output_mismatch_pairs"],
                      "summary":summary}, indent=2), flush=True)
    assert manifest["complete_output_mismatch_pairs"] == 0


if __name__ == "__main__":
    main()
