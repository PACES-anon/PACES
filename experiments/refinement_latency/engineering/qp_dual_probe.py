"""Three-arm engineering test of internal QP reuse, with full-output archives.

The protocol is qp_dual_protocol.md. The root schedules workstation execution;
this module never adjusts a CPU governor, forces GC, drops warm-up, tunes a
candidate from results, or rewrites frozen numerical sources.
"""
import argparse
from collections import Counter, defaultdict
import gc
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import platform
import time

from .native_profile import ROOT, PHASES, digest, read, select, snapshot_sources, write

ARMS = ("reference", "compiled", "dual")
PERMUTATIONS = tuple(itertools.permutations(ARMS))
WORK_FIELDS = ("qp_iter", "qp_stat", "alpha", "sqp_iter")
EXTRA_FILES = ("alloc_backend.py", "alloc_build.py", "dual_backend.py", "qp_dual_probe.py",
               "qp_dual_protocol.md", "native_profile.py")
TIE_MS = 1e-6


def schedule(samples):
    return [(f"pass_{p+1}", p, index, PERMUTATIONS[(index+p) % 6])
            for p in range(6)
            for index in (range(len(samples)) if p % 2 == 0 else reversed(range(len(samples))))]


def quantiles(values):
    ordered = sorted(values)
    def at(q):
        if not ordered:
            return None
        index = (len(ordered)-1)*q
        lo, hi = math.floor(index), math.ceil(index)
        return ordered[lo]+(ordered[hi]-ordered[lo])*(index-lo)
    return {"count":len(values), "p50":at(.5), "p95":at(.95), "p99":at(.99),
            "max":max(values, default=None), "total":sum(values)}


def converged(record):
    values = record.get("residuals")
    return bool(record.get("status") == 0 and isinstance(values,list) and len(values) == 4
                and all(isinstance(v,(float,int)) and math.isfinite(v) for v in values)
                and max(values) <= 1e-6)


def quality(reference, compiled, dual):
    # An accepted status-two return remains accepted; loss of source convergence
    # is a separate quality-admission flag, never a changed acceptance policy.
    old_valid = "error" not in reference and "error" not in compiled
    dual_valid = "error" not in dual
    return {"dual_accepted":dual_valid, "dual_converged":converged(dual),
            "dual_accepted_unconverged":dual_valid and not converged(dual),
            "new_invalid_return":old_valid and not dual_valid,
            "lost_convergence":(converged(reference) or converged(compiled)) and not converged(dual),
            "changed_horizon":dual.get("T") != reference.get("T"),
            "declared_convergence_consistent":bool(dual.get("converged",False)) == converged(dual),
            "fallback_changed":dual.get("refinement_fallback") != compiled.get("refinement_fallback")}


def extra_sources():
    here = Path(__file__).resolve().parent
    return {str((here/name).relative_to(ROOT)):digest(here/name) for name in EXTRA_FILES}


def iteration_vector(value):
    """Keep archived shape; flatten only for accounting of finite integer work.

    The pinned SQP getter returns statistics[6, :], a one-dimensional NumPy
    array. Accept an equivalent nested JSON list defensively without rewriting
    the recorded statistics or declaring valid numeric entries unavailable.
    """
    if not isinstance(value,list):
        return None
    result = []
    def append(item):
        if isinstance(item,list):
            return all(append(v) for v in item)
        if not isinstance(item,(int,float)) or not math.isfinite(item) or item < 0 or item != int(item):
            return False
        result.append(item)
        return True
    return result if append(value) and result else None


def options_snapshot(controller):
    snapshots = {}
    for n, refiner in controller.refiners.items():
        def actual(item):
            options = item.solver.ocp.solver_options
            return {name:getattr(options,name) for name in (
                "qp_solver_warm_start", "nlp_solver_warm_start_first_qp", "nlp_solver_warm_start_first_qp_from_nlp",
                "qp_solver_cond_N", "qp_solver_iter_max", "nlp_solver_max_iter", "nlp_solver_tol_stat",
                "nlp_solver_tol_eq", "nlp_solver_tol_ineq", "nlp_solver_tol_comp", "qp_solver_tol_stat",
                "qp_solver_tol_eq", "qp_solver_tol_ineq", "qp_solver_tol_comp", "hessian_approx")}
        snapshots[str(n)] = {"exact":actual(refiner),
                             "fallback":None if refiner.fallback is None else actual(refiner.fallback)}
    return snapshots


def validate_options(options):
    original = options["reference"]
    if original != options["compiled"]:
        raise ValueError("Compiled-only numerical solver options differ")
    expected = json.loads(json.dumps(original))
    for row in expected.values():
        if row["exact"]["qp_solver_warm_start"] != 0:
            raise ValueError("Baseline QP must be cold")
        row["exact"]["qp_solver_warm_start"] = 2
        for attempt in (row["exact"],row["fallback"]):
            if attempt is None or attempt["nlp_solver_warm_start_first_qp"] or attempt["nlp_solver_warm_start_first_qp_from_nlp"]:
                raise ValueError("First QP and original fallback must remain cold")
        if row["fallback"]["qp_solver_warm_start"] != 0 or row["fallback"]["qp_solver_cond_N"] != 10:
            raise ValueError("Original GN fallback differs")
    if expected != options["dual"] or options["dual"] != options["dual_full"]:
        raise ValueError("Dual candidate differs beyond the registered exact-QP initialization")


def solver_stats(active, record, safe_json):
    """Read diagnostics after the request; never invent reset failed-attempt work."""
    began = time.perf_counter_ns()
    result = {"scope":"Post-request engineering getters; excluded from request performance clock",
              "attempts":[], "complete_inner_work":False, "hpipm_iterations":None}
    attempts = record.get("refinement_attempts", [])
    horizon = record.get("T")
    if not attempts or horizon not in active.refiners:
        result["unavailable_reason"] = "No recorded refinement attempt/horizon; cannot read possibly stale solver statistics"
    else:
        refiner = active.refiners[horizon]
        fallback = bool(record.get("refinement_fallback"))
        if fallback:
            result["attempts"].append({"backend":"EXACT", "available":False,
                "reason":"Canonical reset before GN fallback erased exact internal IPM statistics",
                "recorded_attempt":attempts[0]})
        solver = refiner.fallback.solver if fallback else refiner.solver
        stats, errors = {}, {}
        for name in (*WORK_FIELDS,*PHASES):
            try:
                stats[name] = safe_json(solver.get_stats(name))
            except (ValueError,TypeError,KeyError,RuntimeError) as exc:
                errors[name] = type(exc).__name__+": "+str(exc)
        complete = not errors and all(name in stats for name in WORK_FIELDS)
        recorded_attempt = attempts[-1]
        matched_iterations = stats.get("sqp_iter") == recorded_attempt.get("iterations")
        vector = iteration_vector(stats.get("qp_iter"))
        finite = vector is not None
        result["attempts"].append({"backend":"GAUSS_NEWTON" if fallback else "EXACT",
            "available":complete, "stats":stats, "getter_errors":errors,
            "matches_recorded_attempt_sqp_iterations":matched_iterations,
            "hpipm_iterations":sum(vector) if finite and complete else None})
        result["complete_inner_work"] = bool(not fallback and complete and matched_iterations and finite)
        if result["complete_inner_work"]:
            result["hpipm_iterations"] = sum(vector)
    result["getter_wall_ns"] = time.perf_counter_ns()-began
    return result


def work_identity(stats):
    return {"complete":stats["complete_inner_work"],
            "attempts":[{"backend":a["backend"],"available":a["available"],
                         "work":{k:a.get("stats",{}).get(k) for k in WORK_FIELDS}}
                        for a in stats["attempts"]]}


def summarize(rows, failures, full_checks):
    groups = []
    for phase in dict.fromkeys(r["phase"] for r in rows):
        for arm in ARMS:
            population = [r for r in rows if r["phase"] == phase and r["arm"] == arm]
            first = [r for r in population if r["cycle"] == 0]
            groups.append({"phase":phase, "arm":arm, "requests":len(population),
                "wall_ms":quantiles([r["wall_ns"]*1e-6 for r in population]),
                "first_wall_ms":quantiles([r["wall_ns"]*1e-6 for r in first]),
                "first_above_5_ms":sum(r["wall_ns"] > 5e6 for r in first),
                "requests_above_50_ms":sum(r["wall_ns"] > 50e6 for r in population),
                "requests_above_100_ms":sum(r["wall_ns"] > 100e6 for r in population),
                "invalid_requests":sum(r["error"] is not None for r in population),
                "converged_requests":sum(r["converged"] for r in population),
                "gc_collections":[sum(r["gc_collections"][g] for r in population) for g in range(3)],
                "qp_work_covered":sum(r["qp_stats"]["complete_inner_work"] for r in population),
                "hpipm_iterations":(sum(r["qp_stats"]["hpipm_iterations"] for r in population)
                                     if all(r["qp_stats"]["complete_inner_work"] for r in population) else None),
                "first_hpipm_iterations":(sum(r["qp_stats"]["hpipm_iterations"] for r in first)
                                           if all(r["qp_stats"]["complete_inner_work"] for r in first) else None)})
    lookup = {(g["phase"],g["arm"]):g for g in groups}
    contrasts = []
    for phase in dict.fromkeys(r["phase"] for r in rows):
        old, new = lookup[phase,"compiled"], lookup[phase,"dual"]
        contrast = {"phase":phase,
            "all_p95_delta_ms":new["wall_ms"]["p95"]-old["wall_ms"]["p95"],
            "first_p95_delta_ms":new["first_wall_ms"]["p95"]-old["first_wall_ms"]["p95"],
            "first_above_5_delta":new["first_above_5_ms"]-old["first_above_5_ms"],
            "hpipm_iteration_delta":None if new["hpipm_iterations"] is None or old["hpipm_iterations"] is None else new["hpipm_iterations"]-old["hpipm_iterations"]}
        contrast["checks"] = {"all_p95_nonregression":contrast["all_p95_delta_ms"] <= TIE_MS,
                              "first_p95_nonregression":contrast["first_p95_delta_ms"] <= TIE_MS,
                              "first_above_5_nonincrease":contrast["first_above_5_delta"] <= 0}
        contrast["latency_gate_passed"] = all(contrast["checks"].values())
        contrasts.append(contrast)
    totals = {}
    for arm in ARMS:
        population = [g for g in groups if g["arm"] == arm]
        totals[arm] = {key:sum(g[key] for g in population) if all(g[key] is not None for g in population) else None
                       for key in ("hpipm_iterations","first_hpipm_iterations")}
    work_passed = all(totals[arm][key] is not None for arm in ("compiled","dual") for key in totals[arm])
    if work_passed:
        work_passed = all(totals["dual"][key] < totals["compiled"][key]
                          for key in ("hpipm_iterations","first_hpipm_iterations"))
    quality_rows = [r["quality"] for r in rows if r["arm"] == "dual"]
    gates = {
        "baseline_and_repeat_identity":not failures,
        "dual_full_paces_bitwise":len(full_checks) == 48 and all(c["bitwise"] for c in full_checks),
        "dual_quality":all(not r["new_invalid_return"] and not r["lost_convergence"]
                           and not r["changed_horizon"] and r["declared_convergence_consistent"] for r in quality_rows),
        "inner_work_reduction":bool(work_passed),
        "latency_nonregression":all(c["latency_gate_passed"] for c in contrasts)}
    return {"groups":groups,"dual_minus_compiled_by_pass":contrasts,"inner_work_totals":totals,
            "gates":gates,"overall_engineering_admission":all(gates.values()),
            "candidate_for_independent_formal_registration":"dual" if all(gates.values()) else "compiled",
            "quality_regressions":[r for r in rows if r["arm"] == "dual" and
                 (r["quality"]["new_invalid_return"] or r["quality"]["lost_convergence"] or r["quality"]["changed_horizon"])],
            "all_requests_above_5_ms":[r for r in rows if r["wall_ns"] > 5e6],
            "failures":failures,"full_audit":full_checks}


def run(args):
    import numpy as np
    from experiments.execution_tail import audit
    from experiments.first_tick import controller, run as campaign
    from .alloc_backend import Refiner as CompiledRefiner
    from .dual_backend import Refiner as DualRefiner

    if args.out.exists():
        raise FileExistsError(args.out)
    if not gc.isenabled():
        raise RuntimeError("Normal GC must remain enabled")
    sources = snapshot_sources(args.registration)
    extras = extra_sources()
    samples, provenance = select(args.archive, "paces", (0,7,19))
    if len(samples) != 48 or provenance["source_config"] != controller.PREVIOUS_CONFIG:
        raise ValueError("Expected the exact original development confirmation fixtures")
    dependencies = Path(os.environ["FIXED_NMPC_DEPENDENCIES"])
    dependency_hash = digest(dependencies)
    tasks = schedule(samples)
    constructors = {"compiled":CompiledRefiner,"dual":DualRefiner,"dual_full":DualRefiner}
    active = {}
    for arm in (*ARMS,"dual_full"):
        item = controller.Controller("full" if arm == "dual_full" else "paces",
                                     controller.FIRST_TICK_CONFIG,args.generated/arm)
        if arm in constructors:
            item.refiners = {n:constructors[arm](n, generated=args.generated/arm/"refinement",
                native=item.native, config=controller.FIRST_TICK_CONFIG["refiner"],
                io_mode="batched", pointer_mode="address", output_mode="arrays") for n in item.horizons}
        item.metadata["engineering_refiners"] = {str(n):v.metadata for n,v in item.refiners.items()}
        active[arm] = item
    options = {arm:options_snapshot(item) for arm,item in active.items()}
    validate_options(options)
    args.out.mkdir(parents=True)
    registered = {"scope":"Original-eight-development engineering; fixed single dual candidate; no holdout or closed-loop inference",
        "source":provenance,"sources":sources,"extra_sources":extras,
        "dependency_manifest_sha256":dependency_hash,"options":options,
        "metadata":{arm:item.metadata for arm,item in active.items()},
        "python":platform.python_version(),"cpu_affinity":sorted(os.sched_getaffinity(0)),
        "gc_enabled":gc.isenabled(),"gc_threshold":gc.get_threshold(),
        "performance_requests":864,"separate_full_audit_requests":48,
        "statistics_boundary":"Native inner iterations and phase getters occur after timed_request, not in request performance time",
        "protocol_sha256":digest(Path(__file__).with_name("qp_dual_protocol.md")),
        "schedule":[{"phase":phase,"pass_index":p,"fixture_index":i,"arms":order,
                     "case_id":samples[i]["case_id"],"cycle":samples[i]["cycle"],
                     "restored_input_sha256":samples[i]["restored_input_sha256"]} for phase,p,i,order in tasks]}
    write(args.out/"registration.json",registered)
    compact, failures, seen = [], [], {}
    def restore(item, source):
        item.reset()
        item.previous = None if source["previous_controls"] is None else np.array(source["previous_controls"],dtype=float)
    with gzip.open(args.out/"observations.jsonl.gz","wt",compresslevel=6) as stream:
        for number,(phase,p,index,order) in enumerate(tasks):
            sample = samples[index];source = sample["source_plan"]
            outputs, stats = {}, {}
            for arm in order:
                restore(active[arm],source)
                outputs[arm] = campaign.timed_request(active[arm],source["state"],source["elapsed_stages"])
                stats[arm] = solver_stats(active[arm],outputs[arm],campaign.safe_json)
            comparisons = {arm:audit.compare(source,outputs[arm]) for arm in ARMS}
            compiled_identity = audit.output_hash(outputs["reference"]) == audit.output_hash(outputs["compiled"])
            q = quality(outputs["reference"],outputs["compiled"],outputs["dual"])
            deltas = {arm:{field:audit.numeric_difference(outputs[arm][field],outputs["dual"][field])
                          if field in outputs[arm] and field in outputs["dual"] else {"missing":True}
                          for field in (*audit.FIELDS,"residuals")} for arm in ("reference","compiled")}
            identity = {}
            for arm in ARMS:
                fingerprint = (audit.output_hash(outputs[arm]),audit.value_hash(work_identity(stats[arm])))
                key = (index,arm)
                identity[arm] = key not in seen or seen[key] == fingerprint
                seen.setdefault(key,fingerprint)
                if not identity[arm]:
                    failures.append({"kind":"same-arm repeat output/work mismatch","phase":phase,"index":index,"arm":arm})
            if not compiled_identity or any(not comparisons[arm]["bitwise"] for arm in ("reference","compiled")):
                failures.append({"kind":"baseline/source numerical mismatch","phase":phase,"index":index,
                                 "compiled_complete_identity":compiled_identity,"comparisons":comparisons})
            record = {"phase":phase,"pass_index":p,"fixture_index":index,"case_id":sample["case_id"],
                      "start_id":sample["start_id"],"cycle":sample["cycle"],"arms":order,
                      "source_plan":source,"outputs":outputs,"qp_stats":stats,
                      "source_comparisons":comparisons,"compiled_complete_identity":compiled_identity,
                      "same_arm_repeat_identity":identity,"dual_quality":q,"dual_differences":deltas}
            stream.write(audit.canonical(record)+"\n")
            for arm in ARMS:
                result = outputs[arm]
                compact.append({"phase":phase,"fixture_index":index,"arm":arm,"case_id":sample["case_id"],
                    "cycle":sample["cycle"],"wall_ns":result["wall_ns"],"thread_cpu_ns":result["thread_cpu_ns"],
                    "gc_collections":result["gc_collections"],"gc_collection_ns":result["gc_collection_ns"],
                    "error":result.get("error"),"converged":converged(result),"status":result.get("status"),
                    "refinement_fallback":result.get("refinement_fallback"),"qp_stats":stats[arm],
                    "quality":q if arm == "dual" else None})
            if (number+1) % 16 == 0:
                print(f"QP dual engineering: {number+1}/{len(tasks)} three-arm fixtures",flush=True)
    full_checks = []
    with gzip.open(args.out/"observations.jsonl.gz","rt") as source_stream, gzip.open(args.out/"full_audit.jsonl.gz","wt",compresslevel=6) as target:
        for line in source_stream:
            source_row = json.loads(line)
            if source_row["pass_index"] != 0:
                break
            source = source_row["source_plan"]
            restore(active["dual_full"],source)
            result = campaign.timed_request(active["dual_full"],source["state"],source["elapsed_stages"])
            comparison = audit.compare(result,source_row["outputs"]["dual"],full_reference=True)
            residual_equal = ("residuals" in result and "residuals" in source_row["outputs"]["dual"]
                              and audit.numeric_difference(result["residuals"],source_row["outputs"]["dual"]["residuals"])["bitwise"])
            check = {"fixture_index":source_row["fixture_index"],"case_id":source_row["case_id"],"cycle":source_row["cycle"],
                     "comparison":comparison,"residuals_bitwise":residual_equal,
                     "bitwise":comparison["bitwise"] and residual_equal}
            full_checks.append(check)
            target.write(audit.canonical(check|{"scope":"Separate post-performance identity audit; excluded from all performance groups",
                "source_plan":source,"full":result,"paces":source_row["outputs"]["dual"]})+"\n")
    final_sources = snapshot_sources(args.registration)
    unchanged = final_sources == sources and extra_sources() == extras and digest(dependencies) == dependency_hash
    summary = summarize(compact,failures,full_checks)
    summary.update(requests=len(compact),sources_unchanged=unchanged,
        registration_sha256=digest(args.out/"registration.json"),raw_sha256=digest(args.out/"observations.jsonl.gz"),
        full_audit_sha256=digest(args.out/"full_audit.jsonl.gz"),
        compact_requests=compact,
        candidate_policy="Never reselect or retune from these outcomes; quality/status2/invalidity are distinct")
    write(args.out/"summary.json",summary)
    print(json.dumps({"requests":len(compact),"gates":summary["gates"],
                      "inner_work_totals":summary["inner_work_totals"],
                      "contrasts":summary["dual_minus_compiled_by_pass"]},indent=2),flush=True)
    if not unchanged or failures or not summary["gates"]["dual_full_paces_bitwise"]:
        raise RuntimeError("Engineering identity/provenance failure; all raw measurements retained")


def self_test():
    import unittest
    class Tests(unittest.TestCase):
        def test_six_permutations_per_observation(self):
            tasks = schedule([None]*48)
            self.assertEqual(len(tasks),288)
            for index in range(48):
                orders = [order for _,_,i,order in tasks if i == index]
                self.assertEqual(set(orders),set(PERMUTATIONS))
                for arm in ARMS:
                    self.assertEqual(Counter(order.index(arm) for order in orders),{0:2,1:2,2:2})
            for p in range(6):
                indices = [i for _,j,i,_ in tasks if j == p]
                self.assertEqual(indices,list(range(48))[::1 if p%2==0 else -1])

        def test_accepted_status_two_is_separate_regression(self):
            old = {"status":0,"converged":True,"residuals":[1e-8]*4,"T":40}
            new = {"status":2,"converged":False,"residuals":[1e-3]*4,"T":40}
            result = quality(old,old,new)
            self.assertTrue(result["dual_accepted_unconverged"])
            self.assertTrue(result["lost_convergence"])
            self.assertFalse(result["new_invalid_return"])

        def test_invalid_does_not_become_iteration_limited_success(self):
            old = {"status":0,"converged":True,"residuals":[1e-8]*4,"T":40}
            result = quality(old,old,{"error":"solver failed","status":4,"T":40})
            self.assertTrue(result["new_invalid_return"])
            self.assertFalse(result["dual_accepted"])

        def test_fixed_precision_threshold(self):
            self.assertTrue(converged({"status":0,"residuals":[1e-6]*4}))
            self.assertFalse(converged({"status":0,"residuals":[1.000001e-6]*4}))
            self.assertFalse(converged({"status":0,"residuals":[None]*4}))

        def test_qp_iteration_shape_and_invalid_entries(self):
            self.assertEqual(iteration_vector([0.,3.,4.]),[0.,3.,4.])
            self.assertEqual(iteration_vector([[0.,3.,4.]]),[0.,3.,4.])
            self.assertEqual(iteration_vector([[0.],[3.],[4.]]),[0.,3.,4.])
            self.assertIsNone(iteration_vector([None]))
            self.assertIsNone(iteration_vector([1.5]))
            self.assertIsNone(iteration_vector([]))

        def test_one_latency_regression_rejects_despite_less_work(self):
            rows = []
            for p in range(6):
                for arm in ARMS:
                    rows.append({"phase":f"pass_{p+1}","arm":arm,"cycle":0,
                        "wall_ns":(1_010_000 if p == 5 else 900_000) if arm == "dual" else 1_000_000,
                        "error":None,"converged":True,"gc_collections":[0,0,0],
                        "qp_stats":{"complete_inner_work":True,"hpipm_iterations":5 if arm == "dual" else 10},
                        "quality":{"new_invalid_return":False,"lost_convergence":False,
                                   "changed_horizon":False,"declared_convergence_consistent":True}})
            result = summarize(rows,[],[{"bitwise":True}]*48)
            self.assertTrue(result["gates"]["inner_work_reduction"])
            self.assertFalse(result["gates"]["latency_nonregression"])
            self.assertEqual(result["candidate_for_independent_formal_registration"],"compiled")
            self.assertFalse(result["dual_minus_compiled_by_pass"][-1]["checks"]["first_p95_nonregression"])

        def test_erased_failed_exact_stats_are_not_zero_work(self):
            from types import SimpleNamespace
            class Fake:
                def get_stats(self, name):
                    return {"qp_iter":[0,3,4],"qp_stat":[0,0,0],"alpha":[0,1,1],"sqp_iter":2}.get(name,0.)
            active = SimpleNamespace(refiners={40:SimpleNamespace(solver=None,fallback=SimpleNamespace(solver=Fake()))})
            record = {"T":40,"refinement_fallback":True,
                      "refinement_attempts":[{"iterations":1},{"iterations":2}]}
            result = solver_stats(active,record,lambda value:value)
            self.assertFalse(result["complete_inner_work"])
            self.assertIsNone(result["hpipm_iterations"])
            self.assertFalse(result["attempts"][0]["available"])
            self.assertEqual(result["attempts"][1]["hpipm_iterations"],7)

    result = unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Tests))
    if not result.wasSuccessful():
        raise SystemExit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--registration",type=Path,default=ROOT/"experiments/first_tick/data/registration.json")
    parser.add_argument("--generated",type=Path)
    parser.add_argument("--out",type=Path)
    parser.add_argument("--self-test",action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
    else:
        if any(getattr(args,name) is None for name in ("archive","generated","out")):
            parser.error("--archive, --generated and --out are required")
        run(args)


if __name__ == "__main__":
    main()
