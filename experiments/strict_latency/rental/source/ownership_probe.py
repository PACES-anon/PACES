"""Native before/after ownership identity, including the original GN retry.

Engineering-only: all retained clocks are order-confounded and are not latency
evidence. This probe never changes normal GC policy or forces collection.
The caller supplies registered input samples and chooses whether natural GN
fallback coverage is mandatory. No synthetic failure is called native coverage.
"""
import argparse
from copy import deepcopy
import gc
import gzip
import hashlib
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from experiments.algorithm_confirmation.engineering import heap_lifetime
from experiments.algorithm_confirmation.engineering.runtime_ocp_probe import identity
from .backend import install_runtime_ownership, source_binding


ATTEMPT_FIELDS = ("backend", "status", "error", "qps", "iterations", "converged",
                  "iteration_limit", "residuals", "raw_box_violation", "work_recorded")


def attempt_comparison(before, after):
    """Require exact retry/cap/accounting decisions; ignore clocks only."""
    left, right = before.get("refinement_attempts", []), after.get("refinement_attempts", [])
    summaries = [{key: row.get(key) for key in ATTEMPT_FIELDS} for row in left]
    other = [{key: row.get(key) for key in ATTEMPT_FIELDS} for row in right]
    failed_left, failed_right = before.get("failed_refinement_attempt"), after.get("failed_refinement_attempt")
    failed = (failed_left is None and failed_right is None)
    failed_details = None
    if failed_left is not None and failed_right is not None:
        from experiments.execution_tail.audit import numeric_difference
        fields = ("raw_queue", "raw_controls", "nominal_states", "residuals")
        failed_details = {key: numeric_difference(failed_left.get(key), failed_right.get(key))
                          for key in fields}
        scalar = ("T", "status", "error", "qps", "iterations", "converged",
                  "iteration_limit", "raw_box_violation", "warm_rollout_reset",
                  "explicit_seed", "reset_memory")
        failed = (all(failed_left.get(key) == failed_right.get(key) for key in scalar)
                  and all(value.get("bitwise") and value.get("finite")
                          for value in failed_details.values()))
    return {"passed": summaries == other and failed,
            "attempts_identical": summaries == other,
            "failed_exact_identical": failed, "failed_exact_arrays": failed_details}


def probe(task):
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    verify_runtime("AVX", require_loaded=False)
    if not gc.isenabled():
        raise ValueError("Normal GC must stay enabled")
    out = Path(task["out"])
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    module, attribute = task.get("factory", "experiments.certificate_closed_loop.factory:make_controller").split(":")
    factory = getattr(importlib.import_module(module), attribute)
    control = factory(task["mode"], task["config"], Path(task["generated"]))
    if "strict_latency_ownership" in control.metadata:
        raise ValueError("Probe must begin with original Python formulation ownership")
    samples_path = Path(task["samples"])
    samples = json.loads(samples_path.read_text())
    if not isinstance(samples, list) or not samples:
        raise ValueError("Supply a nonempty registered input list")
    if not samples[0].get("reset_before", True):
        raise ValueError("Sequential probe must begin with an explicit reset")
    before_gc = (gc.isenabled(), gc.get_threshold())
    options = lambda: options_snapshot(control if hasattr(control, "refiners")
                                      else SimpleNamespace(refiners={30: control}))
    original_options = deepcopy(options())
    injected = bool(task.get("fault_inject_exact_unusable", False))
    native_exact_statuses = []
    if injected:
        refiners = control.refiners if hasattr(control, "refiners") else {30: control}
        for horizon, refiner in refiners.items():
            if refiner.fallback is None:
                raise ValueError("Fault-injection probe requires the original GN fallback")
            io = refiner.solver
            actual_solve = io.solve
            def substituted_solve(actual_solve=actual_solve, horizon=int(horizon)):
                status = int(actual_solve())
                native_exact_statuses.append({"horizon": horizon, "actual_status": status,
                                              "returned_status": 5})
                # The real native EXACT solve runs first. Only its return code
                # is substituted in this explicitly synthetic engineering probe.
                return 5
            io.solve = substituted_solve
    def requests():
        answers = []
        for sample in samples:
            if sample.get("reset_before", True):
                control.reset()
                control.previous = (None if sample["previous_controls"] is None else
                                    np.asarray(sample["previous_controls"], dtype=float))
            answers.append(timer.timed_request(control, sample["state"], sample["elapsed_stages"]))
        return answers
    before = requests()
    before_native_statuses = list(native_exact_statuses)
    native_exact_statuses.clear()
    before_heap = heap_lifetime.controller_census(control)
    metadata = install_runtime_ownership(control)
    after_heap = heap_lifetime.controller_census(control)
    after = requests()
    comparisons = [{"decision": identity(a, b), "attempts": attempt_comparison(a, b)}
                   for a, b in zip(before, after, strict=True)]
    fallback_pairs = sum(bool(row.get("refinement_fallback")) for row in before)
    natural_fallbacks = 0 if injected else fallback_pairs
    rows_path = out / "pairs.jsonl.gz"
    with gzip.open(rows_path, "wt") as stream:
        for sample, a, b, checked in zip(samples, before, after, comparisons, strict=True):
            stream.write(json.dumps({"input": sample, "before": a, "after": b,
                                     "comparison": checked}, allow_nan=False) + "\n")
    checks = {"complete_decisions_identical": all(c["decision"]["bitwise"] for c in comparisons),
              "retry_paths_identical": all(c["attempts"]["passed"] for c in comparisons),
              "actual_options_identical": original_options == options(),
              "normal_gc_policy_identical": before_gc == (gc.isenabled(), gc.get_threshold()),
              "declared_fallback_coverage": fallback_pairs > 0 or not task.get("require_fallback", False),
              "injected_native_solves_identical": before_native_statuses == native_exact_statuses}
    result = {"passed": all(checks.values()), "checks": checks, "mode": task["mode"],
              "pairs": len(samples), "natural_fallback_pairs": natural_fallbacks,
              "native_gn_fallback_pairs": fallback_pairs,
              "synthetic_exact_status_injection": injected,
              "native_exact_statuses": {"before": before_native_statuses, "after": native_exact_statuses},
              "fallback_scope": ("Synthetic unusable status after actual native EXACT solve; original native GN retry executes"
                                 if injected else "Unmodified native statuses; naturally triggered retries only"),
              "options": original_options, "metadata": metadata,
              "before_heap": before_heap, "after_heap": after_heap,
              "source_bindings": source_binding(),
              "probe_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              "inputs_sha256": hashlib.sha256(samples_path.read_bytes()).hexdigest(),
              "pairs_sha256": hashlib.sha256(rows_path.read_bytes()).hexdigest(),
              "runtime": verify_runtime("AVX", require_loaded=True),
              "affinity": sorted(os.sched_getaffinity(0)),
              "scope": "Engineering native identity/census only; before/after clocks are not performance evidence"}
    (out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if not result["passed"]:
        raise RuntimeError("Native ownership probe failed; preserve every raw record")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, required=True)
    args = parser.parse_args()
    result = probe(json.loads(args.task.read_text()))
    print(json.dumps({k: result[k] for k in ("passed", "checks", "mode", "pairs", "natural_fallback_pairs")}, indent=2))


if __name__ == "__main__":
    main()
