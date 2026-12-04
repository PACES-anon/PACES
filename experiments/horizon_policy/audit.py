"""Paired same-input full/PACES timing and correctness, separate from closed loop.

The archived PACES observation and complete warm-start queue are restored for
both controllers. Closed-loop states from different arms are never compared.
``verify`` checks the saved audit without invoking any numerical solver.
"""
import argparse
import gzip
import hashlib
import json
import os
import platform
from pathlib import Path

import numpy as np

from . import controller, design, run

CYCLES = (0, 4, 10)
ORDERS = ("primary", "reverse")
FIELDS = ("J", "common_rollout_J", "solver_nominal_J", "planner_time_price", "local_QP_J", "queue", "raw_queue", "raw_controls", "states", "nominal_states")
BRANCH_FIELDS = ("selected_horizon", "accepted_horizon", "alpha", "nonlinear_J")
RULE = {"source": "PACES primary immediate episodes from the retained cohort",
        "cycles": list(CYCLES), "missing": "retain physical exits; never replace by a nearby cycle",
        "restore": ["state", "previous_controls", "elapsed_stages"],
        "acceptance": "zero absolute differences; record actual float64 bitwise equality separately",
        "errors": "any failed return is unresolved, including two identical failures",
        "exclusions": "each lower <= same-outer full feasible J + 1e-9*max(1,abs(J)); lower > recorded upper+guard",
        "bound_scope": "empirical comparison against solved feasible costs, not an interval proof"}
TIMING_RULE = {"primary": "sample order, each full then PACES",
               "reverse": "exact reverse sample order, each PACES then full",
               "fixture": "reset solver episode and restore complete archived previous_controls before each request",
               "timer": "run.timed_request observation copy, warm shift, model, bounds, solves, recovery and common validation",
               "outside_timer": "dimension-only setup, fixture restoration and JSON serialization",
               "population": "all submitted requests, including errors; orders reported separately"}


def canonical(value):
    return json.dumps(run.safe_json(value), sort_keys=True, separators=(",", ":"), allow_nan=False)


def value_hash(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def output_hash(record):
    """Hash every non-timing output, including complete traces and work counts."""
    def remove_timing(value):
        if isinstance(value, dict):
            return {k: remove_timing(v) for k, v in value.items()
                    if not k.endswith("_ns") and k != "solver_time_s"}
        if isinstance(value, (list, tuple, np.ndarray)):
            return [remove_timing(v) for v in value]
        return value
    return value_hash(remove_timing(record))


def ordered_samples(samples):
    return [("primary", sample) for sample in samples]+[("reverse", sample) for sample in reversed(samples)]


def quantiles(values):
    values = [float(v) for v in values if v is not None and np.isfinite(v)]
    return {"count": len(values), "p50": float(np.percentile(values, 50)) if values else None,
            "p95": float(np.percentile(values, 95)) if values else None,
            "total": sum(values) if values else None}


def timing_summary(rows):
    groups = []
    for phase in ORDERS:
        for mode in ("full", "paces"):
            records = [r[mode] for r in rows if r["timing_order"] == phase]
            if any(r.get("wall_ns") is None or not np.isfinite(r["wall_ns"]) or r["wall_ns"] < 0 for r in records):
                raise ValueError("Every timed return, including errors, must retain finite wall time")
            traces = [t for r in records for t in r.get("search_trace", [])]
            calls = [v for t in traces for v in t.get("bound_evaluations", [])]
            def ns(field, population=records):
                return quantiles([r[field]*1e-6 for r in population if r.get(field) is not None])
            groups.append({"order": phase, "mode": mode, "requests": len(records),
                           "valid_requests": sum("error" not in r for r in records),
                           "wall_ms": ns("wall_ns"), "backend_ms": ns("backend_wall_ns"),
                           "certificate_ms": ns("certificate_ns"),
                           "proposal_qps": quantiles([r.get("proposal_qps") for r in records]),
                           "refinement_qps": quantiles([r.get("refinement_qps") for r in records]),
                           "recorded_bound_calls": len(calls),
                           "screening_policies": sorted({t["screening_policy"] for t in traces if "screening_policy" in t}),
                           "recorded_adjoint_attempts": sum(t.get("adjoint_attempts", 0) for t in traces),
                           "recorded_tight_attempts": sum(t.get("tight_attempts", 0) for t in traces),
                           "recorded_adjoint_stages": sum(v.get("counters", {}).get("adjoint_stages", 0) for v in calls),
                           "recorded_adjoint_tail_stages": sum(v.get("counters", {}).get("tail_stages", 0) for v in calls),
                           "recorded_adjoint_dual_evaluations": sum(v.get("counters", {}).get("original_box_dual_evaluations", 0) for v in calls),
                           "recorded_certificate_failures": sum(len(t.get("certificate_failures", [])) for t in traces),
                           "recorded_riccati_solves": sum(v.get("riccati_solves", 0) for v in calls),
                           "recorded_riccati_stages": sum(v.get("riccati_stages", 0) for v in calls),
                           "recorded_forward_attempts": sum(v.get("forward_attempts", 0) for v in calls),
                           "recorded_forward_stages": sum(v.get("forward_counters", {}).get("forward_stages", 0) for v in calls),
                           "recorded_backward_stages": sum(v.get("forward_counters", {}).get("backward_stages", 0) for v in calls),
                           "work_scope": "complete request counts have explicit coverage; trace counts retain observable partial work on errors"})
    return groups


def cross_order_checks(rows):
    grouped = {}
    for row in rows:
        key = (row["sample"]["case_id"], row["sample"]["cycle"])
        phase = row["timing_order"]
        group = grouped.setdefault(key, {})
        if phase in group:
            raise ValueError("Duplicate timing-order input")
        group[phase] = row
    checks = []
    for key, group in sorted(grouped.items()):
        if set(group) != set(ORDERS):
            raise ValueError("Incomplete same-input timing orders")
        for mode in ("full", "paces"):
            hashes = {phase: output_hash(group[phase][mode]) for phase in ORDERS}
            checks.append({"case_id": key[0], "cycle": key[1], "mode": mode,
                           "hashes": hashes, "matched": hashes["primary"] == hashes["reverse"]})
    return checks


def write_json(path, value):
    Path(path).write_text(json.dumps(run.safe_json(value), indent=2, allow_nan=False)+"\n")


def write_gzip(path, rows):
    with Path(path).open("wb") as raw, gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as stream:
        for row in rows:
            stream.write((canonical(row)+"\n").encode())


def read_gzip(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def numeric_difference(left, right):
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    shape = a.shape == b.shape
    finite = bool(np.isfinite(a).all() and np.isfinite(b).all())
    error = float(np.max(np.abs(a-b), initial=0.)) if shape and finite else None
    bitwise = bool(shape and a.tobytes() == b.tobytes())
    return {"left_shape": list(a.shape), "right_shape": list(b.shape), "finite": finite,
            "maximum_absolute_error": error, "bitwise": bitwise, "zero_difference": error == 0.}


def exclusion_checks(full_solved, excluded):
    """Empirically test every exclusion against the exhaustive feasible cost."""
    checks = []
    for raw_horizon, proof in sorted(excluded.items(), key=lambda item: int(item[0])):
        horizon = int(raw_horizon)
        lower, upper, guard = (float(proof[key]) for key in ("lower", "upper", "guard"))
        finite = bool(np.isfinite([lower, upper, guard]).all())
        strict = bool(finite and guard >= 0. and lower > upper+guard)
        value = full_solved.get(horizon, {}).get("J")
        complete = value is not None and np.isfinite(value)
        J = float(value) if complete else None
        tolerance = 1e-9*max(1., abs(J)) if complete else None
        excess = lower-J if complete and finite else None
        below = bool(excess is not None and excess <= tolerance)
        checks.append({"N": horizon, "lower": lower, "upper": upper, "guard": guard,
                       "full_feasible_J": J, "comparison_tolerance": tolerance,
                       "lower_minus_full_cost": excess,
                       "strict_exclusion_margin": lower-upper-guard if finite else None,
                       "below_full_cost_with_tolerance": below, "strict_exclusion": strict,
                       "matched": below and strict})
    return checks


def compare(left, right, *, full_reference=False):
    """Compare full delivered arrays and the common outer decisions, not visits."""
    if "error" in left or "error" in right:
        return {"conclusive": False, "matched": False, "bitwise": False,
                "left_error": left.get("error"), "right_error": right.get("error")}
    metrics = {}
    for name in FIELDS:
        if name not in left or name not in right:
            metrics[name] = {"zero_difference": False, "bitwise": False,
                             "maximum_absolute_error": None, "missing": True}
        else:
            metrics[name] = numeric_difference(left[name], right[name])
    identity = {name: left.get(name) == right.get(name)
                for name in ("T", "status", "converged", "iteration_limit", "iterations", "outer_iterations")}
    # Refinement is deterministic downstream of a selected canonical QP.
    # Compare both successful and failed attempts, including any recovery
    # branch; comparing only the final deliverable would hide differing work.
    identity["refinement_fallback"] = left.get("refinement_fallback") == right.get("refinement_fallback")
    for name in ("refinement_attempts", "failed_refinement_attempt", "refinement_work_complete",
                 "failed_exact_memory_reset"):
        identity[name] = ((name in left) == (name in right)
                          and output_hash({name: left.get(name)}) == output_hash({name: right.get(name)}))
    ltrace, rtrace = left.get("search_trace", []), right.get("search_trace", [])
    identity["outer_trace_length"] = len(ltrace) == len(rtrace) and bool(ltrace)
    outer = []
    for index, (a, b) in enumerate(zip(ltrace, rtrace)):
        asolved, bsolved = ({int(v["N"]): v for v in trace["solved"]} for trace in (a, b))
        if len(asolved) != len(a["solved"]) or len(bsolved) != len(b["solved"]):
            raise ValueError("Duplicate solved horizon in an outer trace")
        branches = {key: (key in a) == (key in b) and a.get(key) == b.get(key) for key in BRANCH_FIELDS}
        if full_reference:
            full_family = set(map(int, a.get("horizons", [])))
            screened_family = set(map(int, b.get("horizons", [])))
            excluded_family = set(map(int, b.get("excluded", {})))
            branches["same_complete_candidate_family"] = bool(full_family) and full_family == screened_family
            branches["full_exhaustive_census"] = set(asolved) == full_family
            branches["screened_complete_census"] = (set(bsolved).isdisjoint(excluded_family)
                                                      and set(bsolved) | excluded_family == screened_family)
        branches["fallback"] = ("fallback" in a) == ("fallback" in b)
        if "fallback" in a and "fallback" in b:
            branches["fallback_N"] = a["fallback"]["N"] == b["fallback"]["N"]
        details = {name: numeric_difference(a[name], b[name]) for name in ("local_QP_J", "nominal_controls")}
        for name in ("alpha", "nonlinear_J"):
            if name in a and name in b:
                details[name] = numeric_difference(a[name], b[name])
        for label, trace in (("left", a), ("right", b)):
            choices = [v for v in trace["solved"] if v["N"] == trace["selected_horizon"]]
            if len(choices) != 1:
                raise ValueError(f"Invalid {label} selected-candidate trace")
            if label == "left":
                selected_left = choices[0]
            else:
                selected_right = choices[0]
        for name in ("controls", "raw_controls"):
            details["selected_"+name] = numeric_difference(selected_left[name], selected_right[name])
        common = []
        for horizon in sorted(asolved.keys() & bsolved.keys()):
            cm = {name: numeric_difference(asolved[horizon][name], bsolved[horizon][name])
                  for name in ("J", "controls", "raw_controls")}
            common.append({"N": horizon, "metrics": cm,
                           "matched": all(v["zero_difference"] for v in cm.values()),
                           "bitwise": all(v["bitwise"] for v in cm.values())})
        exclusions = exclusion_checks(asolved, b.get("excluded", {})) if full_reference else []
        matched = (all(branches.values()) and all(v["zero_difference"] for v in details.values())
                   and all(v["matched"] for v in common) and all(v["matched"] for v in exclusions))
        outer.append({"iteration": index, "branches": branches, "metrics": details, "matched": matched,
                      "common_candidates": common, "exclusion_checks": exclusions,
                      "bitwise": all(v["bitwise"] for v in details.values()) and all(v["bitwise"] for v in common)})
    matched = all(identity.values()) and all(v["zero_difference"] for v in metrics.values()) and all(v["matched"] for v in outer)
    checks = [v for step in outer for v in step["exclusion_checks"]]
    excesses = [v["lower_minus_full_cost"] for v in checks if v["lower_minus_full_cost"] is not None]
    return {"conclusive": True, "matched": matched, "identity": identity, "metrics": metrics, "outer": outer,
            "exclusion_audit": {"enabled": full_reference, "checks": len(checks),
                                "failed": sum(not v["matched"] for v in checks),
                                "maximum_lower_minus_full_cost": max(excesses, default=None),
                                "scope": "empirical feasible-cost check, not an interval enclosure"},
            "bitwise": matched and all(v["bitwise"] for v in metrics.values()) and all(v["bitwise"] for v in outer)}


def select_samples(episodes, wanted):
    """Keep preregistered cycles, including failed returns and missing reasons."""
    samples, missing, seen = [], [], set()
    for episode in episodes:
        if episode["mode"] != "paces":
            continue
        if episode["cohort"] != "retained" or episode["phase"] != "primary" or not episode["immediate"]:
            raise ValueError("Use retained-cohort primary immediate PACES sources")
        case_id = episode["case_id"]
        if case_id in seen:
            raise ValueError("Duplicate sampled PACES episode")
        seen.add(case_id)
        labels = {key: episode[key] for key in ("phase", "cohort", "condition", "case_id", "start_id")}
        plans = {p["cycle"]: p for p in episode["plans"]}
        if len(plans) != len(episode["plans"]):
            raise ValueError("Duplicate request cycle")
        for cycle in CYCLES:
            if cycle not in plans:
                if cycle == 0 or episode["exit"] is None or max(plans, default=-1) >= cycle:
                    raise ValueError("Missing requested cycle without an earlier physical exit")
                missing.append(labels | {"cycle": cycle, "reason": "physical_exit_before_cycle", "exit": episode["exit"]})
                continue
            plan = plans[cycle]
            if plan.get("delivery_status") == "busy":
                raise ValueError("Immediate source cannot contain a busy release")
            if "previous_controls" not in plan:
                raise ValueError("Source lacks complete warm-start history")
            state = np.asarray(plan["state"], dtype=float)
            previous = plan["previous_controls"]
            if state.shape != (12,) or not np.isfinite(state).all():
                raise ValueError("Invalid recorded observation")
            if previous is not None:
                previous = np.asarray(previous, dtype=float)
                if previous.ndim != 2 or previous.shape[1] != 4 or not np.isfinite(previous).all():
                    raise ValueError("Invalid complete warm-start queue")
            sample = labels | {"cycle": cycle, "state": state.tolist(),
                               "previous_controls": None if previous is None else previous.tolist(),
                               "elapsed_stages": plan["elapsed_stages"], "source_plan": plan}
            sample["input_sha256"] = value_hash({k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")})
            samples.append(sample)
    if seen != set(wanted):
        raise ValueError("Incomplete or extra sampled PACES case set")
    return sorted(samples, key=lambda s: (s["case_id"], s["cycle"])), sorted(missing, key=lambda s: (s["case_id"], s["cycle"]))


def collect(data):
    data = Path(data)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["kind"] != "immediate" or manifest["episodes"] != manifest["expected_episodes"]:
        raise ValueError("Use a completed immediate campaign")
    if manifest["sources"] != run.sources() or not all(manifest[k] for k in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Numerical source/input/configuration freeze changed")
    replay_path = data/"audit/verification.json"
    replay = json.loads(replay_path.read_text())
    if not replay["verified"] or replay["manifest_sha256"] != run.digest(data/"manifest.json"):
        raise ValueError("Source campaign needs a matching independent plant replay audit")
    for archive in manifest["archives"]:
        if run.digest(data/archive["file"]) != archive["sha256"]:
            raise ValueError("Source archive changed")
    design.validate_frozen(manifest["frozen_inputs"])
    wanted = [t["case_id"] for t in design.schedule(manifest["frozen_inputs"], "immediate", ("paces",), "primary", manifest["start_ids"])]
    samples, missing = select_samples(run.load_episodes(data), wanted)
    provenance = {"source_manifest_sha256": run.digest(data/"manifest.json"),
                  "source_replay_sha256": run.digest(replay_path), "inputs_sha256": manifest["inputs_sha256"],
                  "dependency_manifest_sha256": manifest["dependency_manifest_sha256"],
                  "config": manifest["config"], "sources": run.sources(), "sampling_rule": RULE, "timing_rule": TIMING_RULE,
                  "samples": len(samples), "missing": missing,
                  "samples_sha256": value_hash(samples)}
    return samples, provenance


def summarize(rows, provenance):
    maxima, outer_maxima, candidate_maxima = {}, {}, {}
    for row in rows:
        for comparison in (row["comparison"], row["source_replay"]):
            for name, metric in comparison.get("metrics", {}).items():
                value = metric.get("maximum_absolute_error")
                if value is not None:
                    maxima[name] = max(maxima.get(name, 0.), value)
            for outer in comparison.get("outer", []):
                for name, metric in outer["metrics"].items():
                    value = metric.get("maximum_absolute_error")
                    if value is not None:
                        outer_maxima[name] = max(outer_maxima.get(name, 0.), value)
                for candidate in outer["common_candidates"]:
                    for name, metric in candidate["metrics"].items():
                        value = metric.get("maximum_absolute_error")
                        if value is not None:
                            candidate_maxima[name] = max(candidate_maxima.get(name, 0.), value)
    conclusive = sum(r["comparison"]["conclusive"] for r in rows)
    matches = sum(r["comparison"]["matched"] for r in rows)
    source_matches = sum(r["source_replay"]["matched"] for r in rows)
    exclusion_records = [proof for r in rows for step in r["comparison"].get("outer", []) for proof in step["exclusion_checks"]]
    excesses = [v["lower_minus_full_cost"] for v in exclusion_records if v["lower_minus_full_cost"] is not None]
    order_checks = cross_order_checks(rows)
    return {"verified": bool(rows) and not provenance["missing"] and matches == source_matches == len(rows) and all(v["matched"] for v in order_checks),
            "scope": "two-order same-input timing and correctness; separate from closed-loop timings on differing states",
            "expected_pairs": len(rows)+2*len(provenance["missing"]),
            "sample_inputs": len(rows)//2, "pairs": len(rows), "samples": len(rows),
            "timing_by_order": timing_summary(rows), "cross_order_output_hashes": order_checks,
            "cross_order_hash_matches": sum(v["matched"] for v in order_checks),
            "conclusive": conclusive, "unresolved": len(rows)-conclusive+2*len(provenance["missing"]),
            "matches": matches, "source_replay_matches": source_matches,
            "bitwise_matches": sum(r["comparison"]["bitwise"] for r in rows),
            "source_replay_bitwise_matches": sum(r["source_replay"]["bitwise"] for r in rows),
            "maximum_absolute_errors": maxima, "outer_maximum_absolute_errors": outer_maxima,
            "candidate_maximum_absolute_errors": candidate_maxima,
            "common_candidate_comparisons": sum(len(step["common_candidates"]) for r in rows for step in r["comparison"].get("outer", [])),
            "excluded_candidate_checks": len(exclusion_records),
            "excluded_candidate_failures": sum(not v["matched"] for v in exclusion_records),
            "maximum_lower_minus_full_cost": max(excesses, default=None),
            "maximum_positive_bound_excess": max([0.]+excesses),
            "exclusion_check_scope": "empirical comparison with same-outer full feasible costs; not an interval proof",
            "missing_cycles": len(provenance["missing"]), "source_manifest_sha256": provenance["source_manifest_sha256"],
            "raw_failures": [{"order": r["timing_order"], "case_id": r["sample"]["case_id"], "cycle": r["sample"]["cycle"],
                              "comparison": r["comparison"], "source_replay": r["source_replay"]}
                             for r in rows if not r["comparison"]["matched"] or not r["source_replay"]["matched"]]}


def audit(data, out, generated):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    samples, provenance = collect(data)
    frozen_sources = run.sources()
    solvers = {mode: controller.make_controller(mode, provenance["config"], generated) for mode in ("full", "paces")}
    rows = []
    out.mkdir(parents=True)
    timing_start = run.prior.timing_probe()
    tasks = ordered_samples(samples)
    for index, (phase, sample) in enumerate(tasks):
        outputs = {}
        for mode in (("full", "paces") if phase == "primary" else ("paces", "full")):
            active = solvers[mode]
            active.reset()
            active.previous = None if sample["previous_controls"] is None else np.array(sample["previous_controls"], dtype=float)
            outputs[mode] = run.timed_request(active, sample["state"], sample["elapsed_stages"])
        rows.append({"timing_order": phase, "sample": sample, "full": outputs["full"], "paces": outputs["paces"],
                     "comparison": compare(outputs["full"], outputs["paces"], full_reference=True),
                     "source_replay": compare(sample["source_plan"], outputs["paces"])})
        if (index+1) % 12 == 0 or index+1 == len(tasks):
            print(f"same-input audit: {index+1}/{len(tasks)}", flush=True)
    timing_end = run.prior.timing_probe()
    write_gzip(out/"pairs.jsonl.gz", rows)
    metadata = provenance | {"archive": "pairs.jsonl.gz", "archive_sha256": run.digest(out/"pairs.jsonl.gz"),
                             "sources_unchanged": run.sources() == frozen_sources,
                             "controller_metadata": {k: v.metadata for k, v in solvers.items()},
                             "pairs": len(rows), "timing_start": timing_start, "timing_end": timing_end,
                             "python": platform.python_version(), "platform": platform.platform(),
                             "affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None}
    write_json(out/"manifest.json", metadata)
    summary = summarize(rows, provenance)
    write_json(out/"summary.json", summary)
    if not metadata["sources_unchanged"]:
        raise ValueError("Source changed during the correctness audit")
    return summary


def verify(data, out):
    """Read-only exact regeneration of provenance and every saved comparison."""
    out = Path(out)
    samples, provenance = collect(data)
    metadata = json.loads((out/"manifest.json").read_text())
    if not metadata["sources_unchanged"] or any(metadata[key] != value for key, value in provenance.items()):
        raise ValueError("Same-input audit provenance changed")
    if run.digest(out/metadata["archive"]) != metadata["archive_sha256"]:
        raise ValueError("Same-input raw archive changed")
    rows = read_gzip(out/metadata["archive"])
    tasks = ordered_samples(samples)
    if len(rows) != len(tasks):
        raise ValueError("Incomplete same-input audit")
    for row, (phase, sample) in zip(rows, tasks, strict=True):
        if row["sample"] != sample or row["timing_order"] != phase:
            raise ValueError("Saved audit input differs from the source observation/history")
        if row["comparison"] != compare(row["full"], row["paces"], full_reference=True):
            raise ValueError("Saved full/PACES comparison changed")
        if row["source_replay"] != compare(sample["source_plan"], row["paces"]):
            raise ValueError("Saved source replay comparison changed")
    summary = summarize(rows, provenance)
    if json.loads((out/"summary.json").read_text()) != summary:
        raise ValueError("Saved audit summary differs from its raw observations")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "verify"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated", type=Path)
    args = parser.parse_args()
    if args.action == "audit":
        if args.generated is None:
            parser.error("audit requires --generated")
        result = audit(args.data, args.out, args.generated)
    else:
        result = verify(args.data, args.out)
    print(json.dumps(result, indent=2))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
