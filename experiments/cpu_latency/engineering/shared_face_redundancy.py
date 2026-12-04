"""Read archived witnesses only; never construct a controller or solve a QP.

This diagnostic tests whether a shared-face call was already redundant at its
actual call-time incumbent. Final selected costs are deliberately not used.
All current-mode measured plans, including those without a face call, survive
in the CSV. This is retrospective diagnosis, not a timing counterfactual.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def finite_max(a, b):
    # Serialized non-finite witnesses are null. They never exclude a target.
    values = [float(v) for v in (a, b) if v is not None and math.isfinite(v)]
    return max(values) if values else -math.inf


def trace_calls(trace):
    """Recover call-time incumbent from the frozen successful lazy schedule.

    At most one face callback is allowed. A frontloaded free pass is followed
    by its face callback after solve one; otherwise free follows solve one and
    face follows solve two. Pending sets only shrink, so postponing a face due
    to fewer than three pending candidates cannot create a later face call.
    Failed callbacks need a distinct replay and are explicitly refused here.
    """
    if trace["certificate_failures"]:
        raise ValueError("Failed certificate schedule cannot be inferred by this diagnostic")
    evaluations = trace["bound_evaluations"]
    if trace["screening_policy"] != "lazy":
        raise ValueError("Only the frozen lazy scheduling path is supported")
    forward = [item for item in evaluations if item["kind"] == "forward"]
    faces = [item for item in evaluations if item["kind"] == "face"]
    if any(item["kind"] not in ("forward", "face") for item in evaluations):
        raise ValueError("Unregistered bound callback")
    if len(forward) > 1 or len(faces) > 1 or len(faces) != trace["face_attempts"]:
        raise ValueError("Unexpected callback multiplicity")
    if not faces:
        return []
    if len(forward) != 1 or evaluations.index(forward[0]) >= evaluations.index(faces[0]):
        raise ValueError("Face callback lacks its preceding free witnesses")
    evaluation = faces[0]
    prefix_count = 1 if trace["frontloaded_free_pass"] else 2
    solved = trace["solved"]
    if [item["N"] for item in solved] != trace["order"] or len(solved) < prefix_count:
        raise ValueError("Archived candidate order is incomplete")
    prefix = solved[:prefix_count]
    if set(item["N"] for item in prefix) & set(evaluation["horizons"]):
        raise ValueError("Face callback includes an already solved candidate")
    upper = min(float(item["J"]) for item in prefix)
    if not math.isfinite(upper):
        raise ValueError("No finite incumbent")
    cutoff = upper + 1e-7 * max(1., abs(upper))
    cached = {h: (a, b) for h, a, b in zip(forward[0]["horizons"],
              forward[0]["free_lower"], forward[0]["box_dual"], strict=True)}
    targets = []
    for h, a, b in zip(evaluation["horizons"], evaluation["free_lower"],
                       evaluation["box_dual"], strict=True):
        # These have already received the 1e-10 downward guard. Applying it a
        # second time would test a different implementation.
        prior = cached[h]
        if tuple(None if v is None else float(v).hex() for v in prior) != tuple(
                None if v is None else float(v).hex() for v in (a, b)):
            raise ValueError("Face callback free/box witnesses changed from cache")
        lower = finite_max(a, b)
        targets.append({"horizon": h, "guarded_free_lower": a, "guarded_box_dual": b,
                        "already_excluded": bool(math.isfinite(lower) and lower > cutoff),
                        "cutoff_minus_lower": None if not math.isfinite(lower) else cutoff - lower})
    return [{"incumbent": upper, "cutoff": cutoff, "solved_prefix": [v["N"] for v in prefix],
             "targets": targets, "shared_face_attempts": evaluation["shared_face_attempts"],
             "shared_trial_ns": evaluation["shared_face_ns"],
             "bound_evaluation_ns": evaluation["wall_ns"],
             "shared_face_status": evaluation["shared_face_status"],
             "fallback_targets": evaluation["shared_face_fallback_targets"],
             "all_targets_already_excluded": all(v["already_excluded"] for v in targets)}]


def quantile(values, probability):
    if not values:
        return None
    xs = sorted(values)
    p = (len(xs) - 1) * probability
    i = int(p)
    return xs[i] if i == len(xs) - 1 else xs[i] + (p - i) * (xs[i + 1] - xs[i])


def value_sha256(value):
    def encoded(v):
        if isinstance(v, float):
            return {"float_hex": v.hex()}
        if isinstance(v, list):
            return [encoded(x) for x in v]
        if isinstance(v, dict):
            return {k: encoded(x) for k, x in sorted(v.items())}
        return v
    return hashlib.sha256(json.dumps(encoded(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def point(episode, plan):
    identity = {"phase": episode["phase"], "budget_ms": episode["budget_ms"],
                "case_id": episode["case_id"], "cycle": plan["cycle"]}
    call_input = {key: plan[key] for key in ("state", "previous_controls", "elapsed_stages",
                                           "initial_controls", "initial_horizon")}
    return identity | {"first_request": plan["cycle"] == 0,
        "state_sha256": value_sha256(plan["state"]),
        "previous_controls_sha256": value_sha256(plan["previous_controls"]),
        "complete_request_input_sha256": value_sha256(call_input),
        "output_sha256": value_sha256({key: plan[key] for key in ("T", "J", "local_QP_J", "queue", "raw_controls")}),
        "wall_ns": plan["wall_ns"], "thread_cpu_ns": plan["thread_cpu_ns"],
        "search_cpu_ns": plan["policy_component_cpu_ns"]["search"],
        "refine_cpu_ns": plan["policy_component_cpu_ns"]["refine"],
        "iterations": plan["iterations"], "proposal_qps": plan["proposal_qps"],
        "refinement_qps": plan["refinement_qps"],
        "gc_collection_ns": plan["gc_collection_ns"], "gc_collections": plan["gc_collections"],
        "voluntary_context_switches": plan["voluntary_context_switches"],
        "involuntary_context_switches": plan["involuntary_context_switches"],
        "shared_face_attempts": sum(e.get("shared_face_attempts", 0) for t in plan["search_trace"] for e in t["bound_evaluations"]),
        "observed_episode_cost": episode["observed_cost"]}


def pair_report(points):
    previous, current = points["previous_paces"], points["paces"]
    if set(previous) != set(current):
        raise ValueError("Current/previous plan census does not match")
    checks = {name: sum(a[name] == current[key][name] for key, a in previous.items())
              for name in ("state_sha256", "previous_controls_sha256", "complete_request_input_sha256",
                           "output_sha256", "observed_episode_cost")}
    supports = {}
    for group in sorted({key[:2] for key in current}):
        by_mode = {mode: sorted((key for key in arm if key[:2] == group),
                        key=lambda key: (arm[key]["wall_ns"], key)) for mode, arm in points.items()}
        n = len(by_mode["paces"])
        ranks = {mode: {key: i + 1 for i, key in enumerate(keys)} for mode, keys in by_mode.items()}
        p = (n - 1) * .95; lower = int(p); fraction = p - lower
        result = {"plans_per_arm": n, "first_requests_per_arm": sum(current[k]["first_request"] for k in by_mode["paces"]),
                  "linear_quantile_zero_based_position": p, "upper_rank_weight": fraction,
                  "arms": {}}
        for mode, keys in by_mode.items():
            support = []
            for index in (lower, lower + 1):
                key = keys[index]
                support.append({"rank": index + 1, "sample": points[mode][key],
                                "paired_other_arm_rank": ranks["previous_paces" if mode == "paces" else "paces"][key],
                                "paired_previous": previous[key], "paired_current": current[key]})
            result["arms"][mode] = {"p95_wall_ns": quantile([points[mode][key]["wall_ns"] for key in keys], .95),
                                     "support": support,
                                     "first_requests_in_top_48": sum(points[mode][key]["first_request"] for key in keys[-48:]),
                                     "warm_requests_in_top_48": sum(not points[mode][key]["first_request"] for key in keys[-48:])}
        old, new = (result["arms"][mode]["p95_wall_ns"] for mode in ("previous_paces", "paces"))
        result["p95_change_ns"] = new - old
        result["p95_change_percent"] = 100 * (new / old - 1)
        supports[f"{group[0]}_{group[1]}ms"] = result
    return {"pairs": len(current), "exact_matches": checks,
            "scope": "Recorded state, previous controls, elapsed stages, nominal input and initial horizon; output T/J/local QP J/raw controls/queue; no new execution",
            "groups": supports}


def summarize(rows, calls):
    attempts = [c for c in calls if c["shared_face_attempts"]]
    redundant = [c for c in attempts if c["all_targets_already_excluded"]]
    trial = [c["shared_trial_ns"] for c in attempts]
    gaps = [t["cutoff_minus_lower"] for c in attempts for t in c["targets"]
            if t["cutoff_minus_lower"] is not None]
    return {"plans": len(rows), "face_calls": len(calls), "shared_attempts": len(attempts),
            "first_request_attempts": sum(c["cycle"] == 0 for c in attempts),
            "warm_request_attempts": sum(c["cycle"] != 0 for c in attempts),
            "targets": sum(len(c["targets"]) for c in attempts),
            "already_excluded_targets": sum(t["already_excluded"] for c in attempts for t in c["targets"]),
            "all_targets_already_excluded_calls": len(redundant),
            "shared_trial_ns": {"sum": sum(trial), "min": min(trial) if trial else None,
                                "median": quantile(trial, .5), "p95": quantile(trial, .95),
                                "max": max(trial) if trial else None},
            "shared_trial_ns_in_all_redundant_calls": sum(c["shared_trial_ns"] for c in redundant),
            "minimum_cutoff_minus_guarded_lower": min(gaps) if gaps else None,
            "fallback_targets": sum(len(c["fallback_targets"]) for c in attempts),
            "shared_status_counts": dict(Counter(str(s) for c in attempts for s in c["shared_face_status"]))}


def run(data, out, expected_plans=3840):
    data, out = Path(data), Path(out)
    rows, calls, episodes, inputs, seen = [], [], 0, {}, set()
    points = {"paces": {}, "previous_paces": {}}
    for path in sorted(data.glob("episodes-*.jsonl.gz")):
        inputs[path.name] = sha256(path)
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                mode = episode["mode"]
                if mode in points:
                    for plan in episode["plans"]:
                        key = (episode["phase"], episode["budget_ms"], episode["case_id"], plan["cycle"])
                        if key in points[mode]:
                            raise ValueError("Duplicate paired plan")
                        points[mode][key] = point(episode, plan)
                if mode != "paces":
                    continue
                episodes += 1
                for plan in episode["plans"]:
                    identity = {"source_file": path.name, "phase": episode["phase"],
                                "budget_ms": episode["budget_ms"], "case_id": episode["case_id"],
                                "cycle": plan["cycle"]}
                    key = (episode["phase"], episode["budget_ms"], episode["case_id"], plan["cycle"])
                    if key in seen:
                        raise ValueError("Duplicate current-mode plan")
                    seen.add(key)
                    plan_calls = [identity | c for trace in plan["search_trace"] for c in trace_calls(trace)]
                    calls.extend(plan_calls)
                    rows.append(identity | {"face_calls": len(plan_calls),
                        "shared_face_attempts": sum(c["shared_face_attempts"] for c in plan_calls),
                        "targets": sum(len(c["targets"]) for c in plan_calls),
                        "already_excluded_targets": sum(t["already_excluded"] for c in plan_calls for t in c["targets"]),
                        "all_targets_already_excluded_calls": sum(c["all_targets_already_excluded"] for c in plan_calls),
                        "shared_trial_ns": sum(c["shared_trial_ns"] for c in plan_calls),
                        "plan_wall_ns": plan["wall_ns"], "certificate_ns": plan["certificate_ns"]})
    if len(rows) != expected_plans:
        raise ValueError(f"Expected all {expected_plans} current-mode plans, found {len(rows)}")
    groups = {}
    for key in sorted({(r["phase"], r["budget_ms"]) for r in rows}):
        selected = lambda x: (x["phase"], x["budget_ms"]) == key
        groups[f"{key[0]}_{key[1]}ms"] = summarize(list(filter(selected, rows)), list(filter(selected, calls)))
    result = {"schema": 1, "data": str(data), "scope": "All archived current-mode measured requests; no new solve",
              "episodes": episodes, "totals": summarize(rows, calls), "groups": groups,
              "exclusion_rule": "finite(max(guarded_free, guarded_box)) > call_time_J + 1e-7 * max(1, abs(call_time_J))",
              "timing_scope": "Observed shared trial subinterval only; no predicted P95 or causal subtraction",
              "input_sha256": inputs, "diagnostic_source_sha256": sha256(__file__)}
    out.mkdir(parents=True, exist_ok=True)
    with (out / "plans.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    with (out / "calls.jsonl").open("w") as stream:
        for call in calls:
            stream.write(json.dumps(call, sort_keys=True) + "\n")
    paired = pair_report(points)
    (out / "paired_p95_support.json").write_text(json.dumps(paired, indent=2, sort_keys=True) + "\n")
    with (out / "paired_plans.jsonl").open("w") as stream:
        for key in sorted(points["paces"]):
            stream.write(json.dumps({mode: arm[key] for mode, arm in points.items()}, sort_keys=True) + "\n")
    result["paired_input_output_checks"] = {key: value for key, value in paired.items() if key != "groups"}
    result["output_sha256"] = {name: sha256(out / name) for name in (
        "plans.csv", "calls.jsonl", "paired_p95_support.json", "paired_plans.jsonl")}
    (out / "summary.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("experiments/cpu_latency/data/measured"))
    parser.add_argument("--out", type=Path, default=Path("experiments/cpu_latency/engineering/shared_face_redundancy"))
    parser.add_argument("--expected-plans", type=int, default=3840)
    args = parser.parse_args()
    result = run(args.data, args.out, args.expected_plans)
    print(json.dumps({"episodes": result["episodes"], "totals": result["totals"], "groups": result["groups"]}, indent=2))
