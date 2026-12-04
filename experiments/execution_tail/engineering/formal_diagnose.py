"""Read-only execution-tail decomposition; no numerical imports or new timing.

All submitted requests remain in the reported population. GC-free records are
an explicitly separate diagnostic, never a replacement latency distribution.
"""
import argparse
import gzip
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


MODES = ("full", "previous_paces", "paces")
IDENTITY = ("T", "J", "common_rollout_J", "solver_nominal_J", "local_QP_J",
            "raw_controls", "raw_queue", "queue", "states", "nominal_states",
            "status", "iterations", "residuals", "refinement_fallback")
METRICS = ("wall_ms", "thread_cpu_ms", "off_cpu_estimate_ms", "gc_ms", "backend_ms",
           "outside_controller_ms", "unassigned_controller_ms", "certificate_ms",
           "native_qp_ms", "native_refinement_ms")
WORK = ("qps", "proposal_qps", "refinement_qps", "iterations", "status", "T",
        "refinement_fallback", "failed_exact_memory_reset", "refinement_work_complete")
CANONICAL_WORK = ("proposal_qps", "refinement_qps", "iterations", "status",
                  "refinement_fallback", "candidate_order")
FALLBACK_FIELDS = ("refinement_fallback", "refinement_attempts", "failed_refinement_attempt",
                   "failed_exact_memory_reset", "refinement_work_complete")
ORDERS = ("primary_1", "reverse_1", "primary_2", "reverse_2")
TICK_NS, PERIOD, SLOT, HOVER = 5_000_000, 40, 10, 9.81/4


def without_timing(value):
    if isinstance(value, dict):
        return {key:without_timing(item) for key,item in value.items()
                if not key.endswith("_ns") and not key.startswith("gc_") and key not in
                ("solver_time_s", "voluntary_context_switches", "involuntary_context_switches")}
    if isinstance(value, list):
        return [without_timing(item) for item in value]
    return value


def fallback_signature(result):
    """Preserve complete failed iterates and attempts, not only a final flag."""
    fields = {key:without_timing(result[key]) for key in FALLBACK_FIELDS if key in result}
    fields["outer_fallbacks"] = [{"outer":index, "fallback":without_timing(trace["fallback"])}
                                for index,trace in enumerate(result.get("search_trace", [])) if "fallback" in trace]
    return fields


def fallback_context(result):
    failed = result.get("failed_refinement_attempt", {})
    return {"signature_sha256":value_hash(fallback_signature(result)),
            "fields_present":[key for key in FALLBACK_FIELDS if key in result],
            "used":result.get("refinement_fallback") is True,
            "failed_status":failed.get("status"), "failed_error":failed.get("error"),
            "failed_residuals":failed.get("residuals"),
            "attempts":without_timing(result.get("refinement_attempts")),
            "failed_exact_memory_reset":result.get("failed_exact_memory_reset"),
            "work_complete":result.get("refinement_work_complete")}


def finite(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def quantile(values, fraction):
    values = sorted(values)
    if not values:
        return None
    index = (len(values)-1)*fraction
    lower = math.floor(index)
    return values[lower]+(values[min(lower+1, len(values)-1)]-values[lower])*(index-lower)


def statistics(values):
    values = [value for value in values if finite(value)]
    return {"count":len(values), **{name:quantile(values, q) for name, q in
            (("p50", .5), ("p95", .95), ("p99", .99))},
            "max":max(values, default=None), "total":sum(values),
            "mean":sum(values)/len(values) if values else None}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                    allow_nan=False).encode()).hexdigest()


def scaled(value, factor=1e-6):
    return value*factor if finite(value) else None


def difference(left, right):
    return left-right if finite(left) and finite(right) else None


def compact(result, context):
    traces = result.get("search_trace", [])
    calls = [bound for trace in traces for bound in trace.get("bound_evaluations", [])]
    work = {key:result.get(key) for key in WORK}
    work.update(candidate_order=[trace.get("order") for trace in traces],
        bound_work=[{key:bound.get(key) for key in
                     ("kind", "horizons", "riccati_solves", "riccati_stages", "forward_attempts",
                      "counters", "forward_counters", "status", "forward_status", "forward_error",
                      "face_passes", "active_faces", "free_cache_hits", "forward_seeded_horizons")}
                    for bound in calls],
        excluded_horizons=[trace.get("excluded", []) for trace in traces],
        bound_calls=len(calls), certificate_failures=sum(len(t.get("certificate_failures", [])) for t in traces),
        riccati_solves=sum(b.get("riccati_solves", 0) for b in calls),
        riccati_stages=sum(b.get("riccati_stages", 0) for b in calls),
        forward_attempts=sum(b.get("forward_attempts", 0) for b in calls),
        forward_stages=sum(b.get("forward_counters", {}).get("forward_stages", 0) for b in calls),
        backward_stages=sum(b.get("forward_counters", {}).get("backward_stages", 0) for b in calls),
        active_faces=sum(sum(b.get("active_faces", [])) for b in calls),
        forward_failed_horizons=sum(sum(v != 0 for v in b.get("forward_status", [])) for b in calls),
        forward_exceptions=sum(b.get("forward_error") is not None for b in calls))
    policy = {key:scaled(value) for key, value in result.get("policy_component_ns", {}).items()}
    components = {container+"."+key:scaled(value)
                  for container, values in result.items() if container.endswith("_ns") and isinstance(values, dict)
                  for key, value in values.items() if finite(value)}
    collections = result.get("gc_collections")
    generations = result.get("gc_generation_ns")
    gc_known = (isinstance(collections, list) and len(collections) == 3
                and isinstance(generations, list) and len(generations) == 3
                and all(finite(v) and v >= 0 for v in collections+generations))
    backend = scaled(result.get("backend_wall_ns"))
    wall = scaled(result.get("wall_ns"))
    return context | {"error":result.get("error"), "valid": "error" not in result,
        "identity_sha256":value_hash({key:result.get(key) for key in IDENTITY}), "work":work,
        "fallback":fallback_context(result),
        "wall_ms":wall, "thread_cpu_ms":scaled(result.get("thread_cpu_ns")),
        "off_cpu_estimate_ms":scaled(result.get("wall_minus_thread_cpu_ns")),
        "backend_ms":backend, "outside_controller_ms":difference(wall, backend),
        "unassigned_controller_ms":difference(backend, sum(policy.values()))
                                    if policy and all(finite(v) for v in policy.values()) else None,
        "certificate_ms":scaled(result.get("certificate_ns")),
        "native_qp_ms":scaled(sum(t["native_qp_ns"] for t in traces))
                        if traces and all(finite(t.get("native_qp_ns")) for t in traces) else None,
        "native_refinement_ms":scaled(result.get("solver_time_s"), 1000.),
        "gc_known":gc_known, "gc_ms":scaled(result.get("gc_collection_ns")),
        "gc_collections":collections if gc_known else None,
        "gc_generation_ms":[scaled(v) for v in generations] if gc_known else None,
        "gc_collected_objects":result.get("gc_collected_objects"),
        "gc_uncollectable_objects":result.get("gc_uncollectable_objects"),
        "components_ms":components,
        "voluntary_switches":result.get("voluntary_context_switches"),
        "involuntary_switches":result.get("involuntary_context_switches"),
        "bound_calls":[{"kind":b.get("kind"), "horizons":b.get("horizons"),
                         "wall_ms":scaled(b.get("wall_ns")), "forward_ms":scaled(b.get("forward_ns")),
                         "riccati_solves":b.get("riccati_solves")} for b in calls]}


def peer(record):
    return {key:value for key, value in record.items() if key not in ("bound_calls",)}


def no_gc(record):
    return record["gc_known"] and not any(record["gc_collections"])


def maximum(records, key):
    known = [record for record in records if finite(record.get(key))]
    return peer(max(known, key=lambda r:r[key])) if known else None


def quantile_support(records, fraction):
    ordered = sorted((r for r in records if finite(r.get("wall_ms"))),key=lambda r:r["wall_ms"])
    if not ordered:
        return []
    offset=(len(ordered)-1)*fraction
    low,high=math.floor(offset),math.ceil(offset)
    return [{"ascending_index":index,"weight":1. if low==high else (high-offset if index==low else offset-low),
             "request":peer(ordered[index])} for index in sorted({low,high})]


def group_summary(records, label):
    gc_rows = [r for r in records if r["gc_known"]]
    keys = sorted({key for record in records for key in record["components_ms"]})
    work_keys = ("qps", "proposal_qps", "refinement_qps", "iterations", "bound_calls", "certificate_failures",
                 "riccati_solves", "riccati_stages", "forward_attempts", "forward_stages", "backward_stages",
                 "active_faces", "forward_failed_horizons", "forward_exceptions")
    first = [r for r in records if r.get("cycle") == 0]
    return label | {"requests":len(records), "valid_requests":sum(r["valid"] for r in records),
        "errors":Counter(r["error"] for r in records if r["error"] is not None),
        "requests_above_50_ms":sum(finite(r["wall_ms"]) and r["wall_ms"] > 50 for r in records),
        "requests_above_100_ms":sum(finite(r["wall_ms"]) and r["wall_ms"] > 100 for r in records),
        "first_requests":len(first), "first_requests_above_5_ms":sum(finite(r["wall_ms"]) and r["wall_ms"] > 5 for r in first),
        "first_wall_ms":statistics(r["wall_ms"] for r in first),
        "wall_p95_support":quantile_support(records,.95),"wall_p99_support":quantile_support(records,.99),
        "first_wall_p95_support":quantile_support(first,.95),
        "first_components_ms":{key:statistics(r["components_ms"].get(key) for r in first) for key in keys},
        "first_actual_install_delay_ticks":dict(Counter(str(r["actual_install_delay_ticks"]) for r in first
                                                          if r.get("actual_install_delay_ticks") is not None)),
        "first_scheduled_install_delay_ticks":dict(Counter(str(r["scheduled_install_delay_ticks"]) for r in first
                                                             if r.get("scheduled_install_delay_ticks") is not None)),
        **{key:statistics(r[key] for r in records) for key in METRICS},
        "gc_known_requests":len(gc_rows), "gc_free_requests":sum(no_gc(r) for r in records),
        "requests_with_gc":sum(any(r["gc_collections"]) for r in gc_rows),
        "gc_collections_by_generation":[sum(r["gc_collections"][g] for r in gc_rows) for g in range(3)],
        "gc_ms_by_generation":[sum(r["gc_generation_ms"][g] for r in gc_rows) for g in range(3)],
        "gc_max_request_ms_by_generation":[max((r["gc_generation_ms"][g] for r in gc_rows), default=None) for g in range(3)],
        "gc_collected_objects_by_generation":[sum(r["gc_collected_objects"][g] for r in gc_rows
            if isinstance(r["gc_collected_objects"], list)) for g in range(3)],
        "components_ms":{key:statistics(r["components_ms"].get(key) for r in records) for key in keys},
        "work":{key:statistics(r["work"].get(key) for r in records) for key in work_keys},
        "selected_horizons":dict(Counter(str(r["work"]["T"]) for r in records)),
        "statuses":dict(Counter(str(r["work"]["status"]) for r in records)),
        "fallback_requests":sum(r["work"]["refinement_fallback"] is True for r in records),
        "voluntary_switches":statistics(r["voluntary_switches"] for r in records),
        "involuntary_switches":statistics(r["involuntary_switches"] for r in records),
        "maximum_wall_request":maximum(records, "wall_ms"),
        "maximum_gc_request":maximum(gc_rows, "gc_ms"),
        "maximum_gc_free_request":maximum([r for r in records if no_gc(r)], "wall_ms")}


def paired(new, old):
    keys = sorted(set(new["components_ms"]) | set(old["components_ms"]))
    return {key:new[key] for key in ("order", "case_id", "cycle", "input_sha256")} | {
        "valid_pair":new["valid"] and old["valid"], "gc_free_pair":no_gc(new) and no_gc(old),
        "identity_match":new["identity_sha256"] == old["identity_sha256"],
        "canonical_work_match":all(new["work"].get(k) == old["work"].get(k) for k in CANONICAL_WORK),
        "auxiliary_work_match":new["work"]["bound_work"] == old["work"]["bound_work"],
        "complete_fallback_match":new["fallback"]["signature_sha256"] == old["fallback"]["signature_sha256"],
        "new_minus_old_ms":{key:difference(new[key], old[key]) for key in METRICS},
        "component_delta_ms":{key:difference(new["components_ms"].get(key), old["components_ms"].get(key)) for key in keys},
        "new":peer(new), "old":peer(old)}


def paired_summary(rows, order):
    keys = sorted({key for row in rows for key in row["component_delta_ms"]})
    return {"order":order, "pairs":len(rows), "valid_pairs":sum(r["valid_pair"] for r in rows),
        "gc_free_pairs":sum(r["gc_free_pair"] for r in rows),
        "identities_match":all(r["identity_match"] for r in rows),
        "canonical_work_match":all(r["canonical_work_match"] for r in rows),
        "complete_fallbacks_match":all(r["complete_fallback_match"] for r in rows),
        "auxiliary_work_changed_pairs":sum(not r["auxiliary_work_match"] for r in rows),
        "new_minus_old_ms":{key:statistics(r["new_minus_old_ms"][key] for r in rows) for key in METRICS},
        "component_delta_ms":{key:statistics(r["component_delta_ms"].get(key) for r in rows) for key in keys},
        "largest_ten_regressions":sorted(rows, key=lambda r:r["new_minus_old_ms"]["wall_ms"]
            if finite(r["new_minus_old_ms"]["wall_ms"]) else -math.inf, reverse=True)[:10],
        "largest_ten_gc_free_regressions":sorted([r for r in rows if r["gc_free_pair"]],
            key=lambda r:r["new_minus_old_ms"]["wall_ms"]
            if finite(r["new_minus_old_ms"]["wall_ms"]) else -math.inf, reverse=True)[:10]}


def provenance(source, paths):
    return {path.name:digest(path) for path in paths if path.exists()}


def source_snapshot(source):
    manifest = json.loads((source/"manifest.json").read_text())
    recorded = manifest.get("sources", {})
    root = Path(__file__).resolve().parents[3]
    current = {name:digest(root/name) for name in recorded if (root/name).is_file()}
    missing = [name for name in recorded if name not in current]
    return {"recorded_source_sha256":recorded, "current_source_sha256":current,
            "missing_sources":missing, "all_recorded_sources_match_current":not missing and current == recorded,
            "manifest_declares_sources_unchanged":manifest.get("sources_unchanged"),
            "config":manifest.get("config"), "dependency_manifest_sha256":manifest.get("dependency_manifest_sha256"),
            "note":"Registry read from frozen manifest; no numerical modules are imported and no registry is altered"}


def verify_archives(source, same_input=False):
    manifest = json.loads((source/"manifest.json").read_text())
    archives = ([{"file":manifest["archive"], "sha256":manifest["archive_sha256"]}]
                if same_input else manifest["archives"])
    for archive in archives:
        if digest(source/archive["file"]) != archive["sha256"]:
            raise ValueError("Raw archive hash mismatch: "+str(source/archive["file"]))
    if not same_input and {a["file"] for a in archives} != {p.name for p in source.glob("episodes-*.jsonl.gz")}:
        raise ValueError("Unregistered or missing episode shard")
    snapshot = source_snapshot(source)
    if not snapshot["all_recorded_sources_match_current"] or not snapshot["manifest_declares_sources_unchanged"]:
        raise ValueError("Recorded numerical source freeze differs from current source")
    return snapshot


def diagnose(source):
    snapshot = verify_archives(source, same_input=True)
    records, comparisons, deltas = [], [], []
    with gzip.open(source/"pairs.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            sample = row["sample"]
            if value_hash({key:sample[key] for key in ("state","previous_controls","elapsed_stages")}) != sample["input_sha256"]:
                raise ValueError("Restored input hash disagrees with complete observation/history")
            context = {key:sample.get(key) for key in ("case_id", "cycle", "input_sha256", "start_id", "condition")}
            context.update(order=row["timing_order"], solver_execution_order=row.get("solver_execution_order"))
            items = {mode:compact(row[mode], context | {"mode":mode}) for mode in MODES}
            records.extend(items.values())
            comparisons.append({key:row.get(key, {}).get("bitwise") for key in
                                ("comparison", "old_backend_regression", "source_replay")})
            deltas.append(paired(items["paces"], items["previous_paces"]))
    by_case, by_group, by_mode, by_order = defaultdict(list), defaultdict(list), defaultdict(list), defaultdict(list)
    for record in records:
        by_case[(record["case_id"], record["cycle"])].append(record)
        by_group[(record["order"], record["mode"])].append(record)
        by_mode[record["mode"]].append(record)
    for row in deltas:
        by_order[row["order"]].append(row)
    groups = [group_summary(rows, {"order":order, "mode":mode}) for (order, mode), rows in sorted(by_group.items())]
    for group in groups:
        for name in ("wall_p95_support","wall_p99_support","first_wall_p95_support"):
            for support in group[name]:
                record=support["request"]
                support["same_input_same_pass_peers"]=[peer(r) for r in by_case[(record["case_id"],record["cycle"])]
                                                       if r["order"]==record["order"]]
    for rows in by_case.values():
        if len(rows) != len(ORDERS)*len(MODES) or {(r["order"], r["mode"]) for r in rows} != {(o,m) for o in ORDERS for m in MODES}:
            raise ValueError("Missing or duplicate same-input pass/arm")
        if len({r["input_sha256"] for r in rows}) != 1:
            raise ValueError("Case/cycle repeats contain different inputs")
    work_checks = [len({value_hash(r["work"]) for r in rows if r["mode"] == mode}) == 1
                   for rows in by_case.values() for mode in MODES]
    fallback_cases = []
    for (case,cycle),rows in sorted(by_case.items()):
        if not any(r["fallback"]["used"] or r["fallback"]["failed_status"] is not None for r in rows):
            continue
        fallback_cases.append({"case_id":case, "cycle":cycle, "input_sha256":rows[0]["input_sha256"],
            "same_complete_attempts":len({r["fallback"]["signature_sha256"] for r in rows}) == 1,
            "same_final_outputs":len({r["identity_sha256"] for r in rows}) == 1,
            "requests":[{key:r[key] for key in ("order","mode","fallback","wall_ms","thread_cpu_ms","gc_ms",
                         "certificate_ms","native_refinement_ms","components_ms")} for r in rows]})
    top = {}
    for mode, rows in by_mode.items():
        top[mode] = {}
        for label, population, key in (("wall_ms", rows, "wall_ms"), ("gc_ms", rows, "gc_ms"),
                                      ("gc_free_wall_ms", [r for r in rows if no_gc(r)], "wall_ms")):
            selected = sorted([r for r in population if finite(r[key])], key=lambda r:r[key], reverse=True)[:10]
            top[mode][label] = [r | {"same_input_peers":[peer(p) for p in by_case[(r["case_id"], r["cycle"])]]}
                               for r in selected]
    return {"sources":provenance(source, [source/name for name in ("pairs.jsonl.gz", "manifest.json", "summary.json")]),
        "numerical_source_snapshot":snapshot,
        "requests":len(records), "paired_requests":len(comparisons), "case_cycles":len(by_case),
        "unique_input_hashes":len({r["input_sha256"] for r in records}),
        "all_archived_comparisons_bitwise":all(all(v is True for v in row.values()) for row in comparisons),
        "comparison_coverage":{key:{"true":sum(row[key] is True for row in comparisons),
                                   "false":sum(row[key] is False for row in comparisons),
                                   "unknown":sum(row[key] is None for row in comparisons)} for key in comparisons[0]} if comparisons else {},
        "complete_identity_hashes_match_across_modes_repeats":all(
            len({r["identity_sha256"] for r in rows}) == 1 for rows in by_case.values()),
        "within_mode_repeat_work_matches":all(work_checks), "within_mode_repeat_work_checks":len(work_checks),
        "complete_fallback_hashes_match_across_modes_repeats":all(
            len({r["fallback"]["signature_sha256"] for r in rows}) == 1 for rows in by_case.values()),
        "fallback_input_cases":fallback_cases,
        "fallback_case_scope":"Each case/cycle has one exact input hash and all four passes/three arms; full failed arrays and reset/attempt work are hashed after timing-only removal",
        "groups":groups, "top_ten_by_arm":top,
        "paired_new_previous_by_pass":[paired_summary(rows, order) for order, rows in sorted(by_order.items())]}


def recorded_cost(episode):
    """Account stored states/motors; no plant, solver or counterfactual rollout."""
    states, motors = episode["states"], episode["motors"]
    if len(states) != len(motors)+1:
        raise ValueError("State/motor census mismatch")
    weights = (5.,5.,5.,1.,1.,1.,20.,20.,10.,1.,1.,1.)
    def relative(state):
        error = list(state)
        error[2] -= 1.
        error[6:9] = [(v+math.pi)%(2*math.pi)-math.pi for v in error[6:9]]
        return error
    categories = {key:[] for key in ("position","velocity","attitude","angular_rate","motor")}
    for state,motor in zip(states, motors):
        error = relative(state)
        costs = [.5*.1*w*v*v for w,v in zip(weights,error)]
        for key,offset in (("position",0),("velocity",3),("attitude",6),("angular_rate",9)):
            categories[key].append(sum(costs[offset:offset+3]))
        categories["motor"].append(.5*.1*.08/HOVER**2*sum((v-HOVER)**2 for v in motor))
    tick_cost = [sum(values) for values in zip(*categories.values())]
    terminal = .5*300*sum(v*v for v in relative(episode["last_valid_state"]))
    time_charge = .05*len(motors)*.005/.05
    total = sum(tick_cost)+terminal+time_charge
    if not math.isclose(sum(tick_cost), episode["observed_stage_cost"], rel_tol=2e-13, abs_tol=2e-8):
        raise ValueError("Stored stage cost does not match states/motors")
    if not math.isclose(total, episode["observed_cost"], rel_tol=2e-13, abs_tol=2e-8):
        raise ValueError("Stored total cost does not match states/motors")
    plans = {p["cycle"]:p for p in episode["plans"]}
    installs = {event["tick"]:event for event in episode["installed"]}
    if len(installs) != len(episode["installed"]):
        raise ValueError("Duplicate actual installation tick")
    active, origin, checked_installs = [],0,[]
    for tick,motor in enumerate(motors):
        if tick in installs:
            event = installs[tick]
            plan = plans[event["cycle"]]
            if plan["scheduled_install_tick"] != tick or plan["delivery_status"] != "on_time":
                raise ValueError("Actual install is not the logged on-time queue")
            active,origin = plan["queue"],plan["release_tick"]
            checked_installs.append(event)
        slot = (tick-origin)//SLOT
        expected = active[slot] if slot < len(active) else [HOVER]*4
        if motor != expected:
            raise ValueError("Applied motor differs from actual installed release-relative queue")
    if checked_installs != episode["installed"]:
        raise ValueError("Actual installation lies outside the physical trace")
    installed = {event["cycle"]:event["tick"] for event in episode["installed"]}
    delays = [installed[p["cycle"]]-p["release_tick"] if p["cycle"] in installed else None for p in episode["plans"]]
    first = episode["plans"][0] if episode["plans"] and episode["plans"][0]["cycle"] == 0 else {}
    window = lambda values:[sum(values[start:start+PERIOD]) for start in range(0,len(values),PERIOD)]
    return {key:episode[key] for key in ("case_id","start_id","condition","phase","budget_ms","mode","completed","success","exit")} | {
        "observed_cost":episode["observed_cost"], "terminal_cost":terminal, "time_charge":time_charge,
        "motor_ticks":len(motors), "cost_recomputation_error":total-episode["observed_cost"],
        "initial_state_sha256":value_hash(states[0]), "trajectory_sha256":value_hash(states),
        "applied_motors_sha256":value_hash(motors),
        "first_input_sha256":value_hash({key:first.get(key) for key in ("state","previous_controls","elapsed_stages")}),
        "first_queue_sha256":value_hash(first["queue"]) if "queue" in first else None,
        "delay_ticks":delays, "first_wall_ms":scaled(first.get("wall_ns")),
        "window_cost":window(tick_cost), "category_windows":{key:window(values) for key,values in categories.items()},
        "tick_cost_first_ten":tick_cost[:10]}


def closed_loop(source):
    snapshot = verify_archives(source)
    groups, files = defaultdict(list), sorted(source.glob("episodes-*.jsonl.gz"))
    episodes, identities = [],set()
    for path in files:
        with gzip.open(path, "rt") as stream:
            for line in stream:
                episode = json.loads(line)
                label = {"order":episode["phase"], "mode":episode["mode"], "budget_ms":episode["budget_ms"]}
                identity = (episode["phase"],episode["budget_ms"],episode["mode"],episode["case_id"])
                if identity in identities:
                    raise ValueError("Duplicate closed-loop episode")
                identities.add(identity)
                episodes.append(recorded_cost(episode))
                installs = {event["cycle"]:event["tick"] for event in episode["installed"]}
                for plan in episode["plans"]:
                    if plan["delivery_status"] == "busy":
                        continue
                    context = label | {key:episode.get(key) for key in ("case_id", "start_id", "condition")}
                    cycle, release = plan["cycle"],plan["release_tick"]
                    context.update(cycle=cycle, delivery_status=plan["delivery_status"],
                        actual_install_delay_ticks=installs[cycle]-release if cycle in installs else None,
                        scheduled_install_delay_ticks=plan["scheduled_install_tick"]-release
                            if plan.get("scheduled_install_tick") is not None else None)
                    groups[(label["order"], label["mode"], label["budget_ms"])].append(compact(plan, context))
    return {"scope":"Actual-delay closed-loop requests grouped by order/arm/budget; different arms have different states and are not paired as identical inputs",
        "sources":provenance(source, files+[source/"manifest.json"]),
        "numerical_source_snapshot":snapshot, "episodes":len(episodes),
        "requests":sum(len(rows) for rows in groups.values()),
        "checked_motor_ticks":sum(r["motor_ticks"] for r in episodes),
        "maximum_cost_recomputation_error":max((abs(r["cost_recomputation_error"]) for r in episodes),default=0.),
        "cost_records":episodes,
        "groups":[group_summary(rows, {"order":order, "mode":mode, "budget_ms":budget})
                  for (order, mode, budget), rows in sorted(groups.items())]}


def cost_comparison(new, old, immediate_new, immediate_old):
    rows = (new,old,immediate_new,immediate_old)
    if len({r["initial_state_sha256"] for r in rows}) != 1:
        raise ValueError("Cost pair has different starts")
    window = [a-b for a,b in zip(new["window_cost"],old["window_cost"])]
    instant = [a-b for a,b in zip(immediate_new["window_cost"],immediate_old["window_cost"])]
    changed=[i for i,(a,b) in enumerate(zip(new["delay_ticks"],old["delay_ticks"])) if a!=b]
    schedule_class=("same_schedule" if not changed else "only_cycle0" if changed==[0]
                    else "later_only" if 0 not in changed else "cycle0_and_later")
    identical=(new["trajectory_sha256"]==old["trajectory_sha256"] and
               new["applied_motors_sha256"]==old["applied_motors_sha256"] and
               new["observed_cost"]==old["observed_cost"])
    if old["mode"] in ("full","previous_paces") and not changed and not identical:
        raise ValueError("Same policy and actual schedule changed complete closed-loop output")
    return {key:new[key] for key in ("case_id","start_id","condition","phase","budget_ms")} | {
        "comparator":old["mode"], "new_cost":new["observed_cost"],"old_cost":old["observed_cost"],
        "actual_gap":new["observed_cost"]-old["observed_cost"],
        "immediate_policy_gap":immediate_new["observed_cost"]-immediate_old["observed_cost"],
        "delay_related_gap":new["observed_cost"]-old["observed_cost"]-immediate_new["observed_cost"]+immediate_old["observed_cost"],
        "new_first_queue_matches_immediate":new["first_queue_sha256"] == immediate_new["first_queue_sha256"],
        "old_first_queue_matches_immediate":old["first_queue_sha256"] == immediate_old["first_queue_sha256"],
        "initial_exact_input_matches":new["first_input_sha256"] == old["first_input_sha256"],
        "changed_actual_install_cycles":changed,"schedule_class":schedule_class,
        "complete_trajectory_motors_cost_identical":identical,
        "cycle0_delay_pattern":f"{new['delay_ticks'][0]}:{old['delay_ticks'][0]}",
        "new_delay_ticks":new["delay_ticks"], "old_delay_ticks":old["delay_ticks"],
        "window_gap":window, "delay_related_window_gap":[a-b for a,b in zip(window,instant)],
        "terminal_gap":new["terminal_cost"]-old["terminal_cost"],
        "category_window_gap":{key:[a-b for a,b in zip(new["category_windows"][key],old["category_windows"][key])]
                               for key in new["category_windows"]}}


def cost_summary(rows,label):
    new,old = sum(r["new_cost"] for r in rows),sum(r["old_cost"] for r in rows)
    return label | {"pairs":len(rows),"new_cost_sum":new,"comparator_cost_sum":old,
        "cost_change_percent":100*(new/old-1) if old else None,
        **{key:statistics(r[key] for r in rows) for key in ("actual_gap","immediate_policy_gap","delay_related_gap","terminal_gap")},
        "cycle0_delay_patterns":dict(Counter(r["cycle0_delay_pattern"] for r in rows)),
        "installation_schedule_classes":{key:{"pairs":sum(r["schedule_class"]==key for r in rows),
            "actual_cost_gap_sum":sum(r["actual_gap"] for r in rows if r["schedule_class"]==key),
            "identical_complete_outputs":sum(r["complete_trajectory_motors_cost_identical"] for r in rows if r["schedule_class"]==key)}
            for key in ("same_schedule","only_cycle0","later_only","cycle0_and_later")},
        "cycle0_queues_match_immediate":all(r["new_first_queue_matches_immediate"] and r["old_first_queue_matches_immediate"] for r in rows),
        "profiles":[{"cycle":cycle,"seconds":[cycle*.2,(cycle+1)*.2],
            "new_actual_install_ticks":dict(Counter(str(r["new_delay_ticks"][cycle]) for r in rows)),
            "comparator_actual_install_ticks":dict(Counter(str(r["old_delay_ticks"][cycle]) for r in rows)),
            "observed_gap":sum(r["window_gap"][cycle] for r in rows),
            "delay_related_gap":sum(r["delay_related_window_gap"][cycle] for r in rows),
            "category_gap":{key:sum(r["category_window_gap"][key][cycle] for r in rows) for key in rows[0]["category_window_gap"]}}
            for cycle in range(20)] if rows else []}


def execution_cost(measured, immediate):
    actual = {(r["phase"],r["budget_ms"],r["case_id"],r["mode"]):r for r in measured["cost_records"]}
    instant = {(r["case_id"],r["mode"]):r for r in immediate["cost_records"]}
    pairs,excluded = [],[]
    for new in measured["cost_records"]:
        if new["mode"] != "paces":
            continue
        for comparator in ("fixed_refined","previous_paces","full"):
            old = actual[(new["phase"],new["budget_ms"],new["case_id"],comparator)]
            a,b = instant[(new["case_id"],"paces")],instant[(new["case_id"],comparator)]
            if not all(r["completed"] for r in (new,old,a,b)):
                excluded.append({key:new[key] for key in ("phase","budget_ms","case_id")} | {
                    "comparator":comparator, "completed_measured_new_old_immediate_new_old":[r["completed"] for r in (new,old,a,b)]})
                continue
            pairs.append(cost_comparison(new,old,a,b))
    groups = defaultdict(list)
    for row in pairs:
        groups[(row["phase"],row["budget_ms"],row["comparator"])].append(row)
    repeat_groups = defaultdict(list)
    for row in measured["cost_records"]:
        if row["completed"] and row["first_queue_sha256"] is not None:
            repeat_groups[(row["mode"],row["case_id"],tuple(row["delay_ticks"][1:]),row["first_queue_sha256"])].append(row)
    startup = []
    for (mode,case,later,queue),rows in sorted(repeat_groups.items(),key=lambda item:str(item[0])):
        early,late = [r for r in rows if r["delay_ticks"][0] == 1],[r for r in rows if r["delay_ticks"][0] == 2]
        if not early or not late:
            continue
        for population in (early,late):
            if len({(r["trajectory_sha256"],r["applied_motors_sha256"],r["observed_cost"]) for r in population}) != 1:
                raise ValueError("Same policy/case/complete installation schedule gave different outputs")
        a,b = early[0],late[0]
        startup.append({"mode":mode,"case_id":case,"start_id":a["start_id"],"condition":a["condition"],
            "same_later_actual_install_ticks":later,"same_first_queue_sha256":queue,
            "early_episodes":[{"phase":r["phase"],"budget_ms":r["budget_ms"]} for r in early],
            "late_episodes":[{"phase":r["phase"],"budget_ms":r["budget_ms"]} for r in late],
            "cost_at_5_ms":a["observed_cost"],"cost_at_10_ms":b["observed_cost"],
            "cost_delta_10_minus_5_ms":b["observed_cost"]-a["observed_cost"],
            "window_deltas":[y-x for x,y in zip(a["window_cost"],b["window_cost"])]})
    return {"scope":"Complete paired retained episodes only for cost; every omitted incomplete pair listed. All submitted requests remain in latency/GC tables.",
        "groups":[cost_summary(rows,{"phase":phase,"budget_ms":budget,"comparator":mode})
                  for (phase,budget,mode),rows in sorted(groups.items())],"pairs":pairs,"excluded_pairs":excluded,
        "startup_only_schedule_contrasts":startup,
        "limits":["Immediate policy contrasts include policy/seed differences; horizon-only causality is not isolated.",
                  "Delay-related residual includes all later feedback; per-window accounting is not a causal latency intervention.",
                  "Startup contrasts are actual replanned logs sharing first queue and all later actual installs, not counterfactual rollouts.",
                  "Queue slots are anchored at observation release; actual install time does not shift the full queue."]}


def group_contrasts(groups):
    lookup = {(g["order"], g.get("budget_ms"), g["mode"]):g for g in groups}
    contrasts = []
    for new in groups:
        if new["mode"] != "paces":
            continue
        for comparator in ("previous_paces", "full", "fixed_refined"):
            old = lookup.get((new["order"], new.get("budget_ms"), comparator))
            if old is None:
                continue
            metrics = {}
            for key in ("p50", "p95", "p99", "max"):
                a, b = new["wall_ms"][key], old["wall_ms"][key]
                metrics[key] = {"new_ms":a, "comparator_ms":b, "delta_ms":difference(a, b),
                                "change_percent":100.*(a/b-1.) if finite(a) and finite(b) and b else None}
            contrasts.append({"order":new["order"], "budget_ms":new.get("budget_ms"),
                              "comparator":comparator, "wall":metrics})
    gc = {mode:{"requests":sum(g["requests"] for g in groups if g["mode"] == mode),
                "known_requests":sum(g["gc_known_requests"] for g in groups if g["mode"] == mode),
                "requests_with_gc":sum(g["requests_with_gc"] for g in groups if g["mode"] == mode),
                "total_gc_ms":sum(g["gc_ms"]["total"] for g in groups if g["mode"] == mode),
                "generations":[sum(g["gc_collections_by_generation"][i] for g in groups if g["mode"] == mode)
                               for i in range(3)]} for mode in sorted({g["mode"] for g in groups})}
    return {"wall_comparisons":contrasts, "gc_totals_by_arm":gc}


def formatted(value):
    return f"{value:.3f}" if finite(value) else "—"


def markdown(result):
    same = result["same_input"]
    lines = ["# Formal execution-tail diagnosis", "",
        "This read-only decomposition preserves every submitted request, including failures and GC pauses. No solver is run, no sources or data are changed, and no outlier is removed. GC-free events below are diagnostic examples only.", "",
        "## Observed improvements and remaining regressions", ""]
    if result.get("selection"):
        selection = result["selection"]
        lines += [f"Frozen development configuration: `{selection['selected_config']}`. Independent competitive confirmation passed: **{selection['confirmation_passed']}**; selection changed after confirmation: **{selection['selection_changed']}**. A failed confirmation remains visible and does not suppress retained results.", ""]
    contrasts = group_contrasts(same["groups"])
    old_pairs = [c for c in contrasts["wall_comparisons"] if c["comparator"] == "previous_paces"]
    better = sum(c["wall"]["p95"]["delta_ms"] < 0 for c in old_pairs)
    lines.append(f"New PACES lowers same-input P95 in {better}/{len(old_pairs)} passes relative to preceding PACES. All requests remain in these comparisons.")
    for order in ORDERS:
        lookup={g["mode"]:g for g in same["groups"] if g["order"]==order}
        new,old=lookup["paces"],lookup["previous_paces"]
        lines.append(f"Certificate work in `{order}`: Riccati stages {old['work']['riccati_stages']['total']} → {new['work']['riccati_stages']['total']}; forward stages {old['work']['forward_stages']['total']} → {new['work']['forward_stages']['total']}; backward stages {old['work']['backward_stages']['total']} → {new['work']['backward_stages']['total']}.")
    for row in old_pairs:
        if row["wall"]["p95"]["delta_ms"] >= 0:
            v = row["wall"]["p95"]
            lines.append(f"The remaining `{row['order']}` P95 regression is {formatted(v['comparator_ms'])} to {formatted(v['new_ms'])} ms ({v['change_percent']:+.2f}%).")
    if result.get("closed_loop"):
        measured = group_contrasts(result["closed_loop"]["groups"])
        rows = [c for c in measured["wall_comparisons"] if c["comparator"] == "previous_paces"]
        lines.append(f"Actual-delay closed-loop P95 improves in {sum(c['wall']['p95']['delta_ms'] < 0 for c in rows)}/{len(rows)} order/budget groups. These comparisons use different closed-loop trajectories, not identical-input pairs.")
        for row in rows:
            for metric in ("p99", "max"):
                value = row["wall"][metric]
                if value["delta_ms"] > 0:
                    lines.append(f"Residual closed-loop {metric} regression: `{row['order']}`, {row['budget_ms']} ms budget, {formatted(value['comparator_ms'])} to {formatted(value['new_ms'])} ms ({value['change_percent']:+.2f}%).")
        old, new = (measured["gc_totals_by_arm"][mode] for mode in ("previous_paces", "paces"))
        lines.append(f"Across the closed-loop requests, preceding/new PACES record {old['requests_with_gc']}/{new['requests_with_gc']} requests with GC and {formatted(old['total_gc_ms'])}/{formatted(new['total_gc_ms'])} ms of total GC; generation-2 collection counts are {old['generations'][2]}/{new['generations'][2]}.")
    lines += ["", "## Same-input timing, all requests", "",
        "| Pass | Arm | N | P50 | P95 | P99 | Max | >50 ms | >100 ms | CPU P95 | GC count 0/1/2 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for g in same["groups"]:
        lines.append(f"| {g['order']} | {g['mode']} | {g['requests']} | " +
            " | ".join(formatted(g["wall_ms"][k]) for k in ("p50", "p95", "p99", "max")) +
            f" | {g['requests_above_50_ms']} | {g['requests_above_100_ms']} | {formatted(g['thread_cpu_ms']['p95'])} | " +
            " / ".join(map(str, g["gc_collections_by_generation"])) + " |")
    lines += ["", "Times are milliseconds. JSON retains component coverage, GC duration/object counts by generation, complete work counts, largest events, and same-input peers.", "",
        f"Archived bitwise checks: **{same['all_archived_comparisons_bitwise']}**. Complete T/objective/control/state/status/residual hashes agree across arms and repeats: **{same['complete_identity_hashes_match_across_modes_repeats']}**. Within-arm repeated work agrees: **{same['within_mode_repeat_work_matches']}**.", "",
        f"Complete fallback attempts, failed iterates, statuses/residuals and memory-reset records match across all arms/passes: **{same['complete_fallback_hashes_match_across_modes_repeats']}**. There are **{len(same['fallback_input_cases'])}** distinct retained case/cycle inputs with fallback evidence; JSON includes each input hash and all twelve request contexts. This tests exact same-input fallback behavior rather than matching aggregate counts.", "",
        "## New and preceding PACES, paired by identical input", "",
        "| Pass | Pairs | GC-free pairs | Median wall delta | P95 paired wall delta | Identity | Canonical work | Complete fallback | Changed auxiliary work |",
        "|---|---:|---:|---:|---:|---|---|---|---:|"]
    for p in same["paired_new_previous_by_pass"]:
        values = p["new_minus_old_ms"]["wall_ms"]
        lines.append(f"| {p['order']} | {p['pairs']} | {p['gc_free_pairs']} | {formatted(values['p50'])} | {formatted(values['p95'])} | {p['identities_match']} | {p['canonical_work_match']} | {p['complete_fallbacks_match']} | {p['auxiliary_work_changed_pairs']} |")
    lines += ["", "Deltas are new minus preceding PACES. The P95 of paired deltas is distinct from the difference between marginal P95 values. Component quantiles are not additive. Auxiliary certificate work may intentionally change; it is reported separately from canonical QP/refinement work.", "",
        "## Exact requests supporting marginal P95", "",
        "Linear-percentile interpolation uses these two order statistics in each arm, which need not be the same paired input. JSON retains their weights, CPU/components, work, execution order and same-input peers.", "",
        "| Pass | Arm | Input / cycle | Ascending index | Weight | Wall | Certificate | Refine | GC |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|" ]
    for g in same["groups"]:
        if g["mode"] not in ("paces","previous_paces"):
            continue
        for support in g["wall_p95_support"]:
            r=support["request"]
            lines.append(f"| {g['order']} | {g['mode']} | {r['case_id']} / {r['cycle']} | {support['ascending_index']} | {support['weight']:.2f} | {formatted(r['wall_ms'])} | {formatted(r['certificate_ms'])} | {formatted(r['components_ms'].get('policy_component_ns.refine'))} | {formatted(r['gc_ms'])} |")
    lines += ["",
        "## Largest events in each pass", ""]
    for g in same["groups"]:
        for label, key in (("Maximum", "maximum_wall_request"), ("Slowest GC-free", "maximum_gc_free_request")):
            r = g[key]
            if r is None:
                continue
            components = ", ".join(f"{k}={formatted(v)}" for k, v in sorted(r["components_ms"].items())
                                   if k.startswith("policy_component_ns.") or k == "component_ns.solve")
            lines.append(f"- {g['order']} / {g['mode']} — {label}: `{r['case_id']}`, cycle {r['cycle']}; wall {formatted(r['wall_ms'])}, CPU {formatted(r['thread_cpu_ms'])}, GC {formatted(r['gc_ms'])}, outside controller {formatted(r['outside_controller_ms'])} ms; voluntary/involuntary switches {r['voluntary_switches']}/{r['involuntary_switches']}; {components}.")
    lines += ["", "## Largest paired GC-free regressions", "",
        "| Pass | Input / cycle | Wall delta | CPU delta | Search delta | Refine delta | Solve delta |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for p in same["paired_new_previous_by_pass"]:
        for r in p["largest_ten_gc_free_regressions"][:3]:
            delta, component = r["new_minus_old_ms"], r["component_delta_ms"]
            lines.append(f"| {p['order']} | {r['case_id']} / {r['cycle']} | {formatted(delta['wall_ms'])} | {formatted(delta['thread_cpu_ms'])} | {formatted(component.get('policy_component_ns.search'))} | {formatted(component.get('policy_component_ns.refine'))} | {formatted(component.get('component_ns.solve'))} |")
    if result.get("closed_loop"):
        lines += ["", "## Actual-delay closed loop, all requests", "",
            "These arm trajectories are not identical-input pairs.", "",
            "| Order | Budget | Arm | N | P50 | P95 | P99 | Max | >50 ms | >100 ms |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
        for g in result["closed_loop"]["groups"]:
            lines.append(f"| {g['order']} | {g['budget_ms']} | {g['mode']} | {g['requests']} | " +
                " | ".join(formatted(g["wall_ms"][k]) for k in ("p50", "p95", "p99", "max")) +
                f" | {g['requests_above_50_ms']} | {g['requests_above_100_ms']} |")
        lines += ["", "### New PACES maximum events, retained in every tail", ""]
        for g in result["closed_loop"]["groups"]:
            if g["mode"] != "paces":
                continue
            r=g["maximum_wall_request"]
            lines.append(f"- `{g['order']}` / {g['budget_ms']} ms: `{r['case_id']}` cycle {r['cycle']}, wall {formatted(r['wall_ms'])}, CPU {formatted(r['thread_cpu_ms'])}, wall−CPU {formatted(r['off_cpu_estimate_ms'])}, GC {formatted(r['gc_ms'])} ms ({r['gc_collections']}); switches voluntary/involuntary {r['voluntary_switches']}/{r['involuntary_switches']}; actual installation delay {r['actual_install_delay_ticks']} ticks. Initialize/search/refine wall: {formatted(r['components_ms'].get('policy_component_ns.initialize'))}/{formatted(r['components_ms'].get('policy_component_ns.search'))}/{formatted(r['components_ms'].get('policy_component_ns.refine'))} ms. Certificate {formatted(r['certificate_ms'])} ms; proposal/refinement QPs {r['work']['proposal_qps']}/{r['work']['refinement_qps']}; nonlinear fallback {r['fallback']['used']}.")
    lines += ["", "## First request and actual installation", "",
        "First-request latency includes failed returns. Same-input requests have no simulated installer; the installation columns below use actual closed-loop events, independently of their scheduled ticks.", "",
        "| Population | Order | Budget | Arm | N | P50 | P95 | P99 | Max | >5 ms | Actual first delay ticks |",
        "|---|---|---:|---|---:|---:|---:|---:|---:|---:|---|"]
    for population,report in (("same_input",same),("measured",result.get("closed_loop",{}))):
        for g in report.get("groups",[]):
            lines.append(f"| {population} | {g['order']} | {g.get('budget_ms','—')} | {g['mode']} | {g['first_requests']} | " +
                " | ".join(formatted(g["first_wall_ms"][k]) for k in ("p50","p95","p99","max")) +
                f" | {g['first_requests_above_5_ms']} | {g['first_actual_install_delay_ticks']} |")
    if result.get("execution_cost"):
        costs = result["execution_cost"]
        lines += ["", "## Actual execution cost and immediate policy", "",
            f"All stored applied motors were checked against actual installation and release-relative queue slots. Cost is recomputed from logged states and motors; incomplete cost-pair exclusions: {len(costs['excluded_pairs'])}.", "",
            "| Order | Budget | Comparator | Pairs | Cost change | Actual gap sum | Immediate policy gap | Delay-related residual | Cycle-0 delays new:comparator |",
            "|---|---:|---|---:|---:|---:|---:|---:|---|"]
        for g in costs["groups"]:
            lines.append(f"| {g['phase']} | {g['budget_ms']} | {g['comparator']} | {g['pairs']} | {g['cost_change_percent']:+.4f}% | {formatted(g['actual_gap']['total'])} | {formatted(g['immediate_policy_gap']['total'])} | {formatted(g['delay_related_gap']['total'])} | {g['cycle0_delay_patterns']} |")
        lines += ["", "For the unchanged new/preceding PACES policy, actual installation schedules partition the paired cost differences as follows. Identical schedules must reproduce the complete trajectory, all applied motors and cost exactly; the diagnostic rejects a discrepancy.", "",
            "| Order | Budget | Schedule class | Pairs | New−old cost sum | Identical trajectory/motors/cost |",
            "|---|---:|---|---:|---:|---:|"]
        for g in costs["groups"]:
            if g["comparator"] != "previous_paces":
                continue
            for key,item in g["installation_schedule_classes"].items():
                lines.append(f"| {g['phase']} | {g['budget_ms']} | {key} | {item['pairs']} | {formatted(item['actual_cost_gap_sum'])} | {item['identical_complete_outputs']} |")
        lines += ["", "The delay-related residual subtracts the corresponding immediate-policy gap. It includes all subsequent feedback and is not an identified causal effect of one release. JSON retains every paired case, 0.2 s cost window, cost category and actual installation schedule.", "",
            "| Arm | Same-case later-schedule groups | Mean cost added by 10 vs 5 ms startup | Minimum | Maximum |",
            "|---|---:|---:|---:|---:|"]
        for mode in sorted({r["mode"] for r in costs["startup_only_schedule_contrasts"]}):
            values = [r["cost_delta_10_minus_5_ms"] for r in costs["startup_only_schedule_contrasts"] if r["mode"] == mode]
            lines.append(f"| {mode} | {len(values)} | {formatted(sum(values)/len(values))} | {formatted(min(values))} | {formatted(max(values))} |")
        lines += ["", "These startup contrasts are actual replanned logs with the same first queue and all later actual installation ticks. No fixed-queue counterfactual is substituted; repeated timing observations do not create additional independent starts."]
    lines += ["", "## Interpretation limits", "",
        "- Recorded GC spans identify pauses but do not measure cache or frequency. Component clocks only identify enclosing intervals; no unrecorded cause is assigned.",
        "- Same-input identity/work checks distinguish changed computational work from timing variation. Wall/thread CPU differences and switches are reported per request.",
        "- Native phase engineering evidence is separate from these production clocks. No phase probes are added to this formal dataset.",
        "- Repeats reuse the same inputs; repeated request counts are not additional independent starts. No GC time is subtracted from end-to-end metrics.", "",
        "Recompute using standard-library Python:", "", "```sh",
        "python -m experiments.execution_tail.engineering.formal_diagnose --data experiments/execution_tail/data",
        "```", ""]
    return "\n".join(lines)


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, default=here.parent/"data")
    parser.add_argument("--same-input", type=Path)
    parser.add_argument("--measured", type=Path)
    parser.add_argument("--immediate", type=Path)
    parser.add_argument("--out-dir", type=Path, default=here)
    args = parser.parse_args()
    result = {"scope":"Read-only diagnosis of complete frozen formal requests; no optimization, filtering or new timing",
              "script_sha256":digest(__file__), "same_input":diagnose(args.same_input or args.data/"same_input")}
    result["same_input"]["group_contrasts"] = group_contrasts(result["same_input"]["groups"])
    result["closed_loop"] = closed_loop(args.measured or args.data/"measured")
    result["closed_loop"]["group_contrasts"] = group_contrasts(result["closed_loop"]["groups"])
    result["immediate"] = closed_loop(args.immediate or args.data/"immediate")
    result["execution_cost"] = execution_cost(result["closed_loop"],result["immediate"])
    selection_path,confirmation_path = args.data/"selection.json",args.data/"confirmation/confirmation.json"
    selection,confirmation = (json.loads(path.read_text()) for path in (selection_path,confirmation_path))
    if confirmation["selection_sha256"] != digest(selection_path) or confirmation["selection_changed"] is not False:
        raise ValueError("Confirmation changed the development selection")
    result["selection"] = {"selection_sha256":digest(selection_path),"selected_config":selection["config"],
        "confirmation_sha256":digest(confirmation_path),"confirmation_passed":confirmation["confirmation_passed"],
        "selection_changed":confirmation["selection_changed"],"competitive_checks":confirmation["competitive_checks"]}
    args.out_dir.mkdir(parents=True,exist_ok=True)
    (args.out_dir/"formal_diagnosis.json").write_text(json.dumps(result, indent=2,allow_nan=False)+"\n")
    (args.out_dir/"formal_diagnosis.md").write_text(markdown(result))
    print(json.dumps({key:result["same_input"][key] for key in
        ("requests", "paired_requests", "case_cycles", "unique_input_hashes",
         "all_archived_comparisons_bitwise", "complete_identity_hashes_match_across_modes_repeats",
         "within_mode_repeat_work_matches")}, indent=2))


if __name__ == "__main__":
    main()
