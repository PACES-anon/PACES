"""Independent raw-statistics check; no solver or physical reintegration.

Aggregate floating-point statistics alone permit rtol=1e-12, atol=1e-9.
Counts, source/raw hashes and same-input returned binary64 arrays remain exact.
This check does not claim cross-platform bitwise physical replay.
"""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
from itertools import permutations
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODES = ("full", "previous_paces", "paces", "fixed_refined")
AUDIT_ARMS = MODES[:3]
FIELDS = ("J", "local_QP_J", "queue", "raw_queue", "raw_controls", "states", "nominal_states",
          "residuals", "initial_controls", "initial_refinement_costates", "solver_nominal_J",
          "common_rollout_J", "verified_local_QP_upper")
SCALARS = ("T", "status", "converged", "refinement_qps", "refinement_fallback", "refinement_seed_policy")
OPTIONAL = {"initial_refinement_costates", "refinement_fallback", "refinement_seed_policy"}
RTOL, ATOL = 1e-12, 1e-9


def read(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def child(root, name):
    root = Path(root).resolve()
    result = (root / name).resolve()
    if result == root or not result.is_relative_to(root):
        raise ValueError("Archive path leaves its root")
    return result


def rows(path):
    with gzip.open(path, "rt") as stream:
        for line in stream:
            yield json.loads(line)


def numeric_equal(a, b, *, optional=False):
    if a is None or b is None:
        return optional and a is None and b is None
    try:
        x, y = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        return bool(x.shape == y.shape and np.isfinite(x).all() and np.isfinite(y).all() and x.tobytes() == y.tobytes())
    except (TypeError, ValueError):
        return False


def decision_equal(a, b):
    return bool("error" not in a and "error" not in b
        and all(numeric_equal(a.get(k), b.get(k), optional=k in OPTIONAL) for k in FIELDS)
        and all((k in OPTIONAL or k in a and k in b) and a.get(k) == b.get(k) for k in SCALARS))


def compare_metrics(actual, expected, context, discrepancies):
    """Only nonintegral aggregate values receive the stated rounding tolerance."""
    for name, a in actual.items():
        b = expected.get(name)
        if name not in expected:
            ok = False
        elif isinstance(a, float) and isinstance(b, (float, int)) and not isinstance(b, bool):
            ok = math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=RTOL, abs_tol=ATOL)
        else:
            ok = type(a) is type(b) and a == b
        if not ok:
            discrepancies.append({"group": list(context), "field": name, "recomputed": a, "saved": b})


def violation_count(values, maximum, tolerance=0.0):
    a = np.asarray(values, dtype=float)
    if a.ndim != 2 or a.shape[1] != 4 or not np.isfinite(a).all():
        raise ValueError("Incomplete or nonfinite motor command array")
    return int(np.count_nonzero((a < -tolerance) | (a > maximum + tolerance)))


def observe(episode, kind, maximum):
    """Independent accounting directly from the full episode, without compact()."""
    plans, counts, latency = episode["plans"], Counter(), []
    if not 1 <= len(plans) <= 20:
        raise ValueError("Invalid release population")
    if len(plans) < 20 and (episode["completed"] or episode["exit"] is None):
        raise ValueError("Missing releases without physical exit")
    for cycle, plan in enumerate(plans):
        if plan["cycle"] != cycle or plan["release_tick"] != 40 * cycle:
            raise ValueError("Noncontiguous or changed release clock")
        status = plan["delivery_status"]
        if status not in ("busy", "error", "late", "on_time"):
            raise ValueError("Unknown delivery status")
        counts[status] += 1
        if status == "busy":
            continue
        wall = plan["wall_ns"]
        if type(wall) is not int or wall < 0:
            raise ValueError("Every attempted request needs its complete latency")
        latency.append(wall * 1e-6)
        valid = "error" not in plan
        counts["valid"] += valid
        if (status == "on_time" and (not valid or "queue" not in plan)
                or status == "error" and valid):
            raise ValueError("Invalid request classified as an effective delivery")
        if kind != "immediate" and valid and (status == "on_time") != (wall <= episode["budget_ms"] * 1_000_000):
            raise ValueError("Recorded deadline outcome differs from measured wall time")
        raw_count = plan.get("raw_violating_motor_samples")
        if raw_count is None:
            counts["unknown_raw"] += 1
        else:
            raw = violation_count(plan["raw_queue"], maximum)
            material = violation_count(plan["raw_queue"], maximum, 1e-6)
            if raw != raw_count or material != plan["material_raw_violating_motor_samples"]:
                raise ValueError("Returned raw motor violation count differs")
            counts["raw"] += raw
            counts["material_raw"] += material
    if plans[0]["delivery_status"] == "busy":
        raise ValueError("Cold first release cannot be busy")
    first = plans[0]
    installations = [i for i in episode["installed"] if i["cycle"] == 0]
    if len(installations) > 1:
        raise ValueError("Duplicate first installation")
    first_tick = None if not installations else installations[0]["tick"] - first["release_tick"]
    if first_tick is not None:
        expected_tick = 0 if kind == "immediate" else (first["wall_ns"] + 4_999_999) // 5_000_000
        if first_tick != expected_tick or first["delivery_status"] != "on_time":
            raise ValueError("Actual first installation contradicts the measured execution clock")
    applied = violation_count(episode["motors"], maximum)
    if applied != episode["applied_violating_motor_samples"]:
        raise ValueError("Applied motor violation count differs")
    cost = float(episode["observed_cost"])
    if not math.isfinite(cost):
        raise ValueError("Nonfinite observed cost")
    if episode["selection_cost"] != (episode["observed_cost"] if episode["completed"] else None):
        raise ValueError("Incomplete trajectory was assigned a full-duration cost")
    return {"kind": kind, "phase": episode["phase"], "budget_ms": episode["budget_ms"], "mode": episode["mode"],
            "case_id": episode["case_id"], "start_id": episode["start_id"], "counts": dict(counts), "latency": latency,
            "observed_releases": len(plans), "completed": episode["completed"], "success": episode["success"],
            "first_ms": first["wall_ns"] * 1e-6, "first_tick": first_tick, "applied": applied, "cost": cost,
            "exit": episode["exit"] is not None, "ground": episode["exit"] is not None and episode["exit"]["reason"] == "ground"}


def aggregate(observations, kind):
    count, counts = len(observations), Counter()
    for observation in observations:
        counts.update(observation["counts"])
    latency = [v for o in observations for v in o["latency"]]
    complete = [o for o in observations if o["completed"]]
    installation = Counter(str(o["first_tick"]) for o in observations if o["first_tick"] is not None)
    return {"episodes": count, "scheduled": 20 * count, "submitted": len(latency), "requests": len(latency),
            "successes": sum(o["success"] for o in observations), "completed": len(complete),
            "incomplete_episodes": count - len(complete), "valid": counts["valid"], "invalid": counts["error"],
            "on_time": counts["on_time"], "late": counts["late"], "busy": counts["busy"],
            "unobserved_after_exit": sum(20 - o["observed_releases"] for o in observations),
            "effective_delivery_percent": 100.0 * counts["on_time"] / (20 * count),
            "p95_ms": float(np.percentile(latency, 95)) if latency else None,
            "first_p95_ms": float(np.percentile([o["first_ms"] for o in observations], 95)),
            "first_tick": sum(v for k, v in installation.items() if (int(k) == 0 if kind == "immediate" else 0 <= int(k) <= 1)),
            "first_install_ticks": dict(sorted(installation.items())),
            "first_missing_installations": count - sum(installation.values()),
            "raw_violations": None if counts["unknown_raw"] else counts["raw"], "known_raw_violations": counts["raw"],
            "material_raw_violations": None if counts["unknown_raw"] else counts["material_raw"],
            "raw_unknown_requests": counts["unknown_raw"], "applied_violations": sum(o["applied"] for o in observations),
            "ground_contacts": sum(o["ground"] for o in observations), "exits": sum(o["exit"] for o in observations),
            "full_duration_cost_sum": sum(o["cost"] for o in observations) if len(complete) == count else None,
            "available_complete_cost_sum": sum(o["cost"] for o in complete), "full_duration_cost_cases": len(complete)}


def check_physical(data, reported, *, allow_supplemental=False):
    from experiments.bounded_quad.bounded_quad import MAX_MOTOR
    reg = read(data / "registration.json")
    completion, proof = read(data / "completion.json"), read(data / "validation.json")
    if reg.get("smoke") or reg["expected_episodes"] != 960 or reg["expected_scheduled_releases"] != 19200:
        raise ValueError("Require the complete registered formal census")
    if not all(completion.get(k) is True for k in ("run_completed", "sources_unchanged", "runtime_unchanged")) or completion.get("error"):
        raise ValueError("Physical completion gates failed")
    if not allow_supplemental and (proof.get("verified") is not True or proof.get("complete_physical_validation") is not True):
        raise ValueError("Saved native physical replay did not pass")
    for name, expected in completion["files"].items():
        if digest(child(data, name)) != expected:
            raise ValueError("Physical completed artifact changed: " + name)
    for name, expected in reg["sources"].items():
        if digest(child(ROOT, name)) != expected:
            raise ValueError("Frozen numerical source changed: " + name)
    if len(reg["sources"]) != 661:
        raise ValueError("Frozen source census differs")
    if reported["registration_sha256"] != digest(data / "registration.json"):
        raise ValueError("Remote report refers to a different campaign")
    observations, differences, summaries, population, source_observations, source_requests = [], [], [], {}, [], []
    for kind, expected_count in (("immediate", 192), ("measured", 768)):
        directory, tasks = data / kind, reg["schedules"][kind]
        manifest = read(directory / "manifest.json")
        archives = manifest["archives"]
        names = [a["file"] for a in archives]
        if names != [f"episodes-{i:03d}.jsonl.gz" for i in range(len(names))] or sorted(names) != sorted(p.name for p in directory.glob("episodes-*.jsonl.gz")):
            raise ValueError("Missing, extra or noncanonical physical shard")
        if len(tasks) != expected_count or manifest["episodes"] != expected_count or manifest["expected_episodes"] != expected_count:
            raise ValueError("Physical population differs")
        groups, cursor = defaultdict(list), 0
        for archive in archives:
            path = child(directory, archive["file"])
            if digest(path) != archive["sha256"]:
                raise ValueError("Physical raw hash differs")
            shard_count = 0
            for episode in rows(path):
                if cursor >= len(tasks) or any(episode.get(k) != v for k, v in tasks[cursor].items()):
                    raise ValueError("Reordered or altered physical input")
                if episode["kind"] != kind or episode["candidate"] != episode["mode"] or episode["config"] != reg["declaration"]["config"]:
                    raise ValueError("Physical declaration differs")
                observation = observe(episode, kind, MAX_MOTOR)
                observations.append(observation)
                for plan in episode["plans"]:
                    if plan["delivery_status"] != "busy":
                        source_requests.append({"kind": kind, "episode_index": cursor, "cycle": plan["cycle"],
                            "source_plan_sha256": value_hash(plan), "delivery_status": plan["delivery_status"],
                            "mode": episode["mode"], "case_id": episode["case_id"], "phase": episode["phase"],
                            "budget_ms": episode["budget_ms"], "T": plan.get("T"), "failed_planner_return": "error" in plan})
                if kind == "immediate" and episode["mode"] == "paces":
                    for plan in episode["plans"]:
                        if plan["cycle"] in (0, 7, 19):
                            source_observations.append({"case_id": episode["case_id"], "cycle": plan["cycle"],
                                "source_plan_sha256": value_hash(plan),
                                "input_sha256": value_hash({k: plan[k] for k in ("state", "previous_controls", "elapsed_stages")})})
                groups[(episode["phase"], episode["budget_ms"], episode["mode"])].append(observation)
                cursor += 1
                shard_count += 1
            if shard_count != archive["episodes"]:
                raise ValueError("Physical shard count differs")
        if cursor != expected_count:
            raise ValueError("Physical census incomplete")
        saved = {(r["phase"], r["budget_ms"], r["mode"]): r for r in reported["cohorts"][kind]["strict_groups"]}
        if len(saved) != len(reported["cohorts"][kind]["strict_groups"]) or set(saved) != set(groups):
            raise ValueError("Report omits or duplicates a physical group")
        for key, group in sorted(groups.items()):
            actual = aggregate(group, kind)
            if actual["episodes"] != 48 or len({o["start_id"] for o in group}) != 24:
                raise ValueError("A group lost retained starts or disturbances")
            compare_metrics(actual, saved[key], (kind,) + key, differences)
            summaries.append({"kind": kind, "phase": key[0], "budget_ms": key[1], "mode": key[2], **actual})
        population[kind] = {"episodes": cursor, "groups": len(groups), "scheduled_releases": cursor * 20}
    # Recompute cost point contrasts with explicit incomplete-pair counts.
    for kind in ("immediate", "measured"):
        for saved in reported["cohorts"][kind]["relative_cost"]:
            pool = [o for o in observations if o["kind"] == kind and o["budget_ms"] == saved["budget_ms"]
                    and (saved["phase"] == "pooled" or o["phase"] == saved["phase"])]
            key = lambda o: (o["phase"], o["case_id"])
            a = {key(o): o for o in pool if o["mode"] == saved["mode"]}
            b = {key(o): o for o in pool if o["mode"] == "fixed_refined"}
            if set(a) != set(b):
                raise ValueError("Unpaired execution-cost population")
            complete = [k for k in a if a[k]["completed"] and b[k]["completed"]]
            left, right = sum(a[k]["cost"] for k in complete), sum(b[k]["cost"] for k in complete)
            actual = {"paired_complete_cost_cases": len(complete), "incomplete_cost_exclusions": len(a) - len(complete),
                      "paired_complete_left_cost_sum": left if complete else None,
                      "paired_complete_right_cost_sum": right if complete else None,
                      "paired_sum_cost_change_percent": 100 * (left / right - 1) if complete and right > 0 else None}
            compare_metrics(actual, saved, (kind, saved["phase"], saved["budget_ms"], saved["mode"], "cost_pairs"), differences)
    return {"population": population, "groups": summaries, "discrepancies": differences,
            "source_observations": sorted(source_observations, key=lambda s: (s["case_id"], s["cycle"])),
            "_source_requests": source_requests, "legacy_validation_verified": proof["verified"],
            "registered_sources": len(reg["sources"]), "physical_replay_scope": "Saved native proof and hash bindings only; no Mac physical reintegration"}


def check_supplemental(out, data, physical, reported=None):
    """Bind all post-hoc native ledger verdicts without running Linux kernels."""
    from experiments.certificate_closed_loop.supplemental_queue import NATIVE_FIELDS
    out = Path(out)
    summary, registered, completion = (read(out / n) for n in ("summary.json", "registration.json", "completion.json"))
    original = read(data / "registration.json")
    legacy = read(data / "validation.json")
    required = {"original_661_sources_unchanged", "all_original_artifacts_unchanged", "supplemental_source_hashes_unchanged",
                "exact_native_binary_matches_all_eight_workers", "all_960_physical_episodes_replayed",
                "all_independent_queue_checks_and_physical_outcomes", "all_raw_request_ledgers_rebuilt", "original_thresholds_unchanged"}
    if (summary.get("verified") is not True or summary.get("complete_physical_validation") is not True
            or not required.issubset(summary.get("checks", {})) or not all(v is True for v in summary["checks"].values())
            or completion.get("verified") is not True or completion.get("original_artifacts_unchanged") is not True
            or completion["summary_sha256"] != digest(out / "summary.json")):
        raise ValueError("Supplementary completion/native physical integrity gates failed")
    if (summary["legacy_validation_sha256"] != digest(data / "validation.json")
            or summary["legacy_validation_verified"] is not legacy["verified"]
            or summary["legacy_validation_preserved"] is not True
            or summary["original_registration_sha256"] != digest(data / "registration.json")
            or summary["registration_sha256"] != digest(out / "registration.json")
            or registered["original_sources"] != original["sources"]):
        raise ValueError("Supplemental evidence changed the legacy verdict or source binding")
    if reported is not None:
        route = reported.get("physical_verification", {})
        attachment = route.get("supplemental") or {}
        if (route.get("route") != "supplemental_posthoc" or attachment.get("summary") != summary
                or attachment.get("summary_sha256") != digest(out / "summary.json")
                or attachment.get("legacy_verdict_preserved") is not True
                or route.get("legacy", {}).get("validation_sha256") != digest(data / "validation.json")
                or route.get("legacy", {}).get("verified") is not legacy["verified"]):
            raise ValueError("Report does not explicitly preserve the additive/legacy verification distinction")
    source_evidence = registered["source_evidence"]
    for name, expected in source_evidence["files"].items():
        if digest(child(data, name)) != expected:
            raise ValueError("Supplementary original artifact binding changed")
    if any(child(data, name).exists() for name in source_evidence["absent"]):
        raise ValueError("A previously absent legacy proof was silently inserted")
    if registered["supplemental_source_hashes"] != summary["supplemental_source_hashes"]:
        raise ValueError("Supplementary source registry differs")
    for name, expected in registered["supplemental_source_hashes"].items():
        if digest(child(ROOT, name)) != expected:
            raise ValueError("Supplementary checker source changed")
    thresholds = summary["thresholds"]
    if thresholds != registered["thresholds"] or any(thresholds[k] != v for k, v in {
            "python_local_rtol": 2e-11, "python_local_atol": 5e-10, "physical_state_rtol": 0.,
            "physical_state_atol": 2e-10, "physical_cost_rtol": 2e-13, "physical_cost_atol": 2e-8}.items()):
        raise ValueError("Supplementary checker loosened the original numerical thresholds")
    expected_raw = {"immediate_requests.jsonl.gz", "measured_requests.jsonl.gz"}
    if set(summary["raw_files"]) != expected_raw or {p.name for p in out.glob("*_requests.jsonl.gz")} != expected_raw:
        raise ValueError("Incomplete supplementary ledger census")
    origins = defaultdict(list)
    for source in physical["_source_requests"]:
        origins[source["kind"]].append(source)
    counts, legacy_mismatches = {}, 0
    for kind, episodes in (("immediate", 192), ("measured", 768)):
        cohort = summary["cohorts"][kind]
        native = registered["native_metadata"]
        setup = read(data / kind / "setup.json")
        for mode in MODES:
            if setup[mode]["native"] != native or summary["native_binding_checks"].get(kind + "/" + mode) is not True:
                raise ValueError("Supplementary native binary does not match every original worker")
        proof = cohort["physical_replay"]
        if (cohort.get("verified") is not True or proof.get("verified") is not True or proof.get("complete") is not True
                or proof.get("episodes") != episodes or cohort["census"]["scheduled_releases"] != episodes * 20
                or not all(cohort["workers"].values()) or proof["manifest_sha256"] != digest(data / kind / "manifest.json")
                or proof["maximum_state_difference"] > 2e-10):
            raise ValueError("Supplementary native physical replay population/proof differs")
        path = out / (kind + "_requests.jsonl.gz")
        if digest(path) != summary["raw_files"][path.name]:
            raise ValueError("Supplementary raw ledger hash changed")
        semantic, counted, mismatch_count = hashlib.sha256(), 0, 0
        for entry in rows(path):
            if counted >= len(origins[kind]):
                raise ValueError("Extra supplementary request")
            source = origins[kind][counted]
            for key, value in source.items():
                if key != "failed_planner_return" and entry.get(key) != value:
                    raise ValueError("Supplementary request identity differs from original complete source")
            detail = entry["audit"]
            if (detail.get("verified") is not True or detail.get("errors") or not detail.get("checks")
                    or not all(v is True for v in detail["checks"].values())
                    or detail["failed_planner_return"] is not source["failed_planner_return"]
                    or detail["legacy"]["checked"] is not True
                    or detail["legacy_mismatch"] != (detail["legacy"]["passed"] is False)):
                raise ValueError("Supplementary request gate, failure status or legacy verdict differs")
            if not source["failed_planner_return"]:
                required_checks = {"original_request_timing", "complete_native_queue_replay", "initial_observed_state_bitwise", "independent_python_transitions"}
                required_checks.update({"original_status_contract", "fixed_objective_semantics", "fixed_solver_objective_preserved"}
                    if source["mode"] == "fixed_refined" else {"original_return_contract", "repriced_objective_bitwise"})
                if (not required_checks.issubset(detail["checks"]) or set(detail["native_fields"]) != set(NATIVE_FIELDS)
                        or not all(v is True for v in detail["native_fields"].values())
                        or detail["transitions_checked"] != source["T"] or detail.get("local_failures")
                        or not 0 <= detail["max_local_tolerance_ratio"] <= 1):
                    raise ValueError("Incomplete native/local full-horizon queue checks")
            elif detail["transitions_checked"] != 0:
                raise ValueError("Failed request upgraded to an executable queue")
            if any(detail["thresholds"].get(k) != thresholds[k] for k in ("python_local_rtol", "python_local_atol", "native_kkt_tolerance", "motor_repair_cap")):
                raise ValueError("Per-request supplementary threshold differs")
            mismatch_count += detail["legacy_mismatch"]
            semantic.update((json.dumps(entry, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode())
            counted += 1
        audit = cohort["queue_audit"]
        if (counted != len(origins[kind]) or counted != proof["requests"] or counted != summary["records_counts"][kind]
                or audit["counts"]["requests"] != counted or audit["counts"]["verified_requests"] != counted
                or audit["counts"]["legacy_mismatches"] != mismatch_count or audit.get("failures")
                or semantic.hexdigest() != audit["records_sha256"] or not audit["verified"]):
            raise ValueError("Supplementary complete-request/legacy census or semantic hash differs")
        counts[kind] = counted
        legacy_mismatches += mismatch_count
    if legacy_mismatches != summary["legacy_global_rollout_mismatches"]:
        raise ValueError("Original accumulated-rollout failures were dropped")
    return {"verified": True, "report_binding_checked": reported is not None, "legacy_validation_verified": legacy["verified"],
            "legacy_global_rollout_mismatches": legacy_mismatches, "requests": counts,
            "raw_files": summary["raw_files"], "summary_sha256": digest(out / "summary.json"),
            "scope": "Mac verifies every saved native/local verdict, request/source binding and native physical proof; it does not rerun Linux kernels or relabel the legacy failure"}


def check_identity(directory, source_observations):
    """Recheck original returned arrays and exclusion traces; no plant or solve."""
    from experiments.certificate_budget.run import audit_trace
    from experiments.certificate_closed_loop.audit import worker_checks
    summary, reg, inputs = (read(directory / name) for name in ("summary.json", "registration.json", "inputs.json"))
    required = {"complete_census", "all_raw_decisions_traces_seeds", "complete_input_hashes", "cross_pass_outputs_identical", "single_cpu"}
    required.update(arm + suffix for arm in AUDIT_ARMS for suffix in
                    ("_options", "_runtime", "_registered_runtime", "_declared_controller", "_affinity", "_normal_gc", "_gc_threshold"))
    if (summary.get("verified") is not True or summary.get("protocol_complete") is not True
            or summary.get("observations") != 144 or summary.get("comparison_groups") != 864
            or summary.get("returns") != 2592 or summary.get("missing") or summary.get("check_failures")
            or not required.issubset(summary.get("checks", {})) or not all(v is True for v in summary["checks"].values())):
        raise ValueError("Native identity gates or the 144 x 6 x 3 census failed")
    if reg["passes"] != 6 or reg["arms"] != list(AUDIT_ARMS) or len(inputs) != 144 or digest(directory / "inputs.json") != reg["inputs_sha256"]:
        raise ValueError("Registered audit population changed")
    origins = {(s["case_id"], s["cycle"]): s for s in source_observations}
    if len(origins) != len(source_observations) or len(origins) != 144:
        raise ValueError("The complete physical source observation census differs")
    seen = set()
    for sample in inputs:
        key = sample["case_id"], sample["cycle"]
        if (key not in origins or key in seen or sample["source_plan_sha256"] != value_hash(sample["source_plan"])
                or sample["source_plan_sha256"] != origins[key]["source_plan_sha256"]
                or sample["input_sha256"] != origins[key]["input_sha256"]):
            raise ValueError("Restored audit observation differs from the original physical source plan")
        seen.add(key)
    if digest(directory / "registration.json") != summary["registration_sha256"]:
        raise ValueError("Audit registration hash changed")
    native = worker_checks(read(directory / "setup.json"), read(directory / "closed.json"), reg["provenance"])
    if not all(native.values()) or any(summary["checks"].get(k) != v for k, v in native.items()):
        raise ValueError("Recorded native options/runtime gates differ on independent recheck")
    expected_names = [f"pairs-{p:03d}.jsonl.gz" for p in range(6)]
    if sorted(summary["raw_files"]) != expected_names or sorted(p.name for p in directory.glob("pairs-*.jsonl.gz")) != expected_names:
        raise ValueError("Missing or extra audit pass shard")
    actual_hashes = {n: digest(directory / n) for n in expected_names}
    if actual_hashes != summary["raw_files"] or value_hash(actual_hashes) != summary["raw_sha256"]:
        raise ValueError("Audit raw hash changed")
    orders, failures, groups = list(permutations(AUDIT_ARMS)), [], 0
    decisions, comparison_counts = defaultdict(set), Counter()
    schedule = []
    for p, name in enumerate(expected_names):
        sequence = list(range(144)) if p % 2 == 0 else list(reversed(range(144)))
        cursor = 0
        for record in rows(directory / name):
            if cursor >= 144:
                raise ValueError("Extra same-input comparison")
            index = sequence[cursor]
            order = list(orders[(p + index) % len(orders)])
            schedule.append([p, index, order])
            sample = inputs[index]
            source_hash = value_hash({k: sample[k] for k in ("state", "previous_controls", "elapsed_stages")})
            if (record["pass"] != p or record["fixture"] != index or record["order"] != order
                    or record["input_sha256"] != sample["input_sha256"] or source_hash != sample["input_sha256"]
                    or set(record["outputs"]) != set(AUDIT_ARMS)):
                raise ValueError("Audit complete-input identity or ordering differs")
            full = record["outputs"]["full"]
            for arm in AUDIT_ARMS:
                plan = record["outputs"][arm]
                equal = decision_equal(full, plan)
                history = numeric_equal(plan.get("previous_controls"), sample["previous_controls"], optional=True) and plan.get("elapsed_stages") == sample["elapsed_stages"]
                trace = audit_trace(plan, full, {"full": "full", "previous_paces": "paces", "paces": "combined"}[arm])
                if not equal or not history or not trace["passed"]:
                    failures.append({"pass": p, "fixture": index, "arm": arm, "decision_equal": equal,
                                     "history_equal": history, "trace_passed": trace["passed"]})
                if arm != "full":
                    comparison_counts[arm] += equal
                decisions[(index, arm)].add(value_hash({k: plan.get(k) for k in (*FIELDS, *SCALARS)}))
            source_equal = decision_equal(sample["source_plan"], record["outputs"]["paces"])
            comparison_counts["source_replay"] += source_equal
            if not source_equal:
                failures.append({"pass": p, "fixture": index, "source_replay_equal": False})
            groups += 1
            cursor += 1
        if cursor != 144:
            raise ValueError("Missing same-input comparison")
    if value_hash(schedule) != reg["schedule_sha256"]:
        raise ValueError("Registered six-pass ordering changed")
    if dict(comparison_counts) != summary["identity_counts"]:
        raise ValueError("Saved equality counts differ from raw returned arrays")
    stable = len(decisions) == 432 and all(len(v) == 1 for v in decisions.values())
    return {"verified": not failures and stable, "groups": groups, "returns": groups * 3,
            "observations": len(inputs), "raw_files": actual_hashes, "comparison_counts": dict(comparison_counts),
            "cross_pass_identical": stable, "failures": failures, "native_gates": summary["checks"],
            "scope": "Exact original binary64 returned-array comparison and recorded trace audit; no cross-platform native solve"}


def offline_outlier_diagnostic(directory):
    """Keep every PACES deadline miss and expose GC/budget evidence, without tuning."""
    directory = Path(directory)
    inputs = read(directory / "inputs.json")
    observations, affected, valid_by_deadline = [], set(), Counter()
    for p in range(6):
        for row in rows(directory / f"pairs-{p:03d}.jsonl.gz"):
            plan = row["outputs"]["paces"]
            trace, index = plan["search_trace"][0], row["fixture"]
            sample = inputs[index]
            valid = "error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True
            for deadline in (50, 100):
                valid_by_deadline[str(deadline)] += valid and plan["wall_ns"] <= deadline * 1_000_000
            detail = {"pass": p, "fixture": index, "case_id": sample["case_id"], "cycle": sample["cycle"],
                "order": row["order"], "input_sha256": row["input_sha256"], "cold_input": sample["previous_controls"] is None,
                "wall_ns": plan["wall_ns"], "thread_cpu_ns": plan["thread_cpu_ns"],
                "wall_minus_thread_cpu_ns": plan["wall_minus_thread_cpu_ns"], "certificate_ns": plan["certificate_ns"],
                "certificate_components_ns": trace["certificate_components_ns"],
                "gc_collections": plan["gc_collections"], "gc_generation_ns": plan["gc_generation_ns"],
                "gc_collected_objects": plan["gc_collected_objects"], "gc_collection_ns": plan["gc_collection_ns"],
                "voluntary_context_switches": plan["voluntary_context_switches"],
                "involuntary_context_switches": plan["involuntary_context_switches"],
                "proposal_qps": plan["proposal_qps"], "refinement_qps": plan["refinement_qps"],
                "T": plan["T"], "status": plan["status"], "converged": plan["converged"],
                "valid": valid, "certification_scheduler": trace["certification_scheduler"],
                "decision_sha256": value_hash({k: plan.get(k) for k in (*FIELDS, *SCALARS)})}
            observations.append(detail)
            if plan["wall_ns"] > 50_000_000:
                affected.add(index)
    cases = []
    for index in sorted(affected):
        selected = [o for o in observations if o["fixture"] == index]
        sample = inputs[index]
        cases.append({"fixture": index, "case_id": sample["case_id"], "cycle": sample["cycle"],
            "state": sample["state"], "previous_controls": sample["previous_controls"], "elapsed_stages": sample["elapsed_stages"],
            "same_returned_decision_all_six_passes": len({o["decision_sha256"] for o in selected}) == 1,
            "six_passes": selected})
    raw = {f"pairs-{p:03d}.jsonl.gz": digest(directory / f"pairs-{p:03d}.jsonl.gz") for p in range(6)}
    return {"schema": 1, "returned_observations": len(observations), "valid_by_deadline": dict(valid_by_deadline),
            "paces_over_50ms": sum(o["wall_ns"] > 50_000_000 for o in observations), "affected_cases": cases,
            "source_files": {str((directory / n).resolve().relative_to(ROOT)): h for n, h in raw.items()},
            "interpretation": "Recorded generation-2 GC is inclusive real request work. Its large elapsed duration coincides with the face-generation span and exhausts the nonpreemptive optional budget, triggering canonical enumeration; no sample is removed or retimed. Absolute nested span timestamps were not recorded, so exact GC-to-phase overlap is an inference, not an independently timestamped attribution.",
            "scope": "Offline same-input timing only. This is not a measured physical-loop delivery rate, a new run, or permission to retune the frozen method."}


def check(data, report, audit, supplemental=None):
    data, report, audit = Path(data), Path(report), Path(audit)
    reported = read(report / "all.json" if report.is_dir() else report)
    provenance = read(audit / "registration.json")["provenance"]
    if provenance["campaign_registration_sha256"] != digest(data / "registration.json"):
        raise ValueError("Same-input audit belongs to another physical campaign")
    if provenance["sources"] != read(data / "registration.json")["sources"]:
        raise ValueError("Audit and physical source registrations differ")
    for name, expected in provenance["source_files"].items():
        if digest(child(data / "immediate", name)) != expected:
            raise ValueError("Audit source immediate evidence changed")
    physical = check_physical(data, reported, allow_supplemental=supplemental is not None)
    supplementary = None if supplemental is None else check_supplemental(Path(supplemental), data, physical, reported)
    physical.pop("_source_requests")
    if supplementary is not None:
        physical["physical_replay_scope"] = supplementary["scope"]
    identity = check_identity(audit, physical["source_observations"])
    paths = {Path(__file__).resolve(), data / "registration.json", data / "completion.json", data / "validation.json",
             report / "all.json" if report.is_dir() else report}
    paths.update(child(data, name) for name in read(data / "completion.json")["files"])
    paths.update(audit / name for name in ("registration.json", "inputs.json", "summary.json", "setup.json", "closed.json"))
    paths.update(audit / name for name in identity["raw_files"])
    if supplemental is not None:
        supplemental = Path(supplemental)
        paths.update(supplemental / n for n in ("registration.json", "completion.json", "summary.json"))
        paths.update(supplemental / n for n in supplementary["raw_files"])
    files = {str(path.resolve().relative_to(ROOT)): digest(path) for path in sorted(paths)}
    passed = not physical["discrepancies"] and identity["verified"]
    return {"schema": 1, "verified": passed, "passed": passed, "files": files,
            "physical": physical, "identity": identity, "supplemental": supplementary,
            "aggregate_tolerance": {"rtol": RTOL, "atol": ATOL, "applies_to": "Floating aggregate statistics only"},
            "exact_checks": "All integers, hashes, input identities and original same-input binary64 arrays",
            "scope": "Independent Mac raw-statistics verification; native physical replay is bound but not rerun",
            "sources": {"script_sha256": digest(__file__), "registration_sha256": digest(data / "registration.json"),
                        "report_sha256": digest(report / "all.json" if report.is_dir() else report),
                        "audit_summary_sha256": digest(audit / "summary.json")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "report", "audit", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--supplemental", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError("Preserve prior independent review reports")
    try:
        result = check(args.data, args.report, args.audit, args.supplemental)
    except Exception as exc:
        result = {"schema": 1, "verified": False, "passed": False, "files": {}, "error": str(exc), "script_sha256": digest(__file__)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({k: result[k] for k in ("verified", "error") if k in result}))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
