"""Six-pass exact-input audit sampled from the new strict closed-loop source.

No old input registration is edited. Source physical replay, complete recorded
queue checks, comparisons and serialization are outside request timing. The
three controller calls retain the common complete-request timer unchanged.
"""
import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import gzip
import hashlib
from itertools import permutations
import json
import os
from pathlib import Path
import traceback

import numpy as np

from experiments.certificate_budget import run as strict
from experiments.certificate_reuse import run as identity

ROOT = identity.ROOT
ARMS = ("full", "previous_paces", "paces")
CYCLES = (0, 7, 19)
PASSES = 6
PERMUTATIONS = tuple(permutations(ARMS))
TRACE_ARMS = {"full": "full", "previous_paces": "paces", "paces": "combined"}
read, write, digest = identity.read, identity.write, identity.digest
RULE = {
    "source": "All 48 optimized strict PACES primary immediate source episodes",
    "cycles": list(CYCLES), "passes": PASSES, "arms": list(ARMS),
    "missing": "Keep the registered slot and physical-exit reason; never substitute a nearby observation",
    "order": "Each fixture visits all six arm permutations; alternate ascending/descending fixture order",
    "comparison": "Three variable-horizon methods must preserve T, objectives, all raw/recovered controls, states, residuals and seeds bitwise",
    "fallback": "Every original horizon is either canonically solved or strictly certified excluded; budget/failure alone never excludes it",
    "timing": "Common complete-request wall/CPU includes all certification, scheduler, copied witnesses, refinement, cleanup and common queue validation; RPC, independent replay and serialization excluded",
}


def value_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def schedule(count, passes=PASSES):
    for p in range(passes):
        indices = range(count) if p % 2 == 0 else reversed(range(count))
        for i in indices:
            yield p, i, PERMUTATIONS[(p+i) % len(PERMUTATIONS)]


def same_numeric(left, right):
    if left is None or right is None:
        return left is None and right is None
    a, b = np.asarray(left, dtype=np.float64), np.asarray(right, dtype=np.float64)
    return bool(a.shape == b.shape and np.isfinite(a).all() and np.isfinite(b).all()
                and a.tobytes() == b.tobytes())


def verify_source_history(episode):
    """Reconstruct planning memory, which is distinct from the installed queue."""
    from experiments.fixed_nmpc import backend
    from experiments.shared_face import design
    previous, last_release = None, None
    for cycle, plan in enumerate(episode["plans"]):
        release = plan["release_tick"]
        if plan["cycle"] != cycle or release != cycle*design.PERIOD:
            raise ValueError("Missing registered cycle or changed source release clock")
        if plan.get("delivery_status") == "busy":
            raise ValueError("Immediate source cannot have a busy release")
        expected_elapsed = 0 if last_release is None else (release-last_release)//design.SLOT
        if plan["elapsed_stages"] != expected_elapsed or "previous_controls" not in plan:
            raise ValueError("Source elapsed shift or full planning history missing")
        if not same_numeric(plan["previous_controls"], previous):
            raise ValueError("Source previous_controls differ from complete preceding controller output")
        if "error" in plan:
            previous = None  # The unchanged common timer invalidates failed calls.
        else:
            raw = np.asarray(plan["raw_controls"], dtype=float)
            if raw.shape != (plan["T"], 4) or not np.isfinite(raw).all():
                raise ValueError("Source previous control update is incomplete")
            previous = np.clip(raw, -backend.MID, backend.MID)
        last_release = release
    return len(episode["plans"])


def select_samples(episodes, wanted):
    """Keep every registered slot, including failed returns and early exits."""
    if len(wanted) != len(set(wanted)):
        raise ValueError("Duplicate wanted case")
    seen, samples, missing = set(), [], []
    for episode in episodes:
        if episode["mode"] != "paces":
            continue
        if (episode.get("cohort") != "retained" or episode.get("phase") != "primary"
                or episode.get("immediate") is not True or episode.get("kind") != "immediate"):
            raise ValueError("Use only the new retained primary immediate PACES source")
        case = episode["case_id"]
        if case not in wanted or case in seen:
            raise ValueError("Unexpected or repeated source episode")
        seen.add(case)
        plans = {p["cycle"]: p for p in episode["plans"]}
        if len(plans) != len(episode["plans"]):
            raise ValueError("Repeated source request cycle")
        verify_source_history(episode)
        labels = {k: episode[k] for k in ("case_id", "start_id", "condition", "phase", "cohort")}
        episode_sha = value_hash(episode)
        for cycle in CYCLES:
            if cycle not in plans:
                if cycle == 0 or episode.get("exit") is None or max(plans, default=-1) >= cycle:
                    raise ValueError("Missing registered cycle without an earlier physical exit")
                missing.append(labels | {"cycle": cycle, "reason": "physical_exit_before_cycle",
                                         "exit": episode["exit"], "source_episode_sha256": episode_sha})
                continue
            plan = plans[cycle]
            if plan.get("delivery_status") == "busy":
                raise ValueError("Immediate source cannot have a busy release")
            if "previous_controls" not in plan:
                raise ValueError("Source lacks the complete preceding control sequence")
            state = np.asarray(plan["state"], dtype=float)
            previous = plan["previous_controls"]
            elapsed = plan["elapsed_stages"]
            if state.shape != (12,) or not np.isfinite(state).all():
                raise ValueError("Invalid complete source state")
            if type(elapsed) is not int or elapsed < 0:
                raise ValueError("Invalid source elapsed-stage shift")
            if previous is not None:
                previous = np.asarray(previous, dtype=float)
                if previous.ndim != 2 or previous.shape[1] != 4 or not len(previous) or not np.isfinite(previous).all():
                    raise ValueError("Invalid complete source warm-start sequence")
            sample = labels | {"cycle": cycle, "state": state.tolist(),
                "previous_controls": None if previous is None else previous.tolist(),
                "elapsed_stages": elapsed, "source_plan": deepcopy(plan),
                "source_plan_sha256": value_hash(plan), "source_episode_sha256": episode_sha}
            sample["input_sha256"] = identity.input_hash(sample)
            samples.append(sample)
    if seen != set(wanted):
        raise ValueError("Incomplete source case population")
    key = lambda s: (s["case_id"], s["cycle"])
    return sorted(samples, key=key), sorted(missing, key=key)


def decision_hash(plan):
    """Exclude scheduling-dependent traces and every clock from solution identity."""
    names = (*identity.FIELDS, "T", "status", "converged", "refinement_qps",
             "refinement_fallback", "verified_local_QP_upper",
             "refinement_seed_policy")
    return value_hash({k: plan.get(k) for k in names})


def compare(left, right):
    result = identity.compare(left, right)
    extra = {}
    for field in ("verified_local_QP_upper",):
        try:
            a, b = np.asarray(left[field], dtype=np.float64), np.asarray(right[field], dtype=np.float64)
            extra[field] = bool(a.shape == b.shape == () and np.isfinite(a) and np.isfinite(b)
                                and a.tobytes() == b.tobytes())
        except (KeyError, ValueError, TypeError):
            extra[field] = False
    extra["refinement_seed_policy"] = left.get("refinement_seed_policy") == right.get("refinement_seed_policy")
    result["additional"] = extra
    result["bitwise"] = bool(result["bitwise"] and all(extra.values()))
    return result


def inspect_group(row, sample, config, *, replay=True):
    """Rebuild numerical evidence from raw outputs; never trust saved verdicts."""
    from experiments.algorithm_latency.engineering.costate_development import check_queue, seed_contract
    plans = row["outputs"]
    full = plans["full"]
    comparisons = {arm: compare(full, plans[arm]) for arm in ARMS if arm != "full"}
    comparisons["source_replay"] = compare(sample["source_plan"], plans["paces"])
    checks, traces, seeds, replay_errors = {}, {}, {}, {}
    for arm in ARMS:
        plan = plans[arm]
        checks[arm+"_restored_complete_history"] = bool("previous_controls" in plan
            and same_numeric(plan["previous_controls"], sample["previous_controls"])
            and plan.get("elapsed_stages") == sample["elapsed_stages"])
        if replay:
            try:
                check_queue(sample["state"], plan, "paces")
                checks[arm+"_independent_queue_replay"] = "error" not in plan
            except Exception as exc:
                checks[arm+"_independent_queue_replay"] = False
                replay_errors[arm] = str(exc)
        traces[arm] = strict.audit_trace(plan, full, TRACE_ARMS[arm])
        checks[arm+"_trace"] = traces[arm]["passed"]
        try:
            seeds[arm] = seed_contract(config, sample, plan)
            checks[arm+"_declared_seed"] = seeds[arm]["passed"]
            checks[arm+"_complete_shapes"] = bool(
                np.shape(plan["initial_controls"]) == (60, 4)
                and np.shape(plan["residuals"]) == (4,))
        except (KeyError, TypeError, ValueError) as exc:
            checks[arm+"_declared_seed"] = False
            seeds[arm] = {"passed": False, "error": str(exc)}
    checks.update({name+"_bitwise": value["bitwise"] for name, value in comparisons.items()})
    return {"passed": all(checks.values()), "checks": checks, "comparisons": comparisons,
            "traces": traces, "seeds": seeds, "replay_errors": replay_errors}


def collect(data, hop):
    from . import run as campaign
    data = Path(data)
    if data.name != "immediate":
        raise ValueError("Use the new complete immediate cohort")
    reg = campaign.check_registration(data.parent)
    manifest = read(data/"manifest.json")
    saved = read(data/"verification.json")
    checked = campaign.verify_cohort(Path(hop), data, reg, save=False)
    replay = checked["physical_replay"]
    if (replay != saved or not checked.get("verified")
            or not replay.get("verified") or not replay.get("complete")):
        raise ValueError("Source physical replay must independently reproduce its complete saved verification")
    if (manifest.get("episodes") != 192 or manifest.get("expected_episodes") != 192
            or not manifest.get("run_completed") or manifest.get("error") is not None
            or manifest.get("close_errors")):
        raise ValueError("Require the complete cleanly finished 192-episode immediate cohort")
    wanted = [t["case_id"] for t in reg["schedules"]["immediate"] if t["mode"] == "paces"]
    if len(wanted) != 48:
        raise ValueError("Expected all 48 preregistered PACES cases")
    samples, missing = select_samples(campaign.load_episodes(data), wanted)
    files = {n: digest(data/n) for n in ("manifest.json", "verification.json", "setup.json", "close_metadata.json")}
    files.update({a["file"]: digest(data/a["file"]) for a in manifest["archives"]})
    registry = [[case, cycle] for case in sorted(wanted) for cycle in CYCLES]
    config = reg["declaration"]["config"]
    provenance = {"schema": 1, "source_files": files,
        "campaign_registration_sha256": digest(data.parent/"registration.json"),
        "sources": reg["sources"], "runtime": reg["runtime"], "affinity": reg["affinity"],
        "config": config, "sampling_rule": RULE, "fixture_registry": registry,
        "missing": missing, "samples": len(samples), "samples_sha256": value_hash(samples),
        "expected_observations": 144, "expected_groups": 864, "expected_returns": 2592,
        "source_physical_replay": checked}
    return samples, provenance


def raw_paths(out):
    out = Path(out)
    passes = read(out/"registration.json")["passes"]
    expected = [out/f"pairs-{p:03d}.jsonl.gz" for p in range(passes)]
    if sorted(out.glob("pairs*.jsonl.gz")) != expected:
        raise ValueError("Missing, extra or mixed raw pass archives")
    return expected


def raw_rows(out):
    for path in raw_paths(out):
        with gzip.open(path, "rt") as stream:
            for line in stream:
                yield json.loads(line)


def worker_checks(setup, closed, reg):
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    from .factory import FACTORY
    checks = {}
    reference = setup.get("full", {})
    dependency = reg["runtime"]["dependencies"]["current"]
    expected_runtime = {"target": "AVX", "manifest_sha256": dependency["runtime_sha256"],
                        "library_hashes": dependency["runtime"]["library_hashes"]}
    for arm in ARMS:
        a, b = setup.get(arm, {}), closed.get(arm, {})
        checks[arm+"_options"] = bool(a.get("options") and a.get("options") == b.get("options") == reference.get("options"))
        checks[arm+"_runtime"] = bool(a.get("runtime") and identity.runtime_identity(a["runtime"])
            == identity.runtime_identity(b.get("runtime", {})) == identity.runtime_identity(reference.get("runtime", {})))
        checks[arm+"_registered_runtime"] = runtime_identity(a.get("runtime", {})) == runtime_identity(b.get("runtime", {})) == expected_runtime
        checks[arm+"_declared_controller"] = bool(a.get("declared_factory") == FACTORY
            and a.get("declared_mode") == arm and a.get("closed_loop_config") == reg["config"]
            and a.get("audit_observer_installed") is False)
        checks[arm+"_affinity"] = a.get("affinity") == b.get("affinity") == reg["affinity"]
        checks[arm+"_normal_gc"] = a.get("gc_enabled") is True and b.get("gc_enabled") is True
        checks[arm+"_gc_threshold"] = bool(a.get("gc_threshold") and a.get("gc_threshold") == b.get("gc_threshold") == reference.get("gc_threshold"))
    checks["single_cpu"] = len(reg["affinity"]) == 1
    return checks


def report(data, out, hop, *, save=False):
    """Read-only raw re-audit by default; includes fresh physical source replay."""
    out = Path(out)
    samples, provenance = collect(data, hop)
    saved_samples = read(out/"inputs.json")
    reg, setup, closed = (read(out/n) for n in ("registration.json", "setup.json", "closed.json"))
    if saved_samples != samples or reg["provenance"] != provenance:
        raise ValueError("Complete source observations or their registration changed")
    if digest(out/"inputs.json") != reg["inputs_sha256"] or reg["arms"] != list(ARMS):
        raise ValueError("Input archive or registered arms changed")
    expected = list(schedule(len(samples), reg["passes"]))
    if reg["schedule_sha256"] != value_hash([[p, i, list(a)] for p, i, a in expected]):
        raise ValueError("Registered solver ordering changed")
    records, details, hashes = [], [], {a: {} for a in ARMS}
    counts, failures = Counter(), Counter()
    for number, row in enumerate(raw_rows(out)):
        if number >= len(expected):
            raise ValueError("Extra raw comparison")
        p, i, order = expected[number]
        if (row["pass"] != p or row["fixture"] != i or row["order"] != list(order)
                or row["input_sha256"] != samples[i]["input_sha256"] or set(row["outputs"]) != set(ARMS)):
            raise ValueError("Reordered, missing, repeated or altered same-input return")
        diag = inspect_group(row, samples[i], provenance["config"])
        details.append({"pass": p, "fixture": i, **diag})
        for key, ok in diag["checks"].items():
            counts[key] += 1
            failures[key] += not ok
        for arm in ARMS:
            plan = row["outputs"][arm]
            trace = (plan.get("search_trace") or [{}])[0]
            valid = "error" not in plan and plan.get("converged") is True and plan.get("independent_queue_check") is True
            records.append({"pass": p, "fixture": i, "arm": arm,
                "cohort": "cold" if samples[i]["previous_controls"] is None else "warm",
                "wall_ms": plan["wall_ns"]*1e-6, "cpu_ms": plan["thread_cpu_ns"]*1e-6,
                "certificate_ms": plan.get("certificate_ns", 0)*1e-6,
                "proposal_qps": plan.get("proposal_qps", 0), "refinement_qps": plan.get("refinement_qps", 0),
                "fallback": bool(trace.get("fallback_to_enumeration", False)), "valid": valid, "error": plan.get("error")})
            hashes[arm].setdefault(i, set()).add(decision_hash(plan))
    checks = {"complete_census": len(details) == len(expected),
        "all_raw_decisions_traces_seeds": all(d["passed"] for d in details),
        "complete_input_hashes": all(identity.input_hash(s) == s["input_sha256"] for s in samples),
        "cross_pass_outputs_identical": all(len(h) == 1 for a in hashes.values() for h in a.values()),
        **worker_checks(setup, closed, provenance)}
    def subset(p, arm, cohort):
        return [r for r in records if (p is None or r["pass"] == p) and r["arm"] == arm
                and (cohort == "all" or r["cohort"] == cohort)]
    per_pass = [{"pass": p, "arm": a, "cohort": c, **strict.statistics(subset(p, a, c))}
                for p in range(reg["passes"]) for a in ARMS for c in ("all", "cold", "warm")]
    aggregate = [{"arm": a, "cohort": c, **strict.statistics(subset(None, a, c))}
                 for a in ARMS for c in ("all", "cold", "warm")]
    raw_files = {p.name: digest(p) for p in raw_paths(out)}
    complete = len(samples) == 144 and not provenance["missing"] and reg["passes"] == PASSES
    summary = {"schema": 1, "verified": all(checks.values()), "checks": checks,
        "protocol_complete": complete, "observations": len(samples), "missing": provenance["missing"],
        "comparison_groups": len(details), "returns": len(records),
        "identity_counts": {k: sum(d["comparisons"][k]["bitwise"] for d in details)
                            for k in ("previous_paces", "paces", "source_replay")},
        "per_pass": per_pass, "aggregate": aggregate, "check_counts": dict(counts),
        "check_failures": {k: v for k, v in failures.items() if v},
        "raw_files": raw_files, "raw_sha256": value_hash(raw_files),
        "registration_sha256": digest(out/"registration.json"),
        "scope": "Same-input audit sampled from independently replayed new immediate physics; offline timing is distinct from measured-delay closed-loop delivery or success."}
    if save:
        write(out/"summary.json", summary)
        write(out/"timing_rows.json", records)
        with gzip.open(out/"comparison.jsonl.gz", "wt") as stream:
            for detail in details:
                stream.write(json.dumps(detail, allow_nan=False)+"\n")
    return summary


def measure(data, out, generated, runtimes, hop, *, passes=PASSES):
    from .run import Worker
    from experiments.algorithm_latency.workers import runtime_provenance
    out, generated = Path(out), Path(generated)
    samples, provenance = collect(data, hop)
    if out.exists():
        raise FileExistsError("Use a fresh identity-audit directory; retain failures")
    if not samples:
        raise ValueError("No available source observations")
    if not 1 <= passes <= PASSES:
        raise ValueError("Use one to six predeclared passes")
    runtime = runtime_provenance(Path(runtimes))
    if runtime != provenance["runtime"] or sorted(os.sched_getaffinity(0)) != provenance["affinity"]:
        raise ValueError("Audit runtime or pinned affinity differs from source physical campaign")
    out.mkdir(parents=True)
    generated.mkdir(parents=True, exist_ok=True)
    write(out/"inputs.json", samples)
    reg = {"schema": 1, "created_utc": datetime.now(timezone.utc).isoformat(),
        "passes": passes, "arms": list(ARMS), "provenance": provenance,
        "inputs_sha256": digest(out/"inputs.json"),
        "schedule_sha256": value_hash([[p, i, list(a)] for p, i, a in schedule(len(samples), passes)])}
    write(out/"registration.json", reg)
    workers, setup, closed, error = {}, {}, {}, None
    try:
        for arm in ARMS:
            workers[arm] = Worker(runtime["specification"]["current"], generated/arm, arm, provenance["config"], Path(hop))
            setup[arm] = workers[arm].metadata
        write(out/"setup.json", setup)
        for p in range(passes):
            with gzip.open(out/f"pairs-{p:03d}.jsonl.gz", "wt") as stream:
                for phase, i, order in schedule(len(samples), passes):
                    if phase != p:
                        continue
                    outputs = {arm: workers[arm].request(samples[i])["record"] for arm in order}
                    stream.write(json.dumps({"pass": p, "fixture": i, "order": list(order),
                        "input_sha256": samples[i]["input_sha256"], "outputs": outputs}, allow_nan=False)+"\n")
            print("strict closed-loop same-input completed pass", p+1, flush=True)
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        raise
    finally:
        for arm, client in workers.items():
            try:
                closed[arm] = client.close()
            except Exception as exc:
                closed[arm] = {"close_error": str(exc)}
        write(out/"closed.json", closed)
        if error:
            write(out/"failure.json", error)
    value = report(data, out, hop, save=True)
    write(out/"completion.json", {"verified": value["verified"], "protocol_complete": value["protocol_complete"],
        "summary_sha256": digest(out/"summary.json"), "finished_utc": datetime.now(timezone.utc).isoformat()})
    if not value["verified"]:
        raise RuntimeError("Strict closed-loop identity audit failed; retain all raw records")
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "report"))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--hop", type=Path, required=True)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--runtimes", type=Path)
    parser.add_argument("--passes", type=int, default=PASSES)
    args = parser.parse_args()
    if args.action == "measure":
        if args.generated is None or args.runtimes is None:
            parser.error("measure needs --generated and --runtimes")
        result = measure(args.data, args.out, args.generated, args.runtimes, args.hop, passes=args.passes)
    else:
        result = report(args.data, args.out, args.hop, save=args.action == "report")
        if args.action == "verify" and read(args.out/"summary.json") != result:
            raise ValueError("Saved identity summary differs from independently re-audited raw records")
    print(json.dumps(result, allow_nan=False))
    if not result["verified"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
