"""Verify each arm against independent solvers and replay every motor command on the measured clock."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import inspect
import json
from multiprocessing import get_context
from pathlib import Path

from experiments.first_tick.run import timed_request
from experiments.hover_free_first import verify as prior
from experiments.hover_prefix_intervention import verify as base
from experiments.hover_prefix_intervention.acquire import solver_options
from experiments.rental_hover_repeat.frozen_inputs import write
from experiments.strict_runtime.factory import make_controller
from . import acquire


GRID = prior.GRID


@lru_cache(maxsize=1)
def peer_controller(mode, generated, config_json):
    control = make_controller("paces", json.loads(config_json), generated)
    control.__class__ = acquire.prior.SecondReleaseController
    if mode == "second_30":
        from experiments.hover_p95 import backend
    else:
        from . import backend
    replacement = backend.install(control, generated)
    if replacement is not None:
        control = replacement
    return control


def replay_peer(mode, generated, config_json, plans):
    """Keep a separate solver process and its own chronological history on each flight."""
    control = peer_controller(mode, generated, config_json)
    control.reset()
    rows = []
    for state, elapsed in plans:
        if state is None:
            rows.append((None, None, None))
            continue
        result = timed_request(control, state, elapsed)
        source = dict(state=state, previous_controls=result.get("previous_controls"), elapsed_stages=elapsed)
        if "error" in result:
            rows.append((base.audit.value_hash(source), None, None))
            continue
        base.check_queue(state, result, "paces")
        rows.append((base.audit.value_hash(source), base.audit.decision_hash(result),
                     result["search_trace"][0]["horizons"]))
    return rows, solver_options(control)


def request_row(task, plan, full, fixed, singleton, previous, config, counts):
    checked_task = task | {"mode": "second_30"} if task["mode"] == "optimized" else task
    row, updated = prior.request_row(checked_task, plan, full, fixed, singleton, previous, config, counts)
    row["mode"] = task["mode"]
    trace = (plan.get("search_trace") or [{}])[0]
    for key in ("thread_cpu_ns", "wall_minus_thread_cpu_ns", "prediction_ns", "backend_wall_ns",
                "certificate_ns", "gc_collection_ns", "voluntary_context_switches",
                "involuntary_context_switches", "iterations", "refinement_fallback", "converged"):
        row[key] = plan.get(key)
    row["native_qp_ns"] = trace.get("native_qp_ns")
    row["candidate_solves"] = trace.get("candidate_solves")
    for key in ("initialize", "linearize", "search", "refine", "recover"):
        row["policy_" + key + "_ns"] = plan.get("policy_component_ns", {}).get(key)
    for key in ("floor_ns", "witness_generation_ns", "dual_validation_ns", "face_generation_ns",
                "upper_validation_ns", "screening_ns", "scheduling_ns"):
        row[key] = trace.get("certificate_components_ns", {}).get(key)
    for key in ("initialize", "solve", "recover"):
        row["sqp_" + key + "_ns"] = plan.get("component_ns", {}).get(key)
    return row, updated


def verify(args):
    reg = base.read(args.data/"registration.json")
    starts = base.read(args.starts)["starts"]
    tasks = acquire.schedule(starts)
    if reg.get("smoke"):
        tasks = [t for t in acquire.schedule(acquire.cohort.registered()["starts"][:1])
                 if t["phase"] == "primary" and t["budget_ms"] == 50 and t["condition"] == "nominal"]
    base.require(tuple(reg["modes"]) == acquire.ARMS and reg["tasks"] == tasks and reg["policy"] == "actual" and reg["prediction"] is True,
                 "Unexpected task registration or installation clock")
    refreg = base.read(args.campaign/"data/registration.json")
    base.require(refreg["sources"] == base.source_map() and len(refreg["sources"]) == 721,
                 "Original numerical sources changed")
    src = Path(__file__).resolve().parents[2]
    manifest = base.read(args.data/"manifest.json")
    closed_measurement = base.read(args.data/"close.json")
    base.require(reg["independent_inputs_sha256"] == base.digest(args.starts) == acquire.STARTS_SHA256
                 and reg["archived_registration_sha256"] == base.digest(args.campaign/"data/registration.json")
                 and (reg["smoke"] or reg["protocol_sha256"] == base.digest(Path(__file__).with_name("PROTOCOL.md")))
                 and all(base.digest(src/name) == sha for name, sha in reg["release_sources"].items())
                 and manifest["setup_sha256"] == base.digest(args.data/"setup.json")
                 and manifest["close_sha256"] == base.digest(args.data/"close.json"),
                 "Unbound measurement source, runtime or study protocol")
    context = base.read(args.data/"host-context.json")
    base.require(manifest["host_context_sha256"] == base.digest(args.data/"host-context.json")
                 and all(r["cgroup"] == context["parent_cgroup"] for r in context["worker_cgroups"].values())
                 and set(context["worker_cgroups"]) == set(acquire.ARMS),
                 "Unbound worker cgroup observation")
    setup = base.read(args.data/"setup.json")
    baseline = base.read(args.campaign/"data/immediate/setup.json")
    for mode, run in setup.items():
        original = baseline[acquire.reference_arm(mode)]
        base.require(closed_measurement[mode]["actual_options"] == run["actual_options"]
                     and all(run[k] == original[k] for k in ("actual_options", "gc_threshold", "worker_dependency_sha256", "affinity")),
                     "CPU, numerical settings or GC configuration changed")
    runtime = refreg["runtime"]["specification"]["current"]
    config = refreg["declaration"]["config"]
    full = base.Worker(runtime, args.generated/"full", "full", config, args.hop)
    plant = base.model.physical.plant(args.hop)
    fixed = make_controller("fixed_refined", config, args.generated/"fixed_refined")
    singleton = make_controller("full", config, args.generated/"singleton")
    base.require(singleton.cap == 60 and list(singleton.horizons) == GRID, "Changed internal model cap")
    singleton.horizons = (30,)
    args.out.mkdir(parents=True, exist_ok=False)
    rows, requests, peak, counts = [], [], 0., Counter()
    free_first = {}
    per_arm = {mode: Counter() for mode in acquire.ARMS}
    peers = {mode: ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn"))
             for mode in ("second_30", "optimized")}
    try:
        base.require(solver_options(fixed) == baseline["fixed_refined"]["actual_options"] and
                     solver_options(singleton) == full.metadata["actual_options"] == baseline["full"]["actual_options"],
                     "Validation solver options changed")
        for ep, task in base.records(args.data):
            row, maximum, _, motors_hash = base.verify_episode(ep, plant, "actual", True, task)
            row.update(physical_motor_trace_sha256=motors_hash, physical_state_trace_sha256=base.vector_hash(ep["states"]))
            actual_installs = {entry["cycle"]:entry["tick"] for entry in ep["installed"]}
            peak = max(peak, maximum)
            if task["mode"] == "fixed_refined":
                fixed.reset()
            peer_rows = [(None, None, None)] * len(ep["plans"])
            if task["mode"] in peers:
                other = "optimized" if task["mode"] == "second_30" else "second_30"
                source_history = [(p.get("planner_state"), p.get("elapsed_stages")) for p in ep["plans"]]
                peer_rows, opts = peers[other].submit(replay_peer, other, args.generated/("peer-"+other),
                    json.dumps(config, sort_keys=True), source_history).result()
                base.require(opts == baseline["paces"]["actual_options"], "Changed counterpart SQP settings")
            previous, episode_requests = None, []
            for p, (input_hash, result_hash, horizons) in zip(ep["plans"], peer_rows, strict=True):
                try:
                    one, previous = request_row(task, p, full, fixed, singleton, previous, config, per_arm[task["mode"]])
                except Exception as exc:
                    raise ValueError(f"Numerical verification failed at {task['case_id']}/{task['mode']}/"
                                     f"{task['budget_ms']}/{task['phase']}/cycle {p['cycle']}") from exc
                one["install_tick"] = actual_installs.get(p["cycle"])
                one["peer_decision_sha256"] = result_hash
                if task["mode"] in peers:
                    base.require(one["input_sha256"] == input_hash and one["actual_decision_sha256"] == result_hash
                                 and (result_hash is None or p["search_trace"][0]["horizons"] == horizons),
                                 f"Second-only policies diverged on {task} at cycle {p['cycle']}")
                    if result_hash is not None:
                        per_arm[task["mode"]]["matched_counterpart"] += 1
                episode_requests.append(one)
            if task["mode"] != "fixed_refined" and episode_requests[0]["actual_decision_sha256"]:
                signature = (episode_requests[0]["input_sha256"],episode_requests[0]["actual_decision_sha256"])
                base.require(free_first.setdefault(task["case_id"], signature) == signature,
                             "Free first decisions on an identical input differ")
            for i, label in enumerate(("first", "second")):
                p = episode_requests[i] if i < len(episode_requests) else {}
                row[label+"_horizon"] = p.get("T")
                row[label+"_status"] = p.get("status")
            second = episode_requests[1] if len(episode_requests) > 1 else {}
            row.update(second_install_tick=second.get("install_tick"), second_input_sha256=second.get("input_sha256"),
                       second_replay_horizon=second.get("original_grid_T"), second_ms=(
                           None if second.get("wall_ns") is None else second["wall_ns"]/1e6))
            requests.extend(episode_requests)
            rows.append(row)
            if len(rows)%24 == 0:
                print(f"Verified {len(rows)}/{len(tasks)} flights", flush=True)
    finally:
        for pool in peers.values():
            pool.shutdown()
        closed = full.close()
        full.log.close()
    base.require(closed["actual_options"] == full.metadata["actual_options"]
                 and solver_options(fixed) == baseline["fixed_refined"]["actual_options"]
                 and solver_options(singleton) == baseline["full"]["actual_options"], "Solver drift during validation")
    for checked in per_arm.values():
        counts.update(checked)
    submitted = sum(row["submitted"] for row in rows)
    base.require(submitted == sum(r["wall_ns"] is not None for r in requests)
                 == counts["matched_fixed"]+counts["matched_unrestricted"]+counts["matched_restricted"]+counts["errored"]
                 and len(rows) == len(tasks), "Incomplete paired verification")
    prior.csv_write(args.out/"episodes.csv", rows)
    prior.csv_write(args.out/"requests.csv", requests)
    validation_modules = (prior.request_row, prior.check_singleton, base.records, base.replay_search,
                          base.verify_episode, base.audit_trace, base.check_queue, base.seed_contract,
                          base.audit.compare, base.audit.decision_hash, solver_options, timed_request)
    validation_paths = {Path(inspect.getfile(function)).resolve() for function in validation_modules}
    validation_sources = {str(path.relative_to(src)): base.digest(path) for path in sorted(validation_paths)}
    report = dict(verified=True, episodes=len(rows), per_arm=per_arm, scheduled_requests=sum(r["scheduled"] for r in rows),
                  submitted_requests=submitted, matched_fixed=counts["matched_fixed"],
                  matched_restricted=counts["matched_restricted"], matched_unrestricted=counts["matched_unrestricted"],
                  errored=counts["errored"], verified_exclusions=counts["verified_exclusions"],
                  busy_releases=sum(r["status"]=="busy" for r in requests), free_first_cases=len(free_first),
                  state_max_abs_error=peak, source_sha256=base.digest(Path(__file__)), validation_sources=validation_sources,
                  starts_sha256=base.digest(args.starts), reference_registration_sha256=base.digest(args.campaign/"data/registration.json"),
                  manifest_sha256=base.digest(args.data/"manifest.json"), registration_sha256=base.digest(args.data/"registration.json"),
                  episodes_csv_sha256=base.digest(args.out/"episodes.csv"), requests_csv_sha256=base.digest(args.out/"requests.csv"))
    write(args.out/"verification.json", report)
    print(report, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("data","campaign","starts","hop","generated","out"):
        p.add_argument("--"+key, type=Path, required=True)
    verify(p.parse_args())
