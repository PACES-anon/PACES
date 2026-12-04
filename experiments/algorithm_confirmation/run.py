"""Four-arm physical retest after an explicit dual-development admission.

No candidate is selected here. The original simulator, request timer, worker,
queue validator and retained/development schedules are reused unchanged.
"""
import argparse
from collections import defaultdict
import gc
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import time
import traceback

from . import selection
from experiments.shared_face import design
from experiments.algorithm_latency import workers as runtime_workers
from experiments.algorithm_latency.engineering import costate_development as development

ROOT, HERE = selection.ROOT, Path(__file__).resolve().parent
INPUTS = ROOT / "experiments/shared_face/inputs.json"
MODES = design.MODES
KINDS = ("confirmation", "immediate", "measured")
COUNTS = {"confirmation": 256, "immediate": 192, "measured": 768}
read, write, digest = selection.read, selection.write, selection.digest


def source_map(admitted):
    paths = (HERE / "__init__.py", HERE / "selection.py", HERE / "run.py", HERE / "protocol.md")
    result = dict(admitted["sources"])
    for path in paths:
        result[str(path.relative_to(ROOT))] = digest(path)
    return result


def tasks_for(inputs, kind):
    design.validate_frozen(inputs)
    if kind not in KINDS:
        raise ValueError("Unknown formal cohort")
    phases = ("primary",) if kind == "immediate" else design.PHASES
    tasks = [t for p in phases for t in design.schedule(inputs, kind, MODES, p)]
    if len(tasks) != COUNTS[kind]:
        raise ValueError("Formal cohort census changed")
    return tasks


def mode_config(mode, declaration):
    if mode not in MODES:
        raise ValueError("Unregistered arm")
    if mode in ("full", "paces"):
        return declaration["config"]
    from experiments.shared_face.controller import SHARED_FACE_CONFIG
    return SHARED_FACE_CONFIG


def native_worker_checks(setup, closed, registration):
    """Compare actual numerical options across arms, not merely within each."""
    checks = development.frozen.verify_workers(setup, closed, MODES,
                                               registration["runtime"], registration["affinity"])
    reference = setup.get("previous_paces", {}).get("actual_options", {})
    config = registration["declaration"]["config"]
    horizons = {str(n) for n in range(config["n_min"], config["n_max"] + 1, config["horizon_step"])}
    expected_dependency = registration["runtime"]["dependencies"]["current"]
    expected_runtime = {"target": "AVX", "manifest_sha256": expected_dependency["runtime_sha256"],
                        "library_hashes": expected_dependency["runtime"]["library_hashes"]}
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    for mode in MODES:
        a, b = setup.get(mode, {}), closed.get(mode, {})
        chosen = {"30"} if mode == "fixed_refined" else horizons
        wanted = {n: reference.get(n) for n in chosen}
        checks[mode] = bool(checks.get(mode) and set(reference) == horizons
            and a.get("actual_options") == b.get("actual_options") == wanted
            and a.get("audit_observer_installed") is False
            and a.get("declared_factory") == registration["declaration"]["factory"]
            and a.get("declared_mode") == mode
            and runtime_identity(a.get("worker_runtime_attestation", {})) == expected_runtime
            == runtime_identity(b.get("runtime_attestation", {})))
        if mode in ("full", "paces"):
            checks[mode] = bool(checks[mode] and a.get("config") == config)
    return checks


def check_registration(out, selection_path, *, reconstruct_raw=False):
    out = Path(out)
    reg = read(out / "registration.json")
    admitted = selection.verify(selection_path, reconstruct_raw=reconstruct_raw)
    if reg["selection_sha256"] != admitted["selection_sha256"]:
        raise ValueError("Formal selection seal changed")
    if reg["candidate_id"] != admitted["selected_candidate_id"] or reg["declaration"] != admitted["selected_declaration"]:
        raise ValueError("Formal controller differs from admitted winner")
    if reg["sources"] != source_map(admitted) or any(digest(selection.child(ROOT, n)) != h for n, h in reg["sources"].items()):
        raise ValueError("Registered formal/numerical sources changed")
    if reg["inputs_sha256"] != digest(INPUTS) or reg["inputs"] != read(INPUTS):
        raise ValueError("Retained inputs changed")
    for kind in KINDS:
        if reg["schedules"][kind] != tasks_for(reg["inputs"], kind):
            raise ValueError("Registered schedule changed")
    if reg.get("expected_episodes") != 1216 or reg.get("expected_scheduled_releases") != 24320:
        raise ValueError("Complete formal population required")
    if reg.get("selection_performed") is not False or reg.get("criteria_sha256") != selection.PROTOCOL_SHA256:
        raise ValueError("Formal run may not reselect")
    return reg


def check_episode_census(directory, registration, kind):
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    tasks = registration["schedules"][kind]
    count = 0
    for i, episode in enumerate(development.frozen.archive_rows(directory)):
        if i >= len(tasks) or any(episode.get(k) != v for k, v in tasks[i].items()):
            raise ValueError("Episode task/order differs from frozen schedule")
        mode = episode["mode"]
        if episode.get("candidate") != mode or episode.get("kind") != kind:
            raise ValueError("Replay arm/cohort identity changed")
        if episode.get("config") != mode_config(mode, registration["declaration"]):
            raise ValueError("Episode configuration changed")
        count += 1
    if count != manifest["episodes"] or manifest["expected_episodes"] != len(tasks):
        raise ValueError("Episode census differs from manifest")
    if manifest["registration_sha256"] != digest(directory.parent / "registration.json"):
        raise ValueError("Cohort registration changed")
    return count


def fixed_acceptance(record):
    """Use the original fixed-anchor validation, without PACES-only fields."""
    import numpy as np
    from experiments.fixed_nmpc import backend
    residual = np.asarray(record.get("residuals"), dtype=float)
    converged = bool(record.get("status") == 0 and residual.shape == (4,)
                     and np.isfinite(residual).all() and np.max(residual) <= backend.TOL)
    try:
        if "error" in record:
            raise ValueError(record["error"])
        development.check_queue(record["state"], record, "fixed_refined")
        valid = True
    except Exception:
        valid = False
    return {"contract_passed": valid, "native_kkt_converged": converged,
            "status2_usable": bool(valid and record.get("status") == 2)}


def group_metrics(episodes, kind, mode):
    metrics = development.frozen.group_metrics(episodes, kind)
    if mode == "fixed_refined":
        plans = [p for e in episodes for p in e["plans"] if p["delivery_status"] != "busy"]
        checked = [fixed_acceptance(p) for p in plans]
        metrics.update(contracts_passed=sum(v["contract_passed"] for v in checked),
                       native_converged=sum(v["native_kkt_converged"] for v in checked),
                       status2_usable=sum(v["status2_usable"] for v in checked),
                       acceptance_scope="Original fixed-N queue/status/fresh-residual contract; no PACES planning-price or seed requirements")
    else:
        metrics["acceptance_scope"] = "Original PACES queue/status/fresh-residual and planning-price contract"
    return metrics


def summarize_cohort(directory, registration):
    directory = Path(directory)
    kind = directory.name
    count = check_episode_census(directory, registration, kind)
    manifest = read(directory / "manifest.json")
    setup, closed = read(directory / "setup.json"), read(directory / "close_metadata.json")
    worker_checks = native_worker_checks(setup, closed, registration)
    by_group = defaultdict(list)
    for episode in development.frozen.archive_rows(directory):
        by_group[(episode["mode"], episode["phase"], episode["budget_ms"])].append(episode)
    combinations = [("primary", 0)] if kind == "immediate" else [(p, b) for p in design.PHASES for b in design.BUDGETS]
    groups = []
    confirmation_gates = {}
    expected = 16 if kind == "confirmation" else 48
    for phase, budget in combinations:
        metrics = {mode: group_metrics(by_group[(mode, phase, budget)], kind, mode) for mode in MODES}
        groups.append({"phase": phase, "budget_ms": budget, "arms": metrics,
                       "scope": "Complete physical requests; no timing/failed-return filtering"})
        new, old = metrics["paces"], metrics["previous_paces"]
        if kind == "confirmation":
            label = f"{phase}_{budget}"
            confirmation_gates[label + "_census"] = all(v["episodes"] == expected and v["requests"] == 20 * expected for v in metrics.values())
            confirmation_gates[label + "_valid"] = new["complete"] and new["contracts_passed"] == 320 and new["timing_valid_requests"] == old["timing_valid_requests"] == 320
            confirmation_gates[label + "_safe"] = new["raw_violation_counts_known"] and new["exits"] == new["invalid_requests"] == new["applied_violations"] == new["raw_violations"] == 0
            confirmation_gates[label + "_success"] = new["successes"] >= old["successes"]
            confirmation_gates[label + "_kkt"] = new["native_converged"] >= old["native_converged"]
            confirmation_gates[label + "_delivery"] = new["on_time"] >= old["on_time"]
            confirmation_gates[label + "_first_tick"] = new["first_tick"] == 16
            confirmation_gates[label + "_p95"] = new["p95_ms"] is not None and old["p95_ms"] is not None and new["p95_ms"] <= old["p95_ms"]
            confirmation_gates[label + "_cost"] = new["total_cost"] is not None and old["total_cost"] is not None and new["total_cost"] <= old["total_cost"] + 1e-10 * max(1., abs(old["total_cost"]))
    replay = read(directory / "verification.json")
    if replay["manifest_sha256"] != digest(directory / "manifest.json"):
        raise ValueError("Independent physical replay binding changed")
    records = [p for e in development.frozen.archive_rows(directory) if e["mode"] in ("full", "paces")
               for p in e["plans"] if p["delivery_status"] != "busy"]
    seed_checks = [development.seed_contract(registration["declaration"]["config"], p, p)["passed"] for p in records]
    common = {"complete_cohort": count == COUNTS[kind] and manifest["run_completed"],
              "worker_environment_and_native_options": set(worker_checks) == set(MODES) and all(worker_checks.values()),
              "physical_replay": replay.get("verified") is True and replay.get("complete") is True and replay.get("episodes") == count,
              "request_specific_seed_contract": bool(seed_checks) and all(seed_checks),
              "execution_completed_without_exception": manifest.get("error") is None and not manifest.get("close_errors")}
    result = {"schema": 1, "role": "selected_algorithm_physical_cohort", "kind": kind, "episodes": count,
              "candidate_id": registration["candidate_id"], "registration_sha256": digest(directory.parent / "registration.json"),
              "groups": groups, "common_gates": common, "worker_checks": worker_checks,
              "confirmation_gates": confirmation_gates,
              "confirmation_passed": all(common.values()) and all(confirmation_gates.values()) if kind == "confirmation" else None,
              "selection_changed": False, "formal_same_input_audit_complete": False}
    write(directory / "summary.json", result)
    return result


def verify_campaign(hop, out, selection_path):
    """No solver or live-runtime call: replay every saved physical episode."""
    out = Path(out)
    reg = check_registration(out, selection_path)
    done = read(out / "completion.json")
    if done["registration_sha256"] != digest(out / "registration.json"):
        raise ValueError("Campaign completion registration changed")
    for name, expected in done["files"].items():
        if digest(selection.child(out, name)) != expected:
            raise ValueError("Completed physical artifact changed: " + name)
    results = {}
    for kind in KINDS:
        directory = out / kind
        if not (directory / "manifest.json").exists():
            continue
        check_episode_census(directory, reg, kind)
        try:
            development.verify(Path(hop), directory)
        except Exception as exc:
            write(directory / "verification.json", {"verified": False, "complete": False, "episodes": None,
                  "error": str(exc), "traceback": traceback.format_exc(), "manifest_sha256": digest(directory / "manifest.json")})
        try:
            results[kind] = summarize_cohort(directory, reg)
        except Exception as exc:
            results[kind] = {"verified": False, "error": str(exc), "traceback": traceback.format_exc()}
            write(directory / "summary_failure.json", results[kind])
    complete = bool(done.get("run_completed") and done.get("sources_unchanged") and done.get("runtime_unchanged")
                    and done.get("error") is None and set(results) == set(KINDS)
                    and all(selection.all_true(r.get("common_gates")) for r in results.values()))
    result = {"schema": 1, "role": "selected_algorithm_physical_campaign", "complete_physical_validation": complete,
              "registration_sha256": digest(out / "registration.json"), "completion_sha256": digest(out / "completion.json"),
              "cohorts": results, "selection_changed": False, "formal_same_input_audit_complete": False,
              "publication_ready": False, "scope": "Physical cohorts only; the separate 144-input six-pass identity audit remains required"}
    write(out / "physical_summary.json", result)
    return result


def measure_cohort(args, registration, kind):
    directory, generated = args.out / kind, args.generated / kind
    directory.mkdir()
    active, setup, closed, archives, errors = {}, {}, {}, [], {}
    stream = None
    error = None
    completed = False
    declaration = registration["declaration"]
    spec = registration["runtime"]["specification"]["current"]
    for name in ("setup.json", "close_metadata.json"):
        write(directory / name, {})
    try:
        for mode in MODES:
            active[mode] = development.Worker(spec, generated / mode, declaration["factory"], declaration["config"], mode, args.hop, observe=False)
            setup[mode] = active[mode].metadata
            write(directory / "setup.json", setup)
        for i, task in enumerate(registration["schedules"][kind]):
            if i % 8 == 0:
                if stream is not None:
                    stream.close()
                    archives[-1]["sha256"] = digest(directory / archives[-1]["file"])
                name = f"episodes-{i // 8:03d}.jsonl.gz"
                archives.append({"file": name, "episodes": 0})
                stream = gzip.open(directory / name, "xt", compresslevel=6)
            mode = task["mode"]
            episode = active[mode].episode(task["x0"], task["condition"], task["budget_ms"], immediate=kind == "immediate")
            episode.update(task)
            episode.update(candidate=mode, kind=kind, config=mode_config(mode, declaration))
            stream.write(json.dumps(episode, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            archives[-1]["episodes"] += 1
            if (i + 1) % 16 == 0:
                print(f"{kind}: {i + 1}/{COUNTS[kind]}", flush=True)
        completed = True
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        write(directory / "execution_failure.json", error)
    finally:
        for mode, worker in active.items():
            try:
                closed[mode] = worker.close()
            except Exception as exc:
                errors[mode] = {"error": str(exc), "traceback": traceback.format_exc()}
        write(directory / "close_metadata.json", closed)
        if stream is not None:
            stream.close()
            archives[-1]["sha256"] = digest(directory / archives[-1]["file"])
        manifest = {"schema": 1, "kind": kind, "archives": archives, "episodes": sum(a["episodes"] for a in archives),
                    "expected_episodes": COUNTS[kind], "registration_sha256": digest(args.out / "registration.json"),
                    "run_completed": completed, "error": error, "close_errors": errors}
        write(directory / "manifest.json", manifest)
    if error or errors:
        raise RuntimeError("Physical execution failed; all available cohort evidence was preserved")


def run(args):
    if args.out.exists() or args.generated.exists():
        raise FileExistsError("Use fresh formal output and generated directories")
    if args.out.resolve().is_relative_to(args.selection.resolve().parent):
        raise ValueError("Formal outcomes must not be written inside the immutable engineering seal")
    if platform.system() != "Linux" or len(os.sched_getaffinity(0)) != 1 or not gc.isenabled():
        raise ValueError("Formal measurement requires one pinned Linux CPU and normal GC")
    admitted = selection.verify(args.selection, reconstruct_raw=True)
    runtime = runtime_workers.runtime_provenance(args.runtimes)
    inputs = read(INPUTS)
    schedules = {kind: tasks_for(inputs, kind) for kind in KINDS}
    registration = {"schema": 1, "role": "selected_algorithm_formal_registration",
                    "selection_sha256": admitted["selection_sha256"], "candidate_id": admitted["selected_candidate_id"],
                    "declaration": admitted["selected_declaration"], "selection_performed": False,
                    "sources": source_map(admitted), "runtime": runtime, "inputs": inputs, "inputs_sha256": digest(INPUTS),
                    "schedules": schedules, "expected_episodes": 1216, "expected_scheduled_releases": 24320,
                    "criteria_sha256": selection.PROTOCOL_SHA256, "affinity": sorted(os.sched_getaffinity(0)),
                    "normal_gc": True, "created_unix_ns": time.time_ns(),
                    "formal_same_input_audit": "Pending separate 144-observation six-pass audit; physical completion is insufficient for publication"}
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True)
    write(args.out / "registration.json", registration)
    completed, error = False, None
    try:
        for kind in KINDS:
            check_registration(args.out, args.selection)
            if runtime_workers.runtime_provenance(args.runtimes) != runtime:
                raise ValueError("Runtime changed before cohort")
            measure_cohort(args, registration, kind)
            # Performance gates never skip later cohorts or reselect a controller.
        completed = True
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        write(args.out / "execution_failure.json", error)
    finally:
        logs = {}
        for path in args.generated.rglob("*.log"):
            dest = args.out / "worker_logs" / path.relative_to(args.generated)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            logs[str(dest.relative_to(args.out))] = digest(dest)
        write(args.out / "worker_logs.json", {"files": logs})
        source_same = all((ROOT / n).is_file() and digest(ROOT / n) == h for n, h in registration["sources"].items())
        try:
            runtime_same = runtime_workers.runtime_provenance(args.runtimes) == runtime
        except Exception:
            runtime_same = False
        write(args.out / "completion.json", {"schema": 1, "registration_sha256": digest(args.out / "registration.json"),
              "run_completed": completed, "error": error, "sources_unchanged": source_same,
              "runtime_unchanged": runtime_same, "files": selection.census(args.out)})
    result = verify_campaign(args.hop, args.out, args.selection)
    if not result["complete_physical_validation"]:
        raise RuntimeError("Formal physical validation incomplete; archived evidence retained")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "plan"))
    for name in ("selection", "runtimes", "hop", "out", "generated"):
        parser.add_argument("--" + name, type=Path)
    args = parser.parse_args()
    if args.action == "plan":
        inputs = read(INPUTS)
        result = {kind: len(tasks_for(inputs, kind)) for kind in KINDS}
        result.update(expected_scheduled_releases=sum(result.values()) * 20,
                      modes=MODES, selection_required=True, formal_same_input_audit_separate=True)
    elif args.action == "verify":
        if any(getattr(args, name) is None for name in ("selection", "hop", "out")):
            parser.error("verify requires --selection --hop --out")
        result = verify_campaign(args.hop, args.out, args.selection)
    else:
        if any(getattr(args, name) is None for name in ("selection", "runtimes", "hop", "out", "generated")):
            parser.error("measure requires explicit --selection --runtimes --hop --out --generated")
        result = run(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
