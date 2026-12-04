"""No-selection physical retest of the frozen strict certificate controllers.

The timer, nonlinear plant, full queue validator, execution clock and independent
replay are imported unchanged. New code only declares the four arms, records the
complete scheduled census and owns the subprocess/archive boundary.
"""
import argparse
from copy import deepcopy
import gc
import gzip
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
from types import FunctionType, SimpleNamespace

import numpy as np

from experiments.algorithm_latency import workers as runtime_workers
from experiments.algorithm_latency.engineering import costate_development as development
from experiments.certificate_budget import run as preceding
from experiments.shared_face import design
from .factory import FACTORY, MODES, configuration

ROOT, HERE, BASELINE = preceding.ROOT, Path(__file__).resolve().parent, preceding.BASELINE
INPUTS = ROOT / "experiments/shared_face/inputs.json"
PRECEDING_MANIFEST = ROOT / "experiments/certificate_budget/rental/data/candidate_manifest.json"
NUMERICAL_FILES = ("__init__.py", "factory.py", "run.py", "audit.py", "protocol.md", "campaign.py")
KINDS = ("immediate", "measured")
COUNTS = {"immediate": 192, "measured": 768, "smoke": 32}
read, write, digest = preceding.read, preceding.write, preceding.digest


def source_map():
    """Validate the immutable 655-source closure; append explicit new sources."""
    original = read(PRECEDING_MANIFEST)["sources"]
    if len(original) != 655:
        raise ValueError("Previous frozen source census changed")
    for name, expected in original.items():
        if digest(ROOT / name) != expected:
            raise ValueError("Previously frozen source changed: " + name)
    result = dict(original)
    for name in NUMERICAL_FILES:
        path = HERE / name
        result[str(path.relative_to(ROOT))] = digest(path)
    return dict(sorted(result.items()))


def declaration():
    selected = read(BASELINE / "selection.json")["selected_declaration"]
    return {"factory": FACTORY, "config": configuration(selected["config"])}


def tasks_for(inputs, kind, smoke=False):
    """Retain all formal starts; the only smaller run is labelled smoke."""
    design.validate_frozen(inputs)
    if smoke or kind == "smoke":
        if kind != "smoke":
            raise ValueError("Smoke cannot masquerade as a formal cohort")
        ids = [s["start_id"] for s in inputs["starts"] if s["cohort"] == "development"][:2]
        tasks = [t for t in design.schedule(inputs, "confirmation", MODES, "primary")
                 if t["start_id"] in ids]
    else:
        if kind not in KINDS:
            raise ValueError("Unknown formal cohort")
        phases = ("primary",) if kind == "immediate" else design.PHASES
        tasks = [t for phase in phases for t in design.schedule(inputs, kind, MODES, phase)]
    if len(tasks) != COUNTS[kind]:
        raise ValueError("Scheduled episode census differs")
    return tasks


def mode_config(mode, declared):
    if mode not in MODES:
        raise ValueError("Unregistered arm")
    return declared["config"]


class Worker(development.mechanism.probe.Client):
    """One persistent native process; the complete episode executes inside it."""
    def __init__(self, spec, generated, mode, config, hop):
        generated = Path(generated)
        environment = os.environ.copy() | spec["env"]
        environment["PYTHONPATH"] = str(ROOT) + os.pathsep + environment.get("PYTHONPATH", "")
        for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
            environment[name] = "1"
        generated.mkdir(parents=True, exist_ok=True)
        self.log = (generated / "worker.log").open("w")
        self.process = subprocess.Popen(
            [spec["python"], "-u", "-m", __package__ + ".run", "worker"], cwd=ROOT,
            env=environment, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=self.log, text=True, bufsize=1)
        response = self.call({"action": "initialize", "mode": mode, "config": config,
                              "generated": str(generated.resolve()), "hop": str(Path(hop).resolve())})
        if not response.get("ok"):
            try:
                super().close()
            finally:
                raise RuntimeError("Strict worker initialization failed: " + str(response))
        self.metadata = response["result"]

    def _result(self, task):
        response = self.call(task)
        if not response.get("ok"):
            raise RuntimeError("Strict worker request failed: " + str(response))
        return response["result"]

    def request(self, source):
        return self._result({"action": "request", "source": source})

    def episode(self, state, condition, budget_ms, immediate=False):
        return self._result({"action": "episode", "state": state, "condition": condition,
                             "budget_ms": budget_ms, "immediate": immediate})

    def close(self):
        response = super().close()
        if not response.get("ok"):
            raise RuntimeError("Strict worker shutdown failed: " + str(response))
        return response["result"]


def worker():
    """RPC serialization and independent audit checks stay outside request time."""
    output = os.fdopen(os.dup(sys.stdout.fileno()), "w", buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    from experiments.dispatch_latency.runtime import verify_runtime
    from experiments.first_tick import run as timer
    from experiments.fixed_nmpc import run as physical
    from experiments.refinement_latency.engineering.qp_dual_probe import options_snapshot
    from .factory import make_controller
    active, plant, mode = None, None, None

    def options():
        return options_snapshot(active if hasattr(active, "refiners") else SimpleNamespace(refiners={30: active}))

    for line in sys.stdin:
        stop = False
        try:
            message = json.loads(line)
            if message["action"] == "initialize":
                if active is not None:
                    raise ValueError("Worker already initialized")
                verify_runtime("AVX", require_loaded=False)
                if not gc.isenabled() or len(os.sched_getaffinity(0)) != 1:
                    raise ValueError("Require normal GC and one pinned CPU")
                mode = message["mode"]
                active = make_controller(mode, message["config"], Path(message["generated"]))
                plant = physical.physical.plant(Path(message["hop"]))
                state, runtime, opts = runtime_workers.process_state(), verify_runtime("AVX", require_loaded=True), options()
                result = deepcopy(active.metadata) | {
                    "worker_process_state": state, "worker_runtime_attestation": runtime,
                    "worker_dependency_sha256": digest(os.environ["FIXED_NMPC_DEPENDENCIES"]),
                    "worker_pid": os.getpid(), "actual_options": opts, "declared_factory": FACTORY,
                    "declared_mode": mode, "audit_observer_installed": False,
                    "options": opts, "runtime": runtime, "affinity": state["affinity"], "gc_enabled": state["gc_enabled"],
                    "gc_threshold": state["gc_threshold"]}
            elif message["action"] == "request":
                source = message["source"]
                active.reset()
                active.previous = (None if source["previous_controls"] is None else
                                   np.array(source["previous_controls"], dtype=float))
                record = timer.timed_request(active, source["state"], source["elapsed_stages"])
                try:
                    development.check_queue(source["state"], record, mode)
                    record["independent_queue_check"] = "error" not in record
                except Exception as exc:
                    record["independent_queue_check"] = False
                    record["independent_queue_error"] = str(exc)
                result = {"record": record, "scope": "Offline identity request; reset/restore, IPC and independent Python replay excluded"}
            elif message["action"] == "episode":
                active.reset()
                result = physical.simulate(plant, lambda state, elapsed: timer.timed_request(active, state, elapsed),
                                           np.asarray(message["state"], dtype=float), message["condition"],
                                           message["budget_ms"], immediate=message["immediate"])
            elif message["action"] == "close":
                state, runtime, opts = runtime_workers.process_state(), verify_runtime("AVX", require_loaded=True), options()
                result = {"process_state": state, "runtime_attestation": runtime,
                          "dependency_sha256": digest(os.environ["FIXED_NMPC_DEPENDENCIES"]), "actual_options": opts,
                          "options": opts, "runtime": runtime, "affinity": state["affinity"], "gc_enabled": state["gc_enabled"],
                          "gc_threshold": state["gc_threshold"]}
                stop = True
            else:
                raise ValueError("Unknown strict closed-loop action")
            reply = {"ok": True, "result": physical.safe_json(result)}
        except Exception as exc:
            reply = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()}
        output.write(json.dumps(reply, allow_nan=False, separators=(",", ":")) + "\n")
        if "result" in locals():
            del result
        if "record" in locals():
            del record
        del reply, message
        if stop:
            break


def native_worker_checks(setup, closed, registration):
    checks = development.frozen.verify_workers(setup, closed, MODES, registration["runtime"], registration["affinity"])
    reference = setup.get("full", {}).get("actual_options", {})
    config = registration["declaration"]["config"]
    horizons = {str(n) for n in range(config["n_min"], config["n_max"] + 1, config["horizon_step"])}
    dependency = registration["runtime"]["dependencies"]["current"]
    expected = {"target": "AVX", "manifest_sha256": dependency["runtime_sha256"],
                "library_hashes": dependency["runtime"]["library_hashes"]}
    from experiments.algorithm_latency.engineering.causal_timing import runtime_identity
    for mode in MODES:
        a, b = setup.get(mode, {}), closed.get(mode, {})
        keys = {"30"} if mode == "fixed_refined" else horizons
        wanted = {key: reference.get(key) for key in keys}
        checks[mode] = bool(checks.get(mode) and set(reference) == horizons
            and a.get("actual_options") == b.get("actual_options") == wanted
            and a.get("audit_observer_installed") is False
            and a.get("declared_factory") == FACTORY and a.get("declared_mode") == mode
            and a.get("closed_loop_config") == config
            and runtime_identity(a.get("worker_runtime_attestation", {})) == expected
            == runtime_identity(b.get("runtime_attestation", {})))
    return checks


def check_registration(out):
    out = Path(out)
    reg = read(out / "registration.json")
    if reg.get("schema") != 1 or reg.get("role") != "strict_certification_closed_loop":
        raise ValueError("Unknown physical registration")
    if reg["sources"] != source_map():
        raise ValueError("Registered numerical sources changed")
    if reg["preceding_manifest_sha256"] != digest(PRECEDING_MANIFEST) or reg["selection_sha256"] != digest(BASELINE / "selection.json"):
        raise ValueError("Preceding strict declaration/source binding changed")
    if reg["declaration"] != declaration() or reg["selection_performed"] is not False:
        raise ValueError("Controller declaration changed or selection introduced")
    if reg["inputs_sha256"] != digest(INPUTS) or reg["inputs"] != read(INPUTS):
        raise ValueError("Retained physical inputs changed")
    kinds = ("smoke",) if reg["smoke"] else KINDS
    if set(reg["schedules"]) != set(kinds) or reg["modes"] != list(MODES):
        raise ValueError("Registered cohort or arm census differs")
    for kind in kinds:
        if reg["schedules"][kind] != tasks_for(reg["inputs"], kind, reg["smoke"]):
            raise ValueError("Registered task schedule changed")
    count = sum(COUNTS[kind] for kind in kinds)
    if reg["expected_episodes"] != count or reg["expected_scheduled_releases"] != count * design.RELEASES:
        raise ValueError("Registered episode/release denominator changed")
    return reg


def load_episodes(directory):
    """Require the exact shard census as well as individual hashes and counts."""
    directory = Path(directory)
    manifest = read(directory / "manifest.json")
    expected = [a["file"] for a in manifest["archives"]]
    if expected != [f"episodes-{i:03d}.jsonl.gz" for i in range(len(expected))]:
        raise ValueError("Noncanonical episode shard identity/order")
    if sorted(expected) != sorted(p.name for p in directory.glob("episodes-*.jsonl.gz")):
        raise ValueError("Missing or undeclared episode shard")
    yield from development.frozen.archive_rows(directory)


def check_episode_census(directory, reg, kind=None):
    directory = Path(directory)
    kind = directory.name if kind is None else kind
    tasks = reg["schedules"][kind]
    manifest = read(directory / "manifest.json")
    count = releases = unissued = 0
    for count, episode in enumerate(load_episodes(directory), 1):
        if count > len(tasks) or any(episode.get(key) != value for key, value in tasks[count - 1].items()):
            raise ValueError("Physical task ordering or identity differs")
        if episode.get("candidate") != episode["mode"] or episode.get("kind") != kind:
            raise ValueError("Episode arm/kind label differs")
        if episode.get("config") != mode_config(episode["mode"], reg["declaration"]):
            raise ValueError("Episode configuration changed")
        plans = episode["plans"]
        if not 1 <= len(plans) <= design.RELEASES:
            raise ValueError("Invalid number of physical planning releases")
        for cycle, plan in enumerate(plans):
            if plan["cycle"] != cycle or plan["release_tick"] != cycle * design.PERIOD:
                raise ValueError("Release clock or contiguous release census differs")
        if len(plans) < design.RELEASES and episode.get("exit") is None:
            raise ValueError("Missing releases without a recorded physical termination")
        releases += len(plans)
        unissued += design.RELEASES - len(plans)
    if count != len(tasks) or manifest["episodes"] != count or manifest["expected_episodes"] != len(tasks):
        raise ValueError("Physical episode census incomplete")
    if manifest["registration_sha256"] != digest(directory.parent / "registration.json"):
        raise ValueError("Cohort/registration binding changed")
    return {"complete": True, "episodes": count, "scheduled_releases": count * design.RELEASES,
            "observed_releases": releases, "unissued_after_exit": unissued}


def replay_cohort(hop, directory, *, save=True):
    """Run the frozen replay bytecode; read-only calls suppress only its writer.

    A private globals dictionary avoids mutating the imported module or touching
    the source archive. The numerical integration and comparisons are unchanged.
    """
    verify = development.verify
    if not save:
        verify = FunctionType(verify.__code__, verify.__globals__ | {"write": lambda *_args: None},
                              verify.__name__, verify.__defaults__, verify.__closure__)
    return verify(Path(hop), Path(directory))


def verify_cohort(hop, directory, registration, *, save=True):
    directory = Path(directory)
    census = check_episode_census(directory, registration)
    replay = replay_cohort(hop, directory, save=save)
    workers = native_worker_checks(read(directory / "setup.json"), read(directory / "close_metadata.json"), registration)
    manifest = read(directory / "manifest.json")
    verified = bool(census["complete"] and replay["verified"] and replay["complete"]
                    and all(workers.values()) and manifest["run_completed"]
                    and manifest.get("error") is None and not manifest.get("close_errors"))
    return {"verified": verified, "census": census, "workers": workers, "physical_replay": replay}


def verify_campaign(hop, out):
    out = Path(out)
    reg, cohorts = check_registration(out), {}
    completed = read(out / "completion.json")
    bindings = bool(completed["registration_sha256"] == digest(out / "registration.json") and
                    all(digest(out / n) == h for n, h in completed["files"].items()))
    for kind in reg["schedules"]:
        try:
            cohorts[kind] = verify_cohort(hop, out / kind, reg)
        except Exception as exc:
            cohorts[kind] = {"verified": False, "error": str(exc), "traceback": traceback.format_exc()}
    valid = bool(bindings and completed["run_completed"] and completed["sources_unchanged"]
                 and completed["runtime_unchanged"] and not completed.get("error")
                 and all(c["verified"] for c in cohorts.values()))
    result = {"schema": 1, "verified": valid, "complete_physical_validation": valid,
              "smoke": reg["smoke"], "cohorts": cohorts, "completion_bindings": bindings,
              "registration_sha256": digest(out / "registration.json"),
              "same_input_audit_required": not reg["smoke"],
              "scope": "Integrity and complete physical replay; no performance-based admission"}
    write(out / "validation.json", result)
    return result


def measure_cohort(args, registration, kind):
    directory, generated = args.out / kind, args.generated / kind
    directory.mkdir()
    active, setup, closed, archives, errors = {}, {}, {}, [], {}
    stream, error, completed = None, None, False
    declared = registration["declaration"]
    for name in ("setup.json", "close_metadata.json"):
        write(directory / name, {})
    try:
        spec = registration["runtime"]["specification"]["current"]
        for mode in MODES:
            active[mode] = Worker(spec, generated / mode, mode, declared["config"], args.hop)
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
            episode.update(candidate=mode, kind=kind, config=mode_config(mode, declared))
            stream.write(json.dumps(episode, allow_nan=False, separators=(",", ":")) + "\n")
            stream.flush()
            archives[-1]["episodes"] += 1
            if (i + 1) % 16 == 0:
                print(f"{kind}: {i + 1}/{len(registration['schedules'][kind])}", flush=True)
        completed = True
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        write(directory / "execution_failure.json", error)
    finally:
        for mode, instance in active.items():
            try:
                closed[mode] = instance.close()
            except Exception as exc:
                errors[mode] = {"error": str(exc), "traceback": traceback.format_exc()}
        write(directory / "close_metadata.json", closed)
        if stream is not None:
            stream.close()
            archives[-1]["sha256"] = digest(directory / archives[-1]["file"])
        write(directory / "manifest.json", {
            "schema": 1, "kind": kind, "archives": archives, "episodes": sum(a["episodes"] for a in archives),
            "expected_episodes": len(registration["schedules"][kind]),
            "registration_sha256": digest(args.out / "registration.json"), "run_completed": completed,
            "error": error, "close_errors": errors})
    if error or errors:
        raise RuntimeError("Physical execution failed; all available cohort evidence retained")


def run(args):
    if args.out.exists() or args.generated.exists():
        raise FileExistsError("Use fresh output and generated directories")
    if platform.system() != "Linux" or len(os.sched_getaffinity(0)) != 1 or not gc.isenabled():
        raise ValueError("Require Linux, one pinned CPU and normal GC")
    runtime, inputs = runtime_workers.runtime_provenance(args.runtimes), read(INPUTS)
    kinds = ("smoke",) if args.smoke else KINDS
    schedules = {kind: tasks_for(inputs, kind, args.smoke) for kind in kinds}
    episodes = sum(len(t) for t in schedules.values())
    registration = {
        "schema": 1, "role": "strict_certification_closed_loop", "smoke": bool(args.smoke),
        "selection_performed": False, "declaration": declaration(), "modes": list(MODES),
        "sources": source_map(), "preceding_manifest_sha256": digest(PRECEDING_MANIFEST),
        "selection_sha256": digest(BASELINE / "selection.json"), "runtime": runtime,
        "inputs": inputs, "inputs_sha256": digest(INPUTS), "schedules": schedules,
        "expected_episodes": episodes, "expected_scheduled_releases": episodes * design.RELEASES,
        "affinity": sorted(os.sched_getaffinity(0)), "normal_gc": True, "created_unix_ns": time.time_ns()}
    args.out.mkdir(parents=True)
    args.generated.mkdir(parents=True)
    write(args.out / "registration.json", registration)
    completed, error = False, None
    try:
        for kind in kinds:
            check_registration(args.out)
            if runtime_workers.runtime_provenance(args.runtimes) != runtime:
                raise ValueError("Native runtime changed before cohort")
            measure_cohort(args, registration, kind)
        completed = True
    except Exception as exc:
        error = {"error": str(exc), "traceback": traceback.format_exc()}
        write(args.out / "execution_failure.json", error)
    finally:
        logs = {}
        for path in args.generated.rglob("*.log"):
            destination = args.out / "worker_logs" / path.relative_to(args.generated)
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, destination)
            logs[str(destination.relative_to(args.out))] = digest(destination)
        write(args.out / "worker_logs.json", {"files": logs})
        try:
            sources_same = source_map() == registration["sources"]
            runtime_same = runtime_workers.runtime_provenance(args.runtimes) == runtime
        except Exception:
            sources_same, runtime_same = False, False
        files = {str(p.relative_to(args.out)): digest(p) for p in sorted(args.out.rglob("*")) if p.is_file()}
        write(args.out / "completion.json", {
            "schema": 1, "registration_sha256": digest(args.out / "registration.json"), "run_completed": completed,
            "error": error, "sources_unchanged": sources_same, "runtime_unchanged": runtime_same, "files": files})
    result = verify_campaign(args.hop, args.out)
    if not result["verified"]:
        raise RuntimeError("Physical integrity validation incomplete; evidence retained")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "plan", "worker"))
    for name in ("out", "generated", "hop", "runtimes"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.action == "worker":
        worker()
        return
    if args.action == "plan":
        kinds = ("smoke",) if args.smoke else KINDS
        result = {kind: len(tasks_for(read(INPUTS), kind, args.smoke)) for kind in kinds}
        result.update(expected_scheduled_releases=sum(result.values()) * design.RELEASES,
                      modes=list(MODES), smoke=args.smoke, selection_performed=False)
    elif args.action == "verify":
        if args.hop is None or args.out is None:
            parser.error("verify requires --hop --out")
        result = verify_campaign(args.hop, args.out)
    else:
        if any(getattr(args, name) is None for name in ("out", "generated", "hop", "runtimes")):
            parser.error("measure requires --out --generated --hop --runtimes")
        result = run(args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
