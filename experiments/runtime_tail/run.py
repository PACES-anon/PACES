"""Runtime-tail retest; preceding numerical archives stay immutable."""
import argparse
import gzip
import gc
from contextlib import contextmanager
import hashlib
import importlib
import json
import os
import platform
import resource
from pathlib import Path
from time import perf_counter_ns, thread_time_ns, perf_counter_ns as gc_clock_ns

import numpy as np

from experiments.fixed_nmpc import run as prior
from experiments.tail_latency import run as preceding

from . import design

HERE = Path(__file__).resolve().parent
SHARD_SIZE = 8
FACTORY = "experiments.runtime_tail.controller:make_controller"
safe_json = prior.safe_json
digest = prior.digest
load_episodes = prior.load_episodes
physical = prior.physical
backend = prior.backend
stage_cost = prior.stage_cost
terminal_cost = prior.terminal_cost


def sources():
    root = HERE.parents[1]
    excluded = {"diagnose.py", "report.py"}
    paths = [p for p in HERE.iterdir() if p.is_file() and not p.name.startswith("._")
             and p.name not in excluded and p.suffix in (".py", ".c", ".cpp", ".h", ".npz")]
    paths.append(HERE/"protocol.md")
    return preceding.sources() | {str(p.relative_to(root)):digest(p) for p in sorted(paths)}


def factory(spec):
    module, name = spec.split(":", 1)
    return getattr(importlib.import_module(module), name)


def thread_usage():
    """Per-thread scheduler counters only; process counters are not substituted."""
    who = getattr(resource, "RUSAGE_THREAD", None)
    if who is None:
        return None
    usage = resource.getrusage(who)
    return int(usage.ru_nvcsw), int(usage.ru_nivcsw)


def timing_valid(record):
    if any(not isinstance(record.get(key), (int, np.integer)) or record[key] < 0
           for key in ("wall_ns", "thread_cpu_ns")):
        return False
    values = [record.get(key) for key in ("voluntary_context_switches", "involuntary_context_switches")]
    switches_valid = all(value is None for value in values) or all(isinstance(value, (int, np.integer)) and value >= 0 for value in values)
    gc_fields = [record.get(key) for key in ("gc_collections", "gc_generation_ns", "gc_collected_objects", "gc_uncollectable_objects")]
    gc_valid = all(isinstance(values, list) and len(values) == 3 and all(
        isinstance(value, (int, np.integer)) and value >= 0 for value in values) for values in gc_fields)
    return bool(switches_valid and gc_valid and record.get("gc_collection_ns") == sum(record["gc_generation_ns"]))


@contextmanager
def gc_observation():
    """Observe normal GC; never disable it or force a collection off the clock."""
    counts, durations, collected, uncollectable = [0]*3, [0]*3, [0]*3, [0]*3
    starts = {}
    def callback(phase, info):
        generation = int(info.get("generation", 0))
        if phase == "start":
            starts[generation] = gc_clock_ns()
        elif phase == "stop":
            counts[generation] += 1
            began = starts.pop(generation, None)
            if began is not None:
                durations[generation] += gc_clock_ns()-began
            collected[generation] += int(info.get("collected", 0))
            uncollectable[generation] += int(info.get("uncollectable", 0))
    statistics = {"gc_collections":counts, "gc_generation_ns":durations,
                  "gc_collected_objects":collected, "gc_uncollectable_objects":uncollectable}
    gc.callbacks.append(callback)
    try:
        yield statistics
    finally:
        gc.callbacks.remove(callback)
        statistics["gc_collection_ns"] = sum(durations)


def timed_request(controller, state, elapsed_stages):
    began = perf_counter_ns()
    cpu_began = thread_time_ns()
    usage_before = thread_usage()
    with gc_observation() as gc_stats:
        result = {}
        try:
            observed = np.array(state, dtype=float, copy=True)
            result = controller.request(observed, elapsed_stages=elapsed_stages)
            if "wall_ns" in result:
                result["backend_wall_ns"] = result.pop("wall_ns")
            if "error" not in result:
                # Exactly one common post-solve rollout, using the compiled kernel.
                result = controller.native.validate_queue(observed, result)
                if "planner_time_price" in result:
                    # Ranking price is explicit; physical evaluation remains unchanged.
                    rho = float(result["planner_time_price"])
                    if not np.isfinite(rho) or rho < 0.:
                        raise ValueError("Invalid declared planner time price")
                    result["J"] = result["common_rollout_J"] + (rho-design.PRICE)*result["T"]
            if "error" in result:
                controller.invalidate()
        except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            controller.invalidate()
            result["error"] = f"{type(exc).__name__}: {exc}"
        result["raw_queue_available"] = "raw_queue" in result
        if "error" not in result:
            # The common validator has already established finiteness and all counts.
            result["raw_queue_nonfinite_samples"] = 0
        elif "raw_queue" in result:
            raw = np.asarray(result["raw_queue"], dtype=float)
            nonfinite = int(np.count_nonzero(~np.isfinite(raw)))
            result["raw_queue_nonfinite_samples"] = nonfinite
            if raw.size and not nonfinite:
                result["raw_box_violation"] = float(max(0., np.max(-raw), np.max(raw-backend.MAX_MOTOR)))
                result["raw_violating_motor_samples"] = int(np.count_nonzero((raw < 0.) | (raw > backend.MAX_MOTOR)))
                result["material_raw_violating_motor_samples"] = int(np.count_nonzero((raw < -1e-6) | (raw > backend.MAX_MOTOR+1e-6)))
            else:
                for name in ("raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"):
                    result[name] = None
        else:
            result["raw_queue_nonfinite_samples"] = None
            for name in ("raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"):
                result.setdefault(name, None)
    result.update(gc_stats)
    usage_after = thread_usage()
    result["thread_cpu_ns"] = thread_time_ns()-cpu_began
    counters = (None, None) if usage_before is None or usage_after is None else tuple(
        after-before for before, after in zip(usage_before, usage_after, strict=True))
    result["voluntary_context_switches"], result["involuntary_context_switches"] = counters
    result["wall_ns"] = perf_counter_ns()-began
    result["wall_minus_thread_cpu_ns"] = result["wall_ns"]-result["thread_cpu_ns"]
    return safe_json(result)


def _matching_rows(saved, fresh):
    """Path-independent numeric comparison of archived selection summaries."""
    if len(saved) != len(fresh):
        return False
    for left, right in zip(saved, fresh, strict=True):
        left = {key:value for key, value in left.items() if key != "data"}
        right = {key:value for key, value in right.items() if key != "data"}
        if left.keys() != right.keys():
            return False
        for key, value in left.items():
            if (key.endswith("_ms") or key == "full_duration_cost") and isinstance(value, (int, float)):
                if right[key] is None or not np.isclose(value, right[key], rtol=1e-12, atol=1e-12):
                    return False
            elif key.startswith("order_") and key.endswith("_ms"):
                if value.keys() != right[key].keys() or any(not np.isclose(v, right[key][k], rtol=1e-12, atol=1e-12) for k,v in value.items()):
                    return False
            elif value != right[key]:
                return False
    return True


def check_selection(path, config, frozen_inputs):
    """Require complete replayed candidate and anchor evidence before the retained-case retest."""
    path = Path(path)
    selection = json.loads(path.read_text())
    if selection["config"] != config or selection["sources"] != sources():
        raise ValueError("Selected numerical configuration/source changed")
    if selection["inputs_sha256"] != digest(frozen_inputs):
        raise ValueError("Selection refers to another frozen input artifact")
    if not selection.get("selection_rule") or not selection.get("development") or not selection.get("anchor_evidence"):
        raise ValueError("Selection must state its rule and complete candidate/anchor evidence")
    for item in selection["development"] + [selection["anchor_evidence"]]:
        data = (path.parent/item["data"]).resolve()
        manifest = json.loads((data/"manifest.json").read_text())
        if digest(data/"manifest.json") != item["manifest_sha256"]:
            raise ValueError("Development manifest changed")
        if manifest["inputs_sha256"] != selection["inputs_sha256"]:
            raise ValueError("Development uses different frozen inputs")
        if manifest["kind"] != "development" or not manifest["complete_development_starts"]:
            raise ValueError("Selection requires all eight development starts")
        if (manifest["sources"] != selection["sources"] or not manifest["sources_unchanged"]
                or not manifest["dependencies_unchanged"]):
            raise ValueError("Development numerical source mismatch")
        for shard in manifest["archives"]:
            if digest(data/shard["file"]) != shard["sha256"]:
                raise ValueError("Changed development observations")
        audit = json.loads((data/"audit/verification.json").read_text())
        if not audit["verified"] or audit["manifest_sha256"] != item["manifest_sha256"]:
            raise ValueError("Development evidence lacks a matching replay audit")
    evidence = [(path.parent/item["data"]).resolve() for item in selection["development"]]
    expected, rows = rank_development([development_summary(data) for data in evidence])
    if expected != config:
        raise ValueError("Selected configuration does not follow the frozen development rule")
    if not _matching_rows(selection["frontier"], rows):
        raise ValueError("Development frontier no longer matches the archived observations")
    anchor_path = (path.parent/selection["anchor_evidence"]["data"]).resolve()
    anchors = [development_summary(anchor_path, mode) for mode in design.ANCHOR_MODES]
    if not _matching_rows(selection["anchors"], anchors):
        raise ValueError("Independent anchor evidence changed")
    winner = next(row for row in rows if row["selected"])
    if competitive_checks(winner, competitive_anchors(config, anchors)) != selection["competitive_checks"]:
        raise ValueError("Independent anchor competitiveness checks changed")
    return digest(path)


def measure(hop, out, generated, kind, frozen_inputs, config_path, modes=design.MODES,
            selection=None, start_ids=None, factory_spec=FACTORY):
    out, frozen_inputs, config_path = Path(out), Path(frozen_inputs), Path(config_path)
    if out.exists():
        raise FileExistsError(out)
    if factory_spec != FACTORY:
        raise ValueError("The registered controller factory is fixed by the protocol")
    input_sha, config_sha = digest(frozen_inputs), digest(config_path)
    inputs = json.loads(frozen_inputs.read_text())
    design.validate_frozen(inputs)
    config = json.loads(config_path.read_text())
    if kind != "development" and tuple(modes) != design.MODES:
        raise ValueError("Formal validation requires all four registered arms")
    selection_sha = None
    if kind != "development":
        if selection is None:
            raise ValueError("Retained-case validation requires a frozen development-selection artifact")
        selection_sha = check_selection(selection, config, frozen_inputs)
    phases = ("primary",) if kind == "immediate" else design.PHASES
    tasks = [task for phase in phases for task in design.schedule(inputs, kind, modes, phase, start_ids)]
    frozen_sources = sources()
    f = physical.plant(Path(hop))
    dependency_path = Path(os.environ["FIXED_NMPC_DEPENDENCIES"])
    dependency_sha = digest(dependency_path)
    dependencies = json.loads(dependency_path.read_text())
    create = factory(factory_spec)
    controllers, setup = {}, {}
    # No compilation or dimension-dependent preparation interleaves with episodes.
    for mode in modes:
        began = perf_counter_ns()
        controllers[mode] = create(mode, config, Path(generated))
        setup[mode] = {"wall_ns":perf_counter_ns()-began, "metadata":controllers[mode].metadata}
    out.mkdir(parents=True)
    archives, loads = [], []
    before = prior.timing_probe()
    archive = None
    try:
        for index, task in enumerate(tasks):
            controller = controllers[task["mode"]]
            controller.reset()
            if index % SHARD_SIZE == 0:
                if archive is not None:
                    archive.close()
                    archives[-1]["sha256"] = digest(out/archives[-1]["file"])
                name = f"episodes-{index//SHARD_SIZE:03d}.jsonl.gz"
                archives.append({"file":name, "episodes":0})
                archive = gzip.open(out/name, "xt", compresslevel=6)  # noqa: SIM115 -- rotated shards close in finally
            def request(state, elapsed, active=controller):
                return timed_request(active, state, elapsed)
            episode = prior.simulate(f, request, np.array(task["x0"]), task["condition"], task["budget_ms"],
                                     immediate=kind != "measured")
            episode.update(task)
            episode["config"] = config
            archive.write(json.dumps(episode, allow_nan=False, separators=(",", ":"))+"\n")
            archives[-1]["episodes"] += 1
            if (index+1) % 8 == 0 or index+1 == len(tasks):
                loads.append({"episodes":index+1, "load":os.getloadavg()})
                print(f"{kind}: {index+1}/{len(tasks)}", flush=True)
    finally:
        if archive is not None:
            archive.close()
            archives[-1]["sha256"] = digest(out/archives[-1]["file"])
        manifest = {"kind":kind, "episodes":sum(a["episodes"] for a in archives), "expected_episodes":len(tasks),
                    "archives":archives, "sources":frozen_sources, "sources_unchanged":sources() == frozen_sources,
                    "inputs_sha256":input_sha, "inputs_unchanged":digest(frozen_inputs) == input_sha,
                    "frozen_inputs":inputs, "config":config, "config_sha256":config_sha,
                    "config_unchanged":digest(config_path) == config_sha, "modes":list(modes), "start_ids":start_ids,
                    "complete_development_starts":kind == "development" and len({t['case_id'] for t in tasks}) == 16,
                    "factory":factory_spec, "selection_sha256":selection_sha, "setup":setup,
                    "dependencies":dependencies, "dependency_manifest_sha256":dependency_sha,
                    "dependencies_unchanged":digest(dependency_path) == dependency_sha,
                    "hop_revision":physical.HOP_COMMIT, "plant_sha256":physical.SYSTEMS_SHA256,
                    "timing_start":before, "timing_end":prior.timing_probe(), "load_samples":loads,
                    "python":platform.python_version(), "platform":platform.platform(),
                    "threads":{k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
                    "queue_validation":"Common compiled NativeFlight; independent Python validator used only in replay",
                    "same_input_claim":"Closed-loop arrays may differ across realized delays; separate outer-trace audit required",
                    "request_timing":"Wall and thread CPU clocks plus per-thread RUSAGE_THREAD context-switch deltas; probes inside wall timer; absent thread usage is None, never process-wide fallback"}
        (out/"manifest.json").write_text(json.dumps(safe_json(manifest), indent=2, allow_nan=False)+"\n")
    if not all(manifest[key] for key in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise RuntimeError("Numerical source, inputs or configuration changed during the campaign")
    return manifest


def verify(hop, data, out):
    """Independent plant/event replay; no numerical solver invocation."""
    data, out = Path(data), Path(out)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["sources"] != sources() or not all(manifest[k] for k in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Source freeze mismatch")
    for shard in manifest["archives"]:
        if digest(data/shard["file"]) != shard["sha256"]:
            raise ValueError("Archive hash mismatch")
    design.validate_frozen(manifest["frozen_inputs"])
    f = physical.plant(Path(hop))
    phases = ("primary",) if manifest["kind"] == "immediate" else design.PHASES
    ordered_tasks = [t for phase in phases for t in design.schedule(manifest["frozen_inputs"], manifest["kind"],
                                                                  manifest["modes"], phase, manifest["start_ids"])]
    count = requests = 0
    peak = 0.
    identities = set()
    for episode_index, episode in enumerate(load_episodes(data)):
        identity = tuple(episode[k] for k in ("phase", "case_id", "mode", "horizon", "budget_ms"))
        if identity in identities:
            raise AssertionError("Duplicate episode")
        identities.add(identity)
        assert episode["immediate"] == (manifest["kind"] != "measured")
        for key, value in ordered_tasks[episode_index].items():
            assert episode[key] == value, f"Frozen task metadata changed: {key}"
        assert episode["config"] == manifest["config"]
        trace = episode["states"]
        x = np.array(episode["x0"])
        np.testing.assert_array_equal(trace[0], x)
        gust = np.asarray(manifest["frozen_inputs"]["physical_task"]["disturbances"][episode["condition"]])
        queue, source, free = [], 0, 0
        last_submit = None
        installs = []
        running_cost = 0.
        failure = None
        processed_ticks = 0
        previous_valid = False
        for plan_index, record in enumerate(episode["plans"]):
            assert record["cycle"] == plan_index
            release = record["cycle"]*design.PERIOD
            assert record["release_tick"] == release
            when = release*design.TICK_NS
            np.testing.assert_allclose(record["state"], x, rtol=0, atol=2e-10)
            busy = not episode["immediate"] and free > when
            delivery = record["delivery_status"]
            if busy:
                assert delivery == "busy"
                install = None
            else:
                assert delivery != "busy"
                elapsed = 0 if last_submit is None else (release-last_submit)//design.SLOT
                assert record["elapsed_stages"] == elapsed
                last_submit = release
                free = when if episode["immediate"] else when+record["wall_ns"]
                requests += 1
                assert timing_valid(record), "Missing/invalid complete request timing diagnostics"
                assert record["wall_minus_thread_cpu_ns"] == record["wall_ns"]-record["thread_cpu_ns"]
                valid = "error" not in record
                assert record["raw_queue_available"] == ("raw_queue" in record)
                if "raw_queue" in record:
                    raw = np.asarray(record["raw_queue"], dtype=float)
                    nonfinite = int(np.count_nonzero(~np.isfinite(raw)))
                    assert record["raw_queue_nonfinite_samples"] == nonfinite
                    if raw.size and not nonfinite:
                        excursion = float(max(0., np.max(-raw), np.max(raw-backend.MAX_MOTOR)))
                        assert record["raw_box_violation"] == excursion
                        assert record["raw_violating_motor_samples"] == int(np.count_nonzero((raw < 0.) | (raw > backend.MAX_MOTOR)))
                        assert record["material_raw_violating_motor_samples"] == int(np.count_nonzero((raw < -1e-6) | (raw > backend.MAX_MOTOR+1e-6)))
                    else:
                        assert all(record[name] is None for name in ("raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"))
                else:
                    assert record["raw_queue_nonfinite_samples"] is None
                if "episode_warm_started" in record:
                    assert record["episode_warm_started"] == previous_valid
                elif episode["mode"].startswith("fixed_"):
                    assert record["warm_started"] == previous_valid
                previous_valid = valid
                ontime = valid and (episode["immediate"] or record["wall_ns"] <= episode["budget_ms"]*1e6)
                expected = "error" if not valid else "on_time" if ontime else "late"
                assert delivery == expected
                install = (free+design.TICK_NS-1)//design.TICK_NS if ontime else None
                if valid:
                    checked = prior.validate_queue(x, record)
                    for name in ("queue", "raw_queue", "states", "common_rollout_J", "correction",
                                 "raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"):
                        np.testing.assert_allclose(checked[name], record[name], rtol=2e-11, atol=5e-10)
                    for name in ("nominal_domain_error", "predicted_ground", "trajectory_defect"):
                        if checked[name] is None or isinstance(checked[name], bool):
                            assert record[name] == checked[name]
                        else:
                            np.testing.assert_allclose(record[name], checked[name], rtol=2e-11, atol=5e-10)
                    if episode["mode"] in ("full", "paces", "previous_paces"):
                        assert "planner_time_price" in record, "Missing declared planner objective"
                        rho = float(record["planner_time_price"])
                        assert np.isfinite(rho) and rho >= 0.
                        from .controller import PREVIOUS_CONFIG
                        expected_price = PREVIOUS_CONFIG["arrival_price"] if episode["mode"] == "previous_paces" else manifest["config"]["arrival_price"]
                        assert rho == expected_price == 1.
                        np.testing.assert_allclose(
                            record["J"], checked["common_rollout_J"]+(rho-design.PRICE)*record["T"],
                            rtol=2e-11, atol=5e-10)
                    else:
                        assert "planner_time_price" not in record, "Anchor objective was relabelled"
                    if episode["mode"].startswith("fixed_"):
                        assert record["T"] == 30
                    else:
                        from .controller import PREVIOUS_CONFIG as previous_config
                        config = previous_config if episode["mode"] == "previous_paces" else manifest["config"]
                        assert record["T"] in range(config["n_min"], config["n_max"]+1, config["horizon_step"])
                    if episode["mode"] in design.ANCHOR_MODES or episode["mode"] == "fixed_refined" or manifest["config"]["strategy"] == "proposal":
                        assert record["status"] in (0, 2)
                        assert record["iteration_limit"] == (record["status"] == 2)
                        residuals = np.asarray(record["residuals"], dtype=float)
                        converged = bool(record["status"] == 0 and np.isfinite(residuals).all()
                                         and np.max(residuals) <= backend.TOL)
                        assert record["converged"] == converged
                    if not episode["mode"].startswith("fixed_"):
                        assert record["search_trace"], "Missing local-QP/outer trace"
                        # A usable, stalled joint iteration may have status 2
                        # without exhausting the outer-iteration cap.
                        assert record["status"] in (0, 2)
                        if episode["mode"] != "previous_paces" and manifest["config"]["strategy"] == "joint":
                            assert record["iteration_limit"] == (record["outer_iterations"] == manifest["config"]["max_outer"])
                if ontime:
                    assert record["scheduled_install_tick"] == install
            for tick in range(release, release+design.PERIOD):
                if tick == install:
                    queue, source = record["queue"], release
                    installs.append({"tick": tick, "cycle": record["cycle"]})
                slot = (tick-source)//design.SLOT
                motor = queue[slot] if slot < len(queue) else physical.MID
                np.testing.assert_array_equal(episode["motors"][tick], motor)
                running_cost += design.TICK_NS/1e9/backend.DT*stage_cost(x, motor)
                processed_ticks += 1
                nxt = np.asarray(f(x, backend.MIX @ motor))
                nxt[3:6] += design.TICK_NS/1e9*gust[tick]
                expected_state = np.array([np.nan if v is None else v for v in trace[tick+1]])
                np.testing.assert_array_equal(np.isfinite(nxt), np.isfinite(expected_state))
                finite = np.isfinite(nxt) & np.isfinite(expected_state)
                np.testing.assert_allclose(nxt[finite], expected_state[finite], rtol=0, atol=2e-10)
                if finite.any():
                    peak = max(peak, float(np.max(np.abs(nxt[finite]-expected_state[finite]))))
                reason = physical.domain(nxt)
                if reason:
                    failure = {"tick": tick+1, "reason": reason, "state": safe_json(nxt)}
                    break
                x = nxt
            if failure:
                assert plan_index == len(episode["plans"])-1
                break
        assert installs == episode["installed"]
        if failure is None:
            assert episode["exit"] is None
        else:
            assert failure["tick"] == episode["exit"]["tick"] and failure["reason"] == episode["exit"]["reason"]
            # Failed-state coordinates were checked against the archived trace
            # above with the same physical replay tolerance, not dictionary equality.
            assert episode["exit"]["state"] == trace[-1]
        np.testing.assert_allclose(episode["last_valid_state"], x, rtol=0, atol=2e-10)
        ticks = len(episode["motors"])
        assert processed_ticks == ticks == episode["elapsed_ticks"] and len(trace) == ticks+1
        assert len(episode["plans"]) <= design.RELEASES
        if failure is None:
            assert len(episode["plans"]) == design.RELEASES
        cost = running_cost+terminal_cost(x)+design.PRICE*ticks*design.TICK_NS/1e9/backend.DT
        np.testing.assert_allclose(cost, episode["observed_cost"], rtol=2e-13, atol=2e-8)
        np.testing.assert_allclose(running_cost, episode["observed_stage_cost"], rtol=2e-13, atol=2e-8)
        np.testing.assert_allclose(physical.errors(x), episode["endpoint_errors"], rtol=0, atol=2e-10)
        completed = failure is None and ticks == design.TICKS
        captured = bool(completed and np.all(np.asarray(physical.errors(x)) <= design.LIMITS))
        invalid = sum(r["delivery_status"] == "error" for r in episode["plans"])
        applied = int(np.count_nonzero((np.asarray(episode["motors"]) < 0.) |
                                      (np.asarray(episode["motors"]) > backend.MAX_MOTOR)))
        success = captured and not invalid and not applied
        assert episode["success"] == success and episode["completed"] == completed
        assert episode["endpoint_capture"] == captured and episode["invalid_requests"] == invalid
        assert episode["endpoint_errors_censored"] == (not completed)
        assert episode["cost_is_full_duration"] == completed
        assert episode["applied_violating_motor_samples"] == applied
        assert episode["selection_cost"] == (episode["observed_cost"] if completed else None)
        count += 1
    if count != manifest["expected_episodes"] or count != manifest["episodes"]:
        raise ValueError("Incomplete campaign")
    phases = ("primary",) if manifest["kind"] == "immediate" else design.PHASES
    expected = {tuple(t[k] for k in ("phase", "case_id", "mode", "horizon", "budget_ms"))
                for phase in phases for t in design.schedule(manifest["frozen_inputs"], manifest["kind"],
                                                            manifest["modes"], phase, manifest["start_ids"])}
    assert identities == expected
    result = {"verified": True, "episodes": count, "requests": requests, "maximum_state_error": peak,
                  "manifest_sha256": digest(data/"manifest.json")}
    out.mkdir(parents=True, exist_ok=True)
    (out/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result



def development_summary(data, mode="paces"):
    data = Path(data)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["kind"] != "development" or not manifest["complete_development_starts"]:
        raise ValueError("Selection requires complete original development inputs")
    if manifest["sources"] != sources() or not all(manifest[k] for k in ("sources_unchanged", "inputs_unchanged", "config_unchanged", "dependencies_unchanged")):
        raise ValueError("Development numerical source or inputs changed")
    for archive in manifest["archives"]:
        if digest(data/archive["file"]) != archive["sha256"]:
            raise ValueError("Changed development archive")
    audit = json.loads((data/"audit/verification.json").read_text())
    if not audit["verified"] or audit["manifest_sha256"] != digest(data/"manifest.json"):
        raise ValueError("Selection requires independently replayed development data")
    wanted = {c["case_id"] for c in design.cases(manifest["frozen_inputs"], "development")}
    observations = {}
    for episode in load_episodes(data):
        if episode["mode"] != mode:
            continue
        identity = (episode["phase"], episode["case_id"])
        if identity in observations:
            raise ValueError("Duplicate controller development case")
        quality_keys = ("states", "motors", "completed", "success", "exit", "observed_cost", "invalid_requests",
                        "applied_violating_motor_samples")
        quality = {key:episode[key] for key in quality_keys}
        quality["plans"] = [{key:p.get(key) for key in ("T", "queue", "raw_queue", "error")} for p in episode["plans"]]
        fingerprint = hashlib.sha256(json.dumps(quality, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
        observations[identity] = {key:episode[key] for key in quality_keys if key not in ("states", "motors")}
        if any(p.get("wall_ns") is None or not np.isfinite(p["wall_ns"]) or p["wall_ns"] < 0 for p in episode["plans"]):
            raise ValueError("Every zero-delay development request must retain wall time")
        observations[identity].update(quality_sha256=fingerprint,
                                      latencies_ms=[p["wall_ns"]*1e-6 for p in episode["plans"]])
    if set(observations) != {(p, c) for p in design.PHASES for c in wanted}:
        raise ValueError("Selection needs both orders of all 16 controller development cases")
    primary = []
    latency = []
    for case_id in sorted(wanted):
        left, right = observations[("primary", case_id)], observations[("reverse", case_id)]
        # Includes every physical state, applied motor, full returned queue and failure field.
        if left["quality_sha256"] != right["quality_sha256"]:
            raise ValueError(f"Order-dependent zero-delay development output/complete queue: {case_id}")
        primary.append(left)
        latency.extend(left["latencies_ms"]+right["latencies_ms"])
    order_latency = {phase:[value for (p, _), observation in observations.items()
                            if p == phase for value in observation["latencies_ms"]]
                     for phase in design.PHASES}
    if not latency or any(not np.isfinite(value) or value < 0 for value in latency):
        raise ValueError("Every development return needs finite nonnegative wall time")
    latency_summary = {"requests_above_50_ms":sum(value > 50. for value in latency),
                       "requests_above_100_ms":sum(value > 100. for value in latency)}
    for name, percentile in (("p50",50),("p95",95),("p99",99),("max",100)):
        orders = {phase:float(np.percentile(values, percentile)) for phase,values in order_latency.items()}
        latency_summary.update({f"pooled_all_request_{name}_ms":float(np.percentile(latency,percentile)),
                                f"order_{name}_ms":orders, f"worst_order_{name}_ms":max(orders.values())})
    config = manifest["config"]
    if mode.startswith("fixed_"):
        candidate_horizons = 1
    elif mode == "previous_paces":
        from .controller import PREVIOUS_CONFIG
        candidate_horizons = len(range(PREVIOUS_CONFIG["n_min"], PREVIOUS_CONFIG["n_max"]+1,
                                       PREVIOUS_CONFIG["horizon_step"]))
    else:
        candidate_horizons = len(range(config["n_min"], config["n_max"]+1, config["horizon_step"]))
    return {"mode":mode, "config":config, "cases":len(primary), "timing_episodes":len(observations), "submitted_requests":len(latency),
            "strict_successes":sum(e["success"] for e in primary),
            "physical_exits":sum(e["exit"] is not None for e in primary),
            "applied_violation_episodes":sum(e["applied_violating_motor_samples"] > 0 for e in primary),
            "invalid_requests":sum(e["invalid_requests"] for e in primary),
            "full_duration_cost":sum(e["observed_cost"] for e in primary) if all(e["completed"] for e in primary) else None,
            **latency_summary,
            "candidate_horizons":candidate_horizons,
            "order_quality_and_complete_queue_identity":True,
            "data":str(data.resolve()), "manifest_sha256":digest(data/"manifest.json"),
            "inputs_sha256":manifest["inputs_sha256"]}


def registered_configurations():
    """The source-frozen registry, not a list inferred from successful runs."""
    from .controller import DEVELOPMENT_CONFIGS, configuration
    configs = [configuration(config) for config in DEVELOPMENT_CONFIGS]
    keys = [json.dumps(config, sort_keys=True) for config in configs]
    if not configs or len(set(keys)) != len(keys):
        raise ValueError("Development registry is empty or duplicated")
    return configs


def rank_development(rows):
    """Preserve quality/cost, then deadline exceedances and ordered tail ties."""
    configs = registered_configurations()
    expected = {json.dumps(config, sort_keys=True) for config in configs}
    if len(rows) != len(configs) or {json.dumps(row["config"], sort_keys=True) for row in rows} != expected:
        raise ValueError("Expected every source-registered development configuration")
    def quality(row):
        return (-row["strict_successes"], row["physical_exits"], row["applied_violation_episodes"], row["invalid_requests"])
    best_quality = min(map(quality, rows))
    quality_pool = [row for row in rows if quality(row) == best_quality
                    and row["full_duration_cost"] is not None and np.isfinite(row["full_duration_cost"])]
    if not quality_pool:
        raise ValueError("No finite full-duration cost in the best-quality development group")
    best_cost = min(row["full_duration_cost"] for row in quality_pool)
    eligible = [row for row in quality_pool if row["full_duration_cost"] <= 1.0001 * best_cost]
    best_exceedances = min(row["requests_above_50_ms"] for row in eligible)
    deadline_pool = [row for row in eligible if row["requests_above_50_ms"] == best_exceedances]
    ties = deadline_pool
    for statistic in ("worst_order_p95_ms", "worst_order_p99_ms", "worst_order_max_ms"):
        best = min(row[statistic] for row in ties)
        ties = [row for row in ties if row[statistic] <= best+1e-6*max(1., abs(best))]
        if statistic == "worst_order_p95_ms":
            stable = list(ties)
    winner = min(ties, key=lambda row: configs.index(row["config"]))
    for row in rows:
        row["best_lexicographic_quality"] = quality(row) == best_quality
        row["within_point_zero_one_percent_cost_gate"] = row in eligible
        row["fewest_50_ms_exceedances_within_cost_gate"] = row in deadline_pool
        row["best_worst_order_latency_within_tolerance"] = row in stable
        row["selected"] = row is winner
        row["dominated_in_cost_p95_within_quality"] = any(
            other is not row and quality(other) == quality(row)
            and other["full_duration_cost"] is not None and row["full_duration_cost"] is not None
            and other["full_duration_cost"] <= row["full_duration_cost"]
            and other["pooled_all_request_p95_ms"] <= row["pooled_all_request_p95_ms"]
            and (other["full_duration_cost"] < row["full_duration_cost"]
                 or other["pooled_all_request_p95_ms"] < row["pooled_all_request_p95_ms"])
            for other in rows)
    return winner["config"], rows


def competitive_anchors(config, anchors):
    """Use the fixed-N anchor with the selected pointer/output representations."""
    fixed_mode = f"fixed_{config['pointer_mode']}_{config['output_mode']}"
    selected = [row for row in anchors if row["mode"] in (fixed_mode, "previous_paces")]
    if {row["mode"] for row in selected} != {fixed_mode, "previous_paces"} or len(selected) != 2:
        raise ValueError("Missing matching fixed-refinement or preceding PACES anchor")
    return selected


def competitive_checks(selected, anchors):
    checks = []
    for anchor in anchors:
        safety = (selected["strict_successes"] >= anchor["strict_successes"] and
                  all(selected[key] <= anchor[key] for key in
                      ("physical_exits", "applied_violation_episodes", "invalid_requests")))
        costs = selected["full_duration_cost"], anchor["full_duration_cost"]
        finite_cost = all(value is not None and np.isfinite(value) for value in costs)
        no_cost_increase = bool(finite_cost and costs[0] <= costs[1] + 1e-12 * max(1., abs(costs[1])))
        no_latency_increase = selected["worst_order_p95_ms"] <= anchor["worst_order_p95_ms"]
        no_pooled_increase = selected["pooled_all_request_p95_ms"] <= anchor["pooled_all_request_p95_ms"]
        checks.append({"anchor": anchor["mode"], "quality_no_worse": safety,
                       "executed_cost_no_worse": no_cost_increase,
                       "pooled_p95_no_worse": no_pooled_increase,
                       "worst_order_p95_no_worse":no_latency_increase,
                       "worst_order_p95_change_percent":100.*(selected["worst_order_p95_ms"]/anchor["worst_order_p95_ms"]-1.),
                       "requests_above_50_ms_no_worse":selected["requests_above_50_ms"] <= anchor["requests_above_50_ms"],
                       "requests_above_50_ms_change":selected["requests_above_50_ms"]-anchor["requests_above_50_ms"],
                       "requests_above_100_ms_change":selected["requests_above_100_ms"]-anchor["requests_above_100_ms"],
                       "worst_order_p99_change_ms":selected["worst_order_p99_ms"]-anchor["worst_order_p99_ms"],
                       "worst_order_max_change_ms":selected["worst_order_max_ms"]-anchor["worst_order_max_ms"],
                       "joint_gate_scope":"Quality, executed cost and worst-order P95; deadline exceedances, P99 and maximum additionally reported",
                       "joint_gate_passed": safety and no_cost_increase and no_latency_increase,
                       "executed_cost_change_percent": 100. * (costs[0] / costs[1] - 1.)
                           if finite_cost and costs[1] else None,
                       "pooled_p95_change_percent": 100. * (selected["pooled_all_request_p95_ms"] /
                                                               anchor["pooled_all_request_p95_ms"] - 1.),
                       "selection_role": "Reported independently; anchors cannot be selected as the new method"})
    return checks


def select(development_paths, out, anchor_path):
    out = Path(out)
    if out.exists():
        raise FileExistsError(out)
    rows = [development_summary(path) for path in development_paths]
    anchors = [development_summary(anchor_path, mode) for mode in design.ANCHOR_MODES]
    if len({row["inputs_sha256"] for row in rows + anchors}) != 1:
        raise ValueError("Development configurations or anchors use different frozen inputs")
    selected, frontier = rank_development(rows)
    evidence = [{"data":os.path.relpath(row["data"], out.parent.resolve()), "manifest_sha256":row["manifest_sha256"]}
                for row in frontier]
    anchor_evidence = {"data":os.path.relpath(Path(anchor_path).resolve(), out.parent.resolve()),
                       "manifest_sha256":digest(Path(anchor_path)/"manifest.json")}
    winner = next(row for row in frontier if row["selected"])
    result = {"config":selected, "sources":sources(), "inputs_sha256":rows[0]["inputs_sha256"],
              "development":evidence, "anchor_evidence":anchor_evidence,
              "frontier":frontier, "anchors":anchors,
              "competitive_checks":competitive_checks(winner, competitive_anchors(selected, anchors)),
              "selection_rule":"Most strict successes; fewest physical exits, applied-violation episodes, invalid requests; retain cost <=1.0001 best full-duration cost; fewest all-request wall-time exceedances above 50 ms across both orders; lowest worst-order all-request P95, then worst-order P99 and maximum only for relative 1e-6 ties, then frozen registry order",
              "quality_population":"16 development case-condition pairs per controller; primary/reverse complete-queue and physical-output identity checked",
              "timing_population":"Both zero-delivery-delay orders; all submitted requests included",
              "anchor_role":"All four pointer/output fixed-N exact SQP anchors are archived; competitive checks use the selected matching pair and frozen preceding rho=1/lazy/forward/prepared PACES. Anchors are not selectable candidates.",
              "previous_study_distinction":"The preceding 24 starts are retained rather than fresh validation; no retained outcome enters selection"}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(safe_json(result), indent=2, allow_nan=False)+"\n")
    return result


def verify_campaign(hop, data, out):
    """Replay every selected-development and retest archive, without solvers."""
    data, out = Path(data), Path(out)
    if out.exists():
        raise FileExistsError(out)
    selection_path = data / "selection.json"
    selection = json.loads(selection_path.read_text())
    entries = [(f"development_{index:02d}", data/item["data"])
               for index, item in enumerate(selection["development"])]
    entries.append(("anchors", data/selection["anchor_evidence"]["data"]))
    entries.extend((kind, data/kind) for kind in ("immediate", "measured"))
    if len({path.resolve() for _, path in entries}) != len(entries):
        raise ValueError("Duplicate evidence path in campaign")
    results = {name: verify(hop, path, out/name) for name, path in entries}
    selection_sha = check_selection(selection_path, selection["config"], HERE/"inputs.json")
    result = {"verified": all(row["verified"] for row in results.values()),
              "campaigns": results, "selection_sha256": selection_sha,
              "episodes": sum(row["episodes"] for row in results.values()),
              "requests": sum(row["requests"] for row in results.values()),
              "scope": "All archived development, anchors and closed-loop replay; run separate same-input audit verification"}
    out.mkdir(parents=True, exist_ok=True)
    (out/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "verify-campaign", "select"))
    parser.add_argument("--kind", choices=("development", "immediate", "measured"))
    parser.add_argument("--hop", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--development", type=Path, nargs="+")
    parser.add_argument("--anchors", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--inputs", type=Path, default=HERE/"inputs.json")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--selection", type=Path)
    parser.add_argument("--modes", nargs="+", choices=design.REGISTERED_MODES, default=list(design.MODES))
    parser.add_argument("--start-ids", nargs="+")
    parser.add_argument("--factory", choices=(FACTORY,), default=FACTORY)
    args = parser.parse_args()
    if args.action == "measure":
        if any(value is None for value in (args.kind, args.generated, args.config, args.hop)):
            parser.error("measure requires --kind --generated --config --hop")
        result = measure(args.hop, args.out, args.generated, args.kind, args.inputs, args.config,
                         args.modes, args.selection, args.start_ids, args.factory)
    elif args.action in ("verify", "verify-campaign"):
        if args.data is None or args.hop is None:
            parser.error(args.action+" requires --data --hop")
        verifier = verify_campaign if args.action == "verify-campaign" else verify
        result = verifier(args.hop, args.data, args.out)
    else:
        if args.development is None or args.anchors is None:
            parser.error("select requires --development for every registered configuration and --anchors")
        result = select(args.development, args.out, args.anchors)
    print(json.dumps(safe_json(result), indent=2))


if __name__ == "__main__":
    main()
