"""Execution-tail retest; preceding numerical archives stay immutable."""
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
from experiments.runtime_tail import run as preceding

from . import design

HERE = Path(__file__).resolve().parent
SHARD_SIZE = 8
FACTORY = "experiments.execution_tail.controller:make_controller"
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
    """Path-independent recursive comparison, including all grouped first tails."""
    def same(left,right):
        if isinstance(left,dict) and isinstance(right,dict):
            return left.keys()==right.keys() and all(same(left[k],right[k]) for k in left)
        if isinstance(left,list) and isinstance(right,list):
            return len(left)==len(right) and all(same(a,b) for a,b in zip(left,right,strict=True))
        if isinstance(left,float) and isinstance(right,(float,int)):
            return bool(np.isclose(left,right,rtol=1e-12,atol=1e-12))
        return left==right
    return same([{k:v for k,v in row.items() if k!='data'} for row in saved],
                [{k:v for k,v in row.items() if k!='data'} for row in fresh])


def check_selection(path, config, frozen_inputs):
    """Recompute selection solely from its one complete interleaved development run."""
    path=Path(path)
    selection=json.loads(path.read_text())
    if selection["config"]!=config or selection["sources"]!=sources():
        raise ValueError("Selected numerical configuration/source changed")
    if selection["inputs_sha256"]!=digest(frozen_inputs):
        raise ValueError("Selection refers to another frozen input artifact")
    if not selection.get("selection_rule") or len(selection.get("development",[]))!=1:
        raise ValueError("Selection requires one complete interleaved development artifact")
    item=selection["development"][0]
    data=(path.parent/item["data"]).resolve()
    if digest(data/"manifest.json")!=item["manifest_sha256"]:
        raise ValueError("Development manifest changed")
    summaries=campaign_summaries(data,"development")
    rows=[summaries[mode] for mode in design.CANDIDATE_MODES]
    expected,rows=rank_development(rows)
    if expected!=config or not _matching_rows(selection["frontier"],rows):
        raise ValueError("Selected configuration/frontier differs from the frozen rule")
    anchors=[summaries[mode] for mode in design.ANCHOR_MODES]
    if not _matching_rows(selection["anchors"],anchors):
        raise ValueError("Independent interleaved anchor evidence changed")
    winner=next(row for row in rows if row["selected"])
    if competitive_checks(winner,anchors)!=selection["competitive_checks"]:
        raise ValueError("Independent anchor competitiveness checks changed")
    if any(row["inputs_sha256"]!=selection["inputs_sha256"] for row in rows+anchors):
        raise ValueError("Development uses different frozen inputs")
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
    if kind == "development" and tuple(modes) != design.DEVELOPMENT_MODES:
        raise ValueError("Development requires all six candidates and both interleaved anchors")
    if kind != "development" and tuple(modes) != design.MODES:
        raise ValueError("Formal validation requires all four registered arms")
    selection_sha = None
    if kind != "development":
        if selection is None:
            raise ValueError("Confirmation and validation require a frozen development-selection artifact")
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
    mode_configs = {mode:mode_configuration(mode,config) for mode in modes}
    # No compilation or dimension-dependent preparation interleaves with episodes.
    for mode in modes:
        began = perf_counter_ns()
        controllers[mode] = create(mode, mode_configs[mode], Path(generated))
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
                                     immediate=kind == "immediate")
            episode.update(task)
            episode["config"] = mode_configs[task["mode"]]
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
                    "frozen_inputs":inputs, "config":config, "mode_configs":mode_configs, "config_sha256":config_sha,
                    "config_unchanged":digest(config_path) == config_sha, "modes":list(modes), "start_ids":start_ids,
                    "complete_development_starts":kind in ("development", "confirmation") and len({t['case_id'] for t in tasks}) == 16,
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
        assert episode["immediate"] == (manifest["kind"] == "immediate")
        for key, value in ordered_tasks[episode_index].items():
            assert episode[key] == value, f"Frozen task metadata changed: {key}"
        assert episode["config"] == manifest["mode_configs"][episode["mode"]]
        assert episode["config"] == mode_configuration(episode["mode"],manifest["config"])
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
                    if not episode["mode"].startswith("fixed_"):
                        assert "planner_time_price" in record, "Missing declared planner objective"
                        rho = float(record["planner_time_price"])
                        assert np.isfinite(rho) and rho >= 0.
                        from .controller import PREVIOUS_CONFIG
                        expected_price = PREVIOUS_CONFIG["arrival_price"] if episode["mode"] == "previous_paces" else episode["config"]["arrival_price"]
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
                        config = previous_config if episode["mode"] == "previous_paces" else episode["config"]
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



def mode_configuration(mode,base):
    if mode in design.CANDIDATE_MODES:
        return registered_configurations()[design.CANDIDATE_MODES.index(mode)]
    if mode=="previous_paces":
        from .controller import PREVIOUS_CONFIG
        return dict(PREVIOUS_CONFIG)
    from .controller import configuration
    return configuration(base)


def timing_statistics(values,prefix=""):
    if not values or any(not np.isfinite(value) or value<0 for value in values):
        raise ValueError("Every submitted request needs finite nonnegative wall time")
    return {prefix+name+"_ms":float(np.percentile(values,q))
            for name,q in (("p50",50),("p95",95),("p99",99),("max",100))}


def group_summary(observations):
    latency=[v for row in observations for v in row["latencies_ms"]]
    first=[row["first"]["wall_ns"]*1e-6 for row in observations]
    installed=[row["first"]["actual_install_tick"]-row["first"]["release_tick"]
               for row in observations if row["first"].get("actual_install_tick") is not None]
    scheduled=[row["first"]["scheduled_install_tick"]-row["first"]["release_tick"]
               for row in observations if row["first"].get("scheduled_install_tick") is not None]
    return {"episodes":len(observations),"submitted_requests":len(latency),
            "strict_successes":sum(row["success"] for row in observations),
            "physical_exits":sum(row["exit"] is not None for row in observations),
            "applied_violation_episodes":sum(row["applied_violating_motor_samples"]>0 for row in observations),
            "invalid_requests":sum(row["invalid_requests"] for row in observations),
            "full_duration_cost":sum(row["observed_cost"] for row in observations)
                if all(row["completed"] for row in observations) else None,
            "requests_above_50_ms":sum(v>50 for v in latency),
            "requests_above_100_ms":sum(v>100 for v in latency),
            "first_requests":len(first),"first_requests_above_5_ms":sum(v>5 for v in first),
            "first_valid_requests":sum("error" not in row["first"] for row in observations),
            "first_on_time_requests":sum(row["first"]["delivery_status"]=="on_time" for row in observations),
            "first_installed_requests":len(installed),
            "first_install_delay_ticks":{str(tick):installed.count(tick) for tick in sorted(set(installed))},
            "first_scheduled_install_delay_ticks":{str(tick):scheduled.count(tick) for tick in sorted(set(scheduled))},
            **timing_statistics(latency),**timing_statistics(first,"first_")}


def campaign_summaries(data,kind="development"):
    """All order/budget groups, actual-delay costs; no cross-order state identity."""
    data=Path(data)
    manifest=json.loads((data/"manifest.json").read_text())
    expected_modes=design.DEVELOPMENT_MODES if kind=="development" else design.MODES
    if kind not in ("development","confirmation") or manifest["kind"]!=kind:
        raise ValueError("Wrong development/confirmation evidence kind")
    if tuple(manifest["modes"])!=expected_modes or not manifest["complete_development_starts"]:
        raise ValueError("Require every registered arm and original development start")
    if manifest["sources"]!=sources() or not all(manifest[k] for k in
            ("sources_unchanged","inputs_unchanged","config_unchanged","dependencies_unchanged")):
        raise ValueError("Development numerical source or inputs changed")
    for archive in manifest["archives"]:
        if digest(data/archive["file"])!=archive["sha256"]:
            raise ValueError("Changed development/confirmation archive")
    proof=json.loads((data/"audit/verification.json").read_text())
    if not proof["verified"] or proof["manifest_sha256"]!=digest(data/"manifest.json"):
        raise ValueError("Selection/confirmation requires independently replayed data")
    wanted={case["case_id"] for case in design.cases(manifest["frozen_inputs"],"development")}
    observations={mode:{} for mode in expected_modes}
    for episode in load_episodes(data):
        if episode["immediate"]:
            raise ValueError("Development/confirmation must include actual planning delay")
        mode=episode["mode"]
        if mode not in observations:
            raise ValueError("Unexpected controller in development evidence")
        identity=(episode["phase"],episode["budget_ms"],episode["case_id"])
        if identity in observations[mode]:
            raise ValueError("Duplicate controller development case")
        submitted=[plan for plan in episode["plans"] if plan["delivery_status"]!="busy"]
        first=episode["plans"][0] if episode["plans"] else {}
        if first.get("cycle")!=0 or first.get("release_tick")!=0 or first.get("wall_ns") is None:
            raise ValueError("Never replace a missing initial request by a later release")
        if any(plan.get("wall_ns") is None or not np.isfinite(plan["wall_ns"]) or plan["wall_ns"]<0 for plan in submitted):
            raise ValueError("Every submitted development request must retain wall time")
        actual_first=[event["tick"] for event in episode["installed"] if event["cycle"]==0]
        if len(actual_first)>1:
            raise ValueError("First queue was installed twice")
        keys=("success","completed","exit","applied_violating_motor_samples","invalid_requests","observed_cost")
        observations[mode][identity]={key:episode[key] for key in keys}|{
            "first":{key:first[key] for key in ("wall_ns","cycle","release_tick","scheduled_install_tick","delivery_status","error") if key in first}|{"actual_install_tick":actual_first[0] if actual_first else None},
            "latencies_ms":[plan["wall_ns"]*1e-6 for plan in submitted]}
    expected={(phase,budget,case) for phase in design.PHASES for budget in design.BUDGETS for case in wanted}
    summaries={}
    for mode,records in observations.items():
        if set(records)!=expected:
            raise ValueError("Need both budgets/orders of all 16 development case-condition pairs")
        groups=[{"phase":phase,"budget_ms":budget,**group_summary([row for (p,b,_),row in records.items() if (p,b)==(phase,budget)])}
                for phase in design.PHASES for budget in design.BUDGETS]
        pooled=group_summary(list(records.values()))
        config=mode_configuration(mode,manifest["config"])
        summaries[mode]={"mode":mode,"config":config,"cases":len(wanted),"timing_episodes":len(records),
                         **pooled,"groups":groups,
                         "pooled_all_request_p95_ms":pooled["p95_ms"],
                         "worst_group_first_above_5_ms":max(row["first_requests_above_5_ms"] for row in groups),
                         "worst_first_p95_ms":max(row["first_p95_ms"] for row in groups),
                         **{f"worst_order_{name}_ms":max(row[f"{name}_ms"] for row in groups) for name in ("p50","p95","p99","max")},
                         "candidate_horizons":1 if mode.startswith("fixed_") else 7,
                         "data":str(data.resolve()),"manifest_sha256":digest(data/"manifest.json"),
                         "inputs_sha256":manifest["inputs_sha256"],
                         "quality_scope":"All actual-delay episodes; cross-order physical identity is not required"}
    return summaries


def development_summary(data,mode="candidate_00"):
    return campaign_summaries(data,"development")[mode]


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
    best_exceedances = min(row["worst_group_first_above_5_ms"] for row in eligible)
    deadline_pool = [row for row in eligible if row["worst_group_first_above_5_ms"] == best_exceedances]
    ties = deadline_pool
    for statistic in ("worst_first_p95_ms", "worst_order_p95_ms", "worst_order_p99_ms", "worst_order_max_ms"):
        best = min(row[statistic] for row in ties)
        ties = [row for row in ties if row[statistic] <= best+1e-6*max(1., abs(best))]
        if statistic == "worst_first_p95_ms":
            first_stable = list(ties)
        if statistic == "worst_order_p95_ms":
            stable = list(ties)
    winner = min(ties, key=lambda row: configs.index(row["config"]))
    for row in rows:
        row["best_lexicographic_quality"] = quality(row) == best_quality
        row["within_point_zero_one_percent_cost_gate"] = row in eligible
        row["fewest_worst_group_first_5_ms_exceedances_within_cost_gate"] = row in deadline_pool
        row["best_worst_first_latency_within_tolerance"] = row in first_stable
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


def competitive_anchors(config,anchors):
    if {row["mode"] for row in anchors}!=set(design.ANCHOR_MODES) or len(anchors)!=2:
        raise ValueError("Missing matching fixed-refinement or preceding PACES anchor")
    return anchors


def competitive_checks(selected,anchors):
    """Report all four actual-delay groups; a failed check never selects an anchor."""
    checks=[]
    for anchor in anchors:
        groups=[]
        for new in selected["groups"]:
            peers=[row for row in anchor["groups"] if (row["phase"],row["budget_ms"])==(new["phase"],new["budget_ms"])]
            if len(peers)!=1:
                raise ValueError("Anchor group census differs")
            old=peers[0]
            quality=(new["strict_successes"]>=old["strict_successes"] and all(new[k]<=old[k] for k in
                     ("physical_exits","applied_violation_episodes","invalid_requests")))
            costs=new["full_duration_cost"],old["full_duration_cost"]
            cost_valid=all(v is not None and np.isfinite(v) for v in costs)
            passed={"quality_safety_no_worse":quality,
                    "executed_cost_within_point_zero_one_percent":bool(cost_valid and costs[0]<=1.0001*costs[1]),
                    "first_above_5_ms_no_more":new["first_requests_above_5_ms"]<=old["first_requests_above_5_ms"],
                    "first_p95_no_worse":new["first_p95_ms"]<=old["first_p95_ms"]+1e-6,
                    "overall_p95_no_worse":new["p95_ms"]<=old["p95_ms"]+1e-6}
            groups.append({"phase":new["phase"],"budget_ms":new["budget_ms"],"new":new,"anchor":old,
                           "checks":passed,"joint_gate_passed":all(passed.values())})
        checks.append({"anchor":anchor["mode"],"groups":groups,
                       "joint_gate_passed":len(groups)==4 and all(row["joint_gate_passed"] for row in groups),
                       "scope":"Every order/budget must preserve quality, cost within 0.01%, first >5ms count, first P95 and overall P95; 1e-6 ms timing tie",
                       "selection_role":"Independent report only; failed confirmation never changes the frozen winner or suppresses retained results"})
    return checks


def select(development_path,out):
    out=Path(out)
    if out.exists():
        raise FileExistsError(out)
    summaries=campaign_summaries(development_path,"development")
    rows=[summaries[mode] for mode in design.CANDIDATE_MODES]
    selected,frontier=rank_development(rows)
    anchors=[summaries[mode] for mode in design.ANCHOR_MODES]
    winner=next(row for row in frontier if row["selected"])
    data=Path(development_path).resolve()
    result={"config":selected,"sources":sources(),"inputs_sha256":winner["inputs_sha256"],
            "development":[{"data":os.path.relpath(data,out.parent.resolve()),"manifest_sha256":digest(data/"manifest.json")}],
            "frontier":frontier,"anchors":anchors,"competitive_checks":competitive_checks(winner,anchors),
            "selection_rule":"Lexicographic success/safety; actual four-second cost <=best*1.0001; fewest worst-order/budget first requests >5ms; lowest worst first P95, then worst overall P95, P99 and maximum using relative 1e-6 numeric ties, then registry order",
            "quality_population":"64 actual-delay episodes per arm: 8 original starts x2 conditions x2 budgets x2 orders",
            "timing_population":"Every submitted request; first request means cycle0, never a later successful return",
            "confirmation_role":"Independent after selection, never used to select or replace the winner",
            "anchor_role":"Fixed and preceding PACES share the interleaved development schedule; neither is selectable",
            "previous_study_distinction":"Retained and archived outcomes never select configurations"}
    out.parent.mkdir(parents=True,exist_ok=True)
    out.write_text(json.dumps(safe_json(result),indent=2,allow_nan=False)+"\n")
    return result


def confirmation_summary(data,selection_path,out=None):
    selection_path=Path(selection_path)
    selection=json.loads(selection_path.read_text())
    selection_sha=check_selection(selection_path,selection["config"],HERE/"inputs.json")
    summaries=campaign_summaries(data,"confirmation")
    manifest=json.loads((Path(data)/"manifest.json").read_text())
    if manifest["config"]!=selection["config"] or manifest["selection_sha256"]!=selection_sha:
        raise ValueError("Confirmation does not use the frozen selected configuration")
    checks=competitive_checks(summaries["paces"],[summaries[mode] for mode in design.ANCHOR_MODES])
    result={"selection_sha256":selection_sha,"manifest_sha256":digest(Path(data)/"manifest.json"),
            "sources":sources(),"config":selection["config"],"arms":summaries,"competitive_checks":checks,
            "confirmation_passed":all(row["joint_gate_passed"] for row in checks),
            "selection_changed":False,"role":"Independent confirmation; failure remains visible and does not change selection or omit the retained-case retest"}
    if out is not None:
        out=Path(out)
        if out.exists():
            raise FileExistsError(out)
        out.parent.mkdir(parents=True,exist_ok=True)
        out.write_text(json.dumps(safe_json(result),indent=2,allow_nan=False)+"\n")
    return result


def verify_campaign(hop,data,out):
    data,out=Path(data),Path(out)
    if out.exists():
        raise FileExistsError(out)
    selection_path=data/"selection.json"
    selection=json.loads(selection_path.read_text())
    if len(selection.get("development",[]))!=1:
        raise ValueError("One interleaved development campaign is required")
    entries=[("development",data/selection["development"][0]["data"])]
    entries.extend((kind,data/kind) for kind in ("confirmation","immediate","measured"))
    if len({path.resolve() for _,path in entries})!=len(entries):
        raise ValueError("Duplicate evidence path in campaign")
    results={name:verify(hop,path,out/name) for name,path in entries}
    selection_sha=check_selection(selection_path,selection["config"],HERE/"inputs.json")
    confirmation=confirmation_summary(data/"confirmation",selection_path)
    saved=json.loads((data/"confirmation/confirmation.json").read_text())
    # Paths may change when the complete archive is moved to another machine.
    fields=("selection_sha256","manifest_sha256","sources","config","competitive_checks", "confirmation_passed","selection_changed","role")
    if (any(saved.get(key)!=confirmation.get(key) for key in fields)
            or not _matching_rows(list(saved.get("arms",{}).values()),list(confirmation.get("arms",{}).values()))):
        raise ValueError("Saved confirmation differs from independent replay")
    result={"verified":all(row["verified"] for row in results.values()),"campaigns":results,
            "selection_sha256":selection_sha,"confirmation_passed":confirmation["confirmation_passed"],
            "episodes":sum(row["episodes"] for row in results.values()),
            "requests":sum(row["requests"] for row in results.values()),
            "scope":"Complete development, independent confirmation and retained replay; competitive failure does not invalidate the faithfully reported archive"}
    out.mkdir(parents=True,exist_ok=True)
    (out/"verification.json").write_text(json.dumps(result,indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "verify", "verify-campaign", "select"))
    parser.add_argument("--kind", choices=("development", "confirmation", "immediate", "measured"))
    parser.add_argument("--hop", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--development", type=Path)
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
        if args.development is None:
            parser.error("select requires the complete interleaved --development campaign")
        result = select(args.development, args.out)
    print(json.dumps(safe_json(result), indent=2))


if __name__ == "__main__":
    main()
