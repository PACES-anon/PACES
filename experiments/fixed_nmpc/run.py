"""Measured-delay fixed-N MPC campaign; design and tuning are frozen separately."""
import argparse
import gzip
import hashlib
import json
import os
import platform
import subprocess
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from experiments.persson_ldl.native import native_info
from experiments.rotor_deadline import api
from experiments.rotor_deadline_feedback import run as old
from experiments.rotor_feedback import run as physical

from . import backend, design

HERE = Path(__file__).resolve().parent
SHARD_SIZE = 16


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sources():
    root = HERE.parents[1]
    paths = [HERE / name for name in ("design.py", "run.py", "backend.py", "bootstrap.py", "protocol.md")]
    paths += [root / "experiments/bounded_quad/bounded_quad.py",
              root / "experiments/rotor_deadline_feedback/cohort.py"]
    return old.sources() | {str(path.relative_to(root)):digest(path) for path in paths}



def timing_probe():
    affinity = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None
    probe = {"host_allocation":"exclusive allocation unverified",
             "load_average":os.getloadavg(), "affinity":affinity, "thread_siblings":{}}
    for cpu in affinity or []:
        file = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
        probe["thread_siblings"][str(cpu)] = file.read_text().strip() if file.exists() else None
    for name, path in (("proc_stat", "/proc/stat"), ("loadavg", "/proc/loadavg")):
        file = Path(path)
        probe[name] = file.read_text().strip() if file.exists() else None
    try:
        snapshot = subprocess.run(["ps", "-eo", "pid,psr,pcpu,comm"], capture_output=True, text=True, timeout=5, check=False)
        probe["process_cpu_snapshot"] = snapshot.stdout if snapshot.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        probe["process_cpu_snapshot"] = None
    return probe


def safe_json(value):
    if isinstance(value, dict):
        return {str(k):safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def validate_queue(state, record):
    """The same one-rollout acceptance path for all four arms, inside timing."""
    result = dict(record)
    horizon = result["T"]
    if not isinstance(horizon, (int, np.integer)) or not 6 <= horizon <= 60:
        raise ValueError("Invalid candidate horizon")
    raw = np.asarray(result.get("raw_queue", result["queue"]), dtype=float)
    if raw.shape != (horizon, 4) or not np.isfinite(raw).all():
        raise ArithmeticError("Invalid full raw motor queue")
    violation = float(max(0., np.max(-raw), np.max(raw-backend.MAX_MOTOR)))
    result["raw_box_violation"] = violation
    if violation > design.MAX_CORRECTION:
        raise ArithmeticError(f"Raw motor excursion {violation} exceeds repair cap")
    queue = np.clip(raw, 0., backend.MAX_MOTOR)
    physical.checked_motors(queue)
    observed = physical.relative(np.asarray(state)) + backend.GOAL
    states = backend.rollout(observed, queue-backend.MID)
    nominal = np.asarray(result.get("nominal_states", states), dtype=float)
    if nominal.shape != states.shape or not np.isfinite(nominal).all():
        raise ArithmeticError("Invalid nominal prediction array")
    # A defect measures the solver/model discrepancy; it is not a rejection rule.
    defect = float(np.max(np.abs(nominal[0]-observed)))
    nominal_domain_error = False
    try:
        for k in range(horizon):
            defect = max(defect, float(np.max(np.abs(
                nominal[k+1] - backend.discrete_step(nominal[k], raw[k]-backend.MID)))))
    except (ArithmeticError, ValueError, FloatingPointError):
        nominal_domain_error = True
        defect = None
    case = backend.case_for(horizon)
    result.update(queue=queue.tolist(), raw_queue=raw.tolist(), states=states.tolist(),
                  nominal_states=nominal.tolist(),
                  common_rollout_J=backend.objective(case, states, queue-backend.MID),
                  correction=float(np.max(np.abs(queue-raw))), raw_box_violation=violation,
                  raw_violating_motor_samples=int(np.count_nonzero((raw < 0.) | (raw > backend.MAX_MOTOR))),
                  material_raw_violating_motor_samples=int(np.count_nonzero((raw < -1e-6) | (raw > backend.MAX_MOTOR+1e-6))),
                  trajectory_defect=defect, nominal_domain_error=nominal_domain_error,
                  predicted_ground=bool(np.any(states[:, 2] < 0.)))
    if not np.isfinite(result["J"]) or not np.isfinite(result["common_rollout_J"]):
        raise ArithmeticError("Nonfinite predicted cost")
    return result


class Paces:
    def __init__(self):
        self.template = old.prototype()
        self.prepared, details = api.prepare([self.template], modes=("fast",))
        self.metadata = {"predictor": "hover linearization", "horizon": "6:60", "setup": details}

    def reset(self):
        pass

    def invalidate(self):
        pass

    def request(self, state, elapsed_stages=4):
        item = replace(self.template, case=replace(self.template.case, x0=physical.relative(state)))
        raw = api.request(item, "fast", self.prepared)
        result = {key:raw[key] for key in ("T", "J", "status", "qps", "failed_candidates",
                                         "certificate_ns", "native_ns", "elapsed_ns")}
        if raw["status"] != 1 or raw["failed_candidates"]:
            return result | {"error": "PACES returned unresolved or invalid candidate(s)"}
        queue = np.asarray(raw["queue"])
        nominal = np.empty((raw["T"]+1, 12))
        nominal[0] = item.case.x0
        for k, force in enumerate(queue):
            nominal[k+1] = item.case.A @ nominal[k] + item.case.B @ (force-backend.MID)
        return result | {"queue": queue.tolist(), "raw_queue": (raw["controls"]+backend.MID).tolist(),
                             "raw_controls": raw["controls"].tolist(), "nominal_states": (nominal+backend.GOAL).tolist(),
                             "converged": True, "iteration_limit": False, "iterations": raw["native_iterations"],
                             "residuals": None, "elapsed_stages": elapsed_stages}


def controller(mode, horizon, generated):
    if mode == "paces":
        return Paces()
    if mode == "fixed_affine":
        return backend.FixedAffine(horizon)
    if mode in ("nmpc_rti", "nmpc_sqp"):
        scheme = "SQP_RTI" if mode == "nmpc_rti" else "SQP"
        return backend.FixedNmpc(horizon, scheme=scheme, directory=Path(generated)/f"{mode}_{horizon}")
    raise ValueError(mode)


def timed_request(ctl, state, elapsed_stages):
    began = perf_counter_ns()
    result = {}
    try:
        observed = np.array(state, dtype=float, copy=True)
        result = ctl.request(observed, elapsed_stages=elapsed_stages)
        if "wall_ns" in result:
            result["backend_wall_ns"] = result.pop("wall_ns")
        if "error" not in result:
            result = validate_queue(observed, result)
        if "error" in result:
            ctl.invalidate()
    except (ArithmeticError, RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        ctl.invalidate()
        result["error"] = f"{type(exc).__name__}: {exc}"
        if "raw_queue" in result:
            raw = np.asarray(result["raw_queue"], dtype=float)
            if raw.size and np.isfinite(raw).all():
                result["raw_box_violation"] = float(max(0., np.max(-raw), np.max(raw-backend.MAX_MOTOR)))
                result["raw_violating_motor_samples"] = int(np.count_nonzero((raw < 0.) | (raw > backend.MAX_MOTOR)))
                result["material_raw_violating_motor_samples"] = int(np.count_nonzero((raw < -1e-6) | (raw > backend.MAX_MOTOR+1e-6)))
    result["wall_ns"] = perf_counter_ns()-began
    # Conversion outside the delivery timer is archive work, not controller work.
    return safe_json(result)


def stage_cost(state, motor):
    error = physical.relative(np.asarray(state))
    delta = np.asarray(motor)-backend.MID
    return float(.5*(error**2 @ design.Q + delta**2 @ design.R))


def terminal_cost(state):
    error = physical.relative(np.asarray(state))
    return float(.5*(error**2 @ design.QF))


def simulate(f, request, start, condition, budget_ms, immediate=False):
    """Old release/slot semantics with explicit execution and cost trace."""
    x = np.array(start, dtype=float, copy=True)
    gust = design.disturbance(condition)
    active, source, free_ns = [], 0, 0
    last_submit = None
    plans, motors, states, installed = [], [], [x.tolist()], []
    failure = None
    cumulative = 0.
    applied_violations = 0
    for cycle in range(design.RELEASES):
        release = cycle*design.PERIOD
        when = release*design.TICK_NS
        record = {"cycle": cycle, "release_tick": release, "state": x.tolist()}
        install = None
        if not immediate and free_ns > when:
            record["delivery_status"] = "busy"
        else:
            elapsed = 0 if last_submit is None else (release-last_submit)//design.SLOT
            result = request(x.copy(), elapsed)
            last_submit = release
            record.update(result)
            record["elapsed_stages"] = elapsed
            free_ns = when if immediate else when+record["wall_ns"]
            if "error" in record:
                record["delivery_status"] = "error"
            elif not immediate and record["wall_ns"] > budget_ms*1_000_000:
                record["delivery_status"] = "late"
            else:
                record["delivery_status"] = "on_time"
                install = (free_ns+design.TICK_NS-1)//design.TICK_NS
                record["scheduled_install_tick"] = install
        plans.append(record)
        for tick in range(release, release+design.PERIOD):
            if tick == install:
                active, source = record["queue"], release
                installed.append({"tick": tick, "cycle": cycle})
            slot = (tick-source)//design.SLOT
            motor = np.asarray(active[slot] if slot < len(active) else physical.MID, dtype=float)
            applied_violations += int(np.count_nonzero((motor < 0.) | (motor > backend.MAX_MOTOR)))
            cumulative += (design.TICK_NS/1e9/backend.DT)*stage_cost(x, motor)
            motors.append(motor.tolist())
            next_state = np.asarray(f(x, backend.MIX @ motor))
            next_state[3:6] += (design.TICK_NS/1e9)*gust[tick]
            states.append(safe_json(next_state))
            reason = physical.domain(next_state)
            if reason:
                failure = {"tick": tick+1, "reason": reason, "state": safe_json(next_state)}
                break
            x = next_state
        if failure:
            break
    errors = physical.errors(x)
    completed = failure is None and len(motors) == design.TICKS
    captured = bool(completed and np.all(np.asarray(errors) <= design.LIMITS))
    invalid = sum(p["delivery_status"] == "error" for p in plans)
    success = bool(captured and not invalid and not applied_violations)
    time_charge = design.PRICE*len(motors)*design.TICK_NS/1e9/backend.DT
    cost = cumulative+terminal_cost(x)+time_charge
    return {"plans": plans, "states": states, "motors": motors, "installed": installed,
                "last_valid_state": x.tolist(), "exit": failure, "elapsed_ticks": len(motors),
                "endpoint_errors": errors, "endpoint_errors_censored": not completed,
                "completed": completed, "endpoint_capture": captured, "success": success,
                "applied_violating_motor_samples": applied_violations,
                "invalid_requests": invalid, "observed_cost": cost, "observed_stage_cost": cumulative,
                "selection_cost": cost if completed else None,
                "cost_is_full_duration": completed, "immediate": immediate}


def load_episodes(data):
    data = Path(data)
    manifest = json.loads((data/"manifest.json").read_text())
    for shard in manifest["archives"]:
        with gzip.open(data/shard["file"], "rt") as fp:
            for line in fp:
                yield json.loads(line)


def selection_table(episodes):
    episodes = list(episodes)
    rows, chosen = [], {}
    for mode in design.FIXED_ARMS:
        candidates = []
        for horizon in design.HORIZONS:
            group = [r for r in episodes if r["mode"] == mode and r["horizon"] == horizon]
            expected = {c["case_id"] for c in design.cases("development")}
            if len(group) != len(expected) or {r["case_id"] for r in group} != expected:
                raise ValueError(f"Incomplete or duplicate development group {mode}/{horizon}")
            successes = sum(r["success"] for r in group)
            row = {"mode": mode, "horizon": horizon, "episodes": len(group), "successes": successes,
                       "physical_exits": sum(r["exit"] is not None for r in group),
                       "applied_violation_episodes": sum(r["applied_violating_motor_samples"] > 0 for r in group),
                       "invalid_requests": sum(r["invalid_requests"] for r in group),
                       "total_selection_cost": sum(r["observed_cost"] for r in group) if all(r["completed"] for r in group) else None}
            candidates.append(row)
        def priority(row):
            return (-row["successes"], row["physical_exits"], row["applied_violation_episodes"], row["invalid_requests"])
        best_priority = min(map(priority, candidates))
        tied = [r for r in candidates if priority(r) == best_priority]
        finite = [r for r in tied if r["total_selection_cost"] is not None]
        if finite:
            best_cost = min(r["total_selection_cost"] for r in finite)
            tied = [r for r in finite if r["total_selection_cost"] <= best_cost + design.COST_REL_TIE*max(1., abs(best_cost))]
        winner = min(tied, key=lambda r:r["horizon"])
        chosen[mode] = winner["horizon"]
        rows.extend(row | {"selected": row is winner} for row in candidates)
    return chosen, rows



def development_summaries(data):
    keys = ("mode", "horizon", "case_id", "success", "completed", "exit",
            "applied_violating_motor_samples", "invalid_requests", "observed_cost")
    return ({k:r[k] for k in keys} for r in load_episodes(data))

def select(data, out):
    data, out = Path(data), Path(out)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["kind"] != "development":
        raise ValueError("Only development data may select horizons")
    for shard in manifest["archives"]:
        if digest(data/shard["file"]) != shard["sha256"]:
            raise ValueError("Changed development data")
    verification = json.loads((data/"audit/verification.json").read_text())
    if not verification["verified"] or verification["manifest_sha256"] != digest(data/"manifest.json"):
        raise ValueError("Development must pass replay verification before selection")
    selected, rows = selection_table(development_summaries(data))
    artifact = {"selected": selected, "grid": rows, "development_manifest_sha256": digest(data/"manifest.json"),
                    "design_sha256": manifest["design_sha256"], "sources": manifest["sources"],
                    "development_data":os.path.relpath(data.resolve(), out.parent.resolve())}
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(artifact, indent=2, allow_nan=False)+"\n")
    return artifact


def measure(hop, out, generated, kind, frozen_design, selection=None):
    out, frozen_design = Path(out), Path(frozen_design)
    if out.exists():
        raise FileExistsError(out)
    frozen_inputs = json.loads(frozen_design.read_text())
    design.validate_frozen(frozen_inputs)
    selected = None
    selection_sha = None
    if kind != "development":
        if selection is None:
            raise ValueError("Validation requires a development selection artifact")
        selection = Path(selection)
        selected_record = json.loads(selection.read_text())
        if selected_record["design_sha256"] != digest(frozen_design):
            raise ValueError("Selection and validation use different frozen designs")
        if selected_record["sources"] != sources():
            raise ValueError("Numerical source changed since development selection")
        development = (selection.parent/selected_record["development_data"]).resolve()
        if digest(development/"manifest.json") != selected_record["development_manifest_sha256"]:
            raise ValueError("Development manifest provenance changed")
        development_manifest = json.loads((development/"manifest.json").read_text())
        for shard in development_manifest["archives"]:
            if digest(development/shard["file"]) != shard["sha256"]:
                raise ValueError("Development archive changed after selection")
        audit = json.loads((development/"audit/verification.json").read_text())
        if not audit["verified"] or audit["manifest_sha256"] != selected_record["development_manifest_sha256"]:
            raise ValueError("Development replay provenance does not match")
        selected = selected_record["selected"]
        expected_selected, expected_grid = selection_table(development_summaries(development))
        if selected != expected_selected or selected_record["grid"] != expected_grid:
            raise ValueError("Selected horizons do not follow the frozen development rule")
        selection_sha = digest(selection)
    f = physical.plant(Path(hop))
    frozen_sources = sources()
    dependencies = Path(os.environ["FIXED_NMPC_DEPENDENCIES"])
    dependency_manifest = json.loads(dependencies.read_text())
    out.mkdir(parents=True)
    manifests, setups, loads = [], {}, []
    controllers = {}
    phases = design.PHASES if kind == "measured" else ("primary",)
    tasks = [task for phase in phases for task in design.schedule(kind, selected, phase, frozen=frozen_inputs)]
    # Construct and compile every required solver before the first episode.
    for key in dict.fromkeys((task["mode"], task["horizon"]) for task in tasks):
        started = perf_counter_ns()
        controllers[key] = controller(*key, generated)
        setups[str(key)] = {"wall_ns":perf_counter_ns()-started, "metadata":controllers[key].metadata}
    before = timing_probe()
    native = native_info()
    archive = None
    try:
        for index, task in enumerate(tasks):
            key = (task["mode"], task["horizon"])
            ctl = controllers[key]
            ctl.reset()
            if index % SHARD_SIZE == 0:
                if archive is not None:
                    archive.close()
                    manifests[-1]["sha256"] = digest(out/manifests[-1]["file"])
                filename = f"episodes-{index//SHARD_SIZE:03d}.jsonl.gz"
                manifests.append({"file": filename, "episodes": 0})
                archive = gzip.open(out/filename, "xt", compresslevel=6)  # noqa: SIM115 -- rotating shards close in finally
            def request(state, elapsed, active_controller=ctl):
                return timed_request(active_controller, state, elapsed)
            record = simulate(f, request, np.array(task["x0"]), task["condition"], task["budget_ms"],
                              immediate=kind != "measured")
            record.update(task)
            archive.write(json.dumps(record, allow_nan=False, separators=(",", ":"))+"\n")
            manifests[-1]["episodes"] += 1
            if (index+1) % 8 == 0 or index+1 == len(tasks):
                loads.append({"episodes": index+1, "load": os.getloadavg()})
                print(f"{kind}: {index+1}/{len(tasks)}", flush=True)
    finally:
        if archive is not None:
            archive.close()
            manifests[-1]["sha256"] = digest(out/manifests[-1]["file"])
        manifest = {"kind": kind, "episodes": sum(s["episodes"] for s in manifests), "expected_episodes": len(tasks),
                        "archives": manifests, "sources": frozen_sources, "sources_unchanged": sources() == frozen_sources,
                        "design_sha256": digest(frozen_design), "frozen_design": frozen_inputs,
                        "selection_sha256": selection_sha, "selected": selected, "setups": setups,
                        "dependencies": dependency_manifest, "dependency_manifest_sha256": digest(dependencies),
                        "hop_revision": physical.HOP_COMMIT, "plant_sha256": physical.SYSTEMS_SHA256,
                        "load_samples": loads, "timing_start":before, "timing_end":timing_probe(), "native":native,
                        "platform": platform.platform(), "python": platform.python_version(),
                        "cpu_affinity": sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                        "threads": {k:os.environ.get(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}}
        (out/"manifest.json").write_text(json.dumps(safe_json(manifest), indent=2, allow_nan=False)+"\n")
    if not manifest["sources_unchanged"]:
        raise RuntimeError("Source changed during measurement")
    return manifest


def verify(hop, data, out):
    """Independent plant/event replay; no numerical solver invocation."""
    data, out = Path(data), Path(out)
    manifest = json.loads((data/"manifest.json").read_text())
    if manifest["sources"] != sources() or not manifest["sources_unchanged"]:
        raise ValueError("Source freeze mismatch")
    for shard in manifest["archives"]:
        if digest(data/shard["file"]) != shard["sha256"]:
            raise ValueError("Archive hash mismatch")
    design.validate_frozen(manifest["frozen_design"])
    f = physical.plant(Path(hop))
    phases = design.PHASES if manifest["kind"] == "measured" else ("primary",)
    ordered_tasks = [t for phase in phases for t in design.schedule(manifest["kind"], manifest["selected"], phase, frozen=manifest["frozen_design"])]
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
        trace = episode["states"]
        x = np.array(episode["x0"])
        np.testing.assert_array_equal(trace[0], x)
        gust = design.disturbance(episode["condition"])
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
                valid = "error" not in record
                if episode["mode"] in ("nmpc_rti", "nmpc_sqp"):
                    assert record["warm_started"] == previous_valid
                previous_valid = valid
                ontime = valid and (episode["immediate"] or record["wall_ns"] <= episode["budget_ms"]*1e6)
                expected = "error" if not valid else "on_time" if ontime else "late"
                assert delivery == expected
                install = (free+design.TICK_NS-1)//design.TICK_NS if ontime else None
                if valid:
                    checked = validate_queue(x, record)
                    for name in ("queue", "raw_queue", "states", "common_rollout_J", "correction",
                                 "raw_box_violation", "raw_violating_motor_samples", "material_raw_violating_motor_samples"):
                        np.testing.assert_allclose(checked[name], record[name], rtol=2e-13, atol=2e-10)
                    for name in ("nominal_domain_error", "predicted_ground", "trajectory_defect"):
                        if checked[name] is None or isinstance(checked[name], bool):
                            assert record[name] == checked[name]
                        else:
                            np.testing.assert_allclose(record[name], checked[name], rtol=2e-13, atol=2e-10)
                    if episode["mode"] in design.FIXED_ARMS:
                        assert record["T"] == episode["horizon"]
                    if episode["mode"] in ("paces", "fixed_affine"):
                        assert record["status"] == 1 and record["converged"]
                        if episode["mode"] == "paces":
                            assert record.get("failed_candidates", 0) == 0
                    else:
                        allowed = (0,) if episode["mode"] == "nmpc_rti" else (0, 2)
                        assert record["status"] in allowed
                        assert record["iteration_limit"] == (record["status"] == 2)
                        residuals = np.asarray(record["residuals"], dtype=float)
                        converged = bool(record["status"] == 0 and np.isfinite(residuals).all()
                                         and np.max(residuals) <= backend.TOL)
                        assert record["converged"] == converged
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
        assert installs == episode["installed"] and failure == episode["exit"]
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
    selected = manifest["selected"]
    phases = design.PHASES if manifest["kind"] == "measured" else ("primary",)
    expected = {tuple(t[k] for k in ("phase", "case_id", "mode", "horizon", "budget_ms"))
                for phase in phases for t in design.schedule(manifest["kind"], selected, phase, frozen=manifest["frozen_design"])}
    assert identities == expected
    result = {"verified": True, "episodes": count, "requests": requests, "maximum_state_error": peak,
                  "manifest_sha256": digest(data/"manifest.json")}
    out.mkdir(parents=True, exist_ok=True)
    (out/"verification.json").write_text(json.dumps(result, indent=2)+"\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "select", "verify"))
    parser.add_argument("--kind", choices=("development", "immediate", "measured"))
    parser.add_argument("--hop", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--generated", type=Path)
    parser.add_argument("--design", type=Path)
    parser.add_argument("--selection", type=Path)
    args = parser.parse_args()
    if args.action == "measure":
        if any(v is None for v in (args.kind, args.hop, args.generated, args.design)):
            parser.error("measure requires --kind --hop --generated --design")
        result = measure(args.hop, args.out, args.generated, args.kind, args.design, args.selection)
    elif args.action == "select":
        if args.data is None:
            parser.error("select requires --data")
        result = select(args.data, args.out)
    else:
        if args.data is None or args.hop is None:
            parser.error("verify requires --data --hop")
        result = verify(args.hop, args.data, args.out)
    print(json.dumps(safe_json(result), indent=2))


if __name__ == "__main__":
    main()
