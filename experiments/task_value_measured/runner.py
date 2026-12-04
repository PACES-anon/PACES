"""Measure the frozen Scout planners with guarded wheel execution and real service times."""

import argparse
import fcntl
import gc
import gzip
import json
import os
import platform
import shutil
from datetime import datetime, timezone
from pathlib import Path

# Importing the original guard entry point sets the numerical library thread limits
# before NumPy, Clarabel and MuJoCo are imported, exactly as in the original run.
from experiments.scout_execution_guard import run as guard

HERE = Path(__file__).resolve().parent
ROOT = guard.ROOT
PROTOCOL = HERE / "protocol.json"
GUARD = guard.HERE / "registration.json"
SELECTION = ROOT / "experiments/task_value/data/guard_selection/selection.json"
RAW = guard.RAW
GROUP_SIZE = 6  # One start, both deadlines and all three methods.


def registration():
    spec = guard.read(PROTOCOL)
    for name, expected in spec["source_sha256"].items():
        if guard.digest(ROOT / name) != expected:
            raise ValueError(f"Frozen Scout input or implementation changed: {name}")
    registered, frozen = guard.check_registration(GUARD)
    selection = guard.read(SELECTION)
    if (selection["development_cases"], selection["development_episodes"],
        selection["latency_used"], selection["test_outcomes_used"]) != (24, 1392, False, False):
        raise ValueError("Guarded fixed-horizon selection must use the archived development sweep")
    return registered, frozen, selection


def schedule(frozen, selection):
    jobs = guard.scheduler.design.schedule(frozen, "measured", selection)
    return [job | {"phase": "measured", "interface": "feedback"} for job in jobs]


def utc():
    return datetime.now(timezone.utc).isoformat()


def file_text(path):
    file = Path(path)
    return file.read_text().strip() if file.is_file() else None


def environment():
    result = guard.runtime()
    if platform.system() == "Linux":
        cpuinfo = file_text("/proc/cpuinfo") or ""
        result["cpu_model"] = next((line.partition(":")[2].strip() for line in cpuinfo.splitlines()
                                    if line.startswith("model name")), None)
        cgroup = file_text("/proc/self/cgroup") or ""
        group = next((line[3:] for line in cgroup.splitlines() if line.startswith("0::")), "/")
        root = Path("/sys/fs/cgroup")
        cpu_group = root / group.lstrip("/")
        if not (cpu_group / "cpu.stat").exists():
            cpu_group = root  # Container-scoped mount.
        result["cgroup_cpu"] = {key: file_text(cpu_group / key) for key in
                                ("cpu.max", "cpu.stat", "cpuset.cpus.effective")}
        if result["affinity"]:
            topology = Path(f"/sys/devices/system/cpu/cpu{result['affinity'][0]}/topology")
            result["thread_siblings_list"] = file_text(topology / "thread_siblings_list")
    result.update(hostname=platform.node(), utc=utc(), gc_enabled=gc.isenabled(),
                  gc_thresholds=list(gc.get_threshold()),
                  thread_env={k: os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS",
                                                          "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")})
    return result


def timing_identity(env):
    return {key: env.get(key) for key in ("hostname", "platform", "python", "affinity", "native_sha256",
                                           "gc_enabled", "gc_thresholds", "thread_env", "cpu_model")}


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    guard.save(temp, payload)
    temp.replace(path)


def check_episode(row, job, case):
    if any(row[key] != value for key, value in job.items()):
        raise ValueError("Incorrect Scout job or execution order")
    if any(row[key] != case[key] for key in ("split", "stratum", "distance", "side", "speed_mps")):
        raise ValueError("Scout start does not match frozen inputs")
    if (not row["completed"] or row["scheduled_releases"] != 40 or len(row["plans"]) != 40
        or row["physics_ticks"] != 4000 or len(row["control_wall_ns"]) != 4000
        or len(row["control_cpu_ns"]) != 4000):
        raise ValueError("Incomplete guarded-plant or planning census")
    for plan in row["plans"]:
        if plan["status"] == "busy" or "error" in plan:
            continue
        if (len(plan["queue"]) != plan["T"] or any(len(command) != 2 for command in plan["queue"])
            or (job["method"] == "fixed" and plan["T"] != job["horizon"])):
            raise ValueError("Incomplete queue or incorrect fixed horizon")
    counts = row["guard_counts"]
    if (set(counts) != set(guard.GUARD_COUNT_FIELDS)
        or any(type(v) is not int or not 0 <= v <= 4000 for v in counts.values())
        or counts["computed_calls"] != 4000 - row["control_skipped"]
        or counts["final_infeasible_calls"] != row["inverse_infeasible"]
        or counts["final_unconverged_calls"] != row["inverse_unconverged"]):
        raise ValueError("Inconsistent guarded-wheel counters")


def load_archive(path):
    """Return the registered design, metadata and all official episode records in run order."""
    path = Path(path)
    reg, frozen, selection = registration()
    meta = guard.read(path / "protocol.json")
    if (meta["smoke"] or meta["fixed_horizon"] != selection["selected_horizon"]
        or meta["registration_sha256"] != guard.digest(PROTOCOL)
        or meta["archive_sha256"] != guard.digest(path / RAW)
        or meta["guard_configuration"] != reg["guard_configuration"]
        or meta["model_manifest"] != reg["guard_model_manifest"]):
        raise ValueError("Archive, fixed selection, model or recorded protocol differs")
    cases = {c["case_id"]: c for c in frozen["cases"]}
    jobs = schedule(frozen, selection)
    rows = []
    with gzip.open(path / RAW, "rt") as stream:
        for line, job in zip(stream, jobs, strict=True):
            row = json.loads(line)
            check_episode(row, job, cases[job["case_id"]])
            rows.append(row)
    return frozen, meta, rows


def run(args):
    smoke = args.action == "smoke"
    if not smoke:
        guard.scheduler.resource_gate(False, shared_host=True)
    reg, frozen, selection = registration()
    jobs = schedule(frozen, selection)
    if smoke:
        jobs = jobs[:GROUP_SIZE]
    cases = {c["case_id"]: c for c in frozen["cases"]}
    horizon = selection["selected_horizon"]
    template, probe = guard.make_template(), guard.Probe(args.model)
    if (guard.guard_configuration(probe.governor) != reg["guard_configuration"]
        or probe.manifest != reg["guard_model_manifest"]):
        raise ValueError("Physical plant or executor differs from the guard registration")
    controllers = {m: guard.Controller(template, m, horizon if m == "fixed" else None)
                   for m in guard.scheduler.design.METHODS}

    args.out.mkdir(parents=True, exist_ok=args.resume)
    with (args.out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        parts = args.out / "parts"
        parts.mkdir(exist_ok=args.resume)
        state_path = args.out / "sessions.json"
        final = args.out / "protocol.json"
        if final.exists():
            raise FileExistsError("Completed run already exists")
        before = environment()
        spec_hash = guard.digest(PROTOCOL)
        state = guard.read(state_path) if args.resume and state_path.exists() else {
            "registration_sha256": spec_hash, "smoke": smoke, "sessions": []}
        if (state["registration_sha256"] != spec_hash or state["smoke"] != smoke
            or (state["sessions"] and timing_identity(state["sessions"][0]["before"]) != timing_identity(before))):
            raise ValueError("Resumption requires the same CPU, solver binaries, GC and registered inputs")
        session = {"before": before, "first_group": None}
        state["sessions"].append(session)
        write_json(state_path, state)
        for index in range(0, len(jobs), GROUP_SIZE):
            group = jobs[index:index + GROUP_SIZE]
            target = parts / f"{index:04d}.jsonl.gz"
            if target.exists():
                with gzip.open(target, "rt") as saved:
                    for line, job in zip(saved, group, strict=True):
                        check_episode(json.loads(line), job, cases[job["case_id"]])
                continue
            if session["first_group"] is None:
                session["first_group"] = index
                write_json(state_path, state)
            temp = target.with_suffix(".partial")
            with gzip.open(temp, "wt", compresslevel=5) as stream:
                for offset, job in enumerate(group, 1):
                    row = guard.episode(probe, controllers[job["method"]], template, cases[job["case_id"]], job)
                    check_episode(row, job, cases[job["case_id"]])
                    stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
                    print(f"{index+offset}/{len(jobs)} {job['case_id']} {job['order']} {job['budget_ms']} "
                          f"{job['method']} success={row['success']}", flush=True)
            temp.replace(target)
        after = environment()
        if timing_identity(before) != timing_identity(after):
            raise ValueError("Timing environment changed during the run")
        registration()
        session["after"] = after
        write_json(state_path, state)
        archive = args.out / RAW
        temp = archive.with_suffix(".partial")
        with temp.open("wb") as merged:
            for i in range(0, len(jobs), GROUP_SIZE):
                with (parts / f"{i:04d}.jsonl.gz").open("rb") as part:
                    shutil.copyfileobj(part, merged)
        temp.replace(archive)
        write_json(final, dict(phase="measured", smoke=smoke, episodes=len(jobs),
                   registration_sha256=spec_hash, guard_registration_sha256=guard.digest(GUARD),
                   fixed_selection_sha256=guard.digest(SELECTION), fixed_horizon=horizon,
                   archive_sha256=guard.digest(archive), model_manifest=probe.manifest,
                   guard_configuration=reg["guard_configuration"], shared_host=True, exclusive_timing=False,
                   runtime_before=state["sessions"][0]["before"], runtime_after=after, sessions=state["sessions"],
                   scheduling=guard.read(PROTOCOL)["scheduling"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("measure", "smoke"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="resume incomplete case/order groups in --out")
    run(parser.parse_args())
