"""Run the preregistered Orange Pi quadrotor episodes with an in-memory motor sink.

Supply the activated board runtime, a frozen registration, and an output directory.
Rerunning the same command resumes the registered order. A started episode is never
replayed, including after a software ground exit or an interrupted capture.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from tempfile import mkdtemp
import time
import traceback


def read(path):
    return json.loads(path.read_text())


def write(path, record):
    """Publish a small record atomically after the measure or checkpoint is complete."""
    pending = path.with_name("." + path.name + ".tmp")
    pending.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def classify(trace):
    if "execution_error" not in trace and "final_state" in trace:
        return "completed_horizon"
    if trace.get("execution_error", "").startswith("ValueError: software plant left supported domain at tick "):
        return "domain_exit"
    return "execution_error"


def checkpoint(dest, condition, trace=None):
    path = dest / "trace.json.gz"
    if trace is None and path.is_file():
        with gzip.open(path, "rt") as stream:
            trace = json.load(stream)
    protocol = read(dest / "protocol.json") if (dest / "protocol.json").is_file() else {}
    if trace is not None and (trace["episode_id"] != condition["episode_id"] or
                              trace["registration_sha256"] != protocol["registration_sha256"]):
        raise ValueError("Trace does not match the registered episode")
    result = {**condition, "status": classify(trace) if trace is not None else "interrupted",
              "trace_sha256": sha(path) if trace is not None else None,
              "execution_error": trace.get("execution_error") if trace is not None else None,
              "session": protocol.get("session"), "registration_sha256": protocol.get("registration_sha256"),
              "checkpoint_monotonic_ns": time.monotonic_ns()}
    write(dest / "completion.json", result)
    return result


def measure_episode(loop, worker, plant, condition, start, reg_sha, session, dest):
    # Directory creation marks this condition as attempted even on interruption.
    dest.mkdir()
    protocol = {**condition, "initial_state": start["state"], "registration_sha256": reg_sha,
                "session": session.name, "begin_monotonic_ns": time.monotonic_ns()}
    write(dest / "protocol.json", protocol)
    shutil.copyfile(session / "setup.json", dest / "setup.json")
    trace = {**condition, "registration_sha256": reg_sha, "session": session.name}
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            loop.episode(worker, plant, start, executor, condition["deadline_ms"], trace,
                         condition["queue_timing"])
    except Exception as exc:
        trace["execution_error"] = f"{type(exc).__name__}: {exc}"
        if classify(trace) != "domain_exit":
            (dest / "exception.log").write_text(traceback.format_exc())
    trace["episode_return_monotonic_ns"] = time.monotonic_ns()
    temporary = dest / ".trace.json.gz.tmp"
    with gzip.open(temporary, "xt", compresslevel=3) as stream:
        json.dump(trace, stream, separators=(",", ":"), allow_nan=False)
    temporary.replace(dest / "trace.json.gz")
    return checkpoint(dest, condition, trace)


def recorded_prefix(out, episodes, reg_sha):
    completed = []
    gap = False
    for condition in episodes:
        dest = out / "episodes" / condition["episode_id"]
        if not dest.exists():
            gap = True
            continue
        if gap:
            raise ValueError("Existing trials are not a prefix of the frozen run order")
        marker = dest / "completion.json"
        result = read(marker) if marker.exists() else checkpoint(dest, condition)
        if any(result[k] != v for k, v in condition.items()):
            raise ValueError("Saved condition identity differs from registration")
        if result["status"] != "interrupted":
            if (result["registration_sha256"] != reg_sha
                    or sha(dest / "trace.json.gz") != result["trace_sha256"]):
                raise ValueError("Saved result, registration, or raw trace has changed")
        completed.append(result)
    return completed


def run(args):
    if __package__:
        from . import quad_board_loop as loop, quad_paired_design as design
    else:
        import quad_board_loop as loop
        import quad_paired_design as design

    if platform.machine() != "aarch64" or platform.node().split(".")[0] != "orangepi5max":
        raise RuntimeError("The registered host is orangepi5max (aarch64)")
    registration = read(args.registration)
    design.validate(registration)
    reg_sha = sha(args.registration)
    starts = {start["start_id"]: start for start in registration["starts"]}
    out = args.out.resolve()
    for folder in ("episodes", "sessions"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    # One board scheduler owns the release clock at a time.
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        campaign = dict(registration_sha256=reg_sha, host=platform.node(), machine=platform.machine(),
                        kernel=platform.release(), planner_cpu=4, control_cpu=5, clock="time.monotonic_ns",
                        scope="online HOP software state feedback, four motor values written to memory only",
                        process_policy="one initialized worker per session; reset and restore per request; "
                                       "fresh plant, queue, history and control-RPC executor per episode",
                        scripts={p.name: sha(p) for p in [Path(__file__), Path(loop.__file__), Path(design.__file__)]})
        if (out / "campaign.json").exists():
            if read(out / "campaign.json") != campaign or sha(out / "registration.json") != reg_sha:
                raise ValueError("Registration, host, or execution sources differ on resume")
        else:
            shutil.copyfile(args.registration, out / "registration.json")
            write(out / "campaign.json", campaign)

        finished = recorded_prefix(out, registration["episodes"], reg_sha)
        remainder = registration["episodes"][len(finished):]
        if remainder:
            root = args.runtime.resolve()
            specs, hop = root / "worker_runtimes.json", root / "hop"
            session = Path(mkdtemp(dir=out / "sessions", prefix="session-"))
            os.sched_setaffinity(0, {4})
            _, historical, hashes = loop.replay.archive()
            plant = loop.model.plant(hop)
            spec = loop.runtime.runtime_provenance(specs)["specification"]["current"]
            write(session / "start.json", dict(first_order=remainder[0]["order"], archive=hashes,
                   clock_start_ns=time.monotonic_ns(), board_wall_time_ns=time.time_ns(),
                   boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                   runtime_spec_sha256=sha(specs)))
            worker = loop.replay.Worker(spec, "paces", historical["provenance"]["config"],
                                        session / "generated", hop, specs)
            try:
                write(session / "setup.json", worker.metadata)
                if list(worker.metadata["affinity"]) != [4]:
                    raise RuntimeError("Planner worker affinity differs from registered CPU 4")
                os.sched_setaffinity(0, {5})
                for condition in remainder:
                    dest = out / "episodes" / condition["episode_id"]
                    result = measure_episode(loop, worker, plant, condition, starts[condition["start_id"]],
                                             reg_sha, session, dest)
                    finished.append(result)
                    print(f'{len(finished)}/{len(registration["episodes"])} {dest.name} {result["status"]}', flush=True)
                    if result["status"] == "execution_error":
                        raise RuntimeError(f"Unexpected error in {dest}; trace retained")
            finally:
                write(session / "close.json", worker.close())
        complete_census = len(finished) == len(registration["episodes"])
        usable = all(r["status"] in ("completed_horizon", "domain_exit") for r in finished)
        write(out / "completion.json", dict(registration_sha256=reg_sha, episodes=len(finished),
              all_episodes_accounted=complete_census, all_outcomes_measured=complete_census and usable,
              outcomes=[{k: r[k] for k in ("episode_id", "status", "trace_sha256")} for r in finished]))
        return 0 if complete_census and usable else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--registration", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    sys.exit(run(parser.parse_args()))
