"""Acquire the registered interleaved trials, with both numerical workers ready before the first release."""
import argparse
from contextlib import ExitStack
import fcntl
import os
from pathlib import Path
import platform
import shutil
import time

import design
import fixed_worker
import quad_board_loop as loop
import quad_paired_run as original

HERE = Path(__file__).resolve().parent


def verify_environment():
    if platform.machine() != "aarch64" or platform.node().split(".")[0] != "orangepi5max":
        raise RuntimeError("Expected the registered AArch64 Orange Pi 5 Max")


def paths(root):
    specs = root / "worker_runtimes.json"
    _, historical, hashes = loop.replay.archive()
    spec = loop.runtime.runtime_provenance(specs)["specification"]["current"]
    return spec, historical["provenance"]["config"], root / "hop", specs, hashes


def optimized_factory():
    from optimizer import make_worker
    return make_worker


def run(args):
    verify_environment()
    registry = design.design(HERE / "original-registration.json")
    registered = HERE / "registration.json"
    if registry != original.read(registered):
        raise ValueError("Interleaved registration differs from frozen design")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return collect(args.runtime.resolve(), out, registered, registry)


def collect(root, out, registered, reg):
    for name in ("episodes", "sessions"):
        (out / name).mkdir(exist_ok=True)
    reg_sha = original.sha(registered)
    campaign = dict(registration_sha256=reg_sha, original_registration_sha256=design.ARCHIVE_SHA,
                    board_kit_source_manifest_sha256=original.sha(HERE / "SHA256SUMS"),
                    host=platform.node(), kernel=platform.release(), machine=platform.machine(),
                    control_cpu=5, worker_cpu=4, clock="time.monotonic_ns", scope=reg["execution"],
                    plans=reg["arms"], experimental_schedule=reg["schedule"])
    if (out / "campaign.json").exists():
        if original.read(out / "campaign.json") != campaign or original.sha(out / "registration.json") != reg_sha:
            raise ValueError("Different campaign identity on resume")
    else:
        shutil.copyfile(registered, out / "registration.json")
        original.write(out / "campaign.json", campaign)
    done = original.recorded_prefix(out, reg["episodes"], reg_sha)
    remaining = reg["episodes"][len(done):]
    if remaining:
        os.sched_setaffinity(0, {4})
        spec, config, hop, specs, hashes = paths(root)
        plant = loop.model.plant(hop)
        starts = {s["start_id"]: s for s in reg["starts"]}
        session_id = str(time.monotonic_ns())
        workers = {}
        with ExitStack() as stack:
            for arm, factory in zip(design.ARMS, (optimized_factory(), fixed_worker.make_worker), strict=True):
                session = out / "sessions" / (session_id + "-" + arm)
                session.mkdir()
                original.write(session / "start.json", dict(arm=arm, first_order=remaining[0]["order"],
                               source_archive=hashes, runtime_sha256=original.sha(specs),
                               boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                               opened_ns=time.monotonic_ns()))
                worker = factory(spec, config, session / "generated", hop, specs)
                stack.callback(lambda w=worker, d=session: original.write(d / "close.json", w.close()))
                original.write(session / "setup.json", worker.metadata)
                if list(worker.metadata["affinity"]) != [4]:
                    raise ValueError(f"Expected CPU4 for {arm} main worker")
                workers[arm] = (worker, session)
            os.sched_setaffinity(0, {5})
            for row in remaining:
                worker, session = workers[row["arm"]]
                trial = original.measure_episode(loop, worker, plant, row, starts[row["start_id"]],
                                                 reg_sha, session, out / "episodes" / row["episode_id"])
                done.append(trial)
                print(f'{len(done)}/{len(reg["episodes"])} {row["episode_id"]} {trial["status"]}', flush=True)
                if trial["status"] not in {"completed_horizon", "domain_exit"}:
                    raise RuntimeError(f'Unexpected acquisition failure at {row["episode_id"]}')
    usable = len(done) == len(reg["episodes"]) and all(r["status"] in {"completed_horizon", "domain_exit"} for r in done)
    original.write(out / "completion.json", dict(registration_sha256=reg_sha, usable=usable,
                   outcomes=[{k: r[k] for k in ("episode_id", "status", "session", "trace_sha256")} for r in done]))
    return 0 if usable else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    raise SystemExit(run(parser.parse_args()))
