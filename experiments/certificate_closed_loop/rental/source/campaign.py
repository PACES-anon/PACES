"""Run the registered delayed loop and its separate identity audit on one CPU."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import traceback

from experiments.certificate_reuse.rental_retest.campaign import (
    now, quiet_probe, resources, read, write, sha, text,
)


def snapshot(cpu, *, quiet=False):
    result = resources(cpu)
    # Preserve the host-visible per-CPU accounting; do not infer host exclusivity.
    result["readings"]["proc_stat"] = text("/proc/stat")
    if quiet:
        result["quiet_probe"] = quiet_probe()
    return result


def run(args):
    root = args.root.resolve()
    repo = Path(__file__).resolve().parents[2]
    runtimes = root / "native-avx/worker_runtimes.json"
    spec = read(runtimes)
    python = spec["current"]["python"]
    hop = root / "hop"
    if args.cpu not in os.sched_getaffinity(0):
        raise ValueError("Requested CPU is outside the allocation")
    directory = root / "campaigns" / args.name
    directory.mkdir(parents=True, exist_ok=False)
    allocated = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {args.cpu})
    before = snapshot(args.cpu, quiet=True)
    before["allocation_affinity_before_pinning"] = allocated
    write(directory / "resources_before.json", before)
    if before["quiet_probe"]["unexpected_active_processes"]:
        write(directory / "launch_status.json", dict(started=False, utc=now(),
              reason="Other CPU-active processes in the allocated container; measurements not started"))
        raise RuntimeError("Container preflight is not quiet")

    archive = directory / "runtime"
    archive.mkdir()
    (archive / "worker_runtimes.json").write_bytes(runtimes.read_bytes())
    for role in ("current", "previous"):
        for key in ("dependency_manifest", "runtime_manifest"):
            (archive / f"{role}_{key}.json").write_bytes(Path(spec[role][key]).read_bytes())
    source = directory / "source"
    source.mkdir()
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.is_file() and (path.suffix == ".py" or path.name == "protocol.md"):
            (source / path.name).write_bytes(path.read_bytes())
    measure = [python, "-B", "-m", "experiments.certificate_closed_loop.run", "measure",
               "--out", str(directory / "data"),
               "--generated", str(root / "generated" / args.name / "closed-loop"),
               "--hop", str(hop), "--runtimes", str(runtimes)]
    if args.smoke:
        measure.append("--smoke")
    audit = [python, "-B", "-m", "experiments.certificate_closed_loop.audit", "measure",
             "--data", str(directory / "data/immediate"), "--out", str(directory / "audit"),
             "--generated", str(root / "generated" / args.name / "audit"),
             "--hop", str(hop), "--runtimes", str(runtimes), "--passes", "6"]
    commands = [("closed_loop", measure)] + ([] if args.smoke else [("same_input", audit)])
    addendum = dict(schema=1, created_utc=now(), cpu=args.cpu, smoke=args.smoke,
                    condition="User-reserved rented container; physical-host isolation unverified",
                    physical_host_exclusive=None, exclusive_physical_host_verified=False,
                    launcher_sha256=sha(__file__),
                    resources_before_sha256=sha(directory / "resources_before.json"),
                    runtime_files={p.name: sha(p) for p in sorted(archive.iterdir())},
                    source_snapshot={p.name: sha(p) for p in sorted(source.iterdir())},
                    hop_commit=subprocess.check_output(["git", "-C", str(hop), "rev-parse", "HEAD"], text=True).strip(),
                    hop_systems_sha256=sha(hop / "systems.py"), commands=commands,
                    timing_scope="Entire worker-local request including strict certification; setup, IPC and independent replay excluded")
    write(directory / "platform_addendum.json", addendum)
    status = dict(started=True, started_utc=now(), phases={})
    write(directory / "launch_status.json", status)
    env = os.environ.copy()
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    try:
        for name, command in commands:
            write(directory / f"resources_before_{name}.json", snapshot(args.cpu))
            phase = dict(started_utc=now())
            status["phases"][name] = phase
            write(directory / "launch_status.json", status)
            with (directory / (name + ".log")).open("w") as log:
                completed = subprocess.run(command, cwd=repo, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            phase.update(finished_utc=now(), exit_code=completed.returncode)
            write(directory / f"resources_after_{name}.json", snapshot(args.cpu))
            write(directory / "launch_status.json", status)
            if completed.returncode:
                raise RuntimeError(f"{name} exited {completed.returncode}; complete partial archive retained")
        status["exit_code"] = 0
    except BaseException as error:
        status.update(exit_code=1, error=repr(error), traceback=traceback.format_exc())
        raise
    finally:
        write(directory / "resources_after.json", snapshot(args.cpu, quiet=True))
        status["finished_utc"] = now()
        status["evidence_sha256"] = {p.name: sha(p) for p in sorted(directory.iterdir())
                                      if p.is_file() and p.name != "launch_status.json"}
        write(directory / "launch_status.json", status)
    print(json.dumps(dict(campaign=str(directory), complete=True)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/gpufree-data/paces-strict-20261116"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        parser.error("Name must be one fresh directory component")
    run(args)


if __name__ == "__main__":
    main()
