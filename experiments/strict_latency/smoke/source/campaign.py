"""Sequential, source-bound rented-instance acquisition and identity audit."""
import argparse
import os
from pathlib import Path
import subprocess
import traceback

from experiments.certificate_closed_loop.campaign import snapshot
from experiments.certificate_reuse.rental_retest.campaign import now, read, write, sha
from . import run, _reuse


def commands(root, directory, *, smoke=False):
    root, directory = Path(root), Path(directory)
    runtimes = root/"native-avx/worker_runtimes.json"
    python = read(runtimes)["current"]["python"]
    generated = root/"generated"/directory.name
    if smoke:
        measure = [python, "-B", "-m", "experiments.strict_latency.run", "measure",
            "--out", str(directory/"data"), "--generated", str(generated/"physical"),
            "--hop", str(root/"hop"), "--runtimes", str(runtimes), "--smoke"]
        return [("smoke", measure)]
    measure = [python, "-B", "-m", "experiments.strict_latency.workflow",
        "--data", str(directory/"data"), "--generated", str(generated),
        "--hop", str(root/"hop"), "--runtimes", str(runtimes),
        "--supplemental", str(directory/"supplemental")]
    audit = [python, "-B", "-m", "experiments.strict_latency.audit", "measure",
        "--data", str(directory/"data/immediate"), "--out", str(directory/"audit"),
        "--generated", str(generated/"audit"), "--hop", str(root/"hop"),
        "--runtimes", str(runtimes), "--passes", "6"]
    return [("closed_loop", measure), ("same_input", audit)]


def execute(args):
    root = args.root.resolve()
    if Path(args.name).name != args.name or args.name in (".", ".."):
        raise ValueError("Name must be one fresh directory component")
    directory = root/"campaigns"/args.name
    if directory.exists():
        raise FileExistsError("Keep previous evidence; choose a fresh campaign name")
    allocated = sorted(os.sched_getaffinity(0))
    if args.cpu not in allocated:
        raise ValueError("Requested CPU lies outside the allocation")
    os.sched_setaffinity(0, {args.cpu})
    directory.mkdir(parents=True)
    before = snapshot(args.cpu, quiet=True)
    before["allocation_affinity_before_pinning"] = allocated
    write(directory/"resources_before.json", before)
    if before["quiet_probe"]["unexpected_active_processes"]:
        write(directory/"launch_status.json", dict(started=False, utc=now(),
            reason="Allocated container contains other CPU-active processes"))
        raise RuntimeError("Container preflight is not quiet")
    source_map = run.source_map()
    archive = directory/"runtime"
    archive.mkdir()
    runtimes = root/"native-avx/worker_runtimes.json"
    spec = read(runtimes)
    (archive/"worker_runtimes.json").write_bytes(runtimes.read_bytes())
    for role in ("current", "previous"):
        for key in ("dependency_manifest", "runtime_manifest"):
            (archive/f"{role}_{key}.json").write_bytes(Path(spec[role][key]).read_bytes())
    source = directory/"source"
    source.mkdir()
    for path in sorted(Path(__file__).resolve().parent.iterdir()):
        if path.is_file() and (path.suffix in (".py", ".c", ".h") or path.name in ("protocol.md", "selection.json")):
            (source/path.name).write_bytes(path.read_bytes())
    phases = commands(root, directory, smoke=args.smoke)
    write(directory/"platform_addendum.json", dict(schema=1, created_utc=now(),
        cpu=args.cpu, smoke=args.smoke, commands=phases,
        condition="User-reserved rented container; physical-host isolation unverified",
        physical_host_exclusive=None, exclusive_physical_host_verified=False,
        source_map=source_map, engine_bindings=_reuse.bindings(),
        launcher_sha256=sha(__file__), resources_before_sha256=sha(directory/"resources_before.json"),
        source_snapshot={p.name: sha(p) for p in sorted(source.iterdir())},
        runtime_files={p.name: sha(p) for p in sorted(archive.iterdir())},
        hop_commit=subprocess.check_output(["git", "-C", str(root/"hop"), "rev-parse", "HEAD"], text=True).strip(),
        hop_systems_sha256=sha(root/"hop/systems.py"),
        timing_scope="Unchanged complete worker request; minimal common offline input payload; all certification and refinement included"))
    status = dict(started=True, started_utc=now(), phases={})
    write(directory/"launch_status.json", status)
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = "1"
    try:
        for name, command in phases:
            if source_map != run.source_map():
                raise ValueError("Registered source changed between phases")
            write(directory/f"resources_before_{name}.json", snapshot(args.cpu))
            phase = dict(started_utc=now())
            status["phases"][name] = phase
            write(directory/"launch_status.json", status)
            with (directory/(name+".log")).open("w") as log:
                result = subprocess.run(command, cwd=run.ROOT, env=env,
                    stdout=log, stderr=subprocess.STDOUT, check=False)
            phase.update(finished_utc=now(), exit_code=result.returncode)
            write(directory/f"resources_after_{name}.json", snapshot(args.cpu))
            write(directory/"launch_status.json", status)
            if result.returncode:
                raise RuntimeError(f"{name} exited {result.returncode}; retain complete partial evidence")
        status["exit_code"] = 0
    except BaseException as exc:
        status.update(exit_code=1, error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(directory/"resources_after.json", snapshot(args.cpu, quiet=True))
        status["finished_utc"] = now()
        status["evidence_sha256"] = {p.name: sha(p) for p in sorted(directory.iterdir())
                                     if p.is_file() and p.name != "launch_status.json"}
        write(directory/"launch_status.json", status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/root/gpufree-data/paces-strict-20261116"))
    parser.add_argument("--name", required=True)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--smoke", action="store_true")
    execute(parser.parse_args())


if __name__ == "__main__":
    main()
