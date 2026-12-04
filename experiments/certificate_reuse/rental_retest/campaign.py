"""Declare the new rented-instance resource condition, then launch frozen code.

This orchestration helper is outside the 197-file numerical manifest. It does
not alter solver code, arithmetic, inputs, timers, or archived measurement rows.
Only the operator-authorized instance resource scope supersedes the original
protocol's soar resource paragraph. No host-exclusive allocation is inferred.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

DEFAULT_ROOT = Path("/root/gpufree-data/paces-strict-20261116")
BASE = "experiments/numerical_certification/data"
CANDIDATE = "experiments/certificate_reuse/candidate_manifest.json"
BASELINE_SHA = "7d7ce3c1591ad1034893bfe2791a2c6112e0fbf7813a204388dc9cba7fa8f34b"
INPUT_SHA = "f775df37b9b9fe834358eacca2aeac77c242a951ebe3a460a38fe57a9d223fc4"


def now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n")


def text(path):
    try:
        return Path(path).read_text().strip()
    except OSError as error:
        return {"unavailable": str(error)}


def processes():
    """Only processes in this PID namespace; never expose command-line secrets."""
    namespace = os.readlink("/proc/self/ns/pid")
    answer = {}
    for item in Path("/proc").iterdir():
        if not item.name.isdecimal():
            continue
        try:
            if os.readlink(item/"ns/pid") != namespace or not (item/"cmdline").read_bytes():
                continue
            stat = (item/"stat").read_text()
            fields = stat[stat.rfind(")")+2:].split()
            answer[int(item.name)] = {"name": stat[stat.find("(")+1:stat.rfind(")")],
                "ppid": int(fields[1]), "ticks": int(fields[11])+int(fields[12]),
                "start_ticks": int(fields[19]), "state": fields[0]}
        except (OSError, ValueError, IndexError):
            continue
    return answer


def quiet_probe(seconds=1.0):
    before = processes()
    ancestors = {os.getpid()}
    parent = os.getppid()
    while parent and parent not in ancestors:
        ancestors.add(parent)
        parent = before.get(parent, {}).get("ppid", 0)
    started = time.monotonic()
    time.sleep(seconds)
    elapsed = time.monotonic()-started
    after = processes()
    hertz = os.sysconf("SC_CLK_TCK")
    activity = []
    for pid, item in after.items():
        old = before.get(pid)
        if not old or item["start_ticks"] != old["start_ticks"]:
            continue
        cpu_seconds = (item["ticks"]-old["ticks"])/hertz
        if pid not in ancestors and cpu_seconds > .05:
            activity.append({"pid": pid, "name": item["name"], "cpu_seconds": cpu_seconds})
    return {"sample_seconds": elapsed, "threshold_cpu_seconds": .05,
        "unexpected_active_processes": activity,
        "processes": after,
        "scope": "Same PID namespace only. Quietness is a preflight observation, not proof of host isolation."}


def resources(cpu):
    cpuinfo = text("/proc/cpuinfo")
    model = next((line.split(":", 1)[1].strip() for line in cpuinfo.splitlines()
                  if line.startswith("model name")), None) if isinstance(cpuinfo, str) else None
    paths = {"cgroup": "/proc/self/cgroup", "cpu_max": "/sys/fs/cgroup/cpu.max",
        "cpu_stat": "/sys/fs/cgroup/cpu.stat", "cpuset_cpus": "/sys/fs/cgroup/cpuset.cpus.effective",
        "cpuset_mems": "/sys/fs/cgroup/cpuset.mems.effective", "cpu_pressure": "/sys/fs/cgroup/cpu.pressure",
        "memory_pressure": "/sys/fs/cgroup/memory.pressure", "io_pressure": "/sys/fs/cgroup/io.pressure",
        "host_cpu_pressure": "/proc/pressure/cpu", "meminfo": "/proc/meminfo",
        "thread_siblings": f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list",
        "shared_l3": f"/sys/devices/system/cpu/cpu{cpu}/cache/index3/shared_cpu_list",
        "governor": f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_governor",
        "current_frequency_khz": f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq",
        "os_release": "/etc/os-release"}
    return {"utc": now(), "hostname": platform.node(), "platform": platform.platform(),
        "cpu_model": model, "machine": platform.machine(),
        "affinity": sorted(os.sched_getaffinity(0)), "loadavg": list(os.getloadavg()),
        "readings": {name: text(path) for name, path in paths.items()},
        "processes": processes(), "exclusive_physical_host_verified": False}


def frozen_identity(repo):
    baseline = repo/BASE/"registration.json"
    if sha(baseline) != BASELINE_SHA:
        raise ValueError("Frozen baseline registry changed")
    old = read(baseline)
    candidate = read(repo/CANDIDATE)
    if len(old["sources"]) != 191 or len(candidate["sources"]) != 197:
        raise ValueError("Unexpected numerical source census")
    for name, expected in candidate["sources"].items():
        if sha(repo/name) != expected:
            raise ValueError("Numerical source changed: "+name)
    if any(candidate["sources"].get(k) != v for k, v in old["sources"].items()):
        raise ValueError("Baseline source identities changed")
    if (sha(repo/BASE/"inputs.json") != INPUT_SHA or candidate["inputs_sha256"] != INPUT_SHA
            or candidate["baseline_registration_sha256"] != BASELINE_SHA
            or sha(repo/BASE/"selection.json") != old["selection_sha256"]):
        raise ValueError("Frozen inputs, selected settings or manifest lineage changed")
    return {"candidate_manifest_sha256": sha(repo/CANDIDATE),
        "baseline_registration_sha256": BASELINE_SHA, "inputs_sha256": INPUT_SHA,
        "selection_sha256": sha(repo/BASE/"selection.json"), "numerical_source_count": 197,
        "protocol_sha256": sha(repo/"experiments/certificate_reuse/protocol.md")}


def supplemental_identity(repo, manifest):
    """Bind extra transitive imports without altering the numerical registry."""
    repo, manifest = Path(repo).resolve(), Path(manifest)
    value = read(manifest)
    if value.get("schema") != 1 or not isinstance(value.get("files"), dict) or not value["files"]:
        raise ValueError("Malformed supplemental source registry")
    if not isinstance(value.get("purpose"), str) or not value["purpose"].strip():
        raise ValueError("Supplemental registry needs an explicit purpose")
    if set(value["files"]) & set(read(repo/CANDIDATE)["sources"]):
        raise ValueError("Supplemental sources must not replace the frozen 197-file registry")
    for name, expected in value["files"].items():
        relative = Path(name)
        if relative.is_absolute() or ".." in relative.parts or not relative.parts:
            raise ValueError("Supplemental source path is not repository-relative")
        source = (repo/relative).resolve()
        if not source.is_relative_to(repo) or not source.is_file() or sha(source) != expected:
            raise ValueError("Supplemental source mismatch: "+name)
    return {"sha256": sha(manifest), "files": len(value["files"]), "purpose": value["purpose"]}


def run(args):
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise ValueError("This new-host retest requires Linux x86-64")
    root = args.root.resolve()
    repo = (args.repo or root/"repo").resolve()
    runtimes = (args.runtimes or root/"native-avx/worker_runtimes.json").resolve()
    identity = frozen_identity(repo)
    support_paths = ([args.supplemental_manifest] if args.supplemental_manifest is not None else
                     [p for p in (root/"supplemental_sources.json", repo/"supplemental_sources.json") if p.is_file()])
    if len(support_paths) > 1 and len({sha(p) for p in support_paths}) != 1:
        raise ValueError("Conflicting supplemental registries; select one explicitly")
    supplemental_path = Path(support_paths[0]).resolve() if support_paths else None
    supplemental = supplemental_identity(repo, supplemental_path) if supplemental_path else None
    specs = read(runtimes)
    python = Path(specs["current"]["python"])
    if not python.is_file() or set(specs) != {"current", "previous"}:
        raise ValueError("Require the locally attested current/previous native runtime specification")
    allocated = sorted(os.sched_getaffinity(0))
    if args.cpu not in allocated:
        raise ValueError("Requested CPU is outside the instance's current affinity")
    if not args.name or args.name in (".", "..") or Path(args.name).name != args.name:
        raise ValueError("Campaign name must be one fresh directory component")
    campaign = root/"campaigns"/args.name
    campaign.mkdir(parents=True, exist_ok=False)
    if supplemental_path is not None:
        (campaign/"supplemental_sources.json").write_bytes(supplemental_path.read_bytes())
    os.sched_setaffinity(0, {args.cpu})
    before = resources(args.cpu)
    before["allocation_affinity_before_pinning"] = allocated
    before["quiet_probe"] = quiet_probe()
    write(campaign/"resources_before.json", before)
    if before["quiet_probe"]["unexpected_active_processes"]:
        write(campaign/"launch_status.json", {"utc": now(), "started": False,
            "reason": "Unexpected CPU-active processes in instance namespace; no benchmark started."})
        raise RuntimeError("Instance preflight found other active work; retained resources_before.json")
    native = {}
    runtime_archive = {}
    archive_dir = campaign/"runtime"
    archive_dir.mkdir()
    archived = archive_dir/"worker_runtimes.json"
    archived.write_bytes(runtimes.read_bytes())
    runtime_archive[str(archived.relative_to(campaign))] = sha(archived)
    for role, spec in specs.items():
        for name in ("dependency_manifest", "runtime_manifest"):
            archived = archive_dir/(role+"_"+name+".json")
            archived.write_bytes(Path(spec[name]).read_bytes())
            runtime_archive[str(archived.relative_to(campaign))] = sha(archived)

        native[role] = {name: {"path": spec[name], "sha256": sha(spec[name])}
                       for name in ("dependency_manifest", "runtime_manifest")}
    versions = {}
    for label, command in (("python", [str(python), "--version"]),
                           ("gcc", ["gcc", "--version"]), ("cmake", ["cmake", "--version"])):
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        versions[label] = {"command": command, "returncode": result.returncode,
            "output": (result.stdout+result.stderr).strip()}
    addendum = {"schema": 1, "created_utc": now(), "kind": "premeasurement_platform_substitution",
        "scope": "New rented gpufree instance; same frozen numerical experiment, separate hardware condition.",
        "supersedes": "Only the original protocol's soar-specific host and resource paragraph.",
        "preserved": "197 numerical files; 144 retained inputs; four arms; six balanced passes; model, constraints, precision, solver settings, complete timing boundary and all correctness gates.",
        "operator_declaration": args.operator_note,
        "legacy_idle_flag_semantics": "--idle-confirmed declares the allocated rented instance idle and reserved for this campaign. The frozen runner's legacy 'idle host' wording refers to this instance only; physical-host idleness, physical-core exclusivity and OS isolation are not verified.",
        "resource_observation": {"cpu_model": before["cpu_model"], "cpu": args.cpu,
            "cpu_max": before["readings"]["cpu_max"], "cpuset": before["readings"]["cpuset_cpus"],
            "exclusive_isolation_verified": False},
        "frozen_identity": identity, "runtime_specification_sha256": sha(runtimes),
        "runtime_specification_path": str(runtimes),
        "native_runtime_manifests": native, "runtime_archive_sha256": runtime_archive,
        "tool_versions": versions,
        "resources_before_sha256": sha(campaign/"resources_before.json"),
        "launcher_sha256": sha(__file__),
        "reporting": "Compare all four arms within this campaign. Keep prior soar results separate. No cross-host causal attribution, new closed-loop success rate or 5 ms installation claim. Keep all tails, failures and every pass."}
    if supplemental is not None:
        addendum["supplemental_sources_manifest"] = supplemental | {
            "source_manifest_path": str(supplemental_path), "source_base": str(repo)}
    write(campaign/"platform_addendum.json", addendum)
    addendum_sha = sha(campaign/"platform_addendum.json")
    note = ("Rented instance reserved and idle; physical host isolation unverified. "
            "Legacy idle-host gate means allocated instance only. Premeasurement platform_addendum.json SHA256="
            +addendum_sha+". "+args.operator_note)
    generated = root/"generated"/args.name
    command = [str(python), "-B", "-u", "-m", "experiments.certificate_reuse.run", "measure",
        "--runtimes", str(runtimes), "--out", str(campaign/"data"),
        "--generated", str(generated), "--passes", "6", "--idle-confirmed", "--idle-note", note]
    environment = os.environ.copy()
    environment.update({key: "1" for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")})
    write(campaign/"launch.json", {"utc": now(), "command": command, "cwd": str(repo),
        "affinity": [args.cpu], "threads": {key: environment[key] for key in
        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")},
        "platform_addendum_sha256": addendum_sha, "frozen_identity": identity})
    print(json.dumps({"campaign": str(campaign), "addendum_sha256": addendum_sha}), flush=True)
    code = None
    try:
        with (campaign/"measure.log").open("w") as stream:
            code = subprocess.run(command, cwd=repo, env=environment, stdout=stream,
                                  stderr=subprocess.STDOUT, check=False).returncode
    finally:
        write(campaign/"resources_after.json", resources(args.cpu))
        write(campaign/"launch_status.json", {"utc": now(), "started": True,
            "returncode": code, "platform_addendum_sha256": addendum_sha,
            "resources_before_sha256": sha(campaign/"resources_before.json"),
            "resources_after_sha256": sha(campaign/"resources_after.json"),
            "measure_log_sha256": sha(campaign/"measure.log"),
            "launch_sha256": sha(campaign/"launch.json")})
    if code != 0:
        raise RuntimeError("Frozen runner failed; preserve the full campaign, including raw data and log")
    print(json.dumps({"campaign": str(campaign), "returncode": code}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--repo", type=Path)
    parser.add_argument("--runtimes", type=Path)
    parser.add_argument("--supplemental-manifest", type=Path)
    parser.add_argument("--cpu", type=int, default=23)
    parser.add_argument("--name", default="strict-reuse-rental")
    parser.add_argument("--operator-note", default="User authorized this dedicated rented instance for this strict-certificate cache-reuse retest.")
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
