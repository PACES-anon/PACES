"""Record CPU-allocation evidence from inside the benchmark process.

Linux cgroup v2: run the single-threaded benchmark inside the assigned partition.
Slurm: use a whole-node allocation, then launch the benchmark on that node.
An administrator's allocation JSON can instead identify an exclusive *physical*
host/core allocation by issuer, reservation ID, local hostname, scope, and UTC
start/end times. This evidence is explicitly recorded as operator-attested.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess


def read(path):
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def cpus(spec):
    result = set()
    for token in (spec or "").split(","):
        if token:
            lo, _, hi = token.partition("-")
            result.update(range(int(lo), int(hi or lo) + 1))
    return result


def invoke(args):
    try:
        proc = subprocess.run(
            args, capture_output=True, text=True, timeout=4, check=False
        )
        return proc.stdout.strip() if proc.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def virtualization():
    if platform.system() != "Linux":
        return None
    if shutil.which("systemd-detect-virt"):
        value = invoke(["systemd-detect-virt", "--vm"])
        if value:
            return value
    cpuinfo = read(Path("/proc/cpuinfo")) or ""
    if re.search(r"(?m)^(flags|Features)\s*:.*\bhypervisor\b", cpuinfo):
        return "hypervisor"
    vendor = " ".join(
        read(Path("/sys/class/dmi/id") / key) or ""
        for key in ("sys_vendor", "product_name")
    )
    if re.search(
        r"kvm|qemu|vmware|virtualbox|virtual machine|xen|parallels", vendor, re.I
    ):
        return "virtual-machine"
    return None


def cgroup_partition(affinity):
    group = next(
        (
            v.partition("::")[2]
            for v in (read(Path("/proc/self/cgroup")) or "").splitlines()
            if v.startswith("0::")
        ),
        None,
    )
    if group is None or ".." in Path(group).parts:
        return None
    # Mount namespaces may expose a subtree as /sys/fs/cgroup instead of the host root.
    for line in (read(Path("/proc/self/mountinfo")) or "").splitlines():
        fields, _, fstype = line.partition(" - ")
        if not fstype.startswith("cgroup2 "):
            continue
        tokens = fields.split()
        path = Path(group)
        prefix = Path(tokens[3])
        if path.is_relative_to(prefix):
            relative = path.relative_to(prefix)
        else:
            relative = path.relative_to("/")
        mount = Path(tokens[4].replace(r"\040", " "))
        current = mount / relative
        for loc in (current, *current.parents):
            if not loc.is_relative_to(mount):
                break
            state = read(loc / "cpuset.cpus.partition")
            exclusive = cpus(read(loc / "cpuset.cpus.exclusive.effective"))
            # The host's root is implicit and has no partition control file.
            if state not in ("isolated", "root") or not exclusive:
                continue
            online = cpus(read(Path("/sys/devices/system/cpu/online")))
            core = set()
            for cpu in affinity:
                spec = read(
                    Path(
                        f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                    )
                )
                if not spec:
                    return None
                core |= cpus(spec)
            siblings = core & online
            own = {os.getpid()}
            parent = os.getppid()
            while parent > 0 and parent not in own:
                own.add(parent)
                status = read(Path(f"/proc/{parent}/status")) or ""
                match = re.search(r"^PPid:\s+(\d+)\s*$", status, re.M)
                parent = int(match[1]) if match else 0
            competing, complete = set(), True

            def on_error(error):
                nonlocal complete
                complete = False

            for directory, _, _ in os.walk(loc, onerror=on_error):
                members = read(Path(directory) / "cgroup.procs")
                if members is None:
                    complete = False
                    continue
                for pid in set(map(int, members.split())) - own:
                    try:
                        for thread in Path(f"/proc/{pid}/task").iterdir():
                            if os.sched_getaffinity(int(thread.name)) & siblings:
                                competing.add(pid)
                                break
                    except (ProcessLookupError, FileNotFoundError):
                        continue
                    except OSError:
                        complete = False
            valid = bool(
                online
                and siblings
                and affinity <= siblings <= exclusive
                and complete
                and not competing
            )
            return {
                "state": state,
                "exclusive_logical_cpus": sorted(exclusive),
                "online_smt_siblings": sorted(siblings),
                "nonbenchmark_processes": len(competing),
                "process_census_complete": complete,
                "allocated": valid,
            }
    return None


def scheduler_allocation():
    job = os.environ.get("SLURM_JOB_ID", "")
    if not job.isdigit() or not shutil.which("scontrol"):
        return None
    info = invoke(["scontrol", "show", "job", job, "-o"]) or ""
    values = dict(re.findall(r"(\w+)=(\S+)", info))
    nodelist = values.get("NodeList", "")
    nodes = invoke(["scontrol", "show", "hostnames", nodelist]) if nodelist else ""
    host = socket.gethostname().split(".")[0]
    here = {n.split(".")[0] for n in (nodes or "").splitlines()}
    # Older controller versions may omit Exclusive; a whole-node operator record
    # remains available when the scheduler does not expose this disposition.
    exclusive = values.get("Exclusive", "")
    valid = (
        values.get("JobId") == job
        and values.get("JobState") == "RUNNING"
        and host in here
        and (
            exclusive in ("NODE", "TOPO") or values.get("OverSubscribe") == "EXCLUSIVE"
        )
    )
    return {
        "job_id": job,
        "exclusive": exclusive,
        "current_node_in_job": host in here,
        "allocated": valid,
    }


def operator_record(path, host, affinity, now):
    record = json.loads(Path(path).read_text())
    for key in ("issuer", "reservation_id", "host", "scope", "starts_at", "ends_at"):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError(f"Missing allocation field: {key}")
    start, end = [
        datetime.fromisoformat(record[k].replace("Z", "+00:00"))
        for k in ("starts_at", "ends_at")
    ]
    if start.tzinfo is None or end.tzinfo is None or not start <= now < end:
        raise ValueError("Allocation does not cover this measurement time")
    if record["host"] != host:
        raise ValueError("Allocation identifies a different host")
    if record["scope"] == "exclusive-physical-cores":
        online = cpus(read(Path("/sys/devices/system/cpu/online")))
        required = set()
        for cpu in affinity:
            sibling_spec = read(
                Path(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list")
            )
            if not sibling_spec:
                raise ValueError("Cannot verify online physical-core siblings")
            required.update(cpus(sibling_spec) & online)
        reserved = cpus(record.get("reserved_logical_cpus"))
        if not (required and affinity <= required <= reserved):
            raise ValueError(
                "Current CPU affinity is outside the reserved physical cores"
            )
    elif record["scope"] != "exclusive-physical-host":
        raise ValueError("Allocation scope must identify exclusive physical hardware")
    return {
        k: record[k]
        for k in (
            "issuer",
            "reservation_id",
            "host",
            "scope",
            "starts_at",
            "ends_at",
            "reserved_logical_cpus",
            "ends_on",
            "time_limit_basis",
        )
        if k in record
    }


def core_counters(affinity):
    """Record physical siblings and /proc/stat counters around a pinned run."""
    if len(affinity) != 1:
        return None
    target = next(iter(affinity))
    cpu = Path(f"/sys/devices/system/cpu/cpu{target}/topology")
    siblings = cpus(read(cpu / "thread_siblings_list"))
    counts = {}
    for line in (read(Path("/proc/stat")) or "").splitlines():
        fields = line.split()
        if fields and fields[0].startswith("cpu") and fields[0][3:].isdigit():
            cid = int(fields[0][3:])
            if cid in siblings:
                counts[str(cid)] = list(map(int, fields[1:9]))
    return {
        "package_id": read(cpu / "physical_package_id"),
        "core_id": read(cpu / "core_id"),
        "logical_siblings": sorted(siblings),
        "clock_ticks_per_second": os.sysconf("SC_CLK_TCK"),
        "cpu_time_field_order": [
            "user",
            "nice",
            "system",
            "idle",
            "iowait",
            "irq",
            "softirq",
            "steal",
        ],
        "cpu_time_ticks": counts,
    }


def probe(allocation=None):
    host = socket.gethostname()
    now = datetime.now(timezone.utc)
    affinity = (
        set(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else set()
    )
    partition = cgroup_partition(affinity) if affinity else None
    scheduler = scheduler_allocation()
    vm = virtualization()
    evidence = "unverified/shared"
    record = operator_record(allocation, host, affinity, now) if allocation else None
    if record:
        evidence = "operator-attested physical reservation"
    elif not vm and scheduler and scheduler["allocated"]:
        evidence = "Slurm exclusive node allocation"
    elif not vm and partition and partition["allocated"]:
        evidence = "kernel exclusive CPU partition"
    return dict(
        physical_exclusive=evidence != "unverified/shared",
        evidence=evidence,
        observed_at=now.isoformat(),
        platform=platform.system(),
        logical_cpu_count=os.cpu_count(),
        affinity=sorted(affinity),
        pinned_core=core_counters(affinity),
        vm_detected=vm,
        load_average=list(os.getloadavg()),
        partition=partition,
        scheduler=scheduler,
        reservation=record,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--allocation", type=Path)
    cli.add_argument("--require-exclusive", action="store_true")
    args = cli.parse_args()
    report = probe(args.allocation)
    print(json.dumps(report, indent=2))
    if args.require_exclusive and not report["physical_exclusive"]:
        cli.exit(
            2, "No exclusive physical allocation could be verified on this host.\n"
        )
