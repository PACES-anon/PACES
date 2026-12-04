"""Read CPU accounting and available frequency/quota counters outside the timed core."""
import argparse
import csv
import datetime
import json
from pathlib import Path
import time

FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")


def optional(path):
    try:
        return path.read_text().strip()
    except (FileNotFoundError, PermissionError):
        return None


def cgroup_directory():
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        _, controllers, path = line.split(":", 2)
        if not controllers:
            return Path("/sys/fs/cgroup") / path.lstrip("/")
        if "cpu" in controllers.split(","):
            return Path("/sys/fs/cgroup/cpu") / path.lstrip("/")
    return None


def monitor(out):
    cpus = (23, 47)
    group = cgroup_directory()
    group_files = ("cpu.stat", "cpu.max", "cpu.cfs_quota_us", "cpu.cfs_period_us")
    groups = [] if group is None else [group] + list(group.parents)
    groups = [g for g in groups if str(g).startswith("/sys/fs/cgroup")]
    startup = time.monotonic()
    with (out/"core-stats.csv").open("x", buffering=1) as stream, (out/"host-stats.jsonl").open("x", buffering=1) as host:
        writer = csv.writer(stream)
        writer.writerow(["utc", "monotonic_s", "cpu", *FIELDS, "frequency_khz"])
        while True:
            now = datetime.datetime.now(datetime.timezone.utc).isoformat()
            stamp = time.monotonic()
            stats = {parts[0]:parts[1:] for parts in
                     (line.split() for line in Path("/proc/stat").read_text().splitlines()) if parts}
            frequencies = {str(cpu): optional(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq"))
                           for cpu in cpus}
            for cpu in cpus:
                writer.writerow([now, stamp, cpu, *stats[f"cpu{cpu}"][:8], frequencies[str(cpu)]])
            host.write(json.dumps(dict(utc=now, monotonic_s=stamp, proc_stat=stats,
                frequency_khz=frequencies, cgroup=str(group) if group else None,
                cgroup_cpu={str(g):{name:optional(g/name) for name in group_files} for g in groups}))+"\n")
            if (out/"stop-monitor").exists() or time.monotonic()-startup > 14400:
                break
            time.sleep(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    monitor(parser.parse_args().out)
