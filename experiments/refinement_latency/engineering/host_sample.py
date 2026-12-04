"""External read-only host sampling for engineering profiles, never formal timing.

Scaling frequency is a driver-reported observation, not a cycle counter. This
observer uses a different physical core and its perturbation is not assumed zero.
"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import time


def snapshot(cpus):
    rows = {}
    for cpu in cpus:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq")
        rows[str(cpu)] = {}
        for field in ("scaling_cur_freq", "scaling_governor"):
            try:
                rows[str(cpu)][field] = (root/field).read_text().strip()
            except OSError as exc:
                rows[str(cpu)][field] = {"error": str(exc)}
    usage = {}
    for line in Path("/proc/stat").read_text().splitlines():
        fields = line.split()
        if fields and fields[0] in {f"cpu{cpu}" for cpu in cpus}:
            usage[fields[0]] = list(map(int, fields[1:]))
    return {"monotonic_ns": time.perf_counter_ns(), "cpufreq": rows, "cpu_ticks": usage}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stop-file", type=Path, required=True)
    parser.add_argument("--duration", type=float, default=600)
    parser.add_argument("--interval", type=float, default=.005)
    parser.add_argument("--observer-core", type=int, default=22)
    args = parser.parse_args()
    if args.out.exists() or args.stop_file.exists():
        raise FileExistsError("Use fresh engineering output and stop paths")
    os.sched_setaffinity(0, {args.observer_core})
    start = time.monotonic()
    with gzip.open(args.out, "wt") as stream:
        stream.write(json.dumps({"scope": __doc__, "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "observer_affinity": sorted(os.sched_getaffinity(0)), "sample_interval_s": args.interval})+"\n")
        while time.monotonic()-start < args.duration and not args.stop_file.exists():
            stream.write(json.dumps(snapshot((23, 47)))+"\n")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
