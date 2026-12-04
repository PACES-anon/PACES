"""Sample Linux accounting counters on a CPU outside the measured core."""
import csv
import datetime
import os
from pathlib import Path
import sys
import time

here = Path(sys.argv[1])
cpus = (23, 47)
fields = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal")
startup = time.monotonic()
with (here / "core-stats.csv").open("x", buffering=1) as stream:
    writer = csv.writer(stream)
    writer.writerow(["utc", "monotonic_s", "cpu", *fields, "frequency_khz"])
    while True:
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        stamp = time.monotonic()
        stats = {row[0]: row[1:] for row in (line.split() for line in Path("/proc/stat").read_text().splitlines()) if row}
        for cpu in cpus:
            freq = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
            writer.writerow([now, stamp, cpu, *stats[f"cpu{cpu}"][:8], freq.read_text().strip() if freq.exists() else ""])
        if (here / "stop-monitor").exists() or time.monotonic() - startup > 14400:
            break
        time.sleep(10)
