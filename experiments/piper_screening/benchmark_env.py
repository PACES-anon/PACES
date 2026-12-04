"""Shared timing conditions and controller-side checks for PiPER comparisons."""
import gc
import os
import platform
from pathlib import Path

import mujoco
import numpy as np
import scipy

from experiments.piper_transfer import planner


def check_queue(plan, inputs):
    bounds = np.asarray(inputs["torque_limits"])
    commands = plan.commands
    if (plan.horizon not in inputs["horizons"] or commands.shape != (plan.horizon, planner.JOINTS)
            or not np.isfinite(plan.objective) or not np.isfinite(commands).all()
            or np.any(commands < bounds[:, 0] - planner.PRIMAL_TOL)
            or np.any(commands > bounds[:, 1] + planner.PRIMAL_TOL)):
        raise ValueError("Invalid six-axis torque queue")


def resources(cpu=None):
    if cpu is not None:
        if not hasattr(os, "sched_setaffinity") or cpu not in os.sched_getaffinity(0):
            raise ValueError("Requested CPU is outside the available affinity mask")
        os.sched_setaffinity(0, {cpu})
    def read(path):
        file = Path(path)
        return file.read_text().strip() if file.is_file() else None
    info = read("/proc/cpuinfo") or ""
    model = next((line.split(":", 1)[1].strip() for line in info.splitlines()
                  if line.startswith("model name")), platform.machine())
    threads = {k: os.environ.get(k) for k in (
        "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}
    if any(v != "1" for v in threads.values()) or not gc.isenabled():
        raise ValueError("Set the four documented numerical thread counts to 1 and enable ordinary GC")
    return dict(cpu_model=model, platform=platform.platform(), python=platform.python_version(),
                affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                sibling_cpus=read(f"/sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list") if cpu is not None else None,
                numpy=np.__version__, scipy=scipy.__version__, mujoco=mujoco.__version__,
                gc_enabled=gc.isenabled(), numerical_threads=threads, load_average=list(os.getloadavg()),
                physical_host_exclusive="unverified")
