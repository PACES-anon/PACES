"""Compare live telemetry representations on one replay of the published 4,000-step transfer."""
import argparse
from collections import Counter
import gc
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import mujoco
import numpy as np

from experiments.piper_transfer.plant import PHYSICS_DT, Plant
from experiments.piper_transfer.run import ROOT, digest, save_json
from .optimized import ArrayTrace


PHYSICS = ROOT / "experiments/piper_transfer/data/physics.npz"
CHECKPOINTS = (0, 1000, 2000, 3000, 3550, 3640, 4000)


def reachable(trace):
    """Count distinct telemetry-owned objects, including shared scalar keys/values once.

    sys.getsizeof on the owning contiguous numeric arrays includes their data.
    Interpreter/class graphs, the model, planner, active queue and per-release logs
    are outside this comparison. The result is a live representation footprint.
    """
    stack = [trace]
    seen = set()
    tracked = Counter()
    total_bytes = 0
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        total_bytes += sys.getsizeof(obj)
        if gc.is_tracked(obj):
            tracked[type(obj).__name__] += 1
        if isinstance(obj, dict):
            stack.extend(obj.keys())
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple)):
            stack.extend(obj)
        elif isinstance(obj, ArrayTrace):
            stack.append(vars(obj))
    return dict(reachable_bytes=total_bytes, objects=len(seen), gc_tracked=sum(tracked.values()),
                gc_tracked_types=dict(sorted(tracked.items())))


def measure():
    with np.load(PHYSICS, allow_pickle=False) as saved:
        commands = saved["torque_nm"][1:].copy()
    plant = Plant()
    initial = plant.sample()
    rows = [initial]
    columns = ArrayTrace(len(commands)+1, initial)
    checkpoints = []
    for tick in range(len(commands)+1):
        if tick:
            sample = plant.step(commands[tick-1])
            rows.append(sample)
            columns.append(sample)
        if tick in CHECKPOINTS:
            checkpoints.append(dict(tick=tick, time_s=tick*PHYSICS_DT, legacy=reachable(rows), array=reachable(columns)))
    stored = columns.as_arrays()
    if rows[0].keys() != stored.keys():
        raise ValueError("Physics sample fields changed")
    fingerprints = {}
    for k in stored:
        original = np.asarray([r[k] for r in rows])
        channel = stored[k]
        if (original.shape != channel.shape or original.dtype != channel.dtype
                or original.tobytes() != channel.tobytes()):
            raise ValueError(f"Telemetry changed channel {k}")
        fingerprints[k] = dict(shape=list(channel.shape), dtype=channel.dtype.name,
                               sha256=sha256(channel.tobytes()).hexdigest())
    return dict(environment=dict(os=platform.platform(), architecture=platform.machine(),
                                 python=platform.python_version(), numpy=np.__version__, mujoco=mujoco.__version__,
                                 ordinary_gc=gc.isenabled()), original_command_archive_sha256=digest(PHYSICS),
                source_sha256={s:digest(ROOT/s) for s in (
                    "experiments/piper_hold_tail/optimized.py", "experiments/piper_hold_tail/trace_footprint.py",
                    "experiments/piper_transfer/plant.py")}, identical_channels=fingerprints, checkpoints=checkpoints)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    report = measure()
    if args.out:
        save_json(args.out, report)
    print(json.dumps({"channels":len(report["identical_channels"]), "checkpoints":report["checkpoints"]}, indent=2))
