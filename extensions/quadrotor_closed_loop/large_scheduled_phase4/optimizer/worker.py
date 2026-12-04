"""Publish a complete checked PACES result through an inherited, private mmap."""
import hashlib
import marshal
from pathlib import Path
import math
import mmap
import os
from time import perf_counter_ns
import numpy as np

from . import BUFFER_BYTES


def normalize(value):
    """Canonical safe_json conversion with scalar fast paths for already-Python records."""
    kind = type(value)
    if kind is float:
        return value if math.isfinite(value) else None
    if kind is int or kind is bool or kind is str or value is None:
        return value
    if kind is list or kind is tuple:
        return [normalize(v) for v in value]
    if kind is dict:
        return {str(k): normalize(v) for k, v in value.items()}
    if isinstance(value, np.ndarray):
        return normalize(value.tolist())
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    return value


def main():
    from experiments.onboard_hover_replay import worker as original
    from experiments.algorithm_latency.engineering import costate_development
    from experiments.fixed_nmpc import run as physical
    from experiments.first_tick import run as timer
    from . import queue_check

    original.install()
    from . import hotpath
    hotpath.install()
    import sys
    from . import normalize_hook
    normalize_hook.install(sys.modules[__name__])
    from experiments.gc_lifetime_confirmation import run
    original_safe = physical.safe_json
    original_check = costate_development.check_queue
    if hashlib.sha256(Path(timer.__file__).read_bytes()).hexdigest() != "097a4fa0971c5bdb6a15a3287681b53137eb62a52f985ad015ed5cb90b09fff7":
        raise RuntimeError("Original PACES timer dispatch changed")
    if timer.safe_json is not original_safe:
        raise RuntimeError("Unexpected PACES timed result normalizer")
    queue_check.install()
    sequence = 0
    stages = {}
    expected_record = None
    buffer = mmap.mmap(int(os.environ["PACES_REPLY_BUFFER_FD"]), BUFFER_BYTES)

    def normalize_record(record):
        nonlocal expected_record
        stages.clear()
        stages["normalize_begin"] = perf_counter_ns()
        ready = normalize(record)
        stages["normalize_end"] = perf_counter_ns()
        expected_record = id(ready)
        return ready

    def measure_check(state, plan, mode):
        stages["independent_check_begin"] = perf_counter_ns()
        try:
            return original_check(state, plan, mode)
        finally:
            stages["independent_check_end"] = perf_counter_ns()

    def publish(result):
        nonlocal sequence
        if not (type(result) is dict and "record" in result and "scope" in result
                and "independent_queue_check" in result["record"]):
            return original_safe(result)
        if expected_record != id(result["record"]):
            raise RuntimeError("Missing canonical timed record before PACES publication")
        stages["pack_begin"] = perf_counter_ns()
        data = marshal.dumps(result["record"], 4)
        if len(data) > BUFFER_BYTES:
            return original_safe(result)
        buffer[:len(data)] = data
        stages["pack_end"] = perf_counter_ns()
        sequence += 1
        return dict(scope=result["scope"], sequence=sequence,
                    binary_record_size=len(data), stage_stamps=stages)

    timer.safe_json = normalize_record
    physical.safe_json = publish
    costate_development.check_queue = measure_check
    try:
        run._engine.worker()
    finally:
        buffer.close()


if __name__ == "__main__":
    main()
