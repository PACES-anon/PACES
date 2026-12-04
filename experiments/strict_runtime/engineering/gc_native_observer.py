"""Minimal startup-only observer for a genuine native worker (engineering only)."""

import atexit
import gc
import os
import sys
from time import perf_counter_ns

_DESTINATION = os.environ.get("PACES_GC_STREAM_CAPTURE")
_WORKER_MODULE = os.environ.get("PACES_GC_WORKER_MODULE")
_SLOTS = [None] * 96
_COUNT = 0
_CURRENT = None
_THRESHOLD = None
_TIMER_MODULE = "experiments.first_tick.run"


def observe(phase, info):
    global _COUNT, _CURRENT
    # All non-generation-2 callbacks return without frames, counters or containers.
    if info["generation"] != 2:
        return
    if phase == "start":
        if _COUNT == len(_SLOTS):
            return
        began = perf_counter_ns()
        inside = False
        for callback in gc.callbacks:
            if (
                getattr(callback, "__module__", None) == _TIMER_MODULE
                and getattr(callback, "__qualname__", None) == "gc_observation.<locals>.callback"
            ):
                inside = True
                break
        frame = sys._getframe(1)
        frames = []
        cycle = budget = state = condition = mode = None
        timer_found = wall_stamp = False
        while frame is not None and len(frames) < 40:
            code = frame.f_code
            module = frame.f_globals.get("__name__", "")
            frames.append((module, code.co_name, code.co_filename, frame.f_lineno, frame.f_lasti))
            if module == _TIMER_MODULE and code.co_name == "timed_request":
                timer_found = True
                result = frame.f_locals.get("result")
                wall_stamp = isinstance(result, dict) and "wall_ns" in result
            elif code.co_name == "simulate" and module == "experiments.fixed_nmpc.run":
                cycle = frame.f_locals.get("cycle")
            elif code.co_name == "worker":
                message = frame.f_locals.get("message")
                mode = frame.f_locals.get("mode")
                if isinstance(message, dict) and message.get("action") == "episode":
                    budget = message.get("budget_ms")
                    condition = message.get("condition")
                    state = tuple(message["state"])
            frame = frame.f_back
        label = (
            "inside_original_gc_observation"
            if inside
            else "after_wall_timestamp"
            if timer_found and wall_stamp
            else "timed_request_prologue_or_epilogue"
            if timer_found
            else "outside_timed_request"
        )
        _CURRENT = dict(
            start_ns=began,
            phase=label,
            original_timer_callback_active=inside,
            timed_request_frame=timer_found,
            assigned_wall_field=wall_stamp,
            mode=mode,
            budget_ms=budget,
            condition=condition,
            initial_state=state,
            cycle=cycle,
            frames_inner_first=frames,
        )
    elif phase == "stop" and _CURRENT is not None:
        _CURRENT.update(
            observed_ns=perf_counter_ns() - _CURRENT["start_ns"],
            collected=info["collected"],
            uncollectable=info["uncollectable"],
        )
        _SLOTS[_COUNT] = _CURRENT
        _COUNT += 1
        _CURRENT = None


def finish():
    if observe in gc.callbacks:
        gc.callbacks.remove(observe)
    # Imports, source hashing and disk output happen after the original worker exits.
    import hashlib
    import json
    from pathlib import Path

    value = dict(
        pid=os.getpid(),
        argv=sys.argv,
        original_argv=sys.orig_argv,
        python=sys.version,
        events=_SLOTS[:_COUNT],
        capacity=len(_SLOTS),
        capacity_reached=_COUNT == len(_SLOTS),
        initial_gc_threshold=_THRESHOLD,
        final_gc_threshold=gc.get_threshold(),
        enabled_at_exit=gc.isenabled(),
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="Engineering only. Exact worker entry point with one extra long-lived generation-2 callback. No per-request wrapper, restoration or tracking.",
    )
    with open(_DESTINATION, "x") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def install():
    global _THRESHOLD
    if not _DESTINATION or _THRESHOLD is not None or sys.orig_argv[-3:] != ["-m", _WORKER_MODULE, "worker"]:
        return
    if not gc.isenabled():
        raise RuntimeError("This diagnostic requires ordinary enabled GC")
    _THRESHOLD = gc.get_threshold()
    gc.callbacks.append(observe)
    atexit.register(finish)
