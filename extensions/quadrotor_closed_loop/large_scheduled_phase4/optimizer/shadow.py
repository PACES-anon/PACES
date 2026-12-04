"""Replay-only differential evaluation of the native calls on actual inputs."""
import atexit
from collections import Counter
import ctypes as ct
import json
import os
from pathlib import Path


def attach(directory, lower, upper, proposal):
    output = Path(directory)
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"endpoint-shadow-{os.getpid()}.json"
    counts = Counter()
    failures = []

    def save():
        path.write_text(json.dumps(dict(calls=counts, failures=failures), indent=2)+"\n")
    atexit.register(save)

    def check(condition, kind):
        counts[kind] += 1
        if not condition:
            failures.append(dict(kind=kind, call=counts[kind]))
            save()
            raise SystemExit(f"Binary64 differential failed: {kind}, call {counts[kind]}")

    def interval(kind, functions):
        new, reference = functions
        def evaluate(*args):
            # Both calls see the same inputs and initial output bytes, even on
            # failure paths which do not populate their two endpoint slots.
            other = (ct.c_double*2).from_buffer_copy(ct.string_at(args[-1],16))
            status = new(*args)
            rc = reference(*args[:-1], other)
            check(status == rc and bytes(other) == ct.string_at(args[-1],16), kind)
            return status
        return evaluate

    def forward(*args):
        cap,n,m,count = args[:4]
        lengths = [count, count, count*cap*m, count*cap*n, count]
        types = [ct.c_double]*4 + [ct.c_int]
        outputs = [(typ*size).from_buffer_copy(ct.string_at(p, ct.sizeof(typ)*size))
                   for p,typ,size in zip(args[16:21], types, lengths, strict=True)]
        workspace = (ct.c_double*args[-1])()
        status = proposal[0](*args)
        rc = proposal[1](*args[:16], *outputs, workspace, args[-1])
        equal = all(ct.string_at(ptr,ct.sizeof(out)) == bytes(out)
                    for ptr,out in zip(args[16:21], outputs, strict=True))
        check(status == rc and equal, "proposal")
        return status

    return interval("lower",lower), interval("upper",upper), forward
