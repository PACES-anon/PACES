"""PACES companion-board load at 5 Hz on the archived 35 s Go2 course."""
import argparse
import csv
from hashlib import sha256
import json
from math import atan2
from pathlib import Path
import os
import time

import numpy as np
from .plan import plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--cpu", type=int, required=True)
    parser.add_argument("--seconds", type=int, default=610)
    args = parser.parse_args()
    os.sched_setaffinity(0, {args.cpu})
    with np.load(args.trace, allow_pickle=False) as trace:
        poses = trace["qpos"][:-1:100, :7]
        t = trace["time_s"][:-1:100]
    if len(t) != 175 or not np.allclose(t, np.arange(175)*.2):
        raise ValueError("Trace clock does not match the registered 35 s reference")
    args.out.mkdir(exist_ok=False, parents=True)
    start = time.monotonic_ns()
    fields = ("release", "course_s", "scheduled_ns", "started_ns", "ready_ns", "horizon", "n_qp", "n_aux", "cost")
    last = (0., 0., 0.)
    with (args.out/"requests.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        for i in range(args.seconds * 5):
            j = i % len(t)
            if j == 0:
                last = (0., 0., 0.)
            target = start + i*200_000_000
            time.sleep(max(0., (target-time.monotonic_ns())/1e9))
            x, y, _, qw, qx, qy, qz = poses[j]
            yaw = atan2(2*(qw*qz+qx*qy), 1-2*(qy*qy+qz*qz))
            begin = time.monotonic_ns()
            result = plan("paces", (x,y,yaw), t[j], last)
            ready = time.monotonic_ns()
            last = result["queue"][min(3,result["T"]-1)]
            writer.writerow((i, t[j], target, begin, ready, result["T"], result["solved"], result["n_aux"], result["J"]))
            if i%5 == 0:
                f.flush()
    (args.out/"summary.json").write_text(json.dumps(dict(
        requests=args.seconds*5, clock="CLOCK_MONOTONIC nanoseconds", affinity=sorted(os.sched_getaffinity(0)),
        period_ms=200, start_ns=start, end_ns=time.monotonic_ns(), file_sha256=sha256(args.trace.read_bytes()).hexdigest(),
        feedback="archived Go2 poses, cyclic 35 s course", purpose="separate stationary-board thermal workload"))+"\n")


if __name__=="__main__":
    main()
