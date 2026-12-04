"""Separate timing control: five solvers, rotated on identical frozen observations.

These queries are not independent closed-loop trials. Use docking.jsonl.gz
from the completed variable-horizon experiment as input.
"""
import argparse
from functools import partial
import gzip
import json
from pathlib import Path
import sys
from time import perf_counter, process_time

import numpy as np

from docking_mpc import APPLIED, GOAL, HMIN, N, Q, QF, R, TIME_COST, ZERO_INPUT, exogenous, model
from fixed_ilqr import solve_fixed


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hop", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    sys.path.insert(0, str(args.hop.resolve()))
    from ddp import solve_hop
    from quadrotor_benchmark import solve_prefix

    methods = [("HOP", solve_hop), ("full_scan", partial(solve_prefix, stopping="off")),
               ("prefix", solve_prefix), ("fixed_12", partial(solve_fixed, horizon=12)),
               ("fixed_30", partial(solve_fixed, horizon=30))]
    obs = []
    with gzip.open(args.raw, "rt") as inp:
        for line in inp:
            row = json.loads(line)
            if row["method"] != "HOP":
                continue
            noise = exogenous(row["seed"])[-1]
            for cycle in (0, 6, 12, 18):
                x = np.array(row["states"][cycle * APPLIED])
                if row["condition"] == "disturbed":
                    x += noise[cycle]
                obs.append((row["seed"], row["condition"], cycle, x))
    np.random.default_rng(2026).shuffle(obs)
    with gzip.open(args.out, "wt", encoding="utf-8") as out:
        for query, (seed, condition, cycle, x) in enumerate(obs):
            shift = query % len(methods)
            for name, solver in methods[shift:] + methods[:shift]:
                wall_start, cpu_start = perf_counter(), process_time()
                result = solver(model, x, GOAL, ZERO_INPUT, Q, R, QF, TIME_COST, N, HMIN, N,
                                max_iter=1, wrap_idx=[2])
                cpu, wall = process_time() - cpu_start, perf_counter() - wall_start
                out.write(json.dumps({"seed": seed, "condition": condition, "cycle": cycle,
                                      "method": name, "query": query, "T": int(result["T_star"]),
                                      "wall_ms": wall * 1000, "cpu_ms": cpu * 1000}) + "\n")


if __name__ == "__main__":
    main()
