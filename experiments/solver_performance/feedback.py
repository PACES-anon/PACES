"""Measure or replay the 50 ms feedback comparison of both prefix implementations."""
import argparse
import gzip
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

DOCK = Path(__file__).resolve().parents[1] / "deadline_docking"
sys.path.insert(0, str(DOCK))
from verify_and_summarize import audit, paired, summarize, write

METHODS = ("QR_prefix", "QR_prefix_fast")
SEEDS = range(100, 112)


def acquire(hop, data, pair=METHODS, seeds=SEEDS):
    if data.exists():
        raise FileExistsError(f"choose a fresh campaign directory: {data}")
    data.mkdir(parents=True)
    env = os.environ.copy()
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    for batch, methods in enumerate((pair, pair[::-1]), 1):
        subprocess.run([sys.executable, "-B", str(DOCK / "run_deadline.py"),
                        "--hop", str(hop), "--cap", "160", "--budgets", "50",
                        "--conditions", "disturbed", "--seed-first", str(seeds.start),
                        "--seeds", str(len(seeds)), "--methods", *methods,
                        "--out", str(data / f"batch{batch}.jsonl.gz")], env=env, check=True)


def reports(data, out, pair=METHODS, seeds=SEEDS):
    out.mkdir(parents=True, exist_ok=True)
    cells, contrasts = [], []
    draws = np.random.default_rng(20261109).integers(0, len(seeds), size=(10_000, len(seeds)))
    for batch, methods in enumerate((pair, pair[::-1]), 1):
        with gzip.open(data / f"batch{batch}.jsonl.gz", "rt") as stream:
            rows = [json.loads(line) for line in stream]
        order = [(seed, name) for i, seed in enumerate(seeds)
                 for name in (methods if i % 2 == 0 else methods[::-1])]
        assert [(r["seed"], r["method"]) for r in rows] == order
        for row in rows:
            assert row["condition"] == "disturbed" and row["deadline_ms"] == 50
            assert row["cycles"] == 24 and not row["instant"]
            audit(row, 160)
        groups = [[r for r in rows if r["method"] == name] for name in pair]
        for left, right in zip(*groups):
            assert left["x0"] == right["x0"] and left["slip_trace"] == right["slip_trace"]
        for name, group in zip(pair, groups):
            cells.append(dict(batch=batch, method=name, **summarize(group)))
        contrasts.append(dict(batch=batch, candidate=pair[1], reference=pair[0],
                              **paired(groups[1], groups[0], draws)))
    write(out / "summary.csv", cells)
    write(out / "paired.csv", contrasts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--out", type=Path, help="replay output, defaults to data directory")
    parser.add_argument("--run", action="store_true", help="acquire both batches before replay")
    parser.add_argument("--hop", type=Path)
    parser.add_argument("--methods", nargs=2, choices=(*METHODS, "QR_prefix_v2", "QR_prefix_v3"), default=METHODS,
                        metavar=("BASELINE", "CANDIDATE"))
    parser.add_argument("--seed-first", type=int, default=SEEDS.start)
    parser.add_argument("--seeds", type=int, default=len(SEEDS))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    seeds = range(args.seed_first, args.seed_first + args.seeds)
    if len(set(args.methods)) != 2:
        parser.error("choose two distinct solvers")
    if args.run:
        if args.hop is None:
            parser.error("--run requires --hop")
        acquire(args.hop, args.data, args.methods, seeds)
    reports(args.data, args.out if args.out else args.data, args.methods, seeds)
